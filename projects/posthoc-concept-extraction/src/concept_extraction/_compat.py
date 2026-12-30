"""Self-contained MIT-licensed model and gauge helpers for ``concept_extraction``.

MIT Attribution Notice:
    Ported from ``small-matrix-weight-physics``
    (https://github.com/Ashrimphorse/small-matrix-weight-physics,
    ``src/small_matrix_rmt/adapters.py`` and ``src/small_matrix_rmt/gauge.py``),
    Copyright (c) 2026 Small-Matrix Weight Physics Contributors, licensed under
    the MIT License.

Bundling this minimal subset removes any runtime dependency on
``small_matrix_rmt`` so ``concept_extraction`` installs and runs standalone.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

ArrayLike = Union[np.ndarray, torch.Tensor]

HOMOGENEOUS_ACTIVATIONS = {"relu", "leaky_relu"}
SMOOTH_ACTIVATIONS = {"gelu", "silu", "tanh"}
SUPPORTED_ACTIVATIONS = HOMOGENEOUS_ACTIVATIONS | SMOOTH_ACTIVATIONS


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_activation(name: str, negative_slope: float = 0.01) -> nn.Module:
    act = name.lower()
    if act == "relu":
        return nn.ReLU()
    if act == "leaky_relu":
        return nn.LeakyReLU(negative_slope=negative_slope)
    if act == "gelu":
        return nn.GELU()
    if act == "silu":
        return nn.SiLU()
    if act == "tanh":
        return nn.Tanh()
    raise ValueError(
        f"Unsupported activation {name!r}; expected one of {sorted(SUPPORTED_ACTIVATIONS)}."
    )


def _infer_activation_name(module: nn.Module) -> Optional[str]:
    if isinstance(module, nn.ReLU):
        return "relu"
    if isinstance(module, nn.LeakyReLU):
        return "leaky_relu"
    if isinstance(module, nn.GELU):
        return "gelu"
    if isinstance(module, nn.SiLU):
        return "silu"
    if isinstance(module, nn.Tanh):
        return "tanh"
    return None


def _to_f64_tensor(x: ArrayLike, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=dtype).clone()
    return torch.tensor(np.asarray(x, dtype=np.float64), device=device, dtype=dtype)


def _to_numpy_f64(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return np.asarray(
            x.detach().cpu().to(torch.float64).numpy(), dtype=np.float64, order="C"
        ).copy()
    return np.array(x, dtype=np.float64, copy=True, order="C")


def _normalize_weights_biases(
    weights: Sequence[ArrayLike],
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]], Tuple[int, ...]]:
    if len(weights) < 1:
        raise ValueError("weights must contain at least one layer matrix.")
    w_list = [_to_numpy_f64(w) for w in weights]
    for idx, w in enumerate(w_list):
        if w.ndim != 2:
            raise ValueError(f"Weight layer {idx} must be 2D, got shape {w.shape}.")
        if idx > 0 and w.shape[1] != w_list[idx - 1].shape[0]:
            raise ValueError(
                f"Shape mismatch between layer {idx - 1} {w_list[idx - 1].shape} "
                f"and layer {idx} {w.shape}."
            )
    dims = (w_list[0].shape[1],) + tuple(w.shape[0] for w in w_list)

    b_list: Optional[List[Optional[np.ndarray]]] = None
    if biases is not None:
        if len(biases) != len(w_list):
            raise ValueError(
                f"biases length ({len(biases)}) must match weights length ({len(w_list)})."
            )
        b_list = []
        for idx, b in enumerate(biases):
            if b is None:
                b_list.append(None)
            else:
                b_arr = _to_numpy_f64(b)
                if b_arr.ndim != 1 or b_arr.shape[0] != w_list[idx].shape[0]:
                    raise ValueError(
                        f"Bias layer {idx} must have shape ({w_list[idx].shape[0]},), "
                        f"got {b_arr.shape}."
                    )
                b_list.append(b_arr)
    return w_list, b_list, dims


def _logsumexp_rows(log_mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(log_mat.shape[0], -np.inf, dtype=np.float64)
    row_has = np.any(mask, axis=1)
    if not np.any(row_has):
        return out
    sub = np.where(mask[row_has], log_mat[row_has], -np.inf)
    m = np.max(sub, axis=1, keepdims=True)
    s = np.sum(np.exp(sub - m), axis=1)
    out[row_has] = m[:, 0] + np.log(s)
    return out


# ---------------------------------------------------------------------------
# Reference PyTorch Architectures
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-8, elementwise_affine: bool = False) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x * rms
        if self.weight is not None:
            out = out * self.weight
        return out


class SmallMLP(nn.Module):
    """Configurable small-matrix Multi-Layer Perceptron."""

    def __init__(
        self,
        dims: Sequence[int],
        activation: str = "relu",
        bias: bool = False,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError(f"dims must contain at least [d_in, d_out], got {dims}.")
        act = activation.lower()
        if act not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {activation!r}; expected one of {sorted(SUPPORTED_ACTIVATIONS)}."
            )
        self.dims: Tuple[int, ...] = tuple(int(d) for d in dims)
        self.activation_name: str = act
        self.use_bias: bool = bool(bias)
        self.negative_slope: float = float(negative_slope)

        self.linears = nn.ModuleList(
            [
                nn.Linear(self.dims[i], self.dims[i + 1], bias=self.use_bias)
                for i in range(len(self.dims) - 1)
            ]
        )
        self.act = _build_activation(act, negative_slope=self.negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        n_layers = len(self.linears)
        for i, layer in enumerate(self.linears):
            h = layer(h)
            if i < n_layers - 1:
                h = self.act(h)
        return h

    def extract_weights(
        self,
    ) -> Tuple[List[torch.Tensor], Optional[List[Optional[torch.Tensor]]]]:
        weights = [lin.weight.detach().clone() for lin in self.linears]
        if any(lin.bias is not None for lin in self.linears):
            biases: Optional[List[Optional[torch.Tensor]]] = [
                None if lin.bias is None else lin.bias.detach().clone() for lin in self.linears
            ]
        else:
            biases = None
        return weights, biases

    def load_weights(
        self,
        weights: Sequence[ArrayLike],
        biases: Optional[Sequence[Optional[ArrayLike]]] = None,
    ) -> None:
        if len(weights) != len(self.linears):
            raise ValueError(f"Expected {len(self.linears)} weights, got {len(weights)}.")
        with torch.no_grad():
            for idx, (lin, w) in enumerate(zip(self.linears, weights)):
                wt = _to_f64_tensor(w, lin.weight.device, lin.weight.dtype)
                if wt.shape != lin.weight.shape:
                    raise ValueError(
                        f"Layer {idx} weight shape mismatch: expected "
                        f"{tuple(lin.weight.shape)}, got {tuple(wt.shape)}."
                    )
                lin.weight.copy_(wt)
                if biases is not None and biases[idx] is not None:
                    if lin.bias is None:
                        raise ValueError(f"Layer {idx} has no bias parameter to load into.")
                    bt = _to_f64_tensor(biases[idx], lin.bias.device, lin.bias.dtype)
                    if bt.shape != lin.bias.shape:
                        raise ValueError(
                            f"Layer {idx} bias shape mismatch: expected "
                            f"{tuple(lin.bias.shape)}, got {tuple(bt.shape)}."
                        )
                    lin.bias.copy_(bt)


class PreRMSNormResBlock(nn.Module):
    """Single Pre-RMSNorm residual MLP block: ``h + W2 phi(W1 norm(h))``."""

    def __init__(
        self,
        d_model: int,
        d_hidden: Optional[int] = None,
        activation: str = "relu",
        bias: bool = False,
        negative_slope: float = 0.01,
        eps: float = 1e-8,
        norm_affine: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_hidden = int(d_model if d_hidden is None else d_hidden)
        self.activation_name = activation.lower()
        self.negative_slope = float(negative_slope)
        self.norm = RMSNorm(self.d_model, eps=eps, elementwise_affine=norm_affine)
        self.w1 = nn.Linear(self.d_model, self.d_hidden, bias=bias)
        self.w2 = nn.Linear(self.d_hidden, self.d_model, bias=bias)
        self.act = _build_activation(self.activation_name, negative_slope=self.negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.act(self.w1(h))
        return x + self.w2(h)


class SmallResMLP(nn.Module):
    """Pre-RMSNorm Residual MLP with locked global residual basis."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        n_blocks: int = 4,
        d_hidden: Optional[int] = None,
        activation: str = "relu",
        bias: bool = False,
        negative_slope: float = 0.01,
        eps: float = 1e-8,
        norm_affine: bool = False,
        use_final_norm: bool = False,
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}.")
        self.d_in = int(d_in)
        self.d_model = int(d_model)
        self.d_out = int(d_out)
        self.n_blocks = int(n_blocks)
        self.d_hidden = int(d_model if d_hidden is None else d_hidden)
        self.activation_name = activation.lower()
        self.negative_slope = float(negative_slope)
        self.use_bias = bool(bias)
        self.norm_affine = bool(norm_affine)
        self.use_final_norm = bool(use_final_norm)

        self.in_proj = nn.Linear(self.d_in, self.d_model, bias=self.use_bias)
        self.blocks = nn.ModuleList(
            [
                PreRMSNormResBlock(
                    d_model=self.d_model,
                    d_hidden=self.d_hidden,
                    activation=self.activation_name,
                    bias=self.use_bias,
                    negative_slope=self.negative_slope,
                    eps=eps,
                    norm_affine=self.norm_affine,
                )
                for _ in range(self.n_blocks)
            ]
        )
        self.final_norm: Optional[RMSNorm] = (
            RMSNorm(self.d_model, eps=eps, elementwise_affine=self.norm_affine)
            if self.use_final_norm
            else None
        )
        self.out_proj = nn.Linear(self.d_model, self.d_out, bias=self.use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        if self.final_norm is not None:
            h = self.final_norm(h)
        return self.out_proj(h)

    def extract_weight_blocks(self) -> Dict[str, Any]:
        return extract_resmlp_blocks(self)

    def load_weight_blocks(self, data: Dict[str, Any]) -> None:
        with torch.no_grad():
            self.in_proj.weight.copy_(
                _to_f64_tensor(data["W_in"], self.in_proj.weight.device, self.in_proj.weight.dtype)
            )
            if self.in_proj.bias is not None and data.get("b_in") is not None:
                self.in_proj.bias.copy_(
                    _to_f64_tensor(data["b_in"], self.in_proj.bias.device, self.in_proj.bias.dtype)
                )
            for idx, blk in enumerate(self.blocks):
                bd = data["blocks"][idx]
                blk.w1.weight.copy_(
                    _to_f64_tensor(bd["W1"], blk.w1.weight.device, blk.w1.weight.dtype)
                )
                blk.w2.weight.copy_(
                    _to_f64_tensor(bd["W2"], blk.w2.weight.device, blk.w2.weight.dtype)
                )
                if blk.w1.bias is not None and bd.get("b1") is not None:
                    blk.w1.bias.copy_(
                        _to_f64_tensor(bd["b1"], blk.w1.bias.device, blk.w1.bias.dtype)
                    )
                if blk.w2.bias is not None and bd.get("b2") is not None:
                    blk.w2.bias.copy_(
                        _to_f64_tensor(bd["b2"], blk.w2.bias.device, blk.w2.bias.dtype)
                    )
                if blk.norm.weight is not None and bd.get("norm_weight") is not None:
                    blk.norm.weight.copy_(
                        _to_f64_tensor(
                            bd["norm_weight"], blk.norm.weight.device, blk.norm.weight.dtype
                        )
                    )
            if (
                self.final_norm is not None
                and self.final_norm.weight is not None
                and data.get("final_norm_weight") is not None
            ):
                self.final_norm.weight.copy_(
                    _to_f64_tensor(
                        data["final_norm_weight"],
                        self.final_norm.weight.device,
                        self.final_norm.weight.dtype,
                    )
                )
            self.out_proj.weight.copy_(
                _to_f64_tensor(
                    data["W_out"], self.out_proj.weight.device, self.out_proj.weight.dtype
                )
            )
            if self.out_proj.bias is not None and data.get("b_out") is not None:
                self.out_proj.bias.copy_(
                    _to_f64_tensor(
                        data["b_out"], self.out_proj.bias.device, self.out_proj.bias.dtype
                    )
                )


class PreRMSNormTransformerBlock(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention + FFN block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        activation: str = "relu",
        bias: bool = False,
        negative_slope: float = 0.01,
        eps: float = 1e-8,
        norm_affine: bool = False,
        causal: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_ff = int(d_model if d_ff is None else d_ff)
        self.activation_name = activation.lower()
        self.negative_slope = float(negative_slope)
        self.causal = bool(causal)

        self.norm1 = RMSNorm(self.d_model, eps=eps, elementwise_affine=norm_affine)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=bias)

        self.norm2 = RMSNorm(self.d_model, eps=eps, elementwise_affine=norm_affine)
        self.ff1 = nn.Linear(self.d_model, self.d_ff, bias=bias)
        self.ff2 = nn.Linear(self.d_ff, self.d_model, bias=bias)
        self.act = _build_activation(self.activation_name, negative_slope=self.negative_slope)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h_n = self.norm1(x)
        q = self.q_proj(h_n).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h_n).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h_n).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if self.causal:
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        if attn_mask is not None:
            scores = scores + attn_mask
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(ctx)

        h_f = self.norm2(x)
        x = x + self.ff2(self.act(self.ff1(h_f)))
        return x


class SmallTransformer(nn.Module):
    """Pre-RMSNorm tiny multi-head Transformer."""

    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: Optional[int] = None,
        d_out: int = 1,
        max_seq_len: int = 16,
        activation: str = "relu",
        bias: bool = False,
        negative_slope: float = 0.01,
        eps: float = 1e-8,
        norm_affine: bool = False,
        causal: bool = False,
        pool: str = "last",
        use_pos_embed: bool = True,
        use_final_norm: bool = False,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        if pool not in {"last", "mean", "none"}:
            raise ValueError(f"pool must be 'last', 'mean', or 'none', got {pool!r}.")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.n_layers = int(n_layers)
        self.d_ff = int(d_model if d_ff is None else d_ff)
        self.d_out = int(d_out)
        self.max_seq_len = int(max_seq_len)
        self.activation_name = activation.lower()
        self.negative_slope = float(negative_slope)
        self.use_bias = bool(bias)
        self.norm_affine = bool(norm_affine)
        self.causal = bool(causal)
        self.pool = pool
        self.use_pos_embed = bool(use_pos_embed)
        self.use_final_norm = bool(use_final_norm)

        self.token_embed = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_embed: Optional[nn.Embedding] = (
            nn.Embedding(self.max_seq_len, self.d_model) if self.use_pos_embed else None
        )
        self.blocks = nn.ModuleList(
            [
                PreRMSNormTransformerBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    activation=self.activation_name,
                    bias=self.use_bias,
                    negative_slope=self.negative_slope,
                    eps=eps,
                    norm_affine=self.norm_affine,
                    causal=self.causal,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm: Optional[RMSNorm] = (
            RMSNorm(self.d_model, eps=eps, elementwise_affine=self.norm_affine)
            if self.use_final_norm
            else None
        )
        self.head = nn.Linear(self.d_model, self.d_out, bias=self.use_bias)

    def forward_embeddings(
        self,
        h: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        add_pos_embed: bool = False,
    ) -> torch.Tensor:
        if add_pos_embed and self.pos_embed is not None:
            pos = torch.arange(h.shape[1], device=h.device)
            h = h + self.pos_embed(pos).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask)
        if self.final_norm is not None:
            h = self.final_norm(h)
        if self.pool == "last":
            h = h[:, -1, :]
        elif self.pool == "mean":
            h = h.mean(dim=1)
        return self.head(h)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim == 3:
            return self.forward_embeddings(x, attn_mask=attn_mask, add_pos_embed=False)
        h = self.token_embed(x)
        return self.forward_embeddings(h, attn_mask=attn_mask, add_pos_embed=self.use_pos_embed)

    def extract_weight_blocks(self) -> Dict[str, Any]:
        return extract_transformer_blocks(self)

    def load_weight_blocks(self, data: Dict[str, Any]) -> None:
        with torch.no_grad():
            if data.get("token_embed") is not None:
                self.token_embed.weight.copy_(
                    _to_f64_tensor(
                        data["token_embed"],
                        self.token_embed.weight.device,
                        self.token_embed.weight.dtype,
                    )
                )
            if self.pos_embed is not None and data.get("pos_embed") is not None:
                self.pos_embed.weight.copy_(
                    _to_f64_tensor(
                        data["pos_embed"],
                        self.pos_embed.weight.device,
                        self.pos_embed.weight.dtype,
                    )
                )
            for idx, blk in enumerate(self.blocks):
                bd = data["blocks"][idx]
                wq = _to_f64_tensor(bd["W_Q"], blk.q_proj.weight.device, blk.q_proj.weight.dtype)
                wk = _to_f64_tensor(bd["W_K"], blk.k_proj.weight.device, blk.k_proj.weight.dtype)
                wv = _to_f64_tensor(bd["W_V"], blk.v_proj.weight.device, blk.v_proj.weight.dtype)
                wo = _to_f64_tensor(bd["W_O"], blk.o_proj.weight.device, blk.o_proj.weight.dtype)
                if wq.ndim == 3:
                    wq = wq.reshape(blk.d_model, blk.d_model)
                if wk.ndim == 3:
                    wk = wk.reshape(blk.d_model, blk.d_model)
                if wv.ndim == 3:
                    wv = wv.reshape(blk.d_model, blk.d_model)
                if wo.ndim == 3:
                    wo = wo.permute(1, 0, 2).reshape(blk.d_model, blk.d_model)
                blk.q_proj.weight.copy_(wq)
                blk.k_proj.weight.copy_(wk)
                blk.v_proj.weight.copy_(wv)
                blk.o_proj.weight.copy_(wo)

                if blk.q_proj.bias is not None and bd.get("b_Q") is not None:
                    blk.q_proj.bias.copy_(
                        _to_f64_tensor(
                            bd["b_Q"], blk.q_proj.bias.device, blk.q_proj.bias.dtype
                        ).reshape(-1)
                    )
                if blk.k_proj.bias is not None and bd.get("b_K") is not None:
                    blk.k_proj.bias.copy_(
                        _to_f64_tensor(
                            bd["b_K"], blk.k_proj.bias.device, blk.k_proj.bias.dtype
                        ).reshape(-1)
                    )
                if blk.v_proj.bias is not None and bd.get("b_V") is not None:
                    blk.v_proj.bias.copy_(
                        _to_f64_tensor(
                            bd["b_V"], blk.v_proj.bias.device, blk.v_proj.bias.dtype
                        ).reshape(-1)
                    )
                if blk.o_proj.bias is not None and bd.get("b_O") is not None:
                    blk.o_proj.bias.copy_(
                        _to_f64_tensor(
                            bd["b_O"], blk.o_proj.bias.device, blk.o_proj.bias.dtype
                        ).reshape(-1)
                    )

                blk.ff1.weight.copy_(
                    _to_f64_tensor(bd["W_ff1"], blk.ff1.weight.device, blk.ff1.weight.dtype)
                )
                blk.ff2.weight.copy_(
                    _to_f64_tensor(bd["W_ff2"], blk.ff2.weight.device, blk.ff2.weight.dtype)
                )
                if blk.ff1.bias is not None and bd.get("b_ff1") is not None:
                    blk.ff1.bias.copy_(
                        _to_f64_tensor(bd["b_ff1"], blk.ff1.bias.device, blk.ff1.bias.dtype)
                    )
                if blk.ff2.bias is not None and bd.get("b_ff2") is not None:
                    blk.ff2.bias.copy_(
                        _to_f64_tensor(bd["b_ff2"], blk.ff2.bias.device, blk.ff2.bias.dtype)
                    )
                if blk.norm1.weight is not None and bd.get("norm1_weight") is not None:
                    blk.norm1.weight.copy_(
                        _to_f64_tensor(
                            bd["norm1_weight"], blk.norm1.weight.device, blk.norm1.weight.dtype
                        )
                    )
                if blk.norm2.weight is not None and bd.get("norm2_weight") is not None:
                    blk.norm2.weight.copy_(
                        _to_f64_tensor(
                            bd["norm2_weight"], blk.norm2.weight.device, blk.norm2.weight.dtype
                        )
                    )
            if (
                self.final_norm is not None
                and self.final_norm.weight is not None
                and data.get("final_norm_weight") is not None
            ):
                self.final_norm.weight.copy_(
                    _to_f64_tensor(
                        data["final_norm_weight"],
                        self.final_norm.weight.device,
                        self.final_norm.weight.dtype,
                    )
                )
            self.head.weight.copy_(
                _to_f64_tensor(data["W_head"], self.head.weight.device, self.head.weight.dtype)
            )
            if self.head.bias is not None and data.get("b_head") is not None:
                self.head.bias.copy_(
                    _to_f64_tensor(data["b_head"], self.head.bias.device, self.head.bias.dtype)
                )


# ---------------------------------------------------------------------------
# Generic PyTorch Extractors
# ---------------------------------------------------------------------------


def extract_sequential_linear_chain(
    model: nn.Module,
) -> Tuple[List[torch.Tensor], Optional[List[Optional[torch.Tensor]]], Optional[str], float]:
    """Extract weights/biases/activation from an MLP-like ``nn.Module``."""
    if isinstance(model, SmallMLP):
        ws, bs = model.extract_weights()
        return ws, bs, model.activation_name, model.negative_slope

    linears: List[nn.Linear] = []
    act_name: Optional[str] = None
    neg_slope: float = 0.01

    if isinstance(model, nn.Sequential):
        children = list(model.children())
    else:
        children = [m for m in model.modules() if m is not model and len(list(m.children())) == 0]

    for m in children:
        if isinstance(m, nn.Linear):
            linears.append(m)
        else:
            inferred = _infer_activation_name(m)
            if inferred is not None:
                if act_name is None:
                    act_name = inferred
                    if isinstance(m, nn.LeakyReLU):
                        neg_slope = float(m.negative_slope)
                elif act_name != inferred:
                    raise ValueError(
                        f"Mixed activations found in sequential chain: "
                        f"{act_name!r} vs {inferred!r}."
                    )
            elif isinstance(m, (nn.Flatten, nn.Dropout, nn.Identity)):
                continue
            elif isinstance(model, nn.Sequential):
                raise ValueError(
                    f"Unsupported module {type(m).__name__} in sequential linear chain."
                )

    if not linears:
        raise ValueError(f"No nn.Linear layers found in {type(model).__name__}.")

    for i in range(len(linears) - 1):
        if linears[i].out_features != linears[i + 1].in_features:
            raise ValueError(
                f"Linear chain shape mismatch between layer {i} "
                f"({linears[i].in_features}->{linears[i].out_features}) and layer {i + 1} "
                f"({linears[i + 1].in_features}->{linears[i + 1].out_features})."
            )

    weights = [lin.weight.detach().clone() for lin in linears]
    has_any_bias = any(lin.bias is not None for lin in linears)
    biases: Optional[List[Optional[torch.Tensor]]] = (
        [None if lin.bias is None else lin.bias.detach().clone() for lin in linears]
        if has_any_bias
        else None
    )
    return weights, biases, act_name, neg_slope


def extract_resmlp_blocks(model: SmallResMLP) -> Dict[str, Any]:
    """Extract float64 numpy block dict from a ``SmallResMLP``."""
    blocks: List[Dict[str, Any]] = []
    for blk in model.blocks:
        blocks.append(
            {
                "W1": blk.w1.weight.detach().cpu().to(torch.float64).numpy().copy(),
                "W2": blk.w2.weight.detach().cpu().to(torch.float64).numpy().copy(),
                "b1": None
                if blk.w1.bias is None
                else blk.w1.bias.detach().cpu().to(torch.float64).numpy().copy(),
                "b2": None
                if blk.w2.bias is None
                else blk.w2.bias.detach().cpu().to(torch.float64).numpy().copy(),
                "norm_weight": None
                if blk.norm.weight is None
                else blk.norm.weight.detach().cpu().to(torch.float64).numpy().copy(),
            }
        )
    return {
        "architecture": "resmlp",
        "d_in": model.d_in,
        "d_model": model.d_model,
        "d_hidden": model.d_hidden,
        "d_out": model.d_out,
        "n_blocks": model.n_blocks,
        "activation": model.activation_name,
        "negative_slope": model.negative_slope,
        "W_in": model.in_proj.weight.detach().cpu().to(torch.float64).numpy().copy(),
        "b_in": None
        if model.in_proj.bias is None
        else model.in_proj.bias.detach().cpu().to(torch.float64).numpy().copy(),
        "blocks": blocks,
        "final_norm_weight": None
        if (model.final_norm is None or model.final_norm.weight is None)
        else model.final_norm.weight.detach().cpu().to(torch.float64).numpy().copy(),
        "W_out": model.out_proj.weight.detach().cpu().to(torch.float64).numpy().copy(),
        "b_out": None
        if model.out_proj.bias is None
        else model.out_proj.bias.detach().cpu().to(torch.float64).numpy().copy(),
    }


def extract_nn_transformer_blocks(
    model: nn.TransformerEncoder,
    token_embed: Optional[ArrayLike] = None,
    head_weight: Optional[ArrayLike] = None,
    head_bias: Optional[ArrayLike] = None,
    pos_embed: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """Extract float64 block dict from a standard PyTorch ``nn.TransformerEncoder``."""
    if not isinstance(model, nn.TransformerEncoder):
        raise TypeError(f"Expected nn.TransformerEncoder, got {type(model).__name__}.")
    if len(model.layers) < 1:
        raise ValueError("nn.TransformerEncoder must contain at least one layer.")

    blocks: List[Dict[str, Any]] = []
    d_model: Optional[int] = None
    n_heads: Optional[int] = None
    d_ff: Optional[int] = None
    act_name = "relu"

    for layer in model.layers:
        attn = layer.self_attn
        dm = int(attn.embed_dim)
        nh = int(attn.num_heads)
        dh = dm // nh
        if d_model is None:
            d_model, n_heads = dm, nh

        if getattr(attn, "_qkv_same_embed_dim", True) and attn.in_proj_weight is not None:
            qkv = attn.in_proj_weight.detach().cpu().to(torch.float64).numpy().copy()
            wq, wk, wv = qkv[:dm], qkv[dm : 2 * dm], qkv[2 * dm : 3 * dm]
            if attn.in_proj_bias is not None:
                bqkv = attn.in_proj_bias.detach().cpu().to(torch.float64).numpy().copy()
                bq_f, bk_f, bv_f = bqkv[:dm], bqkv[dm : 2 * dm], bqkv[2 * dm : 3 * dm]
            else:
                bq_f = bk_f = bv_f = None
        else:
            wq = attn.q_proj_weight.detach().cpu().to(torch.float64).numpy().copy()
            wk = attn.k_proj_weight.detach().cpu().to(torch.float64).numpy().copy()
            wv = attn.v_proj_weight.detach().cpu().to(torch.float64).numpy().copy()
            bq_f = bk_f = bv_f = None

        wo = attn.out_proj.weight.detach().cpu().to(torch.float64).numpy().copy()
        bo = (
            None
            if attn.out_proj.bias is None
            else attn.out_proj.bias.detach().cpu().to(torch.float64).numpy().copy()
        )
        w1 = layer.linear1.weight.detach().cpu().to(torch.float64).numpy().copy()
        w2 = layer.linear2.weight.detach().cpu().to(torch.float64).numpy().copy()
        if d_ff is None:
            d_ff = int(w1.shape[0])

        act_attr = getattr(layer, "activation", None)
        if callable(act_attr):
            if act_attr is F.gelu or isinstance(act_attr, nn.GELU):
                act_name = "gelu"
            elif act_attr is F.relu or isinstance(act_attr, nn.ReLU):
                act_name = "relu"
            elif isinstance(act_attr, nn.SiLU):
                act_name = "silu"
        elif isinstance(act_attr, str):
            act_name = act_attr.lower()

        n1w = (
            None
            if (getattr(layer, "norm1", None) is None or getattr(layer.norm1, "weight", None) is None)
            else layer.norm1.weight.detach().cpu().to(torch.float64).numpy().copy()
        )
        n2w = (
            None
            if (getattr(layer, "norm2", None) is None or getattr(layer.norm2, "weight", None) is None)
            else layer.norm2.weight.detach().cpu().to(torch.float64).numpy().copy()
        )
        blocks.append(
            {
                "W_Q": wq.reshape(nh, dh, dm),
                "W_K": wk.reshape(nh, dh, dm),
                "W_V": wv.reshape(nh, dh, dm),
                "W_O": wo.reshape(dm, nh, dh).transpose(1, 0, 2).copy(),
                "b_Q": None if bq_f is None else bq_f.reshape(nh, dh),
                "b_K": None if bk_f is None else bk_f.reshape(nh, dh),
                "b_V": None if bv_f is None else bv_f.reshape(nh, dh),
                "b_O": bo,
                "W_ff1": w1,
                "W_ff2": w2,
                "b_ff1": None
                if layer.linear1.bias is None
                else layer.linear1.bias.detach().cpu().to(torch.float64).numpy().copy(),
                "b_ff2": None
                if layer.linear2.bias is None
                else layer.linear2.bias.detach().cpu().to(torch.float64).numpy().copy(),
                "norm1_weight": n1w,
                "norm2_weight": n2w,
            }
        )

    assert d_model is not None and n_heads is not None and d_ff is not None
    if token_embed is not None:
        te_np = np.asarray(
            token_embed.detach().cpu().to(torch.float64).numpy()
            if isinstance(token_embed, torch.Tensor)
            else token_embed,
            dtype=np.float64,
        ).copy()
        has_te = True
    else:
        te_np = np.eye(d_model, dtype=np.float64)
        has_te = False

    if head_weight is not None:
        wh_np = np.asarray(
            head_weight.detach().cpu().to(torch.float64).numpy()
            if isinstance(head_weight, torch.Tensor)
            else head_weight,
            dtype=np.float64,
        ).copy()
        has_head = True
    else:
        wh_np = np.eye(d_model, dtype=np.float64)
        has_head = False

    bh_np = (
        None
        if head_bias is None
        else np.asarray(
            head_bias.detach().cpu().to(torch.float64).numpy()
            if isinstance(head_bias, torch.Tensor)
            else head_bias,
            dtype=np.float64,
        ).copy()
    )
    pe_np = (
        None
        if pos_embed is None
        else np.asarray(
            pos_embed.detach().cpu().to(torch.float64).numpy()
            if isinstance(pos_embed, torch.Tensor)
            else pos_embed,
            dtype=np.float64,
        ).copy()
    )
    fnw = (
        None
        if (model.norm is None or getattr(model.norm, "weight", None) is None)
        else model.norm.weight.detach().cpu().to(torch.float64).numpy().copy()
    )

    return {
        "architecture": "transformer",
        "source": "nn.TransformerEncoder",
        "vocab_size": int(te_np.shape[0]),
        "d_model": d_model,
        "n_heads": n_heads,
        "d_head": d_model // n_heads,
        "n_layers": len(blocks),
        "d_ff": d_ff,
        "d_out": int(wh_np.shape[0]),
        "activation": act_name,
        "negative_slope": 0.01,
        "token_embed": te_np,
        "has_token_embed": has_te,
        "pos_embed": pe_np,
        "blocks": blocks,
        "final_norm_weight": fnw,
        "W_head": wh_np,
        "has_head": has_head,
        "b_head": bh_np,
    }


def extract_transformer_blocks(
    model: Union[SmallTransformer, nn.TransformerEncoder],
) -> Dict[str, Any]:
    """Extract float64 numpy block dict (per-head Q/K/V/O + FFN)."""
    if isinstance(model, nn.TransformerEncoder):
        return extract_nn_transformer_blocks(model)

    blocks: List[Dict[str, Any]] = []
    for blk in model.blocks:
        h = blk.n_heads
        dh = blk.d_head
        dm = blk.d_model
        wq = blk.q_proj.weight.detach().cpu().to(torch.float64).numpy().copy()
        wk = blk.k_proj.weight.detach().cpu().to(torch.float64).numpy().copy()
        wv = blk.v_proj.weight.detach().cpu().to(torch.float64).numpy().copy()
        wo = blk.o_proj.weight.detach().cpu().to(torch.float64).numpy().copy()

        wq_h = wq.reshape(h, dh, dm)
        wk_h = wk.reshape(h, dh, dm)
        wv_h = wv.reshape(h, dh, dm)
        wo_h = wo.reshape(dm, h, dh).transpose(1, 0, 2).copy()

        bq = (
            None
            if blk.q_proj.bias is None
            else blk.q_proj.bias.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        )
        bk = (
            None
            if blk.k_proj.bias is None
            else blk.k_proj.bias.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        )
        bv = (
            None
            if blk.v_proj.bias is None
            else blk.v_proj.bias.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        )
        bo = (
            None
            if blk.o_proj.bias is None
            else blk.o_proj.bias.detach().cpu().to(torch.float64).numpy().copy()
        )

        blocks.append(
            {
                "W_Q": wq_h,
                "W_K": wk_h,
                "W_V": wv_h,
                "W_O": wo_h,
                "b_Q": bq,
                "b_K": bk,
                "b_V": bv,
                "b_O": bo,
                "W_ff1": blk.ff1.weight.detach().cpu().to(torch.float64).numpy().copy(),
                "W_ff2": blk.ff2.weight.detach().cpu().to(torch.float64).numpy().copy(),
                "b_ff1": None
                if blk.ff1.bias is None
                else blk.ff1.bias.detach().cpu().to(torch.float64).numpy().copy(),
                "b_ff2": None
                if blk.ff2.bias is None
                else blk.ff2.bias.detach().cpu().to(torch.float64).numpy().copy(),
                "norm1_weight": None
                if blk.norm1.weight is None
                else blk.norm1.weight.detach().cpu().to(torch.float64).numpy().copy(),
                "norm2_weight": None
                if blk.norm2.weight is None
                else blk.norm2.weight.detach().cpu().to(torch.float64).numpy().copy(),
            }
        )

    return {
        "architecture": "transformer",
        "source": type(model).__name__,
        "vocab_size": model.vocab_size,
        "d_model": model.d_model,
        "n_heads": model.n_heads,
        "d_head": model.d_head,
        "n_layers": model.n_layers,
        "d_ff": model.d_ff,
        "d_out": model.d_out,
        "activation": model.activation_name,
        "negative_slope": model.negative_slope,
        "token_embed": model.token_embed.weight.detach().cpu().to(torch.float64).numpy().copy(),
        "pos_embed": None
        if model.pos_embed is None
        else model.pos_embed.weight.detach().cpu().to(torch.float64).numpy().copy(),
        "blocks": blocks,
        "final_norm_weight": None
        if (model.final_norm is None or model.final_norm.weight is None)
        else model.final_norm.weight.detach().cpu().to(torch.float64).numpy().copy(),
        "W_head": model.head.weight.detach().cpu().to(torch.float64).numpy().copy(),
        "b_head": None
        if model.head.bias is None
        else model.head.bias.detach().cpu().to(torch.float64).numpy().copy(),
    }


# ---------------------------------------------------------------------------
# Gauge Canonicalization & Trunk Alignment (Theorem 3 + Git Re-Basin)
# ---------------------------------------------------------------------------


def canonical_balance_mlp(
    weights: Sequence[ArrayLike],
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
    tol: float = 1e-13,
    max_iter: int = 200,
    dead_tol: float = 0.0,
    activation: str = "relu",
    negative_slope: float = 0.01,
) -> Dict[str, Any]:
    """Grounded Graph-Laplacian canonical balancing (Theorem 3a)."""
    w_list, b_list, dims = _normalize_weights_biases(weights, biases)
    n_layers = len(w_list)
    act = str(activation).lower()

    def _phi_scalar(val: float) -> float:
        if act == "leaky_relu":
            return val if val > 0.0 else float(negative_slope) * val
        return val if val > 0.0 else 0.0

    if n_layers == 1:
        w0 = w_list[0].copy()
        fro0 = float(np.linalg.norm(w0, ord="fro"))
        denom = fro0 if fro0 > 0.0 else 1.0
        w_hat0 = w0 / denom
        b_bal = [b_list[0].copy() if b_list[0] is not None else None] if b_list is not None else None
        b_hat = [b_list[0] / denom if b_list[0] is not None else None] if b_list is not None else None
        return {
            "W_bal": [w0],
            "W_hat": [w_hat0],
            "b_bal": b_bal,
            "b_hat": b_hat,
            "u_star": [],
            "D_star": [],
            "fro_norms": [fro0],
            "scale_product": fro0,
            "alive_masks": [],
            "n_dead": 0,
            "n_iter": 0,
            "max_imbalance": 0.0,
            "converged": True,
            "dims": dims,
        }

    w_work = [w.copy() for w in w_list]
    b_work: Optional[List[Optional[np.ndarray]]] = (
        None if b_list is None else [None if b is None else b.copy() for b in b_list]
    )
    alive_masks = [np.ones(dims[l], dtype=bool) for l in range(1, n_layers)]
    changed = True
    while changed:
        changed = False
        for h in range(n_layers - 1):
            r_norms = np.linalg.norm(w_work[h], axis=1)
            c_norms = np.linalg.norm(w_work[h + 1], axis=0)
            new_alive = alive_masks[h] & (r_norms > dead_tol) & (c_norms > dead_tol)
            newly_dead = alive_masks[h] & ~new_alive
            if np.any(newly_dead):
                if b_work is not None and b_work[h] is not None and act in {"relu", "leaky_relu"}:
                    for i in np.flatnonzero(newly_dead):
                        if r_norms[i] <= dead_tol and c_norms[i] > dead_tol:
                            phi_b = _phi_scalar(float(b_work[h][i]))
                            if phi_b != 0.0:
                                if b_work[h + 1] is None:
                                    b_work[h + 1] = np.zeros(
                                        w_work[h + 1].shape[0], dtype=np.float64
                                    )
                                b_work[h + 1] = b_work[h + 1] + w_work[h + 1][:, i] * phi_b
                    b_work[h][newly_dead] = 0.0
                alive_masks[h] = new_alive
                w_work[h][newly_dead, :] = 0.0
                w_work[h + 1][:, newly_dead] = 0.0
                changed = True

    n_dead = int(sum(int(np.sum(~m)) for m in alive_masks))

    nz_masks = [np.abs(w) > 0.0 for w in w_work]
    log_w2 = []
    for w, m in zip(w_work, nz_masks):
        lw = np.full(w.shape, -np.inf, dtype=np.float64)
        lw[m] = 2.0 * np.log(np.abs(w[m]))
        log_w2.append(lw)

    u_all = [np.zeros(d, dtype=np.float64) for d in dims]

    def _update_hidden_layer(l_idx: int) -> float:
        alive = alive_masks[l_idx - 1]
        if not np.any(alive):
            return 0.0
        in_arg = log_w2[l_idx - 1] - 2.0 * u_all[l_idx - 1][None, :]
        log_r_base = _logsumexp_rows(in_arg, nz_masks[l_idx - 1])
        out_arg = (log_w2[l_idx] + 2.0 * u_all[l_idx + 1][:, None]).T
        log_c_base = _logsumexp_rows(out_arg, nz_masks[l_idx].T)
        valid = alive & np.isfinite(log_r_base) & np.isfinite(log_c_base)
        if not np.any(valid):
            return 0.0
        u_new = 0.25 * (log_c_base[valid] - log_r_base[valid])
        delta = float(np.max(np.abs(u_new - u_all[l_idx][valid])))
        u_all[l_idx][valid] = u_new
        return delta

    def _compute_max_imbalance() -> float:
        max_imb = 0.0
        for l_idx in range(1, n_layers):
            alive = alive_masks[l_idx - 1]
            if not np.any(alive):
                continue
            in_arg = log_w2[l_idx - 1] - 2.0 * u_all[l_idx - 1][None, :]
            log_r = _logsumexp_rows(in_arg, nz_masks[l_idx - 1]) + 2.0 * u_all[l_idx]
            out_arg = (log_w2[l_idx] + 2.0 * u_all[l_idx + 1][:, None]).T
            log_c = _logsumexp_rows(out_arg, nz_masks[l_idx].T) - 2.0 * u_all[l_idx]
            valid = alive & np.isfinite(log_r) & np.isfinite(log_c)
            if np.any(valid):
                imb = float(np.max(0.5 * np.abs(log_c[valid] - log_r[valid])))
                if imb > max_imb:
                    max_imb = imb
        return max_imb

    converged = False
    n_iter = 0
    max_imbalance = _compute_max_imbalance()
    if max_imbalance <= tol:
        converged = True
    else:
        for it in range(1, max_iter + 1):
            n_iter = it
            max_du = 0.0
            for l_idx in range(1, n_layers):
                du = _update_hidden_layer(l_idx)
                if du > max_du:
                    max_du = du
            for l_idx in range(n_layers - 2, 0, -1):
                du = _update_hidden_layer(l_idx)
                if du > max_du:
                    max_du = du
            max_imbalance = _compute_max_imbalance()
            if max_imbalance <= tol and max_du <= tol:
                converged = True
                break

    u_star = [u_all[l].copy() for l in range(1, n_layers)]
    d_star = [np.exp(u) for u in u_star]

    w_bal: List[np.ndarray] = []
    w_hat: List[np.ndarray] = []
    fro_norms: List[float] = []
    for l_idx in range(n_layers):
        u_out = u_all[l_idx + 1]
        u_in = u_all[l_idx]
        w_b = np.zeros_like(w_work[l_idx])
        m = nz_masks[l_idx]
        if np.any(m):
            log_scale = u_out[:, None] - u_in[None, :]
            mag = np.exp(np.log(np.abs(w_work[l_idx][m])) + log_scale[m])
            w_b[m] = np.sign(w_work[l_idx][m]) * mag
        fro = float(np.linalg.norm(w_b, ord="fro"))
        denom = fro if fro > 0.0 else 1.0
        w_bal.append(w_b)
        w_hat.append(w_b / denom)
        fro_norms.append(fro)

    scale_product = 1.0
    for fn in fro_norms:
        scale_product *= fn

    b_bal: Optional[List[Optional[np.ndarray]]] = None
    b_hat: Optional[List[Optional[np.ndarray]]] = None
    if b_work is not None:
        b_bal = []
        b_hat = []
        cum_norm = 1.0
        for l_idx in range(n_layers):
            fn = fro_norms[l_idx]
            cum_norm *= fn if fn > 0.0 else 1.0
            b_orig = b_work[l_idx]
            if b_orig is None:
                b_bal.append(None)
                b_hat.append(None)
            else:
                if l_idx < n_layers - 1:
                    bb = d_star[l_idx] * b_orig
                    dead_mask = ~alive_masks[l_idx]
                    if np.any(dead_mask):
                        bb = bb.copy()
                        bb[dead_mask] = 0.0
                else:
                    bb = b_orig.copy()
                b_bal.append(bb)
                b_hat.append(bb / cum_norm)

    return {
        "W_bal": w_bal,
        "W_hat": w_hat,
        "b_bal": b_bal,
        "b_hat": b_hat,
        "u_star": u_star,
        "D_star": d_star,
        "fro_norms": fro_norms,
        "scale_product": float(scale_product),
        "alive_masks": alive_masks,
        "n_dead": n_dead,
        "n_iter": n_iter,
        "max_imbalance": float(max_imbalance),
        "converged": bool(converged),
        "dims": dims,
    }


def _apply_perms_to_network(
    w_list: List[np.ndarray],
    b_list: Optional[List[Optional[np.ndarray]]],
    perms: List[np.ndarray],
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]]]:
    n_layers = len(w_list)
    dims = (w_list[0].shape[1],) + tuple(w.shape[0] for w in w_list)
    p_all = [np.arange(dims[0], dtype=np.int64)] + perms + [np.arange(dims[n_layers], dtype=np.int64)]
    w_out = [w_list[l][p_all[l + 1], :][:, p_all[l]].copy() for l in range(n_layers)]
    b_out = None
    if b_list is not None:
        b_out = [
            None if b_list[l] is None else b_list[l][p_all[l + 1]].copy()
            for l in range(n_layers)
        ]
    return w_out, b_out


def align_networks_gauge(
    weights_a: Sequence[ArrayLike],
    weights_b: Sequence[ArrayLike],
    biases_a: Optional[Sequence[Optional[ArrayLike]]] = None,
    biases_b: Optional[Sequence[Optional[ArrayLike]]] = None,
    max_iter: int = 50,
    n_restarts: int = 10,
    seed: int = 0,
    bias_weight: float = 1.0,
    tol: float = 1e-13,
    trunk_only: bool = False,
) -> Dict[str, Any]:
    """Git Re-Basin / Gauge-Aligned permutation matching modulo G_full."""
    canon_a = canonical_balance_mlp(weights_a, biases_a, tol=tol)
    canon_b = canonical_balance_mlp(weights_b, biases_b, tol=tol)
    if canon_a["dims"] != canon_b["dims"]:
        raise ValueError(f"Architecture mismatch: {canon_a['dims']} vs {canon_b['dims']}.")

    wa = canon_a["W_hat"]
    wb = canon_b["W_hat"]
    dims = canon_a["dims"]
    n_layers = len(wa)
    n_hidden = n_layers - 1
    n_match_layers = (n_layers - 1) if (trunk_only and n_layers > 1) else n_layers
    use_biases = (canon_a["b_hat"] is not None) and (canon_b["b_hat"] is not None)
    ba = canon_a["b_hat"] if use_biases else None
    bb = canon_b["b_hat"] if use_biases else None

    def _score_perms(perms: List[np.ndarray]) -> float:
        p_all = [np.arange(dims[0], dtype=np.int64)] + perms + [np.arange(dims[n_layers], dtype=np.int64)]
        score = 0.0
        for l_idx in range(n_match_layers):
            wb_p = wb[l_idx][p_all[l_idx + 1], :][:, p_all[l_idx]]
            score += float(np.sum(wa[l_idx] * wb_p))
            if use_biases and ba is not None and bb is not None:
                if ba[l_idx] is not None and bb[l_idx] is not None and l_idx < n_layers - 1:
                    score += float(bias_weight * np.sum(ba[l_idx] * bb[l_idx][p_all[l_idx + 1]]))
        return score

    def _update_layer(
        l_idx: int, p_all: List[np.ndarray], use_in: bool = True, use_out: bool = True
    ) -> bool:
        d = dims[l_idx]
        eff_use_out = use_out and not (trunk_only and l_idx == n_layers - 1)
        sim = np.zeros((d, d), dtype=np.float64)
        if use_in:
            wb_in = wb[l_idx - 1][:, p_all[l_idx - 1]]
            sim += wa[l_idx - 1] @ wb_in.T
        if eff_use_out:
            wb_out = wb[l_idx][p_all[l_idx + 1], :]
            sim += wa[l_idx].T @ wb_out
        if use_biases and ba is not None and bb is not None:
            if ba[l_idx - 1] is not None and bb[l_idx - 1] is not None:
                sim += float(bias_weight) * np.outer(ba[l_idx - 1], bb[l_idx - 1])
        _, col_ind = linear_sum_assignment(-sim)
        changed = not np.array_equal(p_all[l_idx], col_ind)
        p_all[l_idx] = col_ind.astype(np.int64, copy=True)
        return changed

    rng = np.random.default_rng(seed)
    best_perms = [np.arange(dims[l], dtype=np.int64) for l in range(1, n_layers)]
    best_score = _score_perms(best_perms) if n_hidden >= 0 else 0.0

    if n_hidden > 0:
        total_restarts = max(1, int(n_restarts))
        for r_idx in range(total_restarts):
            p_all = (
                [np.arange(dims[0], dtype=np.int64)]
                + [np.arange(dims[l], dtype=np.int64) for l in range(1, n_layers)]
                + [np.arange(dims[n_layers], dtype=np.int64)]
            )

            if r_idx == 0:
                for l_idx in range(1, n_layers):
                    use_o = False if trunk_only else (l_idx == n_layers - 1)
                    _update_layer(l_idx, p_all, use_in=True, use_out=use_o)
            elif r_idx == 1 and not trunk_only:
                for l_idx in range(n_layers - 1, 0, -1):
                    _update_layer(l_idx, p_all, use_in=(l_idx == 1), use_out=True)
            elif (trunk_only and r_idx >= 2) or (not trunk_only and r_idx >= 3):
                for l_idx in range(1, n_layers):
                    p_all[l_idx] = rng.permutation(dims[l_idx])

            for _ in range(max_iter):
                order = list(range(1, n_layers))
                if (trunk_only and r_idx >= 2) or (not trunk_only and r_idx >= 3):
                    rng.shuffle(order)
                any_changed = False
                for l_idx in order:
                    if _update_layer(l_idx, p_all, use_in=True, use_out=True):
                        any_changed = True
                if not any_changed:
                    break

            cand_perms = [p.copy() for p in p_all[1:n_layers]]
            cand_score = _score_perms(cand_perms)
            if cand_score > best_score:
                best_score = cand_score
                best_perms = cand_perms

    w_hat_b_aligned, b_hat_b_aligned = _apply_perms_to_network(wb, bb, best_perms)
    w_b_raw, b_b_raw, _ = _normalize_weights_biases(weights_b, biases_b)
    w_b_permuted, b_b_permuted = _apply_perms_to_network(w_b_raw, b_b_raw, best_perms)

    cosine_per_layer: List[float] = []
    dot_total = 0.0
    na_sq = 0.0
    nb_sq = 0.0
    for l_idx in range(n_match_layers):
        d_l = float(np.sum(wa[l_idx] * w_hat_b_aligned[l_idx]))
        a_l = float(np.sum(wa[l_idx] * wa[l_idx]))
        b_l = float(np.sum(w_hat_b_aligned[l_idx] * w_hat_b_aligned[l_idx]))
        denom = math.sqrt(a_l * b_l)
        cosine_per_layer.append(d_l / denom if denom > 0.0 else 0.0)
        dot_total += d_l
        na_sq += a_l
        nb_sq += b_l
    global_denom = math.sqrt(na_sq * nb_sq)
    cosine_sim = dot_total / global_denom if global_denom > 0.0 else 0.0

    cosine_with_bias: Optional[float] = None
    if use_biases and ba is not None and b_hat_b_aligned is not None:
        dot_b = dot_total
        na_b = na_sq
        nb_b = nb_sq
        for l_idx in range(n_match_layers):
            if ba[l_idx] is not None and b_hat_b_aligned[l_idx] is not None:
                dot_b += float(np.sum(ba[l_idx] * b_hat_b_aligned[l_idx]))
                na_b += float(np.sum(ba[l_idx] * ba[l_idx]))
                nb_b += float(np.sum(b_hat_b_aligned[l_idx] * b_hat_b_aligned[l_idx]))
        den_b = math.sqrt(na_b * nb_b)
        cosine_with_bias = dot_b / den_b if den_b > 0.0 else 0.0

    return {
        "perms": best_perms,
        "trunk_only": bool(trunk_only),
        "W_hat_a": wa,
        "b_hat_a": ba,
        "W_hat_b_aligned": w_hat_b_aligned,
        "b_hat_b_aligned": b_hat_b_aligned,
        "W_b_permuted": w_b_permuted,
        "b_b_permuted": b_b_permuted,
        "cosine_per_layer": cosine_per_layer,
        "cosine_sim": float(cosine_sim),
        "cosine_sim_with_bias": None if cosine_with_bias is None else float(cosine_with_bias),
        "objective": float(best_score),
        "dims": dims,
    }


__all__ = [
    "HOMOGENEOUS_ACTIVATIONS",
    "SMOOTH_ACTIVATIONS",
    "SUPPORTED_ACTIVATIONS",
    "RMSNorm",
    "SmallMLP",
    "PreRMSNormResBlock",
    "SmallResMLP",
    "PreRMSNormTransformerBlock",
    "SmallTransformer",
    "extract_sequential_linear_chain",
    "extract_resmlp_blocks",
    "extract_nn_transformer_blocks",
    "extract_transformer_blocks",
    "canonical_balance_mlp",
    "align_networks_gauge",
]
