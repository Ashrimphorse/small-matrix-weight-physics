"""Self-contained MIT-licensed model, gauge, and extraction helpers for ``concept_instantiation``.

MIT Attribution Notice:
    Ported from:
      - ``posthoc-concept-extraction`` (``concept_extraction`` v0.1.0,
        ``src/concept_extraction/_compat.py`` and ``src/concept_extraction/operators.py``),
        Copyright (c) 2026 Post-Hoc Concept Extraction Contributors, MIT License.
      - ``small-matrix-weight-physics`` (https://github.com/Ashrimphorse/small-matrix-weight-physics,
        ``src/small_matrix_rmt/adapters.py`` and ``src/small_matrix_rmt/gauge.py``),
        Copyright (c) 2026 Small-Matrix Weight Physics Contributors, MIT License.

Bundling this minimal subset removes all runtime dependencies on both
``concept_extraction`` and ``small_matrix_rmt`` so ``concept_instantiation``
installs and executes 100% standalone.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

ArrayLike = Union[np.ndarray, torch.Tensor]
_EPS = 1e-12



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


# ---------------------------------------------------------------------------
# Bundled concept_extraction v0.1.0 Operators (MIT)
# ---------------------------------------------------------------------------


def _to_f64_np(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return np.asarray(x, dtype=np.float64).copy()


def _check_finite(name: str, val: Union[float, np.ndarray]) -> None:
    arr = np.asarray(val, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite value encountered in {name}.")


def _haar_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Q ~ Haar(O(n)) in float64 via Mezzadri QR correction."""
    if n <= 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.array([[1.0 if rng.random() >= 0.5 else -1.0]], dtype=np.float64)
    g = rng.standard_normal((n, n))
    q, r = np.linalg.qr(g)
    d = np.diag(r)
    signs = np.where(d >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _haar_stiefel(r: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Q ~ Haar(St(r, d)) of shape (d, r) with Q^T Q = I_r (d >= r)."""
    if r > d:
        raise ValueError(f"Stiefel manifold St(r={r}, d={d}) requires d >= r.")
    if r == 0:
        return np.zeros((d, 0), dtype=np.float64)
    g = rng.standard_normal((d, r))
    q, r_mat = np.linalg.qr(g, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _polar_retract(x: np.ndarray) -> np.ndarray:
    """Exact polar factor U V^T from thin SVD (closest semi-orthogonal matrix)."""
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def _prepare_unit_layer1_list(
    W_list: Sequence[Union[ArrayLike, nn.Module]],
    canonical_balance: bool = False,
    bias_list: Optional[Sequence[Optional[ArrayLike]]] = None,
) -> List[np.ndarray]:
    """Convert Layer-1 matrices/models to unit-Frobenius float64 matrices.

    If elements are ``nn.Module`` instances and ``canonical_balance=True``, applies
    exact Theorem 3 ``canonical_balance_mlp`` before taking ``W_hat[0]``.
    """
    if len(W_list) == 0:
        raise ValueError("W_list must be non-empty.")
    out: List[np.ndarray] = []
    for idx, item in enumerate(W_list):
        if isinstance(item, nn.Module):
            ws, bs, act_name, neg_slope = extract_sequential_linear_chain(item)
            ws_np = [_to_f64_np(w) for w in ws]
            bs_np = None if bs is None else [None if b is None else _to_f64_np(b) for b in bs]
            if canonical_balance and len(ws_np) >= 2:
                cb = canonical_balance_mlp(
                    ws_np,
                    biases=bs_np,
                    activation=(act_name or "relu"),
                    negative_slope=neg_slope,
                )
                w1 = _to_f64_np(cb["W_hat"][0])
            else:
                w1 = ws_np[0]
        else:
            w1 = _to_f64_np(item)
            if w1.ndim != 2:
                raise ValueError(f"Expected 2D Layer-1 matrix at index {idx}, got {w1.shape}.")
        nrm = float(np.linalg.norm(w1, "fro"))
        if nrm <= _EPS:
            raise ValueError(f"Layer-1 matrix at index {idx} has near-zero Frobenius norm.")
        out.append(w1 / nrm)
    _ = bias_list
    return out


def to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/torch objects to JSON-safe Python scalars/lists."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_json_safe(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return to_json_safe(obj.detach().cpu().tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered for JSON export: {val}")
        return val
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def participation_ratio(M_or_s: ArrayLike, is_singular_values: bool = False) -> float:
    """Compute effective rank (participation ratio) PR = (sum s_i^2)^2 / sum s_i^4."""
    arr = _to_f64_np(M_or_s)
    if is_singular_values or arr.ndim == 1:
        s = arr.ravel()
    else:
        s = np.linalg.svd(arr, compute_uv=False)
    e = s * s
    denom = float(np.sum(e * e))
    if denom <= 1e-30:
        return 0.0
    return float((np.sum(e) ** 2) / denom)


def spectral_kappa2(W: ArrayLike) -> float:
    """Compute v0.1.1 Law-1 condition metric kappa_2(W) = min(m, n) / PR(W)."""
    w = _to_f64_np(W)
    pr = participation_ratio(w)
    if pr <= 1e-30:
        return float("inf")
    return float(min(w.shape) / pr)


def gavish_donoho_rank(W: ArrayLike) -> int:
    """Gavish-Donoho (2014) optimal hard threshold for singular values (unknown noise)."""
    w = _to_f64_np(W)
    m, n = w.shape
    s = np.linalg.svd(w, compute_uv=False)
    if s.size == 0 or s[0] <= 1e-30:
        return 0
    beta = min(m, n) / max(m, n)
    omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
    tau = omega * float(np.median(s))
    return int(max(1, np.sum(s > tau)))


def free_prob_bulk_edge(M: int, alpha: float) -> Dict[str, Any]:
    """Exact Voiculescu free-probability spectral edge for (1/M) sum_m P_m (Theorem 1b).

    For M freely independent Bernoulli(alpha) projections:
        lambda_+^{free}(M, alpha) = (1 + (M-2)alpha + 2 sqrt((M-1) alpha (1-alpha))) / M
        lambda_-^{free}(M, alpha) = (1 + (M-2)alpha - 2 sqrt((M-1) alpha (1-alpha))) / M
        delta_gap(M, alpha)       = (sqrt((M-1)(1-alpha)) - sqrt(alpha))^2 / M  (for alpha < 1 - 1/M)
    """
    if M < 2:
        raise ValueError(f"M must be >= 2, got {M}.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}.")
    rad = math.sqrt(max(0.0, (M - 1) * alpha * (1.0 - alpha)))
    lam_plus_bulk = (1.0 + (M - 2) * alpha + 2.0 * rad) / M
    lam_minus_bulk = max(0.0, (1.0 + (M - 2) * alpha - 2.0 * rad) / M)
    atom_0 = max(0.0, 1.0 - M * alpha)
    atom_1 = max(0.0, M * alpha - (M - 1))
    has_gap = alpha < (1.0 - 1.0 / M)
    diff = math.sqrt(max(0.0, (M - 1) * (1.0 - alpha))) - math.sqrt(max(0.0, alpha))
    delta_gap = (diff * diff) / M if has_gap else 0.0
    m_crit = int(math.ceil(1.0 / max(1.0 - alpha, 1e-15))) if alpha < 1.0 else None
    # Effective upper edge including any atom at 1 when alpha > 1 - 1/M
    lam_max_free = 1.0 if atom_1 > 0.0 else lam_plus_bulk
    return {
        "M": int(M),
        "alpha": float(alpha),
        "lambda_plus": float(lam_plus_bulk),
        "lambda_minus": float(lam_minus_bulk),
        "lambda_max_free": float(lam_max_free),
        "delta_gap": float(delta_gap),
        "atom_at_0": float(atom_0),
        "atom_at_1": float(atom_1),
        "has_gap": bool(has_gap),
        "m_crit": m_crit,
    }


def _sequential_deflated_null(
    M_list: List[np.ndarray],
    M_bar: np.ndarray,
    n_null: int = 64,
    z_stop: float = 2.5,
    seed: int = 0,
    max_rank: Optional[int] = None,
) -> Dict[str, Any]:
    """Sequential DeflatedNull rank selection on symmetric PSD matrices (stage1_theory.md §1.2)."""
    rng = np.random.default_rng(seed)
    M = len(M_list)
    d_in = M_bar.shape[0]
    evals, evecs = np.linalg.eigh(0.5 * (M_bar + M_bar.T))
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    evecs = evecs[:, order]

    limit = d_in if max_rank is None else min(d_in, int(max_rank))
    null_means: List[float] = []
    null_stds: List[float] = []
    z_scores: List[float] = []
    r_hat = 0

    for k in range(limit):
        rem = d_in - k
        if rem <= 1:
            break
        C = evecs[:, k:]  # (d_in, rem), exact orthonormal basis for Pi_{<k}^perp
        # Symmetrized restricted matrices inside Pi_{<k}^perp
        M_rem = [0.5 * ((C.T @ Mm @ C) + (C.T @ Mm @ C).T) for Mm in M_list]
        base = M_rem[0]
        null_max = np.empty(n_null, dtype=np.float64)
        for b in range(n_null):
            acc = base.copy()
            for m in range(1, M):
                rb = _haar_orthogonal(rem, rng)
                acc = acc + rb @ M_rem[m] @ rb.T
            acc *= 1.0 / M
            # Only top eigenvalue needed
            null_max[b] = float(np.linalg.eigvalsh(0.5 * (acc + acc.T))[-1])
        mu = float(np.mean(null_max))
        sd = float(np.std(null_max, ddof=1)) if n_null > 1 else 0.0
        z = (float(evals[k]) - mu) / max(sd, 0.01)
        null_means.append(mu)
        null_stds.append(sd)
        z_scores.append(z)
        if float(evals[k]) <= mu + z_stop * max(sd, 0.01):
            break
        r_hat = k + 1

    return {
        "r_hat": int(r_hat),
        "evals": evals,
        "evecs": evecs,
        "null_means": null_means,
        "null_stds": null_stds,
        "z_scores": z_scores,
    }


def _resolve_r_list(
    W_hat_list: List[np.ndarray],
    r_list: Optional[Union[int, str, Sequence[int]]],
) -> List[int]:
    M = len(W_hat_list)
    if r_list is None:
        return [
            int(max(1, min(min(w.shape), math.ceil(participation_ratio(w)))))
            for w in W_hat_list
        ]
    if isinstance(r_list, str):
        mode = r_list.lower()
        if mode == "gd":
            return [int(max(1, min(min(w.shape), gavish_donoho_rank(w)))) for w in W_hat_list]
        if mode == "sv15":
            out: List[int] = []
            for w in W_hat_list:
                s = np.linalg.svd(w, compute_uv=False)
                cap = max(1, min(w.shape) - 1)
                if s.size == 0 or s[0] <= 1e-30:
                    out.append(1)
                else:
                    cnt = int(np.sum(s > 0.15 * s[0]))
                    out.append(int(max(1, min(cap, cnt))))
            return out
        if mode == "energy95":
            out = []
            for w in W_hat_list:
                s = np.linalg.svd(w, compute_uv=False)
                cap = max(1, min(w.shape) - 1)
                e = s * s
                tot = float(np.sum(e))
                if tot <= 1e-30:
                    out.append(1)
                else:
                    cs = np.cumsum(e) / tot
                    idx = int(np.searchsorted(cs, 0.95, side="left")) + 1
                    out.append(int(max(1, min(cap, idx))))
            return out
        raise ValueError(f"Unknown r_list mode: {r_list!r}")
    if isinstance(r_list, (int, np.integer)):
        return [int(r_list)] * M
    if len(r_list) != M:
        raise ValueError(f"r_list length {len(r_list)} does not match W_list length {M}.")
    return [int(r) for r in r_list]


def grassmann_proj_mean(
    W_list: Sequence[Union[ArrayLike, nn.Module]],
    r_list: Optional[Union[int, str, Sequence[int]]] = None,
    r_out: Optional[int] = None,
    use_deflated_null: bool = True,
    n_null: int = 64,
    z_stop: float = 2.5,
    seed: int = 0,
    canonical_balance: bool = True,
) -> Dict[str, Any]:
    """Engine A Primary (M >= 3 & Active-Nuisance): GrassmannCore-ProjMean (Theorems 1a-1c).

    100% invariant to left O(d), intra-concept O(r), and nuisance amplitude ratio gamma.
    """
    W_hat_list = _prepare_unit_layer1_list(W_list, canonical_balance=canonical_balance)
    M = len(W_hat_list)
    if M < 2:
        raise ValueError("grassmann_proj_mean requires M >= 2 models.")
    d_in = W_hat_list[0].shape[1]
    ranks = _resolve_r_list(W_hat_list, r_list)

    P_list: List[np.ndarray] = []
    for w, r_m in zip(W_hat_list, ranks):
        if w.shape[1] != d_in:
            raise ValueError("All Layer-1 matrices must share identical d_in.")
        r_clamped = max(1, min(r_m, min(w.shape)))
        _, _, vt = np.linalg.svd(w, full_matrices=False)
        vr = vt[:r_clamped].T  # (d_in, r_m)
        pm = vr @ vr.T
        P_list.append(0.5 * (pm + pm.T))

    P_bar = sum(P_list) / float(M)
    P_bar = 0.5 * (P_bar + P_bar.T)

    if use_deflated_null:
        dn = _sequential_deflated_null(
            P_list, P_bar, n_null=n_null, z_stop=z_stop, seed=seed, max_rank=d_in
        )
        evals, evecs, r_hat = dn["evals"], dn["evecs"], dn["r_hat"]
        null_means, null_stds, z_scores = dn["null_means"], dn["null_stds"], dn["z_scores"]
    else:
        evals, evecs = np.linalg.eigh(P_bar)
        order = np.argsort(evals)[::-1]
        evals = np.clip(evals[order], 0.0, None)
        evecs = evecs[:, order]
        alpha_est = float(np.mean(ranks) / d_in)
        edge = free_prob_bulk_edge(M, min(max(alpha_est, 0.0), 1.0))
        r_hat = int(np.sum(evals > edge["lambda_plus"] + 1e-6))
        null_means, null_stds, z_scores = [], [], []

    r_sel = r_hat if r_out is None else max(0, min(int(r_out), d_in))
    U0_hat = evecs[:, :r_sel].T.copy()  # (r_sel, d_in)
    cliff = float(evals[r_sel - 1] - evals[r_sel]) if 0 < r_sel < d_in else 0.0
    _check_finite("grassmann_proj_mean.P_bar", P_bar)

    return {
        "U0_hat": U0_hat,
        "r_hat": int(r_hat),
        "r_used": int(r_sel),
        "ranks": ranks,
        "evals": evals,
        "evecs": evecs,
        "P_bar": P_bar,
        "P_list": P_list,
        "W_hat_list": W_hat_list,
        "null_means": null_means,
        "null_stds": null_stds,
        "z_scores": z_scores,
        "spectral_cliff": cliff,
    }


def grassmann_spec_gram(
    W_list: Sequence[Union[ArrayLike, nn.Module]],
    r_out: Optional[int] = None,
    use_deflated_null: bool = True,
    n_null: int = 64,
    z_stop: float = 2.5,
    seed: int = 0,
    canonical_balance: bool = True,
) -> Dict[str, Any]:
    """Engine A Primary (Clean Weak-Nuisance M=2): GrassmannCore-SpecGram (Def 1)."""
    W_hat_list = _prepare_unit_layer1_list(W_list, canonical_balance=canonical_balance)
    M = len(W_hat_list)
    if M < 2:
        raise ValueError("grassmann_spec_gram requires M >= 2 models.")
    d_in = W_hat_list[0].shape[1]

    G_list: List[np.ndarray] = []
    for w in W_hat_list:
        if w.shape[1] != d_in:
            raise ValueError("All Layer-1 matrices must share identical d_in.")
        s_max = float(np.linalg.svd(w, compute_uv=False)[0])
        if s_max <= _EPS:
            raise ValueError("Zero spectral norm encountered in grassmann_spec_gram.")
        gm = (w.T @ w) / (s_max * s_max)
        G_list.append(0.5 * (gm + gm.T))

    G_bar = sum(G_list) / float(M)
    G_bar = 0.5 * (G_bar + G_bar.T)

    if use_deflated_null:
        dn = _sequential_deflated_null(
            G_list, G_bar, n_null=n_null, z_stop=z_stop, seed=seed, max_rank=d_in
        )
        evals, evecs, r_hat = dn["evals"], dn["evecs"], dn["r_hat"]
        null_means, null_stds, z_scores = dn["null_means"], dn["null_stds"], dn["z_scores"]
    else:
        evals, evecs = np.linalg.eigh(G_bar)
        order = np.argsort(evals)[::-1]
        evals = np.clip(evals[order], 0.0, None)
        evecs = evecs[:, order]
        r_hat = int(max(1, min(d_in, math.ceil(participation_ratio(np.sqrt(np.clip(evals, 0.0, None)), is_singular_values=True)))))
        null_means, null_stds, z_scores = [], [], []

    r_sel = r_hat if r_out is None else max(0, min(int(r_out), d_in))
    U0_hat = evecs[:, :r_sel].T.copy()
    cliff = float(evals[r_sel - 1] - evals[r_sel]) if 0 < r_sel < d_in else 0.0
    _check_finite("grassmann_spec_gram.G_bar", G_bar)

    return {
        "U0_hat": U0_hat,
        "r_hat": int(r_hat),
        "r_used": int(r_sel),
        "evals": evals,
        "evecs": evecs,
        "G_bar": G_bar,
        "G_list": G_list,
        "W_hat_list": W_hat_list,
        "null_means": null_means,
        "null_stds": null_stds,
        "z_scores": z_scores,
        "spectral_cliff": cliff,
    }


def subspace_overlap(U_hat: ArrayLike, U_true: ArrayLike) -> float:
    """Exact Grassmannian subspace overlap (1/r) ||Q_hat^T Q_true||_F^2 in [0, 1].

    Inputs have shape (r, d_in) with rows spanning the subspaces.
    """
    a = _to_f64_np(U_hat)
    b = _to_f64_np(U_true)
    if a.size == 0 or b.size == 0 or a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0
    qa, _ = np.linalg.qr(a.T, mode="reduced")
    qb, _ = np.linalg.qr(b.T, mode="reduced")
    denom = float(min(qa.shape[1], qb.shape[1]))
    if denom == 0.0:
        return 0.0
    return float(np.sum((qa.T @ qb) ** 2) / denom)


def compile_proj_core(
    W_ref: ArrayLike,
    U0_hat: ArrayLike,
    target_norm: Optional[Union[float, str]] = None,
) -> np.ndarray:
    """Mode A1: Cone-preserving projected core W_ref (U0_hat^T U0_hat)."""
    w = _to_f64_np(W_ref)
    u = _to_f64_np(U0_hat)
    if u.ndim != 2:
        raise ValueError(f"U0_hat must be 2D (r, d_in), got {u.shape}.")
    if u.shape[0] == 0:
        return np.zeros_like(w)
    # Orthonormalize rows defensively
    q, _ = np.linalg.qr(u.T, mode="reduced")
    out = w @ (q @ q.T)
    if target_norm is not None:
        t_nrm = math.sqrt(2.0 * w.shape[0]) if target_norm == "kaiming" else float(target_norm)
        cur = float(np.linalg.norm(out, "fro"))
        if cur > _EPS:
            out = out * (t_nrm / cur)
    return out


def compile_etf_core(
    U0_hat: ArrayLike,
    d_out: int,
    seed: int = 0,
    target_norm: Optional[Union[float, str]] = "kaiming",
) -> np.ndarray:
    """Mode A2: Antithetic tight-frame compilation F_anti U0_hat (kappa_2 = 1.000 on span)."""
    u = _to_f64_np(U0_hat)
    if u.ndim != 2:
        raise ValueError(f"U0_hat must be 2D (r, d_in), got {u.shape}.")
    r, d_in = u.shape
    if r == 0:
        return np.zeros((d_out, d_in), dtype=np.float64)
    q_u, _ = np.linalg.qr(u.T, mode="reduced")  # (d_in, r)
    u_orth = q_u.T  # (r, d_in)
    rng = np.random.default_rng(seed)

    if d_out >= 2 * r:
        half = d_out // 2
        q_f = _haar_stiefel(r, half, rng)  # (half, r)
        f_anti = np.vstack([q_f, -q_f]) / math.sqrt(2.0)
        if f_anti.shape[0] < d_out:
            pad = np.zeros((d_out - f_anti.shape[0], r), dtype=np.float64)
            f_anti = np.vstack([f_anti, pad])
    else:
        g = rng.standard_normal((d_out, r))
        f_anti = _polar_retract(g)

    out = f_anti @ u_orth
    if target_norm is not None:
        t_nrm = math.sqrt(2.0 * d_out) if target_norm == "kaiming" else float(target_norm)
        cur = float(np.linalg.norm(out, "fro"))
        if cur > _EPS:
            out = out * (t_nrm / cur)
    return out


def naive_avg_baseline(
    W_list: Sequence[Union[ArrayLike, nn.Module]],
    canonical_balance: bool = True,
    target_norm: Optional[Union[float, str]] = None,
) -> np.ndarray:
    """Canonical unit-norm naive weight average (1/M) sum_m W_hat_m."""
    w_hat = _prepare_unit_layer1_list(W_list, canonical_balance=canonical_balance)
    out = sum(w_hat) / float(len(w_hat))
    if target_norm is not None:
        t_nrm = math.sqrt(2.0 * out.shape[0]) if target_norm == "kaiming" else float(target_norm)
        cur = float(np.linalg.norm(out, "fro"))
        if cur > _EPS:
            out = out * (t_nrm / cur)
    return out


def svd_naive_avg_raw(
    W_list: Sequence[Union[ArrayLike, nn.Module]],
    r: int,
    canonical_balance: bool = True,
    target_norm: Optional[Union[float, str]] = None,
) -> np.ndarray:
    """Raw rank-r truncated SVD of NaiveAvg: U_{:r} Sigma_{:r} V_{:r}^T."""
    w_bar = naive_avg_baseline(W_list, canonical_balance=canonical_balance, target_norm=None)
    u, s, vt = np.linalg.svd(w_bar, full_matrices=False)
    rr = max(1, min(int(r), len(s)))
    out = (u[:, :rr] * s[:rr][None, :]) @ vt[:rr, :]
    if target_norm is not None:
        t_nrm = math.sqrt(2.0 * out.shape[0]) if target_norm == "kaiming" else float(target_norm)
        cur = float(np.linalg.norm(out, "fro"))
        if cur > _EPS:
            out = out * (t_nrm / cur)
    return out


def svd_naive_avg_proj(
    W_list: Sequence[Union[ArrayLike, nn.Module]],
    r: int,
    W_ref: Optional[ArrayLike] = None,
    canonical_balance: bool = True,
    target_norm: Optional[Union[float, str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fair cone-preserving SVD(NaiveAvg)-Proj baseline: W_ref (V_{:r} V_{:r}^T).

    Returns (W_proj, V_r_T) where V_r_T has shape (r, d_in) with orthonormal rows.
    """
    w_hat = _prepare_unit_layer1_list(W_list, canonical_balance=canonical_balance)
    w_bar = sum(w_hat) / float(len(w_hat))
    _, _, vt = np.linalg.svd(w_bar, full_matrices=False)
    rr = max(1, min(int(r), vt.shape[0]))
    v_r_t = vt[:rr, :].copy()
    ref = w_hat[0] if W_ref is None else _to_f64_np(W_ref)
    out = compile_proj_core(ref, v_r_t, target_norm=target_norm)
    return out, v_r_t


def _off_diag_zero_center_gram(E: np.ndarray) -> np.ndarray:
    """Double-center G = E E^T, zero diagonal, and center off-diagonal entries."""
    v = E.shape[0]
    g = E @ E.T
    row_m = np.mean(g, axis=1, keepdims=True)
    col_m = np.mean(g, axis=0, keepdims=True)
    tot_m = float(np.mean(g))
    g_dc = g - row_m - col_m + tot_m
    np.fill_diagonal(g_dc, 0.0)
    if v >= 2:
        g_off_mean = float(np.sum(g_dc) / (v * (v - 1)))
        g_dc = g_dc - g_off_mean
        np.fill_diagonal(g_dc, 0.0)
    return 0.5 * (g_dc + g_dc.T)


def zero_diag_off_gram_overlap(
    E_a: ArrayLike,
    E_b: ArrayLike,
    n_perm: int = 128,
    seed: int = 0,
) -> Dict[str, Any]:
    """Theorem 2e discrete token embedding Gram overlap with exact E_Pi = 0."""
    ea = _to_f64_np(E_a)
    eb = _to_f64_np(E_b)
    if ea.ndim != 2 or eb.ndim != 2 or ea.shape[0] != eb.shape[0]:
        raise ValueError(f"Expected 2D matrices with matching V, got {ea.shape} vs {eb.shape}.")
    v = ea.shape[0]
    if v < 3:
        raise ValueError(f"zero_diag_off_gram_overlap requires V >= 3, got {v}.")

    a = _off_diag_zero_center_gram(ea)
    b = _off_diag_zero_center_gram(eb)
    na = float(np.linalg.norm(a, "fro"))
    nb = float(np.linalg.norm(b, "fro"))
    denom = na * nb
    if denom <= 1e-30:
        return {
            "raw_overlap": 0.0,
            "null_mean": 0.0,
            "null_std": 0.0,
            "exact_null_mean": 0.0,
            "z_gram": 0.0,
            "p_emp_greater": 1.0,
        }

    raw = float(np.sum(a * b) / denom)
    exact_null_mean = float((np.sum(a) * np.sum(b)) / (v * (v - 1) * denom))

    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_perm, dtype=np.float64)
    for t in range(n_perm):
        pi = rng.permutation(v)
        bp = b[np.ix_(pi, pi)]
        null_vals[t] = float(np.sum(a * bp) / denom)

    mc_mean = float(np.mean(null_vals))
    mc_std = float(np.std(null_vals, ddof=1)) if n_perm > 1 else 0.0
    z_gram = (raw - exact_null_mean) / max(mc_std, _EPS)
    p_emp = float((1 + np.sum(null_vals >= raw)) / (1 + n_perm))
    _check_finite("zero_diag_off_gram_overlap.z_gram", z_gram)

    return {
        "raw_overlap": raw,
        "null_mean": mc_mean,
        "null_std": mc_std,
        "exact_null_mean": exact_null_mean,
        "z_gram": float(z_gram),
        "p_emp_greater": p_emp,
    }


class ProjectedTrunkMLP(nn.Module):
    """MLP wrapper applying a frozen orthogonal projector buffer ``pi_a1`` at Layer ``layer_k``.

    Stores ``pi_a1`` as a registered non-parameter buffer outside every ``nn.Linear``
    layer so calling ``reset_parameters()`` on downstream layers ``linears[layer_k:]``
    never overwrites or removes the projection.
    """

    def __init__(
        self,
        trunk: nn.Module,
        layer_k: int,
        pi_a1: ArrayLike,
        activation_name: Optional[str] = None,
        negative_slope: float = 0.01,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.trunk = trunk
        self.layer_k = int(layer_k)

        inferred_neg_slope: Optional[float] = None
        if activation_name is not None:
            act_resolved = str(activation_name).lower()
        elif getattr(trunk, "activation_name", None) is not None:
            act_resolved = str(trunk.activation_name).lower()
        else:
            inferred_acts: List[str] = []
            for mod in trunk.modules():
                if mod is trunk or isinstance(mod, nn.Linear):
                    continue
                nm = _infer_activation_name(mod)
                if nm is not None:
                    if nm not in inferred_acts:
                        inferred_acts.append(nm)
                    if isinstance(mod, nn.LeakyReLU) and inferred_neg_slope is None:
                        inferred_neg_slope = float(mod.negative_slope)
            if len(inferred_acts) > 1:
                raise ValueError(f"Mixed activations found in trunk: {inferred_acts}.")
            act_resolved = inferred_acts[0] if inferred_acts else "identity"

        self._activation_name: str = act_resolved
        if activation_name is not None:
            self._negative_slope = float(negative_slope)
        elif getattr(trunk, "negative_slope", None) is not None:
            self._negative_slope = float(trunk.negative_slope)
        elif inferred_neg_slope is not None:
            self._negative_slope = inferred_neg_slope
        else:
            self._negative_slope = float(negative_slope)

        linears = self.linears
        n_layers = len(linears)
        if not (1 <= self.layer_k < n_layers):
            raise ValueError(f"layer_k must be in [1, {n_layers - 1}], got {self.layer_k}.")
        d_k = linears[self.layer_k - 1].out_features

        pi_np = _to_f64_np(pi_a1)
        if pi_np.shape != (d_k, d_k):
            raise ValueError(f"Expected pi_a1 shape ({d_k}, {d_k}), got {pi_np.shape}.")

        ref_w = linears[self.layer_k].weight
        buf_dtype = ref_w.dtype if dtype is None else dtype
        buf_device = ref_w.device if device is None else device
        self.register_buffer("pi_a1", torch.tensor(pi_np, dtype=buf_dtype, device=buf_device))

    @property
    def linears(self) -> Any:
        """Expose underlying linear layers without registering duplicate submodules."""
        if hasattr(self.trunk, "linears"):
            return self.trunk.linears
        return [mod for mod in self.trunk.modules() if isinstance(mod, nn.Linear)]

    @property
    def dims(self) -> Optional[Tuple[int, ...]]:
        return getattr(self.trunk, "dims", None)

    @property
    def activation_name(self) -> str:
        return self._activation_name

    @property
    def negative_slope(self) -> float:
        return self._negative_slope

    def _apply_activation(self, t: torch.Tensor) -> torch.Tensor:
        nm = self._activation_name
        if nm == "identity":
            return t
        if nm == "relu":
            return F.relu(t)
        if nm == "leaky_relu":
            return F.leaky_relu(t, negative_slope=self._negative_slope)
        if nm == "gelu":
            return F.gelu(t)
        if nm == "silu":
            return F.silu(t)
        if nm == "tanh":
            return torch.tanh(t)
        raise ValueError(f"Unsupported activation: {self._activation_name!r}")

    def forward_layer_k(self, x: torch.Tensor) -> torch.Tensor:
        """Return projected post-activation representation at Layer ``layer_k``."""
        h = x
        for i, layer in enumerate(self.linears):
            h = self._apply_activation(layer(h))
            if i + 1 == self.layer_k:
                return F.linear(h, self.pi_a1)
        raise RuntimeError(f"Failed to reach layer_k={self.layer_k}.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        linears = self.linears
        n_layers = len(linears)
        for i, layer in enumerate(linears):
            h = layer(h)
            if i < n_layers - 1:
                h = self._apply_activation(h)
                if i + 1 == self.layer_k:
                    h = F.linear(h, self.pi_a1)
        return h


def full_tensor_norm_match(
    model: nn.Module,
    target_norms_dict: Union[Dict[str, float], nn.Module],
    inplace: bool = True,
    tol: float = 1e-6,
    strict: bool = False,
) -> Dict[str, Any]:
    """Match Frobenius norm of EVERY trainable parameter tensor (G10(1)).

    Includes nn.Embedding tables, external continuous projections W_in, biases, and
    norm gains whenever present in ``target_norms_dict`` (or reference ``nn.Module``).
    """
    tgt = model if inplace else copy.deepcopy(model)
    if isinstance(target_norms_dict, nn.Module):
        ref_mod = (
            target_norms_dict.trunk
            if isinstance(target_norms_dict, ProjectedTrunkMLP)
            else target_norms_dict
        )
        targets = {
            name: float(torch.linalg.norm(p.detach().double()).item())
            for name, p in ref_mod.named_parameters()
            if p.requires_grad
        }
    else:
        targets = {str(k): float(v) for k, v in target_norms_dict.items()}

    # Unwrap ProjectedTrunkMLP -> .trunk when target keys follow the unwrapped naming scheme
    if isinstance(tgt, ProjectedTrunkMLP):
        direct_hits = sum(1 for name, _ in tgt.named_parameters() if name in targets)
        trunk_hits = sum(1 for name, _ in tgt.trunk.named_parameters() if name in targets)
        param_host: nn.Module = tgt.trunk if (trunk_hits > 0 and direct_hits == 0) else tgt
    else:
        param_host = tgt

    matched: List[str] = []
    skipped: List[str] = []
    before_norms: Dict[str, float] = {}
    after_norms: Dict[str, float] = {}
    max_rel_err = 0.0

    with torch.no_grad():
        for name, p in param_host.named_parameters():
            if not p.requires_grad or name not in targets:
                skipped.append(name)
                continue
            t_nrm = targets[name]
            cur_nrm = float(torch.linalg.norm(p.detach().double()).item())
            before_norms[name] = cur_nrm
            if t_nrm <= 1e-30:
                if cur_nrm <= 1e-30:
                    after_norms[name] = 0.0
                    matched.append(name)
                else:
                    p.zero_()
                    after_norms[name] = 0.0
                    matched.append(name)
                continue
            if cur_nrm <= 1e-30:
                skipped.append(name)
                continue
            scaled = p.detach().double() * (t_nrm / cur_nrm)
            p.copy_(scaled.to(device=p.device, dtype=p.dtype))
            aft_nrm = float(torch.linalg.norm(p.detach().double()).item())
            after_norms[name] = aft_nrm
            rel = abs(aft_nrm - t_nrm) / max(t_nrm, 1e-30)
            if rel > max_rel_err:
                max_rel_err = rel
            matched.append(name)

    if strict:
        if len(matched) == 0 and len(targets) > 0 and any(p.requires_grad for p in param_host.parameters()):
            raise ValueError(
                f"full_tensor_norm_match(strict=True) matched 0 parameters "
                f"(skipped={len(skipped)}, target_keys={len(targets)})."
            )
        if max_rel_err >= tol:
            raise RuntimeError(f"full_tensor_norm_match exceeded tol={tol}: max_rel_err={max_rel_err}")

    return {
        "model": tgt,
        "max_rel_err": float(max_rel_err),
        "n_matched": len(matched),
        "n_skipped": len(skipped),
        "matched_names": matched,
        "skipped_names": skipped,
        "before_norms": before_norms,
        "after_norms": after_norms,
        "target_norms": targets,
    }


def exact_signed_auroc(
    pos_vals: ArrayLike,
    neg_vals: ArrayLike,
    expected_direction: int = +1,
) -> Dict[str, Any]:
    """Strictly pre-declared signed AUROC + Mann-Whitney U p-value (G6).

    NEVER flips sign via max(A, 1 - A).
      - expected_direction=+1: higher values expected in pos_vals.
      - expected_direction=-1: lower values expected in pos_vals.
    """
    if expected_direction not in (+1, -1):
        raise ValueError("expected_direction must be +1 or -1.")
    pos = _to_f64_np(pos_vals).ravel()
    neg = _to_f64_np(neg_vals).ravel()
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0:
        raise ValueError("pos_vals and neg_vals must both be non-empty.")

    sp = pos * float(expected_direction)
    sn = neg * float(expected_direction)
    combined = np.concatenate([sp, sn])
    ranks = stats.rankdata(combined, method="average")
    u_stat = float(np.sum(ranks[:n_pos]) - n_pos * (n_pos + 1) / 2.0)
    auroc = float(u_stat / (n_pos * n_neg))

    mw_dir = stats.mannwhitneyu(sp, sn, alternative="greater")
    mw_two = stats.mannwhitneyu(sp, sn, alternative="two-sided")
    return {
        "auroc_signed": auroc,
        "u_stat": u_stat,
        "p_one_sided": float(mw_dir.pvalue),
        "p_two_sided": float(mw_two.pvalue),
        "expected_direction": int(expected_direction),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
    }


def stratified_permutation_spearman(
    scores: ArrayLike,
    gains: ArrayLike,
    strata_ids: Sequence[Any],
    n_perm: int = 10000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Within-stratum permutation test for Spearman(scores, gains) (ZERO iid pooling!).

    Permutes ``scores`` strictly within each unique stratum ID, keeping stratum marginals
    fixed. Returns observed pooled Spearman rho, mean within-stratum rho, and exact
    permutation p-values.
    """
    sc = _to_f64_np(scores).ravel()
    gn = _to_f64_np(gains).ravel()
    st = list(strata_ids)
    n = sc.size
    if gn.size != n or len(st) != n:
        raise ValueError("scores, gains, and strata_ids must share identical length.")
    if n < 3:
        raise ValueError("Need at least 3 observations.")

    groups: Dict[Any, np.ndarray] = {}
    for idx, key in enumerate(st):
        groups.setdefault(key, []).append(idx)  # type: ignore[arg-type]
    group_indices = [np.asarray(v, dtype=np.int64) for v in groups.values()]

    # Pooled rank-transformed correlation (for speed, note permuting scores within strata
    # preserves global multiset of score ranks identically!)
    r_sc = stats.rankdata(sc, method="average")
    r_gn = stats.rankdata(gn, method="average")
    r_gn_c = r_gn - np.mean(r_gn)
    gn_norm = float(np.linalg.norm(r_gn_c))
    sc_mean = float(np.mean(r_sc))
    sc_norm = float(np.linalg.norm(r_sc - sc_mean))
    obs_rho = 0.0 if (gn_norm <= 1e-30 or sc_norm <= 1e-30) else float(np.dot(r_sc - sc_mean, r_gn_c) / (sc_norm * gn_norm))

    # Within-stratum Spearman average (skipping constant strata)
    within_rhos: List[float] = []
    within_data: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for idxs in group_indices:
        if idxs.size < 2:
            continue
        rs = stats.rankdata(sc[idxs], method="average")
        rg = stats.rankdata(gn[idxs], method="average")
        rs_c = rs - np.mean(rs)
        rg_c = rg - np.mean(rg)
        ns_g = float(np.linalg.norm(rs_c))
        ng_g = float(np.linalg.norm(rg_c))
        if ns_g > 1e-30 and ng_g > 1e-30:
            within_rhos.append(float(np.dot(rs_c, rg_c) / (ns_g * ng_g)))
            within_data.append((rs_c, rg_c, ns_g * ng_g))
    obs_within = float(np.mean(within_rhos)) if within_rhos else 0.0

    rng = np.random.default_rng(seed)
    ge_two_pooled = 0
    ge_pos_pooled = 0
    ge_two_within = 0
    ge_pos_within = 0
    r_sc_c = r_sc - sc_mean
    denom_pooled = sc_norm * gn_norm if (sc_norm > 1e-30 and gn_norm > 1e-30) else 0.0

    perm_r = np.empty(n, dtype=np.float64)
    n_within = len(within_data)
    for _ in range(n_perm):
        perm_r[:] = r_sc_c
        for idxs in group_indices:
            if idxs.size > 1:
                perm_r[idxs] = r_sc_c[rng.permutation(idxs)]
        rho_p = 0.0 if denom_pooled == 0.0 else float(np.dot(perm_r, r_gn_c) / denom_pooled)
        if abs(rho_p) >= abs(obs_rho) - 1e-15:
            ge_two_pooled += 1
        if rho_p >= obs_rho - 1e-15:
            ge_pos_pooled += 1

        if n_within > 0:
            acc = 0.0
            for rs_c, rg_c, den in within_data:
                acc += float(np.dot(rng.permutation(rs_c), rg_c) / den)
            wp = acc / float(n_within)
            if abs(wp) >= abs(obs_within) - 1e-15:
                ge_two_within += 1
            if wp >= obs_within - 1e-15:
                ge_pos_within += 1

    return {
        "spearman_rho": obs_rho,
        "p_two_sided": float((1 + ge_two_pooled) / (1 + n_perm)),
        "p_greater": float((1 + ge_pos_pooled) / (1 + n_perm)),
        "mean_within_rho": obs_within,
        "p_two_sided_within": float((1 + ge_two_within) / (1 + n_perm)) if n_within > 0 else 1.0,
        "p_greater_within": float((1 + ge_pos_within) / (1 + n_perm)) if n_within > 0 else 1.0,
        "n_strata": len(group_indices),
        "n_valid_within_strata": n_within,
        "n_perm": int(n_perm),
    }


def empirical_joint_bayes(
    src_labels_list: Sequence[ArrayLike],
    target_y: ArrayLike,
) -> float:
    """Empirical Bayes ceiling P_Bayes(target_y | src_labels_1, ..., src_labels_K)."""
    y = np.asarray(_to_f64_np(target_y)).ravel()
    n = y.size
    if n == 0:
        raise ValueError("target_y must be non-empty.")
    if len(src_labels_list) == 0:
        _, cnts = np.unique(y, return_counts=True)
        return float(np.max(cnts) / n)

    cols = []
    for s in src_labels_list:
        arr = np.asarray(_to_f64_np(s))
        if arr.ndim == 2:
            for c in range(arr.shape[1]):
                cols.append(arr[:, c].ravel())
        else:
            cols.append(arr.ravel())
    if any(c.size != n for c in cols):
        raise ValueError("All source label arrays must match target_y length.")

    buckets: Dict[Tuple[float, ...], Dict[float, int]] = {}
    for i in range(n):
        key = tuple(float(c[i]) for c in cols)
        yi = float(y[i])
        d = buckets.get(key)
        if d is None:
            buckets[key] = {yi: 1}
        else:
            d[yi] = d.get(yi, 0) + 1
    correct = sum(max(d.values()) for d in buckets.values())
    return float(correct / n)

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
    "ProjectedTrunkMLP",
    "extract_sequential_linear_chain",
    "extract_resmlp_blocks",
    "extract_nn_transformer_blocks",
    "extract_transformer_blocks",
    "canonical_balance_mlp",
    "align_networks_gauge",
    "participation_ratio",
    "spectral_kappa2",
    "gavish_donoho_rank",
    "free_prob_bulk_edge",
    "grassmann_proj_mean",
    "grassmann_spec_gram",
    "subspace_overlap",
    "compile_proj_core",
    "compile_etf_core",
    "naive_avg_baseline",
    "svd_naive_avg_raw",
    "svd_naive_avg_proj",
    "zero_diag_off_gram_overlap",
    "full_tensor_norm_match",
    "exact_signed_auroc",
    "stratified_permutation_spearman",
    "empirical_joint_bayes",
    "to_json_safe",
]
