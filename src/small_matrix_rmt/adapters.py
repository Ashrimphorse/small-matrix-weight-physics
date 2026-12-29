"""Model wrappers and weight-extraction adapters for small-matrix weight physics.

Provides clean, documented PyTorch reference architectures:
  - ``SmallMLP``: configurable depth/width MLP supporting ReLU, LeakyReLU,
    GELU, SiLU, and Tanh (biased or unbiased).
  - ``SmallResMLP``: Pre-RMSNorm residual MLP with locked residual-stream basis
    and optional learnable RMSNorm scales.
  - ``SmallTransformer``: Pre-RMSNorm multi-head self-attention + FFN
    Transformer with clean QK/VO/FFN weight extraction and surgical perturbation hooks.

Plus generic extractors (``extract_sequential_linear_chain``,
``extract_resmlp_blocks``, ``extract_transformer_blocks``) so arbitrary user
``nn.Module`` instances can be passed directly to diagnostic and overlap APIs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ArrayLike = Union[np.ndarray, torch.Tensor]

HOMOGENEOUS_ACTIVATIONS = {"relu", "leaky_relu"}
SMOOTH_ACTIVATIONS = {"gelu", "silu", "tanh"}
SUPPORTED_ACTIVATIONS = HOMOGENEOUS_ACTIVATIONS | SMOOTH_ACTIVATIONS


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


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Supports optional learnable per-channel scale ``weight`` so exact
    permutation and input-scaling symmetries can be controlled cleanly.
    """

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
    """Configurable small-matrix Multi-Layer Perceptron.

    Args:
        dims: Sequence of layer widths ``[d_0, d_1, ..., d_L]`` (length >= 2).
        activation: One of ``{"relu", "leaky_relu", "gelu", "silu", "tanh"}``.
        bias: Whether linear layers include bias vectors.
        negative_slope: Slope for ``leaky_relu``.
    """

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
        """Return detached ``(weights, biases)`` lists compatible with ``diagnose_mlp``."""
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
        """Load weight (and optional bias) arrays into the linear layers in place."""
        if len(weights) != len(self.linears):
            raise ValueError(f"Expected {len(self.linears)} weights, got {len(weights)}.")
        with torch.no_grad():
            for idx, (lin, w) in enumerate(zip(self.linears, weights)):
                wt = _to_f64_tensor(w, lin.weight.device, lin.weight.dtype)
                if wt.shape != lin.weight.shape:
                    raise ValueError(
                        f"Layer {idx} weight shape mismatch: expected {tuple(lin.weight.shape)}, got {tuple(wt.shape)}."
                    )
                lin.weight.copy_(wt)
                if biases is not None and biases[idx] is not None:
                    if lin.bias is None:
                        raise ValueError(f"Layer {idx} has no bias parameter to load into.")
                    bt = _to_f64_tensor(biases[idx], lin.bias.device, lin.bias.dtype)
                    if bt.shape != lin.bias.shape:
                        raise ValueError(
                            f"Layer {idx} bias shape mismatch: expected {tuple(lin.bias.shape)}, got {tuple(bt.shape)}."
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
    """Pre-RMSNorm Residual MLP with locked global residual basis.

    Architecture:
        h_0 = W_in x (+ b_in)
        h_l = h_{l-1} + W_l^(2) phi(W_l^(1) RMSNorm_l(h_{l-1}))   for l = 1..B
        y   = W_out final_norm(h_B) (+ b_out)                     (optional final_norm)

    Note:
        Exact global residual-stream scalar invariance
        ``(W_in, W_1^(2), ..., W_B^(2)) -> c * (W_in, W_1^(2), ..., W_B^(2))``
        at ``eps = 0`` requires ``use_final_norm=True`` (otherwise ``y`` scales
        linearly by ``c``). With ``norm_affine=True``, ``canonical_balance_resmlp``
        absorbs RMSNorm gains into downstream linear layers automatically.
    """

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
        """Extract clean detached dict of ResMLP weights and optional biases/norms."""
        return extract_resmlp_blocks(self)

    def load_weight_blocks(self, data: Dict[str, Any]) -> None:
        """Load weights extracted by ``extract_weight_blocks`` or gauge transforms."""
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
                blk.w1.weight.copy_(_to_f64_tensor(bd["W1"], blk.w1.weight.device, blk.w1.weight.dtype))
                blk.w2.weight.copy_(_to_f64_tensor(bd["W2"], blk.w2.weight.device, blk.w2.weight.dtype))
                if blk.w1.bias is not None and bd.get("b1") is not None:
                    blk.w1.bias.copy_(_to_f64_tensor(bd["b1"], blk.w1.bias.device, blk.w1.bias.dtype))
                if blk.w2.bias is not None and bd.get("b2") is not None:
                    blk.w2.bias.copy_(_to_f64_tensor(bd["b2"], blk.w2.bias.device, blk.w2.bias.dtype))
                if blk.norm.weight is not None and bd.get("norm_weight") is not None:
                    blk.norm.weight.copy_(
                        _to_f64_tensor(bd["norm_weight"], blk.norm.weight.device, blk.norm.weight.dtype)
                    )
            if self.final_norm is not None and self.final_norm.weight is not None and data.get("final_norm_weight") is not None:
                self.final_norm.weight.copy_(
                    _to_f64_tensor(
                        data["final_norm_weight"],
                        self.final_norm.weight.device,
                        self.final_norm.weight.dtype,
                    )
                )
            self.out_proj.weight.copy_(
                _to_f64_tensor(data["W_out"], self.out_proj.weight.device, self.out_proj.weight.dtype)
            )
            if self.out_proj.bias is not None and data.get("b_out") is not None:
                self.out_proj.bias.copy_(
                    _to_f64_tensor(data["b_out"], self.out_proj.bias.device, self.out_proj.bias.dtype)
                )


class PreRMSNormTransformerBlock(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention + FFN block.

    Stores explicit per-head-reshaped projections via ``q_proj, k_proj, v_proj,
    o_proj`` (all linear maps ``d_model -> d_model``, head-blocked along dim 0
    for Q/K/V and along dim 1 for O) so ``GL(d_h)`` and ``S_H`` gauge actions
    are exact and transparent.
    """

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
    """Pre-RMSNorm tiny multi-head Transformer for small-matrix physics experiments.

    Accepts either:
      - Integer token IDs of shape ``(B, T)`` (uses ``token_embed`` + optional ``pos_embed``), OR
      - Continuous token embeddings of shape ``(B, T, d_model)`` via ``forward_embeddings``.

    Pooling mode: ``"last"`` (default), ``"mean"``, or ``"none"`` (returns ``(B, T, d_out)``).
    With ``norm_affine=True``, ``canonical_balance_transformer`` absorbs RMSNorm
    elementwise gains into downstream projections (``W_Q/W_K/W_V``, ``W_ff1``,
    ``W_head``) automatically.
    """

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
        """Forward pass from continuous embeddings ``(B, T, d_model)``."""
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
        """Extract clean per-layer Q/K/V/O (per-head) and FFN weight blocks."""
        return extract_transformer_blocks(self)

    def load_weight_blocks(self, data: Dict[str, Any]) -> None:
        """Load weight blocks extracted by ``extract_weight_blocks`` or gauge transforms."""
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
                # Accept either packed (d_model, d_model) or per-head (H, d_h, d_model)/(H, d_model, d_h).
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
                    bq = _to_f64_tensor(bd["b_Q"], blk.q_proj.bias.device, blk.q_proj.bias.dtype)
                    blk.q_proj.bias.copy_(bq.reshape(-1))
                if blk.k_proj.bias is not None and bd.get("b_K") is not None:
                    bk = _to_f64_tensor(bd["b_K"], blk.k_proj.bias.device, blk.k_proj.bias.dtype)
                    blk.k_proj.bias.copy_(bk.reshape(-1))
                if blk.v_proj.bias is not None and bd.get("b_V") is not None:
                    bv = _to_f64_tensor(bd["b_V"], blk.v_proj.bias.device, blk.v_proj.bias.dtype)
                    blk.v_proj.bias.copy_(bv.reshape(-1))
                if blk.o_proj.bias is not None and bd.get("b_O") is not None:
                    bo = _to_f64_tensor(bd["b_O"], blk.o_proj.bias.device, blk.o_proj.bias.dtype)
                    blk.o_proj.bias.copy_(bo.reshape(-1))

                blk.ff1.weight.copy_(_to_f64_tensor(bd["W_ff1"], blk.ff1.weight.device, blk.ff1.weight.dtype))
                blk.ff2.weight.copy_(_to_f64_tensor(bd["W_ff2"], blk.ff2.weight.device, blk.ff2.weight.dtype))
                if blk.ff1.bias is not None and bd.get("b_ff1") is not None:
                    blk.ff1.bias.copy_(_to_f64_tensor(bd["b_ff1"], blk.ff1.bias.device, blk.ff1.bias.dtype))
                if blk.ff2.bias is not None and bd.get("b_ff2") is not None:
                    blk.ff2.bias.copy_(_to_f64_tensor(bd["b_ff2"], blk.ff2.bias.device, blk.ff2.bias.dtype))
                if blk.norm1.weight is not None and bd.get("norm1_weight") is not None:
                    blk.norm1.weight.copy_(
                        _to_f64_tensor(bd["norm1_weight"], blk.norm1.weight.device, blk.norm1.weight.dtype)
                    )
                if blk.norm2.weight is not None and bd.get("norm2_weight") is not None:
                    blk.norm2.weight.copy_(
                        _to_f64_tensor(bd["norm2_weight"], blk.norm2.weight.device, blk.norm2.weight.dtype)
                    )
            if self.final_norm is not None and self.final_norm.weight is not None and data.get("final_norm_weight") is not None:
                self.final_norm.weight.copy_(
                    _to_f64_tensor(
                        data["final_norm_weight"],
                        self.final_norm.weight.device,
                        self.final_norm.weight.dtype,
                    )
                )
            self.head.weight.copy_(_to_f64_tensor(data["W_head"], self.head.weight.device, self.head.weight.dtype))
            if self.head.bias is not None and data.get("b_head") is not None:
                self.head.bias.copy_(_to_f64_tensor(data["b_head"], self.head.bias.device, self.head.bias.dtype))

    def apply_head_gl_gauge(
        self,
        layer_idx: int,
        head_idx: int,
        A_qk: Optional[ArrayLike] = None,
        B_vo: Optional[ArrayLike] = None,
        seed: Optional[int] = None,
        cond_scale: float = 1.5,
    ) -> Dict[str, np.ndarray]:
        """Apply exact ``GL(d_h)`` transform to one head in place and return ``(A_qk, B_vo)``."""
        from .gauge import apply_attention_head_gl_gauge

        data = self.extract_weight_blocks()
        new_data, info = apply_attention_head_gl_gauge(
            data,
            layer_idx=layer_idx,
            head_idx=head_idx,
            A_qk=A_qk,
            B_vo=B_vo,
            seed=seed,
            cond_scale=cond_scale,
        )
        self.load_weight_blocks(new_data)
        return info

    def apply_broken_head_permutation(
        self,
        layer_idx: int,
        head_idx: int,
        circuit: str = "qk",
        perm: Optional[ArrayLike] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Apply one-sided broken permutation inside one head circuit in place."""
        from .gauge import apply_attention_broken_permutation

        data = self.extract_weight_blocks()
        new_data, p = apply_attention_broken_permutation(
            data,
            layer_idx=layer_idx,
            head_idx=head_idx,
            circuit=circuit,
            perm=perm,
            seed=seed,
        )
        self.load_weight_blocks(new_data)
        return p


# ---------------------------------------------------------------------------
# Generic PyTorch Extractors
# ---------------------------------------------------------------------------

def extract_sequential_linear_chain(
    model: nn.Module,
) -> Tuple[List[torch.Tensor], Optional[List[Optional[torch.Tensor]]], Optional[str], float]:
    """Extract weights/biases/activation from an MLP-like ``nn.Module``.

    Supports ``SmallMLP``, ``nn.Sequential`` containing ``nn.Linear`` + activations
    (plus optional ``nn.Flatten``/``nn.Dropout``/``nn.Identity``), or any module
    exposing only a sequential chain of ``nn.Linear`` layers.
    """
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
                        f"Mixed activations found in sequential chain: {act_name!r} vs {inferred!r}."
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


def extract_transformer_blocks(model: SmallTransformer) -> Dict[str, Any]:
    """Extract float64 numpy block dict (per-head Q/K/V/O + FFN) from a ``SmallTransformer``."""
    blocks: List[Dict[str, Any]] = []
    for blk in model.blocks:
        h = blk.n_heads
        dh = blk.d_head
        dm = blk.d_model
        wq = blk.q_proj.weight.detach().cpu().to(torch.float64).numpy().copy()
        wk = blk.k_proj.weight.detach().cpu().to(torch.float64).numpy().copy()
        wv = blk.v_proj.weight.detach().cpu().to(torch.float64).numpy().copy()
        wo = blk.o_proj.weight.detach().cpu().to(torch.float64).numpy().copy()

        # Per-head shapes: Q/K/V -> (H, d_h, d_model), O -> (H, d_model, d_h)
        wq_h = wq.reshape(h, dh, dm)
        wk_h = wk.reshape(h, dh, dm)
        wv_h = wv.reshape(h, dh, dm)
        wo_h = wo.reshape(dm, h, dh).transpose(1, 0, 2).copy()

        bq = None if blk.q_proj.bias is None else blk.q_proj.bias.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        bk = None if blk.k_proj.bias is None else blk.k_proj.bias.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        bv = None if blk.v_proj.bias is None else blk.v_proj.bias.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        bo = None if blk.o_proj.bias is None else blk.o_proj.bias.detach().cpu().to(torch.float64).numpy().copy()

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
    "extract_transformer_blocks",
]
