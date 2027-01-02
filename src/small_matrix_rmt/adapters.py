"""Model wrappers and weight-extraction adapters for small-matrix weight physics.

Provides clean, documented PyTorch reference architectures:
  - ``SmallMLP``: configurable depth/width MLP supporting ReLU, LeakyReLU,
    GELU, SiLU, and Tanh (biased or unbiased).
  - ``SmallResMLP``: Pre-RMSNorm residual MLP with locked residual-stream basis
    and optional learnable RMSNorm scales.
  - ``SmallTransformer``: Pre-RMSNorm multi-head self-attention + FFN
    Transformer with clean QK/VO/FFN weight extraction and surgical perturbation hooks.
  - ``SmallViT``: micro patch Vision Transformer for real image benchmarks
    (Fashion-MNIST / CIFAR-10) exposing Transformer block extraction & LoRA hooks.
  - ``SmallCharGPT``: causal autoregressive Pre-RMSNorm Transformer for real
    character-level language modeling (e.g., Tiny-Shakespeare).

Plus generic extractors (``extract_sequential_linear_chain``,
``extract_resmlp_blocks``, ``extract_transformer_blocks``,
``extract_nn_transformer_blocks``) and full-tensor norm matching
(``match_all_parameter_norms``) so arbitrary user ``nn.Module`` instances can
be inspected cleanly.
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

    def attach_lora(
        self,
        rank: int = 8,
        alpha: Optional[float] = None,
        dropout: float = 0.0,
        target_names: Optional[Sequence[str]] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        exclude_names: Optional[Sequence[str]] = None,
        freeze_base: bool = True,
    ) -> List[str]:
        """Attach ``LoRALinear`` adapters to matching linear projections in place."""
        from .lora import attach_lora_to_model

        return attach_lora_to_model(
            self,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            target_names=target_names,
            exclude_names=exclude_names,
            freeze_base=freeze_base,
        )


class SmallViT(nn.Module):
    """Micro Patch Vision Transformer (Pre-RMSNorm) for real small-matrix vision benchmarks.

    Supports arbitrary square image sizes (e.g., 28x28 Fashion-MNIST with
    ``patch_size=7`` or ``4``, 32x32 CIFAR-10 with ``patch_size=4`` or ``8``).
    Exposes ``extract_weight_blocks()``, ``load_weight_blocks()``, and
    ``attach_lora()`` compatible with Transformer diagnostics and LoRA tools.
    """

    def __init__(
        self,
        img_size: int = 28,
        patch_size: int = 7,
        in_chans: int = 1,
        n_classes: int = 10,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: Optional[int] = None,
        activation: str = "gelu",
        bias: bool = False,
        negative_slope: float = 0.01,
        eps: float = 1e-8,
        norm_affine: bool = True,
        pool: str = "mean",
        use_pos_embed: bool = True,
        use_final_norm: bool = True,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size}).")
        if pool not in {"mean", "cls"}:
            raise ValueError(f"pool must be 'mean' or 'cls', got {pool!r}.")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")

        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.in_chans = int(in_chans)
        self.n_patches = (self.img_size // self.patch_size) ** 2
        self.patch_dim = self.in_chans * self.patch_size * self.patch_size
        self.n_classes = int(n_classes)
        self.d_out = self.n_classes
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.n_layers = int(n_layers)
        self.d_ff = int(self.d_model if d_ff is None else d_ff)
        self.activation_name = activation.lower()
        self.negative_slope = float(negative_slope)
        self.use_bias = bool(bias)
        self.norm_affine = bool(norm_affine)
        self.pool = pool
        self.use_pos_embed = bool(use_pos_embed)
        self.use_final_norm = bool(use_final_norm)
        self.vocab_size = self.n_patches + (1 if self.pool == "cls" else 0)

        self.patch_embed = nn.Conv2d(
            self.in_chans,
            self.d_model,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=self.use_bias,
        )
        self.cls_token: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros(1, 1, self.d_model)) if self.pool == "cls" else None
        )
        n_pos = self.n_patches + (1 if self.pool == "cls" else 0)
        self.pos_embed: Optional[nn.Parameter] = (
            nn.Parameter(torch.randn(1, n_pos, self.d_model) * (1.0 / math.sqrt(float(self.d_model))))
            if self.use_pos_embed
            else None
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
                    causal=False,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm: Optional[RMSNorm] = (
            RMSNorm(self.d_model, eps=eps, elementwise_affine=self.norm_affine)
            if self.use_final_norm
            else None
        )
        self.head = nn.Linear(self.d_model, self.n_classes, bias=self.use_bias)

    def patch_weight_matrix(self) -> torch.Tensor:
        """Return patch projection reshaped as ``(d_model, in_chans * patch_size^2)``."""
        return self.patch_embed.weight.detach().reshape(self.d_model, self.patch_dim)

    def forward_embeddings(self, h: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass from continuous patch embeddings ``(B, T, d_model)``."""
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask)
        if self.final_norm is not None:
            h = self.final_norm(h)
        if self.pool == "cls":
            h = h[:, 0, :]
        else:
            h = h.mean(dim=1)
        return self.head(h)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.ndim == 3:
            return self.forward_embeddings(x, attn_mask=attn_mask)
        h = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, n_patches, d_model)
        if self.cls_token is not None:
            cls = self.cls_token.expand(h.shape[0], -1, -1)
            h = torch.cat([cls, h], dim=1)
        if self.pos_embed is not None:
            h = h + self.pos_embed[:, : h.shape[1], :]
        return self.forward_embeddings(h, attn_mask=attn_mask)

    def extract_weight_blocks(self) -> Dict[str, Any]:
        """Extract Transformer block dict compatible with ``diagnose_transformer``."""
        return extract_transformer_blocks(self)

    def load_weight_blocks(self, data: Dict[str, Any]) -> None:
        """Load extracted Transformer/ViT weight blocks in place."""
        with torch.no_grad():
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
                    blk.q_proj.bias.copy_(_to_f64_tensor(bd["b_Q"], blk.q_proj.bias.device, blk.q_proj.bias.dtype).reshape(-1))
                if blk.k_proj.bias is not None and bd.get("b_K") is not None:
                    blk.k_proj.bias.copy_(_to_f64_tensor(bd["b_K"], blk.k_proj.bias.device, blk.k_proj.bias.dtype).reshape(-1))
                if blk.v_proj.bias is not None and bd.get("b_V") is not None:
                    blk.v_proj.bias.copy_(_to_f64_tensor(bd["b_V"], blk.v_proj.bias.device, blk.v_proj.bias.dtype).reshape(-1))
                if blk.o_proj.bias is not None and bd.get("b_O") is not None:
                    blk.o_proj.bias.copy_(_to_f64_tensor(bd["b_O"], blk.o_proj.bias.device, blk.o_proj.bias.dtype).reshape(-1))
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
                        data["final_norm_weight"], self.final_norm.weight.device, self.final_norm.weight.dtype
                    )
                )
            self.head.weight.copy_(_to_f64_tensor(data["W_head"], self.head.weight.device, self.head.weight.dtype))
            if self.head.bias is not None and data.get("b_head") is not None:
                self.head.bias.copy_(_to_f64_tensor(data["b_head"], self.head.bias.device, self.head.bias.dtype))
            if data.get("patch_embed") is not None:
                pe = _to_f64_tensor(data["patch_embed"], self.patch_embed.weight.device, self.patch_embed.weight.dtype)
                self.patch_embed.weight.copy_(pe.reshape(self.patch_embed.weight.shape))
            if self.patch_embed.bias is not None and data.get("patch_embed_bias") is not None:
                pb = _to_f64_tensor(data["patch_embed_bias"], self.patch_embed.bias.device, self.patch_embed.bias.dtype)
                self.patch_embed.bias.copy_(pb.reshape(self.patch_embed.bias.shape))
            if self.cls_token is not None and data.get("cls_token") is not None:
                ct = _to_f64_tensor(data["cls_token"], self.cls_token.device, self.cls_token.dtype)
                self.cls_token.copy_(ct.reshape(self.cls_token.shape))
            if self.pos_embed is not None and data.get("pos_embed") is not None:
                pe_pos = _to_f64_tensor(data["pos_embed"], self.pos_embed.device, self.pos_embed.dtype)
                self.pos_embed.copy_(pe_pos.reshape(self.pos_embed.shape))

    def attach_lora(
        self,
        rank: int = 8,
        alpha: Optional[float] = None,
        dropout: float = 0.0,
        target_names: Optional[Sequence[str]] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        exclude_names: Optional[Sequence[str]] = None,
        freeze_base: bool = True,
    ) -> List[str]:
        """Attach ``LoRALinear`` adapters to attention/FFN linear projections."""
        from .lora import attach_lora_to_model

        return attach_lora_to_model(
            self,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            target_names=target_names,
            exclude_names=exclude_names,
            freeze_base=freeze_base,
        )


class SmallCharGPT(SmallTransformer):
    """Causal autoregressive Pre-RMSNorm Transformer for character-level LM tasks.

    Defaults to 2 layers, causal self-attention mask, token + positional
    embeddings, ``pool="none"`` (returns logits ``(B, T, vocab_size)``), and
    Pre-RMSNorm + final RMSNorm with GELU FFN. Inherits full gauge, diagnostic,
    overlap, reset, and LoRA APIs from ``SmallTransformer``.
    """

    def __init__(
        self,
        vocab_size: int = 65,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: Optional[int] = None,
        max_seq_len: int = 128,
        activation: str = "gelu",
        bias: bool = False,
        negative_slope: float = 0.01,
        eps: float = 1e-8,
        norm_affine: bool = True,
        use_final_norm: bool = True,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            d_out=vocab_size,
            max_seq_len=max_seq_len,
            activation=activation,
            bias=bias,
            negative_slope=negative_slope,
            eps=eps,
            norm_affine=norm_affine,
            causal=True,
            pool="none",
            use_pos_embed=True,
            use_final_norm=use_final_norm,
        )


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


def _linear_weight_bias_from_maybe_lora(mod: nn.Module) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return effective (W, b) from nn.Linear or LoRALinear without importing circularly."""
    if hasattr(mod, "effective_weight") and callable(getattr(mod, "effective_weight")):
        return mod.effective_weight(), getattr(mod, "bias", None)
    return mod.weight, getattr(mod, "bias", None)


def extract_nn_transformer_blocks(
    model: nn.TransformerEncoder,
    token_embed: Optional[ArrayLike] = None,
    head_weight: Optional[ArrayLike] = None,
    head_bias: Optional[ArrayLike] = None,
    pos_embed: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """Extract float64 block dict from a standard PyTorch ``nn.TransformerEncoder``.

    Supports ``nn.TransformerEncoderLayer`` modules using either packed
    ``in_proj_weight`` or separate ``q_proj_weight / k_proj_weight / v_proj_weight``.
    If ``token_embed`` or ``head_weight`` are omitted, identity placeholders of
    shape ``(d_model, d_model)`` are supplied and flagged via ``has_token_embed``
    and ``has_head``.
    """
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
            wq, wk, wv = qkv[:dm], qkv[dm:2 * dm], qkv[2 * dm:3 * dm]
            if attn.in_proj_bias is not None:
                bqkv = attn.in_proj_bias.detach().cpu().to(torch.float64).numpy().copy()
                bq_f, bk_f, bv_f = bqkv[:dm], bqkv[dm:2 * dm], bqkv[2 * dm:3 * dm]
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
    model: Union[SmallTransformer, SmallViT, nn.TransformerEncoder],
) -> Dict[str, Any]:
    """Extract float64 numpy block dict (per-head Q/K/V/O + FFN).

    Supports ``SmallTransformer``, ``SmallCharGPT``, ``SmallViT``, and standard
    PyTorch ``nn.TransformerEncoder``. Works transparently even if LoRA adapters
    are attached (extracts effective merged ``W + scaling * B @ A`` weights).
    """
    if isinstance(model, nn.TransformerEncoder):
        return extract_nn_transformer_blocks(model)

    blocks: List[Dict[str, Any]] = []
    for blk in model.blocks:
        h = blk.n_heads
        dh = blk.d_head
        dm = blk.d_model
        wq_t, bq_t = _linear_weight_bias_from_maybe_lora(blk.q_proj)
        wk_t, bk_t = _linear_weight_bias_from_maybe_lora(blk.k_proj)
        wv_t, bv_t = _linear_weight_bias_from_maybe_lora(blk.v_proj)
        wo_t, bo_t = _linear_weight_bias_from_maybe_lora(blk.o_proj)
        w1_t, b1_t = _linear_weight_bias_from_maybe_lora(blk.ff1)
        w2_t, b2_t = _linear_weight_bias_from_maybe_lora(blk.ff2)

        wq = wq_t.detach().cpu().to(torch.float64).numpy().copy()
        wk = wk_t.detach().cpu().to(torch.float64).numpy().copy()
        wv = wv_t.detach().cpu().to(torch.float64).numpy().copy()
        wo = wo_t.detach().cpu().to(torch.float64).numpy().copy()

        wq_h = wq.reshape(h, dh, dm)
        wk_h = wk.reshape(h, dh, dm)
        wv_h = wv.reshape(h, dh, dm)
        wo_h = wo.reshape(dm, h, dh).transpose(1, 0, 2).copy()

        bq = None if bq_t is None else bq_t.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        bk = None if bk_t is None else bk_t.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        bv = None if bv_t is None else bv_t.detach().cpu().to(torch.float64).numpy().reshape(h, dh).copy()
        bo = None if bo_t is None else bo_t.detach().cpu().to(torch.float64).numpy().copy()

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
                "W_ff1": w1_t.detach().cpu().to(torch.float64).numpy().copy(),
                "W_ff2": w2_t.detach().cpu().to(torch.float64).numpy().copy(),
                "b_ff1": None if b1_t is None else b1_t.detach().cpu().to(torch.float64).numpy().copy(),
                "b_ff2": None if b2_t is None else b2_t.detach().cpu().to(torch.float64).numpy().copy(),
                "norm1_weight": None
                if blk.norm1.weight is None
                else blk.norm1.weight.detach().cpu().to(torch.float64).numpy().copy(),
                "norm2_weight": None
                if blk.norm2.weight is None
                else blk.norm2.weight.detach().cpu().to(torch.float64).numpy().copy(),
            }
        )

    wh_t, bh_t = _linear_weight_bias_from_maybe_lora(model.head)
    if isinstance(model, SmallViT):
        # Use patch projection matrix (d_model, patch_dim) transposed as input frame (patch_dim, d_model)
        # so embedding-style overlap APIs work directly without shape surprises!
        pe_mat = model.patch_embed.weight.detach().cpu().to(torch.float64).numpy().reshape(model.d_model, model.patch_dim).T.copy()
        pos_np = None if model.pos_embed is None else model.pos_embed.detach().cpu().to(torch.float64).numpy().squeeze(0).copy()
        return {
            "architecture": "transformer",
            "source": "SmallViT",
            "vocab_size": int(model.patch_dim),
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "d_head": model.d_head,
            "n_layers": model.n_layers,
            "d_ff": model.d_ff,
            "d_out": model.d_out,
            "activation": model.activation_name,
            "negative_slope": model.negative_slope,
            "token_embed": pe_mat,
            "patch_embed": model.patch_embed.weight.detach().cpu().to(torch.float64).numpy().copy(),
            "patch_embed_bias": None
            if model.patch_embed.bias is None
            else model.patch_embed.bias.detach().cpu().to(torch.float64).numpy().copy(),
            "cls_token": None
            if model.cls_token is None
            else model.cls_token.detach().cpu().to(torch.float64).numpy().copy(),
            "pos_embed": pos_np,
            "blocks": blocks,
            "final_norm_weight": None
            if (model.final_norm is None or model.final_norm.weight is None)
            else model.final_norm.weight.detach().cpu().to(torch.float64).numpy().copy(),
            "W_head": wh_t.detach().cpu().to(torch.float64).numpy().copy(),
            "b_head": None if bh_t is None else bh_t.detach().cpu().to(torch.float64).numpy().copy(),
        }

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
        "W_head": wh_t.detach().cpu().to(torch.float64).numpy().copy(),
        "b_head": None if bh_t is None else bh_t.detach().cpu().to(torch.float64).numpy().copy(),
    }


def match_all_parameter_norms(
    target_model: nn.Module,
    ref_model: nn.Module,
    include_biases: bool = False,
    include_norms: bool = False,
    inplace: bool = True,
) -> Dict[str, Any]:
    """Match Frobenius norms of **every** learnable weight tensor to ``ref_model``.

    Closes v0.1.1's ``nn.Linear``-only norm-matching caveat by matching:
      - ``nn.Linear`` weights
      - ``nn.Embedding`` tables (token & positional embeddings)
      - ``nn.Conv1d`` / ``nn.Conv2d`` / ``nn.Conv3d`` patch projections & kernels
      - Standalone learnable ``nn.Parameter`` weight tensors (e.g., ``wi_p``,
        ``cls_token``, ``pos_embed``, continuous input projections)
    while optionally skipping 1D biases and norm gains.
    """
    import copy

    tgt = target_model if inplace else copy.deepcopy(target_model)

    norm_param_ids = set()
    for mod in tgt.modules():
        if isinstance(mod, (RMSNorm, nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            for p in mod.parameters(recurse=False):
                norm_param_ids.add(id(p))

    ref_params = dict(ref_model.named_parameters())
    tgt_params = list(tgt.named_parameters())

    matched_names: List[str] = []
    skipped_names: List[str] = []
    before_norms: Dict[str, float] = {}
    after_norms: Dict[str, float] = {}
    ref_norms: Dict[str, float] = {}
    max_rel_diff = 0.0

    with torch.no_grad():
        for name, p_tgt in tgt_params:
            if not p_tgt.requires_grad:
                skipped_names.append(name)
                continue
            if not include_biases and (name.endswith(".bias") or name == "bias"):
                skipped_names.append(name)
                continue
            if not include_norms and id(p_tgt) in norm_param_ids:
                skipped_names.append(name)
                continue
            p_ref = ref_params.get(name)
            if p_ref is None or p_ref.shape != p_tgt.shape:
                skipped_names.append(name)
                continue

            n_ref = float(torch.linalg.norm(p_ref.detach().double()).item())
            n_tgt = float(torch.linalg.norm(p_tgt.detach().double()).item())
            if n_tgt <= 1e-30:
                skipped_names.append(name)
                continue

            before_norms[name] = n_tgt
            ref_norms[name] = n_ref
            scale = n_ref / n_tgt
            p_tgt.copy_((p_tgt.detach().double() * scale).to(device=p_tgt.device, dtype=p_tgt.dtype))
            n_after = float(torch.linalg.norm(p_tgt.detach().double()).item())
            after_norms[name] = n_after
            rel = abs(n_after - n_ref) / max(n_ref, 1e-30)
            if rel > max_rel_diff:
                max_rel_diff = rel
            matched_names.append(name)

    return {
        "model": tgt,
        "n_matched": len(matched_names),
        "n_skipped": len(skipped_names),
        "matched_names": matched_names,
        "skipped_names": skipped_names,
        "before_norms": before_norms,
        "after_norms": after_norms,
        "ref_norms": ref_norms,
        "max_rel_diff": float(max_rel_diff),
    }


class SmallRecurrentTrunk(nn.Module):
    """Multi-layer stateful GRU/RNN trunk exposing layer trajectories and canonical state_dict keys.

    Matches ``small_matrix_rmt.runtime.NumpyFP64RecurrentTrunk.from_state_dict_numpy``
    directly via ``rnn.weight_ih_l{i}`` / ``rnn.weight_hh_l{i}`` / ``head.{weight,bias}``.
    """

    def __init__(
        self,
        d_in: int,
        d_hid: int,
        n_layers: int = 3,
        d_out: Optional[int] = 1,
        cell: str = "gru",
        bias: bool = True,
    ) -> None:
        super().__init__()
        c = str(cell).lower()
        if c not in ("gru", "rnn"):
            raise ValueError(f"Unsupported cell {cell!r}; expected 'gru' or 'rnn'.")
        if int(n_layers) < 1 or int(d_in) < 1 or int(d_hid) < 1:
            raise ValueError("d_in, d_hid, and n_layers must all be positive integers.")
        self.d_in = int(d_in)
        self.d_hid = int(d_hid)
        self.n_layers = int(n_layers)
        self.d_out = None if (d_out is None or int(d_out) <= 0) else int(d_out)
        self.cell = c
        self.bias = bool(bias)
        if c == "gru":
            self.rnn: nn.Module = nn.GRU(
                self.d_in, self.d_hid, num_layers=self.n_layers, batch_first=True, bias=self.bias
            )
        else:
            self.rnn = nn.RNN(
                self.d_in,
                self.d_hid,
                num_layers=self.n_layers,
                nonlinearity="tanh",
                batch_first=True,
                bias=self.bias,
            )
        self.head: nn.Module = (
            nn.Linear(self.d_hid, self.d_out, bias=self.bias)
            if self.d_out is not None
            else nn.Identity()
        )

    def _run_layer_seq(self, idx: int, u_seq: torch.Tensor) -> torch.Tensor:
        w_ih = getattr(self.rnn, f"weight_ih_l{idx}")
        w_hh = getattr(self.rnn, f"weight_hh_l{idx}")
        b_ih = getattr(self.rnn, f"bias_ih_l{idx}", None)
        b_hh = getattr(self.rnn, f"bias_hh_l{idx}", None)
        bsz, seq_len, _ = u_seq.shape
        gi_seq = F.linear(u_seq, w_ih, b_ih)
        h = torch.zeros((bsz, self.d_hid), device=u_seq.device, dtype=u_seq.dtype)
        outs: List[torch.Tensor] = []
        d = self.d_hid
        for t in range(seq_len):
            gi = gi_seq[:, t, :]
            gh = F.linear(h, w_hh, b_hh)
            if self.cell == "rnn":
                h = torch.tanh(gi + gh)
            else:
                r = torch.sigmoid(gi[:, :d] + gh[:, :d])
                z = torch.sigmoid(gi[:, d : 2 * d] + gh[:, d : 2 * d])
                n = torch.tanh(gi[:, 2 * d :] + r * gh[:, 2 * d :])
                h = (1.0 - z) * n + z * h
            outs.append(h)
        return torch.stack(outs, dim=1)

    def forward_states(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return per-layer hidden trajectory tensors ``[h_seq_0, ..., h_seq_{L-1}]``."""
        if x.ndim != 3 or int(x.shape[2]) != self.d_in:
            raise ValueError(f"Expected 3D input (B, T, {self.d_in}), got {tuple(x.shape)}.")
        states: List[torch.Tensor] = []
        u = x
        for i in range(self.n_layers):
            u = self._run_layer_seq(i, u)
            states.append(u)
        return states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_states(x)[-1])


__all__ = [
    "HOMOGENEOUS_ACTIVATIONS",
    "SMOOTH_ACTIVATIONS",
    "SUPPORTED_ACTIVATIONS",
    "RMSNorm",
    "SmallMLP",
    "PreRMSNormResBlock",
    "SmallResMLP",
    "SmallRecurrentTrunk",
    "PreRMSNormTransformerBlock",
    "SmallTransformer",
    "SmallViT",
    "SmallCharGPT",
    "extract_sequential_linear_chain",
    "extract_resmlp_blocks",
    "extract_transformer_blocks",
    "extract_nn_transformer_blocks",
    "match_all_parameter_norms",
]
