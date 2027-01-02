"""small_matrix_rmt.programming: Unified Concept-Level Weight-Space Programming.

Unites the full closed loop:
  select_seed -> instantiate -> diagnose -> localize -> extract
  -> compile(etf / direct_sum / etf_comp / outline_scratchpad)
  -> verify_round_trip(delta_sub, delta_cone, delta_func)

Implements Direction B: ``OutlineScratchpadModel`` pairing a Layer-1 canonical
ETF outline core ``W_core^ETF`` with coordinate-aligned external layered
conditional residual bypasses ``{H_{ell,perp}}`` anchored strictly in the ETF
coordinate frame (with an ``aligned=True/False`` toggle for rotation ablation).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import adapters as _adapters
from .. import diagnostics as _diag
from .. import extraction as _ext
from .. import instantiation as _inst
from .. import lora as _lora

ArrayLike = Union[np.ndarray, torch.Tensor]
_EPS = 1e-12

COMPILE_MODES = ("etf", "proj", "direct_sum", "etf_comp", "outline_scratchpad")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_f64_np(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return np.asarray(x, dtype=np.float64).copy()


def _orthonormalize_rows(U: ArrayLike) -> np.ndarray:
    arr = _to_f64_np(U)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D basis (r, d_in), got shape {arr.shape}.")
    if arr.shape[0] == 0:
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    if np.linalg.norm(arr @ arr.T - np.eye(arr.shape[0]), "fro") < 1e-11:
        return arr
    q, r_mat = np.linalg.qr(arr.T, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    return (q * signs[None, :]).T.copy()


def _haar_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.array([[1.0 if rng.random() >= 0.5 else -1.0]], dtype=np.float64)
    g = rng.standard_normal((n, n))
    q, r_mat = np.linalg.qr(g)
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _haar_stiefel_cols(r: int, d: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((d, r))
    q, r_mat = np.linalg.qr(g, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _svd_factor(
    mat: np.ndarray,
    rank: Optional[int] = None,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return ``(U_left, V_right, full_rank)`` with ``U_left @ V_right ~= mat``."""
    m, n = mat.shape
    f_norm = float(np.linalg.norm(mat, "fro"))
    if f_norm <= tol:
        return np.zeros((m, 0), dtype=np.float64), np.zeros((0, n), dtype=np.float64), 0
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    full_rank = int(np.sum(s > tol * max(1.0, float(s[0]))))
    if full_rank == 0:
        return np.zeros((m, 0), dtype=np.float64), np.zeros((0, n), dtype=np.float64), 0
    k = full_rank if rank is None else max(0, min(int(rank), full_rank))
    if k == 0:
        return np.zeros((m, 0), dtype=np.float64), np.zeros((0, n), dtype=np.float64), full_rank
    sqrt_s = np.sqrt(s[:k])
    u_left = u[:, :k] * sqrt_s[None, :]
    v_right = sqrt_s[:, None] * vt[:k, :]
    return u_left, v_right, full_rank


def _apply_activation_torch(t: torch.Tensor, name: str, neg_slope: float = 0.01) -> torch.Tensor:
    nm = name.lower()
    if nm == "identity":
        return t
    if nm == "relu":
        return F.relu(t)
    if nm == "leaky_relu":
        return F.leaky_relu(t, negative_slope=neg_slope)
    if nm == "gelu":
        return F.gelu(t)
    if nm == "silu":
        return F.silu(t)
    if nm == "tanh":
        return torch.tanh(t)
    raise ValueError(f"Unsupported activation: {name!r}.")


def _build_antithetic_etf_and_decoder(
    U_hat: np.ndarray,
    d_core: int,
    target_norm: Optional[Union[float, str]] = "kaiming",
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact antithetic ETF core ``W_core``, frame ``Q_f``, and linear decoder ``D_etf``.

    For ReLU activation on ``h_core = ReLU(W_core @ x)``, satisfies
    ``D_etf @ h_core == U_hat @ x`` identically for all ``x`` when ``d_core >= 2 * r``.
    """
    u_orth = _orthonormalize_rows(U_hat)
    r, d_in = u_orth.shape
    if r == 0:
        return (
            np.zeros((d_core, d_in), dtype=np.float64),
            np.zeros((0, d_core), dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
        )
    if d_core < 2 * r:
        raise ValueError(f"Antithetic ETF outline requires d_core >= 2*r ({2 * r}), got {d_core}.")
    half = d_core // 2
    rng = np.random.default_rng(seed)
    q_f = _haar_stiefel_cols(r, half, rng)  # (half, r), Q_f^T Q_f = I_r
    f_anti = np.vstack([q_f, -q_f]) / math.sqrt(2.0)  # (2*half, r)
    if f_anti.shape[0] < d_core:
        f_anti = np.vstack([f_anti, np.zeros((d_core - f_anti.shape[0], r), dtype=np.float64)])
    w_unit = f_anti @ u_orth  # ||w_unit||_F = sqrt(r)
    if target_norm is None:
        scale = 1.0
    elif target_norm == "kaiming":
        scale = math.sqrt(2.0 * float(d_core) / float(r))
    else:
        scale = float(target_norm) / math.sqrt(float(r))
    w_core = scale * w_unit
    # Exact antithetic decoder: (1 / scale) * F_anti^T * 2
    # Check: for z = U_hat x, p = (scale/sqrt(2)) Q_f z.
    # ReLU(p) - ReLU(-p) = (scale/sqrt(2)) Q_f z.
    # (sqrt(2)/scale) Q_f^T (ReLU(p) - ReLU(-p)) = z = U_hat x!
    d_etf = (2.0 / max(scale, _EPS)) * f_anti.T  # (r, d_core)
    return w_core, d_etf, f_anti


# ---------------------------------------------------------------------------
# Dataclasses: ConceptCore, LayerResidualBypass, ResidualScratchpad, ConceptProgram
# ---------------------------------------------------------------------------

@dataclass
class ConceptCore:
    """Canonical concept core descriptor unifying extraction, compilation & diagnostics."""

    U_hat: np.ndarray
    W_core: np.ndarray
    geometry: str
    kappa2: float
    mu_dead: float
    depth_k: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return int(self.U_hat.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.U_hat.shape[1]) if self.U_hat.ndim == 2 else 0

    @property
    def d_hid(self) -> int:
        return int(self.W_core.shape[0]) if self.W_core.ndim == 2 else 0

    def to_dict(self, include_arrays: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "geometry": self.geometry,
            "rank": self.rank,
            "d_in": self.d_in,
            "d_hid": self.d_hid,
            "kappa2": float(self.kappa2),
            "mu_dead": float(self.mu_dead),
            "depth_k": int(self.depth_k),
            "metadata": _inst.to_json_safe(self.metadata),
        }
        if include_arrays:
            out["U_hat"] = self.U_hat.tolist()
            out["W_core"] = self.W_core.tolist()
        return _inst.assert_finite_json(out)


@dataclass
class LayerResidualBypass:
    """Single-layer coordinate-aligned conditional residual bypass ``H_{ell,perp}``."""

    layer_idx: int
    U_left: np.ndarray
    V_right: np.ndarray
    bias: Optional[np.ndarray]
    weight_core: Optional[np.ndarray]
    alignment_frame: np.ndarray
    mode: str = "additive_weight"
    full_rank: int = 0

    @property
    def r_res(self) -> int:
        return int(self.U_left.shape[1]) if self.U_left.ndim == 2 else 0

    @property
    def shape(self) -> Tuple[int, int]:
        d_out = int(self.U_left.shape[0]) if self.U_left.ndim == 2 else 0
        d_in = int(self.V_right.shape[1]) if self.V_right.ndim == 2 else 0
        return (d_out, d_in)

    def effective_residual_weight(self) -> np.ndarray:
        if self.r_res == 0:
            return np.zeros(self.shape, dtype=np.float64)
        return (self.U_left @ self.V_right) @ self.alignment_frame

    def to_dict(self) -> Dict[str, Any]:
        return _inst.assert_finite_json(
            {
                "layer_idx": int(self.layer_idx),
                "mode": self.mode,
                "shape": list(self.shape),
                "r_res": self.r_res,
                "full_rank": int(self.full_rank),
                "has_bias": self.bias is not None,
                "has_weight_core": self.weight_core is not None,
            }
        )


@dataclass
class ResidualScratchpad:
    """External layered conditional residual scratchpad anchored to the ETF core frame."""

    bypasses: List[LayerResidualBypass]
    residual_rank: Optional[int]
    aligned: bool
    frame_dim: int
    depth_k: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def total_params(self) -> int:
        total = 0
        for bp in self.bypasses:
            total += int(bp.U_left.size + bp.V_right.size)
        return total

    def dense_params(self) -> int:
        total = 0
        for bp in self.bypasses:
            d_out, d_in = bp.shape
            total += int(d_out * d_in)
        return total

    def compression_ratio(self) -> float:
        dense = self.dense_params()
        if dense <= 0:
            return 0.0
        return float(self.total_params() / float(dense))

    def to_dict(self) -> Dict[str, Any]:
        return _inst.assert_finite_json(
            {
                "depth_k": int(self.depth_k),
                "frame_dim": int(self.frame_dim),
                "aligned": bool(self.aligned),
                "residual_rank": None if self.residual_rank is None else int(self.residual_rank),
                "n_bypasses": len(self.bypasses),
                "total_params": self.total_params(),
                "dense_params": self.dense_params(),
                "compression_ratio": self.compression_ratio(),
                "bypasses": [bp.to_dict() for bp in self.bypasses],
                "metadata": _inst.to_json_safe(self.metadata),
            }
        )


# ---------------------------------------------------------------------------
# Direction B: OutlineScratchpadModel (ETF Outline Core ⊕ Aligned Residual Bypass)
# ---------------------------------------------------------------------------

class OutlineScratchpadModel(nn.Module):
    """Layer-1 canonical ETF outline core ``W_core^ETF`` ⊕ external residual scratchpad.

    All core and scratchpad tensors are stored as frozen registered buffers outside
    ``self.head`` so calling ``reset_parameters()`` on downstream layers (or
    ``reset_downstream()``) never overwrites either the ETF outline core or its
    coordinate-aligned conditional residual bypasses ``{H_{ell,perp}}``.

    Toggling ``aligned=False`` applies a norm-, spectrum-, and rank-preserving
    Haar orthogonal misalignment matrix to the ETF coordinate frame interface,
    isolating the exact contribution of ETF coordinate alignment.
    """

    def __init__(
        self,
        W_core: ArrayLike,
        etf_decoder: ArrayLike,
        core_to_hidden: ArrayLike,
        head_layers: Sequence[nn.Linear],
        U_hat: ArrayLike,
        activation: str = "relu",
        negative_slope: float = 0.01,
        l1_bias: Optional[ArrayLike] = None,
        l1_perp_u: Optional[ArrayLike] = None,
        l1_perp_v: Optional[ArrayLike] = None,
        layer_bypasses: Optional[Sequence[LayerResidualBypass]] = None,
        aligned: bool = True,
        depth_k: int = 1,
        residual_rank: Optional[int] = None,
        misalign_seed: int = 9991,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        w_core_np = _to_f64_np(W_core)
        d_etf_np = _to_f64_np(etf_decoder)
        c1_np = _to_f64_np(core_to_hidden)
        u_hat_np = _orthonormalize_rows(U_hat)

        self.d_in = int(w_core_np.shape[1])
        self.d_core = int(w_core_np.shape[0])
        self.d_hid_1 = int(c1_np.shape[0])
        self.rank = int(u_hat_np.shape[0])
        self.depth_k = int(depth_k)
        self.activation_name = str(activation).lower()
        self.negative_slope = float(negative_slope)
        self.aligned = bool(aligned)
        self.residual_rank = None if residual_rank is None else int(residual_rank)
        self._misalign_seed = int(misalign_seed)
        self._full_rank_l1_perp = 0

        self.register_buffer("W_core", torch.tensor(w_core_np, dtype=dtype, device=dev))
        self.register_buffer("etf_decoder", torch.tensor(d_etf_np, dtype=dtype, device=dev))
        self.register_buffer("core_to_hidden", torch.tensor(c1_np, dtype=dtype, device=dev))
        self.register_buffer("U_hat", torch.tensor(u_hat_np, dtype=dtype, device=dev))

        # Frame alignment matrix operating strictly in the canonical r-D ETF frame
        if self.aligned or self.rank == 0:
            frame_np = np.eye(self.rank, dtype=np.float64)
        else:
            frame_np = _haar_orthogonal(self.rank, np.random.default_rng(self._misalign_seed))
        self.register_buffer("core_frame_rot", torch.tensor(frame_np, dtype=dtype, device=dev))

        # Optional Layer-1 bias & orthogonal input complement R_{1,perp}
        if l1_bias is not None:
            self.register_buffer("l1_bias", torch.tensor(_to_f64_np(l1_bias), dtype=dtype, device=dev))
        else:
            self.l1_bias = None

        if l1_perp_u is not None and l1_perp_v is not None:
            pu_np = _to_f64_np(l1_perp_u)
            pv_np = _to_f64_np(l1_perp_v)
            self._full_rank_l1_perp = int(pu_np.shape[1])
        else:
            pu_np = np.zeros((self.d_hid_1, 0), dtype=np.float64)
            pv_np = np.zeros((0, self.d_in), dtype=np.float64)
        self.register_buffer("l1_perp_u", torch.tensor(pu_np, dtype=dtype, device=dev))
        self.register_buffer("l1_perp_v", torch.tensor(pv_np, dtype=dtype, device=dev))

        # Layered conditional residual bypasses {H_{ell,perp}} for ell = 2..k*
        bypasses = list(layer_bypasses) if layer_bypasses is not None else []
        self._n_bypasses = len(bypasses)
        self._bypass_meta: List[Dict[str, Any]] = []
        for idx, bp in enumerate(bypasses):
            d_out_l, d_in_l = bp.shape
            wc_np = (
                np.zeros((d_out_l, d_in_l), dtype=np.float64)
                if bp.weight_core is None
                else _to_f64_np(bp.weight_core)
            )
            af_np = _to_f64_np(bp.alignment_frame)
            if not self.aligned and d_in_l > 0:
                af_np = _haar_orthogonal(
                    d_in_l, np.random.default_rng(self._misalign_seed + 100 + idx)
                )
            self.register_buffer(f"res_w_core_{idx}", torch.tensor(wc_np, dtype=dtype, device=dev))
            self.register_buffer(f"res_u_{idx}", torch.tensor(_to_f64_np(bp.U_left), dtype=dtype, device=dev))
            self.register_buffer(f"res_v_{idx}", torch.tensor(_to_f64_np(bp.V_right), dtype=dtype, device=dev))
            self.register_buffer(f"res_frame_{idx}", torch.tensor(af_np, dtype=dtype, device=dev))
            if bp.bias is not None:
                self.register_buffer(
                    f"res_b_{idx}", torch.tensor(_to_f64_np(bp.bias), dtype=dtype, device=dev)
                )
            else:
                setattr(self, f"res_b_{idx}", None)
            self._bypass_meta.append(
                {
                    "layer_idx": int(bp.layer_idx),
                    "mode": bp.mode,
                    "full_rank": int(bp.full_rank),
                    "has_weight_core": bp.weight_core is not None,
                    "has_bias": bp.bias is not None,
                }
            )

        self.head = nn.ModuleList([copy.deepcopy(lin).to(device=dev, dtype=dtype) for lin in head_layers])

    def _act(self, t: torch.Tensor) -> torch.Tensor:
        return _apply_activation_torch(t, self.activation_name, self.negative_slope)

    def encode_core(self, x: torch.Tensor) -> torch.Tensor:
        """Compute canonical Layer-1 ETF outline coordinates ``h_core = phi(W_core x)``."""
        return F.relu(F.linear(x, self.W_core))

    def decode_core(self, h_core: torch.Tensor) -> torch.Tensor:
        """Decode ``z_U = x @ U_hat^T`` from antithetic ETF activations (exact for ReLU)."""
        z_u = F.linear(h_core, self.etf_decoder)
        if self.rank > 0:
            z_u = F.linear(z_u, self.core_frame_rot)
        return z_u

    def forward_trunk(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through ETF outline core + coordinate-aligned scratchpad layers ``1..k*``."""
        h_core = self.encode_core(x)
        z_u = self.decode_core(h_core)
        z1 = F.linear(z_u, self.core_to_hidden)
        if self.l1_perp_u.shape[1] > 0:
            z1 = z1 + F.linear(F.linear(x, self.l1_perp_v), self.l1_perp_u)
        if self.l1_bias is not None:
            z1 = z1 + self.l1_bias
        h = self._act(z1)

        for idx in range(self._n_bypasses):
            w_core_l = getattr(self, f"res_w_core_{idx}")
            u_l = getattr(self, f"res_u_{idx}")
            v_l = getattr(self, f"res_v_{idx}")
            af_l = getattr(self, f"res_frame_{idx}")
            b_l = getattr(self, f"res_b_{idx}")
            z_l = F.linear(h, w_core_l)
            if u_l.shape[1] > 0:
                h_aligned = F.linear(h, af_l)
                z_l = z_l + F.linear(F.linear(h_aligned, v_l), u_l)
            if b_l is not None:
                z_l = z_l + b_l
            h = self._act(z_l)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_trunk(x)
        n_head = len(self.head)
        for i, layer in enumerate(self.head):
            h = layer(h)
            if i < n_head - 1:
                h = self._act(h)
        return h

    def apply_frame_rotation(self, Q: ArrayLike, update_alignment: Optional[bool] = None) -> None:
        """Rotate canonical ETF coordinates by ``Q in O(r)`` (``U_hat -> Q U_hat``).

        When ``update_alignment`` is True (defaults to ``self.aligned``), updates
        ``core_frame_rot`` by ``Q^T`` so all downstream bypasses remain aligned and
        model outputs are invariant to machine precision. Setting
        ``update_alignment=False`` breaks alignment while preserving every norm and
        singular value!
        """
        q_np = _to_f64_np(Q)
        if q_np.shape != (self.rank, self.rank):
            raise ValueError(f"Expected Q of shape ({self.rank}, {self.rank}), got {q_np.shape}.")
        if float(np.linalg.norm(q_np.T @ q_np - np.eye(self.rank), "fro")) > 1e-8:
            raise ValueError("Q must be orthogonal (Q^T Q == I_r).")

        do_align = self.aligned if update_alignment is None else bool(update_alignment)
        dev = self.W_core.device
        dt = self.W_core.dtype
        q_t = torch.tensor(q_np, dtype=torch.float64, device="cpu")
        with torch.no_grad():
            # W_core <- W_core @ (U_hat^T Q^T U_hat) preserves W_core norm/spectrum while rotating frame!
            u_np = self.U_hat.detach().double().cpu().numpy()
            w_np = self.W_core.detach().double().cpu().numpy()
            d_np = self.etf_decoder.detach().double().cpu().numpy()
            f_np = self.core_frame_rot.detach().double().cpu().numpy()

            u_new = q_np @ u_np
            # Map W_core's right factor from U_hat to u_new = Q U_hat:
            # W_core = F_anti @ scale @ U_hat => W_core_new = F_anti @ scale @ (Q @ U_hat)
            # = W_core @ (I - U_hat^T U_hat + U_hat^T Q U_hat)
            p_u = u_np.T @ u_np
            rot_in = (np.eye(self.d_in) - p_u) + (u_np.T @ q_np @ u_np)
            w_new = w_np @ rot_in
            # Decoder d_np recovers the vector z multiplying F_anti, which is now Q @ U_hat x;
            # keep d_np unchanged and compensate via core_frame_rot <- core_frame_rot @ Q^T.
            d_new = d_np
            f_new = (f_np @ q_np.T) if do_align else f_np

            self.U_hat.copy_(torch.tensor(u_new, dtype=dt, device=dev))
            self.W_core.copy_(torch.tensor(w_new, dtype=dt, device=dev))
            self.etf_decoder.copy_(torch.tensor(d_new, dtype=dt, device=dev))
            self.core_frame_rot.copy_(torch.tensor(f_new, dtype=dt, device=dev))
            _ = q_t

    def set_aligned(self, aligned: bool, seed: Optional[int] = None) -> None:
        """Toggle ETF coordinate alignment between aligned (``True``) and rotated ablation."""
        self.aligned = bool(aligned)
        eff_seed = self._misalign_seed if seed is None else int(seed)
        dev = self.W_core.device
        dt = self.W_core.dtype
        with torch.no_grad():
            if self.aligned:
                if self.rank > 0:
                    self.core_frame_rot.copy_(torch.eye(self.rank, dtype=dt, device=dev))
                for idx in range(self._n_bypasses):
                    af = getattr(self, f"res_frame_{idx}")
                    af.copy_(torch.eye(af.shape[0], dtype=dt, device=dev))
            else:
                if self.rank > 0:
                    q0 = _haar_orthogonal(self.rank, np.random.default_rng(eff_seed))
                    self.core_frame_rot.copy_(torch.tensor(q0, dtype=dt, device=dev))
                for idx in range(self._n_bypasses):
                    af = getattr(self, f"res_frame_{idx}")
                    qi = _haar_orthogonal(af.shape[0], np.random.default_rng(eff_seed + 100 + idx))
                    af.copy_(torch.tensor(qi, dtype=dt, device=dev))

    def reset_downstream(self, seed: Optional[int] = None, match_kaiming_norm: bool = True) -> None:
        """Reinitialize ONLY trainable ``self.head`` layers (core & scratchpad untouched)."""
        if seed is not None:
            torch.manual_seed(int(seed))
        for lin in self.head:
            lin.reset_parameters()
            if match_kaiming_norm:
                with torch.no_grad():
                    target = math.sqrt(2.0 * float(lin.out_features))
                    cur = float(torch.linalg.norm(lin.weight.double(), ord="fro").item())
                    if cur > _EPS:
                        lin.weight.mul_(target / cur)

    def get_scratchpad(self) -> ResidualScratchpad:
        """Export current layered residual bypasses as a ``ResidualScratchpad`` dataclass."""
        bypasses: List[LayerResidualBypass] = []
        if self.l1_perp_u.shape[1] > 0:
            bypasses.append(
                LayerResidualBypass(
                    layer_idx=1,
                    U_left=_to_f64_np(self.l1_perp_u),
                    V_right=_to_f64_np(self.l1_perp_v),
                    bias=_to_f64_np(self.l1_bias) if self.l1_bias is not None else None,
                    weight_core=None,
                    alignment_frame=np.eye(self.d_in, dtype=np.float64),
                    mode="input_complement",
                    full_rank=self._full_rank_l1_perp,
                )
            )
        for idx, meta in enumerate(self._bypass_meta):
            b_buf = getattr(self, f"res_b_{idx}")
            wc_buf = getattr(self, f"res_w_core_{idx}")
            bypasses.append(
                LayerResidualBypass(
                    layer_idx=int(meta["layer_idx"]),
                    U_left=_to_f64_np(getattr(self, f"res_u_{idx}")),
                    V_right=_to_f64_np(getattr(self, f"res_v_{idx}")),
                    bias=None if b_buf is None else _to_f64_np(b_buf),
                    weight_core=_to_f64_np(wc_buf) if meta["has_weight_core"] else None,
                    alignment_frame=_to_f64_np(getattr(self, f"res_frame_{idx}")),
                    mode=str(meta["mode"]),
                    full_rank=int(meta["full_rank"]),
                )
            )
        return ResidualScratchpad(
            bypasses=bypasses,
            residual_rank=self.residual_rank,
            aligned=self.aligned,
            frame_dim=self.rank,
            depth_k=self.depth_k,
            metadata={
                "d_core": self.d_core,
                "d_hid_1": self.d_hid_1,
                "activation": self.activation_name,
            },
        )


def compile_outline_scratchpad(
    teacher: nn.Module,
    U_hat: ArrayLike,
    depth_k: int = 2,
    residual_rank: Optional[int] = None,
    core_subspace_per_layer: Optional[Dict[int, ArrayLike]] = None,
    aligned: bool = True,
    target_norm: Optional[Union[float, str]] = "kaiming",
    seed: int = 0,
    misalign_seed: int = 9991,
    include_layer1_complement: bool = True,
    dtype: Optional[torch.dtype] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> OutlineScratchpadModel:
    """Decompose a sequential MLP into ``W_core^ETF ⊕ {H_{ell,perp}}_{ell=2}^{k*}``.

    When ``residual_rank is None`` and ``aligned=True`` (and ``include_layer1_complement=True``),
    reproduces ``teacher(x)`` identically to floating-point precision while keeping
    Layer-1 canonical ETF conditioning (``kappa_2 = 1.000``, ``mu_dead = 0.0``) and
    storing all conditional residual bypasses externally outside ``model.head``.
    """
    ws_t, bs_t, act_name, neg_slope = _adapters.extract_sequential_linear_chain(teacher)
    n_layers = len(ws_t)
    if n_layers < 2:
        raise ValueError(f"compile_outline_scratchpad requires >= 2 linear layers, got {n_layers}.")
    k_eff = max(1, min(int(depth_k), n_layers - 1))

    ref_w = ws_t[0]
    use_dt = ref_w.dtype if dtype is None else dtype
    use_dev = ref_w.device if device is None else torch.device(device)

    ws_np = [_to_f64_np(w) for w in ws_t]
    bs_np = None if bs_t is None else [None if b is None else _to_f64_np(b) for b in bs_t]
    u_orth = _orthonormalize_rows(U_hat)
    r, d_in = u_orth.shape
    w1 = ws_np[0]
    if w1.shape[1] != d_in:
        raise ValueError(f"U_hat d_in ({d_in}) != teacher Layer-1 d_in ({w1.shape[1]}).")
    d_hid_1 = w1.shape[0]
    d_core = max(d_hid_1, 2 * r)

    w_core, d_etf, _ = _build_antithetic_etf_and_decoder(
        u_orth, d_core=d_core, target_norm=target_norm, seed=seed
    )
    c1 = w1 @ u_orth.T  # (d_hid_1, r)

    l1_perp_u: Optional[np.ndarray] = None
    l1_perp_v: Optional[np.ndarray] = None
    if include_layer1_complement and d_in > r:
        p_perp = np.eye(d_in, dtype=np.float64) - u_orth.T @ u_orth
        w1_perp = w1 @ p_perp
        l1_perp_u, l1_perp_v, _ = _svd_factor(w1_perp, rank=residual_rank)

    bypasses: List[LayerResidualBypass] = []
    for l_idx in range(1, k_eff):
        w_l = ws_np[l_idx]
        b_l = None if bs_np is None else bs_np[l_idx]
        d_out_l, d_in_l = w_l.shape
        if core_subspace_per_layer is not None and (l_idx + 1) in core_subspace_per_layer:
            mat = _to_f64_np(core_subspace_per_layer[l_idx + 1])
            if mat.shape == (d_in_l, d_in_l):
                pi_c = mat
            else:
                q_c = _orthonormalize_rows(mat)
                pi_c = q_c.T @ q_c
            w_core_l = w_l @ pi_c
            h_perp_l = w_l - w_core_l
        else:
            # Zero core weight at higher layer routes full conditional residual through H_{ell,perp}
            w_core_l = np.zeros((d_out_l, d_in_l), dtype=np.float64)
            h_perp_l = w_l
        u_left, v_right, full_r = _svd_factor(h_perp_l, rank=residual_rank)
        bypasses.append(
            LayerResidualBypass(
                layer_idx=l_idx + 1,
                U_left=u_left,
                V_right=v_right,
                bias=b_l,
                weight_core=w_core_l,
                alignment_frame=np.eye(d_in_l, dtype=np.float64),
                mode="additive_weight",
                full_rank=full_r,
            )
        )

    # Extract trainable head layers linears[k_eff:]
    if hasattr(teacher, "linears"):
        head_src = list(teacher.linears[k_eff:])  # type: ignore[index]
    else:
        head_src = [m for m in teacher.modules() if isinstance(m, nn.Linear)][k_eff:]

    return OutlineScratchpadModel(
        W_core=w_core,
        etf_decoder=d_etf,
        core_to_hidden=c1,
        head_layers=head_src,
        U_hat=u_orth,
        activation=(act_name or "identity"),
        negative_slope=neg_slope,
        l1_bias=None if bs_np is None else bs_np[0],
        l1_perp_u=l1_perp_u,
        l1_perp_v=l1_perp_v,
        layer_bypasses=bypasses,
        aligned=aligned,
        depth_k=k_eff,
        residual_rank=residual_rank,
        misalign_seed=misalign_seed,
        dtype=use_dt,
        device=use_dev,
    )


def procrustes_align_frame(
    u_ref: ArrayLike,
    u_new: ArrayLike,
    min_sv_tol: float = 1e-6,
    return_info: bool = False,
) -> Union[Tuple[np.ndarray, float], Dict[str, Any]]:
    """Closed-form orthogonal Procrustes alignment with deterministic positive-diag QR and sv guard."""
    def _pos_qr_rows(mat: ArrayLike) -> np.ndarray:
        arr = _to_f64_np(mat)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D frame basis (r, d_in), got {arr.shape}.")
        if arr.shape[0] == 0:
            return arr
        q, r_mat = np.linalg.qr(arr.T, mode="reduced")
        signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
        return (q * signs[None, :]).T

    ur = _pos_qr_rows(u_ref)
    un = _pos_qr_rows(u_new)
    if ur.shape != un.shape:
        raise ValueError(f"u_ref and u_new must share shape (r, d_in), got {ur.shape} vs {un.shape}.")
    if ur.shape[0] == 0:
        q_empty = np.zeros((0, 0), dtype=np.float64)
        if not return_info:
            return q_empty, 0.0
        return {"Q_star": q_empty, "align_err": 0.0, "s_min": 0.0, "is_degenerate": False, "sv": []}
    m = ur @ un.T
    u, s, vt = np.linalg.svd(m, full_matrices=False)
    q_star = u @ vt
    align_err = float(np.linalg.norm(q_star @ un - ur, "fro"))
    s_min = float(s[-1])
    is_deg = bool(s_min < float(min_sv_tol))
    if not return_info:
        return q_star, align_err
    return {
        "Q_star": q_star,
        "align_err": align_err,
        "s_min": s_min,
        "is_degenerate": is_deg,
        "sv": [float(v) for v in s],
    }


def _procrustes_align_rows(u_new: np.ndarray, u_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Internal helper returning ``(Q_star, Q_star @ u_new)`` via ``procrustes_align_frame``."""
    q_star, _ = procrustes_align_frame(u_ref, u_new)
    return q_star, q_star @ u_new


class MultiModelOutlineScratchpad(nn.Module):
    """Exact Theorem U3(2) multi-model ETF outline + coordinate-aligned residual scratchpad.

    Zero neural distillation error and zero real data:
      1. Canonical Layer-1 ETF outline core ``W_core^ETF`` (``kappa_2 = 1.000``,
         ``mu_dead = 0``) with exact antithetic linear decoder
         ``D_etf @ ReLU(W_core^ETF x) == U_hat @ x = s_hat(x)``. Setting ``W_{1,perp} = 0``
         silences 100% of orthogonal nuisances in ``S_0^perp`` before Layer 2.
      2. Coordinate-aligned pooled Layer-2 residual scratchpad ``H_{2,perp}(s_hat)``:
         per-source ETF-projected Layer-1 map ``C1_m = W1_m U_hat^T`` plus compact
         rank-``r_res`` ridge-projected readout ``A_m`` learned strictly on pure
         concept-space probes ``S ~ N(0, I_{r1})`` via Layer-1-residualized MAXVAR CCA.
         ``encode(x)`` returns ``concat(h_core [d_hid - r_res], h_res [r_res])`` of
         exact dimension ``d_hid``. Under an aligned ``O(r1)`` frame rotation, the
         downstream residual pathway (``s_aligned`` and ``h_res``) is invariant to
         ``< 1e-12``, whereas the raw outline half ``h_core = ReLU(W_core x)`` rotates
         with the outline basis (contrast with ``OutlineScratchpadModel.forward_trunk``,
         which decodes back into the fixed Layer-1 frame before returning).
      3. All tensors are frozen registered buffers (immune to downstream
         ``reset_parameters()``). Toggling ``aligned=False`` applies a norm- and
         spectrum-preserving Haar ``O(r1)`` misalignment at the ETF frame boundary.
    """

    def __init__(
        self,
        u0_hat: ArrayLike,
        w_core: ArrayLike,
        d_etf: ArrayLike,
        c1_list: Sequence[ArrayLike],
        b1_list: Sequence[Optional[ArrayLike]],
        w2_u_list: Sequence[ArrayLike],
        w2_v_list: Sequence[ArrayLike],
        b2_list: Sequence[Optional[ArrayLike]],
        a_proj_list: Sequence[ArrayLike],
        mu_list: Sequence[ArrayLike],
        d_hid: int,
        r_res: int,
        aligned: bool = True,
        misalign_seed: int = 9991,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        u_np = _orthonormalize_rows(u0_hat)
        r1 = int(u_np.shape[0])
        self.rank = r1
        self.d_in = int(u_np.shape[1]) if u_np.ndim == 2 else 0
        self.d_hid = int(d_hid)
        self.r_res = int(r_res)
        self.n_models = len(c1_list)
        self.aligned = bool(aligned)
        self._misalign_seed = int(misalign_seed)

        self.register_buffer("u0_hat", torch.tensor(u_np, dtype=dtype, device=dev))
        self.register_buffer("w_core", torch.tensor(_to_f64_np(w_core), dtype=dtype, device=dev))
        self.register_buffer("d_etf", torch.tensor(_to_f64_np(d_etf), dtype=dtype, device=dev))
        q_fr = (
            np.eye(r1, dtype=np.float64)
            if (self.aligned or r1 == 0)
            else _haar_orthogonal(r1, np.random.default_rng(self._misalign_seed))
        )
        self.register_buffer("core_frame_rot", torch.tensor(q_fr, dtype=dtype, device=dev))

        for m in range(self.n_models):
            self.register_buffer(f"c1_{m}", torch.tensor(_to_f64_np(c1_list[m]), dtype=dtype, device=dev))
            self.register_buffer(f"w2u_{m}", torch.tensor(_to_f64_np(w2_u_list[m]), dtype=dtype, device=dev))
            self.register_buffer(f"w2v_{m}", torch.tensor(_to_f64_np(w2_v_list[m]), dtype=dtype, device=dev))
            self.register_buffer(f"ap_{m}", torch.tensor(_to_f64_np(a_proj_list[m]), dtype=dtype, device=dev))
            self.register_buffer(f"mu_{m}", torch.tensor(_to_f64_np(mu_list[m]), dtype=dtype, device=dev))
            if b1_list[m] is not None:
                self.register_buffer(f"b1_{m}", torch.tensor(_to_f64_np(b1_list[m]), dtype=dtype, device=dev))
            else:
                setattr(self, f"b1_{m}", None)
            if b2_list[m] is not None:
                self.register_buffer(f"b2_{m}", torch.tensor(_to_f64_np(b2_list[m]), dtype=dtype, device=dev))
            else:
                setattr(self, f"b2_{m}", None)

    def encode(self, x: torch.Tensor, chunk_size: Optional[int] = None) -> torch.Tensor:
        """Encode inputs into exact ``d_hid``-dim ``[h_core (ETF) || h_res (scratchpad)]``."""
        if chunk_size is not None and int(chunk_size) > 0 and x.ndim >= 2 and x.shape[0] > int(chunk_size):
            cs = int(chunk_size)
            return torch.cat([self.encode(x[i : i + cs]) for i in range(0, x.shape[0], cs)], dim=0)
        h_core = F.relu(F.linear(x, self.w_core))
        s_hat = F.linear(h_core, self.d_etf)
        s_aligned = F.linear(s_hat, self.core_frame_rot)

        h_res_sum: Optional[torch.Tensor] = None
        for m in range(self.n_models):
            c1 = getattr(self, f"c1_{m}")
            b1 = getattr(self, f"b1_{m}")
            w2u = getattr(self, f"w2u_{m}")
            w2v = getattr(self, f"w2v_{m}")
            b2 = getattr(self, f"b2_{m}")
            ap = getattr(self, f"ap_{m}")
            mu = getattr(self, f"mu_{m}")

            h1 = F.relu(F.linear(s_aligned, c1, b1))
            z2 = F.linear(F.linear(h1, w2v), w2u)
            if b2 is not None:
                z2 = z2 + b2
            h2 = F.relu(z2)
            h_proj = F.linear(h2 - mu, ap)
            h_res_sum = h_proj if h_res_sum is None else (h_res_sum + h_proj)
        assert h_res_sum is not None
        h_res = h_res_sum / float(self.n_models)
        return torch.cat([h_core, h_res], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    def apply_frame_rotation(self, Q: ArrayLike, update_alignment: Optional[bool] = None) -> None:
        """Rotate canonical ETF coordinates by ``Q in O(r1)`` with optional Procrustes alignment.

        When ``update_alignment`` is True (defaults to ``self.aligned``), updates
        ``core_frame_rot`` by ``Q^T`` so the downstream residual pathway (``s_aligned``
        and ``h_res``) remains invariant to ``< 1e-12``, while the raw outline half
        ``h_core = ReLU(W_core x)`` rotates with the outline basis (contrast with
        ``OutlineScratchpadModel.forward_trunk``).
        """
        q_np = _to_f64_np(Q)
        if q_np.shape != (self.rank, self.rank):
            raise ValueError(f"Expected Q shape ({self.rank}, {self.rank}), got {q_np.shape}.")
        if float(np.linalg.norm(q_np.T @ q_np - np.eye(self.rank), "fro")) > 1e-8:
            raise ValueError("Q must be orthogonal (Q^T Q == I_r).")
        do_align = self.aligned if update_alignment is None else bool(update_alignment)
        dev = self.w_core.device
        dt = self.w_core.dtype
        with torch.no_grad():
            u_np = self.u0_hat.detach().double().cpu().numpy()
            w_np = self.w_core.detach().double().cpu().numpy()
            f_np = self.core_frame_rot.detach().double().cpu().numpy()
            p_u = u_np.T @ u_np
            rot_in = (np.eye(self.d_in) - p_u) + (u_np.T @ q_np @ u_np)
            self.u0_hat.copy_(torch.tensor(q_np @ u_np, dtype=dt, device=dev))
            self.w_core.copy_(torch.tensor(w_np @ rot_in, dtype=dt, device=dev))
            if do_align:
                self.core_frame_rot.copy_(torch.tensor(f_np @ q_np.T, dtype=dt, device=dev))

    def set_aligned(self, aligned: bool, seed: Optional[int] = None) -> None:
        """Toggle coordinate alignment on (``True``) or Haar-misaligned ablation (``False``)."""
        self.aligned = bool(aligned)
        eff_seed = self._misalign_seed if seed is None else int(seed)
        dev = self.w_core.device
        dt = self.w_core.dtype
        with torch.no_grad():
            if self.aligned or self.rank == 0:
                self.core_frame_rot.copy_(torch.eye(self.rank, dtype=dt, device=dev))
            else:
                q_m = _haar_orthogonal(self.rank, np.random.default_rng(eff_seed))
                self.core_frame_rot.copy_(torch.tensor(q_m, dtype=dt, device=dev))


def compile_multimodel_outline_scratchpad(
    src_models: Sequence[nn.Module],
    d_hid: int = 64,
    r_res: int = 32,
    w2_svd_rank: int = 24,
    n_probes: int = 4096,
    ridge_lam: float = 1e-2,
    aligned: bool = True,
    u0_anchor: Optional[ArrayLike] = None,
    r_out_fallback: Optional[int] = None,
    n_null: int = 48,
    z_stop: float = 2.5,
    seed: int = 0,
    misalign_seed: int = 9991,
    target_norm: Optional[Union[float, str]] = "kaiming",
    dtype: torch.dtype = torch.float32,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Compile Theorem U3(2) closed-form multi-model ETF outline + residual scratchpad.

    Uses ``grassmann_proj_mean`` for nuisance-free Layer-1 subspace recovery, constructs
    the antithetic ETF outline core (``d_outline = d_hid - r_res``), strips Layer-1 echoes
    on pure concept-space Gaussian probes ``S ~ N(0, I_{r1})``, runs dual MAXVAR CCA on
    residualized Layer-2 representations, and solves closed-form ridge readouts ``A_m``
    with zero real data and zero neural distillation loss.
    """
    if len(src_models) < 1:
        raise ValueError("compile_multimodel_outline_scratchpad requires at least 1 source model.")
    d_outline = int(d_hid) - int(r_res)
    if len(src_models) == 1:
        # Single-model (M=1) ablation path: Layer-1 SVD top-r subspace + Layer-2
        # residualized SVD/PCA target matching the exact [h_core || h_res] layout.
        ws0, _, _, _ = _adapters.extract_sequential_linear_chain(src_models[0])
        w1_0 = _to_f64_np(ws0[0])
        _, s1_0, vt1_0 = np.linalg.svd(w1_0, full_matrices=False)
        if r_out_fallback is not None:
            r1 = max(1, min(int(r_out_fallback), d_outline // 2, int(vt1_0.shape[0])))
        else:
            e1 = s1_0 * s1_0
            tot1 = float(np.sum(e1))
            if tot1 <= 1e-30:
                r1 = 1
            else:
                r_e95 = int(np.searchsorted(np.cumsum(e1) / tot1, 0.95, side="left")) + 1
                r1 = max(1, min(r_e95, d_outline // 2, int(vt1_0.shape[0])))
        u0_hat = vt1_0[:r1].copy()
        r_hat_raw = int(r1)
    else:
        pm = _ext.grassmann_proj_mean(
            src_models,
            r_list="energy95",
            use_deflated_null=True,
            n_null=n_null,
            z_stop=z_stop,
            seed=seed,
        )
        u0_hat = pm["U0_hat"]
        r1 = int(u0_hat.shape[0])
        if r1 == 0 or (2 * r1 > d_outline):
            fb_r = (d_outline // 2) if r_out_fallback is None else int(r_out_fallback)
            fb_r = max(1, min(fb_r, d_outline // 2))
            pm = _ext.grassmann_proj_mean(
                src_models,
                r_list="energy95",
                r_out=fb_r,
                use_deflated_null=False,
                seed=seed,
            )
            u0_hat = pm["U0_hat"]
            r1 = int(u0_hat.shape[0])
        r_hat_raw = int(pm["r_hat"])

    if u0_anchor is not None:
        anc = _orthonormalize_rows(u0_anchor)
        if anc.shape == u0_hat.shape:
            _, u0_hat = _procrustes_align_rows(u0_hat, anc)

    if d_outline < 2 * r1:
        raise ValueError(
            f"Need d_outline = d_hid - r_res ({d_outline}) >= 2*r1 ({2 * r1}) for exact antithetic ETF decoder."
        )

    w_core, d_etf, _ = _build_antithetic_etf_and_decoder(
        u0_hat, d_core=d_outline, target_norm=target_norm, seed=seed + 11
    )

    rng = np.random.default_rng(seed + 101)
    s_probes = rng.standard_normal((int(n_probes), r1))
    z_sub = s_probes @ u0_hat

    h1_etf = np.maximum(z_sub @ w_core.T, 0.0)
    h1_c = h1_etf - h1_etf.mean(axis=0, keepdims=True)
    u_b1, s_b1, _ = np.linalg.svd(h1_c, full_matrices=False)
    b1_basis = u_b1[:, (s_b1 * s_b1) > (1e-4 * s_b1[0] * s_b1[0])]

    c1_list: List[np.ndarray] = []
    b1_list: List[Optional[np.ndarray]] = []
    w2u_list: List[np.ndarray] = []
    w2v_list: List[np.ndarray] = []
    b2_list: List[Optional[np.ndarray]] = []
    h2_raw_list: List[np.ndarray] = []
    h2_perp_list: List[np.ndarray] = []
    mu_list: List[np.ndarray] = []

    for mdl in src_models:
        ws, bs, _, _ = _adapters.extract_sequential_linear_chain(mdl)
        w1 = _to_f64_np(ws[0])
        w2 = _to_f64_np(ws[1])
        b1 = None if (bs is None or bs[0] is None) else _to_f64_np(bs[0])
        b2 = None if (bs is None or bs[1] is None) else _to_f64_np(bs[1])

        c1 = w1 @ u0_hat.T
        w2_u, w2_v, _ = _svd_factor(w2, rank=w2_svd_rank)
        w2_eff = w2_u @ w2_v

        z1 = s_probes @ c1.T + (0.0 if b1 is None else b1[None, :])
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ w2_eff.T + (0.0 if b2 is None else b2[None, :])
        h2 = np.maximum(z2, 0.0)
        mu = h2.mean(axis=0)
        h2_c = h2 - mu[None, :]
        h2_perp = h2_c - b1_basis @ (b1_basis.T @ h2_c)

        c1_list.append(c1)
        b1_list.append(b1)
        w2u_list.append(w2_u)
        w2v_list.append(w2_v)
        b2_list.append(b2)
        h2_raw_list.append(h2_c)
        h2_perp_list.append(h2_perp)
        mu_list.append(mu)

    if len(src_models) == 1:
        u_h2, s_h2, _ = np.linalg.svd(h2_perp_list[0], full_matrices=False)
        if s_h2.size == 0 or s_h2[0] <= 1e-30:
            cca_evals = np.zeros(0, dtype=np.float64)
            r_use = 0
            psi_tgt = np.zeros((int(n_probes), int(r_res)), dtype=np.float64)
        else:
            keep = (s_h2 * s_h2) > (1e-3 * (s_h2[0] * s_h2[0]))
            cca_evals = (s_h2[keep] ** 2) / (s_h2[0] * s_h2[0])
            r_use = min(int(r_res), int(np.sum(keep)))
            ev_w = np.sqrt(np.clip(cca_evals[:r_use], 0.0, 1.0))
            psi_tgt = u_h2[:, :r_use] * (math.sqrt(float(n_probes)) * ev_w[None, :])
            if r_use < int(r_res):
                psi_tgt = np.hstack([psi_tgt, np.zeros((int(n_probes), int(r_res) - r_use), dtype=np.float64)])
    else:
        cca = _ext.repcore_maxvar_cca(h2_perp_list, reg=1e-3, return_functions=True)
        cca_evals = cca["evals"]
        r_use = min(int(r_res), int(cca["psi"].shape[1]))
        ev_w = np.sqrt(np.clip(cca_evals[:r_use], 0.0, 1.0))
        psi_tgt = cca["psi"][:, :r_use] * ev_w[None, :]
        if r_use < int(r_res):
            psi_tgt = np.hstack([psi_tgt, np.zeros((int(n_probes), int(r_res) - r_use), dtype=np.float64)])

    a_proj_list: List[np.ndarray] = []
    for h2_c in h2_raw_list:
        gram = (h2_c.T @ h2_c) / float(n_probes) + float(ridge_lam) * np.eye(h2_c.shape[1])
        rhs = (h2_c.T @ psi_tgt) / float(n_probes)
        a_proj_list.append(np.linalg.solve(gram, rhs).T)

    model = MultiModelOutlineScratchpad(
        u0_hat=u0_hat,
        w_core=w_core,
        d_etf=d_etf,
        c1_list=c1_list,
        b1_list=b1_list,
        w2_u_list=w2u_list,
        w2_v_list=w2v_list,
        b2_list=b2_list,
        a_proj_list=a_proj_list,
        mu_list=mu_list,
        d_hid=d_hid,
        r_res=r_res,
        aligned=aligned,
        misalign_seed=misalign_seed,
        dtype=dtype,
        device=device,
    )
    cone = _inst.compute_cone_metrics(w_core, u0_hat, n_z=2048, seed=seed)
    return {
        "model": model,
        "u0_hat": u0_hat,
        "w_core": w_core,
        "d_etf": d_etf,
        "r_hat_raw": int(r_hat_raw),
        "r_used": int(r1),
        "r_res_used": int(r_use),
        "cca_evals": cca_evals,
        "kappa2_outline": float(cone["kappa2_sub"]),
        "mu_dead_outline": float(cone["mu_dead"]),
    }


def compose_lora_tsv_polar(
    backbone: nn.Module,
    lora_models: Sequence[nn.Module],
    scale: float = 0.7,
    rank_per_adapter: Optional[int] = None,
) -> nn.Module:
    """Spectrum-preserving ``GL(r)``-invariant TSV-ETF Polar multi-adapter LoRA fusion.

    For each attached adapter name across ``lora_models``, extracts the exact
    ``GL(r)``-invariant product ``DeltaW_m = scaling_m * B_m @ A_m``, takes each
    adapter's top-``r`` SVD factors ``(U_m, s_m, V_m)``, polar-orthogonalizes the
    stacked left and right singular frames ``[U_1, ..., U_M]`` and ``[V_1, ..., V_M]``
    independently, and adds ``scale * U_orth @ diag(s_cat) @ V_orth^T`` onto a deep
    copy of ``backbone``.
    """
    if len(lora_models) == 0:
        raise ValueError("compose_lora_tsv_polar requires at least 1 LoRA model.")

    per_model_pairs = [_lora.extract_lora_pairs(m) for m in lora_models]
    if len(per_model_pairs[0]) == 0:
        raise ValueError("No LoRA adapters found in lora_models[0].")

    by_name: List[Dict[str, Dict[str, Any]]] = [
        {item["name"]: item for item in pairs} for pairs in per_model_pairs
    ]
    names = [item["name"] for item in per_model_pairs[0]]
    for m_idx in range(1, len(by_name)):
        if set(by_name[m_idx].keys()) != set(names):
            raise ValueError(
                f"LoRA adapter name mismatch between model 0 and model {m_idx}."
            )

    merged = copy.deepcopy(backbone)
    mod_map = dict(merged.named_modules())

    with torch.no_grad():
        for name in names:
            if name not in mod_map:
                raise KeyError(f"Adapter target module {name!r} not found in backbone.")
            target_mod = mod_map[name]
            weight_param = (
                target_mod.base.weight
                if isinstance(target_mod, _lora.LoRALinear)
                else target_mod.weight
            )
            dt = weight_param.dtype
            dev = weight_param.device

            if len(lora_models) == 1:
                dw_only = _to_f64_np(by_name[0][name]["DeltaW"])
                weight_param.add_(torch.tensor(float(scale) * dw_only, dtype=dt, device=dev))
                continue

            u_parts: List[torch.Tensor] = []
            v_parts: List[torch.Tensor] = []
            s_parts: List[torch.Tensor] = []
            for m_idx in range(len(lora_models)):
                entry = by_name[m_idx][name]
                dw = torch.tensor(_to_f64_np(entry["DeltaW"]), dtype=torch.float64, device=dev)
                um, sm, vtm = torch.linalg.svd(dw, full_matrices=False)
                r_m = int(entry["rank"]) if rank_per_adapter is None else int(rank_per_adapter)
                r_use = max(1, min(r_m, int(sm.numel())))
                u_parts.append(um[:, :r_use])
                s_parts.append(sm[:r_use])
                v_parts.append(vtm[:r_use, :].T)

            u_cat = torch.cat(u_parts, dim=1)
            v_cat = torch.cat(v_parts, dim=1)
            s_cat = torch.cat(s_parts, dim=0)

            uu, _, vtu = torch.linalg.svd(u_cat, full_matrices=False)
            u_orth = uu @ vtu
            uv, _, vtv = torch.linalg.svd(v_cat, full_matrices=False)
            v_orth = uv @ vtv
            fused = float(scale) * ((u_orth * s_cat.unsqueeze(0)) @ v_orth.T)
            weight_param.add_(fused.to(dtype=dt, device=dev))

    return merged


# ---------------------------------------------------------------------------
# ConceptProgram, compile_program & verify_round_trip
# ---------------------------------------------------------------------------

@dataclass
class ConceptProgram:
    """Unified compiled concept program binding core, scratchpad & diagnostics."""

    core: ConceptCore
    scratchpad: Optional[ResidualScratchpad]
    model: Optional[nn.Module]
    compile_mode: str
    noise_geometry: Optional[str] = None
    onebit_spec: Optional[Dict[str, Any]] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    localization: Dict[str, Any] = field(default_factory=dict)
    extraction: Dict[str, Any] = field(default_factory=dict)
    round_trip: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "compile_mode": self.compile_mode,
            "noise_geometry": self.noise_geometry,
            "onebit_spec": _inst.to_json_safe(self.onebit_spec) if self.onebit_spec is not None else None,
            "core": self.core.to_dict(include_arrays=False),
            "scratchpad": self.scratchpad.to_dict() if self.scratchpad is not None else None,
            "localization": _inst.to_json_safe(self.localization),
            "extraction_summary": _inst.to_json_safe(
                {
                    k: v
                    for k, v in self.extraction.items()
                    if k in ("r_hat", "r_used", "ranks", "spectral_cliff", "mode")
                }
            ),
            "diagnostics_summary": _inst.to_json_safe(
                {
                    k: v
                    for k, v in self.diagnostics.items()
                    if k
                    in (
                        "architecture",
                        "S_struct",
                        "S_struct_status",
                        "m1_kappa2_mean",
                        "m4_F_NL",
                        "m4_dirichlet_wh",
                    )
                }
            ),
            "round_trip": _inst.to_json_safe(self.round_trip) if self.round_trip is not None else None,
        }
        return _inst.assert_finite_json(payload)

    def admit_candidate(
        self,
        haar_stat: Any,
        eval_fn: Any,
        features: ArrayLike,
        U_cand: ArrayLike,
        sens_fn: Any,
        X_probe: ArrayLike,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Evaluate candidate concept core via Theorem U7(c) Triple-Gate Admission."""
        return triple_gate_admit(haar_stat, eval_fn, features, U_cand, sens_fn, X_probe, **kwargs)

    def distill_trunk(
        self,
        d_in: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Distill this program's scratchpad model into a single inference trunk (Theorem U8(c))."""
        if self.model is None or not hasattr(self.model, "encode"):
            raise ValueError("distill_trunk requires a scratchpad program.model exposing encode().")
        dim_in = int(getattr(self.model, "d_in") if d_in is None else d_in)
        u_ref = kwargs.pop("U0_true", self.core.U_hat)
        return distill_to_single_trunk(self.model, d_in=dim_in, U0_true=u_ref, **kwargs)


def verify_round_trip(
    program_or_model: Union[ConceptProgram, ConceptCore, nn.Module, ArrayLike],
    U0_true: ArrayLike,
    fr_core: Optional[float] = None,
    fr_oracle: Optional[float] = None,
    X_eval: Optional[ArrayLike] = None,
    ref_model: Optional[nn.Module] = None,
    n_z: int = 4096,
    rank_tol: float = 1e-7,
    seed: int = 0,
) -> Dict[str, Any]:
    """Verify closed-loop round-trip defects ``(delta_sub, delta_cone, delta_func)``."""
    u_true = _orthonormalize_rows(U0_true)
    u_hat: Optional[np.ndarray] = None
    model_eval: Optional[nn.Module] = None

    if isinstance(program_or_model, ConceptProgram):
        w_core = program_or_model.core.W_core
        u_hat = program_or_model.core.U_hat
        model_eval = program_or_model.model
    elif isinstance(program_or_model, ConceptCore):
        w_core = program_or_model.W_core
        u_hat = program_or_model.U_hat
    elif isinstance(program_or_model, OutlineScratchpadModel):
        w_core = _to_f64_np(program_or_model.W_core)
        u_hat = _to_f64_np(program_or_model.U_hat)
        model_eval = program_or_model
    elif isinstance(program_or_model, nn.Module):
        ws, _, _, _ = _adapters.extract_sequential_linear_chain(program_or_model)
        w_core = _to_f64_np(ws[0])
        model_eval = program_or_model
    else:
        w_core = _to_f64_np(program_or_model)

    rel_l2_err: Optional[float] = None
    r2_func: Optional[float] = None
    eff_fr_core = 1.0 if fr_core is None else float(fr_core)
    eff_fr_oracle = 1.0 if fr_oracle is None else float(fr_oracle)

    if X_eval is not None and ref_model is not None and model_eval is not None:
        ref_p = next(ref_model.parameters())
        mod_buf = next(model_eval.parameters(), None)
        if mod_buf is None:
            mod_buf = next(model_eval.buffers())
        x_np = _to_f64_np(X_eval)
        with torch.no_grad():
            y_ref = (
                ref_model(torch.tensor(x_np, dtype=ref_p.dtype, device=ref_p.device))
                .detach()
                .double()
                .cpu()
                .numpy()
            )
            y_hat = (
                model_eval(torch.tensor(x_np, dtype=mod_buf.dtype, device=mod_buf.device))
                .detach()
                .double()
                .cpu()
                .numpy()
            )
        diff_norm = float(np.linalg.norm(y_hat - y_ref))
        ref_norm = float(np.linalg.norm(y_ref))
        rel_l2_err = diff_norm / max(ref_norm, _EPS)
        y_ref_c = y_ref - np.mean(y_ref, axis=0, keepdims=True)
        ss_tot = float(np.sum(y_ref_c * y_ref_c))
        ss_res = float(np.sum((y_hat - y_ref) ** 2))
        r2_func = 1.0 - ss_res / max(ss_tot, 1e-30)
        if fr_core is None:
            eff_fr_core = float(np.clip(r2_func, 0.0, 1.0))
        if fr_oracle is None:
            eff_fr_oracle = 1.0

    defect = _inst.compute_round_trip_defect(
        w_core,
        u_true,
        fr_core=eff_fr_core,
        fr_oracle=eff_fr_oracle,
        U_hat=u_hat,
        n_z=n_z,
        rank_tol=rank_tol,
        seed=seed,
    )
    if rel_l2_err is not None:
        defect["rel_l2_error"] = float(rel_l2_err)
    if r2_func is not None:
        defect["r2_func"] = float(r2_func)
    if isinstance(program_or_model, ConceptProgram):
        program_or_model.round_trip = defect
    return defect


def compile_program(
    models: Sequence[nn.Module],
    compile_mode: str = "outline_scratchpad",
    noise_geometry: Optional[str] = None,
    r_concept: Optional[int] = None,
    depth_k: Optional[int] = None,
    residual_rank: Optional[int] = None,
    aligned: bool = True,
    extraction_mode: str = "auto",
    U_list: Optional[Sequence[ArrayLike]] = None,
    U0_true: Optional[ArrayLike] = None,
    d_out: Optional[int] = None,
    target_norm: Optional[Union[float, str]] = "kaiming",
    diagnose: bool = True,
    localize: bool = True,
    n_probes: int = 256,
    n_null: int = 12,
    n_z: int = 2048,
    seed: int = 0,
    fr_core: Optional[float] = None,
    fr_oracle: Optional[float] = None,
    X_eval: Optional[ArrayLike] = None,
) -> ConceptProgram:
    """Execute the unified ``select_seed -> diagnose -> localize -> extract -> compile`` pipeline."""
    mode = str(compile_mode).lower()
    if mode not in COMPILE_MODES:
        raise ValueError(f"Unsupported compile_mode {compile_mode!r}; expected one of {COMPILE_MODES}.")
    if len(models) == 0 and (U_list is None or len(U_list) == 0):
        raise ValueError("Provide at least one model in `models` (or `U_list` for composition modes).")

    # Step 1: Select 1-bit quotient from noise symmetry geometry (Direction A)
    onebit_spec = (
        _inst.select_onebit_quotient(noise_geometry) if noise_geometry is not None else None
    )

    # Step 2: Gauge-invariant diagnostics on anchor model
    diag_res: Dict[str, Any] = {}
    if diagnose and len(models) > 0:
        m0 = models[0]
        if isinstance(m0, _adapters.SmallTransformer):
            diag_res = _diag.diagnose_transformer(
                m0, seq_len=min(4, m0.max_seq_len), n_probes=min(64, n_probes), n_rot=4, seed=seed, device="cpu"
            )
        elif isinstance(m0, _adapters.SmallResMLP):
            diag_res = _diag.diagnose_resmlp(
                m0, n_probes=min(128, n_probes), n_rot=4, seed=seed, device="cpu"
            )
        else:
            diag_res = _diag.diagnose_model(
                m0, n_probes=min(128, n_probes), n_rot=4, n_null_samples=16, seed=seed, device="cpu"
            )

    # Step 3: PR-CondRepCore depth localization (when M >= 2 and depth_k not fixed)
    loc_res: Dict[str, Any] = {}
    inferred_depth = 1
    if len(models) >= 2 and localize and depth_k is None:
        m0 = models[0]
        arch = "transformer" if isinstance(m0, _adapters.SmallTransformer) else (
            "resmlp" if isinstance(m0, _adapters.SmallResMLP) else "mlp"
        )
        loc_res = _ext.pr_cond_repcore_localize(
            models[0], models[1], arch=arch, n_probes=min(512, max(128, n_probes)), n_null=max(6, n_null), seed=seed
        )
        inferred_depth = max(1, int(loc_res["k_star_pred"]))
    elif depth_k is not None:
        inferred_depth = max(1, int(depth_k))

    # Step 4: Extraction (Engine A)
    ext_res: Dict[str, Any] = {}
    if mode in ("direct_sum", "etf_comp") and U_list is not None:
        u_bases = [_orthonormalize_rows(u) for u in U_list]
        u_hat = _orthonormalize_rows(np.vstack(u_bases))
        ext_res = {"mode": "provided_u_list", "r_used": int(u_hat.shape[0])}
    elif len(models) >= 2 and mode not in ("direct_sum", "etf_comp"):
        ext_m = extraction_mode.lower()
        if ext_m == "auto":
            ext_m = "proj_mean" if len(models) >= 3 else "spec_gram"
        if ext_m == "proj_mean":
            ext_res = _ext.grassmann_proj_mean(
                models, r_out=r_concept, n_null=max(16, n_null), seed=seed
            )
            ext_res["mode"] = "grassmann_proj_mean"
        elif ext_m == "spec_gram":
            ext_res = _ext.grassmann_spec_gram(
                models, r_out=r_concept, n_null=max(16, n_null), seed=seed
            )
            ext_res["mode"] = "grassmann_spec_gram"
        else:
            raise ValueError(f"Unsupported extraction_mode {extraction_mode!r}.")
        u_hat = ext_res["U0_hat"]
        # Fallback if strict null returned 0 rows when compiling explicitly
        if u_hat.shape[0] == 0 and r_concept is not None and r_concept > 0:
            u_hat = ext_res["evecs"][:, :r_concept].T.copy()
    elif U_list is not None and len(U_list) > 0:
        u_bases = [_orthonormalize_rows(u) for u in U_list]
        u_hat = u_bases[0]
        ext_res = {"mode": "provided_u_list", "r_used": int(u_hat.shape[0])}
    else:
        # Single-model extraction via Layer-1 SVD top-r subspace
        ws0, _, _, _ = _adapters.extract_sequential_linear_chain(models[0])
        w1 = _to_f64_np(ws0[0])
        _, _, vt = np.linalg.svd(w1, full_matrices=False)
        if r_concept is None:
            r_sel = max(1, min(min(w1.shape), int(math.ceil(_ext.participation_ratio(w1)))))
        else:
            r_sel = max(1, min(vt.shape[0], int(r_concept)))
        u_hat = vt[:r_sel].copy()
        u_bases = [u_hat]
        ext_res = {"mode": "single_model_svd", "r_used": int(r_sel)}

    # Step 5: Compilation
    scratchpad: Optional[ResidualScratchpad] = None
    compiled_model: Optional[nn.Module] = None

    if mode in ("direct_sum", "etf_comp"):
        if U_list is None:
            u_bases = []
            for m in models:
                ws_m, _, _, _ = _adapters.extract_sequential_linear_chain(m)
                w1_m = _to_f64_np(ws_m[0])
                _, _, vt_m = np.linalg.svd(w1_m, full_matrices=False)
                r_m = (
                    max(1, min(min(w1_m.shape), int(math.ceil(_ext.participation_ratio(w1_m)))))
                    if r_concept is None
                    else max(1, min(vt_m.shape[0], int(r_concept)))
                )
                u_bases.append(vt_m[:r_m].copy())
        if d_out is None:
            if len(models) > 0:
                ws0, _, _, _ = _adapters.extract_sequential_linear_chain(models[0])
                d_out_use = int(ws0[0].shape[0])
            else:
                d_out_use = sum(2 * u.shape[0] for u in u_bases) if mode == "direct_sum" else max(u.shape[0] for u in u_bases) * 2
        else:
            d_out_use = int(d_out)

        if mode == "direct_sum":
            comp = _ext.compose_direct_sum_2r(u_bases, d_out=d_out_use, seed=seed, return_info=True)
            w_core = comp["W_comp"]
            geom_name = "DirectSum_2r"
        else:
            comp = _ext.compose_grassmann_etf(u_bases, d_out=d_out_use, seed=seed)
            w_core = comp["W_comp"]
            geom_name = "ETF_Comp"
        u_hat = _orthonormalize_rows(np.vstack(u_bases))

    elif mode == "outline_scratchpad":
        if len(models) == 0:
            raise ValueError("compile_mode='outline_scratchpad' requires an anchor teacher in `models`.")
        ws0, _, _, _ = _adapters.extract_sequential_linear_chain(models[0])
        k_use = max(1, min(inferred_depth, len(ws0) - 1))
        if u_hat.shape[0] == 0:
            _, _, vt0 = np.linalg.svd(_to_f64_np(ws0[0]), full_matrices=False)
            r_fb = max(1, min(vt0.shape[0], int(r_concept or 1)))
            u_hat = vt0[:r_fb].copy()
        compiled_model = compile_outline_scratchpad(
            models[0],
            U_hat=u_hat,
            depth_k=k_use,
            residual_rank=residual_rank,
            aligned=aligned,
            target_norm=target_norm,
            seed=seed,
        )
        w_core = _to_f64_np(compiled_model.W_core)
        scratchpad = compiled_model.get_scratchpad()
        geom_name = "OutlineScratchpad"
        inferred_depth = k_use

    elif mode == "etf":
        if len(models) == 0:
            raise ValueError("compile_mode='etf' requires an anchor model in `models`.")
        ws0, _, _, _ = _adapters.extract_sequential_linear_chain(models[0])
        d_out_use = int(ws0[0].shape[0]) if d_out is None else int(d_out)
        if u_hat.shape[0] == 0:
            w_core = np.zeros((d_out_use, ws0[0].shape[1]), dtype=np.float64)
            compiled_model = copy.deepcopy(models[0])
        else:
            built = _inst.build_geometry_core(
                u_hat, mode="ETF", d_hid=d_out_use, ref_model=models[0], seed=seed, target_norm=target_norm
            )
            w_core = built["W_core"]
            compiled_model = built["model"]
        geom_name = "ETF"

    else:  # "proj"
        if len(models) == 0:
            raise ValueError("compile_mode='proj' requires an anchor model in `models`.")
        ws0, _, _, _ = _adapters.extract_sequential_linear_chain(models[0])
        d_out_use = int(ws0[0].shape[0]) if d_out is None else int(d_out)
        if u_hat.shape[0] == 0:
            w_core = np.zeros((d_out_use, ws0[0].shape[1]), dtype=np.float64)
            compiled_model = copy.deepcopy(models[0])
        else:
            built = _inst.build_geometry_core(
                u_hat,
                mode="Proj_Iso",
                d_hid=d_out_use,
                ref_model=models[0],
                W_ref=_to_f64_np(ws0[0]),
                seed=seed,
                target_norm=target_norm,
            )
            w_core = built["W_core"]
            compiled_model = built["model"]
        geom_name = "Proj_Iso"

    # Step 6: Compute exact core cone diagnostics
    if u_hat.shape[0] > 0:
        cone = _inst.compute_cone_metrics(w_core, u_hat, n_z=n_z, seed=seed)
        kappa2_val = float(cone["kappa2_sub"])
        mu_dead_val = float(cone["mu_dead"])
    else:
        kappa2_val = float(_ext.spectral_kappa2(w_core)) if float(np.linalg.norm(w_core)) > _EPS else 0.0
        mu_dead_val = 1.0

    core = ConceptCore(
        U_hat=u_hat,
        W_core=w_core,
        geometry=geom_name,
        kappa2=kappa2_val,
        mu_dead=mu_dead_val,
        depth_k=int(inferred_depth),
        metadata={"n_models": len(models), "compile_mode": mode},
    )
    program = ConceptProgram(
        core=core,
        scratchpad=scratchpad,
        model=compiled_model,
        compile_mode=mode,
        noise_geometry=noise_geometry,
        onebit_spec=onebit_spec,
        diagnostics=diag_res,
        localization=loc_res,
        extraction=ext_res,
    )

    if U0_true is not None:
        verify_round_trip(
            program,
            U0_true=U0_true,
            fr_core=fr_core,
            fr_oracle=fr_oracle,
            X_eval=X_eval,
            ref_model=(models[0] if len(models) > 0 else None),
            n_z=n_z,
            seed=seed,
        )
    return program


def triple_gate_admit(
    haar_stat: Any,
    eval_fn: Any,
    features: ArrayLike,
    U_cand: ArrayLike,
    sens_fn: Any,
    X_probe: ArrayLike,
    z_stop: float = 2.5,
    tau_zero: float = 0.05,
    tau_flip: float = 0.20,
    tau_sens: float = 10.0,
) -> Dict[str, Any]:
    """Theorem U7(c) Triple-Gate Admission: Haar null AND (zero + sign-flip) utility AND sensitivity."""
    if isinstance(haar_stat, dict):
        if "z" in haar_stat:
            haar_z = float(haar_stat["z"])
            gate1 = bool(haar_z > z_stop)
        elif "z_score" in haar_stat:
            haar_z = float(haar_stat["z_score"])
            gate1 = bool(haar_z > z_stop)
        elif "z_scores" in haar_stat and len(haar_stat["z_scores"]) > 0:
            haar_z = float(haar_stat["z_scores"][0])
            gate1 = bool(haar_z > z_stop)
        else:
            haar_z = float("nan")
            gate1 = bool(haar_stat.get("passed", False))
    else:
        haar_z = float(haar_stat)
        gate1 = bool(math.isfinite(haar_z) and haar_z > z_stop)

    f_np = _to_f64_np(features)
    u = _orthonormalize_rows(U_cand)
    p = u.T @ u
    eye = np.eye(p.shape[0], dtype=np.float64)
    loss_base = float(eval_fn(f_np))
    loss_zero = float(eval_fn(f_np @ (eye - p)))
    loss_flip = float(eval_fn(f_np @ (eye - 2.0 * p)))
    delta_zero = loss_zero - loss_base
    delta_flip = loss_flip - loss_base
    ratio = (delta_flip / delta_zero) if abs(delta_zero) > 1e-12 else None
    gate2 = bool(delta_zero >= tau_zero and delta_flip >= tau_flip)

    s_pert = float(sens_fn(X_probe, u))
    gate3 = bool(math.isfinite(s_pert) and s_pert <= tau_sens)
    return {
        "admitted": bool(gate1 and gate2 and gate3),
        "gate1_haar": gate1,
        "gate2_causal": gate2,
        "gate3_sens": gate3,
        "haar_z": haar_z,
        "delta_zero": float(delta_zero),
        "delta_flip": float(delta_flip),
        "flip_over_zero_ratio": None if ratio is None else float(ratio),
        "s_pert": s_pert,
    }


def distill_to_single_trunk(
    scratchpad: nn.Module,
    d_in: int,
    hidden_dims: Sequence[int] = (64, 64),
    activation: str = "relu",
    n_train: int = 4096,
    n_eval: int = 1024,
    steps: int = 600,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str = "cpu",
    U0_true: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """Theorem U8(c)(iii): distill multi-teacher scratchpad to one SmallMLP + FP64 weights."""
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    z_tr_np = rng.normal(0.0, 1.0, size=(int(n_train), int(d_in)))
    z_ev_np = rng.normal(0.0, 1.0, size=(int(n_eval), int(d_in)))

    was_training = scratchpad.training
    t_buf = next(scratchpad.buffers(), next(scratchpad.parameters(), None))
    t_dt = t_buf.dtype if t_buf is not None else torch.float32
    t_dev = t_buf.device if t_buf is not None else dev
    scratchpad.eval()
    with torch.no_grad():
        y_tr = scratchpad.encode(torch.tensor(z_tr_np, dtype=t_dt, device=t_dev)).to(device=dev, dtype=torch.float32)  # type: ignore[operator]
        y_ev = scratchpad.encode(torch.tensor(z_ev_np, dtype=t_dt, device=t_dev)).to(device=dev, dtype=torch.float32)  # type: ignore[operator]
    if was_training:
        scratchpad.train()

    d_out = int(y_tr.shape[-1])
    torch.manual_seed(seed)
    student = _adapters.SmallMLP([int(d_in), *[int(h) for h in hidden_dims], d_out], activation=activation, bias=True).to(dev)
    opt = torch.optim.AdamW(student.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    x_tr = torch.tensor(z_tr_np, dtype=torch.float32, device=dev)
    x_ev = torch.tensor(z_ev_np, dtype=torch.float32, device=dev)
    bs = min(int(batch_size), int(n_train))
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 17)
    loss_final = 0.0
    student.train()
    for _ in range(int(steps)):
        idx = torch.randint(0, int(n_train), (bs,), generator=gen, device=dev)
        pred = student(x_tr[idx])
        loss = F.mse_loss(pred, y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_final = float(loss.item())

    student.eval()
    with torch.no_grad():
        pred_ev = student(x_ev)
        ss_res = float(torch.sum((pred_ev - y_ev) ** 2).item())
        yc = y_ev - y_ev.mean(dim=0, keepdim=True)
        ss_tot = float(torch.sum(yc * yc).item())
        distill_r2 = float(1.0 - ss_res / max(ss_tot, 1e-30))

    u_ref = U0_true if U0_true is not None else (
        scratchpad.u0_hat.detach().cpu().numpy() if hasattr(scratchpad, "u0_hat") else None
    )
    rt_info: Optional[Dict[str, Any]] = None
    if u_ref is not None:
        rt_info = verify_round_trip(student, U0_true=u_ref, fr_core=max(0.0, min(1.0, distill_r2)), fr_oracle=1.0, n_z=1024, seed=seed)

    fp64_weights = {k: v.detach().double().cpu().numpy() for k, v in student.state_dict().items()}
    return {
        "student_model": student.cpu(),
        "distill_r2": distill_r2,
        "round_trip": rt_info,
        "fp64_export_weights": fp64_weights,
        "loss_final": loss_final,
    }


__all__ = [
    "COMPILE_MODES",
    "ConceptCore",
    "LayerResidualBypass",
    "ResidualScratchpad",
    "OutlineScratchpadModel",
    "MultiModelOutlineScratchpad",
    "ConceptProgram",
    "compile_outline_scratchpad",
    "compile_multimodel_outline_scratchpad",
    "compose_lora_tsv_polar",
    "compile_program",
    "procrustes_align_frame",
    "verify_round_trip",
    # v1.1.0: Theorems U7(c) & U8(c)
    "triple_gate_admit",
    "distill_to_single_trunk",
]
