"""Gauge-invariant, data-free small-matrix weight diagnostics (M1-M4 + HTSR).

Supports:
  - Arbitrary-depth MLPs (ReLU, LeakyReLU, GELU, SiLU, Tanh; biased or unbiased)
  - Pre-RMSNorm / Pre-LN Residual MLPs (``SmallResMLP``)
  - Multi-head Pre-RMSNorm Transformers (``SmallTransformer``) via GL(d_h)-invariant
    QK/VO bilinear circuits and FFN blocks
  - Generic PyTorch ``nn.Module`` instances via batched autograd Jacobians

Includes:
  - Metric M1: Finite-N Wishart & balanced-null spectral dispersion (``Z_kappa2``)
  - Metric M2: Frame polytope coherence & entry kurtosis (``K_Gram``, ``K_ent``)
  - Metric M3: Exact zero-diag S_d-QAP cross-layer alignment with BOTH
    ``Z_align_max`` AND weakest-link ``Z_align_min`` (Audit G8 fix!)
  - Metric M4: Wiener-Hermite nonlinear folding profile & Haar O(d_l)
    rotational symmetry-breaking z-scores (``F_NL``, ``r_bend``, ``E_bend``,
    ``Z_rot_energy_max``, ``Z_rot_energy_min``, guarded ``Z_rot_F``)
  - Classic single-layer HTSR baselines (``alpha_csn``, ``alpha_hill``, ``erank``, ``PR_ratio``)
  - Principled parameter-free ``compute_continuous_structural_score`` plus
    ``legacy_table2_score`` for direct ablation comparison.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import (
    HOMOGENEOUS_ACTIVATIONS,
    SMOOTH_ACTIVATIONS,
    SUPPORTED_ACTIVATIONS,
    SmallCharGPT,
    SmallMLP,
    SmallResMLP,
    SmallTransformer,
    SmallViT,
    extract_resmlp_blocks,
    extract_sequential_linear_chain,
    extract_transformer_blocks,
)
from .gauge import (
    _normalize_weights_biases,
    _to_numpy_f64,
    canonical_balance_mlp,
    canonical_balance_resmlp,
    canonical_balance_transformer,
)

ArrayLike = Union[np.ndarray, torch.Tensor]

_BALANCED_NULL_CACHE: Dict[Tuple[Tuple[int, ...], int, int], Dict[str, Any]] = {}
_F_NL_NULL_CACHE: Dict[Tuple[Tuple[int, ...], str, float, int, int, int], Tuple[float, float]] = {}
_RESMLP_F_NL_NULL_CACHE: Dict[Tuple[Any, ...], Tuple[float, float]] = {}
_TRF_F_NL_NULL_CACHE: Dict[Tuple[Any, ...], Tuple[float, float]] = {}
_PROBE_CACHE: Dict[Tuple[Tuple[int, ...], int, int, str, torch.dtype], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_json_scalar(x: Any) -> Any:
    """Convert scalar values to JSON-safe Python primitives (NaN/Inf -> None)."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        val = float(x)
        return val if math.isfinite(val) else None
    if isinstance(x, str):
        return x
    return str(x)


def _resolve_device(device: Union[str, torch.device] = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_dtype(dtype: Union[str, torch.dtype]) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float64": torch.float64,
        "fp64": torch.float64,
        "double": torch.float64,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    key = str(dtype).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return mapping[key]


def _erank_from_weights(p_vals: np.ndarray) -> float:
    total = float(np.sum(p_vals))
    if not math.isfinite(total) or total <= 0.0:
        return 0.0
    p = p_vals / total
    p = p[p > 0.0]
    if p.size == 0:
        return 0.0
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _sv_erank(W: np.ndarray) -> float:
    if W.size == 0:
        return 0.0
    s = np.linalg.svd(W, compute_uv=False)
    return _erank_from_weights(s)


def _sample_haar_orthogonal_torch(
    batch_size: int,
    d: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    z = torch.randn((batch_size, d, d), generator=gen, dtype=dtype, device="cpu")
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * signs.unsqueeze(-2)
    return q.to(device=device, dtype=dtype)


def _get_antithetic_probes(
    shape: Union[int, Tuple[int, ...]],
    n_probes: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate/cache M antithetic isotropic Gaussian probes Z ~ N(0, I)."""
    if n_probes < 2:
        raise ValueError(f"n_probes must be >= 2, got {n_probes}.")
    shape_t = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(s) for s in shape)
    m_half = max(1, int(n_probes) // 2)
    m_eff = 2 * m_half
    key = (shape_t, m_eff, int(seed), str(device), dtype)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    z_half = torch.randn((m_half,) + shape_t, generator=gen, dtype=dtype, device="cpu")
    z = torch.cat([z_half, -z_half], dim=0).to(device=device, dtype=dtype)
    if len(_PROBE_CACHE) > 32:
        _PROBE_CACHE.clear()
    _PROBE_CACHE[key] = z
    return z


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _apply_smooth_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "gelu":
        return F.gelu(x)
    if activation == "silu":
        return F.silu(x)
    if activation == "tanh":
        return torch.tanh(x)
    raise ValueError(f"Unsupported smooth activation: {activation!r}")


# ---------------------------------------------------------------------------
# Balanced Gaussian Null Cache (M1 + M2)
# ---------------------------------------------------------------------------

def _batch_balance_gaussian_torch(
    dims: Tuple[int, ...],
    n_samples: int,
    seed: int,
    device: torch.device,
    max_iter: int = 80,
    tol: float = 1e-11,
) -> List[torch.Tensor]:
    n_layers = len(dims) - 1
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    w_list = [
        torch.randn((n_samples, dims[l + 1], dims[l]), generator=gen, dtype=torch.float64, device="cpu").to(device)
        for l in range(n_layers)
    ]
    if n_layers == 1:
        fro = torch.linalg.norm(w_list[0], dim=(-2, -1), keepdim=True).clamp_min(1e-30)
        return [w_list[0] / fro]

    for _ in range(max_iter):
        max_step = 0.0
        layer_order = list(range(n_layers - 1)) + list(range(n_layers - 3, -1, -1))
        for h in layer_order:
            r_norm = torch.linalg.norm(w_list[h], dim=2).clamp_min(1e-300)
            c_norm = torch.linalg.norm(w_list[h + 1], dim=1).clamp_min(1e-300)
            s = torch.sqrt(c_norm / r_norm)
            step = float(torch.max(torch.abs(torch.log(s))).item())
            if step > max_step:
                max_step = step
            w_list[h] = w_list[h] * s.unsqueeze(2)
            w_list[h + 1] = w_list[h + 1] / s.unsqueeze(1)
        if max_step <= tol:
            break

    w_hat = []
    for w in w_list:
        fro = torch.linalg.norm(w, dim=(-2, -1), keepdim=True).clamp_min(1e-300)
        w_hat.append(w / fro)
    return w_hat


def get_balanced_gaussian_null(
    dims: Sequence[int],
    n_samples: int = 400,
    seed: int = 202601,
    use_cache: bool = True,
    device: Union[str, torch.device] = "auto",
) -> Dict[str, Any]:
    """Simulate (and cache) architecture-matched balanced Gaussian nulls for M1 & M2."""
    dims_t = tuple(int(d) for d in dims)
    key = (dims_t, int(n_samples), int(seed))
    if use_cache and key in _BALANCED_NULL_CACHE:
        return _BALANCED_NULL_CACHE[key]

    dev = _resolve_device(device)
    w_hat_batch = _batch_balance_gaussian_torch(dims_t, int(n_samples), int(seed), device=dev)

    kappa2_mean: List[float] = []
    kappa2_std: List[float] = []
    k_ent_mean: List[float] = []
    k_ent_std: List[float] = []
    k_gram_mean: List[Optional[float]] = []
    k_gram_std: List[Optional[float]] = []

    for w_b in w_hat_batch:
        _, m, n = w_b.shape
        d = min(m, n)
        if m <= n:
            gram = torch.matmul(w_b, w_b.transpose(-1, -2))
        else:
            gram = torch.matmul(w_b.transpose(-1, -2), w_b)
        s1 = torch.diagonal(gram, dim1=-2, dim2=-1).sum(dim=-1)
        s2 = (gram * gram).sum(dim=(-2, -1))
        k2_np = (d * s2 / (s1 * s1).clamp_min(1e-300)).cpu().numpy()
        kappa2_mean.append(float(np.mean(k2_np)))
        kappa2_std.append(float(np.std(k2_np, ddof=1)) if k2_np.size > 1 else 0.0)

        w2 = w_b * w_b
        num_e = (w2 * w2).mean(dim=(-2, -1))
        den_e = (w2.mean(dim=(-2, -1)) ** 2).clamp_min(1e-300)
        ke_np = (num_e / den_e).cpu().numpy()
        k_ent_mean.append(float(np.mean(ke_np)))
        k_ent_std.append(float(np.std(ke_np, ddof=1)) if ke_np.size > 1 else 0.0)

        if m >= 2:
            r_norm = torch.linalg.norm(w_b, dim=-1, keepdim=True).clamp_min(1e-300)
            r_hat = w_b / r_norm
            rg = torch.matmul(r_hat, r_hat.transpose(-1, -2))
            eye = torch.eye(m, dtype=torch.bool, device=dev).unsqueeze(0)
            rg2 = (rg * rg).masked_fill(eye, 0.0)
            rg4 = (rg2 * rg2).masked_fill(eye, 0.0)
            cnt = float(m * (m - 1))
            m2 = rg2.sum(dim=(-2, -1)) / cnt
            m4 = rg4.sum(dim=(-2, -1)) / cnt
            valid = m2 > 1e-30
            if torch.any(valid):
                kg_np = (m4[valid] / (m2[valid] ** 2)).cpu().numpy()
                k_gram_mean.append(float(np.mean(kg_np)))
                k_gram_std.append(float(np.std(kg_np, ddof=1)) if kg_np.size > 1 else 0.0)
            else:
                k_gram_mean.append(None)
                k_gram_std.append(None)
        else:
            k_gram_mean.append(None)
            k_gram_std.append(None)

    result = {
        "dims": dims_t,
        "n_samples": int(n_samples),
        "seed": int(seed),
        "kappa2_mean": kappa2_mean,
        "kappa2_std": kappa2_std,
        "K_ent_mean": k_ent_mean,
        "K_ent_std": k_ent_std,
        "K_Gram_mean": k_gram_mean,
        "K_Gram_std": k_gram_std,
    }
    if use_cache:
        _BALANCED_NULL_CACHE[key] = result
    return result


# ---------------------------------------------------------------------------
# Metric M1: Finite-N Wishart & Balanced-Null Spectral Dispersion
# ---------------------------------------------------------------------------

def wishart_kappa2_null(m: int, n: int) -> float:
    """Exact finite-(m, n) white Wishart null mean for kappa_2(W)."""
    d = min(int(m), int(n))
    return float(d * (m + n + 1) / (m * n + 2))


def compute_matrix_m1(W: ArrayLike) -> Dict[str, Any]:
    """Compute single-matrix M1 spectral dispersion metrics."""
    w_np = _to_numpy_f64(W)
    m, n = w_np.shape
    d = min(m, n)
    s = np.linalg.svd(w_np, compute_uv=False)
    s_med = float(np.median(s)) if s.size > 0 else 0.0
    s1_over_smed = float(s[0] / max(s_med, 1e-30)) if s.size > 0 else 0.0
    lam = s * s
    s1 = float(np.sum(lam))
    s2 = float(np.sum(lam * lam))
    mu_w = wishart_kappa2_null(m, n)
    if s1 <= 0.0 or s2 <= 0.0:
        return {
            "shape": (m, n),
            "d": d,
            "kappa2": None,
            "PR": 0.0,
            "PR_ratio": 0.0,
            "kappa2_wishart_null": mu_w,
            "sv": s.tolist(),
            "s_med": s_med,
            "s1_over_smed": s1_over_smed,
        }
    pr = (s1 * s1) / s2
    kappa2 = (d * s2) / (s1 * s1)
    return {
        "shape": (m, n),
        "d": d,
        "kappa2": float(kappa2),
        "PR": float(pr),
        "PR_ratio": float(pr / d),
        "kappa2_wishart_null": mu_w,
        "sv": s.tolist(),
        "s_med": s_med,
        "s1_over_smed": s1_over_smed,
    }


def compute_m1_spectral_dispersion(
    W_hat_list: Sequence[ArrayLike],
    n_null_samples: int = 400,
    null_seed: int = 202601,
    use_cache: bool = True,
    device: Union[str, torch.device] = "auto",
) -> Dict[str, Any]:
    """Compute Metric M1 across all canonicalized layers [W_hat_1, ..., W_hat_L]."""
    w_list, _, dims = _normalize_weights_biases(W_hat_list, None)
    null = get_balanced_gaussian_null(
        dims, n_samples=n_null_samples, seed=null_seed, use_cache=use_cache, device=device
    )

    per_layer: List[Dict[str, Any]] = []
    mat_k2: List[float] = []
    mat_pr_ratio: List[float] = []
    mat_z: List[float] = []

    for idx, w in enumerate(w_list):
        m1 = compute_matrix_m1(w)
        mu_b = null["kappa2_mean"][idx]
        sd_b = null["kappa2_std"][idx]
        z_k2: Optional[float] = None
        if m1["kappa2"] is not None and m1["d"] >= 2 and sd_b > 1e-12:
            z_k2 = float((m1["kappa2"] - mu_b) / sd_b)
        entry = {
            **m1,
            "layer": idx + 1,
            "kappa2_bal_mean": float(mu_b),
            "kappa2_bal_std": float(sd_b),
            "Z_kappa2": z_k2,
        }
        per_layer.append(entry)
        if m1["d"] >= 2 and m1["kappa2"] is not None:
            mat_k2.append(m1["kappa2"])
            mat_pr_ratio.append(m1["PR_ratio"])
            if z_k2 is not None:
                mat_z.append(z_k2)

    return {
        "dims": dims,
        "per_layer": per_layer,
        "kappa2_mean": float(np.mean(mat_k2)) if mat_k2 else None,
        "kappa2_max": float(np.max(mat_k2)) if mat_k2 else None,
        "PR_ratio_mean": float(np.mean(mat_pr_ratio)) if mat_pr_ratio else None,
        "PR_ratio_min": float(np.min(mat_pr_ratio)) if mat_pr_ratio else None,
        "Z_kappa2_mean": float(np.mean(mat_z)) if mat_z else None,
        "Z_kappa2_max_abs": float(np.max(np.abs(mat_z))) if mat_z else None,
    }


# ---------------------------------------------------------------------------
# Metric M2: Frame Polytope Coherence & Correlation-Trap Index
# ---------------------------------------------------------------------------

def k_gram_null(n: int) -> float:
    """Exact finite-n ratio-of-means null for K_Gram: 3n / (n + 2)."""
    return float(3.0 * n / (n + 2.0))


def k_ent_raw_null(m: int, n: int) -> float:
    """Exact raw Gaussian entry-kurtosis null: 3mn / (mn + 2)."""
    mn = m * n
    return float(3.0 * mn / (mn + 2.0))


def compute_matrix_m2(W: ArrayLike) -> Dict[str, Any]:
    """Compute single-matrix M2 frame coherence (K_Gram) and entry kurtosis (K_ent)."""
    w_np = _to_numpy_f64(W)
    m, n = w_np.shape

    w2 = w_np * w_np
    mean_w2 = float(np.mean(w2))
    mean_w4 = float(np.mean(w2 * w2))
    k_ent = (mean_w4 / (mean_w2 * mean_w2)) if mean_w2 > 0.0 else None

    r_norms = np.linalg.norm(w_np, axis=1)
    alive = r_norms > 0.0
    m_alive = int(np.sum(alive))
    k_gram: Optional[float] = None
    if m_alive >= 2:
        r_hat = w_np[alive] / r_norms[alive, None]
        g = r_hat @ r_hat.T
        np.fill_diagonal(g, 0.0)
        denom_cnt = float(m_alive * (m_alive - 1))
        g2 = g * g
        m2 = float(np.sum(g2)) / denom_cnt
        m4 = float(np.sum(g2 * g2)) / denom_cnt
        if m2 > 1e-30:
            k_gram = float(m4 / (m2 * m2))

    return {
        "shape": (m, n),
        "K_Gram": None if k_gram is None else float(k_gram),
        "K_Gram_null": k_gram_null(n),
        "K_ent": None if k_ent is None else float(k_ent),
        "K_ent_raw_null": k_ent_raw_null(m, n),
    }


def compute_m2_frame_coherence(
    W_hat_list: Sequence[ArrayLike],
    n_null_samples: int = 400,
    null_seed: int = 202601,
    use_cache: bool = True,
    device: Union[str, torch.device] = "auto",
) -> Dict[str, Any]:
    """Compute Metric M2 across all canonicalized layers [W_hat_1, ..., W_hat_L]."""
    w_list, _, dims = _normalize_weights_biases(W_hat_list, None)
    null = get_balanced_gaussian_null(
        dims, n_samples=n_null_samples, seed=null_seed, use_cache=use_cache, device=device
    )

    per_layer: List[Dict[str, Any]] = []
    mat_ke: List[float] = []
    mat_kg: List[float] = []
    mat_z_ke: List[float] = []
    mat_z_kg: List[float] = []

    for idx, w in enumerate(w_list):
        m2 = compute_matrix_m2(w)
        ke_mu = null["K_ent_mean"][idx]
        ke_sd = null["K_ent_std"][idx]
        kg_mu = null["K_Gram_mean"][idx]
        kg_sd = null["K_Gram_std"][idx]

        z_ke = None
        if m2["K_ent"] is not None and ke_sd > 1e-12:
            z_ke = float((m2["K_ent"] - ke_mu) / ke_sd)
        z_kg = None
        if m2["K_Gram"] is not None and kg_mu is not None and kg_sd is not None and kg_sd > 1e-12:
            z_kg = float((m2["K_Gram"] - kg_mu) / kg_sd)

        entry = {
            **m2,
            "layer": idx + 1,
            "K_ent_bal_mean": float(ke_mu),
            "K_ent_bal_std": float(ke_sd),
            "Z_K_ent": z_ke,
            "K_Gram_bal_mean": kg_mu,
            "K_Gram_bal_std": kg_sd,
            "Z_K_Gram": z_kg,
        }
        per_layer.append(entry)
        m, n = m2["shape"]
        if min(m, n) >= 2:
            if m2["K_ent"] is not None:
                mat_ke.append(m2["K_ent"])
            if m2["K_Gram"] is not None:
                mat_kg.append(m2["K_Gram"])
            if z_ke is not None:
                mat_z_ke.append(z_ke)
            if z_kg is not None:
                mat_z_kg.append(z_kg)

    return {
        "dims": dims,
        "per_layer": per_layer,
        "K_ent_max": float(np.max(mat_ke)) if mat_ke else None,
        "K_ent_mean": float(np.mean(mat_ke)) if mat_ke else None,
        "K_Gram_mean": float(np.mean(mat_kg)) if mat_kg else None,
        "K_Gram_max": float(np.max(mat_kg)) if mat_kg else None,
        "Z_K_ent_max": float(np.max(mat_z_ke)) if mat_z_ke else None,
        "Z_K_Gram_max_abs": float(np.max(np.abs(mat_z_kg))) if mat_z_kg else None,
        "R_trap_max": float(
            max(
                e["K_ent"] / e["K_ent_bal_mean"]
                for e in per_layer
                if min(e["shape"]) >= 2
                and e["K_ent"] is not None
                and e["K_ent_bal_mean"] is not None
                and e["K_ent_bal_mean"] > 1e-12
            )
        )
        if any(
            min(e["shape"]) >= 2
            and e["K_ent"] is not None
            and e["K_ent_bal_mean"] is not None
            and e["K_ent_bal_mean"] > 1e-12
            for e in per_layer
        )
        else None,
    }


def compute_composition_alignment(B: ArrayLike, A: ArrayLike) -> Dict[str, Any]:
    """Exact finite-d Schur-Lemma Haar-O(d) cross-circuit composition statistic (Thm 3e).

    Given upstream operator ``A`` of shape ``(d, n_A)`` and downstream operator
    ``B`` of shape ``(m_B, d)``, defines normalized residual Grams
    ``G_A = A A^T / ||A||_F^2`` and ``G_B = B^T B / ||B||_F^2`` and computes:
        T_comp = ||B A||_F^2 / (||B||_F^2 ||A||_F^2) = Tr(G_B G_A)
        mu_Haar = 1 / d
        sigma_Haar^2 = 2 (Tr(G_A^2) - 1/d)(Tr(G_B^2) - 1/d) / ((d - 1)(d + 2))
        Z_comp = (T_comp - 1/d) / sigma_Haar

    Strictly invariant under full O(d) residual rotations, GL(d_h) head transforms,
    and within-block balancing. Valid iff d >= 2 and sigma_Haar^2 > 1e-14 / d^2.
    """
    a_np = _to_numpy_f64(A)
    b_np = _to_numpy_f64(B)
    if a_np.ndim != 2 or b_np.ndim != 2:
        raise ValueError("A and B must be 2D matrices.")
    d = int(a_np.shape[0])
    if b_np.shape[1] != d:
        raise ValueError(f"Inner dimension mismatch: B {b_np.shape} @ A {a_np.shape}.")

    na_sq = float(np.sum(a_np * a_np))
    nb_sq = float(np.sum(b_np * b_np))
    mu_haar = (1.0 / float(d)) if d > 0 else None
    result: Dict[str, Any] = {
        "d": d,
        "valid": False,
        "T_comp": None,
        "mu_Haar": mu_haar,
        "var_Haar": None,
        "sigma_Haar": None,
        "Z_comp": None,
    }
    if d < 2 or na_sq <= 1e-30 or nb_sq <= 1e-30:
        return result

    ba = b_np @ a_np
    t_comp = float(np.sum(ba * ba) / (na_sq * nb_sq))
    g_a = (a_np @ a_np.T) / na_sq
    g_b = (b_np.T @ b_np) / nb_sq
    tr_ga2 = float(np.sum(g_a * g_a))
    tr_gb2 = float(np.sum(g_b * g_b))
    ea = max(0.0, tr_ga2 - mu_haar)
    eb = max(0.0, tr_gb2 - mu_haar)
    var_haar = (2.0 * ea * eb) / float((d - 1) * (d + 2))
    eps_tol = 1e-14 / float(d * d)

    result["T_comp"] = t_comp
    result["var_Haar"] = float(var_haar)
    if var_haar <= eps_tol:
        return result
    sigma_haar = math.sqrt(var_haar)
    result["valid"] = True
    result["sigma_Haar"] = float(sigma_haar)
    result["Z_comp"] = float((t_comp - mu_haar) / sigma_haar)
    return result


# ---------------------------------------------------------------------------
# Metric M3: Exact Off-Diagonal S_d-QAP Alignment (with Z_align_min!)
# ---------------------------------------------------------------------------

def exact_qap_moments(A: np.ndarray, B: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Exact closed-form S_d permutation moments for symmetric zero-diag A, B."""
    d = A.shape[0]
    t_obs = float(np.sum(A * B))
    s_a = float(np.sum(A))
    s_b = float(np.sum(B))
    s_a2 = float(np.sum(A * A))
    s_b2 = float(np.sum(B * B))
    r_a2 = float(np.sum(np.sum(A, axis=1) ** 2))
    r_b2 = float(np.sum(np.sum(B, axis=1) ** 2))

    mu_qap = (s_a * s_b) / (d * (d - 1))
    term1 = (2.0 * s_a2 * s_b2) / (d * (d - 1))
    term2 = (4.0 * (r_a2 - s_a2) * (r_b2 - s_b2)) / (d * (d - 1) * (d - 2))
    term3 = (
        (s_a * s_a - 4.0 * r_a2 + 2.0 * s_a2) * (s_b * s_b - 4.0 * r_b2 + 2.0 * s_b2)
    ) / (d * (d - 1) * (d - 2) * (d - 3))
    var_qap = term1 + term2 + term3 - mu_qap * mu_qap
    return t_obs, float(mu_qap), float(var_qap), s_a2, s_b2


def _compute_interface_qap(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    interface_id: Union[int, str],
) -> Dict[str, Any]:
    """Compute exact zero-diag S_d-QAP alignment for a pair (B_in, A_out).

    ``b_mat`` has shape ``(d_mid, d_prev)`` (rows feed into shared coordinates);
    ``a_mat`` has shape ``(d_next, d_mid)`` (cols read from shared coordinates).
    """
    d_prev = int(b_mat.shape[1])
    d_curr = int(b_mat.shape[0])
    d_next = int(a_mat.shape[0])
    if a_mat.shape[1] != d_curr:
        raise ValueError(f"Interface mismatch: {b_mat.shape} -> {a_mat.shape}.")
    r_eff_prod = _sv_erank(a_mat @ b_mat)

    entry: Dict[str, Any] = {
        "interface": interface_id,
        "dims": (d_prev, d_curr, d_next),
        "valid": False,
        "T_align": None,
        "mu_QAP": None,
        "var_QAP": None,
        "sigma_QAP": None,
        "eps_tol": None,
        "Z_align": None,
        "r_eff_prod": float(r_eff_prod),
        "reason_invalid": None,
    }

    if d_prev < 2 or d_curr < 4 or d_next < 2:
        entry["reason_invalid"] = "dim_constraint"
        return entry

    r_norms = np.linalg.norm(b_mat, axis=1)
    c_norms = np.linalg.norm(a_mat, axis=0)
    alive = (r_norms > 0.0) & (c_norms > 0.0)
    d_eff = int(np.sum(alive))
    if d_eff < 4:
        entry["reason_invalid"] = "too_few_alive_neurons"
        return entry

    r_hat = b_mat[alive, :] / r_norms[alive, None]
    c_hat = a_mat[:, alive] / c_norms[None, alive]
    g_a = c_hat.T @ c_hat
    g_b = r_hat @ r_hat.T
    np.fill_diagonal(g_a, 0.0)
    np.fill_diagonal(g_b, 0.0)

    t_obs, mu_qap, var_qap, s_a2, s_b2 = exact_qap_moments(g_a, g_b)
    eps_tol = 1e-12 * s_a2 * s_b2 / float(d_eff * d_eff)

    entry["T_align"] = t_obs
    entry["mu_QAP"] = mu_qap
    entry["var_QAP"] = var_qap
    entry["eps_tol"] = float(eps_tol)

    if s_a2 <= 0.0 or s_b2 <= 0.0 or var_qap <= eps_tol:
        entry["reason_invalid"] = "degenerate_qap_variance"
        return entry

    sigma_qap = math.sqrt(var_qap)
    z_align = (t_obs - mu_qap) / sigma_qap
    entry["valid"] = True
    entry["sigma_QAP"] = float(sigma_qap)
    entry["Z_align"] = float(z_align)
    return entry


def compute_m3_cross_layer_alignment(W_hat_list: Sequence[ArrayLike]) -> Dict[str, Any]:
    """Compute Metric M3 over valid interfaces, returning BOTH Z_align_max AND Z_align_min."""
    w_list, _, dims = _normalize_weights_biases(W_hat_list, None)
    n_layers = len(w_list)

    per_interface: List[Dict[str, Any]] = []
    valid_interfaces: List[int] = []
    valid_z: List[float] = []

    for l_idx in range(1, n_layers):
        entry = _compute_interface_qap(w_list[l_idx - 1], w_list[l_idx], l_idx)
        per_interface.append(entry)
        if entry["valid"] and entry["Z_align"] is not None:
            valid_interfaces.append(l_idx)
            valid_z.append(float(entry["Z_align"]))

    if valid_z:
        z_max = float(max(abs(z) for z in valid_z))
        z_min = float(min(abs(z) for z in valid_z))
        z_rms = float(math.sqrt(sum(z * z for z in valid_z) / len(valid_z)))
        z_signed_max = float(max(valid_z, key=abs))
        z_signed_min = float(min(valid_z, key=abs))
    else:
        z_max = None
        z_min = None
        z_rms = None
        z_signed_max = None
        z_signed_min = None

    return {
        "dims": dims,
        "per_interface": per_interface,
        "valid_interfaces": valid_interfaces,
        "valid_Z_align": valid_z,
        "n_valid_interfaces": len(valid_interfaces),
        "Z_align_max": z_max,
        "Z_align_min": z_min,
        "Z_align_RMS": z_rms,
        "Z_align_signed_max": z_signed_max,
        "Z_align_signed_min": z_signed_min,
        "r_eff_prod_mean": float(np.mean([e["r_eff_prod"] for e in per_interface])) if per_interface else None,
        "r_eff_prod_min": float(np.min([e["r_eff_prod"] for e in per_interface])) if per_interface else None,
    }


# ---------------------------------------------------------------------------
# Metric M4: Wiener-Hermite Folding Profile & Autograd Module Engine
# ---------------------------------------------------------------------------

def cho_saul_f_nl_null(n_layers: int) -> Optional[float]:
    """Exact iterated Cho-Saul mean-field null F_NL^(L, null) for ReLU depth L."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
    if n_layers == 1:
        return 0.0
    c_0 = 0.0
    cp_0 = 1.0
    for _ in range(n_layers - 1):
        u = max(-1.0, min(1.0, c_0))
        kappa1 = (math.sqrt(max(0.0, 1.0 - u * u)) + (math.pi - math.acos(u)) * u) / (2.0 * math.pi)
        kappa1_p = (math.pi - math.acos(u)) / (2.0 * math.pi)
        c_0 = 2.0 * kappa1
        cp_0 = 2.0 * kappa1_p * cp_0
    denom = 1.0 - c_0
    if denom <= 0.0:
        return None
    return float(1.0 - cp_0 / denom)


def _eval_batch_m4_homogeneous(
    w_batch: List[torch.Tensor],
    b_batch: Optional[List[Optional[torch.Tensor]]],
    z: torch.Tensor,
    activation: str,
    negative_slope: float,
    scale_prod_sq: float,
    chunk_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_total = w_batch[0].shape[0]
    n_layers = len(w_batch)
    m_probes = z.shape[0]
    d_out = w_batch[-1].shape[1]
    dtype = z.dtype

    f_nl_all = np.empty(b_total, dtype=np.float64)
    r_bend_all = np.empty(b_total, dtype=np.float64)
    e_bend_all = np.empty(b_total, dtype=np.float64)
    d_wh_all = np.empty(b_total, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, b_total, chunk_size):
            end = min(start + chunk_size, b_total)
            bc = end - start
            wc = [w[start:end] for w in w_batch]
            bc_list = None if b_batch is None else [
                None if b is None else b[start:end] for b in b_batch
            ]

            h = z.unsqueeze(0).expand(bc, m_probes, z.shape[1])
            masks: List[torch.Tensor] = []
            for l_idx in range(n_layers - 1):
                pre = torch.matmul(h, wc[l_idx].transpose(-1, -2))
                if bc_list is not None and bc_list[l_idx] is not None:
                    pre = pre + bc_list[l_idx].unsqueeze(1)
                if activation == "relu":
                    mask = (pre > 0.0).to(dtype)
                else:
                    mask = torch.where(
                        pre > 0.0,
                        torch.ones_like(pre),
                        torch.full_like(pre, negative_slope),
                    )
                masks.append(mask)
                h = pre * mask

            y = torch.matmul(h, wc[-1].transpose(-1, -2))
            if bc_list is not None and bc_list[-1] is not None:
                y = y + bc_list[-1].unsqueeze(1)

            y_centered = y - y.mean(dim=1, keepdim=True)
            cov_y_trace = (y_centered * y_centered).sum(dim=-1).mean(dim=1)

            if d_out == 1:
                g = wc[-1].squeeze(1).unsqueeze(1).expand(bc, m_probes, wc[-1].shape[2])
                for l_idx in range(n_layers - 2, -1, -1):
                    g = torch.matmul(g * masks[l_idx], wc[l_idx])
                j_bar = g.mean(dim=1)
                j_bar_sq = (j_bar * j_bar).sum(dim=-1)
                j_c = g - j_bar.unsqueeze(1)
                sigma_j = torch.matmul(j_c.transpose(-1, -2), j_c) / float(m_probes)
            else:
                j = wc[-1].unsqueeze(1).expand(bc, m_probes, d_out, wc[-1].shape[2])
                for l_idx in range(n_layers - 2, -1, -1):
                    j = torch.matmul(j * masks[l_idx].unsqueeze(-2), wc[l_idx].unsqueeze(1))
                j_bar = j.mean(dim=1)
                j_bar_sq = (j_bar * j_bar).sum(dim=(-2, -1))
                j_c = j - j_bar.unsqueeze(1)
                sigma_j = torch.einsum("bmoi,bmoj->bij", j_c, j_c) / float(m_probes)

            tr_sigma = torch.diagonal(sigma_j, dim1=-2, dim2=-1).sum(dim=-1)
            f_nl = torch.where(
                cov_y_trace > 1e-30,
                1.0 - j_bar_sq / cov_y_trace.clamp_min(1e-30),
                torch.zeros_like(cov_y_trace),
            ).clamp(0.0, 1.0)
            d_wh = torch.where(
                cov_y_trace > 1e-30,
                (j_bar_sq + tr_sigma) / cov_y_trace.clamp_min(1e-30),
                torch.full_like(cov_y_trace, float("nan")),
            )
            e_bend = tr_sigma / float(scale_prod_sq)

            sigma_sym = 0.5 * (sigma_j + sigma_j.transpose(-1, -2))
            eigvals = torch.linalg.eigvalsh(sigma_sym).clamp_min(0.0)
            eig_sum = eigvals.sum(dim=-1, keepdim=True)
            p = torch.where(eig_sum > 1e-30, eigvals / eig_sum.clamp_min(1e-30), torch.zeros_like(eigvals))
            log_p = torch.where(p > 0.0, torch.log(p.clamp_min(1e-300)), torch.zeros_like(p))
            r_bend = torch.where(
                eig_sum.squeeze(-1) > 1e-30,
                torch.exp(-(p * log_p).sum(dim=-1)),
                torch.zeros_like(tr_sigma),
            )

            f_nl_all[start:end] = f_nl.cpu().numpy()
            r_bend_all[start:end] = r_bend.cpu().numpy()
            e_bend_all[start:end] = e_bend.cpu().numpy()
            d_wh_all[start:end] = d_wh.cpu().numpy()

    return f_nl_all, r_bend_all, e_bend_all, d_wh_all


def _eval_batch_m4_smooth_autograd(
    w_batch: List[torch.Tensor],
    b_batch: Optional[List[Optional[torch.Tensor]]],
    z: torch.Tensor,
    activation: str,
    scale_prod_sq: float,
    chunk_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_total = w_batch[0].shape[0]
    n_layers = len(w_batch)
    m_probes, d_in = z.shape
    d_out = w_batch[-1].shape[1]

    f_nl_all = np.empty(b_total, dtype=np.float64)
    r_bend_all = np.empty(b_total, dtype=np.float64)
    e_bend_all = np.empty(b_total, dtype=np.float64)
    d_wh_all = np.empty(b_total, dtype=np.float64)

    for start in range(0, b_total, chunk_size):
        end = min(start + chunk_size, b_total)
        bc = end - start
        wc = [w[start:end] for w in w_batch]
        bc_list = None if b_batch is None else [
            None if b is None else b[start:end] for b in b_batch
        ]

        z_req = z.unsqueeze(0).expand(bc, m_probes, d_in).clone().detach().requires_grad_(True)
        h = z_req
        for l_idx in range(n_layers - 1):
            pre = torch.matmul(h, wc[l_idx].transpose(-1, -2))
            if bc_list is not None and bc_list[l_idx] is not None:
                pre = pre + bc_list[l_idx].unsqueeze(1)
            h = _apply_smooth_activation(pre, activation)
        y = torch.matmul(h, wc[-1].transpose(-1, -2))
        if bc_list is not None and bc_list[-1] is not None:
            y = y + bc_list[-1].unsqueeze(1)

        if d_out == 1:
            g = torch.autograd.grad(y.sum(), z_req, create_graph=False, retain_graph=False)[0]
            j_bar = g.mean(dim=1)
            j_bar_sq = (j_bar * j_bar).sum(dim=-1)
            j_c = g - j_bar.unsqueeze(1)
            sigma_j = torch.matmul(j_c.transpose(-1, -2), j_c) / float(m_probes)
        else:
            grads = []
            for o in range(d_out):
                g_o = torch.autograd.grad(
                    y[:, :, o].sum(),
                    z_req,
                    create_graph=False,
                    retain_graph=(o < d_out - 1),
                )[0]
                grads.append(g_o)
            j = torch.stack(grads, dim=2)
            j_bar = j.mean(dim=1)
            j_bar_sq = (j_bar * j_bar).sum(dim=(-2, -1))
            j_c = j - j_bar.unsqueeze(1)
            sigma_j = torch.einsum("bmoi,bmoj->bij", j_c, j_c) / float(m_probes)

        with torch.no_grad():
            y_det = y.detach()
            y_centered = y_det - y_det.mean(dim=1, keepdim=True)
            cov_y_trace = (y_centered * y_centered).sum(dim=-1).mean(dim=1)
            tr_sigma = torch.diagonal(sigma_j, dim1=-2, dim2=-1).sum(dim=-1)
            f_nl = torch.where(
                cov_y_trace > 1e-30,
                1.0 - j_bar_sq / cov_y_trace.clamp_min(1e-30),
                torch.zeros_like(cov_y_trace),
            ).clamp(0.0, 1.0)
            d_wh = torch.where(
                cov_y_trace > 1e-30,
                (j_bar_sq + tr_sigma) / cov_y_trace.clamp_min(1e-30),
                torch.full_like(cov_y_trace, float("nan")),
            )
            e_bend = tr_sigma / float(scale_prod_sq)

            sigma_sym = 0.5 * (sigma_j + sigma_j.transpose(-1, -2))
            eigvals = torch.linalg.eigvalsh(sigma_sym).clamp_min(0.0)
            eig_sum = eigvals.sum(dim=-1, keepdim=True)
            p = torch.where(eig_sum > 1e-30, eigvals / eig_sum.clamp_min(1e-30), torch.zeros_like(eigvals))
            log_p = torch.where(p > 0.0, torch.log(p.clamp_min(1e-300)), torch.zeros_like(p))
            r_bend = torch.where(
                eig_sum.squeeze(-1) > 1e-30,
                torch.exp(-(p * log_p).sum(dim=-1)),
                torch.zeros_like(tr_sigma),
            )

            f_nl_all[start:end] = f_nl.cpu().numpy()
            r_bend_all[start:end] = r_bend.cpu().numpy()
            e_bend_all[start:end] = e_bend.cpu().numpy()
            d_wh_all[start:end] = d_wh.cpu().numpy()

    return f_nl_all, r_bend_all, e_bend_all, d_wh_all


def _get_f_nl_null_mlp(
    dims: Tuple[int, ...],
    activation: str,
    negative_slope: float = 0.01,
    n_null: int = 16,
    n_probes: int = 256,
    seed: int = 202602,
    device: Union[str, torch.device] = "auto",
) -> Tuple[float, float]:
    """Cached Gaussian-init MC null (mean, std) for non-ReLU MLP F_NL."""
    act = activation.lower()
    key = (dims, act, float(negative_slope), int(n_null), int(n_probes), int(seed))
    cached = _F_NL_NULL_CACHE.get(key)
    if cached is not None:
        return cached
    dev = _resolve_device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    n_layers = len(dims) - 1
    w_batch = [
        (
            torch.randn((int(n_null), dims[l + 1], dims[l]), generator=gen, dtype=torch.float64)
            * math.sqrt(2.0 / float(dims[l]))
        ).to(dev)
        for l in range(n_layers)
    ]
    z = _get_antithetic_probes(dims[0], n_probes, seed + 17, device=dev, dtype=torch.float64)
    if act in HOMOGENEOUS_ACTIVATIONS:
        f_vals, _, _, _ = _eval_batch_m4_homogeneous(
            w_batch, None, z, act, float(negative_slope), 1.0, chunk_size=max(1, int(n_null))
        )
    else:
        f_vals, _, _, _ = _eval_batch_m4_smooth_autograd(
            w_batch, None, z, act, 1.0, chunk_size=max(1, min(16, int(n_null)))
        )
    mu = float(np.mean(f_vals))
    sd = float(np.std(f_vals, ddof=1)) if f_vals.size > 1 else 0.05
    _F_NL_NULL_CACHE[key] = (mu, sd)
    return mu, sd


def compute_m4_nonlinear_folding(
    weights: Sequence[ArrayLike],
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
    activation: str = "relu",
    negative_slope: float = 0.01,
    n_probes: int = 8192,
    n_rot: int = 32,
    seed: int = 0,
    probe_seed: Optional[int] = None,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
    canon: Optional[Dict[str, Any]] = None,
    rot_f_std_guard: float = 1e-4,
) -> Dict[str, Any]:
    """Compute Metric M4 Wiener-Hermite folding profile and Haar O(d_l) z-scores."""
    act = activation.lower()
    if act not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {sorted(SUPPORTED_ACTIVATIONS)}."
        )

    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype)
    p_seed = seed if probe_seed is None else probe_seed

    if act in HOMOGENEOUS_ACTIVATIONS:
        if canon is None:
            canon = canonical_balance_mlp(
                weights, biases, activation=act, negative_slope=float(negative_slope)
            )
        w_eval_np = canon["W_hat"]
        b_eval_np = canon["b_hat"]
        dims = canon["dims"]
        scale_prod_sq = 1.0
    else:
        w_eval_np, b_eval_np, dims = _normalize_weights_biases(weights, biases)
        scale_prod_sq = 1.0
        for w in w_eval_np:
            fn_sq = float(np.sum(w * w))
            scale_prod_sq *= fn_sq if fn_sq > 0.0 else 1.0

    n_layers = len(w_eval_np)
    d_in = dims[0]
    z = _get_antithetic_probes(d_in, n_probes, p_seed, device=dev, dtype=dt)

    w_base = [torch.tensor(w, dtype=dt, device=dev).unsqueeze(0) for w in w_eval_np]
    b_base = None
    if b_eval_np is not None:
        b_base = [
            None if b is None else torch.tensor(b, dtype=dt, device=dev).unsqueeze(0)
            for b in b_eval_np
        ]

    if act in HOMOGENEOUS_ACTIVATIONS:
        f_base, r_base, e_base, dwh_base = _eval_batch_m4_homogeneous(
            w_base, b_base, z, act, float(negative_slope), scale_prod_sq, chunk_size=1
        )
    else:
        f_base, r_base, e_base, dwh_base = _eval_batch_m4_smooth_autograd(
            w_base, b_base, z, act, scale_prod_sq, chunk_size=1
        )

    f_nl = float(f_base[0])
    r_bend = float(r_base[0])
    e_bend = float(e_base[0])
    dirichlet_wh: Optional[float] = (
        float(dwh_base[0]) if math.isfinite(float(dwh_base[0])) else None
    )
    if act == "relu":
        f_nl_null: Optional[float] = cho_saul_f_nl_null(n_layers)
        f_nl_std_null: Optional[float] = None
    else:
        f_nl_null, f_nl_std_null = _get_f_nl_null_mlp(
            dims, act, negative_slope=float(negative_slope), device=dev
        )

    per_layer_rot: List[Dict[str, Any]] = []
    z_rot_e_valid: List[float] = []
    z_rot_f_valid: List[float] = []
    z_rot_r_valid: List[float] = []
    z_rot_j_valid: List[float] = []

    if n_rot > 0 and n_layers > 1:
        b_rot = int(n_rot)
        for l_idx in range(1, n_layers):
            d_l = dims[l_idx]
            q_batch = _sample_haar_orthogonal_torch(
                b_rot, d_l, device=dev, dtype=dt, seed=int(seed) + 10007 * l_idx
            )
            w_rot: List[torch.Tensor] = []
            for k in range(n_layers):
                wk = w_base[k].expand(b_rot, -1, -1)
                if k == l_idx - 1:
                    wk = torch.matmul(q_batch, wk)
                elif k == l_idx:
                    wk = torch.matmul(wk, q_batch.transpose(-1, -2))
                w_rot.append(wk)
            b_rot_list: Optional[List[Optional[torch.Tensor]]] = None
            if b_base is not None:
                b_rot_list = []
                for k in range(n_layers):
                    bk = b_base[k]
                    if bk is None:
                        b_rot_list.append(None)
                    elif k == l_idx - 1:
                        b_rot_list.append(
                            torch.matmul(q_batch, bk.expand(b_rot, -1).unsqueeze(-1)).squeeze(-1)
                        )
                    else:
                        b_rot_list.append(bk.expand(b_rot, -1))

            if act in HOMOGENEOUS_ACTIVATIONS:
                f_q, r_q, e_q, _ = _eval_batch_m4_homogeneous(
                    w_rot, b_rot_list, z, act, float(negative_slope), scale_prod_sq, chunk_size=32
                )
            else:
                f_q, r_q, e_q, _ = _eval_batch_m4_smooth_autograd(
                    w_rot, b_rot_list, z, act, scale_prod_sq, chunk_size=16
                )

            e_mu = float(np.mean(e_q))
            e_sd = float(np.std(e_q, ddof=1)) if b_rot > 1 else 0.0
            z_rot_e = float((e_bend - e_mu) / e_sd) if e_sd > 1e-15 else None

            f_mu = float(np.mean(f_q))
            f_sd = float(np.std(f_q, ddof=1)) if b_rot > 1 else 0.0
            z_rot_f = float((f_nl - f_mu) / f_sd) if f_sd > rot_f_std_guard else None

            r_mu = float(np.mean(r_q))
            r_sd = float(np.std(r_q, ddof=1)) if b_rot > 1 else 0.0
            z_rot_r = float(abs(r_bend - r_mu) / r_sd) if r_sd > 1e-4 else 0.0
            z_rot_e_pos = max(0.0, z_rot_e) if z_rot_e is not None else 0.0
            z_rot_j = float(math.sqrt(0.5 * (z_rot_e_pos * z_rot_e_pos + z_rot_r * z_rot_r)))

            if z_rot_e is not None:
                z_rot_e_valid.append(z_rot_e)
            if z_rot_f is not None:
                z_rot_f_valid.append(z_rot_f)
            z_rot_r_valid.append(z_rot_r)
            z_rot_j_valid.append(z_rot_j)

            per_layer_rot.append(
                {
                    "layer": l_idx,
                    "E_bend_rot_mean": e_mu,
                    "E_bend_rot_std": e_sd,
                    "Z_rot_energy": z_rot_e,
                    "F_NL_rot_mean": f_mu,
                    "F_NL_rot_std": f_sd,
                    "Z_rot_F": z_rot_f,
                    "r_bend_rot_mean": r_mu,
                    "r_bend_rot_std": r_sd,
                    "r_bend_rot_delta": float(r_bend - r_mu),
                    "r_bend_rot_abs_delta": float(abs(r_bend - r_mu)),
                    "Z_rot_rank": z_rot_r,
                    "Z_rot_joint": z_rot_j,
                }
            )

    return {
        "dims": dims,
        "activation": act,
        "evaluated_on_canonical": act in HOMOGENEOUS_ACTIVATIONS,
        "n_probes": int(z.shape[0]),
        "n_rot": int(n_rot),
        "F_NL": f_nl,
        "F_NL_null": f_nl_null,
        "F_NL_std_null": f_nl_std_null,
        "dirichlet_wh": dirichlet_wh,
        "r_bend": r_bend,
        "r_bend_ratio": float(r_bend / d_in),
        "E_bend": e_bend,
        "d2_E_bend": float((d_in * d_in) * e_bend),
        "Z_rot_energy_max": float(max(z_rot_e_valid)) if z_rot_e_valid else None,
        "Z_rot_energy_min": float(min(z_rot_e_valid)) if z_rot_e_valid else None,
        "Z_rot_F_max": float(max(z_rot_f_valid)) if z_rot_f_valid else None,
        "Z_rot_F_min": float(min(z_rot_f_valid)) if z_rot_f_valid else None,
        "Z_rot_rank_max": float(max(z_rot_r_valid)) if z_rot_r_valid else None,
        "Z_rot_joint_max": float(max(z_rot_j_valid)) if z_rot_j_valid else None,
        "Z_rot_joint_min": float(min(z_rot_j_valid)) if z_rot_j_valid else None,
        "per_layer_rot": per_layer_rot,
    }


def compute_m4_module(
    model: nn.Module,
    input_shape: Union[int, Tuple[int, ...]],
    n_probes: int = 2048,
    seed: int = 0,
    scale_prod_sq: Optional[float] = None,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """Compute M4 Wiener-Hermite folding profile for an arbitrary PyTorch ``nn.Module``.

    Uses exact batched autograd Jacobians over isotropic Gaussian probes
    ``Z ~ N(0, I)`` of shape ``(n_probes, *input_shape)`` without modifying the
    original module parameters. Works seamlessly for ``SmallMLP``, ``SmallResMLP``,
    ``SmallTransformer`` (continuous embeddings ``input_shape=(T, d_model)``), and
    custom user modules.
    """
    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype)
    shape_t = (int(input_shape),) if isinstance(input_shape, (int, np.integer)) else tuple(int(s) for s in input_shape)
    d_in_flat = int(math.prod(shape_t))

    z_all = _get_antithetic_probes(shape_t, n_probes, seed, device=dev, dtype=dt)
    m_eff = int(z_all.shape[0])

    # Move a float64/target-dtype shadow copy to target device only if needed.
    import copy

    orig_training = model.training
    mod_eval = copy.deepcopy(model).to(device=dev, dtype=dt)
    mod_eval.eval()

    if scale_prod_sq is None:
        sq_prod = 1.0
        for p in mod_eval.modules():
            if isinstance(p, nn.Linear):
                fn_sq = float((p.weight.detach() ** 2).sum().item())
                if fn_sq > 0.0:
                    sq_prod *= fn_sq
        scale_norm_sq = sq_prod if (sq_prod > 0.0 and math.isfinite(sq_prod)) else 1.0
    else:
        scale_norm_sq = float(scale_prod_sq) if float(scale_prod_sq) > 0.0 else 1.0

    # Accumulate exact output mean/variance and Jacobian mean/covariance in two-pass streaming.
    y_chunks: List[torch.Tensor] = []
    j_chunks: List[torch.Tensor] = []
    for start in range(0, m_eff, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), m_eff)
        zc = z_all[start:end].clone().detach().requires_grad_(True)
        yc = mod_eval(zc)
        if yc.ndim == 1:
            yc = yc.unsqueeze(-1)
        elif yc.ndim > 2:
            yc = yc.reshape(yc.shape[0], -1)
        d_out = int(yc.shape[1])

        if d_out == 1:
            gc = torch.autograd.grad(yc.sum(), zc, create_graph=False, retain_graph=False)[0]
            jc = gc.detach().reshape(end - start, 1, d_in_flat)
        else:
            grads = []
            for o in range(d_out):
                go = torch.autograd.grad(
                    yc[:, o].sum(),
                    zc,
                    create_graph=False,
                    retain_graph=(o < d_out - 1),
                )[0]
                grads.append(go.detach().reshape(end - start, d_in_flat))
            jc = torch.stack(grads, dim=1)

        y_chunks.append(yc.detach())
        j_chunks.append(jc)

    if orig_training:
        model.train()

    with torch.no_grad():
        y_all = torch.cat(y_chunks, dim=0)  # (M, d_out)
        j_all = torch.cat(j_chunks, dim=0)  # (M, d_out, d_in_flat)

        y_c = y_all - y_all.mean(dim=0, keepdim=True)
        cov_y_trace = float((y_c * y_c).sum(dim=-1).mean().item())

        j_bar = j_all.mean(dim=0)
        j_bar_sq = float((j_bar * j_bar).sum().item())
        j_c = j_all - j_bar.unsqueeze(0)
        sigma_j = torch.einsum("moi,moj->ij", j_c, j_c) / float(m_eff)
        tr_sigma = float(torch.diagonal(sigma_j).sum().item())

        f_nl = float(max(0.0, min(1.0, 1.0 - j_bar_sq / cov_y_trace))) if cov_y_trace > 1e-30 else 0.0
        dirichlet_wh = (
            float((j_bar_sq + tr_sigma) / cov_y_trace) if cov_y_trace > 1e-30 else None
        )
        e_bend = float(tr_sigma / scale_norm_sq)

        sigma_sym = 0.5 * (sigma_j + sigma_j.transpose(-1, -2))
        eigvals = torch.linalg.eigvalsh(sigma_sym).clamp_min(0.0).cpu().numpy()
        r_bend = _erank_from_weights(eigvals)

    return {
        "input_shape": shape_t,
        "d_in_flat": d_in_flat,
        "n_probes": m_eff,
        "F_NL": f_nl,
        "F_NL_null": None,
        "dirichlet_wh": dirichlet_wh,
        "r_bend": r_bend,
        "r_bend_ratio": float(r_bend / d_in_flat) if d_in_flat > 0 else 0.0,
        "E_bend": e_bend,
        "d2_E_bend": float((d_in_flat * d_in_flat) * e_bend),
        "raw_tr_sigma_J": tr_sigma,
        "scale_prod_sq": scale_norm_sq,
    }


# ---------------------------------------------------------------------------
# Classic Single-Layer HTSR Baselines
# ---------------------------------------------------------------------------

def _fit_alpha_csn(eigvals_pos: np.ndarray, min_tail: int = 4) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    x = np.sort(eigvals_pos)
    n = x.size
    if n < min_tail:
        return None, None, None
    uniq = np.unique(x[: n - min_tail + 1])
    best_ks = float("inf")
    best_alpha: Optional[float] = None
    best_xmin: Optional[float] = None
    best_ntail: Optional[int] = None

    for xmin in uniq:
        tail = x[x >= xmin]
        n_tail = tail.size
        if n_tail < min_tail:
            continue
        log_sum = float(np.sum(np.log(tail / xmin)))
        if log_sum <= 1e-30:
            continue
        alpha = 1.0 + n_tail / log_sum
        if not math.isfinite(alpha) or alpha <= 1.0:
            continue
        cdf = 1.0 - np.power(tail / xmin, 1.0 - alpha)
        idx = np.arange(n_tail, dtype=np.float64)
        ks = float(max(np.max(np.abs(idx / n_tail - cdf)), np.max(np.abs((idx + 1.0) / n_tail - cdf))))
        if ks < best_ks:
            best_ks = ks
            best_alpha = float(alpha)
            best_xmin = float(xmin)
            best_ntail = int(n_tail)

    return best_alpha, best_xmin, best_ntail


def _fit_alpha_hill(eigvals_pos: np.ndarray) -> Optional[float]:
    x = np.sort(eigvals_pos)
    n = x.size
    if n < 3:
        return None
    k = max(2, n // 2)
    if k < n:
        x_ref = float(x[n - k - 1])
        tail = x[n - k:]
        log_sum = float(np.sum(np.log(tail / x_ref)))
        if log_sum <= 1e-30:
            return None
        alpha = 1.0 + k / log_sum
    else:
        x_ref = float(x[0])
        tail = x[1:]
        log_sum = float(np.sum(np.log(tail / x_ref)))
        if log_sum <= 1e-30:
            return None
        alpha = 1.0 + (n - 1) / log_sum
    return float(alpha) if math.isfinite(alpha) else None


def compute_matrix_htsr_baselines(W: ArrayLike, min_tail: int = 4) -> Dict[str, Any]:
    """Compute classic single-layer HTSR baselines for one 2D matrix."""
    w_np = _to_numpy_f64(W)
    m, n = w_np.shape
    d = min(m, n)
    s = np.linalg.svd(w_np, compute_uv=False)
    lam = s * s
    lam_pos = lam[lam > 0.0]

    alpha_csn, x_min, n_tail = _fit_alpha_csn(lam_pos, min_tail=min_tail)
    alpha_hill = _fit_alpha_hill(lam_pos)
    erank = _erank_from_weights(s)

    s1 = float(np.sum(lam))
    s2 = float(np.sum(lam * lam))
    pr_ratio = ((s1 * s1) / (d * s2)) if (s1 > 0.0 and s2 > 0.0) else 0.0

    sv_med = float(np.median(s)) if s.size > 0 else 0.0
    sv_max_med = float(s[0] / sv_med) if (s.size > 0 and sv_med > 1e-30) else None

    return {
        "shape": (m, n),
        "d": d,
        "alpha_csn": alpha_csn,
        "alpha_csn_xmin": x_min,
        "alpha_csn_ntail": n_tail,
        "alpha_hill": alpha_hill,
        "erank": float(erank),
        "PR_ratio": float(pr_ratio),
        "sv_max_med_ratio": sv_max_med,
    }


def compute_htsr_baselines(weights: Sequence[ArrayLike], min_tail: int = 4) -> Dict[str, Any]:
    """Compute classic single-layer HTSR baselines on raw (un-balanced) weights."""
    w_list, _, dims = _normalize_weights_biases(weights, None)
    per_layer: List[Dict[str, Any]] = []
    csn_vals: List[float] = []
    hill_vals: List[float] = []
    erank_vals: List[float] = []
    pr_vals: List[float] = []
    sv_vals: List[float] = []

    for idx, w in enumerate(w_list):
        entry = {"layer": idx + 1, **compute_matrix_htsr_baselines(w, min_tail=min_tail)}
        per_layer.append(entry)
        if entry["d"] >= 2:
            if entry["alpha_csn"] is not None:
                csn_vals.append(entry["alpha_csn"])
            if entry["alpha_hill"] is not None:
                hill_vals.append(entry["alpha_hill"])
            erank_vals.append(entry["erank"])
            pr_vals.append(entry["PR_ratio"])
            if entry["sv_max_med_ratio"] is not None:
                sv_vals.append(entry["sv_max_med_ratio"])

    return {
        "dims": dims,
        "per_layer": per_layer,
        "alpha_csn_mean": float(np.mean(csn_vals)) if csn_vals else None,
        "alpha_hill_mean": float(np.mean(hill_vals)) if hill_vals else None,
        "erank_mean": float(np.mean(erank_vals)) if erank_vals else None,
        "PR_ratio_mean": float(np.mean(pr_vals)) if pr_vals else None,
        "sv_max_med_ratio_mean": float(np.mean(sv_vals)) if sv_vals else None,
    }


# ---------------------------------------------------------------------------
# Structural Scores: Legacy Table 2 (Ablation) + Continuous Null-Calibrated
# ---------------------------------------------------------------------------

def legacy_table2_score(
    m1: Dict[str, Any],
    m2: Dict[str, Any],
    m3: Dict[str, Any],
    m4: Dict[str, Any],
) -> Dict[str, Any]:
    """Legacy Stage 1/2 Table 2 hard-gated score (retained for ablation comparison)."""
    z_align = m3.get("Z_align_max")
    z_rot = m4.get("Z_rot_energy_max")
    f_nl = m4.get("F_NL")
    f_nl_null = m4.get("F_NL_null")
    f_ref = 0.4044 if f_nl_null is None else float(f_nl_null)
    r_bend = m4.get("r_bend")
    k_ent_max = m2.get("K_ent_max")
    z_k2_max_abs = m1.get("Z_kappa2_max_abs")

    g_align = 1.0 if z_align is None else _sigmoid((float(z_align) - 2.5) / 0.7)
    g_rot = 1.0 if z_rot is None else _sigmoid((float(z_rot) - 2.2) / 0.7)
    g_fold = 0.0 if f_nl is None else _sigmoid((float(f_nl) - (f_ref + 0.15)) / 0.08)
    g_rank = 0.0 if r_bend is None else _sigmoid((float(r_bend) - 2.2) / 0.4)
    g_trap = 1.0 if k_ent_max is None else _sigmoid((10.0 - float(k_ent_max)) / 2.0)

    score = float(g_align * g_rot * g_fold * g_rank * g_trap)

    if k_ent_max is not None and (
        (k_ent_max > 10.0 and (r_bend is None or r_bend < 2.5))
        or (
            k_ent_max > 15.0
            and (z_align is None or z_align < 2.0)
            and (z_rot is None or z_rot < 2.0)
        )
    ):
        verdict = "correlation_trap_spoof"
    elif r_bend is not None and (r_bend < 2.0 or (f_nl is not None and f_nl < 0.25 and r_bend < 2.5)):
        verdict = "rank1_linear_or_spike"
    elif (
        (z_align is None or z_align > 3.0)
        and (z_rot is None or z_rot > 2.5)
        and (f_nl is not None and f_nl > f_ref + 0.15)
        and (r_bend is not None and r_bend >= 2.5)
        and (k_ent_max is None or k_ent_max <= 10.0)
    ):
        verdict = "high_folding_intact"
    elif (
        z_rot is not None
        and z_rot <= 2.0
        and z_align is not None
        and z_align > 2.5
        and f_nl is not None
        and f_nl > f_ref + 0.10
    ):
        verdict = "broken_rotation"
    elif (
        (z_align is None or z_align <= 2.0)
        and (z_rot is None or z_rot <= 2.0)
        and (f_nl is None or f_nl <= f_ref + 0.15)
    ):
        if z_k2_max_abs is not None and z_k2_max_abs >= 2.0:
            verdict = "broken_arrangement"
        else:
            verdict = "random_noise"
    else:
        verdict = "weak_or_underfolded"

    return {
        "legacy_table2_score": score,
        "table2_structural_score": score,
        "table2_g_align": float(g_align),
        "table2_g_rot": float(g_rot),
        "table2_g_fold": float(g_fold),
        "table2_g_rank": float(g_rank),
        "table2_g_trap": float(g_trap),
        "table2_verdict": verdict,
    }


# Backwards-compatible alias
compute_table2_structural_score = legacy_table2_score


def compute_continuous_structural_score(
    m1: Dict[str, Any],
    m2: Dict[str, Any],
    m3: Dict[str, Any],
    m4: Dict[str, Any],
    f_nl_std_null: Optional[float] = None,
    f_nl_scale: float = 0.05,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """5-pillar null-calibrated continuous structural score (S_struct; see PAPER.md §2.4).

    Combines 5 fixed, non-pool-fitted constants chosen from theory/Stage 2 diagnostics:
        S_struct = p_align * p_rot * p_fold * p_rank * p_trap
    where:
      - p_align = Phi(Z_align_min - 2.0)   (1.0 only if n_valid_interfaces == 0)
      - p_rot   = Phi(Z_rot_joint_max - 2.0)
      - p_fold  = Phi((F_NL - F_NL_null) / max(F_NL_std_null, f_nl_scale) - 2.0)
                  (fixed ``f_nl_scale = 0.05`` floor when ``f_nl_std_null`` is omitted)
      - p_rank  = max(0.0, 1.0 - 1.0 / max(r_bend, 1.0))
      - p_trap  = Phi(6.0 - 2.0 * R_trap), R_trap = max_l K_ent(l) / K_ent_bal_mean(l)

    **Fail-closed default (``allow_partial=False``):** when any required pillar
    (``p_align``, ``p_rot``, ``p_fold``, ``p_rank``, or ``p_trap``) cannot be computed
    (e.g., ``compute_m4=False`` or missing activation-matched ``F_NL_null``), returns
    ``S_struct = None`` and records the missing pillars in ``S_struct_status`` rather
    than silently substituting ``1.0`` or a 3-layer ReLU fallback constant.
    Note: ``S_struct`` targets *nonlinear-folding* circuits (trained linear-task
    models score near ``0`` via ``p_fold * p_rank``).
    """
    missing: List[str] = []

    z_align_min = m3.get("Z_align_min")
    if z_align_min is None:
        z_align_min = m3.get("Z_align_max")
    if z_align_min is not None:
        p_align: Optional[float] = float(ndtr(float(z_align_min) - 2.0))
    elif m3.get("n_valid_interfaces") == 0:
        # Genuinely zero valid interfaces (e.g. 2-layer scalar MLP).
        p_align = 1.0
    else:
        p_align = None
        missing.append("p_align")

    z_rot_joint_max = m4.get("Z_rot_joint_max")
    if z_rot_joint_max is None:
        z_rot_e = m4.get("Z_rot_energy_max")
        z_rot_r = m4.get("Z_rot_rank_max")
        if z_rot_e is not None or z_rot_r is not None:
            ze = max(0.0, float(z_rot_e)) if z_rot_e is not None else 0.0
            zr = float(z_rot_r) if z_rot_r is not None else 0.0
            z_rot_joint_max = math.sqrt(0.5 * (ze * ze + zr * zr))
    if z_rot_joint_max is not None:
        p_rot: Optional[float] = float(ndtr(float(z_rot_joint_max) - 2.0))
    else:
        p_rot = None
        missing.append("p_rot")

    f_nl = m4.get("F_NL")
    f_nl_null = m4.get("F_NL_null")
    eff_std = m4.get("F_NL_std_null") if f_nl_std_null is None else f_nl_std_null
    f_sd = max(float(f_nl_scale), float(eff_std)) if eff_std is not None else float(f_nl_scale)
    if f_nl is not None and f_nl_null is not None:
        z_f: Optional[float] = (float(f_nl) - float(f_nl_null)) / f_sd
        p_fold: Optional[float] = float(ndtr(z_f - 2.0))
    else:
        z_f = None
        p_fold = None
        missing.append("p_fold")

    r_bend = m4.get("r_bend")
    if r_bend is not None:
        p_rank: Optional[float] = float(max(0.0, 1.0 - 1.0 / max(float(r_bend), 1.0)))
    else:
        p_rank = None
        missing.append("p_rank")

    r_trap = m2.get("R_trap_max")
    if r_trap is None and isinstance(m2.get("per_layer"), list):
        ratios = [
            float(e["K_ent"]) / float(e["K_ent_bal_mean"])
            for e in m2["per_layer"]
            if min(e.get("shape", (0, 0))) >= 2
            and e.get("K_ent") is not None
            and e.get("K_ent_bal_mean") is not None
            and float(e["K_ent_bal_mean"]) > 1e-12
        ]
        r_trap = max(ratios) if ratios else None
    if r_trap is None and m2.get("K_ent_max") is not None:
        r_trap = float(m2["K_ent_max"]) / 3.0
    if r_trap is not None:
        p_trap: Optional[float] = float(ndtr(6.0 - 2.0 * float(r_trap)))
    else:
        p_trap = None
        missing.append("p_trap")

    if missing and not allow_partial:
        s_struct: Optional[float] = None
        status = f"incomplete_missing_pillars:{','.join(missing)}"
    else:
        prod = 1.0
        for p_val in (p_align, p_rot, p_fold, p_rank, p_trap):
            if p_val is not None:
                prod *= p_val
        s_struct = float(prod)
        status = "complete" if not missing else f"partial_missing_pillars:{','.join(missing)}"

    return {
        "S_struct": s_struct,
        "continuous_structural_score": s_struct,
        "S_struct_status": status,
        "cs_p_align": p_align,
        "cs_p_rot": p_rot,
        "cs_p_fold": p_fold,
        "cs_p_rank": p_rank,
        "cs_p_trap": p_trap,
        "cs_R_trap": None if r_trap is None else float(r_trap),
        "cs_Z_F": None if z_f is None else float(z_f),
    }


# ---------------------------------------------------------------------------
# Unified Diagnostic Entrypoints
# ---------------------------------------------------------------------------

def diagnose_mlp(
    weights: Sequence[ArrayLike],
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
    activation: str = "relu",
    negative_slope: float = 0.01,
    n_probes: int = 8192,
    n_rot: int = 32,
    n_null_samples: int = 400,
    seed: int = 0,
    probe_seed: Optional[int] = None,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
    use_null_cache: bool = True,
    tol: float = 1e-13,
    max_iter: int = 200,
    dead_tol: float = 0.0,
) -> Dict[str, Any]:
    """Run full gauge-invariant data-free diagnostics on an MLP.

    Returns a flat JSON-serializable dict (safe for ``json.dumps(..., allow_nan=False)``).
    """
    act = activation.lower()
    canon = canonical_balance_mlp(
        weights,
        biases,
        tol=tol,
        max_iter=max_iter,
        dead_tol=dead_tol,
        activation=act,
        negative_slope=negative_slope,
    )
    m1 = compute_m1_spectral_dispersion(
        canon["W_hat"], n_null_samples=n_null_samples, use_cache=use_null_cache, device=device
    )
    m2 = compute_m2_frame_coherence(
        canon["W_hat"], n_null_samples=n_null_samples, use_cache=use_null_cache, device=device
    )
    m3 = compute_m3_cross_layer_alignment(canon["W_hat"])
    m4 = compute_m4_nonlinear_folding(
        weights,
        biases=biases,
        activation=act,
        negative_slope=negative_slope,
        n_probes=n_probes,
        n_rot=n_rot,
        seed=seed,
        probe_seed=probe_seed,
        device=device,
        dtype=dtype,
        canon=canon if act in HOMOGENEOUS_ACTIVATIONS else None,
    )
    htsr = compute_htsr_baselines(weights)
    t2 = legacy_table2_score(m1, m2, m3, m4)
    cs = compute_continuous_structural_score(m1, m2, m3, m4)

    flat: Dict[str, Any] = {
        "architecture": "mlp",
        "n_layers": len(canon["W_hat"]),
        "d_in": canon["dims"][0],
        "d_out": canon["dims"][-1],
        "activation": act,
        "has_biases": biases is not None,
        "canon_n_dead": canon["n_dead"],
        "canon_n_iter": canon["n_iter"],
        "canon_max_imbalance": canon["max_imbalance"],
        "canon_converged": canon["converged"],
        "canon_scale_product": canon["scale_product"],
        # M1 summary
        "m1_kappa2_mean": m1["kappa2_mean"],
        "m1_kappa2_max": m1["kappa2_max"],
        "m1_PR_ratio_mean": m1["PR_ratio_mean"],
        "m1_PR_ratio_min": m1["PR_ratio_min"],
        "m1_Z_kappa2_mean": m1["Z_kappa2_mean"],
        "m1_Z_kappa2_max_abs": m1["Z_kappa2_max_abs"],
        # M2 summary
        "m2_K_ent_max": m2["K_ent_max"],
        "m2_K_ent_mean": m2["K_ent_mean"],
        "m2_K_Gram_mean": m2["K_Gram_mean"],
        "m2_K_Gram_max": m2["K_Gram_max"],
        "m2_Z_K_ent_max": m2["Z_K_ent_max"],
        "m2_Z_K_Gram_max_abs": m2["Z_K_Gram_max_abs"],
        "m2_R_trap_max": m2["R_trap_max"],
        # M3 summary (both max and weakest-link min!)
        "m3_n_valid_interfaces": m3["n_valid_interfaces"],
        "m3_Z_align_max": m3["Z_align_max"],
        "m3_Z_align_min": m3["Z_align_min"],
        "m3_Z_align_RMS": m3["Z_align_RMS"],
        "m3_Z_align_signed_max": m3["Z_align_signed_max"],
        "m3_Z_align_signed_min": m3["Z_align_signed_min"],
        "m3_r_eff_prod_mean": m3["r_eff_prod_mean"],
        "m3_r_eff_prod_min": m3["r_eff_prod_min"],
        # M4 summary
        "m4_F_NL": m4["F_NL"],
        "m4_F_NL_null": m4["F_NL_null"],
        "m4_dirichlet_wh": m4["dirichlet_wh"],
        "m4_r_bend": m4["r_bend"],
        "m4_r_bend_ratio": m4["r_bend_ratio"],
        "m4_E_bend": m4["E_bend"],
        "m4_d2_E_bend": m4["d2_E_bend"],
        "m4_Z_rot_energy_max": m4["Z_rot_energy_max"],
        "m4_Z_rot_energy_min": m4["Z_rot_energy_min"],
        "m4_Z_rot_F_max": m4["Z_rot_F_max"],
        "m4_Z_rot_F_min": m4["Z_rot_F_min"],
        "m4_Z_rot_rank_max": m4["Z_rot_rank_max"],
        "m4_Z_rot_joint_max": m4["Z_rot_joint_max"],
        "m4_Z_rot_joint_min": m4["Z_rot_joint_min"],
        "m4_n_probes": m4["n_probes"],
        "m4_n_rot": m4["n_rot"],
        # Classic single-layer HTSR baselines
        "htsr_alpha_csn_mean": htsr["alpha_csn_mean"],
        "htsr_alpha_hill_mean": htsr["alpha_hill_mean"],
        "htsr_erank_mean": htsr["erank_mean"],
        "htsr_PR_ratio_mean": htsr["PR_ratio_mean"],
        "htsr_sv_max_med_ratio_mean": htsr["sv_max_med_ratio_mean"],
        # Structural scores (continuous primary + legacy Table 2 ablation)
        **cs,
        **t2,
    }

    for e in m1["per_layer"]:
        l = e["layer"]
        flat[f"m1_l{l}_kappa2"] = e["kappa2"]
        flat[f"m1_l{l}_PR_ratio"] = e["PR_ratio"]
        flat[f"m1_l{l}_kappa2_wishart_null"] = e["kappa2_wishart_null"]
        flat[f"m1_l{l}_kappa2_bal_mean"] = e["kappa2_bal_mean"]
        flat[f"m1_l{l}_kappa2_bal_std"] = e["kappa2_bal_std"]
        flat[f"m1_l{l}_Z_kappa2"] = e["Z_kappa2"]

    for e in m2["per_layer"]:
        l = e["layer"]
        flat[f"m2_l{l}_K_Gram"] = e["K_Gram"]
        flat[f"m2_l{l}_K_Gram_null"] = e["K_Gram_null"]
        flat[f"m2_l{l}_K_ent"] = e["K_ent"]
        flat[f"m2_l{l}_K_ent_raw_null"] = e["K_ent_raw_null"]
        flat[f"m2_l{l}_K_ent_bal_mean"] = e["K_ent_bal_mean"]
        flat[f"m2_l{l}_K_ent_bal_std"] = e["K_ent_bal_std"]
        flat[f"m2_l{l}_Z_K_ent"] = e["Z_K_ent"]
        flat[f"m2_l{l}_Z_K_Gram"] = e["Z_K_Gram"]

    for e in m3["per_interface"]:
        l = e["interface"]
        flat[f"m3_i{l}_valid"] = e["valid"]
        flat[f"m3_i{l}_Z_align"] = e["Z_align"]
        flat[f"m3_i{l}_T_align"] = e["T_align"]
        flat[f"m3_i{l}_mu_QAP"] = e["mu_QAP"]
        flat[f"m3_i{l}_var_QAP"] = e["var_QAP"]
        flat[f"m3_i{l}_r_eff_prod"] = e["r_eff_prod"]

    for e in m4["per_layer_rot"]:
        l = e["layer"]
        flat[f"m4_l{l}_Z_rot_energy"] = e["Z_rot_energy"]
        flat[f"m4_l{l}_Z_rot_F"] = e["Z_rot_F"]
        flat[f"m4_l{l}_E_bend_rot_mean"] = e["E_bend_rot_mean"]
        flat[f"m4_l{l}_E_bend_rot_std"] = e["E_bend_rot_std"]
        flat[f"m4_l{l}_r_bend_rot_mean"] = e["r_bend_rot_mean"]
        flat[f"m4_l{l}_r_bend_rot_std"] = e["r_bend_rot_std"]
        flat[f"m4_l{l}_r_bend_rot_delta"] = e["r_bend_rot_delta"]
        flat[f"m4_l{l}_Z_rot_rank"] = e["Z_rot_rank"]
        flat[f"m4_l{l}_Z_rot_joint"] = e["Z_rot_joint"]

    for e in htsr["per_layer"]:
        l = e["layer"]
        flat[f"htsr_l{l}_alpha_csn"] = e["alpha_csn"]
        flat[f"htsr_l{l}_alpha_hill"] = e["alpha_hill"]
        flat[f"htsr_l{l}_erank"] = e["erank"]
        flat[f"htsr_l{l}_PR_ratio"] = e["PR_ratio"]
        flat[f"htsr_l{l}_sv_max_med_ratio"] = e["sv_max_med_ratio"]

    return {k: _to_json_scalar(v) for k, v in flat.items()}


def _apply_act_torch(x: torch.Tensor, activation: str, negative_slope: float = 0.01) -> torch.Tensor:
    if activation == "relu":
        return F.relu(x)
    if activation == "leaky_relu":
        return F.leaky_relu(x, negative_slope=negative_slope)
    return _apply_smooth_activation(x, activation)


def _stiefel_out_probes_local(
    k: int, d_out: int, seed: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    if k >= d_out:
        return torch.eye(d_out, device=device, dtype=dtype)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g = torch.randn((d_out, k), generator=gen, dtype=torch.float64, device="cpu")
    q, _ = torch.linalg.qr(g, mode="reduced")
    return (q.T * math.sqrt(float(d_out) / float(k))).to(device=device, dtype=dtype)


def _jac_stats_from_tensor_out(
    y: torch.Tensor,
    z_req: torch.Tensor,
    d_in_flat: int,
    seed: int = 0,
    max_exact_out: int = 32,
    n_out_dirs: int = 16,
    scale_norm_sq: float = 1.0,
) -> Tuple[float, float, Optional[float], float, float]:
    """Return (F_NL, E_bend, dirichlet_wh, r_bend, tr_sigma) for (M, ...) output y."""
    m = int(y.shape[0])
    y_flat = y.reshape(m, -1)
    d_out = int(y_flat.shape[1])
    dev, dt = y.device, y.dtype
    u = _stiefel_out_probes_local(
        d_out if d_out <= max_exact_out else n_out_dirs, d_out, seed=seed, device=dev, dtype=dt
    )
    k_eff = int(u.shape[0])

    # Compute centered gradient covariance Sigma_J = (1/M) sum_k G_{k,c}^T G_{k,c}
    j_bar_sq = 0.0
    sigma_j = torch.zeros((d_in_flat, d_in_flat), device=dev, dtype=torch.float64)
    for k in range(k_eff):
        proj = (y_flat * u[k].unsqueeze(0)).sum()
        gk = torch.autograd.grad(
            proj, z_req, create_graph=False, retain_graph=(k < k_eff - 1)
        )[0].detach().reshape(m, d_in_flat).double()
        g_mean = gk.mean(dim=0, keepdim=True)
        j_bar_sq += float((g_mean * g_mean).sum().item())
        g_c = gk - g_mean
        sigma_j += (g_c.T @ g_c) / float(m)

    with torch.no_grad():
        # Use the EXACT SAME Stiefel-projected output y_proj = y_flat @ U^T for the
        # covariance denominator so F_NL and D_WH remain matched when d_out > K!
        y_det = y_flat.detach().double()
        if k_eff < d_out:
            y_proj = torch.matmul(y_det, u.double().T)
        else:
            y_proj = y_det
        y_c = y_proj - y_proj.mean(dim=0, keepdim=True)
        cov_y_trace = float((y_c * y_c).sum(dim=-1).mean().item())
        tr_sigma = float(torch.diagonal(sigma_j).sum().item())
        f_nl = float(max(0.0, min(1.0, 1.0 - j_bar_sq / cov_y_trace))) if cov_y_trace > 1e-30 else 0.0
        d_wh: Optional[float] = (
            float((j_bar_sq + tr_sigma) / cov_y_trace) if cov_y_trace > 1e-30 else None
        )
        e_bend = float(tr_sigma / max(scale_norm_sq, 1e-30))
        sigma_sym = 0.5 * (sigma_j + sigma_j.T)
        eigvals = torch.linalg.eigvalsh(sigma_sym).clamp_min(0.0).cpu().numpy()
        r_bend = _erank_from_weights(eigvals)
    return f_nl, e_bend, d_wh, float(r_bend), tr_sigma


def _resmlp_canon_forward(
    z: torch.Tensor,
    w_in: torch.Tensor,
    b_in: Optional[torch.Tensor],
    w_out: torch.Tensor,
    b_out: Optional[torch.Tensor],
    blk_params: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], float]],
    final_eps: Optional[float],
    activation: str,
    negative_slope: float,
    rot_block_idx: Optional[int] = None,
    q_rot: Optional[torch.Tensor] = None,
    track_energy: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, List[float], float, List[torch.Tensor]]:
    """Canonicalized Pre-RMSNorm ResMLP forward (ALWAYS starting with h = in_proj(z)!)."""
    h = torch.matmul(z, w_in.T)
    if b_in is not None:
        h = h + b_in
    e0 = float((h.detach().double() ** 2).sum(dim=-1).mean().item()) if track_energy else 0.0
    rhos: List[float] = []
    h_inputs: List[torch.Tensor] = []

    for l_idx, (w1, w2, b1, b2, eps_l) in enumerate(blk_params):
        if track_energy:
            h_inputs.append(h)
        e_in = float((h.detach().double() ** 2).sum(dim=-1).mean().item()) if track_energy else 0.0
        rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps_l)
        hn = h * rms
        pre = torch.matmul(hn, w1.T)
        if b1 is not None:
            pre = pre + b1
        if l_idx == rot_block_idx and q_rot is not None:
            pre = torch.matmul(pre, q_rot.T)
            ah = _apply_act_torch(pre, activation, negative_slope)
            ah = torch.matmul(ah, q_rot)
        else:
            ah = _apply_act_torch(pre, activation, negative_slope)
        dh = torch.matmul(ah, w2.T)
        if b2 is not None:
            dh = dh + b2
        if track_energy:
            e_dh = float((dh.detach().double() ** 2).sum(dim=-1).mean().item())
            rhos.append(float(e_dh / max(e_in, 1e-30)))
        h = h + dh

    e_last = float((h.detach().double() ** 2).sum(dim=-1).mean().item()) if track_energy else 0.0
    stream_ratio = float(e_last / max(e0, 1e-30)) if track_energy else 1.0
    h_fin = h
    if final_eps is not None:
        h_fin = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + final_eps)
    y = torch.matmul(h_fin, w_out.T)
    if b_out is not None:
        y = y + b_out
    return y, h, rhos, stream_ratio, h_inputs


def _get_f_nl_null_resmlp(
    d_in: int,
    d_model: int,
    d_hidden: int,
    d_out: int,
    n_blocks: int,
    activation: str,
    negative_slope: float,
    use_final_norm: bool,
    n_null: int = 16,
    n_probes: int = 128,
    seed: int = 202603,
    device: Union[str, torch.device] = "auto",
) -> Tuple[float, float]:
    """Cached Kaiming-init MC null (mean, std) for SmallResMLP F_NL."""
    key = (
        int(d_in), int(d_model), int(d_hidden), int(d_out), int(n_blocks),
        str(activation).lower(), float(negative_slope), bool(use_final_norm),
        int(n_null), int(n_probes), int(seed),
    )
    cached = _RESMLP_F_NL_NULL_CACHE.get(key)
    if cached is not None:
        return cached
    dev = _resolve_device(device)
    vals: List[float] = []
    for i in range(int(n_null)):
        torch.manual_seed(int(seed) + 97 * i)
        m_tmp = SmallResMLP(
            d_in=d_in, d_model=d_model, d_out=d_out, n_blocks=n_blocks,
            d_hidden=d_hidden, activation=activation, negative_slope=negative_slope,
            bias=False, norm_affine=False, use_final_norm=use_final_norm,
        ).double().to(dev)
        res = compute_m4_module(m_tmp, input_shape=d_in, n_probes=n_probes, seed=seed + 13, device=dev, dtype="float64")
        vals.append(float(res["F_NL"]))
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.05
    _RESMLP_F_NL_NULL_CACHE[key] = (mu, sd)
    return mu, sd


def _eval_ffn_sub_z_rot_joint(
    w1_hat: np.ndarray,
    w2_hat: np.ndarray,
    b1_hat: Optional[np.ndarray],
    b2_hat: Optional[np.ndarray],
    activation: str,
    negative_slope: float,
    n_rot: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    n_probes_sub: int = 128,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Exact O(d_model)-invariant FFN subspace Haar-O(d_ff) Z_rot_joint (§1.3).

    Evaluates ``pre_0 = z_r @ (diag(s) @ U^T)`` where ``W1_hat = U S V^T`` so the
    right-singular basis ``V`` (which rotates by ``Q_res``) never enters at all!
    """
    d_ff = int(w1_hat.shape[0])
    if d_ff < 2 or n_rot < 2:
        return None, None, None
    u_np, s_np, _ = np.linalg.svd(w1_hat, full_matrices=False)
    # Deterministic O(d_model)-invariant column sign fix on U (largest-magnitude entry >= 0)
    for col in range(u_np.shape[1]):
        piv = int(np.argmax(np.abs(u_np[:, col])))
        if u_np[piv, col] < 0.0:
            u_np[:, col] = -u_np[:, col]
    r_sub = int(s_np.size)
    if r_sub < 1 or float(np.sum(s_np)) <= 1e-30:
        return None, None, None

    # Gram W2^T W2 is strictly invariant under O(d_model)!
    u_t = torch.tensor(u_np, device=device, dtype=dtype)
    s_t = torch.tensor(s_np, device=device, dtype=dtype)
    w2_t = torch.tensor(w2_hat, device=device, dtype=dtype)
    b1_t = None if b1_hat is None else torch.tensor(b1_hat, device=device, dtype=dtype)
    z_r = _get_antithetic_probes(r_sub, n_probes_sub, seed + 53, device=device, dtype=dtype)
    proj_u = u_t * s_t.unsqueeze(0)  # (d_ff, r_sub)
    pre_0 = torch.matmul(z_r, proj_u.T)  # (M, d_ff)
    if b1_t is not None:
        pre_0 = pre_0 + b1_t.unsqueeze(0)

    w2_gram = torch.matmul(w2_t.T, w2_t).double()  # (d_ff, d_ff)
    m_eff = int(z_r.shape[0])

    def _stats_for_q(q_mat: Optional[torch.Tensor]) -> Tuple[float, float]:
        if activation in HOMOGENEOUS_ACTIVATIONS:
            with torch.no_grad():
                pre = pre_0 if q_mat is None else torch.matmul(pre_0, q_mat.T)
                if activation == "relu":
                    mask = (pre > 0.0).to(dtype)
                else:
                    mask = torch.where(pre > 0.0, torch.ones_like(pre), torch.full_like(pre, negative_slope))
                # J_m = W2 @ Q^T @ diag(mask_m) @ Q @ proj_u -> J_m^T J_m is exact O(d_model)-invariant!
                w_eff_t = w2_t if q_mat is None else torch.matmul(w2_t, q_mat)
                qp = proj_u if q_mat is None else torch.matmul(q_mat, proj_u)  # (d_ff, r_sub)
                # Compute (M, r_sub, d_out) via mask * qp^T -> J_m = (w_eff_t @ diag(mask_m) @ qp)
                # Better: compute Gram M_k = (mask_m * qp_col)^T (w_eff_t^T w_eff_t) (mask_m * qp_col)!
                # E_bend = mean_m Tr(J_m^T J_m), Sigma_J = mean_m (J_m - J_bar)^T (J_m - J_bar)
                # Form exact J_m of shape (M, d_model, r_sub) directly using factored W2_eff = V_2 S_2!
                w_e = w_eff_t.double()
                mq = (mask.unsqueeze(-1) * qp.unsqueeze(0)).double()  # (M, d_ff, r_sub)
                j_all = torch.einsum("od,mdr->mor", w_e, mq)
        else:
            z_req = z_r.clone().detach().requires_grad_(True)
            pre = torch.matmul(z_req, proj_u.T)
            if b1_t is not None:
                pre = pre + b1_t.unsqueeze(0)
            if q_mat is not None:
                pre = torch.matmul(pre, q_mat.T)
            ah = _apply_smooth_activation(pre, activation)
            if q_mat is not None:
                ah = torch.matmul(ah, q_mat)
            y = torch.matmul(ah, w2_t.T)
            grads = []
            for o in range(y.shape[1]):
                go = torch.autograd.grad(y[:, o].sum(), z_req, retain_graph=(o < y.shape[1] - 1))[0]
                grads.append(go.detach().double())
            j_all = torch.stack(grads, dim=1)  # (M, d_model, r_sub)

        with torch.no_grad():
            j_bar = j_all.mean(dim=0, keepdim=True)
            j_c = j_all - j_bar
            sigma_j = torch.einsum("moi,moj->ij", j_c, j_c) / float(m_eff)
            tr_sig = float(torch.diagonal(sigma_j).sum().item())
            eigs = torch.linalg.eigvalsh(0.5 * (sigma_j + sigma_j.T)).clamp_min(0.0).cpu().numpy()
            return tr_sig, _erank_from_weights(eigs)

    _ = w2_gram  # retained conceptual reference; exact w_e Gram used via j_all
    e0, r0 = _stats_for_q(None)
    q_batch = _sample_haar_orthogonal_torch(n_rot, d_ff, device=device, dtype=dtype, seed=seed + 193)
    e_q, r_q = [], []
    for idx in range(int(n_rot)):
        ei, ri = _stats_for_q(q_batch[idx])
        e_q.append(ei)
        r_q.append(ri)

    e_mu = float(np.mean(e_q))
    e_sd = float(np.std(e_q, ddof=1)) if n_rot > 1 else 0.0
    r_mu = float(np.mean(r_q))
    r_sd = float(np.std(r_q, ddof=1)) if n_rot > 1 else 0.0
    z_e = float((e0 - e_mu) / e_sd) if e_sd > 1e-15 else 0.0
    z_r_val = float(abs(r0 - r_mu) / r_sd) if r_sd > 1e-4 else 0.0
    z_j = float(math.sqrt(0.5 * (max(0.0, z_e) ** 2 + z_r_val * z_r_val)))
    return z_e, z_r_val, z_j


def _get_f_nl_null_transformer(
    arch_kind: str,
    d_probe: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
    d_out: int,
    seq_len: int,
    activation: str,
    negative_slope: float,
    causal: bool,
    pool: str,
    use_pos_embed: bool,
    use_final_norm: bool,
    n_null: int = 12,
    n_probes: int = 64,
    seed: int = 202604,
    device: Union[str, torch.device] = "auto",
) -> Tuple[float, float]:
    """Cached Kaiming-init MC null (mean, std) for Transformer anchored F_NL."""
    key = (
        str(arch_kind), int(d_probe), int(d_model), int(n_heads), int(n_layers),
        int(d_ff), int(d_out), int(seq_len), str(activation).lower(),
        float(negative_slope), bool(causal), str(pool), bool(use_pos_embed),
        bool(use_final_norm), int(n_null), int(n_probes), int(seed),
    )
    cached = _TRF_F_NL_NULL_CACHE.get(key)
    if cached is not None:
        return cached
    dev = _resolve_device(device)
    z_std = _get_antithetic_probes((seq_len, d_probe), n_probes, seed + 19, device=dev, dtype=torch.float64)
    null_pool = "last" if str(pool) == "cls" else str(pool)
    vals: List[float] = []
    for i in range(int(n_null)):
        torch.manual_seed(int(seed) + 131 * i)
        if arch_kind == "continuous":
            m_tmp = SmallTransformer(
                vocab_size=max(2, d_probe), d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                d_ff=d_ff, d_out=d_out, max_seq_len=max(seq_len, 1), activation=activation,
                negative_slope=negative_slope, bias=False, norm_affine=False, causal=causal,
                pool=null_pool, use_pos_embed=use_pos_embed, use_final_norm=use_final_norm,
            ).double().to(dev)
            w_proj = torch.randn((d_model, d_probe), device=dev, dtype=torch.float64) / math.sqrt(float(d_probe))
        else:
            m_tmp = SmallTransformer(
                vocab_size=d_probe, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                d_ff=d_ff, d_out=d_out, max_seq_len=max(seq_len, 1), activation=activation,
                negative_slope=negative_slope, bias=False, norm_affine=False, causal=causal,
                pool=null_pool, use_pos_embed=use_pos_embed, use_final_norm=use_final_norm,
            ).double().to(dev)
            w_proj = m_tmp.token_embed.weight.detach().T / math.sqrt(float(d_probe))
        m_tmp.eval()
        z_req = z_std.clone().detach().requires_grad_(True)
        h0 = torch.matmul(z_req, w_proj.T)
        if m_tmp.pos_embed is not None:
            pos = torch.arange(seq_len, device=dev)
            h0 = h0 + m_tmp.pos_embed(pos).unsqueeze(0)
        y = m_tmp.forward_embeddings(h0, add_pos_embed=False)
        f_nl, _, _, _, _ = _jac_stats_from_tensor_out(
            y, z_req, seq_len * d_probe, seed=seed + i, max_exact_out=16, n_out_dirs=8, scale_norm_sq=1.0
        )
        vals.append(float(f_nl))
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.05
    _TRF_F_NL_NULL_CACHE[key] = (mu, sd)
    return mu, sd


def diagnose_resmlp(
    model: SmallResMLP,
    n_probes: int = 2048,
    n_rot: int = 12,
    seed: int = 0,
    n_null_samples: int = 400,
    compute_m4: bool = True,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
    use_null_cache: bool = True,
) -> Dict[str, Any]:
    """Run closed, fail-closed, O(d_model)-invariant diagnostics on ``SmallResMLP``.

    Invariance partition (after absorbing RMSNorm gains into downstream weights):
      - **Full O(d_model) x within-block (P_l, D_l, gamma_l) invariant:**
        ``m1_*``, ``m3_block_Z_align_*``, ``m3_res_Z_comp_*``, ``m3_dag_Z_comp_*``,
        ``res_blk_gain_*``, ``m2_R_trap_orth``, ``m4_F_NL``, ``m4_dirichlet_wh``,
        ``m4_r_bend``, ``m4_E_bend`` (with ``use_final_norm=True, eps<=1e-9``),
        ``res_rho_*``, ``res_stream_energy_ratio``, ``res_jac_*``, and closed
        **``S_struct`` / ``S_struct_res``**.
      - **Coordinate-basis S_{d_model} invariant (NOT O(d_model)):**
        ``m2_K_ent_*``, ``m3_res_*_Z_align``.

    Note: ``res_jac_*`` uses exact ``d_model`` output directions for ``d_model <= 128``
    and Stiefel-16 sketching for ``d_model > 128``. Deterministic pillars
    (``m3_dag_Z_comp_*``, ``m2_R_trap_orth``, ``m4_F_NL``,
    ``m4_dirichlet_wh``, ``m4_E_bend``, ``m4_r_bend``, ``res_rho_*``,
    ``res_stream_energy_ratio``, ``res_jac_*``) are exact to ``< 1e-12`` under the
    full group including hidden permutations ``P_l``; finite-``n_rot`` Monte Carlo
    ``m4_Z_rot_joint_*`` / ``cs_p_rot`` / ``S_struct`` is exact to ``< 1e-12`` under
    ``O(d_model) x D_l x gamma_l`` and invariant in distribution under ``P_l``.
    Fail-closed: returns ``S_struct = None`` when ``compute_m4=False`` or ``n_rot == 0``.
    """
    raw = extract_resmlp_blocks(model)
    canon = canonical_balance_resmlp(raw)
    act = str(raw["activation"]).lower()
    neg_slope = float(raw.get("negative_slope", 0.01))
    n_blocks = int(raw["n_blocks"])
    d_in = int(raw["d_in"])
    d_model = int(raw["d_model"])
    d_hidden = int(raw["d_hidden"])
    d_out = int(raw["d_out"])

    k2_vals, pr_vals, ke_vals, kg_vals, hill_vals, csn_vals, erank_vals = [], [], [], [], [], [], []
    z_block_valid, z_res_valid = [], []
    blk_gains: List[float] = []
    fro_in = float(np.linalg.norm(canon["W_in"], ord="fro"))
    mu_kg_dm = k_gram_null(d_model) if d_model >= 2 else None
    r_trap_orth_vals: List[float] = []

    flat: Dict[str, Any] = {
        "architecture": "resmlp",
        "n_blocks": n_blocks,
        "d_in": d_in,
        "d_model": d_model,
        "d_hidden": d_hidden,
        "d_out": d_out,
        "activation": act,
        "canon_n_dead": int(canon["n_dead"]),
    }

    q_blk_map: List[Optional[float]] = []
    for idx, blk in enumerate(canon["blocks"]):
        b = idx + 1
        blk_gains.append(float((float(blk["fro1"]) * float(blk["fro2"])) / max(fro_in, 1e-30)))
        for tag, w in (("w1", blk["W1_hat"]), ("w2", blk["W2_hat"])):
            m1_b = compute_matrix_m1(w)
            m2_b = compute_matrix_m2(w)
            ht_b = compute_matrix_htsr_baselines(w)
            if m1_b["kappa2"] is not None and m1_b["d"] >= 2:
                k2_vals.append(m1_b["kappa2"])
                pr_vals.append(m1_b["PR_ratio"])
            if m2_b["K_ent"] is not None:
                ke_vals.append(m2_b["K_ent"])
            if m2_b["K_Gram"] is not None:
                kg_vals.append(m2_b["K_Gram"])
            if ht_b["alpha_hill"] is not None:
                hill_vals.append(ht_b["alpha_hill"])
            if ht_b["alpha_csn"] is not None:
                csn_vals.append(ht_b["alpha_csn"])
            erank_vals.append(ht_b["erank"])

            flat[f"m1_b{b}_{tag}_kappa2"] = m1_b["kappa2"]
            flat[f"m1_b{b}_{tag}_PR_ratio"] = m1_b["PR_ratio"]
            flat[f"m2_b{b}_{tag}_K_ent"] = m2_b["K_ent"]
            flat[f"m2_b{b}_{tag}_K_Gram"] = m2_b["K_Gram"]
            flat[f"htsr_b{b}_{tag}_alpha_hill"] = ht_b["alpha_hill"]
            flat[f"htsr_b{b}_{tag}_erank"] = ht_b["erank"]

        # O(d_model)-invariant row/col frame kurtosis in residual space (§1.3)
        if mu_kg_dm is not None and mu_kg_dm > 1e-12:
            kg_w1 = compute_matrix_m2(blk["W1_hat"])["K_Gram"]
            kg_w2t = compute_matrix_m2(blk["W2_hat"].T)["K_Gram"]
            if kg_w1 is not None:
                r_trap_orth_vals.append(float(kg_w1 / mu_kg_dm))
            if kg_w2t is not None:
                r_trap_orth_vals.append(float(kg_w2t / mu_kg_dm))

        q_blk = _compute_interface_qap(blk["W1_hat"], blk["W2_hat"], f"b{b}")
        flat[f"m3_b{b}_valid"] = q_blk["valid"]
        flat[f"m3_b{b}_Z_align"] = q_blk["Z_align"]
        flat[f"m3_b{b}_r_eff_prod"] = q_blk["r_eff_prod"]
        if q_blk["valid"] and q_blk["Z_align"] is not None:
            z_block_valid.append(float(q_blk["Z_align"]))
            q_blk_map.append(abs(float(q_blk["Z_align"])))
        else:
            q_blk_map.append(None)

    # All-pairs Residual-DAG Pathway Composition (§1.3)
    dag_sources: List[np.ndarray] = [canon["W_in_hat"]] + [blk["W2_hat"] for blk in canon["blocks"]]
    dag_sinks: List[np.ndarray] = [blk["W1_hat"] for blk in canon["blocks"]] + [canon["W_out_hat"]]
    z_dag_blks: List[float] = []
    for l_idx in range(n_blocks):
        w1_l = canon["blocks"][l_idx]["W1_hat"]
        w2_l = canon["blocks"][l_idx]["W2_hat"]
        up_vals = []
        for j in range(l_idx + 1):
            c_up = compute_composition_alignment(w1_l, dag_sources[j])
            if c_up["valid"] and c_up["Z_comp"] is not None:
                up_vals.append(abs(float(c_up["Z_comp"])))
        dn_vals = []
        for k in range(l_idx + 1, n_blocks + 1):
            c_dn = compute_composition_alignment(dag_sinks[k], w2_l)
            if c_dn["valid"] and c_dn["Z_comp"] is not None:
                dn_vals.append(abs(float(c_dn["Z_comp"])))
        z_up = max(up_vals) if up_vals else 0.0
        z_dn = max(dn_vals) if dn_vals else 0.0
        z_qap_l = q_blk_map[l_idx] if q_blk_map[l_idx] is not None else 0.0
        z_dag_blks.append(max(math.sqrt(z_up * z_dn), z_qap_l))

    dag_rms = float(math.sqrt(sum(v * v for v in z_dag_blks) / len(z_dag_blks))) if z_dag_blks else None
    dag_min = float(min(z_dag_blks)) if z_dag_blks else None
    r_trap_orth = float(max(r_trap_orth_vals)) if r_trap_orth_vals else None

    # Adjacent residual-stream QAP & Schur-Lemma Z_comp (preserving v0.1.1 keys!)
    res_pairs: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if n_blocks >= 1:
        res_pairs.append(("in_to_b1", canon["W_in_hat"], canon["blocks"][0]["W1_hat"]))
        for idx in range(n_blocks - 1):
            res_pairs.append(
                (f"b{idx + 1}_to_b{idx + 2}", canon["blocks"][idx]["W2_hat"], canon["blocks"][idx + 1]["W1_hat"])
            )
        res_pairs.append((f"b{n_blocks}_to_out", canon["blocks"][-1]["W2_hat"], canon["W_out_hat"]))

    z_res_comp_valid: List[float] = []
    for name, b_mat, a_mat in res_pairs:
        q_res = _compute_interface_qap(b_mat, a_mat, name)
        flat[f"m3_res_{name}_valid"] = q_res["valid"]
        flat[f"m3_res_{name}_Z_align"] = q_res["Z_align"]
        flat[f"m3_res_{name}_r_eff_prod"] = q_res["r_eff_prod"]
        if q_res["valid"] and q_res["Z_align"] is not None:
            z_res_valid.append(float(q_res["Z_align"]))
        c_res = compute_composition_alignment(a_mat, b_mat)
        flat[f"m3_res_{name}_T_comp"] = c_res["T_comp"]
        flat[f"m3_res_{name}_Z_comp"] = c_res["Z_comp"]
        if c_res["valid"] and c_res["Z_comp"] is not None:
            z_res_comp_valid.append(float(c_res["Z_comp"]))

    all_z = z_block_valid + z_res_valid
    flat.update(
        {
            "m1_kappa2_mean": float(np.mean(k2_vals)) if k2_vals else None,
            "m1_kappa2_max": float(np.max(k2_vals)) if k2_vals else None,
            "m1_PR_ratio_mean": float(np.mean(pr_vals)) if pr_vals else None,
            "m1_PR_ratio_min": float(np.min(pr_vals)) if pr_vals else None,
            "m2_K_ent_max": float(np.max(ke_vals)) if ke_vals else None,
            "m2_K_ent_mean": float(np.mean(ke_vals)) if ke_vals else None,
            "m2_K_Gram_mean": float(np.mean(kg_vals)) if kg_vals else None,
            "m2_K_Gram_max": float(np.max(kg_vals)) if kg_vals else None,
            "m2_R_trap_orth": r_trap_orth,
            "m3_n_valid_interfaces": len(all_z),
            "m3_Z_align_max": float(max(abs(z) for z in all_z)) if all_z else None,
            "m3_Z_align_min": float(min(abs(z) for z in all_z)) if all_z else None,
            "m3_Z_align_RMS": float(math.sqrt(sum(z * z for z in all_z) / len(all_z))) if all_z else None,
            "m3_block_Z_align_max": float(max(abs(z) for z in z_block_valid)) if z_block_valid else None,
            "m3_block_Z_align_min": float(min(abs(z) for z in z_block_valid)) if z_block_valid else None,
            "m3_res_Z_align_max": float(max(abs(z) for z in z_res_valid)) if z_res_valid else None,
            "m3_res_Z_align_min": float(min(abs(z) for z in z_res_valid)) if z_res_valid else None,
            "m3_res_Z_comp_max": float(max(abs(z) for z in z_res_comp_valid)) if z_res_comp_valid else None,
            "m3_res_Z_comp_min": float(min(abs(z) for z in z_res_comp_valid)) if z_res_comp_valid else None,
            "m3_Z_comp_max": float(max(abs(z) for z in z_res_comp_valid)) if z_res_comp_valid else None,
            "m3_Z_comp_min": float(min(abs(z) for z in z_res_comp_valid)) if z_res_comp_valid else None,
            "m3_dag_Z_comp_rms": dag_rms,
            "m3_dag_Z_comp_min": dag_min,
            "res_blk_gain_mean": float(np.mean(blk_gains)) if blk_gains else None,
            "res_blk_gain_max": float(np.max(blk_gains)) if blk_gains else None,
            "htsr_alpha_hill_mean": float(np.mean(hill_vals)) if hill_vals else None,
            "htsr_alpha_csn_mean": float(np.mean(csn_vals)) if csn_vals else None,
            "htsr_erank_mean": float(np.mean(erank_vals)) if erank_vals else None,
        }
    )

    p_align: Optional[float] = float(ndtr(dag_rms - 2.0)) if dag_rms is not None else None
    p_trap: Optional[float] = float(ndtr(8.0 - 2.0 * r_trap_orth)) if r_trap_orth is not None else None
    p_rot: Optional[float] = None
    p_fold: Optional[float] = None
    p_rank: Optional[float] = None
    z_rot_joint_vals: List[float] = []
    missing: List[str] = []
    if p_align is None:
        missing.append("p_align")
    if p_trap is None:
        missing.append("p_trap")

    if compute_m4:
        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)
        in_sq = float(np.sum(canon["W_in"] * canon["W_in"]))
        out_sq = float(np.sum(canon["W_out"] * canon["W_out"]))
        all_eps_tiny = all(blk.norm.eps <= 1e-9 for blk in model.blocks) and (
            model.final_norm is None or model.final_norm.eps <= 1e-9
        )
        if model.final_norm is not None and all_eps_tiny:
            sp_sq = max(out_sq, 1e-30)
        else:
            sp_sq = max(in_sq, 1e-30) * max(out_sq, 1e-30)
            for blk in canon["blocks"]:
                f1, f2 = float(blk["fro1"]), float(blk["fro2"])
                if f1 > 0.0 and f2 > 0.0:
                    sp_sq *= (f1 * f1) * (f2 * f2)

        w_in_t = torch.tensor(canon["W_in"], device=dev, dtype=dt)
        b_in_t = None if canon.get("b_in") is None else torch.tensor(canon["b_in"], device=dev, dtype=dt)
        w_out_t = torch.tensor(canon["W_out"], device=dev, dtype=dt)
        b_out_t = None if canon.get("b_out") is None else torch.tensor(canon["b_out"], device=dev, dtype=dt)
        blk_params = [
            (
                torch.tensor(canon["blocks"][i]["W1_bal"], device=dev, dtype=dt),
                torch.tensor(canon["blocks"][i]["W2_bal"], device=dev, dtype=dt),
                None if canon["blocks"][i]["b1_bal"] is None else torch.tensor(canon["blocks"][i]["b1_bal"], device=dev, dtype=dt),
                None if canon["blocks"][i]["b2_bal"] is None else torch.tensor(canon["blocks"][i]["b2_bal"], device=dev, dtype=dt),
                float(model.blocks[i].norm.eps),
            )
            for i in range(n_blocks)
        ]
        final_eps = None if model.final_norm is None else float(model.final_norm.eps)

        z_all = _get_antithetic_probes(d_in, max(8, int(n_probes)), seed, device=dev, dtype=dt)
        z_req = z_all.clone().detach().requires_grad_(True)
        y_base, h_last, rhos, stream_ratio, h_inputs = _resmlp_canon_forward(
            z_req, w_in_t, b_in_t, w_out_t, b_out_t, blk_params, final_eps, act, neg_slope, track_energy=True
        )
        f_nl, e_bend, dirichlet_wh, r_bend, _ = _jac_stats_from_tensor_out(
            y_base, z_req, d_in, seed=seed, max_exact_out=32, n_out_dirs=16, scale_norm_sq=sp_sq
        )

        # Residual Jacobian amplification (exact for d_model<=128, Stiefel-16 for wider)
        m_jac = min(int(z_all.shape[0]), 256)
        z_j = z_all[:m_jac].clone().detach().requires_grad_(True)
        _, h_last_j, _, _, h_in_j = _resmlp_canon_forward(
            z_j, w_in_t, b_in_t, w_out_t, b_out_t, blk_params, final_eps, act, neg_slope, track_energy=True
        )
        u_dm = _stiefel_out_probes_local(d_model if d_model <= 128 else 16, d_model, seed=seed + 41, device=dev, dtype=dt)
        stream_jac_sq = 0.0
        for k in range(int(u_dm.shape[0])):
            gj = torch.autograd.grad(
                (h_last_j * u_dm[k].unsqueeze(0)).sum(), z_j, retain_graph=(k < int(u_dm.shape[0]) - 1)
            )[0].detach().double()
            stream_jac_sq += float((gj * gj).sum().item()) / float(m_jac)
        res_jac_stream_amp = float(stream_jac_sq / max(in_sq, 1e-30))

        blk_jac_vals: List[float] = []
        for l_idx, (w1_b, w2_b, b1_b, b2_b, eps_l) in enumerate(blk_params):
            h_prev = h_in_j[l_idx].detach().clone().requires_grad_(True)
            hn = h_prev * torch.rsqrt(h_prev.pow(2).mean(dim=-1, keepdim=True) + eps_l)
            pre_b = torch.matmul(hn, w1_b.T)
            if b1_b is not None:
                pre_b = pre_b + b1_b
            dh_b = torch.matmul(_apply_act_torch(pre_b, act, neg_slope), w2_b.T)
            if b2_b is not None:
                dh_b = dh_b + b2_b
            b_sq = 0.0
            for k in range(int(u_dm.shape[0])):
                gb = torch.autograd.grad(
                    (dh_b * u_dm[k].unsqueeze(0)).sum(), h_prev, retain_graph=(k < int(u_dm.shape[0]) - 1)
                )[0].detach().double()
                b_sq += float((gb * gb).sum().item()) / float(m_jac)
            blk_jac_vals.append(float(b_sq / max(float(d_model), 1.0)))

        # Cached architecture-matched ResMLP F_NL null (§1.3)
        f_nl_null, f_nl_std = _get_f_nl_null_resmlp(
            d_in=d_in, d_model=d_model, d_hidden=d_hidden, d_out=d_out, n_blocks=n_blocks,
            activation=act, negative_slope=neg_slope, use_final_norm=(model.final_norm is not None),
            device=dev,
        )
        p_fold = float(ndtr((f_nl - f_nl_null) / max(f_nl_std, 0.05) - 2.0))
        p_rank = float(max(0.0, 1.0 - 1.0 / max(r_bend, 1.0)))

        flat.update(
            {
                "m4_F_NL": f_nl,
                "m4_F_NL_null": f_nl_null,
                "m4_F_NL_std_null": f_nl_std,
                "m4_dirichlet_wh": dirichlet_wh,
                "m4_r_bend": r_bend,
                "m4_r_bend_ratio": float(r_bend / max(float(d_in), 1.0)),
                "m4_E_bend": e_bend,
                "m4_d2_E_bend": float((d_in * d_in) * e_bend),
                "res_rho_mean": float(np.mean(rhos)) if rhos else None,
                "res_rho_max": float(np.max(rhos)) if rhos else None,
                "res_rho_sum": float(np.sum(rhos)) if rhos else None,
                "res_stream_energy_ratio": stream_ratio,
                "res_jac_stream_amp": res_jac_stream_amp,
                "res_jac_blk_mean": float(np.mean(blk_jac_vals)) if blk_jac_vals else None,
            }
        )

        # Per-block hidden Haar-O(d_hidden) Z_rot_joint (with fixed h = in_proj(z)!)
        if n_rot > 0:
            m_rot = min(int(z_all.shape[0]), 128)
            z_r0 = z_all[:m_rot].clone().detach().requires_grad_(True)
            y_r0, _, _, _, _ = _resmlp_canon_forward(
                z_r0, w_in_t, b_in_t, w_out_t, b_out_t, blk_params, final_eps, act, neg_slope
            )
            _, e0_r, _, r0_r, _ = _jac_stats_from_tensor_out(
                y_r0, z_r0, d_in, seed=seed, max_exact_out=32, n_out_dirs=16, scale_norm_sq=sp_sq
            )
            for l_idx in range(n_blocks):
                q_batch = _sample_haar_orthogonal_torch(
                    int(n_rot), d_hidden, device=dev, dtype=dt, seed=int(seed) + 10007 * (l_idx + 1)
                )
                e_qs, r_qs = [], []
                for ri in range(int(n_rot)):
                    z_rq = z_all[:m_rot].clone().detach().requires_grad_(True)
                    y_rq, _, _, _, _ = _resmlp_canon_forward(
                        z_rq, w_in_t, b_in_t, w_out_t, b_out_t, blk_params, final_eps, act, neg_slope,
                        rot_block_idx=l_idx, q_rot=q_batch[ri],
                    )
                    _, eq_i, _, rq_i, _ = _jac_stats_from_tensor_out(
                        y_rq, z_rq, d_in, seed=seed, max_exact_out=32, n_out_dirs=16, scale_norm_sq=sp_sq
                    )
                    e_qs.append(eq_i)
                    r_qs.append(rq_i)
                e_mu, e_sd = float(np.mean(e_qs)), float(np.std(e_qs, ddof=1)) if n_rot > 1 else 0.0
                r_mu, r_sd = float(np.mean(r_qs)), float(np.std(r_qs, ddof=1)) if n_rot > 1 else 0.0
                z_e = float((e0_r - e_mu) / e_sd) if e_sd > 1e-15 else 0.0
                z_rk = float(abs(r0_r - r_mu) / r_sd) if r_sd > 1e-4 else 0.0
                z_j = float(math.sqrt(0.5 * (max(0.0, z_e) ** 2 + z_rk * z_rk)))
                z_rot_joint_vals.append(z_j)
                flat[f"m4_b{l_idx + 1}_Z_rot_joint"] = z_j
            p_rot = float(ndtr(max(z_rot_joint_vals) - 2.0))
        else:
            missing.append("p_rot")
    else:
        missing.extend(["p_rot", "p_fold", "p_rank"])

    flat["m4_Z_rot_joint_max"] = float(max(z_rot_joint_vals)) if z_rot_joint_vals else None
    flat["m4_Z_rot_joint_min"] = float(min(z_rot_joint_vals)) if z_rot_joint_vals else None

    if missing:
        s_struct: Optional[float] = None
        status = f"incomplete_missing_pillars:{','.join(missing)}"
    else:
        assert p_align is not None and p_rot is not None and p_fold is not None and p_rank is not None and p_trap is not None
        s_struct = float(p_align * p_rot * p_fold * p_rank * p_trap)
        status = "complete"

    flat.update(
        {
            "S_struct": s_struct,
            "S_struct_res": s_struct,
            "continuous_structural_score": s_struct,
            "S_struct_status": status,
            "cs_p_align": p_align,
            "cs_p_rot": p_rot,
            "cs_p_fold": p_fold,
            "cs_p_rank": p_rank,
            "cs_p_trap": p_trap,
            "cs_R_trap_orth": r_trap_orth,
        }
    )
    return {k: _to_json_scalar(v) for k, v in flat.items()}


def diagnose_transformer(
    model: Union[SmallTransformer, SmallViT],
    seq_len: int = 3,
    n_probes: int = 256,
    n_rot: int = 10,
    seed: int = 0,
    compute_m4: bool = True,
    w_in_np: Optional[ArrayLike] = None,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
) -> Dict[str, Any]:
    """Run closed, fail-closed, GL(d_h) x S_H x O(d_model)-invariant diagnostics.

    Supports ``SmallTransformer``, ``SmallCharGPT``, and ``SmallViT``.
    Uses **exact input-anchored probes** (``z_std @ proj_scaled.T + pos_embed``),
    per-head weakest-link metrics (``attn_qk_E_min``, ``attn_vo_E_min``,
    ``attn_qk_s4_min``, ``attn_vo_s4_min``, ``attn_head_sharp_min``,
    ``attn_head_out_energy_min``, 3-op Schur-Lemma head-internal composition),
    residual chaos / Wiener-Hermite roughness (``m4_dirichlet_wh``,
    ``res_rho_tot_sum``, ``res_stream_energy_ratio``), and closed ``S_struct``
    (alias ``S_struct_trf``, fail-closed ``None`` if ``compute_m4=False`` or ``n_rot==0``).

    Note: ``attn_vo_E_min`` and ``attn_vo_s4_min`` are ``O(d_model) x GL(d_h) x S_H``
    invariant at fixed residual scale ``c = 1`` (while ``attn_vo_fro_rel_min`` and
    ``m4_E_bend`` with ``use_final_norm=True, eps<=1e-9`` are also global-``c``
    invariant). Deterministic pillars (``m3_Z_comp_rms``, ``m2_R_trap_orth``,
    ``m4_F_NL``, ``m4_dirichlet_wh``, ``m4_E_bend``, ``m4_r_bend``, ``attn_rho_*``,
    ``ffn_rho_*``, ``attn_qk/vo_*``, ``attn_head_*``) are exact to ``< 1e-12`` under
    the full group including FFN hidden permutations ``P_l``; finite-``n_rot`` MC
    ``m4_Z_rot_joint_*`` / ``cs_p_rot`` / ``S_struct`` is exact under
    ``O(d_model) x GL(d_h) x S_H x D_l x gamma_l`` (via canonicalized balanced FFN
    weights for homogeneous activations) and invariant in distribution under ``P_l``.
    Exposes both ``m4_Z_rot_joint_max`` (spec §1.3 ``p_rot``) and weakest-link
    ``m4_Z_rot_joint_min`` for single-layer ``FFN_Q`` breaks.
    """
    raw = extract_transformer_blocks(model)
    canon = canonical_balance_transformer(raw)
    n_layers = int(canon["n_layers"])
    n_heads = int(canon["n_heads"])
    d_model = int(canon["d_model"])
    d_ff = int(canon["d_ff"])
    d_out = int(canon["d_out"])
    act = str(canon["activation"]).lower()
    neg_slope = float(raw.get("negative_slope", 0.01))
    is_vit = isinstance(model, SmallViT)

    # Determine input projection matrix A_in for anchored probes & 3-op head composition (§1.1A)
    if w_in_np is not None:
        proj_scaled = _to_numpy_f64(w_in_np)
        a_in = proj_scaled
        arch_kind = "continuous"
    elif is_vit:
        proj_scaled = canon["token_embed"].T  # (d_model, patch_dim)
        a_in = proj_scaled
        arch_kind = "continuous"
    else:
        e_mat = canon["token_embed"]  # (V, d_model)
        v_sz = int(e_mat.shape[0])
        proj_scaled = e_mat.T / math.sqrt(float(max(v_sz, 1)))
        a_in = e_mat.T
        arch_kind = "discrete"

    d_probe = int(proj_scaled.shape[1])
    sigma_in = float(np.linalg.norm(a_in, ord="fro") / math.sqrt(max(float(d_model * d_probe), 1.0)))

    qk_k2, vo_k2, qk_pr, vo_pr, qk_ke, vo_ke, qk_kg, vo_kg = [], [], [], [], [], [], [], []
    qk_erank, vo_erank, qk_hill, vo_hill, qk_z_align, vo_z_align = [], [], [], [], [], []
    qk_fro, vo_fro, qk_fro_rel, vo_fro_rel = [], [], [], []
    qk_e_list, vo_e_list, qk_s4_list, vo_s4_list, qk_rms_list, vo_rms_list = [], [], [], [], [], []
    qk_in_zc_list, vo_path_zc_list = [], []
    z_comp_all, z_comp_vo_ffn, z_comp_k, z_comp_v, z_comp_rms_pool = [], [], [], [], []
    ffn_k2, ffn_pr, ffn_ke, ffn_kg, ffn_z_align = [], [], [], [], []
    all_k2, all_ke, all_kg, all_z_align = [], [], [], []
    vo_gains, ffn_gains = [], []
    mu_kg_dm = k_gram_null(d_model) if d_model >= 2 else None
    r_trap_orth_vals: List[float] = []

    flat: Dict[str, Any] = {
        "architecture": "transformer",
        "vocab_size": int(canon["vocab_size"]),
        "d_model": d_model,
        "n_heads": n_heads,
        "d_head": int(canon["d_head"]),
        "n_layers": n_layers,
        "d_ff": d_ff,
        "d_out": d_out,
        "activation": act,
    }

    for l_idx, blk in enumerate(canon["blocks"]):
        l_num = l_idx + 1
        ffn = blk["ffn"]
        layer_qk_k2, layer_vo_k2, layer_qk_za, layer_vo_za = [], [], [], []
        layer_qk_fro = [float(h["fro_QK"]) for h in blk["heads"]]
        layer_vo_fro = [float(h["fro_VO"]) for h in blk["heads"]]
        mean_qk_fro = float(np.mean(layer_qk_fro)) if layer_qk_fro else 0.0
        mean_vo_fro = float(np.mean(layer_vo_fro)) if layer_vo_fro else 0.0
        vo_gains.append(
            float(math.sqrt(sum(f * f for f in layer_vo_fro)) / max(sigma_in * math.sqrt(float(d_model)), 1e-30))
        )
        ffn_gains.append(
            float((float(ffn["fro1"]) * float(ffn["fro2"])) / max(sigma_in * math.sqrt(float(d_model)), 1e-30))
        )

        for h_info in blk["heads"]:
            m_qk = h_info["M_QK_hat"]
            m_vo = h_info["M_VO_hat"]
            f_qk = float(h_info["fro_QK"])
            f_vo = float(h_info["fro_VO"])
            qk_fro.append(f_qk)
            vo_fro.append(f_vo)
            qk_fro_rel.append(float(f_qk / max(mean_qk_fro, 1e-30)))
            vo_fro_rel.append(float(f_vo / max(mean_vo_fro, 1e-30)))

            for tag, sv, mat, fro_h, k2_dst, pr_dst, ke_dst, kg_dst, er_dst, hi_dst, za_dst, l_k2_dst, l_za_dst, e_dst, s4_dst, rms_dst in (
                ("qk", h_info["sv_QK"], m_qk, f_qk, qk_k2, qk_pr, qk_ke, qk_kg, qk_erank, qk_hill, qk_z_align, layer_qk_k2, layer_qk_za, qk_e_list, qk_s4_list, qk_rms_list),
                ("vo", h_info["sv_VO"], m_vo, f_vo, vo_k2, vo_pr, vo_ke, vo_kg, vo_erank, vo_hill, vo_z_align, layer_vo_k2, layer_vo_za, vo_e_list, vo_s4_list, vo_rms_list),
            ):
                d_h = int(h_info["d_head"])
                lam = sv * sv
                s1 = float(np.sum(lam))
                s2 = float(np.sum(lam * lam))
                if s1 > 0.0 and s2 > 0.0:
                    k2 = float(d_h * s2 / (s1 * s1))
                    pr_r = float((s1 * s1) / (d_h * s2))
                    k2_dst.append(k2)
                    pr_dst.append(pr_r)
                    all_k2.append(k2)
                    l_k2_dst.append(k2)
                    e_dst.append(float(fro_h * k2))
                    s4_dst.append(float(s2 ** 0.25))
                    rms_dst.append(float(fro_h * math.sqrt(k2)))
                else:
                    e_dst.append(0.0)
                    s4_dst.append(0.0)
                    rms_dst.append(0.0)
                er_dst.append(_erank_from_weights(sv))
                lam_pos = lam[lam > 0.0]
                ah = _fit_alpha_hill(lam_pos)
                if ah is not None:
                    hi_dst.append(ah)

                m2_m = compute_matrix_m2(mat)
                if m2_m["K_ent"] is not None:
                    ke_dst.append(m2_m["K_ent"])
                    all_ke.append(m2_m["K_ent"])
                if m2_m["K_Gram"] is not None:
                    kg_dst.append(m2_m["K_Gram"])
                    all_kg.append(m2_m["K_Gram"])

                q_res = _compute_interface_qap(mat.T, mat, f"l{l_num}_{tag}")
                if q_res["valid"] and q_res["Z_align"] is not None:
                    z_val = float(q_res["Z_align"])
                    za_dst.append(z_val)
                    l_za_dst.append(z_val)
                    all_z_align.append(z_val)

            # 3-operator exact Schur-Lemma head-internal composition (§1.2)
            c_in_qk = compute_composition_alignment(
                (h_info["W_Q_bar"] @ a_in).T, h_info["W_K_bar"] @ a_in
            )
            if c_in_qk["valid"] and c_in_qk["Z_comp"] is not None:
                qk_in_zc_list.append(float(c_in_qk["Z_comp"]))
            c_path_vo = compute_composition_alignment(
                ffn["W1_hat"] @ h_info["W_O_bar"], h_info["W_V_bar"] @ a_in
            )
            if c_path_vo["valid"] and c_path_vo["Z_comp"] is not None:
                vo_path_zc_list.append(float(c_path_vo["Z_comp"]))

        flat[f"l{l_num}_attn_qk_kappa2_mean"] = float(np.mean(layer_qk_k2)) if layer_qk_k2 else None
        flat[f"l{l_num}_attn_vo_kappa2_mean"] = float(np.mean(layer_vo_k2)) if layer_vo_k2 else None
        flat[f"l{l_num}_attn_qk_Z_align_min"] = float(min(abs(z) for z in layer_qk_za)) if layer_qk_za else None
        flat[f"l{l_num}_attn_vo_Z_align_min"] = float(min(abs(z) for z in layer_vo_za)) if layer_vo_za else None

        for tag, w in (("w1", ffn["W1_hat"]), ("w2", ffn["W2_hat"])):
            m1_f = compute_matrix_m1(w)
            m2_f = compute_matrix_m2(w)
            if m1_f["kappa2"] is not None and m1_f["d"] >= 2:
                ffn_k2.append(m1_f["kappa2"])
                ffn_pr.append(m1_f["PR_ratio"])
                all_k2.append(m1_f["kappa2"])
            if m2_f["K_ent"] is not None:
                ffn_ke.append(m2_f["K_ent"])
                all_ke.append(m2_f["K_ent"])
            if m2_f["K_Gram"] is not None:
                ffn_kg.append(m2_f["K_Gram"])
                all_kg.append(m2_f["K_Gram"])
        if mu_kg_dm is not None and mu_kg_dm > 1e-12:
            kg_f1 = compute_matrix_m2(ffn["W1_hat"])["K_Gram"]
            kg_f2t = compute_matrix_m2(ffn["W2_hat"].T)["K_Gram"]
            if kg_f1 is not None:
                r_trap_orth_vals.append(float(kg_f1 / mu_kg_dm))
            if kg_f2t is not None:
                r_trap_orth_vals.append(float(kg_f2t / mu_kg_dm))

        q_ffn = _compute_interface_qap(ffn["W1_hat"], ffn["W2_hat"], f"l{l_num}_ffn")
        flat[f"l{l_num}_ffn_Z_align"] = q_ffn["Z_align"]
        flat[f"l{l_num}_ffn_r_eff_prod"] = q_ffn["r_eff_prod"]
        if q_ffn["valid"] and q_ffn["Z_align"] is not None:
            ffn_z_align.append(float(q_ffn["Z_align"]))
            all_z_align.append(float(q_ffn["Z_align"]))
            z_comp_rms_pool.append(abs(float(q_ffn["Z_align"])))

        c_head_ffn = compute_composition_alignment(canon["W_head"], ffn["W2_hat"])
        if c_head_ffn["valid"] and c_head_ffn["Z_comp"] is not None:
            z_comp_rms_pool.append(abs(float(c_head_ffn["Z_comp"])))

        for h_info in blk["heads"]:
            m_vo_h = h_info["M_VO_hat"]
            c_vf = compute_composition_alignment(ffn["W1_hat"], m_vo_h)
            if c_vf["valid"] and c_vf["Z_comp"] is not None:
                z_comp_vo_ffn.append(float(c_vf["Z_comp"]))
                z_comp_all.append(float(c_vf["Z_comp"]))
                z_comp_rms_pool.append(abs(float(c_vf["Z_comp"])))
            if l_idx < n_layers - 1:
                for h_next in canon["blocks"][l_idx + 1]["heads"]:
                    ck = compute_composition_alignment(h_next["M_QK_hat"], m_vo_h)
                    if ck["valid"] and ck["Z_comp"] is not None:
                        z_comp_k.append(float(ck["Z_comp"]))
                        z_comp_all.append(float(ck["Z_comp"]))
                        z_comp_rms_pool.append(abs(float(ck["Z_comp"])))
                    cv = compute_composition_alignment(h_next["M_VO_hat"], m_vo_h)
                    if cv["valid"] and cv["Z_comp"] is not None:
                        z_comp_v.append(float(cv["Z_comp"]))
                        z_comp_all.append(float(cv["Z_comp"]))
                        z_comp_rms_pool.append(abs(float(cv["Z_comp"])))

        if l_idx < n_layers - 1:
            q_ffn_res = _compute_interface_qap(
                ffn["W2_hat"], canon["blocks"][l_idx + 1]["ffn"]["W1_hat"], f"l{l_num}_to_l{l_num + 1}_ffn"
            )
            flat[f"l{l_num}_to_l{l_num + 1}_ffn_res_Z_align"] = q_ffn_res["Z_align"]
            if q_ffn_res["valid"] and q_ffn_res["Z_align"] is not None:
                all_z_align.append(float(q_ffn_res["Z_align"]))
            c_ff = compute_composition_alignment(
                canon["blocks"][l_idx + 1]["ffn"]["W1_hat"], ffn["W2_hat"]
            )
            flat[f"l{l_num}_to_l{l_num + 1}_ffn_res_Z_comp"] = c_ff["Z_comp"]
            if c_ff["valid"] and c_ff["Z_comp"] is not None:
                z_comp_all.append(float(c_ff["Z_comp"]))
                z_comp_rms_pool.append(abs(float(c_ff["Z_comp"])))

    z_comp_rms = (
        float(math.sqrt(sum(v * v for v in z_comp_rms_pool) / len(z_comp_rms_pool)))
        if z_comp_rms_pool
        else None
    )
    r_trap_orth = float(max(r_trap_orth_vals)) if r_trap_orth_vals else None

    flat.update(
        {
            "attn_qk_fro_mean": float(np.mean(qk_fro)) if qk_fro else None,
            "attn_vo_fro_mean": float(np.mean(vo_fro)) if vo_fro else None,
            "attn_qk_fro_min": float(np.min(qk_fro)) if qk_fro else None,
            "attn_vo_fro_min": float(np.min(vo_fro)) if vo_fro else None,
            "attn_qk_fro_rel_min": float(np.min(qk_fro_rel)) if qk_fro_rel else None,
            "attn_vo_fro_rel_min": float(np.min(vo_fro_rel)) if vo_fro_rel else None,
            "attn_qk_E_min": float(np.min(qk_e_list)) if qk_e_list else None,
            "attn_vo_E_min": float(np.min(vo_e_list)) if vo_e_list else None,
            "attn_qk_s4_min": float(np.min(qk_s4_list)) if qk_s4_list else None,
            "attn_vo_s4_min": float(np.min(vo_s4_list)) if vo_s4_list else None,
            "attn_qk_rms_conc_min": float(np.min(qk_rms_list)) if qk_rms_list else None,
            "attn_vo_rms_conc_min": float(np.min(vo_rms_list)) if vo_rms_list else None,
            "attn_qk_in_Z_comp_min": float(min(qk_in_zc_list)) if qk_in_zc_list else None,
            "attn_vo_path_ffn_Z_comp_min": float(min(vo_path_zc_list)) if vo_path_zc_list else None,
            "attn_qk_kappa2_mean": float(np.mean(qk_k2)) if qk_k2 else None,
            "attn_qk_kappa2_min": float(np.min(qk_k2)) if qk_k2 else None,
            "attn_qk_kappa2_max": float(np.max(qk_k2)) if qk_k2 else None,
            "attn_vo_kappa2_mean": float(np.mean(vo_k2)) if vo_k2 else None,
            "attn_vo_kappa2_min": float(np.min(vo_k2)) if vo_k2 else None,
            "attn_vo_kappa2_max": float(np.max(vo_k2)) if vo_k2 else None,
            "attn_qk_PR_ratio_mean": float(np.mean(qk_pr)) if qk_pr else None,
            "attn_vo_PR_ratio_mean": float(np.mean(vo_pr)) if vo_pr else None,
            "attn_qk_erank_mean": float(np.mean(qk_erank)) if qk_erank else None,
            "attn_vo_erank_mean": float(np.mean(vo_erank)) if vo_erank else None,
            "attn_qk_alpha_hill_mean": float(np.mean(qk_hill)) if qk_hill else None,
            "attn_vo_alpha_hill_mean": float(np.mean(vo_hill)) if vo_hill else None,
            "attn_qk_K_ent_max": float(np.max(qk_ke)) if qk_ke else None,
            "attn_vo_K_ent_max": float(np.max(vo_ke)) if vo_ke else None,
            "attn_qk_K_Gram_mean": float(np.mean(qk_kg)) if qk_kg else None,
            "attn_vo_K_Gram_mean": float(np.mean(vo_kg)) if vo_kg else None,
            "attn_qk_Z_align_max": float(max(abs(z) for z in qk_z_align)) if qk_z_align else None,
            "attn_qk_Z_align_min": float(min(abs(z) for z in qk_z_align)) if qk_z_align else None,
            "attn_vo_Z_align_max": float(max(abs(z) for z in vo_z_align)) if vo_z_align else None,
            "attn_vo_Z_align_min": float(min(abs(z) for z in vo_z_align)) if vo_z_align else None,
            "ffn_kappa2_mean": float(np.mean(ffn_k2)) if ffn_k2 else None,
            "ffn_PR_ratio_mean": float(np.mean(ffn_pr)) if ffn_pr else None,
            "ffn_K_ent_max": float(np.max(ffn_ke)) if ffn_ke else None,
            "ffn_K_Gram_mean": float(np.mean(ffn_kg)) if ffn_kg else None,
            "ffn_m3_Z_align_max": float(max(abs(z) for z in ffn_z_align)) if ffn_z_align else None,
            "ffn_m3_Z_align_min": float(min(abs(z) for z in ffn_z_align)) if ffn_z_align else None,
            "trf_vo_gain_mean": float(np.mean(vo_gains)) if vo_gains else None,
            "trf_ffn_gain_mean": float(np.mean(ffn_gains)) if ffn_gains else None,
            "m1_kappa2_mean": float(np.mean(all_k2)) if all_k2 else None,
            "m2_K_ent_max": float(np.max(all_ke)) if all_ke else None,
            "m2_K_Gram_mean": float(np.mean(all_kg)) if all_kg else None,
            "m2_R_trap_orth": r_trap_orth,
            "m3_n_valid_interfaces": len(all_z_align),
            "m3_Z_align_max": float(max(abs(z) for z in all_z_align)) if all_z_align else None,
            "m3_Z_align_min": float(min(abs(z) for z in all_z_align)) if all_z_align else None,
            "m3_Z_align_RMS": float(math.sqrt(sum(z * z for z in all_z_align) / len(all_z_align)))
            if all_z_align
            else None,
            "m3_Z_comp_max": float(max(abs(z) for z in z_comp_all)) if z_comp_all else None,
            "m3_Z_comp_min": float(min(abs(z) for z in z_comp_all)) if z_comp_all else None,
            "m3_Z_comp_rms": z_comp_rms,
            "attn_vo_ffn_Z_comp_max": float(max(abs(z) for z in z_comp_vo_ffn)) if z_comp_vo_ffn else None,
            "attn_vo_ffn_Z_comp_min": float(min(abs(z) for z in z_comp_vo_ffn)) if z_comp_vo_ffn else None,
            "attn_k_comp_Z_max": float(max(abs(z) for z in z_comp_k)) if z_comp_k else None,
            "attn_k_comp_Z_min": float(min(abs(z) for z in z_comp_k)) if z_comp_k else None,
            "attn_v_comp_Z_max": float(max(abs(z) for z in z_comp_v)) if z_comp_v else None,
            "attn_v_comp_Z_min": float(min(abs(z) for z in z_comp_v)) if z_comp_v else None,
        }
    )

    p_align: Optional[float] = float(ndtr(z_comp_rms - 2.0)) if z_comp_rms is not None else None
    p_trap: Optional[float] = float(ndtr(8.0 - 2.0 * r_trap_orth)) if r_trap_orth is not None else None
    p_rot: Optional[float] = None
    p_fold: Optional[float] = None
    p_rank: Optional[float] = None
    missing: List[str] = []
    if p_align is None:
        missing.append("p_align")
    if p_trap is None:
        missing.append("p_trap")

    if compute_m4:
        import copy

        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)
        mod_eval = copy.deepcopy(model).to(device=dev, dtype=dt)
        mod_eval.eval()

        # Load canonical balanced FFN weights and absorbed RMSNorm gains into mod_eval
        # when act in HOMOGENEOUS_ACTIVATIONS so within-FFN diagonal scaling D_l cancels
        # identically under Haar rotation q_ffn (exact < 1e-12, mirroring diagnose_resmlp!).
        if act in HOMOGENEOUS_ACTIVATIONS:
            with torch.no_grad():
                for l_i, (blk_m, blk_c) in enumerate(zip(mod_eval.blocks, canon["blocks"])):
                    if blk_m.norm1.weight is not None:
                        n1_raw = _to_numpy_f64(model.blocks[l_i].norm1.weight)
                        n1_t = torch.tensor(n1_raw, device=dev, dtype=dt)
                        blk_m.q_proj.weight.mul_(n1_t.unsqueeze(0))
                        blk_m.k_proj.weight.mul_(n1_t.unsqueeze(0))
                        blk_m.v_proj.weight.mul_(n1_t.unsqueeze(0))
                        blk_m.norm1.weight.fill_(1.0)
                    if blk_m.norm2.weight is not None:
                        blk_m.norm2.weight.fill_(1.0)
                    ffn_c = blk_c["ffn"]
                    blk_m.ff1.weight.copy_(torch.tensor(ffn_c["W1_bal"], device=dev, dtype=dt))
                    blk_m.ff2.weight.copy_(torch.tensor(ffn_c["W2_bal"], device=dev, dtype=dt))
                    if blk_m.ff1.bias is not None and ffn_c.get("b1_bal") is not None:
                        blk_m.ff1.bias.copy_(torch.tensor(ffn_c["b1_bal"], device=dev, dtype=dt))
                    if blk_m.ff2.bias is not None and ffn_c.get("b2_bal") is not None:
                        blk_m.ff2.bias.copy_(torch.tensor(ffn_c["b2_bal"], device=dev, dtype=dt))
                if mod_eval.final_norm is not None and mod_eval.final_norm.weight is not None:
                    mod_eval.final_norm.weight.fill_(1.0)
                    mod_eval.head.weight.copy_(torch.tensor(canon["W_head"], device=dev, dtype=dt))

        # Mirror diagnose_resmlp: when use_final_norm=True and all RMSNorm eps <= 1e-9,
        # global residual scalar c > 0 cancels identically, so normalize solely by W_head.
        head_sq = float(np.sum(canon["W_head"] * canon["W_head"]))
        all_eps_tiny = all(
            blk.norm1.eps <= 1e-9 and blk.norm2.eps <= 1e-9 for blk in model.blocks
        ) and (model.final_norm is None or model.final_norm.eps <= 1e-9)
        if model.final_norm is not None and all_eps_tiny:
            sp_sq = max(head_sq, 1e-30)
        else:
            sp_sq = max(head_sq, 1e-30)
            for blk in canon["blocks"]:
                qk_sq_sum = sum(float(h["fro_QK"]) ** 2 for h in blk["heads"])
                vo_sq_sum = sum(float(h["fro_VO"]) ** 2 for h in blk["heads"])
                if qk_sq_sum > 0.0:
                    sp_sq *= qk_sq_sum
                if vo_sq_sum > 0.0:
                    sp_sq *= vo_sq_sum
                f1, f2 = float(blk["ffn"]["fro1"]), float(blk["ffn"]["fro2"])
                if f1 > 0.0 and f2 > 0.0:
                    sp_sq *= (f1 * f1) * (f2 * f2)

        proj_t = torch.tensor(proj_scaled, device=dev, dtype=dt)
        t_eff = int(seq_len)
        m_eff = max(8, int(n_probes))
        z_std = _get_antithetic_probes((t_eff, d_probe), m_eff, seed, device=dev, dtype=dt)
        pos_np = canon.get("pos_embed")
        pos_t = None if pos_np is None else torch.tensor(pos_np, device=dev, dtype=dt)

        def _forward_anchored(
            z_in: torch.Tensor,
            collect_stats: bool = False,
            rot_layer: Optional[int] = None,
            q_ffn: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            h = torch.matmul(z_in, proj_t.T)
            if is_vit and model.cls_token is not None:
                cls_t = mod_eval.cls_token.expand(h.shape[0], -1, -1)
                h = torch.cat([cls_t, h], dim=1)
            if pos_t is not None:
                h = h + pos_t[: h.shape[1]].unsqueeze(0)

            stats: Dict[str, Any] = {
                "attn_rhos": [], "ffn_rhos": [], "head_sharps": [],
                "head_logit_stds": [], "head_out_energies": [],
            }
            e0 = float((h.detach().double() ** 2).sum(dim=-1).mean().item()) if collect_stats else 0.0
            bsz, s_len, _ = h.shape
            causal_flag = bool(mod_eval.blocks[0].causal)
            c_mask = (
                torch.triu(torch.ones((s_len, s_len), device=dev, dtype=torch.bool), diagonal=1)
                if causal_flag
                else None
            )

            for l_i, blk in enumerate(mod_eval.blocks):
                e_in = float((h.detach().double() ** 2).sum(dim=-1).mean().item()) if collect_stats else 0.0
                h_n = blk.norm1(h)
                q = blk.q_proj(h_n).view(bsz, s_len, blk.n_heads, blk.d_head).transpose(1, 2)
                k = blk.k_proj(h_n).view(bsz, s_len, blk.n_heads, blk.d_head).transpose(1, 2)
                v = blk.v_proj(h_n).view(bsz, s_len, blk.n_heads, blk.d_head).transpose(1, 2)
                logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(blk.d_head))
                if c_mask is not None:
                    logits_m = logits.masked_fill(c_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
                else:
                    logits_m = logits
                attn = F.softmax(logits_m, dim=-1)
                ctx = torch.matmul(attn, v)  # (B, H, T, d_h)
                ctx_flat = ctx.transpose(1, 2).contiguous().view(bsz, s_len, blk.d_model)
                attn_out = blk.o_proj(ctx_flat)

                if collect_stats:
                    e_ao = float((attn_out.detach().double() ** 2).sum(dim=-1).mean().item())
                    stats["attn_rhos"].append(float(e_ao / max(e_in, 1e-30)))
                    wo_w = blk.o_proj.weight.detach()
                    for hi in range(blk.n_heads):
                        a_h = attn[:, hi].detach().double().clamp_min(1e-30)
                        ent = -(a_h * torch.log(a_h)).sum(dim=-1)  # (B, T)
                        if c_mask is not None:
                            max_ent = torch.log(torch.arange(1, s_len + 1, device=dev, dtype=torch.float64)).unsqueeze(0)
                            sharp_h = float((max_ent - ent).mean().item())
                            lg_h = logits[:, hi].detach().double()
                            valid_lg = lg_h[:, ~c_mask]
                            lstd_h = float(valid_lg.std().item()) if valid_lg.numel() > 1 else 0.0
                        else:
                            sharp_h = float((math.log(float(s_len)) - ent).mean().item())
                            lstd_h = float(logits[:, hi].detach().double().std().item())
                        stats["head_sharps"].append(sharp_h)
                        stats["head_logit_stds"].append(lstd_h)
                        wo_h = wo_w[:, hi * blk.d_head:(hi + 1) * blk.d_head]
                        h_out = torch.matmul(ctx[:, hi].detach(), wo_h.T)
                        e_ho = float((h_out.double() ** 2).sum(dim=-1).mean().item())
                        stats["head_out_energies"].append(float(e_ho / max(e_in, 1e-30)))

                h = h + attn_out
                e_mid = float((h.detach().double() ** 2).sum(dim=-1).mean().item()) if collect_stats else 0.0
                h_f = blk.norm2(h)
                pre_f = blk.ff1(h_f)
                if l_i == rot_layer and q_ffn is not None:
                    pre_f = torch.matmul(pre_f, q_ffn.T)
                    ah_f = blk.act(pre_f)
                    ah_f = torch.matmul(ah_f, q_ffn)
                else:
                    ah_f = blk.act(pre_f)
                ffn_out = blk.ff2(ah_f)
                if collect_stats:
                    e_fo = float((ffn_out.detach().double() ** 2).sum(dim=-1).mean().item())
                    stats["ffn_rhos"].append(float(e_fo / max(e_mid, 1e-30)))
                h = h + ffn_out

            if collect_stats:
                e_last = float((h.detach().double() ** 2).sum(dim=-1).mean().item())
                stats["stream_ratio"] = float(e_last / max(e0, 1e-30))
            if mod_eval.final_norm is not None:
                h = mod_eval.final_norm(h)
            if is_vit:
                h_p = h[:, 0, :] if mod_eval.pool == "cls" else h.mean(dim=1)
            elif mod_eval.pool == "last":
                h_p = h[:, -1, :]
            elif mod_eval.pool == "mean":
                h_p = h.mean(dim=1)
            else:
                h_p = h
            return mod_eval.head(h_p), stats

        z_req = z_std.clone().detach().requires_grad_(True)
        y_base, f_stats = _forward_anchored(z_req, collect_stats=True)
        f_nl, e_bend, dirichlet_wh, r_bend, _ = _jac_stats_from_tensor_out(
            y_base, z_req, t_eff * d_probe, seed=seed, max_exact_out=16, n_out_dirs=8, scale_norm_sq=sp_sq
        )

        # Cached architecture-matched Transformer F_NL null (§1.3)
        f_nl_null, f_nl_std = _get_f_nl_null_transformer(
            arch_kind=arch_kind, d_probe=d_probe, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, d_ff=d_ff, d_out=d_out, seq_len=t_eff,
            activation=act, negative_slope=neg_slope,
            causal=bool(model.blocks[0].causal), pool=str(model.pool),
            use_pos_embed=(model.pos_embed is not None),
            use_final_norm=(model.final_norm is not None),
            device=dev,
        )
        p_fold = float(ndtr((f_nl - f_nl_null) / max(f_nl_std, 0.05) - 2.0))
        p_rank = float(max(0.0, 1.0 - 1.0 / max(r_bend, 1.0)))

        flat.update(
            {
                "m4_F_NL": f_nl,
                "m4_F_NL_null": f_nl_null,
                "m4_F_NL_std_null": f_nl_std,
                "m4_dirichlet_wh": dirichlet_wh,
                "m4_r_bend": r_bend,
                "m4_r_bend_ratio": float(r_bend / max(float(t_eff * d_probe), 1.0)),
                "m4_E_bend": e_bend,
                "m4_d2_E_bend": float(((t_eff * d_probe) ** 2) * e_bend),
                "attn_rho_mean": float(np.mean(f_stats["attn_rhos"])) if f_stats["attn_rhos"] else None,
                "ffn_rho_mean": float(np.mean(f_stats["ffn_rhos"])) if f_stats["ffn_rhos"] else None,
                "res_rho_tot_sum": float(np.sum(f_stats["attn_rhos"]) + np.sum(f_stats["ffn_rhos"])),
                "res_stream_energy_ratio": f_stats["stream_ratio"],
                "attn_head_sharp_min": float(np.min(f_stats["head_sharps"])) if f_stats["head_sharps"] else None,
                "attn_head_sharp_mean": float(np.mean(f_stats["head_sharps"])) if f_stats["head_sharps"] else None,
                "attn_head_logit_std_min": float(np.min(f_stats["head_logit_stds"])) if f_stats["head_logit_stds"] else None,
                "attn_head_out_energy_min": float(np.min(f_stats["head_out_energies"])) if f_stats["head_out_energies"] else None,
            }
        )

        # Closed p_rot: max(Z_rot_anchored_joint, Z_rot_ffn_sub_joint) across layers (§1.3)
        if n_rot > 0:
            z_rot_joints: List[float] = []
            m_rot = min(m_eff, 64)
            z_r0 = z_std[:m_rot].clone().detach().requires_grad_(True)
            y_r0, _ = _forward_anchored(z_r0, collect_stats=False)
            _, e0_r, _, r0_r, _ = _jac_stats_from_tensor_out(
                y_r0, z_r0, t_eff * d_probe, seed=seed, max_exact_out=16, n_out_dirs=8, scale_norm_sq=sp_sq
            )
            for l_idx, blk_c in enumerate(canon["blocks"]):
                q_batch = _sample_haar_orthogonal_torch(
                    int(n_rot), d_ff, device=dev, dtype=dt, seed=int(seed) + 10007 * (l_idx + 1)
                )
                # (a) Anchored Transformer FFN Haar-O(d_ff) rotation
                # Note: absorb norm2 gain inside canonical model is automatically respected via blk.norm2
                e_qs, r_qs = [], []
                for ri in range(int(n_rot)):
                    z_rq = z_std[:m_rot].clone().detach().requires_grad_(True)
                    y_rq, _ = _forward_anchored(z_rq, collect_stats=False, rot_layer=l_idx, q_ffn=q_batch[ri])
                    _, eq_i, _, rq_i, _ = _jac_stats_from_tensor_out(
                        y_rq, z_rq, t_eff * d_probe, seed=seed, max_exact_out=16, n_out_dirs=8, scale_norm_sq=sp_sq
                    )
                    e_qs.append(eq_i)
                    r_qs.append(rq_i)
                e_mu, e_sd = float(np.mean(e_qs)), float(np.std(e_qs, ddof=1)) if n_rot > 1 else 0.0
                r_mu, r_sd = float(np.mean(r_qs)), float(np.std(r_qs, ddof=1)) if n_rot > 1 else 0.0
                ze_a = float((e0_r - e_mu) / e_sd) if e_sd > 1e-15 else 0.0
                zr_a = float(abs(r0_r - r_mu) / r_sd) if r_sd > 1e-4 else 0.0
                zj_anc = float(math.sqrt(0.5 * (max(0.0, ze_a) ** 2 + zr_a * zr_a)))

                # (b) Exact O(d_model)-invariant FFN canonical SVD subspace rotation
                ffn_c = blk_c["ffn"]
                _, _, zj_sub = _eval_ffn_sub_z_rot_joint(
                    ffn_c["W1_hat"], ffn_c["W2_hat"], ffn_c.get("b1_hat"), ffn_c.get("b2_hat"),
                    activation=act, negative_slope=neg_slope, n_rot=int(n_rot),
                    seed=int(seed) + 20011 * (l_idx + 1), device=dev, dtype=dt,
                )
                zj_l = max(zj_anc, float(zj_sub) if zj_sub is not None else 0.0)
                z_rot_joints.append(zj_l)
                flat[f"l{l_idx + 1}_ffn_Z_rot_joint"] = zj_l
            flat["m4_Z_rot_joint_max"] = float(max(z_rot_joints)) if z_rot_joints else None
            flat["m4_Z_rot_joint_min"] = float(min(z_rot_joints)) if z_rot_joints else None
            p_rot = float(ndtr(max(z_rot_joints) - 2.0)) if z_rot_joints else None
            if p_rot is None:
                missing.append("p_rot")
        else:
            flat["m4_Z_rot_joint_max"] = None
            flat["m4_Z_rot_joint_min"] = None
            missing.append("p_rot")
    else:
        flat["m4_Z_rot_joint_max"] = None
        flat["m4_Z_rot_joint_min"] = None
        missing.extend(["p_rot", "p_fold", "p_rank"])

    if missing:
        s_struct: Optional[float] = None
        status = f"incomplete_missing_pillars:{','.join(missing)}"
    else:
        assert p_align is not None and p_rot is not None and p_fold is not None and p_rank is not None and p_trap is not None
        s_struct = float(p_align * p_rot * p_fold * p_rank * p_trap)
        status = "complete"

    flat.update(
        {
            "S_struct": s_struct,
            "S_struct_trf": s_struct,
            "continuous_structural_score": s_struct,
            "S_struct_status": status,
            "cs_p_align": p_align,
            "cs_p_rot": p_rot,
            "cs_p_fold": p_fold,
            "cs_p_rank": p_rank,
            "cs_p_trap": p_trap,
            "cs_R_trap_orth": r_trap_orth,
        }
    )
    return {k: _to_json_scalar(v) for k, v in flat.items()}


def diagnose_model(
    model: nn.Module,
    input_shape: Optional[Union[int, Tuple[int, ...]]] = None,
    activation: Optional[str] = None,
    negative_slope: float = 0.01,
    n_probes: int = 8192,
    n_rot: int = 32,
    n_null_samples: int = 400,
    seed: int = 0,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
    use_null_cache: bool = True,
    compute_m4: bool = True,
) -> Dict[str, Any]:
    """Unified gauge-invariant diagnostic entrypoint for PyTorch models.

    Dispatches cleanly to:
      - ``diagnose_transformer`` for ``SmallTransformer``
      - ``diagnose_resmlp`` for ``SmallResMLP``
      - ``diagnose_mlp`` for ``SmallMLP`` or sequential ``nn.Linear`` chains
      - Generic M1/M2/HTSR + autograd M4 for any other ``nn.Module``
        (requires ``input_shape``).

    Note: ``n_rot`` is forwarded to ``diagnose_mlp``, ``diagnose_resmlp``, and
    ``diagnose_transformer`` (including ``SmallViT`` / ``SmallCharGPT``); it is
    ignored only on the generic ``nn.Module`` fallback path.
    """
    if isinstance(model, (SmallTransformer, SmallViT)):
        default_len = model.n_patches if isinstance(model, SmallViT) else 3
        seq_len = default_len if input_shape is None else (
            int(input_shape) if isinstance(input_shape, (int, np.integer)) else int(input_shape[0])
        )
        return diagnose_transformer(
            model,
            seq_len=seq_len,
            n_probes=min(int(n_probes), 512),
            n_rot=min(int(n_rot), 10),
            seed=seed,
            compute_m4=compute_m4,
            device=device,
            dtype=dtype,
        )
    if isinstance(model, SmallResMLP):
        return diagnose_resmlp(
            model,
            n_probes=min(int(n_probes), 2048),
            n_rot=min(int(n_rot), 12),
            seed=seed,
            n_null_samples=n_null_samples,
            compute_m4=compute_m4,
            device=device,
            dtype=dtype,
            use_null_cache=use_null_cache,
        )

    # Try sequential MLP extraction first.
    try:
        ws, bs, inferred_act, inferred_slope = extract_sequential_linear_chain(model)
        act = activation if activation is not None else (inferred_act or "relu")
        slope = inferred_slope if (activation is None and inferred_act == "leaky_relu") else negative_slope
        return diagnose_mlp(
            ws,
            biases=bs,
            activation=act,
            negative_slope=slope,
            n_probes=n_probes,
            n_rot=n_rot,
            n_null_samples=n_null_samples,
            seed=seed,
            device=device,
            dtype=dtype,
            use_null_cache=use_null_cache,
        )
    except ValueError:
        if input_shape is None:
            raise

    # Generic nn.Module fallback: collect 2D Linear weights + autograd M4.
    lin_weights = [m.weight.detach() for m in model.modules() if isinstance(m, nn.Linear)]
    k2_vals, pr_vals, ke_vals, kg_vals, hill_vals, csn_vals, erank_vals = [], [], [], [], [], [], []
    for w in lin_weights:
        m1_w = compute_matrix_m1(w)
        m2_w = compute_matrix_m2(w)
        ht_w = compute_matrix_htsr_baselines(w)
        if m1_w["kappa2"] is not None and m1_w["d"] >= 2:
            k2_vals.append(m1_w["kappa2"])
            pr_vals.append(m1_w["PR_ratio"])
        if m2_w["K_ent"] is not None:
            ke_vals.append(m2_w["K_ent"])
        if m2_w["K_Gram"] is not None:
            kg_vals.append(m2_w["K_Gram"])
        if ht_w["alpha_hill"] is not None:
            hill_vals.append(ht_w["alpha_hill"])
        if ht_w["alpha_csn"] is not None:
            csn_vals.append(ht_w["alpha_csn"])
        erank_vals.append(ht_w["erank"])

    m4_sum: Dict[str, Any] = {}
    if compute_m4:
        m4_sum = compute_m4_module(
            model,
            input_shape=input_shape,
            n_probes=min(int(n_probes), 1024),
            seed=seed,
            device=device,
            dtype=dtype,
        )
    flat: Dict[str, Any] = {
        "architecture": "generic_module",
        "n_linear_layers": len(lin_weights),
        "m1_kappa2_mean": float(np.mean(k2_vals)) if k2_vals else None,
        "m1_PR_ratio_mean": float(np.mean(pr_vals)) if pr_vals else None,
        "m2_K_ent_max": float(np.max(ke_vals)) if ke_vals else None,
        "m2_K_Gram_mean": float(np.mean(kg_vals)) if kg_vals else None,
        "htsr_alpha_hill_mean": float(np.mean(hill_vals)) if hill_vals else None,
        "htsr_alpha_csn_mean": float(np.mean(csn_vals)) if csn_vals else None,
        "htsr_erank_mean": float(np.mean(erank_vals)) if erank_vals else None,
        "m4_F_NL": m4_sum.get("F_NL"),
        "m4_dirichlet_wh": m4_sum.get("dirichlet_wh"),
        "m4_r_bend": m4_sum.get("r_bend"),
        "m4_r_bend_ratio": m4_sum.get("r_bend_ratio"),
        "m4_E_bend": m4_sum.get("E_bend"),
        "m4_d2_E_bend": m4_sum.get("d2_E_bend"),
    }
    flat.update(
        compute_continuous_structural_score(
            {"kappa2_mean": flat["m1_kappa2_mean"]},
            {"K_ent_max": flat["m2_K_ent_max"], "K_Gram_mean": flat["m2_K_Gram_mean"]},
            {},
            m4_sum,
        )
    )
    return {k: _to_json_scalar(v) for k, v in flat.items()}


def diagnose_recurrent_stability(
    mat: ArrayLike,
    mode: str = "continuous",
    t_grid: Optional[Sequence[float]] = None,
    max_steps: int = 64,
) -> Dict[str, Any]:
    """Theorem U6(c) non-normal Crouzeix-Palencia stability diagnostic in float64."""
    m_mode = str(mode).lower()
    if m_mode not in ("continuous", "discrete"):
        raise ValueError(f"mode must be 'continuous' or 'discrete', got {mode!r}.")
    a = _to_numpy_f64(mat)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"mat must be a non-empty square 2D matrix, got {a.shape}.")
    d = int(a.shape[0])
    eigvals = np.linalg.eigvals(a)
    henrici = float(
        math.sqrt(max(0.0, float(np.sum(a * a)) - float(np.sum(np.abs(eigvals) ** 2))))
    )

    if m_mode == "continuous":
        spec_abs = float(np.max(np.real(eigvals)))
        sym = 0.5 * (a + a.T)
        num_abs = float(np.max(np.linalg.eigvalsh(sym)))
        eigen_stable = bool(spec_abs < 0.0)
        contracting = bool(num_abs < 0.0)
        if t_grid is None:
            t_max = min(500.0, max(2.0, 5.0 / max(abs(spec_abs), 0.05)))
            ts = np.unique(np.concatenate(([0.0], np.logspace(-3, math.log10(t_max), 64), np.linspace(0.0, t_max, 65))))
            if spec_abs < -1e-12:
                ts = np.unique(np.concatenate((ts, [1.0 / abs(spec_abs)])))
        else:
            ts = np.asarray(t_grid, dtype=np.float64).ravel()
        peak_gain = 1.0
        for t in ts:
            if t < 0.0:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                et = expm(float(t) * a)
            if not np.all(np.isfinite(et)):
                peak_gain = float("inf")
                break
            g = float(np.linalg.svd(et, compute_uv=False)[0])
            if g > peak_gain:
                peak_gain = g
        return {
            "mode": "continuous",
            "dim": d,
            "spectral_abscissa": spec_abs,
            "spectral_radius": None,
            "numerical_abscissa": num_abs,
            "operator_norm": None,
            "numerical_radius": None,
            "eigen_stable": eigen_stable,
            "crouzeix_contracting": contracting,
            "non_normal_transient_risk": bool(eigen_stable and not contracting),
            "henrici_departure": henrici,
            "peak_transient_gain": float(peak_gain),
        }

    spec_rad = float(np.max(np.abs(eigvals)))
    op_norm = float(np.linalg.svd(a, compute_uv=False)[0])
    thetas = np.linspace(0.0, math.pi, 361)
    num_rad = 0.0
    a_c = a.astype(np.complex128)
    for th in thetas:
        h_th = 0.5 * (np.exp(1j * th) * a_c + np.exp(-1j * th) * a_c.T)
        ev_max = float(np.max(np.linalg.eigvalsh(h_th)))
        if ev_max > num_rad:
            num_rad = ev_max
    eigen_stable = bool(spec_rad < 1.0)
    contracting = bool(op_norm < 1.0)
    p_mat = np.eye(d, dtype=np.float64)
    peak_gain = 1.0
    for _ in range(max(1, int(max_steps))):
        with np.errstate(over="ignore", invalid="ignore"):
            p_mat = p_mat @ a
        if not np.all(np.isfinite(p_mat)):
            peak_gain = float("inf")
            break
        g = float(np.linalg.svd(p_mat, compute_uv=False)[0])
        if g > peak_gain:
            peak_gain = g
    return {
        "mode": "discrete",
        "dim": d,
        "spectral_abscissa": None,
        "spectral_radius": spec_rad,
        "numerical_abscissa": None,
        "operator_norm": op_norm,
        "numerical_radius": float(num_rad),
        "eigen_stable": eigen_stable,
        "crouzeix_contracting": contracting,
        "non_normal_transient_risk": bool(eigen_stable and not contracting),
        "henrici_departure": henrici,
        "peak_transient_gain": float(peak_gain),
    }


class TrainingHealthProbe:
    """Compact stateful observer detecting DC treadmill drift, PR collapse, dead ReLUs, and NaN/Inf."""

    def __init__(
        self,
        mu_warn: float = 5.0,
        pr_min: float = 2.0,
        pr_drop_frac: float = 0.5,
        dead_relu_warn: float = 0.5,
    ) -> None:
        self.mu_warn = float(mu_warn)
        self.pr_min = float(pr_min)
        self.pr_drop_frac = float(pr_drop_frac)
        self.dead_relu_warn = float(dead_relu_warn)
        self.history: List[Dict[str, Any]] = []
        self._baseline_pr: Optional[float] = None

    def update(
        self,
        step: int,
        h_pre: ArrayLike,
        loss: Optional[float] = None,
    ) -> Dict[str, Any]:
        h = _to_numpy_f64(h_pre)
        if h.ndim == 1:
            h = h[None, :]
        elif h.ndim > 2:
            h = h.reshape(-1, h.shape[-1])
        loss_f = None if loss is None else float(loss)
        is_finite = bool(np.all(np.isfinite(h)) and (loss_f is None or math.isfinite(loss_f)))
        alerts: List[str] = []
        if not is_finite:
            alerts.append("non_finite")
            rec = {
                "step": int(step),
                "mu_norm": float("nan"),
                "uncentered_pr": float("nan"),
                "dead_relu_frac": float("nan"),
                "is_finite": False,
                "loss": loss_f,
                "alerts": alerts,
            }
            self.history.append(rec)
            return rec

        mu_norm = float(np.linalg.norm(np.mean(h, axis=0)))
        n_obs, dim = h.shape
        gram = (h.T @ h) / float(n_obs) if n_obs >= dim else (h @ h.T) / float(n_obs)
        lam = np.clip(np.linalg.eigvalsh(0.5 * (gram + gram.T)), 0.0, None)
        s1, s2 = float(np.sum(lam)), float(np.sum(lam * lam))
        uncentered_pr = float((s1 * s1) / s2) if s2 > 1e-30 else 0.0
        dead_relu_frac = float(np.mean(np.all(h <= 0.0, axis=0)))
        if self._baseline_pr is None:
            self._baseline_pr = uncentered_pr
        if mu_norm > self.mu_warn:
            alerts.append("dc_drift")
        if uncentered_pr < self.pr_min or (
            self._baseline_pr > 0.0 and uncentered_pr < self.pr_drop_frac * self._baseline_pr
        ):
            alerts.append("pr_collapse")
        if dead_relu_frac > self.dead_relu_warn:
            alerts.append("dead_relu_spike")
        rec = {
            "step": int(step),
            "mu_norm": mu_norm,
            "uncentered_pr": uncentered_pr,
            "dead_relu_frac": dead_relu_frac,
            "is_finite": True,
            "loss": loss_f,
            "alerts": alerts,
        }
        self.history.append(rec)
        return rec


__all__ = [
    "HOMOGENEOUS_ACTIVATIONS",
    "SMOOTH_ACTIVATIONS",
    "SUPPORTED_ACTIVATIONS",
    "get_balanced_gaussian_null",
    "wishart_kappa2_null",
    "k_gram_null",
    "k_ent_raw_null",
    "cho_saul_f_nl_null",
    "exact_qap_moments",
    "compute_matrix_m1",
    "compute_m1_spectral_dispersion",
    "compute_matrix_m2",
    "compute_m2_frame_coherence",
    "compute_composition_alignment",
    "compute_m3_cross_layer_alignment",
    "compute_m4_nonlinear_folding",
    "compute_m4_module",
    "compute_matrix_htsr_baselines",
    "compute_htsr_baselines",
    "legacy_table2_score",
    "compute_table2_structural_score",
    "compute_continuous_structural_score",
    "diagnose_mlp",
    "diagnose_resmlp",
    "diagnose_transformer",
    "diagnose_model",
    "diagnose_recurrent_stability",
    "TrainingHealthProbe",
]
