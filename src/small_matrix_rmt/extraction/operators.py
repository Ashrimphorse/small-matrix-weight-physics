"""Post-Hoc Concept Extraction & Weight-Space Superposition Composition Operators.

100% domain-neutral mathematical operator library implementing post-hoc concept extraction specifications:
  - Pillar 1 (Engine A): GrassmannCore-ProjMean / SpecGram, Free-Probability bulk edge
    (Voiculescu R-transform), sequential DeflatedNull, Proj & ETF compilation modes,
    and mandatory baselines (NaiveAvg, raw SVD(NaiveAvg), fair SVD(NaiveAvg)-Proj,
    AlignCore via small_matrix_rmt.gauge.align_networks_gauge trunk_only=True).
  - Pillar 2 (Theorem 2e): Off-diagonal-centered zero-diagonal Gram overlap (exact
    E_Pi = 0) and continuous traceless Gram overlap (exact symmetric Schur variance
    2 / ((d-1)(d+2)) + Haar-O(d) MC for non-symmetric pullbacks K_QK, K_VO).
  - Pillar 1 & 3 (Engine B & Depth Localizer): Weight-Anchored adaptive probe sigma,
    dual Kettenring-MAXVAR CCA, RepCore-Proj / RepCore-Distill (zero real data), and
    Theorem 3b PR-CondRepCore (active-PR block-restricted Haar null + linear
    residualization) for MLPs, Pre-RMSNorm ResMLPs, and 2L Transformers.
  - Pillar 4 (Composition): Regime I DirectSum_2r / DirectSum_r / Rotated_Ortho_Q /
    TaskArith; Regime II Chordal Welch bound, theoretical ETF SNR, alternating
    Stiefel + Tight-Frame ETF-Comp, Iso-C (Marczak et al., ICML 2025), RandOrtho,
    and NaiveTA.
  - Statistical & norm-matching guardrails: full_tensor_norm_match, exact_signed_auroc,
    loso_interior_peak_test, stratified_permutation_spearman, empirical_joint_bayes.

All spectral, gauge, and CCA math executes strictly in float64 with finite JSON-safe
outputs (no NaN/Inf). Probe forward passes and distillation support CUDA (RTX 4080).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import adapters as _adapters
from .. import gauge as _gauge

__all__ = [
    # Pillar 1: Engine A & baselines
    "free_prob_bulk_edge",
    "participation_ratio",
    "gavish_donoho_rank",
    "grassmann_proj_mean",
    "grassmann_spec_gram",
    "compile_proj_core",
    "compile_etf_core",
    "naive_avg_baseline",
    "svd_naive_avg_raw",
    "svd_naive_avg_proj",
    "align_core_baseline",
    "subspace_overlap",
    # Pillar 2: Theorem 2e zero-diagonal Gram gates
    "zero_diag_off_gram_overlap",
    "zero_diag_trace_gram_overlap",
    "compute_transformer_pullbacks",
    # Pillar 1 & 3: Engine B & PR-CondRepCore
    "ProjectedTrunkMLP",
    "adaptive_probe_sigma",
    "repcore_maxvar_cca",
    "repcore_proj",
    "repcore_distill",
    "pr_cond_repcore_localize",
    # Pillar 4: Zero-retraining composition
    "allocate_family_quotas",
    "compose_direct_sum_2r",
    "compose_direct_sum_r",
    "compose_rotated_ortho_q",
    "compose_task_arith",
    "chordal_welch_bound",
    "theoretical_snr_etf",
    "compose_grassmann_etf",
    "compose_iso_c",
    "compose_rand_ortho",
    "compose_naive_ta",
    "spectral_kappa2",
    # Statistical & norm-matching guardrails
    "full_tensor_norm_match",
    "exact_signed_auroc",
    "loso_interior_peak_test",
    "stratified_permutation_spearman",
    "empirical_joint_bayes",
    "to_json_safe",
]

ArrayLike = Union[np.ndarray, torch.Tensor]
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Internal helpers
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


def _act_np(x: np.ndarray, act_name: Optional[str], neg_slope: float = 0.01) -> np.ndarray:
    if act_name is None or act_name == "identity":
        return x
    name = act_name.lower()
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "leaky_relu":
        return np.where(x >= 0.0, x, neg_slope * x)
    if name == "gelu":
        # Exact error-function GELU matching torch.nn.functional.gelu(approximate="none")
        from scipy.special import erf

        return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))
    if name == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))
    if name == "tanh":
        return np.tanh(x)
    raise ValueError(f"Unsupported activation: {act_name!r}")


def _rmsnorm_np(x: np.ndarray, weight: Optional[np.ndarray] = None, eps: float = 1e-8) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    if weight is not None:
        y = y * weight
    return y


def _get_rmsnorm_params(mod: nn.Module) -> Tuple[Optional[np.ndarray], float]:
    eps = float(getattr(mod, "eps", 1e-8))
    w = getattr(mod, "weight", None)
    w_np = _to_f64_np(w) if w is not None else None
    return w_np, eps


def _prepare_unit_layer1_list(
    W_list: Sequence[Union[ArrayLike, nn.Module]],
    canonical_balance: bool = False,
    bias_list: Optional[Sequence[Optional[ArrayLike]]] = None,
) -> List[np.ndarray]:
    """Convert Layer-1 matrices/models to unit-Frobenius float64 matrices.

    If elements are ``nn.Module`` instances and ``canonical_balance=True``, applies
    exact Theorem 3 ``_gauge.canonical_balance_mlp`` before taking ``W_hat[0]``.
    """
    if len(W_list) == 0:
        raise ValueError("W_list must be non-empty.")
    out: List[np.ndarray] = []
    for idx, item in enumerate(W_list):
        if isinstance(item, nn.Module):
            ws, bs, act_name, neg_slope = _adapters.extract_sequential_linear_chain(item)
            ws_np = [_to_f64_np(w) for w in ws]
            bs_np = None if bs is None else [None if b is None else _to_f64_np(b) for b in bs]
            if canonical_balance and len(ws_np) >= 2:
                cb = _gauge.canonical_balance_mlp(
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


def _resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


# ---------------------------------------------------------------------------
# Pillar 1: Engine A (GrassmannCore) & Fair Baselines
# ---------------------------------------------------------------------------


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
    """Sequential DeflatedNull rank selection on symmetric PSD matrices (§1.2)."""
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
        if mode == "gd_sv15":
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
    rank_crosscheck: Optional[Dict[str, Any]] = None
    if isinstance(r_list, str) and r_list.lower() == "gd_sv15":
        sv15_ranks = _resolve_r_list(W_hat_list, "sv15")
        diffs = [abs(a - b) for a, b in zip(ranks, sv15_ranks)]
        rank_crosscheck = {
            "gd": list(ranks),
            "sv15": list(sv15_ranks),
            "max_abs_diff": int(max(diffs)) if diffs else 0,
            "mean_abs_diff": float(np.mean(diffs)) if diffs else 0.0,
            "agreement_exact": bool(all(d == 0 for d in diffs)),
        }
    alpha_est = float(np.mean(ranks) / d_in)
    edge = free_prob_bulk_edge(M, min(max(alpha_est, 0.0), 1.0))
    lambda_plus_free = float(edge["lambda_plus"])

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
        r_hat = int(np.sum(evals > lambda_plus_free + 1e-6))
        null_means, null_stds, z_scores = [], [], []

    r_sel = r_hat if r_out is None else max(0, min(int(r_out), d_in))
    U0_hat = evecs[:, :r_sel].T.copy()  # (r_sel, d_in)
    cliff = float(evals[r_sel - 1] - evals[r_sel]) if 0 < r_sel < d_in else 0.0
    _check_finite("grassmann_proj_mean.P_bar", P_bar)

    out_dict: Dict[str, Any] = {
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
        "lambda_plus_free": lambda_plus_free,
        "discrepancy_haar_minus_free": (
            float(null_means[0] - lambda_plus_free) if (use_deflated_null and null_means) else None
        ),
    }
    if rank_crosscheck is not None:
        out_dict["rank_crosscheck"] = rank_crosscheck
    return out_dict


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


def align_core_baseline(
    models: Sequence[Any],
    n_restarts: int = 10,
    seed: int = 0,
    trunk_only: bool = True,
    bias_weight: float = 1.0,
) -> Dict[str, Any]:
    """AlignCore baseline using small_matrix_rmt.gauge.align_networks_gauge(..., trunk_only=True).

    Accepts a sequence of ``nn.Module`` MLPs OR a sequence of weight lists
    ``[W_0, W_1, ...]`` OR ``(weights, biases)`` tuples.
    """
    if len(models) < 2:
        raise ValueError("align_core_baseline requires at least 2 models.")

    chains_w: List[List[np.ndarray]] = []
    chains_b: List[Optional[List[Optional[np.ndarray]]]] = []
    ref_norms: Optional[List[float]] = None

    for idx, m in enumerate(models):
        if isinstance(m, nn.Module):
            ws, bs, _, _ = _adapters.extract_sequential_linear_chain(m)
            w_np = [_to_f64_np(w) for w in ws]
            b_np = None if bs is None else [None if b is None else _to_f64_np(b) for b in bs]
        elif isinstance(m, tuple) and len(m) == 2:
            w_np = [_to_f64_np(w) for w in m[0]]
            b_np = None if m[1] is None else [None if b is None else _to_f64_np(b) for b in m[1]]
        else:
            w_np = [_to_f64_np(w) for w in m]
            b_np = None
        chains_w.append(w_np)
        chains_b.append(b_np)
        if idx == 0:
            ref_norms = [float(np.linalg.norm(w, "fro")) for w in w_np]

    assert ref_norms is not None
    align_results: List[Dict[str, Any]] = []
    w_hat_accum: Optional[List[np.ndarray]] = None
    b_hat_accum: Optional[List[Optional[np.ndarray]]] = None
    cos_sims: List[float] = []

    for m in range(1, len(models)):
        res = _gauge.align_networks_gauge(
            chains_w[0],
            chains_w[m],
            biases_a=chains_b[0],
            biases_b=chains_b[m],
            n_restarts=n_restarts,
            seed=seed + m,
            bias_weight=bias_weight,
            trunk_only=trunk_only,
        )
        align_results.append(res)
        cos_sims.append(float(res["cosine_sim"]))
        if w_hat_accum is None:
            w_hat_accum = [np.asarray(w, dtype=np.float64).copy() for w in res["W_hat_a"]]
            b_hat_accum = (
                None
                if res["b_hat_a"] is None
                else [None if b is None else np.asarray(b, dtype=np.float64).copy() for b in res["b_hat_a"]]
            )
        for l_idx, wb in enumerate(res["W_hat_b_aligned"]):
            w_hat_accum[l_idx] = w_hat_accum[l_idx] + np.asarray(wb, dtype=np.float64)
        if b_hat_accum is not None and res["b_hat_b_aligned"] is not None:
            for l_idx, bb in enumerate(res["b_hat_b_aligned"]):
                if b_hat_accum[l_idx] is not None and bb is not None:
                    b_hat_accum[l_idx] = b_hat_accum[l_idx] + np.asarray(bb, dtype=np.float64)

    assert w_hat_accum is not None
    M = float(len(models))
    weights_avg: List[np.ndarray] = []
    for l_idx, w in enumerate(w_hat_accum):
        w_avg = w / M
        cur = float(np.linalg.norm(w_avg, "fro"))
        if cur > _EPS and ref_norms[l_idx] > _EPS:
            w_avg = w_avg * (ref_norms[l_idx] / cur)
        weights_avg.append(w_avg)

    biases_avg: Optional[List[Optional[np.ndarray]]] = None
    if b_hat_accum is not None:
        biases_avg = [None if b is None else b / M for b in b_hat_accum]

    return {
        "weights_avg": weights_avg,
        "biases_avg": biases_avg,
        "layer1_avg": weights_avg[0],
        "cosine_sims": cos_sims,
        "align_results": align_results,
    }


# ---------------------------------------------------------------------------
# Pillar 2: Theorem 2e Exact Zero-Diagonal Gram Gates
# ---------------------------------------------------------------------------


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


def zero_diag_trace_gram_overlap(
    W_a: ArrayLike,
    W_b: ArrayLike,
    symmetric: bool = True,
    n_haar: int = 128,
    seed: int = 0,
) -> Dict[str, Any]:
    """Theorem 2e continuous traceless Gram overlap (exact Schur variance if symmetric=True).

    When ``symmetric=True``: accepts either rectangular projections (d_in, d_model)
    (forming G = W W^T) or symmetric square matrices (d_in, d_in). Exact null mean = 0
    and exact variance = 2 / ((d_in - 1)(d_in + 2)) on irrep V_0.
    When ``symmetric=False``: accepts square pullback matrices (d_in, d_in) such as
    K_QK, K_VO and calibrates via exact Haar-O(d_in) Monte Carlo.
    """
    wa = _to_f64_np(W_a)
    wb = _to_f64_np(W_b)
    if wa.ndim != 2 or wb.ndim != 2:
        raise ValueError("Inputs must be 2D matrices.")

    if symmetric:
        is_sq_sym = (
            wa.shape[0] == wa.shape[1]
            and wb.shape[0] == wb.shape[1]
            and wa.shape[0] == wb.shape[0]
            and np.allclose(wa, wa.T, atol=1e-9, rtol=1e-9)
            and np.allclose(wb, wb.T, atol=1e-9, rtol=1e-9)
        )
        if is_sq_sym:
            ga, gb = wa, wb
        else:
            if wa.shape[0] != wb.shape[0]:
                raise ValueError(f"Mismatched d_in: {wa.shape} vs {wb.shape}.")
            ga = wa @ wa.T
            gb = wb @ wb.T
    else:
        if wa.shape != wb.shape or wa.shape[0] != wa.shape[1]:
            raise ValueError(f"Non-symmetric pullback mode requires matching square matrices, got {wa.shape} vs {wb.shape}.")
        ga, gb = wa, wb

    d_in = ga.shape[0]
    if d_in < 2:
        raise ValueError(f"d_in must be >= 2, got {d_in}.")

    a = ga - (float(np.trace(ga)) / d_in) * np.eye(d_in)
    b = gb - (float(np.trace(gb)) / d_in) * np.eye(d_in)
    denom = float(np.linalg.norm(a, "fro") * np.linalg.norm(b, "fro"))
    if denom <= 1e-30:
        return {
            "raw_overlap": 0.0,
            "null_mean": 0.0,
            "null_std": 0.0,
            "exact_null_var": 0.0,
            "z_gram": 0.0,
            "mc_null_mean": 0.0,
            "mc_null_std": 0.0,
            "symmetric": bool(symmetric),
        }

    raw = float(np.sum(a * b) / denom)
    exact_var = float(2.0 / ((d_in - 1) * (d_in + 2))) if symmetric else None
    mc_mean = 0.0
    mc_std = 0.0
    if n_haar > 0:
        rng = np.random.default_rng(seed)
        null_vals = np.empty(n_haar, dtype=np.float64)
        for t in range(n_haar):
            r_mat = _haar_orthogonal(d_in, rng)
            null_vals[t] = float(np.sum(a * (r_mat @ b @ r_mat.T)) / denom)
        mc_mean = float(np.mean(null_vals))
        mc_std = float(np.std(null_vals, ddof=1)) if n_haar > 1 else 0.0

    if symmetric:
        assert exact_var is not None
        null_mean = 0.0
        null_std = math.sqrt(exact_var)
        z_gram = raw / max(null_std, _EPS)
    else:
        if n_haar < 2:
            raise ValueError("Non-symmetric mode requires n_haar >= 2 for Haar-O(d_in) MC null.")
        null_mean = mc_mean
        null_std = mc_std
        z_gram = (raw - mc_mean) / max(mc_std, _EPS)

    _check_finite("zero_diag_trace_gram_overlap.z_gram", z_gram)
    return {
        "raw_overlap": raw,
        "null_mean": float(null_mean),
        "null_std": float(null_std),
        "exact_null_var": exact_var,
        "z_gram": float(z_gram),
        "mc_null_mean": mc_mean,
        "mc_null_std": mc_std,
        "symmetric": bool(symmetric),
    }


def compute_transformer_pullbacks(model: nn.Module) -> Dict[str, Any]:
    """Compute exact gauge-invariant E, K_QK^{(l,h)}, K_VO^{(l,h)} pullbacks (Thm 2e)."""
    tb = _adapters.extract_transformer_blocks(model)
    E = _to_f64_np(tb["token_embed"])
    n_heads = int(tb["n_heads"])
    d_head = int(tb["d_head"])
    k_qk: List[List[np.ndarray]] = []
    k_vo: List[List[np.ndarray]] = []
    for blk in tb["blocks"]:
        wq = _to_f64_np(blk["W_Q"])  # (n_heads, d_head, d_model)
        wk = _to_f64_np(blk["W_K"])  # (n_heads, d_head, d_model)
        wv = _to_f64_np(blk["W_V"])  # (n_heads, d_head, d_model)
        wo = _to_f64_np(blk["W_O"])  # (n_heads, d_model, d_head)
        qk_layer: List[np.ndarray] = []
        vo_layer: List[np.ndarray] = []
        for h in range(n_heads):
            m_qk = wq[h].T @ wk[h] / math.sqrt(d_head)
            m_vo = wv[h].T @ wo[h].T
            qk_layer.append(E @ m_qk @ E.T)
            vo_layer.append(E @ m_vo @ E.T)
        k_qk.append(qk_layer)
        k_vo.append(vo_layer)
    return {"E": E, "K_QK": k_qk, "K_VO": k_vo}


# ---------------------------------------------------------------------------
# Pillar 1 & 3: Engine B (RepCore) & PR-CondRepCore Localizer
# ---------------------------------------------------------------------------


def adaptive_probe_sigma(W1: ArrayLike, b1: Optional[ArrayLike] = None) -> float:
    """Weight-Anchored Adaptive probe scale mitigating negative-bias dead ReLU zones."""
    if b1 is None:
        return 1.0
    w = _to_f64_np(W1)
    b = _to_f64_np(b1).ravel()
    if b.size == 0 or w.shape[0] != b.size:
        return 1.0
    row_norms = np.maximum(np.linalg.norm(w, axis=1), _EPS)
    ratio = np.abs(b) / row_norms
    return float(max(1.0, 1.5 * float(np.median(ratio))))


def repcore_maxvar_cca(
    H_list: Sequence[ArrayLike],
    reg: float = 1e-4,
    return_functions: bool = True,
) -> Dict[str, Any]:
    """Dual Kettenring-MAXVAR multi-view CCA across M models (Def 2).

    Retains singular directions with sigma_i^2 > reg * sigma_1^2 in each centered H_m,
    concatenates Q = [Q_1, ..., Q_M], and diagonalizes C = (1/M) Q^T Q.
    """
    M = len(H_list)
    if M < 2:
        raise ValueError("repcore_maxvar_cca requires M >= 2 activation matrices.")

    q_blocks: List[np.ndarray] = []
    ranks: List[int] = []
    n_samples: Optional[int] = None

    for idx, h_raw in enumerate(H_list):
        h = _to_f64_np(h_raw)
        if h.ndim != 2:
            raise ValueError(f"Expected 2D activation matrix at index {idx}, got {h.shape}.")
        if n_samples is None:
            n_samples = h.shape[0]
        elif h.shape[0] != n_samples:
            raise ValueError("All activation matrices must share identical N probes.")
        hc = h - np.mean(h, axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(hc, full_matrices=False)
        if s.size == 0 or s[0] <= 1e-30:
            ranks.append(0)
            continue
        keep = (s * s) > (reg * (s[0] * s[0]))
        if not np.any(keep):
            keep[0] = True
        qm = u[:, keep]
        q_blocks.append(qm)
        ranks.append(int(qm.shape[1]))

    assert n_samples is not None
    if len(q_blocks) < 2:
        return {
            "evals": np.zeros(0, dtype=np.float64),
            "evecs": np.zeros((0, 0), dtype=np.float64),
            "psi": np.zeros((n_samples, 0), dtype=np.float64),
            "ranks": ranks,
            "C": np.zeros((0, 0), dtype=np.float64),
        }

    q_cat = np.hstack(q_blocks)  # (N, R_tot)
    c_mat = (q_cat.T @ q_cat) / float(M)
    c_mat = 0.5 * (c_mat + c_mat.T)
    evals, evecs = np.linalg.eigh(c_mat)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, 1.0)
    evecs = evecs[:, order]

    psi = np.zeros((n_samples, 0), dtype=np.float64)
    if return_functions:
        pos = evals > 1e-12
        if np.any(pos):
            scale = np.sqrt(float(n_samples) / (float(M) * evals[pos]))
            psi = (q_cat @ evecs[:, pos]) * scale[None, :]
            _check_finite("repcore_maxvar_cca.psi", psi)

    return {
        "evals": evals,
        "evecs": evecs,
        "psi": psi,
        "ranks": ranks,
        "C": c_mat,
    }


def _forward_mlp_all_hidden_np(
    weights: List[np.ndarray],
    biases: Optional[List[Optional[np.ndarray]]],
    act_name: Optional[str],
    neg_slope: float,
    Z: np.ndarray,
) -> List[np.ndarray]:
    """Return [Z, H_1, ..., H_{L-1}] in float64."""
    hs = [Z]
    h = Z
    for l_idx in range(len(weights) - 1):
        z = h @ weights[l_idx].T
        if biases is not None and biases[l_idx] is not None:
            z = z + biases[l_idx]
        h = _act_np(z, act_name, neg_slope)
        hs.append(h)
    return hs


def _ridge_top_q_cca_sq(
    X: np.ndarray,
    Y: np.ndarray,
    q: int = 4,
    ridge_frac: float = 2e-2,
) -> float:
    """Ridge-regularized mean top-q squared canonical correlation (Theorem 3b)."""
    n = X.shape[0]
    if n < 2 or X.shape[1] == 0 or Y.shape[1] == 0:
        return 0.0
    xc = X - np.mean(X, axis=0, keepdims=True)
    yc = Y - np.mean(Y, axis=0, keepdims=True)
    sxx = (xc.T @ xc) / float(n)
    syy = (yc.T @ yc) / float(n)
    sxy = (xc.T @ yc) / float(n)

    ex, vx = np.linalg.eigh(0.5 * (sxx + sxx.T))
    ey, vy = np.linalg.eigh(0.5 * (syy + syy.T))
    lx_max = float(max(ex[-1], 0.0))
    ly_max = float(max(ey[-1], 0.0))
    if lx_max <= 1e-18 or ly_max <= 1e-18:
        return 0.0
    lam_x = ridge_frac * lx_max
    lam_y = ridge_frac * ly_max
    inv_sx = (vx / np.sqrt(np.maximum(ex, 0.0) + lam_x)[None, :]) @ vx.T
    inv_sy = (vy / np.sqrt(np.maximum(ey, 0.0) + lam_y)[None, :]) @ vy.T
    t_mat = inv_sx @ sxy @ inv_sy
    rhos = np.clip(np.linalg.svd(t_mat, compute_uv=False), 0.0, 1.0)
    qq = max(1, min(int(q), rhos.size))
    return float(np.mean(rhos[:qq] ** 2))


def _joint_span_basis(H1: np.ndarray, H2: np.ndarray, eig_frac: float = 1e-3) -> np.ndarray:
    """Orthonormal basis B_{<l} for joint span(H1_centered, H2_centered)."""
    h1c = H1 - np.mean(H1, axis=0, keepdims=True)
    h2c = H2 - np.mean(H2, axis=0, keepdims=True)
    joint = np.hstack([h1c, h2c])
    u, s, _ = np.linalg.svd(joint, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-30:
        return np.zeros((H1.shape[0], 0), dtype=np.float64)
    keep = (s * s) > (eig_frac * (s[0] * s[0]))
    if not np.any(keep):
        return np.zeros((H1.shape[0], 0), dtype=np.float64)
    return u[:, keep]


def _linear_residualize(H: np.ndarray, B_prev: np.ndarray) -> np.ndarray:
    hc = H - np.mean(H, axis=0, keepdims=True)
    if B_prev.shape[1] == 0:
        return hc
    return hc - B_prev @ (B_prev.T @ hc)


def _active_pr_subspace(H_prev_c: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return (V_eff, r_eff) where r_eff = ceil(PR(H_prev_c)) (Proof A.11)."""
    d = H_prev_c.shape[1]
    _, s, vt = np.linalg.svd(H_prev_c, full_matrices=False)
    pr = participation_ratio(s, is_singular_values=True)
    r_eff = int(min(d, max(1, math.ceil(pr))))
    return vt[:r_eff, :].T.copy(), r_eff


def _select_repcore_rank_null(
    models_chains: List[Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]], Optional[str], float]],
    Z: np.ndarray,
    H_list: List[np.ndarray],
    layer_k: int,
    evals: np.ndarray,
    reg: float,
    n_null: int,
    z_stop: float,
    seed: int,
) -> Tuple[int, float, float]:
    """Theorem-4 full-trunk input-rotation null for un-residualized MAXVAR eigenvalues.

    For all layer_k >= 1, keeps model 0 fixed and rotates models m = 1..M-1 strictly at
    the input space (ws_rot = [ws[0] @ R_m] + ws[1:], R_m ~ Haar(O(d_in))) before
    forwarding through the full trunk to layer_k. (Conditional residualized layer-by-layer
    localization in ``pr_cond_repcore_localize`` retains its separate Thm 3b null.)
    """
    rng = np.random.default_rng(seed)
    M = len(models_chains)
    d_in = Z.shape[1]
    null_max = np.empty(n_null, dtype=np.float64)

    for b in range(n_null):
        h_null_list = [H_list[0]]
        for m in range(1, M):
            ws, bs, act_n, ns = models_chains[m]
            rm = _haar_orthogonal(d_in, rng)
            ws_rot = [ws[0] @ rm] + ws[1:]
            hm_null = _forward_mlp_all_hidden_np(ws_rot, bs, act_n, ns, Z)[layer_k]
            h_null_list.append(hm_null)
        ev_b = repcore_maxvar_cca(h_null_list, reg=reg, return_functions=False)["evals"]
        null_max[b] = float(ev_b[0]) if ev_b.size > 0 else 0.0

    mu = float(np.mean(null_max))
    sd = float(np.std(null_max, ddof=1)) if n_null > 1 else 0.0
    thr = mu + z_stop * max(sd, 0.01)
    r_hat = int(np.sum(evals > thr))
    return r_hat, mu, sd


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
                nm = _adapters._infer_activation_name(mod)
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


def repcore_proj(
    models: Sequence[nn.Module],
    layer_k: int,
    n_probes: int = 4096,
    reg: float = 2e-3,
    sigma_probe: Optional[float] = None,
    r_out: Optional[int] = None,
    n_null: int = 16,
    z_stop: float = 2.5,
    ridge_lam: float = 1e-3,
    seed: int = 0,
) -> Dict[str, Any]:
    """Engine B Mode B1: Closed-form canonical sub-trunk projection (zero real data).

    Returns a :class:`ProjectedTrunkMLP` under ``"proj_model"`` (and alias
    ``"model"``) holding ``Pi_A1`` as a frozen registered buffer applied directly
    to the post-activation output of Layer ``layer_k``, with Frobenius norm
    matching applied to ``linears[layer_k].weight`` so ``||W_next Pi_A1||_F``
    equals the original ``||W_next||_F``.

    Note:
        Stage 2a/2b evaluation (``results/stage2a/p5_repcore.json`` and
        ``results/stage2b/stage2b_p5b.json``) used the pre-fix folded projection
        (multiplying ``Pi_A1`` into ``linears[layer_k]``), which downstream
        evaluation reset via ``reset_parameters()`` on layers ``>= layer_k`` —
        making ``RepCore-Proj_k2`` identical to ``B1_only_k2``. Package
        ``v0.1.0`` fixes this for external users via a frozen post-activation
        buffer that survives downstream ``linears[layer_k:]`` resets.
    """
    if len(models) < 2:
        raise ValueError("repcore_proj requires at least 2 models.")
    chains = []
    for m in models:
        ws, bs, act_n, ns = _adapters.extract_sequential_linear_chain(m)
        ws_np = [_to_f64_np(w) for w in ws]
        bs_np = None if bs is None else [None if b is None else _to_f64_np(b) for b in bs]
        chains.append((ws_np, bs_np, act_n, ns))

    n_layers = len(chains[0][0])
    if not (1 <= layer_k < n_layers):
        raise ValueError(f"layer_k must be in [1, {n_layers - 1}], got {layer_k}.")

    if sigma_probe is None:
        sigmas = [
            adaptive_probe_sigma(ws[0], None if bs is None else bs[0]) for ws, bs, _, _ in chains
        ]
        sigma_use = float(max(sigmas))
    else:
        sigma_use = float(sigma_probe)

    rng = np.random.default_rng(seed)
    d_in = chains[0][0][0].shape[1]
    Z = rng.normal(0.0, sigma_use, size=(n_probes, d_in))

    H_list = [_forward_mlp_all_hidden_np(ws, bs, act_n, ns, Z)[layer_k] for ws, bs, act_n, ns in chains]
    cca = repcore_maxvar_cca(H_list, reg=reg, return_functions=True)
    evals, psi = cca["evals"], cca["psi"]

    r_hat, null_mu, null_sd = _select_repcore_rank_null(
        chains, Z, H_list, layer_k, evals, reg=reg, n_null=n_null, z_stop=z_stop, seed=seed + 17
    )
    r_sel = r_hat if r_out is None else max(0, min(int(r_out), psi.shape[1]))
    psi_sel = psi[:, :r_sel]

    h1c = H_list[0] - np.mean(H_list[0], axis=0, keepdims=True)
    d_k = h1c.shape[1]
    if r_sel == 0:
        q_a1 = np.zeros((d_k, 0), dtype=np.float64)
        pi_a1 = np.zeros((d_k, d_k), dtype=np.float64)
    else:
        gram = h1c.T @ h1c + (ridge_lam * float(n_probes)) * np.eye(d_k)
        a1 = np.linalg.solve(gram, h1c.T @ psi_sel)
        q_a1, _ = np.linalg.qr(a1, mode="reduced")
        pi_a1 = q_a1 @ q_a1.T

    # Build projected wrapper around a deep copy of models[0] with frozen pi_a1 buffer.
    # Frobenius norm matching rescales linears[layer_k].weight so the effective projected
    # operator (W_next @ Pi_A1) matches original ||W_next||_F prior to any downstream reset,
    # while leaving pi_a1 completely immune to reset_parameters() on linears[layer_k:].
    trunk_copy = copy.deepcopy(models[0])
    linears = [mod for mod in trunk_copy.modules() if isinstance(mod, nn.Linear)]
    with torch.no_grad():
        w_next = linears[layer_k].weight
        w_next_np = _to_f64_np(w_next)
        w_proj = w_next_np @ pi_a1
        n_orig = float(np.linalg.norm(w_next_np, "fro"))
        n_proj = float(np.linalg.norm(w_proj, "fro"))
        if n_proj > _EPS and n_orig > _EPS:
            w_next.copy_(
                torch.tensor(
                    w_next_np * (n_orig / n_proj),
                    dtype=w_next.dtype,
                    device=w_next.device,
                )
            )
    proj_model = ProjectedTrunkMLP(
        trunk=trunk_copy,
        layer_k=layer_k,
        pi_a1=pi_a1,
        activation_name=(chains[0][2] or "identity"),
        negative_slope=chains[0][3],
        dtype=w_next.dtype,
        device=w_next.device,
    )

    return {
        "proj_model": proj_model,
        "model": proj_model,
        "Q_A1": q_a1,
        "Pi_A1": pi_a1,
        "psi": psi_sel,
        "evals": evals,
        "r_hat": int(r_hat),
        "r_used": int(r_sel),
        "null_mean": float(null_mu),
        "null_std": float(null_sd),
        "sigma_probe": float(sigma_use),
    }


def repcore_distill(
    models: Sequence[nn.Module],
    layer_k: int,
    template_model: Optional[nn.Module] = None,
    steps: int = 400,
    n_probes: int = 6000,
    reg: float = 2e-3,
    lr: float = 3e-3,
    batch_size: int = 512,
    sigma_probe: Optional[float] = None,
    r_out: Optional[int] = None,
    n_null: int = 16,
    z_stop: float = 2.5,
    seed: int = 0,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Engine B Mode B2: Pure-Gaussian-probe self-distillation (zero real data)."""
    if len(models) < 2:
        raise ValueError("repcore_distill requires at least 2 models.")
    dev = _resolve_device(device)
    chains = []
    for m in models:
        ws, bs, act_n, ns = _adapters.extract_sequential_linear_chain(m)
        ws_np = [_to_f64_np(w) for w in ws]
        bs_np = None if bs is None else [None if b is None else _to_f64_np(b) for b in bs]
        chains.append((ws_np, bs_np, act_n, ns))

    n_layers = len(chains[0][0])
    if not (1 <= layer_k < n_layers):
        raise ValueError(f"layer_k must be in [1, {n_layers - 1}], got {layer_k}.")

    if sigma_probe is None:
        sigmas = [
            adaptive_probe_sigma(ws[0], None if bs is None else bs[0]) for ws, bs, _, _ in chains
        ]
        sigma_use = float(max(sigmas))
    else:
        sigma_use = float(sigma_probe)

    rng = np.random.default_rng(seed)
    d_in = chains[0][0][0].shape[1]
    Z = rng.normal(0.0, sigma_use, size=(n_probes, d_in))

    H_list = [_forward_mlp_all_hidden_np(ws, bs, act_n, ns, Z)[layer_k] for ws, bs, act_n, ns in chains]
    cca = repcore_maxvar_cca(H_list, reg=reg, return_functions=True)
    evals, psi = cca["evals"], cca["psi"]

    r_hat, null_mu, null_sd = _select_repcore_rank_null(
        chains, Z, H_list, layer_k, evals, reg=reg, n_null=n_null, z_stop=z_stop, seed=seed + 31
    )
    r_sel = r_hat if r_out is None else max(0, min(int(r_out), psi.shape[1]))
    if r_sel == 0:
        # Fail-closed: return fresh clone without overwriting with zero signal
        student = copy.deepcopy(models[0] if template_model is None else template_model)
        return {
            "model": student,
            "readout_head": None,
            "distill_r2": 0.0,
            "loss_history": [],
            "evals": evals,
            "r_hat": 0,
            "r_used": 0,
            "null_mean": float(null_mu),
            "null_std": float(null_sd),
            "sigma_probe": float(sigma_use),
        }

    psi_sel = psi[:, :r_sel]
    student = copy.deepcopy(models[0] if template_model is None else template_model)
    # Reinitialize student cleanly
    torch.manual_seed(seed + 101)
    for mod in student.modules():
        if isinstance(mod, nn.Linear):
            mod.reset_parameters()
    student = student.to(dev)

    linears = [mod for mod in student.modules() if isinstance(mod, nn.Linear)]
    trunk_linears = linears[:layer_k]
    d_k = trunk_linears[-1].out_features
    act_name = chains[0][2] or "relu"
    neg_slope = chains[0][3]

    def _apply_act_torch(t: torch.Tensor) -> torch.Tensor:
        nm = act_name.lower()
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
        raise ValueError(f"Unsupported activation: {act_name!r}")

    readout = nn.Linear(d_k, r_sel, bias=True).to(dev)
    trunk_params: List[nn.Parameter] = []
    for lin in trunk_linears:
        trunk_params.extend(list(lin.parameters()))
    opt = torch.optim.AdamW(trunk_params + list(readout.parameters()), lr=lr, weight_decay=1e-4)

    z_t = torch.tensor(Z, dtype=torch.float32, device=dev)
    y_t = torch.tensor(psi_sel, dtype=torch.float32, device=dev)
    n_tot = z_t.shape[0]
    bs_use = min(int(batch_size), n_tot)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 202)
    loss_hist: List[float] = []

    student.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tot, (bs_use,), generator=gen, device=dev)
        h = z_t[idx]
        for lin in trunk_linears:
            h = _apply_act_torch(lin(h))
        pred = readout(h)
        loss = F.mse_loss(pred, y_t[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_hist.append(float(loss.item()))

    student.eval()
    readout.eval()
    with torch.no_grad():
        h = z_t
        for lin in trunk_linears:
            h = _apply_act_torch(lin(h))
        pred_all = readout(h)
        ss_res = torch.sum((pred_all - y_t) ** 2).item()
        ss_tot = torch.sum((y_t - y_t.mean(dim=0, keepdim=True)) ** 2).item()
        distill_r2 = float(1.0 - ss_res / max(ss_tot, 1e-30))

    return {
        "model": student.cpu(),
        "readout_head": readout.cpu(),
        "distill_r2": distill_r2,
        "loss_history": loss_hist,
        "evals": evals,
        "r_hat": int(r_hat),
        "r_used": int(r_sel),
        "null_mean": float(null_mu),
        "null_std": float(null_sd),
        "sigma_probe": float(sigma_use),
    }


def _pr_cond_localize_mlp(
    model_a: nn.Module,
    model_b: nn.Module,
    n_probes: int,
    n_null: int,
    z_thresh: float,
    dc_thresh: float,
    q_cca: int,
    ridge_frac: float,
    seed: int,
) -> Dict[str, Any]:
    ws_a, bs_a, act_a, ns_a = _adapters.extract_sequential_linear_chain(model_a)
    ws_b, bs_b, act_b, ns_b = _adapters.extract_sequential_linear_chain(model_b)
    wa = [_to_f64_np(w) for w in ws_a]
    wb = [_to_f64_np(w) for w in ws_b]
    ba = None if bs_a is None else [None if b is None else _to_f64_np(b) for b in bs_a]
    bb = None if bs_b is None else [None if b is None else _to_f64_np(b) for b in bs_b]
    if len(wa) != len(wb):
        raise ValueError(f"MLP depth mismatch: {len(wa)} vs {len(wb)} linear layers.")

    sigma_a = adaptive_probe_sigma(wa[0], None if ba is None else ba[0])
    sigma_b = adaptive_probe_sigma(wb[0], None if bb is None else bb[0])
    sigma_probe = max(sigma_a, sigma_b)

    rng = np.random.default_rng(seed)
    d_in = wa[0].shape[1]
    Z = rng.normal(0.0, sigma_probe, size=(n_probes, d_in))
    hs_a = _forward_mlp_all_hidden_np(wa, ba, act_a, ns_a, Z)
    hs_b = _forward_mlp_all_hidden_np(wb, bb, act_b, ns_b, Z)

    n_hid = len(wa) - 1
    c_raw_list: List[float] = []
    null_mu_list: List[float] = []
    null_sd_list: List[float] = []
    dc_list: List[float] = []
    z_list: List[float] = []
    r_eff_list: List[int] = []

    for l in range(1, n_hid + 1):
        if l == 1:
            ht_a = hs_a[1] - np.mean(hs_a[1], axis=0, keepdims=True)
            ht_b = hs_b[1] - np.mean(hs_b[1], axis=0, keepdims=True)
            c_obs = _ridge_top_q_cca_sq(ht_a, ht_b, q=q_cca, ridge_frac=ridge_frac)
            null_vals = np.empty(n_null, dtype=np.float64)
            w1_b = wb[0]
            b1_b = None if bb is None else bb[0]
            for j in range(n_null):
                r_mat = _haar_orthogonal(d_in, rng)
                z_lin = Z @ (w1_b @ r_mat).T
                if b1_b is not None:
                    z_lin = z_lin + b1_b
                hb_n = _act_np(z_lin, act_b, ns_b)
                null_vals[j] = _ridge_top_q_cca_sq(ht_a, hb_n, q=q_cca, ridge_frac=ridge_frac)
            r_eff_list.append(d_in)
        else:
            b_prev = _joint_span_basis(hs_a[l - 1], hs_b[l - 1], eig_frac=1e-3)
            ht_a = _linear_residualize(hs_a[l], b_prev)
            ht_b = _linear_residualize(hs_b[l], b_prev)
            c_obs = _ridge_top_q_cca_sq(ht_a, ht_b, q=q_cca, ridge_frac=ridge_frac)

            h_prev_b = hs_b[l - 1]
            v_eff, r_eff = _active_pr_subspace(h_prev_b - np.mean(h_prev_b, axis=0, keepdims=True))
            r_eff_list.append(r_eff)
            wl_b = wb[l - 1]
            bl_b = None if bb is None else bb[l - 1]
            wl_v = wl_b @ v_eff
            wl_perp = wl_b - wl_v @ v_eff.T
            hp_v = h_prev_b @ v_eff
            perp_lin = h_prev_b @ wl_perp.T
            if bl_b is not None:
                perp_lin = perp_lin + bl_b

            null_vals = np.empty(n_null, dtype=np.float64)
            for j in range(n_null):
                qb = _haar_orthogonal(r_eff, rng)
                z_lin = hp_v @ (wl_v @ qb).T + perp_lin
                hb_n = _act_np(z_lin, act_b, ns_b)
                ht_bn = _linear_residualize(hb_n, b_prev)
                null_vals[j] = _ridge_top_q_cca_sq(ht_a, ht_bn, q=q_cca, ridge_frac=ridge_frac)

        mu = float(np.mean(null_vals))
        sd = float(np.std(null_vals, ddof=1)) if n_null > 1 else 0.0
        dc = c_obs - mu
        z = dc / max(sd, 0.015)
        c_raw_list.append(float(c_obs))
        null_mu_list.append(mu)
        null_sd_list.append(sd)
        dc_list.append(float(dc))
        z_list.append(float(z))

    k_star = 0
    for idx in range(n_hid):
        if z_list[idx] > z_thresh and dc_list[idx] > dc_thresh:
            k_star = idx + 1
        else:
            break

    return {
        "k_star_pred": int(k_star),
        "z_cond_per_layer": z_list,
        "delta_c_per_layer": dc_list,
        "c_raw_per_layer": c_raw_list,
        "null_mean_per_layer": null_mu_list,
        "null_std_per_layer": null_sd_list,
        "r_eff_per_layer": r_eff_list,
        "sigma_probe": float(sigma_probe),
        "arch": "mlp",
    }


def _forward_resmlp_states_np(model: nn.Module, Z: np.ndarray) -> Dict[str, Any]:
    rb = _adapters.extract_resmlp_blocks(model)
    w_in = _to_f64_np(rb["W_in"])
    b_in = None if rb["b_in"] is None else _to_f64_np(rb["b_in"])
    act_name = rb["activation"]
    neg_slope = float(rb["negative_slope"])

    h = Z @ w_in.T
    if b_in is not None:
        h = h + b_in
    states = [h]
    deltas: List[np.ndarray] = []
    norms_in: List[np.ndarray] = []
    block_params: List[Dict[str, Any]] = []

    for b_idx, blk_dict in enumerate(rb["blocks"]):
        norm_mod = model.blocks[b_idx].norm  # type: ignore[index,attr-defined]
        nw, eps = _get_rmsnorm_params(norm_mod)
        hn = _rmsnorm_np(h, nw, eps)
        w1 = _to_f64_np(blk_dict["W1"])
        b1 = None if blk_dict["b1"] is None else _to_f64_np(blk_dict["b1"])
        w2 = _to_f64_np(blk_dict["W2"])
        b2 = None if blk_dict["b2"] is None else _to_f64_np(blk_dict["b2"])
        z1 = hn @ w1.T
        if b1 is not None:
            z1 = z1 + b1
        dh = _act_np(z1, act_name, neg_slope) @ w2.T
        if b2 is not None:
            dh = dh + b2
        norms_in.append(hn)
        deltas.append(dh)
        block_params.append({"W1": w1, "b1": b1, "W2": w2, "b2": b2})
        h = h + dh
        states.append(h)

    return {
        "W_in": w_in,
        "b_in": b_in,
        "states": states,
        "deltas": deltas,
        "norms_in": norms_in,
        "block_params": block_params,
        "activation": act_name,
        "negative_slope": neg_slope,
    }


def _pr_cond_localize_resmlp(
    model_a: nn.Module,
    model_b: nn.Module,
    n_probes: int,
    n_null: int,
    z_thresh: float,
    dc_thresh: float,
    q_cca: int,
    ridge_frac: float,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rb_a = _adapters.extract_resmlp_blocks(model_a)
    d_in = int(rb_a["d_in"])
    Z = rng.normal(0.0, 1.0, size=(n_probes, d_in))

    sa = _forward_resmlp_states_np(model_a, Z)
    sb = _forward_resmlp_states_np(model_b, Z)
    n_blocks = len(sa["block_params"])
    if n_blocks != len(sb["block_params"]):
        raise ValueError("ResMLP block count mismatch.")

    c_raw_list: List[float] = []
    null_mu_list: List[float] = []
    null_sd_list: List[float] = []
    dc_list: List[float] = []
    z_list: List[float] = []
    r_eff_list: List[int] = []

    # Layer 1 (linear in_proj): Theorem 2e exact traceless Gram gate avoids
    # unconstrained O(d_model) CCA/Procrustes saturation when d_in <= d_model!
    g1 = zero_diag_trace_gram_overlap(sa["W_in"].T, sb["W_in"].T, symmetric=True, n_haar=max(n_null, 128), seed=seed)
    c_raw_list.append(float(g1["raw_overlap"]))
    null_mu_list.append(float(g1["null_mean"]))
    null_sd_list.append(float(g1["null_std"]))
    dc_list.append(float(g1["raw_overlap"] - g1["null_mean"]))
    z_list.append(float(g1["z_gram"]))
    r_eff_list.append(d_in)

    # Blocks 0..n_blocks-1 (residual-branch delta residualized vs h_{prev})
    act_b = sb["activation"]
    ns_b = sb["negative_slope"]
    for b_idx in range(n_blocks):
        b_prev = _joint_span_basis(sa["states"][b_idx], sb["states"][b_idx], eig_frac=1e-3)
        ht_a = _linear_residualize(sa["deltas"][b_idx], b_prev)
        ht_b = _linear_residualize(sb["deltas"][b_idx], b_prev)
        c_obs = _ridge_top_q_cca_sq(ht_a, ht_b, q=q_cca, ridge_frac=ridge_frac)

        hn_b = sb["norms_in"][b_idx]
        v_eff, r_eff = _active_pr_subspace(hn_b - np.mean(hn_b, axis=0, keepdims=True))
        r_eff_list.append(r_eff)
        bp = sb["block_params"][b_idx]
        w1, b1, w2, b2 = bp["W1"], bp["b1"], bp["W2"], bp["b2"]
        w1_v = w1 @ v_eff
        w1_perp = w1 - w1_v @ v_eff.T
        hn_v = hn_b @ v_eff
        perp_lin = hn_b @ w1_perp.T
        if b1 is not None:
            perp_lin = perp_lin + b1

        null_vals = np.empty(n_null, dtype=np.float64)
        for j in range(n_null):
            qb = _haar_orthogonal(r_eff, rng)
            z1 = hn_v @ (w1_v @ qb).T + perp_lin
            dh_n = _act_np(z1, act_b, ns_b) @ w2.T
            if b2 is not None:
                dh_n = dh_n + b2
            ht_bn = _linear_residualize(dh_n, b_prev)
            null_vals[j] = _ridge_top_q_cca_sq(ht_a, ht_bn, q=q_cca, ridge_frac=ridge_frac)

        mu = float(np.mean(null_vals))
        sd = float(np.std(null_vals, ddof=1)) if n_null > 1 else 0.0
        dc = c_obs - mu
        z = dc / max(sd, 0.015)
        c_raw_list.append(float(c_obs))
        null_mu_list.append(mu)
        null_sd_list.append(sd)
        dc_list.append(float(dc))
        z_list.append(float(z))

    k_star = 0
    for idx in range(len(z_list)):
        if z_list[idx] > z_thresh and dc_list[idx] > dc_thresh:
            k_star = idx + 1
        else:
            break

    return {
        "k_star_pred": int(k_star),
        "z_cond_per_layer": z_list,
        "delta_c_per_layer": dc_list,
        "c_raw_per_layer": c_raw_list,
        "null_mean_per_layer": null_mu_list,
        "null_std_per_layer": null_sd_list,
        "r_eff_per_layer": r_eff_list,
        "sigma_probe": 1.0,
        "arch": "resmlp",
    }


def _attn_block_np(
    x: np.ndarray,
    blk_dict: Dict[str, Any],
    n1_w: Optional[np.ndarray],
    n1_eps: float,
    n2_w: Optional[np.ndarray],
    n2_eps: float,
    n_heads: int,
    d_head: int,
    causal: bool,
    act_name: str,
    neg_slope: float,
    q_rot_attn: Optional[np.ndarray] = None,
    q_rot_ff: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact Pre-RMSNorm Transformer block forward in float64 returning delta_h = h_out - x."""
    bsz, seq_len, d_model = x.shape
    hn = _rmsnorm_np(x, n1_w, n1_eps)
    hn_attn = hn if q_rot_attn is None else (hn @ q_rot_attn.T)

    wq_3d = _to_f64_np(blk_dict["W_Q"])  # (n_heads, d_head, d_model)
    wk_3d = _to_f64_np(blk_dict["W_K"])  # (n_heads, d_head, d_model)
    wv_3d = _to_f64_np(blk_dict["W_V"])  # (n_heads, d_head, d_model)
    wo_3d = _to_f64_np(blk_dict["W_O"])  # (n_heads, d_model, d_head)
    wq = wq_3d.reshape(n_heads * d_head, d_model)
    wk = wk_3d.reshape(n_heads * d_head, d_model)
    wv = wv_3d.reshape(n_heads * d_head, d_model)
    wo = np.concatenate([wo_3d[h] for h in range(n_heads)], axis=1)  # (d_model, n_heads * d_head)
    bq = None if blk_dict.get("b_Q") is None else _to_f64_np(blk_dict["b_Q"]).reshape(-1)
    bk = None if blk_dict.get("b_K") is None else _to_f64_np(blk_dict["b_K"]).reshape(-1)
    bv = None if blk_dict.get("b_V") is None else _to_f64_np(blk_dict["b_V"]).reshape(-1)
    bo = None if blk_dict.get("b_O") is None else _to_f64_np(blk_dict["b_O"]).reshape(-1)

    q = hn_attn @ wq.T + (0.0 if bq is None else bq)
    k = hn_attn @ wk.T + (0.0 if bk is None else bk)
    v = hn_attn @ wv.T + (0.0 if bv is None else bv)

    q = q.reshape(bsz, seq_len, n_heads, d_head).transpose(0, 2, 1, 3)
    k = k.reshape(bsz, seq_len, n_heads, d_head).transpose(0, 2, 1, 3)
    v = v.reshape(bsz, seq_len, n_heads, d_head).transpose(0, 2, 1, 3)

    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / math.sqrt(d_head)
    if causal:
        mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(mask[None, None, :, :], -1e9, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    ctx = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, d_model)
    attn_out = ctx @ wo.T + (0.0 if bo is None else bo)
    x_mid = x + attn_out

    hf = _rmsnorm_np(x_mid, n2_w, n2_eps)
    hf_in = hf if q_rot_ff is None else (hf @ q_rot_ff.T)
    w1 = _to_f64_np(blk_dict["W_ff1"])
    w2 = _to_f64_np(blk_dict["W_ff2"])
    b1 = None if blk_dict.get("b_ff1") is None else _to_f64_np(blk_dict["b_ff1"])
    b2 = None if blk_dict.get("b_ff2") is None else _to_f64_np(blk_dict["b_ff2"])
    ff_h = _act_np(hf_in @ w1.T + (0.0 if b1 is None else b1), act_name, neg_slope)
    ff_out = ff_h @ w2.T + (0.0 if b2 is None else b2)
    return attn_out + ff_out


def _pr_cond_localize_transformer(
    model_a: nn.Module,
    model_b: nn.Module,
    n_probes: int,
    n_null: int,
    z_thresh: float,
    dc_thresh: float,
    q_cca: int,
    ridge_frac: float,
    seed: int,
    seq_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Token-probe PR-CondRepCore + Theorem 2e Gram gate for SmallTransformer."""
    rng = np.random.default_rng(seed)
    tb_a = _adapters.extract_transformer_blocks(model_a)
    tb_b = _adapters.extract_transformer_blocks(model_b)

    vocab_size = int(tb_a["vocab_size"])
    n_layers = int(tb_a["n_layers"])
    n_heads = int(tb_a["n_heads"])
    d_head = int(tb_a["d_head"])
    causal = bool(getattr(model_a, "causal", False))
    pool = str(getattr(model_a, "pool", "last"))
    use_pos = bool(getattr(model_a, "use_pos_embed", True))

    e_a = _to_f64_np(tb_a["token_embed"])
    e_b = _to_f64_np(tb_b["token_embed"])
    pos_a = None if (tb_a["pos_embed"] is None or not use_pos) else _to_f64_np(tb_a["pos_embed"])
    pos_b = None if (tb_b["pos_embed"] is None or not use_pos) else _to_f64_np(tb_b["pos_embed"])

    if seq_len is None:
        max_sl = pos_a.shape[0] if pos_a is not None else 2
        seq_len_use = 2 if max_sl >= 2 else 1
    else:
        seq_len_use = int(seq_len)

    if seq_len_use == 2 and vocab_size * vocab_size <= n_probes:
        a_tok = np.repeat(np.arange(vocab_size), vocab_size)
        b_tok = np.tile(np.arange(vocab_size), vocab_size)
        tokens = np.stack([a_tok, b_tok], axis=1)
    else:
        n_tok = min(n_probes, 1024)
        tokens = rng.integers(0, vocab_size, size=(n_tok, seq_len_use))

    def _pool_seq(h: np.ndarray) -> np.ndarray:
        return h.mean(axis=1) if pool == "mean" else h[:, -1, :]

    def _embed(e_mat: np.ndarray, pos_mat: Optional[np.ndarray]) -> np.ndarray:
        x = e_mat[tokens]
        if pos_mat is not None:
            x = x + pos_mat[:seq_len_use][None, :, :]
        return x

    c_raw_list: List[float] = []
    null_mu_list: List[float] = []
    null_sd_list: List[float] = []
    dc_list: List[float] = []
    z_list: List[float] = []
    r_eff_list: List[int] = []

    # Layer 1: Theorem 2e exact off-diagonal-centered zero-diagonal Gram gate!
    g1 = zero_diag_off_gram_overlap(e_a, e_b, n_perm=max(n_null, 128), seed=seed)
    c_raw_list.append(float(g1["raw_overlap"]))
    null_mu_list.append(float(g1["exact_null_mean"]))
    null_sd_list.append(float(g1["null_std"]))
    dc_list.append(float(g1["raw_overlap"] - g1["exact_null_mean"]))
    z_list.append(float(g1["z_gram"]))
    r_eff_list.append(vocab_size - 1)

    xa = _embed(e_a, pos_a)
    xb = _embed(e_b, pos_b)

    for l_idx in range(n_layers):
        n1_a, n1_eps_a = _get_rmsnorm_params(model_a.blocks[l_idx].norm1)  # type: ignore[index,attr-defined]
        n2_a, n2_eps_a = _get_rmsnorm_params(model_a.blocks[l_idx].norm2)  # type: ignore[index,attr-defined]
        n1_b, n1_eps_b = _get_rmsnorm_params(model_b.blocks[l_idx].norm1)  # type: ignore[index,attr-defined]
        n2_b, n2_eps_b = _get_rmsnorm_params(model_b.blocks[l_idx].norm2)  # type: ignore[index,attr-defined]

        dh_a = _attn_block_np(
            xa, tb_a["blocks"][l_idx], n1_a, n1_eps_a, n2_a, n2_eps_a,
            n_heads, d_head, causal, tb_a["activation"], float(tb_a["negative_slope"]),
        )
        dh_b = _attn_block_np(
            xb, tb_b["blocks"][l_idx], n1_b, n1_eps_b, n2_b, n2_eps_b,
            n_heads, d_head, causal, tb_b["activation"], float(tb_b["negative_slope"]),
        )

        prev_a_p = _pool_seq(xa)
        prev_b_p = _pool_seq(xb)
        b_prev = _joint_span_basis(prev_a_p, prev_b_p, eig_frac=1e-3)
        ht_a = _linear_residualize(_pool_seq(dh_a), b_prev)
        ht_b = _linear_residualize(_pool_seq(dh_b), b_prev)
        c_obs = _ridge_top_q_cca_sq(ht_a, ht_b, q=q_cca, ridge_frac=ridge_frac)

        # Active-PR subspace on block input norm1(xb) flattened across tokens
        hn_b = _rmsnorm_np(xb, n1_b, n1_eps_b).reshape(-1, xb.shape[-1])
        v_eff, r_eff = _active_pr_subspace(hn_b - np.mean(hn_b, axis=0, keepdims=True))
        pi_perp = np.eye(xb.shape[-1]) - v_eff @ v_eff.T
        r_eff_list.append(r_eff)

        null_vals = np.empty(n_null, dtype=np.float64)
        for j in range(n_null):
            qb = _haar_orthogonal(r_eff, rng)
            q_full = v_eff @ qb @ v_eff.T + pi_perp
            dh_bn = _attn_block_np(
                xb, tb_b["blocks"][l_idx], n1_b, n1_eps_b, n2_b, n2_eps_b,
                n_heads, d_head, causal, tb_b["activation"], float(tb_b["negative_slope"]),
                q_rot_attn=q_full, q_rot_ff=q_full,
            )
            ht_bn = _linear_residualize(_pool_seq(dh_bn), b_prev)
            null_vals[j] = _ridge_top_q_cca_sq(ht_a, ht_bn, q=q_cca, ridge_frac=ridge_frac)

        mu = float(np.mean(null_vals))
        sd = float(np.std(null_vals, ddof=1)) if n_null > 1 else 0.0
        dc = c_obs - mu
        z = dc / max(sd, 0.015)
        c_raw_list.append(float(c_obs))
        null_mu_list.append(mu)
        null_sd_list.append(sd)
        dc_list.append(float(dc))
        z_list.append(float(z))

        xa = xa + dh_a
        xb = xb + dh_b

    k_star = 0
    for idx in range(len(z_list)):
        if z_list[idx] > z_thresh and dc_list[idx] > dc_thresh:
            k_star = idx + 1
        else:
            break

    return {
        "k_star_pred": int(k_star),
        "z_cond_per_layer": z_list,
        "delta_c_per_layer": dc_list,
        "c_raw_per_layer": c_raw_list,
        "null_mean_per_layer": null_mu_list,
        "null_std_per_layer": null_sd_list,
        "r_eff_per_layer": r_eff_list,
        "sigma_probe": 0.0,
        "arch": "transformer",
        "seq_len_used": int(seq_len_use),
        "n_token_probes": int(tokens.shape[0]),
    }


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _extract_recurrent_params_np(model: nn.Module) -> Tuple[str, List[Dict[str, Optional[np.ndarray]]]]:
    sd = model.state_dict()
    cell = str(getattr(model, "cell", "gru")).lower()
    if cell not in ("gru", "rnn"):
        cell = "gru"
    n_layers = int(getattr(model, "n_layers", 0))
    if n_layers <= 0:
        idx = 0
        while any(k.endswith(f"weight_ih_l{idx}") for k in sd):
            idx += 1
        n_layers = idx
    if n_layers <= 0:
        raise ValueError("Model does not expose recurrent '*weight_ih_l0' parameters.")
    params: List[Dict[str, Optional[np.ndarray]]] = []
    for i in range(n_layers):
        k_ih = next(k for k in sd if k.endswith(f"weight_ih_l{i}"))
        prefix = k_ih[: -len(f"weight_ih_l{i}")]
        params.append(
            {
                "w_ih": _to_f64_np(sd[k_ih]),
                "w_hh": _to_f64_np(sd[f"{prefix}weight_hh_l{i}"]),
                "b_ih": _to_f64_np(sd[f"{prefix}bias_ih_l{i}"]) if f"{prefix}bias_ih_l{i}" in sd else None,
                "b_hh": _to_f64_np(sd[f"{prefix}bias_hh_l{i}"]) if f"{prefix}bias_hh_l{i}" in sd else None,
            }
        )
    return cell, params


def _run_recurrent_layer_np(
    u_seq: np.ndarray,
    lyr: Dict[str, Optional[np.ndarray]],
    cell: str,
) -> np.ndarray:
    bsz, seq_len, _ = u_seq.shape
    w_ih, w_hh = lyr["w_ih"], lyr["w_hh"]
    b_ih, b_hh = lyr["b_ih"], lyr["b_hh"]
    assert w_ih is not None and w_hh is not None
    d_hid = int(w_hh.shape[1])
    gi_seq = u_seq @ w_ih.T + (0.0 if b_ih is None else b_ih)
    h = np.zeros((bsz, d_hid), dtype=np.float64)
    out = np.empty((bsz, seq_len, d_hid), dtype=np.float64)
    for t in range(seq_len):
        gi = gi_seq[:, t, :]
        gh = h @ w_hh.T + (0.0 if b_hh is None else b_hh)
        if cell == "rnn":
            h = np.tanh(gi + gh)
        else:
            r = _sigmoid_np(gi[:, :d_hid] + gh[:, :d_hid])
            z = _sigmoid_np(gi[:, d_hid : 2 * d_hid] + gh[:, d_hid : 2 * d_hid])
            h = (1.0 - z) * np.tanh(gi[:, 2 * d_hid :] + r * gh[:, 2 * d_hid :]) + z * h
        out[:, t, :] = h
    return out


def _pr_cond_localize_temporal(
    model_a: nn.Module,
    model_b: nn.Module,
    n_probes: int,
    n_null: int,
    z_thresh: float,
    dc_thresh: float,
    q_cca: int,
    ridge_frac: float,
    seed: int,
    seq_len: Optional[int],
    probe_sequences: Optional[ArrayLike],
) -> Dict[str, Any]:
    """Theorem U6(a) causal time-constant pre-linear Active-PR Haar null for RNN/GRU trunks."""
    cell_a, params_a = _extract_recurrent_params_np(model_a)
    cell_b, params_b = _extract_recurrent_params_np(model_b)
    if len(params_a) != len(params_b):
        raise ValueError(f"Recurrent depth mismatch: {len(params_a)} vs {len(params_b)}.")
    d_in = int(params_a[0]["w_ih"].shape[1])  # type: ignore[union-attr]
    rng = np.random.default_rng(seed)

    if probe_sequences is not None:
        x_seq = _to_f64_np(probe_sequences)
        if x_seq.ndim != 3 or x_seq.shape[2] != d_in:
            raise ValueError(f"probe_sequences must have shape (B, T, {d_in}), got {x_seq.shape}.")
    else:
        t_use = 10 if seq_len is None else max(2, int(seq_len))
        b_use = max(64, int(n_probes) // t_use)
        rho = 0.75
        scale = math.sqrt(1.0 - rho * rho)
        x_seq = np.empty((b_use, t_use, d_in), dtype=np.float64)
        x_seq[:, 0, :] = rng.normal(0.0, 1.0, size=(b_use, d_in))
        for t in range(1, t_use):
            x_seq[:, t, :] = rho * x_seq[:, t - 1, :] + scale * rng.normal(0.0, 1.0, size=(b_use, d_in))

    u_a, u_b = x_seq, x_seq
    states_a: List[np.ndarray] = []
    states_b: List[np.ndarray] = []
    inputs_b: List[np.ndarray] = []
    for la, lb in zip(params_a, params_b):
        inputs_b.append(u_b)
        u_a = _run_recurrent_layer_np(u_a, la, cell_a)
        u_b = _run_recurrent_layer_np(u_b, lb, cell_b)
        states_a.append(u_a)
        states_b.append(u_b)

    c_raw_list, null_mu_list, null_sd_list = [], [], []
    dc_list, z_list, p_emp_list, r_eff_list = [], [], [], []
    n_null_use = max(1, int(n_null))
    for idx in range(len(params_b)):
        ha = states_a[idx].reshape(-1, states_a[idx].shape[-1])
        hb = states_b[idx].reshape(-1, states_b[idx].shape[-1])
        if idx == 0:
            b_prev = np.zeros((ha.shape[1], 0), dtype=np.float64)
            ht_a, ht_b = ha, hb
        else:
            pa = states_a[idx - 1].reshape(-1, states_a[idx - 1].shape[-1])
            pb = states_b[idx - 1].reshape(-1, states_b[idx - 1].shape[-1])
            b_prev = _joint_span_basis(pa, pb, eig_frac=1e-3)
            ht_a = _linear_residualize(ha, b_prev)
            ht_b = _linear_residualize(hb, b_prev)
        c_obs = _ridge_top_q_cca_sq(ht_a, ht_b, q=q_cca, ridge_frac=ridge_frac)

        in_b = inputs_b[idx]
        in_flat = in_b.reshape(-1, in_b.shape[-1])
        v_eff, r_eff = _active_pr_subspace(in_flat - np.mean(in_flat, axis=0, keepdims=True))
        r_eff_list.append(int(r_eff))
        pi_perp = np.eye(in_b.shape[-1], dtype=np.float64) - v_eff @ v_eff.T

        null_vals = np.empty(n_null_use, dtype=np.float64)
        for j in range(n_null_use):
            # Time-constant pre-linear orthogonal rotation R_q in O(d_{l-1})
            q_rot = _haar_orthogonal(r_eff, rng)
            r_full = v_eff @ q_rot @ v_eff.T + pi_perp
            in_rot = in_b @ r_full.T
            hb_n = _run_recurrent_layer_np(in_rot, params_b[idx], cell_b).reshape(-1, hb.shape[1])
            ht_bn = hb_n if idx == 0 else _linear_residualize(hb_n, b_prev)
            null_vals[j] = _ridge_top_q_cca_sq(ht_a, ht_bn, q=q_cca, ridge_frac=ridge_frac)

        mu = float(np.mean(null_vals))
        sd = float(np.std(null_vals, ddof=1)) if n_null_use > 1 else 0.0
        dc = float(c_obs - mu)
        z = float(dc / max(sd, 0.015))
        p_emp = float((1 + int(np.sum(null_vals >= c_obs))) / (n_null_use + 1))
        c_raw_list.append(float(c_obs))
        null_mu_list.append(mu)
        null_sd_list.append(sd)
        dc_list.append(dc)
        z_list.append(z)
        p_emp_list.append(p_emp)

    k_star = 0
    for idx in range(len(z_list)):
        if z_list[idx] > z_thresh and dc_list[idx] > dc_thresh:
            k_star = idx + 1
        else:
            break

    return {
        "k_star_pred": int(k_star),
        "z_cond_per_layer": z_list,
        "delta_c_per_layer": dc_list,
        "c_raw_per_layer": c_raw_list,
        "null_mean_per_layer": null_mu_list,
        "null_std_per_layer": null_sd_list,
        "p_emp_per_layer": p_emp_list,
        "r_eff_per_layer": r_eff_list,
        "sigma_probe": 1.0,
        "arch": "recurrent",
    }


def pr_cond_repcore_localize(
    model_a: nn.Module,
    model_b: nn.Module,
    arch: str = "mlp",
    n_probes: int = 4096,
    n_null: int = 24,
    z_thresh: float = 2.0,
    dc_thresh: float = 0.03,
    q_cca: int = 4,
    ridge_frac: float = 2e-2,
    seed: int = 0,
    seq_len: Optional[int] = None,
    temporal_mode: bool = False,
    probe_sequences: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """Theorem 3b / U6(a) PR-CondRepCore depth-adaptive data-free concept localizer.

    Supports ``arch in {'mlp', 'resmlp', 'transformer', 'recurrent'}`` and
    ``temporal_mode=True`` for stateful GRU/RNN trunks.
    """
    a = arch.lower()
    if temporal_mode or a in ("recurrent", "gru", "rnn"):
        return _pr_cond_localize_temporal(
            model_a, model_b, n_probes, n_null, z_thresh, dc_thresh, q_cca, ridge_frac, seed,
            seq_len=seq_len, probe_sequences=probe_sequences,
        )
    if a == "mlp":
        return _pr_cond_localize_mlp(
            model_a, model_b, n_probes, n_null, z_thresh, dc_thresh, q_cca, ridge_frac, seed
        )
    if a == "resmlp":
        return _pr_cond_localize_resmlp(
            model_a, model_b, n_probes, n_null, z_thresh, dc_thresh, q_cca, ridge_frac, seed
        )
    if a == "transformer":
        return _pr_cond_localize_transformer(
            model_a, model_b, n_probes, n_null, z_thresh, dc_thresh, q_cca, ridge_frac, seed,
            seq_len=seq_len,
        )
    raise ValueError(f"Unsupported arch {arch!r}; expected 'mlp', 'resmlp', 'transformer', or 'recurrent'.")


# ---------------------------------------------------------------------------
# Pillar 4: Zero-Retraining Multi-Concept Composition Operators
# ---------------------------------------------------------------------------


def _orthonormalize_rows(U: ArrayLike) -> np.ndarray:
    u = _to_f64_np(U)
    if u.ndim != 2:
        raise ValueError(f"Expected 2D concept basis (r, d_in), got {u.shape}.")
    r = u.shape[0]
    if r == 0:
        return u
    # Preserve exact row basis when already orthonormal (avoid QR sign flips!)
    if np.linalg.norm(u @ u.T - np.eye(r), "fro") < 1e-11:
        return u
    q, r_mat = np.linalg.qr(u.T, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    return (q * signs[None, :]).T


def allocate_family_quotas(
    sv_or_W_list: Sequence[ArrayLike],
    max_total_rank: int,
    min_quota: int = 1,
) -> Dict[str, Any]:
    """Exact Theorem U8(b) minimax water-filling fair quota allocation across F families."""
    if len(sv_or_W_list) == 0:
        raise ValueError("sv_or_W_list must be non-empty.")
    r_max = int(max_total_rank)
    q_min = max(0, int(min_quota))
    p_list: List[np.ndarray] = []
    cum_list: List[np.ndarray] = []
    ranks: List[int] = []
    for item in sv_or_W_list:
        arr = _to_f64_np(item)
        if arr.ndim == 2:
            sv = np.linalg.svd(arr, compute_uv=False)
        elif arr.ndim == 1:
            sv = np.sort(np.abs(arr))[::-1]
        else:
            raise ValueError(f"Expected 1D singular values or 2D matrix, got {arr.shape}.")
        e = sv * sv
        tot = float(np.sum(e))
        p = (e / tot) if tot > 1e-30 else np.full_like(e, 1.0 / max(1, e.size))
        p_list.append(p)
        cum_list.append(np.cumsum(p))
        ranks.append(int(p.size))

    quotas = [min(q_min, r) for r in ranks]
    if sum(quotas) > r_max:
        raise ValueError(
            f"Minimum quotas sum to {sum(quotas)}, exceeding max_total_rank={r_max}."
        )
    while sum(quotas) < r_max:
        candidates = [j for j, (q, r) in enumerate(zip(quotas, ranks)) if q < r]
        if not candidates:
            break
        best_j = min(
            candidates,
            key=lambda j: (
                0.0 if quotas[j] == 0 else float(cum_list[j][quotas[j] - 1]),
                -float(p_list[j][quotas[j]]),
            ),
        )
        quotas[best_j] += 1

    caps = [0.0 if q == 0 else float(cum_list[j][q - 1]) for j, q in enumerate(quotas)]
    return {
        "quotas": quotas,
        "captured_energy_per_family": caps,
        "min_captured_energy": float(min(caps)),
        "total_allocated": int(sum(quotas)),
    }


def compose_direct_sum_2r(
    U_list: Sequence[ArrayLike],
    d_out: int,
    seed: int = 0,
    return_info: bool = False,
    quotas: Optional[Sequence[int]] = None,
    max_total_rank: Optional[int] = None,
    sv_list: Optional[Sequence[ArrayLike]] = None,
) -> Union[np.ndarray, Dict[str, Any]]:
    """Regime I exact coordinate-disjoint antithetic 2r direct-sum (Theorems 4a & U8(b))."""
    if len(U_list) == 0:
        raise ValueError("U_list must be non-empty.")
    u_orth = [_orthonormalize_rows(u) for u in U_list]
    d_in = u_orth[0].shape[1]

    quota_info: Optional[Dict[str, Any]] = None
    if quotas is not None:
        q_use = [int(max(0, min(int(q), u.shape[0]))) for q, u in zip(quotas, u_orth)]
        if len(q_use) != len(u_orth):
            raise ValueError("quotas length must match U_list length.")
        u_orth = [u[:q] for u, q in zip(u_orth, q_use)]
        quota_info = {"quotas": q_use}
    elif max_total_rank is not None:
        spec = sv_list if sv_list is not None else [np.ones(u.shape[0]) for u in u_orth]
        alloc = allocate_family_quotas(spec, max_total_rank=int(max_total_rank), min_quota=1)
        q_use = [min(q, u.shape[0]) for q, u in zip(alloc["quotas"], u_orth)]
        u_orth = [u[:q] for u, q in zip(u_orth, q_use)]
        quota_info = alloc

    r_list = [u.shape[0] for u in u_orth]
    min_req = sum(2 * r for r in r_list)
    if min_req > d_out:
        raise ValueError(f"DirectSum_2r requires d_out >= sum(2*r_a)={min_req}, got {d_out}.")

    # Distribute surplus rows evenly in pairs across blocks
    extra_pairs = (d_out - min_req) // 2
    half_sizes = [r for r in r_list]
    for i in range(extra_pairs):
        half_sizes[i % len(half_sizes)] += 1

    rng = np.random.default_rng(seed)
    w_comp = np.zeros((d_out, d_in), dtype=np.float64)
    row = 0
    q_list: List[np.ndarray] = []
    block_slices: List[Tuple[slice, slice]] = []

    for u, h in zip(u_orth, half_sizes):
        r = u.shape[0]
        q_a = _haar_stiefel(r, h, rng)  # (h, r)
        blk = (q_a @ u) / math.sqrt(2.0)
        w_comp[row : row + h, :] = blk
        w_comp[row + h : row + 2 * h, :] = -blk
        block_slices.append((slice(row, row + h), slice(row + h, row + 2 * h)))
        q_full = np.zeros((d_out, r), dtype=np.float64)
        q_full[row : row + h, :] = q_a / math.sqrt(2.0)
        q_full[row + h : row + 2 * h, :] = -q_a / math.sqrt(2.0)
        q_list.append(q_full)
        row += 2 * h

    if not return_info:
        return w_comp
    res: Dict[str, Any] = {
        "W_comp": w_comp,
        "Q_list": q_list,
        "block_slices": block_slices,
        "kappa2": spectral_kappa2(w_comp),
        "rho_lin": float(sum(r_list) / d_out),
        "rho_relu": float(min_req / d_out),
    }
    if quota_info is not None:
        res["quotas"] = quota_info["quotas"]
        # Exact subspace capture across full cross-orthogonalized row basis of w_comp
        _, sc, vtc = np.linalg.svd(w_comp, full_matrices=False)
        keep = vtc[sc > 1e-12]
        pi_comp = keep.T @ keep if keep.size > 0 else np.zeros((d_in, d_in), dtype=np.float64)
        caps = []
        for idx_f, u_orig in enumerate(U_list):
            uo = _orthonormalize_rows(u_orig)
            if sv_list is not None:
                sv = _to_f64_np(sv_list[idx_f]).ravel()[: uo.shape[0]]
                wm = sv[:, None] * uo
            else:
                wm = uo
            denom = float(np.sum(wm * wm))
            caps.append(float(np.trace(wm @ pi_comp @ wm.T) / denom) if denom > 1e-30 else 0.0)
        res["captured_energy_per_family"] = caps
        res["min_captured_energy"] = float(min(caps))
    return res


def compose_direct_sum_r(
    U_list: Sequence[ArrayLike],
    d_out: int,
    seed: int = 0,
    return_info: bool = False,
) -> Union[np.ndarray, Dict[str, Any]]:
    """Regime I half-cone ablation: disjoint r-row blocks without negated copies."""
    if len(U_list) == 0:
        raise ValueError("U_list must be non-empty.")
    u_orth = [_orthonormalize_rows(u) for u in U_list]
    d_in = u_orth[0].shape[1]
    r_list = [u.shape[0] for u in u_orth]
    min_req = sum(r_list)
    if min_req > d_out:
        raise ValueError(f"DirectSum_r requires d_out >= sum(r_a)={min_req}, got {d_out}.")

    extra = d_out - min_req
    sizes = [r for r in r_list]
    for i in range(extra):
        sizes[i % len(sizes)] += 1

    rng = np.random.default_rng(seed)
    w_comp = np.zeros((d_out, d_in), dtype=np.float64)
    row = 0
    q_list: List[np.ndarray] = []
    for u, s_sz in zip(u_orth, sizes):
        r = u.shape[0]
        q_a = _haar_stiefel(r, s_sz, rng)
        w_comp[row : row + s_sz, :] = q_a @ u
        q_full = np.zeros((d_out, r), dtype=np.float64)
        q_full[row : row + s_sz, :] = q_a
        q_list.append(q_full)
        row += s_sz

    if not return_info:
        return w_comp
    return {
        "W_comp": w_comp,
        "Q_list": q_list,
        "kappa2": spectral_kappa2(w_comp),
        "rho_lin": float(min_req / d_out),
    }


def compose_rotated_ortho_q(W_direct_sum: ArrayLike, seed: int = 0) -> np.ndarray:
    """Apply Haar O(d_out) mixing matrix exposing ReLU coordinate-mixing penalty (Thm 4a)."""
    w = _to_f64_np(W_direct_sum)
    rng = np.random.default_rng(seed)
    q_mix = _haar_orthogonal(w.shape[0], rng)
    return q_mix @ w


def compose_task_arith(
    W_list: Sequence[ArrayLike],
    scales: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Naive additive Task Arithmetic sum_a scale_a * W_a."""
    if len(W_list) == 0:
        raise ValueError("W_list must be non-empty.")
    ws = [_to_f64_np(w) for w in W_list]
    sc = [1.0] * len(ws) if scales is None else [float(s) for s in scales]
    if len(sc) != len(ws):
        raise ValueError("scales length must match W_list length.")
    out = np.zeros_like(ws[0])
    for w, s in zip(ws, sc):
        out = out + s * w
    return out


compose_naive_ta = compose_task_arith


def chordal_welch_bound(d: int, r: int, M: int) -> float:
    """Exact Conway-Hardin-Sloane chordal Welch bound r(Mr - d) / (d(M - 1)) (Thm 4b)."""
    if d <= 0 or r <= 0 or M <= 1:
        return 0.0
    if M * r <= d:
        return 0.0
    return float((r * (M * r - d)) / (d * (M - 1)))


def theoretical_snr_etf(rho: float, M: int, k_act: int) -> float:
    """Exact linear matched-filter SNR for equi-chordal tight fusion frames (Thm 4c)."""
    if k_act <= 1:
        return float("inf")
    if rho <= 1.0 + 1e-15:
        return float("inf")
    if M <= 1:
        return float("inf")
    return float((M - 1) / ((k_act - 1) * (rho - 1.0)))


def _frame_interference_stats(Q_list: List[np.ndarray], rho: float) -> Dict[str, float]:
    M = len(Q_list)
    pair_vals: List[float] = []
    for a in range(M):
        for b in range(a + 1, M):
            pair_vals.append(float(np.sum((Q_list[a].T @ Q_list[b]) ** 2)))
    s_mat = sum(q @ q.T for q in Q_list)
    d = s_mat.shape[0]
    tight_err = float(np.linalg.norm(s_mat - rho * np.eye(d), "fro"))
    iso_err = float(max(np.linalg.norm(q.T @ q - np.eye(q.shape[1]), "fro") for q in Q_list))
    return {
        "max_interf": float(max(pair_vals)) if pair_vals else 0.0,
        "min_interf": float(min(pair_vals)) if pair_vals else 0.0,
        "mean_interf": float(np.mean(pair_vals)) if pair_vals else 0.0,
        "std_interf": float(np.std(pair_vals)) if pair_vals else 0.0,
        "tightness_err": tight_err,
        "isometry_err": iso_err,
    }


def compose_grassmann_etf(
    U_list: Sequence[ArrayLike],
    d_out: int,
    n_iters: int = 400,
    seed: int = 0,
    polish_iters: int = 40,
) -> Dict[str, Any]:
    """Regime II alternating Stiefel + Tight-Frame Grassmannian ETF packing (Thms 4b-4d).

    Achieves exact tight-frame ``kappa_2 = 1.000000`` when input concept subspaces
    ``U_m`` are mutually orthogonal (otherwise ``tightness_err = 0`` holds in the
    merged span while ``kappa_2 >= 1`` reflects subspace overlap) and near-exact
    chordal Welch equality.
    """
    if len(U_list) == 0:
        raise ValueError("U_list must be non-empty.")
    u_orth = [_orthonormalize_rows(u) for u in U_list]
    M = len(u_orth)
    r = u_orth[0].shape[0]
    d_in = u_orth[0].shape[1]
    if any(u.shape != (r, d_in) for u in u_orth):
        raise ValueError("compose_grassmann_etf requires all concept bases U_a to share shape (r, d_in).")
    if r > d_out:
        raise ValueError(f"Require d_out >= r, got d_out={d_out}, r={r}.")

    rho = float(M * r) / float(d_out)
    rng = np.random.default_rng(seed)

    if rho <= 1.0:
        # Exact orthogonal placement possible
        q_big = _haar_stiefel(M * r, d_out, rng)
        q_list = [q_big[:, a * r : (a + 1) * r].copy() for a in range(M)]
        scale = 1.0 / math.sqrt(max(rho, _EPS))
        w_comp = scale * sum(q @ u for q, u in zip(q_list, u_orth))
        st = _frame_interference_stats(q_list, rho)
        return {
            "W_comp": w_comp,
            "Q_list": q_list,
            "kappa2": spectral_kappa2(w_comp),
            "welch_bound": 0.0,
            "rho_lin": rho,
            **st,
        }

    i_w = chordal_welch_bound(d_out, r, M)
    q_list = [_haar_stiefel(r, d_out, rng) for _ in range(M)]
    sqrt_rho = math.sqrt(rho)

    # Alternating minimax chordal repulsion + tight-frame polar projection
    for it in range(n_iters):
        frac = 1.0 - float(it) / max(n_iters, 1)
        eta = (0.12 * (0.05 + 0.95 * frac)) / max(1.0, float(M - 1))

        # Precompute Gram blocks for repulsion gradient
        grads = [np.zeros((d_out, r), dtype=np.float64) for _ in range(M)]
        for a in range(M):
            qa = q_list[a]
            for b in range(a + 1, M):
                qb = q_list[b]
                c_ab = qb.T @ qa  # (r, r)
                interf = float(np.sum(c_ab * c_ab))
                w_pair = 1.0 + 4.0 * max(0.0, interf - i_w)
                grads[a] = grads[a] + (4.0 * w_pair) * (qb @ c_ab)
                grads[b] = grads[b] + (4.0 * w_pair) * (qa @ c_ab.T)

        for a in range(M):
            q_list[a] = _polar_retract(q_list[a] - eta * grads[a])

        # Exact tight-frame polar projection: [Q_1, ..., Q_M] <- sqrt(rho) U V^T
        q_cat = np.hstack(q_list)
        q_tff = sqrt_rho * _polar_retract(q_cat)
        q_list = [q_tff[:, a * r : (a + 1) * r].copy() for a in range(M)]

    # Final pure alternating projection between St(r, d_out)^M and TFF(rho)
    # so both ||Q_a^T Q_a - I_r|| and ||sum Q_a Q_a^T - rho I_d|| converge to machine precision
    for _ in range(polish_iters):
        q_list = [_polar_retract(q) for q in q_list]
        q_cat = np.hstack(q_list)
        q_tff = sqrt_rho * _polar_retract(q_cat)
        q_list = [q_tff[:, a * r : (a + 1) * r].copy() for a in range(M)]

    # Project final Q_list onto exact isometries? Check tightness vs isometry:
    # q_tff already satisfies sum Q_a Q_a^T = rho I_d to ~1e-15, and after polish_iters
    # ||Q_a^T Q_a - I_r|| is typically < 1e-6 (often < 1e-10).
    w_comp = (1.0 / sqrt_rho) * sum(q @ u for q, u in zip(q_list, u_orth))
    st = _frame_interference_stats(q_list, rho)
    s_vals = np.linalg.svd(w_comp, compute_uv=False)
    sv_ratio = float(s_vals[0] / max(s_vals[-1], 1e-30))

    return {
        "W_comp": w_comp,
        "Q_list": q_list,
        "kappa2": spectral_kappa2(w_comp),
        "sv_ratio": sv_ratio,
        "welch_bound": float(i_w),
        "rho_lin": float(rho),
        **st,
    }


def compose_iso_c(
    W_list: Sequence[ArrayLike],
    scales: Optional[Sequence[float]] = None,
    return_info: bool = False,
) -> Union[np.ndarray, Dict[str, Any]]:
    """Marczak et al. (ICML 2025) Iso-C isotropic SVD whitening: sigma_i <- mean(sigma)."""
    w_sum = compose_task_arith(W_list, scales=scales)
    u, s, vt = np.linalg.svd(w_sum, full_matrices=False)
    s_bar = float(np.mean(s))
    w_iso = (u * s_bar) @ vt
    if not return_info:
        return w_iso
    return {
        "W_comp": w_iso,
        "sigma_bar": s_bar,
        "kappa2": spectral_kappa2(w_iso),
    }


def compose_rand_ortho(
    U_list: Sequence[ArrayLike],
    d_out: int,
    seed: int = 0,
    return_info: bool = False,
) -> Union[np.ndarray, Dict[str, Any]]:
    """Random Haar Stiefel superposition baseline (RandOrtho-Comp)."""
    if len(U_list) == 0:
        raise ValueError("U_list must be non-empty.")
    u_orth = [_orthonormalize_rows(u) for u in U_list]
    r_tot = sum(u.shape[0] for u in u_orth)
    rho = float(r_tot) / float(d_out)
    rng = np.random.default_rng(seed)
    q_list = [_haar_stiefel(u.shape[0], d_out, rng) for u in u_orth]
    scale = 1.0 / math.sqrt(max(rho, _EPS))
    w_comp = scale * sum(q @ u for q, u in zip(q_list, u_orth))
    if not return_info:
        return w_comp
    st = _frame_interference_stats(q_list, rho) if all(u.shape[0] == u_orth[0].shape[0] for u in u_orth) else {}
    return {
        "W_comp": w_comp,
        "Q_list": q_list,
        "kappa2": spectral_kappa2(w_comp),
        "rho_lin": rho,
        **st,
    }


# ---------------------------------------------------------------------------
# Statistical & norm-matching guardrails: Strict Statistical & Norm-Matching Utilities
# ---------------------------------------------------------------------------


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


def loso_interior_peak_test(
    acc_matrix: ArrayLike,
    keep_all_col: int = -1,
) -> Dict[str, Any]:
    """Zero-leakage Leave-One-Seed-Out (LOSO) k_emp vs Keep All paired Wilcoxon test."""
    mat = _to_f64_np(acc_matrix)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError(f"Expected 2D acc_matrix (n_seeds>=2, n_depths>=2), got {mat.shape}.")
    n_seeds, n_depths = mat.shape
    ka_idx = keep_all_col if keep_all_col >= 0 else n_depths + keep_all_col

    loso_accs = np.empty(n_seeds, dtype=np.float64)
    k_sel = np.empty(n_seeds, dtype=np.int64)
    for i in range(n_seeds):
        mask = np.ones(n_seeds, dtype=bool)
        mask[i] = False
        mean_excl = np.mean(mat[mask], axis=0)
        k_i = int(np.argmax(mean_excl))
        k_sel[i] = k_i
        loso_accs[i] = mat[i, k_i]

    keep_all_accs = mat[:, ka_idx].copy()
    diffs = loso_accs - keep_all_accs
    if np.allclose(diffs, 0.0):
        p_two, p_gt = 1.0, 1.0
    else:
        p_two = float(stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox").pvalue)
        p_gt = float(stats.wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)

    vals, counts = np.unique(k_sel, return_counts=True)
    k_mode = int(vals[int(np.argmax(counts))])
    return {
        "loso_accs": loso_accs,
        "keep_all_accs": keep_all_accs,
        "k_selected_per_seed": k_sel,
        "k_mode": k_mode,
        "diffs": diffs,
        "mean_loso": float(np.mean(loso_accs)),
        "mean_keep_all": float(np.mean(keep_all_accs)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "p_two_sided": p_two,
        "p_greater": p_gt,
    }


def _fast_pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom <= 1e-30:
        return 0.0
    return float(np.dot(xc, yc) / denom)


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
