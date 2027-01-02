"""Core Domain-Neutral Operator Library for Concept Instantiation Theory (I <-> E).

Implements Stage 2 foundations strictly in float64 with zero ``small_matrix_rmt``
and zero ``concept_extraction`` runtime dependency (bundled via MIT-licensed
`direct subpackage imports`). Incorporates both audited Stage 2 bugfixes in v0.1.0:
  - Bugfix #1: empty-split guard in ``_row_keys`` / ``make_disjoint_splits`` (``n_few == 0``).
  - Bugfix #2: exact Theorem 4b boundary ``(sqrt(2), 2 - 1/r)`` in
    ``compute_round_trip_defect`` for zero-row ``U_hat`` or zero ``W_core``.

  1. Primitive I-III Generators & Zero-Leakage Transforms:
     - make_disjoint_splits, helmert_simplex_embedding, sample_orthonormal_basis
     - generate_primitive1_dataset (R0/R1/R2/R2H/Shift_c1.5/AsymBias_0.5/R3_Radial,
       Leap-4 parity, 99.5%-Shortcut, orthogonal unseen B_new with JB <= 0.55 check)
     - rank_norm_transform, adaptive_mad_delta, log_sign_transform,
       trimmed_mse_loss, huber_loss
     - generate_zp_split, build_zp_aux_targets (strictly train-only, zero val leakage)
     - generate_ou_sequence_dataset, exact_kalman_filter_ou (strictly causal future)

  2. Geometry Cores & Reversibility Defect Metrics:
     - build_geometry_core (ETF, Proj_Iso, Proj_Aniso, ZeroPad_RankR,
       SVD_NaiveAvg_Raw, HeavyTail, HalfCone, MildSkew, Scratch; strict
       full_tensor_norm_match < 1e-6 when ref_model is provided)
     - compute_cone_metrics (mu_dead, kappa2_sub, cone_aperture, exact bounded
       delta_cone = mu_dead + (kappa2_sub - 1) / r with zero-limit 2 - 1/r)
     - compute_round_trip_defect (delta_sub, delta_cone, delta_func, composite_c025)
     - subspace_overlap_u0

  3. Two-Sided Non-Parametric Statistics & Provenance:
     - paired_wilcoxon_two_sided, mann_whitney_two_sided,
       seed_stratified_perm_spearman, sha256_file, assert_finite_json, to_json_safe

Domain Scope: 100% pure-math deep learning geometry, algebraic groups, and abstract
latent-state dynamical systems.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import extraction as _ext

__all__ = [
    # Primitives I-III & zero-leakage transforms
    "make_disjoint_splits",
    "helmert_simplex_embedding",
    "sample_orthonormal_basis",
    "generate_primitive1_dataset",
    "rank_norm_transform",
    "adaptive_mad_delta",
    "log_sign_transform",
    "trimmed_mse_loss",
    "huber_loss",
    "generate_zp_split",
    "build_zp_aux_targets",
    "generate_ou_sequence_dataset",
    "exact_kalman_filter_ou",
    # Geometry cores & reversibility defect metrics
    "build_geometry_core",
    "compute_cone_metrics",
    "compute_round_trip_defect",
    "subspace_overlap_u0",
    # Two-sided non-parametric stats & provenance
    "paired_wilcoxon_two_sided",
    "mann_whitney_two_sided",
    "seed_stratified_perm_spearman",
    "sha256_file",
    "assert_finite_json",
    "to_json_safe",
    # Direction A: Symmetry-Center Matching Law & 1-bit quotient family
    "NOISE_GEOMETRIES",
    "ONEBIT_QUOTIENTS",
    "pairwise_rank_1bit_targets",
    "pairwise_rank_1bit_loss",
    "median_sign_1bit_target",
    "angular_sector_1bit_target",
    "cyclic_parity_1bit_target",
    "select_onebit_quotient",
    # v1.1.0: Theorems U5 & U8(c)
    "CenteredETFBlock",
    "extract_orthogonal_sensitivity",
]

ArrayLike = Union[np.ndarray, torch.Tensor]
_EPS = 1e-12

PRIMITIVE1_REGIMES = (
    "R0_Clean",
    "R1_IID_HeavyTail",
    "R2_NuisMod",
    "R2H_NuisMod_Heavy",
    "Shift_c1.5",
    "AsymBias_0.5",
    "R3_Radial",
)

ZP_AUX_MODES = (
    "Continuous_SinCos_Clean",
    "Continuous_SinCos_Corrupt",
    "1Bit_Cyclic_Corrupt",
    "RandomLookup_1Bit",
    "WrongOp_Mult_1Bit",
)

GEOMETRY_MODES = (
    "ETF",
    "Proj_Iso",
    "Proj_Aniso",
    "ZeroPad_RankR",
    "SVD_NaiveAvg_Raw",
    "HeavyTail",
    "HalfCone",
    "MildSkew",
    "Scratch",
)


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
    q, _ = np.linalg.qr(arr.T, mode="reduced")
    return q.T.copy()


def _haar_stiefel_cols(r: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Q ~ Haar(St(r, d)) of shape (d, r) with Q^T Q = I_r (d >= r)."""
    if r < 0 or r > d:
        raise ValueError(f"Stiefel manifold St(r={r}, d={d}) requires 0 <= r <= d.")
    if r == 0:
        return np.zeros((d, 0), dtype=np.float64)
    g = rng.standard_normal((d, r))
    q, r_mat = np.linalg.qr(g, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _row_keys(mat: np.ndarray) -> set:
    if mat.shape[0] == 0:
        return set()
    arr = np.ascontiguousarray(mat.reshape(mat.shape[0], -1), dtype=np.float64)
    return {arr[i].tobytes() for i in range(arr.shape[0])}


def _assert_disjoint_arrays(*arrays: np.ndarray) -> None:
    seen: set = set()
    for idx, arr in enumerate(arrays):
        keys = _row_keys(arr)
        if len(keys) != arr.shape[0]:
            raise RuntimeError(f"Duplicate rows detected within split index {idx}.")
        overlap = seen.intersection(keys)
        if overlap:
            raise RuntimeError(f"Cross-split row overlap detected involving split index {idx}.")
        seen.update(keys)


def _antithetic_frame(r: int, d_hid: int, rng: np.random.Generator) -> np.ndarray:
    """Construct antithetic row frame F of shape (d_hid, r) with F^T F = I_r."""
    if d_hid >= 2 * r:
        half = d_hid // 2
        q_f = _haar_stiefel_cols(r, half, rng)
        f_anti = np.vstack([q_f, -q_f]) / math.sqrt(2.0)
        if f_anti.shape[0] < d_hid:
            pad = np.zeros((d_hid - f_anti.shape[0], r), dtype=np.float64)
            f_anti = np.vstack([f_anti, pad])
        return f_anti
    g = rng.standard_normal((d_hid, r))
    u, _, vt = np.linalg.svd(g, full_matrices=False)
    return u @ vt


def _find_first_layer1_param(model: nn.Module, layer_param_name: Optional[str] = None) -> str:
    params = dict(model.named_parameters())
    if layer_param_name is not None:
        if layer_param_name not in params:
            raise KeyError(f"Parameter {layer_param_name!r} not found in ref_model.")
        return layer_param_name
    if isinstance(model, _ext.ProjectedTrunkMLP):
        return _find_first_layer1_param(model.trunk, None)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            return f"{name}.weight" if name else "weight"
    for name, p in params.items():
        if p.ndim == 2 and p.requires_grad:
            return name
    raise ValueError("Could not locate a 2D Layer-1 weight parameter in ref_model.")


# ---------------------------------------------------------------------------
# 1. Primitive I-III Generators & Zero-Leakage Transforms
# ---------------------------------------------------------------------------


def make_disjoint_splits(
    n_tr: int,
    n_few: int,
    n_va: int,
    d_in: int,
    seed: int = 0,
    dtype: np.dtype = np.float64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly 3-way disjoint Gaussian splits (X_tr, X_few, X_va).

    No rows are shared within or across splits; uniqueness is verified via exact
    row-byte keys in float64 before optional dtype conversion.
    """
    if n_tr < 0 or n_few < 0 or n_va < 0:
        raise ValueError(f"Split sizes must be non-negative, got ({n_tr}, {n_few}, {n_va}).")
    if d_in < 1:
        raise ValueError(f"d_in must be >= 1, got {d_in}.")

    n_total = n_tr + n_few + n_va
    rng = np.random.default_rng(seed)
    x_all = rng.standard_normal((n_total, d_in)).astype(np.float64, copy=False)
    x_tr = x_all[:n_tr].copy()
    x_few = x_all[n_tr : n_tr + n_few].copy()
    x_va = x_all[n_tr + n_few :].copy()
    _assert_disjoint_arrays(x_tr, x_few, x_va)

    if np.dtype(dtype) != np.float64:
        return x_tr.astype(dtype), x_few.astype(dtype), x_va.astype(dtype)
    return x_tr, x_few, x_va


def helmert_simplex_embedding(p: int, unit_row_norm: bool = False) -> np.ndarray:
    """Construct exact cond(E) = 1.000 Helmert-Simplex embedding of shape (p, p - 1).

    Rows form a centered regular (p - 1)-simplex with sum_a E[a] = 0 and columns
    satisfy E^T E = I_{p-1} (or (p / (p - 1)) I_{p-1} when unit_row_norm=True).
    """
    if p < 2:
        raise ValueError(f"Helmert-Simplex embedding requires p >= 2, got {p}.")
    e = np.zeros((p, p - 1), dtype=np.float64)
    for j in range(1, p):
        denom = math.sqrt(float(j * (j + 1)))
        e[:j, j - 1] = 1.0 / denom
        e[j, j - 1] = -float(j) / denom
    if unit_row_norm:
        e = e * math.sqrt(float(p) / float(p - 1))
    return e


def sample_orthonormal_basis(
    r: int,
    d_in: int,
    seed: int = 0,
    exclude_basis: Optional[ArrayLike] = None,
) -> np.ndarray:
    """Sample Haar-random orthonormal row basis U of shape (r, d_in) with U U^T = I_r.

    When ``exclude_basis`` is supplied, U is constrained strictly orthogonal to its row span.
    """
    if r < 0 or d_in < 1:
        raise ValueError(f"Invalid basis dimensions (r={r}, d_in={d_in}).")
    if r == 0:
        return np.zeros((0, d_in), dtype=np.float64)

    rng = np.random.default_rng(seed)
    if exclude_basis is None:
        return _haar_stiefel_cols(r, d_in, rng).T.copy()

    ex = _to_f64_np(exclude_basis)
    if ex.ndim != 2 or ex.shape[1] != d_in:
        raise ValueError(f"exclude_basis must have shape (k, {d_in}), got {ex.shape}.")
    if ex.shape[0] == 0:
        return _haar_stiefel_cols(r, d_in, rng).T.copy()

    # Orthonormal basis for orthogonal complement of row(ex)
    _, s_ex, vt_ex = np.linalg.svd(ex, full_matrices=True)
    tol = 1e-12 * (s_ex[0] if s_ex.size > 0 else 1.0)
    rank_ex = int(np.sum(s_ex > tol))
    rem = d_in - rank_ex
    if r > rem:
        raise ValueError(
            f"Cannot sample r={r} orthogonal rows in complement of dim {rem} "
            f"(d_in={d_in}, rank_exclude={rank_ex})."
        )
    null_basis = vt_ex[rank_ex:]  # (rem, d_in)
    coeffs = _haar_stiefel_cols(r, rem, rng).T  # (r, rem)
    u = coeffs @ null_basis
    return _orthonormalize_rows(u)


def _sample_primitive1_amplitude(
    x: np.ndarray,
    v_nuis: np.ndarray,
    regime: str,
    nuis_gain: float,
    pareto_mu: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n = x.shape[0]
    if regime in ("R0_Clean", "R3_Radial"):
        return np.ones(n, dtype=np.float64)
    if regime == "R1_IID_HeavyTail":
        return 1.0 + rng.pareto(pareto_mu, size=n)
    if regime in ("R2_NuisMod", "Shift_c1.5", "AsymBias_0.5"):
        nv = x @ v_nuis.T  # (n, 2)
        return np.exp(nuis_gain * (nv[:, 0] + 0.7 * nv[:, 1]))
    if regime == "R2H_NuisMod_Heavy":
        nv = x @ v_nuis.T
        a_nuis = np.exp(nuis_gain * (nv[:, 0] + 0.7 * nv[:, 1]))
        xi_heavy = 1.0 + rng.pareto(pareto_mu, size=n)
        return a_nuis * xi_heavy
    raise ValueError(f"Unsupported Primitive I regime {regime!r}; expected one of {PRIMITIVE1_REGIMES}.")


def _apply_shortcut_to_train(
    x_tr: np.ndarray,
    b_src_tr: np.ndarray,
    u_short: np.ndarray,
    shortcut_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Adjust only the u_short coordinate of X_tr so sign(u_short^T x_tr) agrees with b_src_tr."""
    if not (0.0 <= shortcut_frac <= 1.0):
        raise ValueError(f"shortcut_frac must lie in [0, 1], got {shortcut_frac}.")
    n_tr = x_tr.shape[0]
    u = u_short.ravel()
    z_s = x_tr @ u
    signs = np.where(b_src_tr > 0.5, 1.0, -1.0)
    agree = np.zeros(n_tr, dtype=bool)
    n_agree = int(round(shortcut_frac * n_tr))
    if n_agree > 0:
        agree[rng.choice(n_tr, size=n_agree, replace=False)] = True
    flip = np.where(agree, 1.0, -1.0)
    abs_z = np.maximum(np.abs(z_s), 1e-6)
    new_z_s = abs_z * flip * signs
    out = x_tr + (new_z_s - z_s)[:, None] * u[None, :]
    return out


def generate_primitive1_dataset(
    n_tr: int = 4000,
    n_few: int = 500,
    n_va: int = 2000,
    d_in: int = 32,
    r: int = 4,
    regime: str = "R0_Clean",
    seed: int = 0,
    nuis_gain: float = 1.2,
    pareto_mu: float = 1.25,
    noise_std: float = 0.0,
    shift_c: float = 1.5,
    asym_bias: float = 0.5,
    shortcut_frac: Optional[float] = None,
    verify_jb: bool = True,
    jb_max: float = 0.55,
) -> Dict[str, Any]:
    """Generate Primitive I continuous subspace benchmark with 3-way disjoint splits.

    Supports regimes: R0_Clean, R1_IID_HeavyTail, R2_NuisMod, R2H_NuisMod_Heavy,
    Shift_c1.5, AsymBias_0.5, R3_Radial, Leap-4 parity sign(z1 z2 z3 z4),
    optional shortcut_frac (e.g. 0.995) strictly injected into X_tr along an
    orthogonal shortcut vector, and orthogonal unseen B_new verified by
    _ext.empirical_joint_bayes <= 0.55 (Lemma A.10).
    """
    if regime not in PRIMITIVE1_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {PRIMITIVE1_REGIMES}.")
    if r < 4:
        raise ValueError(f"Primitive I requires r >= 4 for bilinear pair & Leap-4 parity, got r={r}.")
    if d_in < r + 2:
        raise ValueError(f"Primitive I requires d_in >= r + 2 ({r + 2}) for 2D nuisance, got {d_in}.")

    x_tr, x_few, x_va = make_disjoint_splits(n_tr, n_few, n_va, d_in, seed=seed, dtype=np.float64)
    u0 = sample_orthonormal_basis(r, d_in, seed=seed + 101)
    v_nuis = sample_orthonormal_basis(2, d_in, seed=seed + 202, exclude_basis=u0)

    ex_sc = np.vstack([u0, v_nuis])
    u_short = (
        sample_orthonormal_basis(1, d_in, seed=seed + 303, exclude_basis=ex_sc)
        if d_in >= r + 3
        else None
    )
    u_wrong = (
        sample_orthonormal_basis(r, d_in, seed=seed + 404, exclude_basis=u0)
        if d_in >= 2 * r
        else None
    )

    def _clean_tasks(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = x @ u0.T
        f_src = z[:, 0] * z[:, 1] + z[:, 2] * z[:, 3]
        f_new = z[:, 0] * z[:, 2] - z[:, 1] * z[:, 3]
        f_leap4 = z[:, 0] * z[:, 1] * z[:, 2] * z[:, 3]
        r2_norm = np.sum(z * z, axis=1)
        return f_src, f_new, f_leap4, r2_norm

    f_src_tr, f_new_tr, f_leap4_tr, r2_tr = _clean_tasks(x_tr)
    b_src_tr = (f_src_tr > 0.0).astype(np.float64)

    if shortcut_frac is not None:
        if u_short is None:
            raise ValueError(f"shortcut_frac requires d_in >= r + 3 ({r + 3}), got d_in={d_in}.")
        rng_sc = np.random.default_rng(seed + 505)
        x_tr = _apply_shortcut_to_train(x_tr, b_src_tr, u_short, float(shortcut_frac), rng_sc)
        _assert_disjoint_arrays(x_tr, x_few, x_va)

    # Radial threshold strictly fitted on X_tr (zero leakage)
    tau_med_tr = float(np.median(r2_tr)) if n_tr > 0 else float(stats.chi2.ppf(0.5, df=r))

    splits_out: Dict[str, Dict[str, np.ndarray]] = {}
    for split_idx, (name, x) in enumerate((("tr", x_tr), ("few", x_few), ("va", x_va))):
        rng_s = np.random.default_rng(seed + 1000 + split_idx * 97)
        f_src, f_new, f_leap4, r2_norm = _clean_tasks(x)
        alpha = _sample_primitive1_amplitude(x, v_nuis, regime, nuis_gain, pareto_mu, rng_s)
        eta = (
            rng_s.normal(0.0, noise_std, size=x.shape[0])
            if noise_std > 0.0
            else np.zeros(x.shape[0], dtype=np.float64)
        )
        if regime == "Shift_c1.5":
            y = alpha * f_src + eta - float(shift_c)
        elif regime == "AsymBias_0.5":
            y = alpha * f_src + eta + float(asym_bias)
        elif regime == "R3_Radial":
            y = r2_norm - tau_med_tr + eta
        else:
            y = alpha * f_src + eta

        y_rad_pos = alpha * np.maximum(r2_norm, 1e-12)
        y_rad_centered = r2_norm - tau_med_tr
        b_src = (f_src > 0.0).astype(np.float64)
        b_new = (f_new > 0.0).astype(np.float64)
        b_leap4 = (f_leap4 > 0.0).astype(np.float64)
        b_rad = (r2_norm > tau_med_tr).astype(np.float64)
        b_obs = (y > 0.0).astype(np.float64)
        b_seed_half = ((x @ u0.T) > 0.0).astype(np.float64)
        b_seed_wrong = (
            ((x @ u_wrong.T) > 0.0).astype(np.float64)
            if u_wrong is not None
            else np.zeros((x.shape[0], 0), dtype=np.float64)
        )
        splits_out[name] = {
            "X": x,
            "y": y,
            "y_clean": f_src,
            "alpha": alpha,
            "b_obs": b_obs,
            "b_src": b_src,
            "b_new": b_new,
            "b_leap4": b_leap4,
            "b_rad": b_rad,
            "y_rad_centered": y_rad_centered,
            "y_rad_pos": y_rad_pos,
            "b_rad_pos_sign": (y_rad_pos > 0.0).astype(np.float64),
            "b_seed_halfspaces": b_seed_half,
            "b_seed_wrong": b_seed_wrong,
        }

    jb_tr = (
        float(_ext.empirical_joint_bayes([splits_out["tr"]["b_src"]], splits_out["tr"]["b_new"]))
        if n_tr > 0
        else 0.5
    )
    jb_va = (
        float(_ext.empirical_joint_bayes([splits_out["va"]["b_src"]], splits_out["va"]["b_new"]))
        if n_va > 0
        else 0.5
    )
    jb_leap4_tr = (
        float(_ext.empirical_joint_bayes([splits_out["tr"]["b_src"]], splits_out["tr"]["b_leap4"]))
        if n_tr > 0
        else 0.5
    )
    if verify_jb and n_tr >= 200 and jb_tr > jb_max:
        raise RuntimeError(
            f"Empirical Joint Bayes JB(B_new | B_src) on X_tr = {jb_tr:.4f} exceeded {jb_max}."
        )
    if verify_jb and n_va >= 200 and jb_va > jb_max:
        raise RuntimeError(
            f"Empirical Joint Bayes JB(B_new | B_src) on X_va = {jb_va:.4f} exceeded {jb_max}."
        )

    sc_agree_tr = (
        float(np.mean((x_tr @ u_short[0] > 0.0) == (splits_out["tr"]["b_src"] > 0.5)))
        if (u_short is not None and n_tr > 0)
        else None
    )
    sc_agree_va = (
        float(np.mean((x_va @ u_short[0] > 0.0) == (splits_out["va"]["b_src"] > 0.5)))
        if (u_short is not None and n_va > 0)
        else None
    )

    return {
        "X_tr": x_tr,
        "X_few": x_few,
        "X_va": x_va,
        "U0": u0,
        "V_nuis": v_nuis,
        "U_short": u_short,
        "U_wrong": u_wrong,
        "regime": regime,
        "splits": splits_out,
        "tau_med_tr": tau_med_tr,
        "jb_bnew_given_bsrc_tr": jb_tr,
        "jb_bnew_given_bsrc_va": jb_va,
        "jb_leap4_given_bsrc_tr": jb_leap4_tr,
        "shortcut_frac": shortcut_frac,
        "shortcut_agree_tr": sc_agree_tr,
        "shortcut_agree_va": sc_agree_va,
    }


def rank_norm_transform(
    y_tr: ArrayLike,
    *y_evals: ArrayLike,
    mode: str = "gaussian",
    eps: float = 1e-6,
) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
    """Train-only empirical quantile transform (zero evaluation leakage).

    Fits the sorted empirical distribution strictly on ``y_tr`` and maps every input
    array through ``y_tr``'s empirical CDF into either standard Gaussian quantiles
    (``mode='gaussian'``, Phi^{-1}) or uniform ``[-1, 1]`` (``mode='uniform'``).
    Modifying any array in ``y_evals`` leaves the fitted map and all other outputs
    bit-for-bit identical.
    """
    if mode not in ("gaussian", "uniform"):
        raise ValueError(f"mode must be 'gaussian' or 'uniform', got {mode!r}.")
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must lie in (0, 0.5), got {eps}.")

    tr_arr = _to_f64_np(y_tr)
    tr_flat = tr_arr.ravel()
    n = tr_flat.size
    if n == 0:
        raise ValueError("y_tr must be non-empty.")
    if not np.all(np.isfinite(tr_flat)):
        raise ValueError("y_tr contains non-finite values.")
    s_tr = np.sort(tr_flat)

    def _apply(arr: ArrayLike) -> np.ndarray:
        vals = _to_f64_np(arr)
        orig_shape = vals.shape
        flat = vals.ravel()
        if not np.all(np.isfinite(flat)):
            raise ValueError("Evaluation array contains non-finite values.")
        left = np.searchsorted(s_tr, flat, side="left")
        right = np.searchsorted(s_tr, flat, side="right")
        u = (0.5 * (left + right) + 0.5) / float(n + 1)
        u = np.clip(u, eps, 1.0 - eps)
        if mode == "gaussian":
            out = stats.norm.ppf(u)
        else:
            out = 2.0 * u - 1.0
        return out.reshape(orig_shape).astype(np.float64, copy=False)

    z_tr = _apply(tr_arr)
    if len(y_evals) == 0:
        return z_tr
    return (z_tr,) + tuple(_apply(ye) for ye in y_evals)


def adaptive_mad_delta(
    y_tr: ArrayLike,
    c: float = 1.345,
    floor: float = 1e-6,
    scale_normal: bool = False,
) -> float:
    """Compute Huber scale strictly on y_tr: c * MAD (default c = 1.345).

    If ``scale_normal=True``, multiplies MAD by 1.4826 for Gaussian consistency.
    """
    arr = _to_f64_np(y_tr).ravel()
    if arr.size == 0:
        raise ValueError("y_tr must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y_tr contains non-finite values.")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if scale_normal:
        mad *= 1.4826
    return float(max(float(c) * mad, float(floor)))


def log_sign_transform(y: ArrayLike, eps: float = 0.1) -> ArrayLike:
    """Smooth monotone compression sign(y) * log(1 + |y| / eps)."""
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}.")
    if isinstance(y, torch.Tensor):
        return torch.sign(y) * torch.log1p(torch.abs(y) / float(eps))
    arr = _to_f64_np(y)
    return np.sign(arr) * np.log1p(np.abs(arr) / float(eps))


def trimmed_mse_loss(
    pred: ArrayLike,
    target: ArrayLike,
    trim_frac: float = 0.05,
) -> Union[float, torch.Tensor]:
    """Mean squared error over the smallest (1 - trim_frac) fraction of residuals."""
    if not (0.0 <= trim_frac < 1.0):
        raise ValueError(f"trim_frac must lie in [0, 1), got {trim_frac}.")
    if isinstance(pred, torch.Tensor):
        tgt = target if isinstance(target, torch.Tensor) else torch.as_tensor(target, device=pred.device, dtype=pred.dtype)
        sq = (pred.reshape(-1) - tgt.reshape(-1)) ** 2
        n = sq.numel()
        if n == 0:
            raise ValueError("pred and target must be non-empty.")
        k = max(1, int(math.floor((1.0 - float(trim_frac)) * n)))
        keep, _ = torch.topk(sq, k=k, largest=False)
        return keep.mean()

    p = _to_f64_np(pred).ravel()
    t = _to_f64_np(target).ravel()
    if p.size != t.size or p.size == 0:
        raise ValueError("pred and target must be non-empty and share identical size.")
    sq = (p - t) ** 2
    k = max(1, int(math.floor((1.0 - float(trim_frac)) * sq.size)))
    keep = np.partition(sq, k - 1)[:k]
    return float(np.mean(keep))


def huber_loss(
    pred: ArrayLike,
    target: ArrayLike,
    delta: float = 1.0,
) -> Union[float, torch.Tensor]:
    """Standard Huber loss matching PyTorch F.huber_loss(..., reduction='mean')."""
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}.")
    if isinstance(pred, torch.Tensor):
        tgt = target if isinstance(target, torch.Tensor) else torch.as_tensor(target, device=pred.device, dtype=pred.dtype)
        return F.huber_loss(pred, tgt, reduction="mean", delta=float(delta))

    p = _to_f64_np(pred).ravel()
    t = _to_f64_np(target).ravel()
    if p.size != t.size or p.size == 0:
        raise ValueError("pred and target must be non-empty and share identical size.")
    abs_e = np.abs(p - t)
    d = float(delta)
    vals = np.where(abs_e <= d, 0.5 * abs_e * abs_e, d * (abs_e - 0.5 * d))
    return float(np.mean(vals))


def generate_zp_split(p: int, frac: float, seed: int = 0) -> Dict[str, Any]:
    """Generate strictly disjoint train/val split over Z_p x Z_p for (a + b) mod p."""
    if p < 3:
        raise ValueError(f"Expected prime modulus p >= 3, got {p}.")
    if not (0.0 < frac < 1.0):
        raise ValueError(f"frac must lie strictly in (0, 1), got {frac}.")
    n_total = p * p
    n_tr = int(round(frac * n_total))
    n_tr = max(1, min(n_total - 1, n_tr))

    idx_all = np.arange(n_total, dtype=np.int64)
    a_all = idx_all // p
    b_all = idx_all % p
    y_all = (a_all + b_all) % p

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    tr_idx = np.sort(perm[:n_tr])
    va_idx = np.sort(perm[n_tr:])

    if np.intersect1d(tr_idx, va_idx).size != 0:
        raise RuntimeError("Z_p train/val split is not disjoint.")
    if tr_idx.size + va_idx.size != n_total:
        raise RuntimeError("Z_p train/val split does not partition Z_p x Z_p.")

    e_helmert = helmert_simplex_embedding(p)
    return {
        "p": int(p),
        "frac": float(frac),
        "n_total": int(n_total),
        "n_tr": int(tr_idx.size),
        "n_va": int(va_idx.size),
        "a_all": a_all,
        "b_all": b_all,
        "y_all": y_all,
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "a_tr": a_all[tr_idx],
        "b_tr": b_all[tr_idx],
        "y_tr": y_all[tr_idx],
        "a_va": a_all[va_idx],
        "b_va": b_all[va_idx],
        "y_va": y_all[va_idx],
        "helmert_E": e_helmert,
    }


def _zp_sincos(vals: np.ndarray, p: int, k_freqs: Sequence[int]) -> np.ndarray:
    cols = []
    two_pi_over_p = 2.0 * math.pi / float(p)
    for k in k_freqs:
        angle = two_pi_over_p * float(k) * vals.astype(np.float64)
        cols.append(np.cos(angle))
        cols.append(np.sin(angle))
    return np.stack(cols, axis=1).astype(np.float64, copy=False)


def build_zp_aux_targets(
    split: Dict[str, Any],
    mode: str,
    k_freqs: Sequence[int] = (1, 2, 3),
    nuis_gain: float = 1.2,
    pareto_mu: float = 1.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Build strictly train-only auxiliary supervision targets for Primitive II (Z_p).

    Reads ONLY ``split['p']``, ``split['tr_idx']``, ``split['a_tr']``, ``split['b_tr']``,
    and ``split['y_tr']``. Never touches validation indices or validation labels, ensuring
    provably zero validation leakage.
    """
    if mode not in ZP_AUX_MODES:
        raise ValueError(f"Unknown Z_p aux mode {mode!r}; expected one of {ZP_AUX_MODES}.")
    if len(k_freqs) == 0:
        raise ValueError("k_freqs must be non-empty.")

    p = int(split["p"])
    tr_idx = np.asarray(split["tr_idx"], dtype=np.int64).copy()
    a_tr = np.asarray(split["a_tr"], dtype=np.int64).copy()
    b_tr = np.asarray(split["b_tr"], dtype=np.int64).copy()
    y_tr = np.asarray(split["y_tr"], dtype=np.int64).copy()
    n_tr = tr_idx.size
    if not (a_tr.size == n_tr and b_tr.size == n_tr and y_tr.size == n_tr):
        raise ValueError("Z_p train arrays must share identical length.")
    # Guard against accidental target mismatch on train split
    if not np.array_equal(y_tr, (a_tr + b_tr) % p):
        raise ValueError("split['y_tr'] does not match (a_tr + b_tr) mod p.")

    n_cols = 2 * len(k_freqs)
    rng = np.random.default_rng(seed)

    if mode == "Continuous_SinCos_Clean":
        targets = _zp_sincos(y_tr, p, k_freqs)
        alpha = np.ones(n_tr, dtype=np.float64)
        is_binary = False
    elif mode in ("Continuous_SinCos_Corrupt", "1Bit_Cyclic_Corrupt"):
        clean = _zp_sincos(y_tr, p, k_freqs)
        # Seeded per-training-row nuisance + heavy-tail amplitude scaling (never touches val!)
        nuis = rng.standard_normal(n_tr)
        xi_heavy = 1.0 + rng.pareto(pareto_mu, size=n_tr)
        alpha = np.exp(float(nuis_gain) * nuis) * xi_heavy
        corrupt = clean * alpha[:, None]
        if mode == "Continuous_SinCos_Corrupt":
            targets = corrupt
            is_binary = False
        else:
            targets = (corrupt > 0.0).astype(np.float64)
            is_binary = True
    elif mode == "RandomLookup_1Bit":
        targets = (rng.random((n_tr, n_cols)) > 0.5).astype(np.float64)
        alpha = np.ones(n_tr, dtype=np.float64)
        is_binary = True
    elif mode == "WrongOp_Mult_1Bit":
        y_mult = (a_tr * b_tr) % p
        clean_mult = _zp_sincos(y_mult, p, k_freqs)
        targets = (clean_mult > 0.0).astype(np.float64)
        alpha = np.ones(n_tr, dtype=np.float64)
        is_binary = True
    else:
        raise ValueError(f"Unhandled mode {mode!r}.")

    if targets.shape != (n_tr, n_cols):
        raise RuntimeError(f"Unexpected Z_p aux shape {targets.shape}, expected {(n_tr, n_cols)}.")
    if not np.all(np.isfinite(targets)):
        raise ValueError(f"Non-finite values produced in build_zp_aux_targets({mode!r}).")

    return {
        "mode": mode,
        "targets": targets,
        "tr_idx": tr_idx,
        "alpha_tr": alpha,
        "k_freqs": tuple(int(k) for k in k_freqs),
        "is_binary": is_binary,
        "val_leaked": False,
    }


def exact_kalman_filter_ou(
    ds_obs: ArrayLike,
    rho_v: float = 0.94,
    sigma_v: float = 0.28,
    sigma_s: float = 0.45,
) -> Dict[str, Any]:
    """Analytical Kalman filter for Primitive III persistent-drift OU sequences.

    State-space model (applied independently along each latent axis):
        v_t = rho_v * v_{t-1} + sigma_v * eps_t^{(v)}
        ds_t = v_{t-1} + sigma_s * eps_t^{(s)}

    Given observations ``ds_obs`` of shape ``(n, T, r)`` (or ``(n, T)``), returns the
    exact posterior mean ``v_hat = E[v_{T-1} | ds_obs] = E[ds_T | ds_obs]``, posterior
    variance ``P_T``, effective predictive std ``sigma_eff = sqrt(P_T + sigma_s^2)``,
    probit probability ``Phi(v_hat / sigma_eff)``, and steady-state Riccati quantities
    (matching Lemma A.11).
    """
    arr = _to_f64_np(ds_obs)
    squeeze_last = False
    if arr.ndim == 2:
        arr = arr[:, :, None]
        squeeze_last = True
    if arr.ndim != 3:
        raise ValueError(f"Expected ds_obs of shape (n, T, r) or (n, T), got {arr.shape}.")
    if abs(rho_v) >= 1.0 or sigma_v <= 0.0 or sigma_s <= 0.0:
        raise ValueError("Require |rho_v| < 1, sigma_v > 0, sigma_s > 0.")

    n, t_len, r = arr.shape
    var_v = (sigma_v * sigma_v) / (1.0 - rho_v * rho_v)
    sig_s2 = sigma_s * sigma_s
    sig_v2 = sigma_v * sigma_v
    rho2 = rho_v * rho_v

    m = np.zeros((n, r), dtype=np.float64)
    p_var = float(var_v)
    gains = np.empty(t_len, dtype=np.float64)
    for t in range(t_len):
        k_t = p_var / (p_var + sig_s2)
        gains[t] = k_t
        m_post = m + k_t * (arr[:, t, :] - m)
        p_post = (1.0 - k_t) * p_var
        m = rho_v * m_post
        p_var = rho2 * p_post + sig_v2

    # Exact steady-state Riccati root from Lemma A.11:
    # P^2 + (sig_s^2 (1 - rho^2) - sig_v^2) P - sig_v^2 sig_s^2 = 0
    b_coef = sig_s2 * (1.0 - rho2) - sig_v2
    disc = b_coef * b_coef + 4.0 * sig_v2 * sig_s2
    p_inf = 0.5 * (-b_coef + math.sqrt(disc))
    k_inf = (rho_v * p_inf) / (p_inf + sig_s2)
    r2_theory = 1.0 - p_inf / var_v
    sigma_eff = math.sqrt(p_var + sig_s2)
    prob_pos = stats.norm.cdf(m / sigma_eff)

    if squeeze_last:
        m = m[:, 0]
        prob_pos = prob_pos[:, 0]

    return {
        "v_hat": m,
        "P_T": float(p_var),
        "sigma_eff": float(sigma_eff),
        "prob_pos_next": prob_pos,
        "gains": gains,
        "var_v": float(var_v),
        "P_inf": float(p_inf),
        "K_inf": float(k_inf),
        "r2_kalman_theory": float(r2_theory),
    }


def generate_ou_sequence_dataset(
    n_tr: int = 2000,
    n_few: int = 150,
    n_va: int = 1000,
    T: int = 16,
    H: int = 8,
    burn: int = 40,
    d_in: int = 32,
    r: int = 2,
    rho_v: float = 0.94,
    sigma_v: float = 0.28,
    sigma_s: float = 0.45,
    rho_nuis: float = 0.85,
    sigma_nuis: float = 0.50,
    kappa_plus: float = 1.5,
    kappa_minus: float = 1.5,
    tau_plus: float = 0.5,
    nuis_gain: float = 1.0,
    pareto_mu: float = 1.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Generate Primitive III latent-state persistent-drift OU sequence benchmark.

    Strictly enforces causality: observed sequence ``X = x[:, burn:burn+T, :]`` never
    contains ``ds_next = ds[:, burn+T, :]`` or any future trajectory step
    ``ds[:, burn+T:burn+T+H, :]``. Returns disjoint ``(X_tr, X_few, X_va)`` plus
    per-split targets ``vT_true``, ``ds_next``, ``ds_next_corrupt``, ``asym_target``,
    ``conv_target``, ``1Bit_Axis0`` (clean & corrupt), ``1Bit_BothAxes``,
    ``WrongAxis1_1Bit``, and ``Nuisance_1Bit``.
    """
    if r < 2 or d_in <= r:
        raise ValueError(f"Primitive III requires r >= 2 and d_in > r, got (r={r}, d_in={d_in}).")
    if T < 2 or H < 1 or burn < 0:
        raise ValueError(f"Require T >= 2, H >= 1, burn >= 0; got (T={T}, H={H}, burn={burn}).")
    if abs(rho_v) >= 1.0 or abs(rho_nuis) >= 1.0:
        raise ValueError("Require stationary |rho_v| < 1 and |rho_nuis| < 1.")

    u0 = sample_orthonormal_basis(r, d_in, seed=seed + 101)
    u_perp = sample_orthonormal_basis(d_in - r, d_in, seed=seed + 202, exclude_basis=u0)
    if float(np.max(np.abs(u0 @ u_perp.T))) >= 1e-10:
        raise RuntimeError("U0 and U_perp failed orthogonality check.")

    total_len = burn + T + H
    obs_start = burn
    obs_end = burn + T
    next_idx = burn + T  # Strictly outside [burn, burn + T)
    if not (next_idx >= obs_end):
        raise AssertionError("Causal violation: ds_next index must lie strictly outside X.")

    sig_v_stat = sigma_v / math.sqrt(1.0 - rho_v * rho_v)
    sig_n_stat = sigma_nuis / math.sqrt(1.0 - rho_nuis * rho_nuis)

    def _sim_split(n: int, s_seed: int) -> Dict[str, Any]:
        rng = np.random.default_rng(s_seed)
        v = np.empty((n, total_len, r), dtype=np.float64)
        ds = np.empty((n, total_len, r), dtype=np.float64)
        nuis = np.empty((n, total_len, d_in - r), dtype=np.float64)

        v_prev = rng.normal(0.0, sig_v_stat, size=(n, r))
        n_prev = rng.normal(0.0, sig_n_stat, size=(n, d_in - r))
        for t in range(total_len):
            eps_s = rng.standard_normal((n, r))
            eps_v = rng.standard_normal((n, r))
            eps_n = rng.standard_normal((n, d_in - r))
            ds[:, t, :] = v_prev + sigma_s * eps_s
            v_cur = rho_v * v_prev + sigma_v * eps_v
            n_cur = rho_nuis * n_prev + sigma_nuis * eps_n
            v[:, t, :] = v_cur
            nuis[:, t, :] = n_cur
            v_prev = v_cur
            n_prev = n_cur

        # Observed window strictly [burn : burn + T]
        ds_obs = ds[:, obs_start:obs_end, :].copy()
        nuis_obs = nuis[:, obs_start:obs_end, :].copy()
        x_obs = np.einsum("ntr,rd->ntd", ds_obs, u0) + np.einsum("ntk,kd->ntd", nuis_obs, u_perp)

        # Strictly causal future targets at t >= burn + T
        v_t_true = v[:, obs_end - 1, :].copy()
        ds_next = ds[:, next_idx, :].copy()
        ds_future = ds[:, next_idx : next_idx + H, :].copy()
        nuis_next = nuis[:, next_idx, :].copy()

        # Verify observed projection matches ds_obs and excludes ds_next
        proj_obs = np.einsum("ntd,rd->ntr", x_obs, u0)
        if not np.allclose(proj_obs, ds_obs, atol=1e-10, rtol=0.0):
            raise AssertionError("Projected X_obs does not match latent ds_obs.")
        if np.allclose(ds_obs[:, -1, :], ds_next, atol=1e-12, rtol=0.0) and n > 0:
            raise AssertionError("Causal violation: ds_next equals final observed step.")

        cum_future = np.cumsum(ds_future, axis=1)  # (n, H, r)
        asym_target = (
            (np.max(cum_future, axis=1) > float(kappa_plus))
            & (np.min(cum_future, axis=1) > -float(kappa_minus))
        ).astype(np.float64)
        conv_target = np.maximum(cum_future[:, -1, :] - float(tau_plus), 0.0)

        # Multiplicative heavy-tail + nuisance amplitude corruption strictly on future ds_next
        n_norm = nuis_next[:, 0] / max(sig_n_stat, _EPS)
        xi_heavy = 1.0 + rng.pareto(pareto_mu, size=n)
        alpha_next = np.exp(float(nuis_gain) * n_norm) * xi_heavy
        ds_next_corrupt = alpha_next[:, None] * ds_next

        b_axis0_clean = (ds_next[:, 0] > 0.0).astype(np.float64)
        b_axis0_corrupt = (ds_next_corrupt[:, 0] > 0.0).astype(np.float64)
        if not np.array_equal(b_axis0_clean, b_axis0_corrupt):
            raise AssertionError("Scale-quotient violation: alpha_next > 0 altered 1-bit sign.")

        kf = exact_kalman_filter_ou(ds_obs, rho_v=rho_v, sigma_v=sigma_v, sigma_s=sigma_s)
        return {
            "X": x_obs,
            "ds_obs": ds_obs,
            "ds_next": ds_next,
            "ds_next_corrupt": ds_next_corrupt,
            "alpha_next": alpha_next,
            "ds_future": ds_future,
            "vT_true": v_t_true,
            "vT_kalman": kf["v_hat"],
            "asym_target": asym_target,
            "conv_target": conv_target,
            "1Bit_Axis0_Clean": b_axis0_clean,
            "1Bit_Axis0_Corrupt": b_axis0_corrupt,
            "1Bit_BothAxes": (ds_next > 0.0).astype(np.float64),
            "WrongAxis1_1Bit": (ds_next[:, 1] > 0.0).astype(np.float64),
            "Nuisance_1Bit": (nuis_next[:, 0] > 0.0).astype(np.float64),
            "kalman": kf,
        }

    tr = _sim_split(n_tr, seed + 1001)
    few = _sim_split(n_few, seed + 2002)
    va = _sim_split(n_va, seed + 3003)
    _assert_disjoint_arrays(tr["X"], few["X"], va["X"])

    return {
        "X_tr": tr["X"],
        "X_few": few["X"],
        "X_va": va["X"],
        "U0": u0,
        "U_perp": u_perp,
        "splits": {"tr": tr, "few": few, "va": va},
        "params": {
            "T": int(T),
            "H": int(H),
            "burn": int(burn),
            "d_in": int(d_in),
            "r": int(r),
            "rho_v": float(rho_v),
            "sigma_v": float(sigma_v),
            "sigma_s": float(sigma_s),
            "rho_nuis": float(rho_nuis),
            "sigma_nuis": float(sigma_nuis),
            "kappa_plus": float(kappa_plus),
            "kappa_minus": float(kappa_minus),
            "tau_plus": float(tau_plus),
            "nuis_gain": float(nuis_gain),
            "pareto_mu": float(pareto_mu),
            "obs_slice": [int(obs_start), int(obs_end)],
            "ds_next_idx": int(next_idx),
        },
        "r2_kalman_theory": tr["kalman"]["r2_kalman_theory"],
    }


# ---------------------------------------------------------------------------
# 2. Geometry Cores & Reversibility Defect Metrics
# ---------------------------------------------------------------------------


def subspace_overlap_u0(
    W_or_basis: ArrayLike,
    U0: ArrayLike,
    r: Optional[int] = None,
    rank_tol: float = 1e-12,
) -> float:
    """Subspace overlap (1/r) ||Q_w^T Q_0||_F^2 in [0, 1] matching extraction conventions.

    When ``W_or_basis`` has more rows than ``r``, extracts its top-``r`` right singular
    vectors (ignoring singular values <= rank_tol so rank-deficient or zero cores are
    never falsely inflated).
    """
    w = _to_f64_np(W_or_basis)
    u = _to_f64_np(U0)
    if w.ndim != 2 or u.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {w.shape} and {u.shape}.")
    if w.shape[1] != u.shape[1]:
        raise ValueError(f"Input dimension mismatch: {w.shape[1]} vs {u.shape[1]}.")
    if w.size == 0 or u.size == 0 or u.shape[0] == 0:
        return 0.0

    q_u, _ = np.linalg.qr(u.T, mode="reduced")  # (d_in, r_u)
    r_u = q_u.shape[1]
    r_sel = r_u if r is None else int(r)
    if r_sel <= 0:
        return 0.0

    _, s_w, vt_w = np.linalg.svd(w, full_matrices=False)
    if s_w.size == 0 or float(np.linalg.norm(w, "fro")) <= rank_tol:
        return 0.0
    n_pos = int(np.sum(s_w > rank_tol))
    k = min(r_sel, n_pos, vt_w.shape[0])
    if k == 0:
        return 0.0

    q_w = vt_w[:k].T  # (d_in, k), exact orthonormal columns
    denom = float(min(r_sel, r_u))
    ov = float(np.sum((q_w.T @ q_u) ** 2) / denom)
    return float(np.clip(ov, 0.0, 1.0))


def build_geometry_core(
    U0: ArrayLike,
    mode: str,
    d_hid: int,
    ref_model: Optional[nn.Module] = None,
    seed: int = 0,
    target_norm: Optional[Union[float, str]] = "kaiming",
    skew_ratio: float = 5.0,
    mild_skew_ratio: float = 2.0,
    aniso_ratio: float = 3.0,
    half_cone_spread: float = 0.65,
    W_ref: Optional[ArrayLike] = None,
    W_list: Optional[Sequence[Union[ArrayLike, nn.Module]]] = None,
    canonical_balance: bool = False,
    layer_param_name: Optional[str] = None,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Build norm-matched geometry core with strict disambiguation of all 9 modes.

    Explicitly separates ``ZeroPad_RankR`` ([U_0; 0], exactly r nonzero rows,
    mu_dead = 1 - 2^{-r}) from ``SVD_NaiveAvg_Raw`` (_ext.svd_naive_avg_raw, d_hid
    nonzero rows). Whenever ``ref_model`` is provided, installs the core into a
    deep copy of ``ref_model`` and enforces
    ``_ext.full_tensor_norm_match(..., strict=True, tol=1e-6)``.
    """
    if mode == "RawSVD":
        raise ValueError(
            "Ambiguous mode 'RawSVD' is forbidden; specify 'ZeroPad_RankR' or 'SVD_NaiveAvg_Raw'."
        )
    if mode not in GEOMETRY_MODES:
        raise ValueError(f"Unknown geometry mode {mode!r}; expected one of {GEOMETRY_MODES}.")
    if d_hid < 1:
        raise ValueError(f"d_hid must be >= 1, got {d_hid}.")

    u_orth = _orthonormalize_rows(U0)
    r, d_in = u_orth.shape
    if r == 0:
        raise ValueError("U0 must have at least 1 row.")
    if mode == "ZeroPad_RankR" and d_hid < r:
        raise ValueError(f"ZeroPad_RankR requires d_hid >= r ({r}), got {d_hid}.")

    rng = np.random.default_rng(seed)

    # Resolve target Frobenius norm
    if ref_model is not None:
        p_name = _find_first_layer1_param(ref_model, layer_param_name)
        ref_param = dict(ref_model.named_parameters())[p_name]
        t_norm: Optional[float] = float(torch.linalg.norm(ref_param.detach().double()).item())
    elif target_norm == "kaiming":
        t_norm = math.sqrt(2.0 * float(d_hid))
    elif target_norm is None:
        t_norm = None
    else:
        t_norm = float(target_norm)

    if mode == "ETF":
        w_core = _ext.compile_etf_core(u_orth, d_out=d_hid, seed=seed, target_norm=t_norm)
    elif mode == "Proj_Iso":
        src = _to_f64_np(W_ref) if W_ref is not None else rng.standard_normal((d_hid, d_in))
        w_core = _ext.compile_proj_core(src, u_orth, target_norm=t_norm)
    elif mode == "Proj_Aniso":
        if W_ref is not None:
            w_core = _ext.compile_proj_core(W_ref, u_orth, target_norm=t_norm)
        else:
            sv = np.geomspace(float(aniso_ratio), 1.0, r)
            g = rng.standard_normal((d_hid, r))
            w_core = (g * sv[None, :]) @ u_orth
    elif mode == "ZeroPad_RankR":
        w_core = np.zeros((d_hid, d_in), dtype=np.float64)
        w_core[:r, :] = u_orth
    elif mode == "SVD_NaiveAvg_Raw":
        if W_list is not None:
            w_core = _ext.svd_naive_avg_raw(
                W_list, r=r, canonical_balance=canonical_balance, target_norm=t_norm
            )
        else:
            synth = [rng.standard_normal((d_hid, r)) @ u_orth for _ in range(3)]
            w_core = _ext.svd_naive_avg_raw(
                synth, r=r, canonical_balance=False, target_norm=t_norm
            )
    elif mode == "HeavyTail":
        f_anti = _antithetic_frame(r, d_hid, rng)
        sv = np.geomspace(float(skew_ratio), 1.0, r)
        w_core = (f_anti * sv[None, :]) @ u_orth
    elif mode == "MildSkew":
        f_anti = _antithetic_frame(r, d_hid, rng)
        sv = np.geomspace(float(mild_skew_ratio), 1.0, r)
        w_core = (f_anti * sv[None, :]) @ u_orth
    elif mode == "HalfCone":
        u_dir = rng.standard_normal(r)
        u_dir /= max(float(np.linalg.norm(u_dir)), _EPS)
        if r == 1:
            a = np.tile(u_dir[None, :], (d_hid, 1))
        else:
            # Build orthonormal basis [u_dir, B_perp] for R^r so rows span all r axes
            # while lying strictly inside the positive cone around u_dir (aper == 0,
            # substantial dead-Jacobian mass mu_dead > 0 matching Thm 3a / Proto 4).
            _, _, vt_u = np.linalg.svd(u_dir[None, :], full_matrices=True)
            b_perp = vt_u[1:]  # (r - 1, r)
            f_perp = _antithetic_frame(r - 1, d_hid, rng)  # (d_hid, r - 1)
            row_perp = f_perp @ b_perp
            p_norms = np.linalg.norm(row_perp, axis=1, keepdims=True)
            row_perp = np.where(p_norms > 1e-12, row_perp / np.maximum(p_norms, _EPS), 0.0)
            a = u_dir[None, :] + float(half_cone_spread) * row_perp
        w_core = a @ u_orth
    elif mode == "Scratch":
        w_core = rng.standard_normal((d_hid, d_in)) * math.sqrt(2.0 / float(d_in))
    else:
        raise ValueError(f"Unhandled mode {mode!r}.")

    if t_norm is not None:
        cur = float(np.linalg.norm(w_core, "fro"))
        if cur > _EPS:
            w_core = w_core * (t_norm / cur)

    matched_model: Optional[nn.Module] = None
    norm_match_res: Optional[Dict[str, Any]] = None
    if ref_model is not None:
        p_name = _find_first_layer1_param(ref_model, layer_param_name)
        matched_model = copy.deepcopy(ref_model)
        with torch.no_grad():
            param = dict(matched_model.named_parameters())[p_name]
            if tuple(param.shape) != tuple(w_core.shape):
                raise ValueError(
                    f"Core shape {w_core.shape} does not match ref_model[{p_name!r}] "
                    f"shape {tuple(param.shape)}."
                )
            param.copy_(torch.tensor(w_core, device=param.device, dtype=param.dtype))
        norm_match_res = _ext.full_tensor_norm_match(
            matched_model, ref_model, inplace=True, tol=tol, strict=True
        )
        w_core = dict(matched_model.named_parameters())[p_name].detach().to(
            dtype=torch.float64, device="cpu"
        ).numpy().copy()

    row_norms = np.linalg.norm(w_core, axis=1)
    n_nonzero_rows = int(np.sum(row_norms > 1e-12))

    return {
        "W_core": w_core,
        "mode": mode,
        "d_hid": int(d_hid),
        "d_in": int(d_in),
        "r": int(r),
        "n_nonzero_rows": n_nonzero_rows,
        "fro_norm": float(np.linalg.norm(w_core, "fro")),
        "target_norm": None if t_norm is None else float(t_norm),
        "model": matched_model,
        "norm_match": norm_match_res,
    }


def _estimate_cone_aperture(
    A: np.ndarray,
    w_fro_sq: float,
    n_sphere: int,
    rng: np.random.Generator,
) -> float:
    """Estimate min_{u in S^{r-1}} (1 / ||W||_F^2) sum_i ReLU(a_i^T u)^2 accurately."""
    r = A.shape[1]
    cands: List[np.ndarray] = []

    g = rng.standard_normal((n_sphere, r))
    g_n = np.linalg.norm(g, axis=1, keepdims=True)
    cands.append(g / np.maximum(g_n, _EPS))

    # Adversarial rays: negated rows, negated mean row, +/- right singular vectors
    row_norms = np.linalg.norm(A, axis=1, keepdims=True)
    nz = row_norms[:, 0] > 1e-12
    if np.any(nz):
        cands.append(-A[nz] / row_norms[nz])
        mean_row = np.mean(A[nz], axis=0)
        mn = float(np.linalg.norm(mean_row))
        if mn > 1e-12:
            cands.append((-mean_row / mn)[None, :])
            cands.append((mean_row / mn)[None, :])
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    cands.append(vt)
    cands.append(-vt)

    # All-negative and all-positive normalized diagonals catch ZeroPad_RankR exactly
    diag = np.ones((1, r), dtype=np.float64) / math.sqrt(float(r))
    cands.append(-diag)
    cands.append(diag)

    u_all = np.vstack(cands)
    pre = u_all @ A.T  # (n_cand, d_hid)
    relu_sq = np.sum(np.maximum(pre, 0.0) ** 2, axis=1) / max(w_fro_sq, 1e-30)
    min_idx = int(np.argmin(relu_sq))
    best_val = float(relu_sq[min_idx])

    # Lightweight Riemannian refinement from the best candidate
    if best_val > 1e-12:
        u = u_all[min_idx].copy()
        step = 0.15
        for _ in range(40):
            p = A @ u
            active = p > 0.0
            if not np.any(active):
                best_val = 0.0
                break
            grad = (2.0 / max(w_fro_sq, 1e-30)) * (A[active].T @ p[active])
            grad_tan = grad - float(np.dot(grad, u)) * u
            gn = float(np.linalg.norm(grad_tan))
            if gn <= 1e-12:
                break
            u_new = u - step * (grad_tan / gn)
            u_new /= max(float(np.linalg.norm(u_new)), _EPS)
            val_new = float(np.sum(np.maximum(A @ u_new, 0.0) ** 2) / max(w_fro_sq, 1e-30))
            if val_new < best_val:
                best_val = val_new
                u = u_new
            else:
                step *= 0.5
                if step < 1e-5:
                    break
    return float(max(0.0, best_val))


def compute_cone_metrics(
    W_core: ArrayLike,
    U0: ArrayLike,
    n_z: int = 4096,
    rank_tol: float = 1e-7,
    seed: int = 0,
    n_sphere: int = 2048,
) -> Dict[str, Any]:
    """Compute exact ReLU cone & spectral distortion invariants on S_0 = row(U0).

    Returns ``mu_dead``, ``kappa2_sub`` (= r / PR(W_core U0^T)), ``cone_aperture``,
    and exact bounded ``delta_cone = mu_dead + (kappa2_sub - 1) / r`` in [0, 2 - 1/r],
    taking the exact continuous boundary limit ``2.0 - 1.0 / r`` when
    ``||W_core U0^T||_F < rank_tol`` (no ad-hoc sentinel).
    """
    w = _to_f64_np(W_core)
    u_orth = _orthonormalize_rows(U0)
    if w.ndim != 2 or w.shape[1] != u_orth.shape[1]:
        raise ValueError(f"Dimension mismatch between W_core {w.shape} and U0 {u_orth.shape}.")
    r = u_orth.shape[0]
    row_norms = np.linalg.norm(w, axis=1)
    n_nonzero_rows = int(np.sum(row_norms > 1e-12))

    if r == 0:
        return {
            "mu_dead": 1.0,
            "kappa2_sub": 0.0,
            "cone_aperture": 0.0,
            "delta_cone": 1.0,
            "aperture_theory_max": 0.0,
            "delta_cone_max": 1.0,
            "n_nonzero_rows": n_nonzero_rows,
            "n_z": int(n_z),
            "rank_tol": float(rank_tol),
            "is_zero_boundary": True,
        }

    delta_cone_max = 2.0 - 1.0 / float(r)
    aperture_max = 1.0 / (2.0 * float(r))
    a = w @ u_orth.T  # (d_hid, r)
    a_fro = float(np.linalg.norm(a, "fro"))
    w_fro_sq = float(np.sum(w * w))

    if a_fro < rank_tol or w_fro_sq < rank_tol * rank_tol:
        return {
            "mu_dead": 1.0,
            "kappa2_sub": float(r),
            "cone_aperture": 0.0,
            "delta_cone": float(delta_cone_max),
            "aperture_theory_max": float(aperture_max),
            "delta_cone_max": float(delta_cone_max),
            "n_nonzero_rows": n_nonzero_rows,
            "n_z": int(n_z),
            "rank_tol": float(rank_tol),
            "is_zero_boundary": True,
        }

    s_vals = np.linalg.svd(a, compute_uv=False)
    pr = _ext.participation_ratio(s_vals, is_singular_values=True)
    kappa2_sub = float(r) if pr <= 1e-30 else float(np.clip(float(r) / pr, 1.0, float(r)))

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_z, r))
    # Chunked batched SVD of local ReLU Jacobians A_act(z) = diag(1[A z > 0]) A
    dead_count = 0
    chunk = 512
    for start in range(0, n_z, chunk):
        zc = z[start : start + chunk]
        mask = (zc @ a.T > 0.0).astype(np.float64)  # (b, d_hid)
        a_act = mask[:, :, None] * a[None, :, :]  # (b, d_hid, r)
        sv_act = np.linalg.svd(a_act, compute_uv=False)  # (b, min(d_hid, r))
        if sv_act.shape[1] < r:
            dead_count += zc.shape[0]
        else:
            dead_count += int(np.sum(sv_act[:, r - 1] < rank_tol))
    mu_dead = float(dead_count / float(n_z))

    cone_aperture = _estimate_cone_aperture(a, w_fro_sq, n_sphere=n_sphere, rng=rng)
    delta_cone = float(np.clip(mu_dead + (kappa2_sub - 1.0) / float(r), 0.0, delta_cone_max))

    return {
        "mu_dead": mu_dead,
        "kappa2_sub": kappa2_sub,
        "cone_aperture": cone_aperture,
        "delta_cone": delta_cone,
        "aperture_theory_max": float(aperture_max),
        "delta_cone_max": float(delta_cone_max),
        "n_nonzero_rows": n_nonzero_rows,
        "n_z": int(n_z),
        "rank_tol": float(rank_tol),
        "is_zero_boundary": False,
    }


def compute_round_trip_defect(
    W_core: ArrayLike,
    U0: ArrayLike,
    fr_core: float,
    fr_oracle: float,
    U_hat: Optional[ArrayLike] = None,
    n_z: int = 4096,
    rank_tol: float = 1e-7,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute exact 3-component round-trip irreversibility defect (Theorem 4b).

    Definitions:
      - ``delta_sub = (1 / sqrt(r)) ||Pi_{S_hat} - Pi_{S_0}||_F = sqrt(2 (1 - ov))``
        in ``[0, sqrt(2)]`` (0.000 at ov=1.0, sqrt(2) at ov=0.0).
      - ``delta_cone = mu_dead + (kappa2_sub - 1) / r`` evaluated on ``S_hat``, with
        exact zero-matrix boundary ``2.0 - 1.0 / r``.
      - ``delta_func = max(0, fr_oracle - fr_core)`` (raw ``fr_oracle - fr_core`` also returned).
      - ``composite_c025 = delta_sub + 0.25 * delta_cone`` (pre-registered P6 weight).

    Note:
        The immutable Stage 2 JSONs (``results/p6_reversibility.json``) were recorded
        prior to Bugfix #2, which returned ``(1.0, 1.0)`` instead of the exact Theorem 4b
        boundary ``(sqrt(2), 2 - 1/r)`` on zero-row ``U_hat`` / collapsed ``W_core``.
        Prior to Bugfix #2, ``P6 sp_comp_6a`` was conservatively lowered from
        ``+0.9848`` to ``+0.9338``.
    """
    w = _to_f64_np(W_core)
    u0 = _orthonormalize_rows(U0)
    r, d_in = u0.shape
    if w.ndim != 2 or w.shape[1] != d_in:
        raise ValueError(f"Dimension mismatch between W_core {w.shape} and U0 {u0.shape}.")

    p0 = u0.T @ u0
    w_fro = float(np.linalg.norm(w, "fro"))
    u_hat_checked: Optional[np.ndarray] = None
    u_hat_is_zero = False
    if U_hat is not None:
        u_arr = _to_f64_np(U_hat)
        if u_arr.ndim != 2:
            raise ValueError(f"Expected 2D basis (r, d_in), got shape {u_arr.shape}.")
        if u_arr.shape[1] != d_in:
            raise ValueError(f"U_hat d_in {u_arr.shape[1]} != U0 d_in {d_in}.")
        if u_arr.shape[0] == 0 or float(np.linalg.norm(u_arr, "fro")) < rank_tol:
            u_hat_is_zero = True
        else:
            u_hat_checked = _orthonormalize_rows(u_arr)

    if r == 0:
        ov = 0.0
        delta_sub = math.sqrt(2.0)
        cone = {
            "mu_dead": 1.0,
            "kappa2_sub": 0.0,
            "cone_aperture": 0.0,
            "delta_cone": 1.0,
            "is_zero_boundary": True,
        }
    elif w_fro < rank_tol or u_hat_is_zero:
        # Bugfix #2: exact Theorem 4b boundary for empty/all-zero U_hat or zero/collapsed W_core
        ov = 0.0
        delta_sub = math.sqrt(2.0)
        cone = {
            "mu_dead": 1.0,
            "kappa2_sub": float(r),
            "cone_aperture": 0.0,
            "delta_cone": float(2.0 - 1.0 / float(r)),
            "is_zero_boundary": True,
        }
    elif u_hat_checked is not None:
        p_hat = u_hat_checked.T @ u_hat_checked
        ov = float(np.clip(np.sum(p_hat * p0) / float(r), 0.0, 1.0))
        delta_sub = float(np.linalg.norm(p_hat - p0, "fro") / math.sqrt(float(r)))
        cone = compute_cone_metrics(w, u_hat_checked, n_z=n_z, rank_tol=rank_tol, seed=seed)
    else:
        _, s_w, vt_w = np.linalg.svd(w, full_matrices=False)
        n_pos = int(np.sum(s_w > rank_tol))
        k = min(r, n_pos, vt_w.shape[0])
        if k == 0:
            ov = 0.0
            delta_sub = math.sqrt(2.0)
            cone = {
                "mu_dead": 1.0,
                "kappa2_sub": float(r),
                "cone_aperture": 0.0,
                "delta_cone": float(2.0 - 1.0 / float(r)),
                "is_zero_boundary": True,
            }
        else:
            u_hat = vt_w[:k].copy()
            ov = subspace_overlap_u0(w, u0, r=r, rank_tol=rank_tol)
            if k == r:
                delta_sub = math.sqrt(max(0.0, 2.0 * (1.0 - ov)))
            else:
                p_hat = u_hat.T @ u_hat
                delta_sub = float(np.linalg.norm(p_hat - p0, "fro") / math.sqrt(float(r)))
            cone = compute_cone_metrics(w, u_hat, n_z=n_z, rank_tol=rank_tol, seed=seed)
    delta_cone = float(cone["delta_cone"])
    delta_func_raw = float(fr_oracle - fr_core)
    delta_func = max(0.0, delta_func_raw)
    composite = float(delta_sub + 0.25 * delta_cone)

    return {
        "ov_u0": ov,
        "delta_sub": delta_sub,
        "delta_cone": delta_cone,
        "mu_dead": float(cone["mu_dead"]),
        "kappa2_sub": float(cone["kappa2_sub"]),
        "cone_aperture": float(cone["cone_aperture"]),
        "delta_func": delta_func,
        "delta_func_raw": delta_func_raw,
        "composite_c025": composite,
        "fr_core": float(fr_core),
        "fr_oracle": float(fr_oracle),
        "is_zero_boundary": bool(cone["is_zero_boundary"]),
    }


# ---------------------------------------------------------------------------
# 3. Strict Two-Sided Non-Parametric Stats & Provenance
# ---------------------------------------------------------------------------


def paired_wilcoxon_two_sided(a: ArrayLike, b: ArrayLike) -> Dict[str, Any]:
    """Exact two-sided paired Wilcoxon signed-rank test on (a - b)."""
    xa = _to_f64_np(a).ravel()
    xb = _to_f64_np(b).ravel()
    if xa.size != xb.size or xa.size == 0:
        raise ValueError("Paired inputs a and b must be non-empty and share identical length.")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise ValueError("Inputs to paired_wilcoxon_two_sided contain non-finite values.")
    diffs = xa - xb
    nz = diffs != 0.0
    n_nz = int(np.sum(nz))
    if n_nz == 0:
        stat_val, p_val = 0.0, 1.0
    else:
        res = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)
    return {
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "p_two_sided": p_val,
        "stat": stat_val,
        "n": int(diffs.size),
        "n_nonzero": n_nz,
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
    }


def mann_whitney_two_sided(a: ArrayLike, b: ArrayLike) -> Dict[str, Any]:
    """Two-sided Mann-Whitney U test comparing independent samples a and b."""
    xa = _to_f64_np(a).ravel()
    xb = _to_f64_np(b).ravel()
    if xa.size == 0 or xb.size == 0:
        raise ValueError("Inputs a and b must both be non-empty.")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise ValueError("Inputs to mann_whitney_two_sided contain non-finite values.")
    res = stats.mannwhitneyu(xa, xb, alternative="two-sided")
    return {
        "stat": float(res.statistic),
        "p_two_sided": float(res.pvalue),
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "mean_diff": float(np.mean(xa) - np.mean(xb)),
        "median_diff": float(np.median(xa) - np.median(xb)),
        "n_a": int(xa.size),
        "n_b": int(xb.size),
    }


def seed_stratified_perm_spearman(
    x: ArrayLike,
    y: ArrayLike,
    seed_ids: Sequence[Any],
    n_perm: int = 10000,
    seed: int = 0,
    allow_degenerate: bool = False,
) -> Dict[str, Any]:
    """Non-degenerate within-seed permutation test for Spearman(x, y) (G1, G6).

    Delegates to ``_ext.stratified_permutation_spearman`` and verifies that at least
    one seed stratum varies non-trivially across levels (unless ``allow_degenerate``).
    """
    res = _ext.stratified_permutation_spearman(x, y, seed_ids, n_perm=n_perm, seed=seed)
    degenerate = int(res["n_valid_within_strata"]) == 0
    if degenerate and not allow_degenerate:
        raise ValueError(
            "Degenerate seed stratification: zero strata have variation in both x and y."
        )
    res["degenerate"] = degenerate
    return res


def sha256_file(path: Union[str, Path]) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file in 1 MiB chunks."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for sha256_file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def to_json_safe(obj: Any) -> Any:
    """Convert numpy/torch/Path objects recursively to finite JSON-safe Python values."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    return _ext.to_json_safe(obj)


def assert_finite_json(obj: Any) -> Any:
    """Verify object converts cleanly to finite JSON (allow_nan=False) and return it."""
    safe = to_json_safe(obj)
    try:
        json.dumps(safe, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Object failed finite JSON validation: {exc}") from exc
    return safe


# ---------------------------------------------------------------------------
# 4. Direction A: Symmetry-Center Matching Law & 1-Bit Quotient Operators
# ---------------------------------------------------------------------------

NOISE_GEOMETRIES = (
    "multiplicative",
    "additive_shift_mult",
    "additive_shift",
    "skew_shift",
    "planar_phase",
    "cyclic_phase",
    "radial",
)

ONEBIT_QUOTIENTS = (
    "sign_zero",
    "median_sign",
    "pairwise_rank",
    "angular_sector_1bit",
    "cyclic_parity_1bit",
    "radial_threshold_1bit",
)

_NOISE_GEOMETRY_SPECS: Dict[str, Dict[str, Any]] = {
    "multiplicative": {
        "quotient": "sign_zero",
        "symmetry_group": "R_plus_mult",
        "symmetry_center": "zero",
        "invariance": "sign(alpha * y) == sign(y) for all alpha > 0",
        "feasible": True,
        "loss_hint": "bce_logits",
        "canonical_aliases": (
            "multiplicative",
            "r0",
            "r0_clean",
            "r1",
            "r1_iid_heavytail",
            "r2",
            "r2_nuismod",
            "r2h",
            "r2h_mult",
            "r2h_skew",
            "r2h_nuismod_heavy",
            "scale_noise",
        ),
    },
    "additive_shift_mult": {
        "quotient": "median_sign",
        "symmetry_group": "R_pos_affine_sym",
        "symmetry_center": "train_median",
        "invariance": "sign(y - med_tr(y)) recovers sign(f(z)) under y = alpha*f(z) + c for symmetric f",
        "feasible": True,
        "loss_hint": "median_sign_bce",
        "canonical_aliases": (
            "additive_shift_mult",
            "shift",
            "shift_c1.5",
            "asymbias",
            "asymbias_0.5",
            "asymmetric_bias",
            "bias_shift",
        ),
    },
    "additive_shift": {
        "quotient": "pairwise_rank",
        "symmetry_group": "Diff_plus_R",
        "symmetry_center": "diagonal",
        "invariance": "1[y_i > y_j] invariant to strictly increasing psi(f(z)) + c",
        "feasible": True,
        "loss_hint": "pairwise_rank_bce",
        "canonical_aliases": (
            "additive_shift",
            "monotone_shift",
            "addshift_mono",
            "translation",
            "location_shift",
        ),
    },
    "skew_shift": {
        "quotient": "median_sign",
        "symmetry_group": "R_pos_affine_sym",
        "symmetry_center": "train_median",
        "invariance": "sign(y - med_tr(y)) removes constant skew/offset shifts on symmetric f",
        "feasible": True,
        "loss_hint": "median_sign_bce",
        "canonical_aliases": (
            "skew_shift",
        ),
    },
    "planar_phase": {
        "quotient": "angular_sector_1bit",
        "symmetry_group": "SO2_radial_scale",
        "symmetry_center": "collinearity_or_origin_angle",
        "invariance": "mode='chirality': sign(det[y_a, y_b]) invariant to SO(2) x R_{>0}^2; parity/half invariant to radial scaling",
        "feasible": True,
        "loss_hint": "angular_sector_bce",
        "canonical_aliases": (
            "planar_phase",
            "phaserot_so2",
            "so2",
            "phase_so2",
            "angular",
            "chirality",
        ),
    },
    "cyclic_phase": {
        "quotient": "cyclic_parity_1bit",
        "symmetry_group": "Z_p_cyclic",
        "symmetry_center": "cyclic_half_circle",
        "invariance": "1[sin(2 pi k y / p) > 0] respects Z_p cyclic wrap-around",
        "feasible": True,
        "loss_hint": "cyclic_parity_bce",
        "canonical_aliases": (
            "cyclic_phase",
            "cyclic_zp",
            "cyclic_wrap2pi",
            "zp",
            "cyclic",
            "modular",
        ),
    },
    "radial": {
        "quotient": "radial_threshold_1bit",
        "symmetry_group": "O_r_radial_positive",
        "symmetry_center": "chi2_median_sphere",
        "invariance": (
            "Pure zero-centered sign(r^2) is constant (impossible); "
            "requires centered threshold 1[r^2 > tau_med]"
        ),
        "feasible": False,
        "loss_hint": "radial_centered_bce",
        "canonical_aliases": (
            "radial",
            "r3",
            "r3_radial",
            "r3_radial_mult",
            "norm_positive",
            "sphere_shell",
        ),
    },
}

_NOISE_ALIAS_MAP: Dict[str, str] = {
    alias: canon
    for canon, spec in _NOISE_GEOMETRY_SPECS.items()
    for alias in spec["canonical_aliases"]
}


def select_onebit_quotient(noise_geometry: str) -> Dict[str, Any]:
    """Symmetry-Center Matching Law selector mapping noise geometry to its 1-bit quotient."""
    key = str(noise_geometry).strip().lower()
    canon = _NOISE_ALIAS_MAP.get(key)
    if canon is None:
        raise ValueError(
            f"Unsupported noise_geometry {noise_geometry!r}; expected one of {NOISE_GEOMETRIES} "
            "(or documented aliases)."
        )
    spec = _NOISE_GEOMETRY_SPECS[canon]
    return {
        "noise_geometry": canon,
        "input_alias": str(noise_geometry),
        "quotient": spec["quotient"],
        "symmetry_group": spec["symmetry_group"],
        "symmetry_center": spec["symmetry_center"],
        "invariance": spec["invariance"],
        "feasible": bool(spec["feasible"]),
        "loss_hint": spec["loss_hint"],
    }


def _select_pair_indices(
    n: int,
    pairs: Optional[ArrayLike],
    n_pairs: Optional[int],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError(f"Pairwise comparison requires n >= 2 samples, got {n}.")
    if pairs is not None:
        p_raw = pairs.detach().cpu().numpy() if isinstance(pairs, torch.Tensor) else pairs
        p_arr = np.asarray(p_raw, dtype=np.int64)
        if p_arr.ndim != 2 or p_arr.shape[1] != 2:
            raise ValueError(f"pairs must have shape (P, 2), got {p_arr.shape}.")
        return p_arr[:, 0], p_arr[:, 1]
    if n_pairs is None and n <= 256:
        return np.triu_indices(n, k=1)
    p_cnt = int(n_pairs) if n_pairs is not None else min(n * 8, 4096)
    if p_cnt < 1:
        raise ValueError(f"n_pairs must be >= 1, got {p_cnt}.")
    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, n, size=p_cnt)
    offset = rng.integers(1, n, size=p_cnt)
    j_idx = (i_idx + offset) % n
    return i_idx, j_idx


def pairwise_rank_1bit_targets(
    y: ArrayLike,
    pairs: Optional[ArrayLike] = None,
    n_pairs: Optional[int] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return non-tied pairwise comparison indices and 1-bit labels ``(i_idx, j_idx, b_ij)``.

    ``b_ij = 1.0`` when ``y[i] > y[j]`` and ``0.0`` when ``y[i] < y[j]``. Exact ties
    are excluded. Invariant to strictly increasing affine transforms ``y -> a*y + c`` (``a > 0``).
    """
    arr = _to_f64_np(y).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("pairwise_rank_1bit_targets received non-finite values.")
    i_idx, j_idx = _select_pair_indices(arr.size, pairs=pairs, n_pairs=n_pairs, seed=seed)
    diff = arr[i_idx] - arr[j_idx]
    keep = diff != 0.0
    i_k, j_k = i_idx[keep], j_idx[keep]
    b_k = (diff[keep] > 0.0).astype(np.float64)
    return i_k, j_k, b_k


def pairwise_rank_1bit_loss(
    pred: ArrayLike,
    target: ArrayLike,
    margin: float = 0.0,
    pairs: Optional[ArrayLike] = None,
    n_pairs: Optional[int] = None,
    seed: int = 0,
    temperature: float = 1.0,
) -> Union[float, torch.Tensor]:
    """Smooth BCE pairwise ranking loss with exact positive-affine invariance.

    Computes ``BCEWithLogits((pred[i] - pred[j]) / temperature - margin*(2*b-1), b)``
    where ``b = 1[target[i] > target[j]]`` over non-tied pairs ``(i, j)``.
    Returns a differentiable scalar ``torch.Tensor`` for PyTorch inputs, or a
    Python ``float`` for NumPy inputs.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    if isinstance(pred, torch.Tensor):
        p_flat = pred.reshape(-1)
        t_tensor = (
            target
            if isinstance(target, torch.Tensor)
            else torch.as_tensor(target, device=pred.device, dtype=pred.dtype)
        )
        t_flat = t_tensor.reshape(-1)
        if p_flat.numel() != t_flat.numel():
            raise ValueError(f"pred and target size mismatch: {p_flat.numel()} vs {t_flat.numel()}.")
        i_np, j_np, b_np = pairwise_rank_1bit_targets(
            t_flat.detach(), pairs=pairs, n_pairs=n_pairs, seed=seed
        )
        if i_np.size == 0:
            return p_flat.sum() * 0.0
        idx_i = torch.as_tensor(i_np, device=pred.device, dtype=torch.long)
        idx_j = torch.as_tensor(j_np, device=pred.device, dtype=torch.long)
        b_t = torch.as_tensor(b_np, device=pred.device, dtype=pred.dtype)
        logits = (p_flat[idx_i] - p_flat[idx_j]) / float(temperature)
        if margin != 0.0:
            logits = logits - float(margin) * (2.0 * b_t - 1.0)
        return F.binary_cross_entropy_with_logits(logits, b_t, reduction="mean")

    p_arr = _to_f64_np(pred).reshape(-1)
    t_arr = _to_f64_np(target).reshape(-1)
    if p_arr.size != t_arr.size:
        raise ValueError(f"pred and target size mismatch: {p_arr.size} vs {t_arr.size}.")
    i_np, j_np, b_np = pairwise_rank_1bit_targets(t_arr, pairs=pairs, n_pairs=n_pairs, seed=seed)
    if i_np.size == 0:
        return 0.0
    logits = (p_arr[i_np] - p_arr[j_np]) / float(temperature)
    if margin != 0.0:
        logits = logits - float(margin) * (2.0 * b_np - 1.0)
    loss = np.maximum(logits, 0.0) - logits * b_np + np.log1p(np.exp(-np.abs(logits)))
    return float(np.mean(loss))


def median_sign_1bit_target(
    y_tr: ArrayLike,
    *y_evals: ArrayLike,
) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
    """Train-only median-centered 1-bit quotient ``1[y > median(y_tr)]`` (zero eval leakage).

    Exact ``R_{>0} |x R`` symmetry-center quotient for symmetric concepts corrupted by
    multiplicative nuisance scaling plus unknown constant shift/bias (Theorem U1(3)).
    Modifying any array in ``y_evals`` leaves the fitted median and all other outputs
    bit-for-bit identical.
    """
    tr_arr = _to_f64_np(y_tr)
    if tr_arr.size == 0:
        raise ValueError("y_tr must be non-empty.")
    if not np.all(np.isfinite(tr_arr)):
        raise ValueError("y_tr contains non-finite values.")
    med = float(np.median(tr_arr))

    def _apply(arr: ArrayLike) -> np.ndarray:
        vals = _to_f64_np(arr)
        if not np.all(np.isfinite(vals)):
            raise ValueError("Evaluation array contains non-finite values.")
        return (vals > med).astype(np.float64, copy=False)

    b_tr = _apply(tr_arr)
    if len(y_evals) == 0:
        return b_tr
    return (b_tr,) + tuple(_apply(ye) for ye in y_evals)


def angular_sector_1bit_target(
    y_or_x: ArrayLike,
    y2: Optional[ArrayLike] = None,
    n_sectors: int = 2,
    phase_offset: float = 0.0,
    mode: str = "parity",
) -> ArrayLike:
    """1-bit angular / chirality quotient invariant to planar phase & radial scaling.

    Modes:
      - ``'parity'`` / ``'half'``: accepts ``(y1, y2)``, shape ``(..., 2)``, or complex
        inputs and partitions ``[0, 2*pi)`` into ``n_sectors >= 2`` equal sectors
        shifted by ``phase_offset`` (exact-origin points map to ``0.0``).
      - ``'chirality'``: accepts a pair of 2D vectors ``(y_a, y_b)`` each of shape
        ``(..., 2)`` OR a single shape ``(..., 4)`` array/tensor ``[ya0, ya1, yb0, yb1]``
        and returns ``1[det([y_a, y_b]) > 0] = 1[ya0 * yb1 - ya1 * yb0 > 0]``, the exact
        ``SO(2) x R_{>0}^2`` invariant orientation quotient (Theorem U1(3)).
    """
    if mode not in ("parity", "half", "chirality"):
        raise ValueError(f"mode must be 'parity', 'half', or 'chirality', got {mode!r}.")

    if mode == "chirality":
        if isinstance(y_or_x, torch.Tensor):
            if y2 is not None:
                ta = y_or_x
                tb = (
                    y2
                    if isinstance(y2, torch.Tensor)
                    else torch.as_tensor(y2, device=ta.device, dtype=ta.dtype)
                )
                if ta.ndim < 1 or tb.ndim < 1 or ta.shape[-1] != 2 or tb.shape[-1] != 2:
                    raise ValueError(
                        f"chirality mode expects (y_a, y_b) with last dim 2, got {tuple(ta.shape)} and {tuple(tb.shape)}."
                    )
                ya0, ya1 = ta[..., 0], ta[..., 1]
                yb0, yb1 = tb[..., 0], tb[..., 1]
            elif y_or_x.ndim >= 1 and y_or_x.shape[-1] == 4:
                ya0, ya1 = y_or_x[..., 0], y_or_x[..., 1]
                yb0, yb1 = y_or_x[..., 2], y_or_x[..., 3]
            else:
                raise ValueError(
                    "chirality mode expects (y_a, y_b) of shape (..., 2) or a single tensor of shape (..., 4)."
                )
            det = ya0 * yb1 - ya1 * yb0
            out_dt = y_or_x.dtype if y_or_x.is_floating_point() else torch.float64
            return (det > 0.0).to(dtype=out_dt)

        if y2 is not None:
            aa = _to_f64_np(y_or_x)
            ab = _to_f64_np(y2)
            if aa.ndim < 1 or ab.ndim < 1 or aa.shape[-1] != 2 or ab.shape[-1] != 2:
                raise ValueError(
                    f"chirality mode expects (y_a, y_b) with last dim 2, got {aa.shape} and {ab.shape}."
                )
            ya0_n, ya1_n = aa[..., 0], aa[..., 1]
            yb0_n, yb1_n = ab[..., 0], ab[..., 1]
        else:
            raw_c = _to_f64_np(y_or_x)
            if raw_c.ndim < 1 or raw_c.shape[-1] != 4:
                raise ValueError(
                    "chirality mode expects (y_a, y_b) of shape (..., 2) or a single array of shape (..., 4)."
                )
            ya0_n, ya1_n = raw_c[..., 0], raw_c[..., 1]
            yb0_n, yb1_n = raw_c[..., 2], raw_c[..., 3]
        det_np = ya0_n * yb1_n - ya1_n * yb0_n
        return (det_np > 0.0).astype(np.float64)

    k_sec = int(n_sectors)
    if k_sec < 2:
        raise ValueError(f"n_sectors must be >= 2, got {n_sectors}.")

    two_pi = 2.0 * math.pi
    if isinstance(y_or_x, torch.Tensor):
        if y2 is not None:
            t1 = y_or_x
            t2 = (
                y2
                if isinstance(y2, torch.Tensor)
                else torch.as_tensor(y2, device=t1.device, dtype=t1.dtype)
            )
        elif y_or_x.is_complex():
            t1, t2 = y_or_x.real, y_or_x.imag
        elif y_or_x.ndim >= 1 and y_or_x.shape[-1] == 2:
            t1, t2 = y_or_x[..., 0], y_or_x[..., 1]
        else:
            raise ValueError("Expected (y1, y2), complex tensor, or shape (..., 2) tensor.")
        rad = torch.hypot(t1, t2)
        theta = torch.remainder(torch.atan2(t2, t1) - float(phase_offset), two_pi)
        sector = torch.floor(theta * (float(k_sec) / two_pi)).to(torch.long) % k_sec
        bits = (sector % 2) if mode == "parity" else (sector < (k_sec // 2)).to(torch.long)
        out_dt = t1.dtype if t1.is_floating_point() else torch.float64
        out = bits.to(dtype=out_dt)
        return torch.where(rad > 0.0, out, torch.zeros_like(out))

    if y2 is not None:
        a1 = _to_f64_np(y_or_x)
        a2 = _to_f64_np(y2)
    else:
        raw = np.asarray(y_or_x)
        if np.iscomplexobj(raw):
            a1 = np.asarray(raw.real, dtype=np.float64)
            a2 = np.asarray(raw.imag, dtype=np.float64)
        elif raw.ndim >= 1 and raw.shape[-1] == 2:
            a1 = np.asarray(raw[..., 0], dtype=np.float64)
            a2 = np.asarray(raw[..., 1], dtype=np.float64)
        else:
            raise ValueError("Expected (y1, y2), complex array, or shape (..., 2) array.")

    rad_np = np.hypot(a1, a2)
    theta_np = np.mod(np.arctan2(a2, a1) - float(phase_offset), two_pi)
    sector_np = np.floor(theta_np * (float(k_sec) / two_pi)).astype(np.int64) % k_sec
    bits_np = (sector_np % 2) if mode == "parity" else (sector_np < (k_sec // 2)).astype(np.int64)
    return np.where(rad_np > 0.0, bits_np.astype(np.float64), 0.0)


def cyclic_parity_1bit_target(
    y: ArrayLike,
    modulus: int,
    harmonic: int = 1,
    mode: str = "sin_sign",
) -> ArrayLike:
    """1-bit cyclic quotient on ``Z_p`` respecting modular wrap-around.

    Modes:
      - ``'sin_sign'``: ``1[sin(2*pi*harmonic*y / modulus) > 0]``
      - ``'cos_sign'``: ``1[cos(2*pi*harmonic*y / modulus) > 0]``
      - ``'parity'``:   ``((harmonic * y) % modulus) % 2``
    """
    p = int(modulus)
    if p < 2:
        raise ValueError(f"modulus must be >= 2, got {modulus}.")
    k = int(harmonic)
    if mode not in ("sin_sign", "cos_sign", "parity"):
        raise ValueError(f"mode must be 'sin_sign', 'cos_sign', or 'parity', got {mode!r}.")

    if isinstance(y, torch.Tensor):
        if mode == "parity":
            vals = torch.remainder(torch.round(y.to(torch.float64)).to(torch.long) * k, p)
            out_dt = y.dtype if y.is_floating_point() else torch.float64
            return (vals % 2).to(dtype=out_dt)
        angle = (2.0 * math.pi * float(k) / float(p)) * y.to(torch.float64)
        wave = torch.sin(angle) if mode == "sin_sign" else torch.cos(angle)
        out_dt = y.dtype if y.is_floating_point() else torch.float64
        return (wave > 0.0).to(dtype=out_dt)

    arr = _to_f64_np(y)
    if mode == "parity":
        vals_np = np.mod(np.round(arr).astype(np.int64) * k, p)
        return (vals_np % 2).astype(np.float64)
    angle_np = (2.0 * math.pi * float(k) / float(p)) * arr
    wave_np = np.sin(angle_np) if mode == "sin_sign" else np.cos(angle_np)
    return (wave_np > 0.0).astype(np.float64)


# ---------------------------------------------------------------------------
# v1.1.0: CenteredETFBlock (Thm U5 + Thm U8(c)) & Orthogonal P_perp Feedback
# ---------------------------------------------------------------------------


class CenteredETFBlock(nn.Module):
    """Frozen/centered ReLU-ETF core with differentiable norm and parallel W_perp P_perp bypass."""

    def __init__(
        self,
        U0: ArrayLike,
        d_core: Optional[int] = None,
        d_perp: int = 0,
        center_relu: bool = True,
        norm_mode: str = "diff_bn",
        freeze_etf: bool = True,
        use_etf_bias: bool = False,
        target_norm: Optional[Union[float, str]] = "kaiming",
        eps: float = 1e-5,
        seed: int = 0,
    ) -> None:
        super().__init__()
        nm = str(norm_mode).lower()
        if nm not in {"diff_bn", "diff_ln", "detached_bn", "none"}:
            raise ValueError(
                f"Unsupported norm_mode {norm_mode!r}; expected diff_bn/diff_ln/detached_bn/none."
            )
        u_np = _orthonormalize_rows(U0)
        if u_np.ndim != 2 or u_np.shape[0] < 1:
            raise ValueError("U0 must be a non-empty 2D orthonormal basis (r0, d_in).")
        r0, d_in = int(u_np.shape[0]), int(u_np.shape[1])
        dc = int(2 * r0 if d_core is None else d_core)
        dp = int(d_perp)
        if dc < 1 or dp < 0:
            raise ValueError(f"Expected d_core >= 1 and d_perp >= 0, got {dc}, {dp}.")

        self.r0 = r0
        self.d_in = d_in
        self.d_core = dc
        self.d_perp = dp
        self.center_relu = bool(center_relu)
        self.norm_mode = nm
        self.freeze_etf = bool(freeze_etf)
        self.use_etf_bias = bool(use_etf_bias)
        self.eps = float(eps)

        w_etf = _ext.compile_etf_core(u_np, d_out=dc, seed=seed, target_norm=target_norm)
        p_perp = np.eye(d_in, dtype=np.float64) - u_np.T @ u_np
        p_perp = 0.5 * (p_perp + p_perp.T)
        mu_relu = np.linalg.norm(w_etf, axis=1) / math.sqrt(2.0 * math.pi)

        self.register_buffer("u0", torch.tensor(u_np, dtype=torch.float32))
        self.register_buffer("p_perp", torch.tensor(p_perp, dtype=torch.float32))
        self.register_buffer("mu_relu", torch.tensor(mu_relu, dtype=torch.float32))

        self.etf_proj = nn.Linear(d_in, dc, bias=self.use_etf_bias)
        with torch.no_grad():
            self.etf_proj.weight.copy_(torch.tensor(w_etf, dtype=torch.float32))
            if self.etf_proj.bias is not None:
                self.etf_proj.bias.zero_()
        if self.freeze_etf:
            for p in self.etf_proj.parameters():
                p.requires_grad_(False)

        if nm == "diff_bn":
            self.norm: nn.Module = nn.BatchNorm1d(dc, eps=self.eps, affine=False)
        elif nm == "diff_ln":
            self.norm = nn.LayerNorm(dc, eps=self.eps, elementwise_affine=False)
        elif nm == "detached_bn":
            self.norm = nn.BatchNorm1d(dc, eps=self.eps, affine=False)
        else:
            self.norm = nn.Identity()

        self.perp_linear: Optional[nn.Linear] = (
            nn.Linear(d_in, dp, bias=True) if dp > 0 else None
        )

    def _apply_norm(self, h: torch.Tensor) -> torch.Tensor:
        if self.norm_mode == "none":
            return h
        if self.norm_mode == "diff_ln":
            return self.norm(h)
        if self.norm_mode == "diff_bn":
            if h.ndim == 2:
                return self.norm(h)
            flat = h.reshape(-1, self.d_core)
            return self.norm(flat).reshape(h.shape)
        # detached_bn: forward-identical batch stats, gradient-detached (Thm U5(2) ablation)
        bn = self.norm
        assert isinstance(bn, nn.BatchNorm1d)
        flat = h.reshape(-1, self.d_core)
        if self.training and flat.shape[0] > 1:
            mu = flat.detach().mean(dim=0)
            var = flat.detach().var(dim=0, unbiased=False)
            with torch.no_grad():
                m = bn.momentum if bn.momentum is not None else 0.1
                bn.running_mean.mul_(1.0 - m).add_(m * mu)
                bn.running_var.mul_(1.0 - m).add_(m * var)
        else:
            mu = bn.running_mean.detach()
            var = bn.running_var.detach()
        return ((flat - mu) / torch.sqrt(var + self.eps)).reshape(h.shape)

    def forward_core_pre(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.etf_proj(x))
        if self.center_relu:
            h = h - self.mu_relu.to(device=h.device, dtype=h.dtype)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_core = self._apply_norm(self.forward_core_pre(x))
        if self.perp_linear is None:
            return h_core
        x_perp = F.linear(x, self.p_perp.to(device=x.device, dtype=x.dtype))
        h_perp = F.relu(self.perp_linear(x_perp))
        return torch.cat([h_core, h_perp], dim=-1)

    def effective_perp_weight(self) -> torch.Tensor:
        if self.perp_linear is None:
            return self.p_perp.new_zeros((0, self.d_in))
        return self.perp_linear.weight @ self.p_perp.to(
            device=self.perp_linear.weight.device, dtype=self.perp_linear.weight.dtype
        )

    @torch.no_grad()
    def recalibrate_two_pass(self, batches: Sequence[torch.Tensor]) -> Dict[str, float]:
        if self.norm_mode not in ("diff_bn", "detached_bn"):
            return {"running_mean_norm": 0.0, "running_var_mean": 1.0}
        bn = self.norm
        assert isinstance(bn, nn.BatchNorm1d)
        was_training = self.training
        self.eval()
        dev = bn.running_mean.device
        target_dt = self.etf_proj.weight.dtype
        # Pass 1: exact cumulative mean
        n_tot = 0
        sum_h = torch.zeros(self.d_core, dtype=torch.float64, device=dev)
        for xb in batches:
            h = self.forward_core_pre(xb.to(device=dev, dtype=target_dt)).reshape(-1, self.d_core).double()
            sum_h += h.sum(dim=0)
            n_tot += int(h.shape[0])
        if n_tot == 0:
            raise ValueError("recalibrate_two_pass requires at least one non-empty batch.")
        mu = sum_h / float(n_tot)
        # Pass 2: exact centered variance
        sum_sq = torch.zeros(self.d_core, dtype=torch.float64, device=dev)
        for xb in batches:
            h = self.forward_core_pre(xb.to(device=dev, dtype=target_dt)).reshape(-1, self.d_core).double()
            sum_sq += ((h - mu) ** 2).sum(dim=0)
        var = sum_sq / float(n_tot)
        bn.running_mean.copy_(mu.to(dtype=bn.running_mean.dtype))
        bn.running_var.copy_(var.to(dtype=bn.running_var.dtype))
        if was_training:
            self.train()
        return {
            "running_mean_norm": float(torch.linalg.norm(mu).item()),
            "running_var_mean": float(var.mean().item()),
        }

    def split_optimizer_param_groups(
        self, wd_base: float = 0.0, wd_perp: float = 0.015
    ) -> List[Dict[str, Any]]:
        base_decay, perp_decay, no_decay = [], [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith("bias") or param.ndim <= 1:
                no_decay.append(param)
            elif name.startswith("perp_linear."):
                perp_decay.append(param)
            else:
                base_decay.append(param)
        groups: List[Dict[str, Any]] = []
        if base_decay:
            groups.append({"params": base_decay, "weight_decay": float(wd_base)})
        if perp_decay:
            groups.append({"params": perp_decay, "weight_decay": float(wd_perp)})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups


def extract_orthogonal_sensitivity(
    model: nn.Module,
    X: ArrayLike,
    U0: ArrayLike,
    k: int,
    target_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Extract top-k right singular vectors of ``(nabla_x L(X)) P_perp`` strictly orthogonal to U0."""
    u0_orth = _orthonormalize_rows(U0)
    d_in = int(u0_orth.shape[1])
    k_use = max(0, min(int(k), max(0, d_in - u0_orth.shape[0])))
    if k_use == 0:
        return {"U_fb": np.zeros((0, d_in), dtype=np.float64), "sv": [], "ortho_leak_fro": 0.0}
    p_perp = np.eye(d_in, dtype=np.float64) - u0_orth.T @ u0_orth
    p_perp = 0.5 * (p_perp + p_perp.T)

    ref_p = next(model.parameters(), None)
    dev = ref_p.device if ref_p is not None else torch.device("cpu")
    dt = ref_p.dtype if ref_p is not None else torch.float64
    x_t = torch.tensor(_to_f64_np(X), device=dev, dtype=dt, requires_grad=True)
    was_training = model.training
    model.eval()
    try:
        out = model(x_t)
        loss = target_fn(out) if callable(target_fn) else 0.5 * (out * out).sum()
        grad_x = torch.autograd.grad(loss, x_t, create_graph=False)[0]
    finally:
        if was_training:
            model.train()

    g_np = grad_x.detach().double().cpu().numpy().reshape(-1, d_in)
    _, su, vtu = np.linalg.svd(u0_orth, full_matrices=True)
    rank_u = int(np.sum(su > 1e-10 * max(float(su[0]), 1.0))) if su.size > 0 else 0
    q_perp = vtu[rank_u:]  # explicit orthonormal basis for ker(U0)
    if q_perp.shape[0] == 0:
        return {"U_fb": np.zeros((0, d_in), dtype=np.float64), "sv": [], "ortho_leak_fro": 0.0}
    g_sub = g_np @ q_perp.T
    _, s, vt_sub = np.linalg.svd(g_sub, full_matrices=False)
    s_thresh = 1e-12 * max(float(s[0]), 1.0) if s.size > 0 else 1.0
    n_active = int(np.sum(s > s_thresh))
    n_keep = min(k_use, n_active)
    if n_keep == 0:
        return {"U_fb": np.zeros((0, d_in), dtype=np.float64), "sv": [], "ortho_leak_fro": 0.0}
    u_fb = vt_sub[:n_keep] @ q_perp
    for i in range(u_fb.shape[0]):
        nz = np.flatnonzero(np.abs(u_fb[i]) > 1e-12)
        if nz.size > 0 and u_fb[i, nz[0]] < 0.0:
            u_fb[i] = -u_fb[i]
    ortho_leak = float(np.linalg.norm(u_fb @ u0_orth.T, "fro"))
    return {"U_fb": u_fb, "sv": [float(v) for v in s[:n_keep]], "ortho_leak_fro": ortho_leak}
