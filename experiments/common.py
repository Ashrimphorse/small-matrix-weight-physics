"""Shared utilities for domain-neutral small-matrix weight physics GPU experiments.

Provides:
  - Exact cond=1.000 randomly-rotated Helmert-Simplex embeddings
  - Family A (latent directional/signed-order polarity) & Family B (Z_p cyclic group)
    multi-constraint task generators with verified Joint Bayes <= 0.55
  - Non-zero-linear-correlation stress-test target generator (rho_1 in {0.25, 0.45})
  - Continuous multi-token bilinear sequence generator (Task T2)
  - Exact per-layer Frobenius norm matching utilities
  - Non-parametric statistical summaries (Wilcoxon, Mann-Whitney U, Spearman, exact AUROC)
  - Per-block hidden Haar-O(d_hid) rotational symmetry-breaking Z_rot_joint helper
    for ResMLP and Transformer FFN blocks
  - Strict JSON serializer (allow_nan=False)
"""

from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

import small_matrix_rmt as smr

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the full experiment suite.")
    return torch.device("cuda")


def set_deterministic(enabled: bool = False) -> None:
    """Optionally toggle strict PyTorch/cuDNN deterministic algorithms."""
    torch.backends.cudnn.deterministic = bool(enabled)
    torch.backends.cudnn.benchmark = not bool(enabled)
    try:
        torch.use_deterministic_algorithms(bool(enabled), warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(bool(enabled))


# ---------------------------------------------------------------------------
# JSON & Statistics Helpers
# ---------------------------------------------------------------------------

def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def save_json_strict(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = json_safe(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    # Round-trip integrity check
    with open(path, "r", encoding="utf-8") as f:
        json.load(f)


def summarize_array(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    arr = np.array([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0, "mean": None, "std": None, "median": None,
            "q25": None, "q75": None, "iqr": None, "min": None, "max": None,
        }
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_test(a_vals: Sequence[Optional[float]], b_vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    pairs = [
        (a, b) for a, b in zip(a_vals, b_vals)
        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)
    ]
    if len(pairs) < 2:
        return {"n": len(pairs), "diff_mean": None, "diff_std": None, "diff_median": None, "wilcoxon_p": None, "ttest_rel_p": None}
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    b = np.array([p[1] for p in pairs], dtype=np.float64)
    d = a - b
    try:
        wp = float(stats.wilcoxon(d).pvalue) if np.any(d != 0.0) else 1.0
    except ValueError:
        wp = 1.0
    try:
        tp = float(stats.ttest_rel(a, b).pvalue) if np.std(d) > 0.0 else (1.0 if np.mean(d) == 0.0 else 0.0)
    except ValueError:
        tp = 1.0
    return {
        "n": int(len(pairs)),
        "diff_mean": float(np.mean(d)),
        "diff_std": float(np.std(d, ddof=1)),
        "diff_median": float(np.median(d)),
        "wilcoxon_p": wp,
        "ttest_rel_p": tp,
    }


def mwu_test(a_vals: Sequence[Optional[float]], b_vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    a = np.array([v for v in a_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    b = np.array([v for v in b_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return {"n_a": int(a.size), "n_b": int(b.size), "diff_mean": None, "diff_median": None, "mwu_u": None, "mwu_p": None}
    u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": int(a.size),
        "n_b": int(b.size),
        "diff_mean": float(np.mean(a) - np.mean(b)),
        "diff_median": float(np.median(a) - np.median(b)),
        "mwu_u": float(u_res.statistic),
        "mwu_p": float(u_res.pvalue),
    }


def spearman_pair(xs: Sequence[Optional[float]], ys: Sequence[Optional[float]]) -> Dict[str, Any]:
    pairs = [
        (x, y) for x, y in zip(xs, ys)
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)
    ]
    if len(pairs) < 4:
        return {"n": len(pairs), "rho": None, "p": None}
    x = np.array([p[0] for p in pairs], dtype=np.float64)
    y = np.array([p[1] for p in pairs], dtype=np.float64)
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return {"n": len(pairs), "rho": None, "p": None}
    res = stats.spearmanr(x, y)
    return {"n": int(len(pairs)), "rho": float(res.statistic), "p": float(res.pvalue)}


def _cluster_tie_ranks(vals: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Assign average ranks (1-indexed) after merging values within rel/abs tol."""
    n = vals.size
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n:
            a = sv[end - 1]
            b = sv[end]
            scale = max(1.0, abs(float(a)), abs(float(b)))
            if abs(float(b) - float(a)) <= tol * scale:
                end += 1
            else:
                break
        avg_rank = 0.5 * ((start + 1) + end)
        ranks_sorted[start:end] = avg_rank
        start = end
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def auroc_stats(
    pos_vals: Sequence[Optional[float]],
    neg_vals: Sequence[Optional[float]],
    expected_direction: int = 1,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Exact rank-based signed AUROC (tie-tolerant, ties=0.5) and Mann-Whitney U p-value.

    Values satisfying ``abs(p - n) <= tol * max(1.0, abs(p), abs(n))`` count as
    ``0.5`` ties, preventing floating-point rounding noise (e.g. ``4e-16`` SVD
    ties on permutation-invariant singular-value baselines) from creating
    spurious AUROC deviations away from ``0.5000``.

    Pre-declared ``expected_direction``:
      * ``+1``: expect ``pos > neg`` (``auroc_signed = auroc``).
      * ``-1``: expect ``pos < neg`` (``auroc_signed = 1 - auroc``).
      * ``0``: invariance baseline; ``auroc_signed`` remains raw ``auroc``.

    ``auroc`` always equals raw signed ``P(pos > neg)``. ``auroc_unsigned_max``
    is provided strictly for diagnostic inspection and must NEVER be used in
    verdict gates or headline tables.
    """
    if expected_direction not in (-1, 0, 1):
        raise ValueError(f"expected_direction must be -1, 0, or +1, got {expected_direction}")
    pos = np.array([v for v in pos_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    neg = np.array([v for v in neg_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return {
            "n_pos": int(pos.size),
            "n_neg": int(neg.size),
            "expected_direction": int(expected_direction),
            "tol": float(tol),
            "auroc": None,
            "auroc_signed": None,
            "sign_inverted": None,
            "auroc_unsigned_max": None,
            "mwu_p": None,
        }
    combined = np.concatenate([pos, neg], axis=0)
    ranks = _cluster_tie_ranks(combined, tol=float(tol))
    n1 = int(pos.size)
    n2 = int(neg.size)
    # Pairwise exact tie-tolerant U statistic (avoids transitive drift on rare chains)
    diff = pos[:, None] - neg[None, :]
    scale = np.maximum(1.0, np.maximum(np.abs(pos)[:, None], np.abs(neg)[None, :]))
    tol_mat = float(tol) * scale
    u_stat = float(np.sum(diff > tol_mat) + 0.5 * np.sum(np.abs(diff) <= tol_mat))
    auroc = float(u_stat / (n1 * n2))
    # Two-sided Mann-Whitney U p-value on tie-clustered ranks
    if np.all(ranks == ranks[0]):
        mwu_p = 1.0
    else:
        u_res = stats.mannwhitneyu(ranks[:n1], ranks[n1:], alternative="two-sided")
        mwu_p = float(u_res.pvalue)
    auroc_signed = float(1.0 - auroc) if expected_direction == -1 else auroc
    sign_inverted = bool(auroc_signed < 0.5) if expected_direction != 0 else False
    return {
        "n_pos": n1,
        "n_neg": n2,
        "expected_direction": int(expected_direction),
        "tol": float(tol),
        "auroc": auroc,
        "auroc_signed": auroc_signed,
        "sign_inverted": sign_inverted,
        "auroc_unsigned_max": float(max(auroc, 1.0 - auroc)),
        "mwu_p": mwu_p,
    }


def exact_auroc_and_p(
    pos_vals: Sequence[Optional[float]],
    neg_vals: Sequence[Optional[float]],
    expected_direction: int = 1,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Alias for :func:`auroc_stats` returning raw signed ``auroc`` and ``auroc_signed``."""
    return auroc_stats(pos_vals, neg_vals, expected_direction=expected_direction, tol=tol)


def paired_wilcoxon_stats(
    a_vals: Sequence[Optional[float]],
    b_vals: Sequence[Optional[float]],
    direction: int = 1,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test and paired win fraction (ties=0.5).

    ``direction``:
      * ``+1``: expect ``a > b`` (signed diff ``d = a - b``).
      * ``-1``: expect ``a < b`` (signed diff ``d = b - a``).
      * ``0``:  two-sided comparison (``d = a - b``).
    """
    if direction not in (-1, 0, 1):
        raise ValueError(f"direction must be -1, 0, or +1, got {direction}")
    pairs = [
        (float(a), float(b))
        for a, b in zip(a_vals, b_vals)
        if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))
    ]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0, "direction": int(direction), "diff_mean": None, "diff_median": None,
            "win_frac": None, "n_wins": 0, "n_ties": 0, "n_losses": 0,
            "p_paired": None, "p_paired_one_sided": None, "wilcoxon_p": None,
        }
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    b = np.array([p[1] for p in pairs], dtype=np.float64)
    raw_d = a - b
    scale = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
    raw_d = np.where(np.abs(raw_d) <= float(tol) * scale, 0.0, raw_d)
    d = -raw_d if direction == -1 else raw_d
    n_wins = int(np.sum(d > 0.0))
    n_ties = int(np.sum(d == 0.0))
    n_losses = int(np.sum(d < 0.0))
    win_frac = float((n_wins + 0.5 * n_ties) / n)
    d_nz = d[d != 0.0]
    if d_nz.size == 0:
        p_two = 1.0
        p_one = 1.0
    else:
        try:
            p_two = float(stats.wilcoxon(d_nz, alternative="two-sided").pvalue)
        except ValueError:
            p_two = 1.0
        try:
            p_one = float(stats.wilcoxon(d_nz, alternative="greater").pvalue)
        except ValueError:
            p_one = 1.0
    return {
        "n": int(n),
        "direction": int(direction),
        "diff_mean": float(np.mean(raw_d)),
        "diff_median": float(np.median(raw_d)),
        "win_frac": win_frac,
        "n_wins": n_wins,
        "n_ties": n_ties,
        "n_losses": n_losses,
        "p_paired": p_two,
        "p_paired_one_sided": p_one,
        "wilcoxon_p": p_two,
    }


def holm_bonferroni(p_map: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Step-down Holm-Bonferroni adjusted p-values across finite entries in ``p_map``."""
    valid = [
        (k, float(v))
        for k, v in p_map.items()
        if v is not None and math.isfinite(float(v))
    ]
    out: Dict[str, Optional[float]] = {k: None for k in p_map}
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for i, (k, p_val) in enumerate(valid):
        adj = min(1.0, max(running_max, float(m - i) * max(0.0, p_val)))
        running_max = adj
        out[k] = float(adj)
    return out


def bootstrap_ci(
    vals: Sequence[Optional[float]],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> Dict[str, Optional[float]]:
    """Non-parametric percentile bootstrap CI for the sample mean."""
    arr = np.array([float(v) for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "ci": float(ci)}
    if arr.size == 1:
        v = float(arr[0])
        return {"n": 1, "mean": v, "ci_low": v, "ci_high": v, "ci": float(ci)}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = arr[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - float(ci))
    lo, hi = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci": float(ci),
    }


def partial_spearman_two_covs(
    xs: Sequence[Optional[float]],
    ys: Sequence[Optional[float]],
    c1: Sequence[Optional[float]],
    c2: Sequence[Optional[float]],
) -> Dict[str, Optional[float]]:
    """Partial Spearman correlation between xs and ys controlling for (c1, c2)."""
    rows = [
        (float(x), float(y), float(a), float(b))
        for x, y, a, b in zip(xs, ys, c1, c2)
        if all(v is not None and math.isfinite(float(v)) for v in (x, y, a, b))
    ]
    n = len(rows)
    if n < 6:
        return {"n": n, "rho": None, "p": None}
    mat = np.asarray(rows, dtype=np.float64)
    rx = stats.rankdata(mat[:, 0])
    ry = stats.rankdata(mat[:, 1])
    z = np.column_stack([np.ones(n), stats.rankdata(mat[:, 2]), stats.rankdata(mat[:, 3])])
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return {"n": n, "rho": None, "p": None}
    bx, _, _, _ = np.linalg.lstsq(z, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(z, ry, rcond=None)
    res_x = rx - z @ bx
    res_y = ry - z @ by
    if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
        return {"n": n, "rho": None, "p": None}
    r = float(np.corrcoef(res_x, res_y)[0, 1])
    r = max(-1.0, min(1.0, r))
    df = n - 4  # intercept + 2 covariates + 1
    if df <= 0 or abs(r) >= 1.0 - 1e-15:
        p = 0.0 if abs(r) >= 1.0 - 1e-15 else None
    else:
        t_stat = r * math.sqrt(df / max(1e-30, 1.0 - r * r))
        p = float(2.0 * stats.t.sf(abs(t_stat), df))
    return {"n": n, "rho": r, "p": p}


def binary_macro_f1(y_true: Sequence[int], y_score: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = (np.asarray(y_score, dtype=np.float64) >= threshold).astype(np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    f1_pos = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    f1_neg = (2.0 * tn / (2 * tn + fp + fn)) if (2 * tn + fp + fn) > 0 else 0.0
    return {
        "macro_f1": float(0.5 * (f1_pos + f1_neg)),
        "f1_pos": float(f1_pos),
        "f1_neg": float(f1_neg),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "threshold": float(threshold),
    }


def empirical_joint_bayes(sources: Sequence[np.ndarray], target: np.ndarray) -> float:
    """Compute exact empirical Joint Bayes accuracy P_Bayes(target | B_1..B_M)."""
    y_t = (target > 0.5).astype(np.int64)
    keys = np.zeros(y_t.shape[0], dtype=np.int64)
    for j, src in enumerate(sources):
        keys |= ((src > 0.5).astype(np.int64) << j)
    correct = 0
    for code in range(1 << len(sources)):
        mask = keys == code
        if np.any(mask):
            c1 = int(np.sum(y_t[mask] == 1))
            c0 = int(np.sum(y_t[mask] == 0))
            correct += max(c1, c0)
    return float(correct / y_t.shape[0])


# ---------------------------------------------------------------------------
# Orthogonal & Exact Helmert-Simplex Geometry
# ---------------------------------------------------------------------------

def sample_haar_ortho_np(d: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((d, d))
    q, r = np.linalg.qr(z)
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0.0] = 1.0
    return q * sgn[None, :]


def sample_haar_ortho_torch(d: int, seed: int, device: torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    z = torch.randn((d, d), generator=gen, dtype=dtype)
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r)
    sgn = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q * sgn.unsqueeze(0)).to(device=device, dtype=dtype)


def make_helmert_embedding(p: int, seed: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Construct exact cond=1.000 randomly-rotated Helmert-Simplex embedding."""
    h = np.eye(p, dtype=np.float64) - np.ones((p, p), dtype=np.float64) / float(p)
    vals, vecs = np.linalg.eigh(h)
    v = vecs[:, np.argsort(vals)[1:]]  # (p, p-1)
    rng = np.random.default_rng(seed)
    r_rot = sample_haar_ortho_np(p - 1, rng)
    e = math.sqrt(p) * (v @ r_rot)
    cov = (e.T @ e) / float(p)
    stats_dict = {
        "cond": float(np.linalg.cond(e)),
        "max_abs_mean": float(np.max(np.abs(e.mean(axis=0)))),
        "max_abs_cov_err": float(np.max(np.abs(cov - np.eye(p - 1)))),
    }
    return e, stats_dict


# ---------------------------------------------------------------------------
# Norm Matching Utilities
# ---------------------------------------------------------------------------

def match_layer_norms_np(weights: Sequence[np.ndarray], target_norms: Sequence[float]) -> List[np.ndarray]:
    out = []
    for w, tn in zip(weights, target_norms):
        fn = float(np.linalg.norm(w, ord="fro"))
        if fn <= 1e-30:
            raise ValueError("Zero-norm weight encountered during norm matching.")
        scaled = w * (float(tn) / fn)
        rel = abs(float(np.linalg.norm(scaled, ord="fro")) - float(tn)) / max(float(tn), 1e-30)
        assert rel < 1e-6, f"Norm matching failed: rel={rel}"
        out.append(scaled)
    return out


def kaiming_target_norms(dims: Sequence[int]) -> List[float]:
    """Exact theoretical Kaiming-normal Frobenius norm sqrt(2 * d_out) per layer."""
    return [math.sqrt(2.0 * float(dims[i + 1])) for i in range(len(dims) - 1)]


def match_module_linear_norms(model: nn.Module, target_norms: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Exact Frobenius norm matching of nn.Linear weights inside any module."""
    matched: Dict[str, float] = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                d_out = mod.weight.shape[0]
                tn = math.sqrt(2.0 * float(d_out)) if target_norms is None else float(target_norms[name])
                cur = float(torch.linalg.norm(mod.weight.detach().to(torch.float64), ord="fro").item())
                if cur > 1e-30:
                    mod.weight.mul_(tn / cur)
                new_fro = float(torch.linalg.norm(mod.weight.detach().to(torch.float64), ord="fro").item())
                rel = abs(new_fro - tn) / max(tn, 1e-30)
                assert rel < 1e-5, f"Norm mismatch at {name}: rel={rel}"
                matched[name] = new_fro
    return matched


def snapshot_linear_norms(model: nn.Module) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                out[name] = float(torch.linalg.norm(mod.weight.detach().to(torch.float64), ord="fro").item())
    return out


# ---------------------------------------------------------------------------
# Pure-Math Task Generators (Family A, Family B, rho_1 Stress, Seq T1/T2)
# ---------------------------------------------------------------------------

def mixed_deg23_signal(x: torch.Tensor) -> torch.Tensor:
    n_pairs = x.shape[-1] // 2
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    x2 = torch.roll(x, shifts=-2, dims=-1)[..., 0::2]
    return (x0 * x1).sum(dim=-1) / math.sqrt(n_pairs) + 0.8 * (x0 * x1 * x2).sum(dim=-1) / math.sqrt(n_pairs)


def family_a_quad_primitives(s: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if d == 16:
        q1 = s[:, 0] * s[:, 1]
        q2 = s[:, 2] * s[:, 3]
        q3 = 0.5 * (s[:, 0] ** 2 - s[:, 1] ** 2)
        q4 = 0.5 * (s[:, 2] ** 2 - s[:, 3] ** 2)
    else:
        q1 = s[:, 0] * s[:, 1]
        q2 = s[:, 2] * s[:, 3]
        q3 = s[:, 4] * s[:, 5]
        q4 = s[:, 6] * s[:, 7]
    return q1, q2, q3, q4


def make_family_a_seed(
    d: int,
    seed: int,
    n_inst: Optional[int] = None,
    n_few: Optional[int] = None,
    n_te: int = 4000,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    q_all = sample_haar_ortho_np(d, rng)
    r = 4 if d == 16 else 8
    u0 = q_all[:r]
    up = q_all[r:2 * r]
    if n_inst is None:
        n_inst = 6000 if d == 16 else 8000
    if n_few is None:
        n_few = 200 if d == 16 else 280
    n_tot = n_inst + n_few + n_te
    x = rng.standard_normal((n_tot, d)).astype(np.float64)
    s0 = x @ u0.T
    sp = x @ up.T
    q1, q2, q3, q4 = family_a_quad_primitives(s0, d)
    p1, p2, p3, p4 = family_a_quad_primitives(sp, d)
    b1 = ((q1 + q2 + q3 + q4) > 0.0).astype(np.float32)
    b2 = ((q1 - q2 + q3 - q4) > 0.0).astype(np.float32)
    b3 = ((q1 - q2 - q3 + q4) > 0.0).astype(np.float32)
    b2_perp = ((p1 - p2 + p3 - p4) > 0.0).astype(np.float32)
    b3_perp = ((p1 - p2 - p3 + p4) > 0.0).astype(np.float32)
    x32 = x.astype(np.float32)
    jb = empirical_joint_bayes([b1, b2], b3)
    jb_perp = empirical_joint_bayes([b1, b2], b3_perp)
    assert jb <= 0.55 and jb_perp <= 0.55, f"Joint Bayes leakage detected: {jb:.4f}, {jb_perp:.4f}"
    return {
        "d_in": d,
        "joint_bayes_B3": jb,
        "joint_bayes_B3_perp": jb_perp,
        "X_inst": x32[:n_inst],
        "Y_src_inst": np.stack([b1[:n_inst], b2[:n_inst]], axis=1),
        "X_few": x32[n_inst:n_inst + n_few],
        "B3_few": b3[n_inst:n_inst + n_few],
        "B3p_few": b3_perp[n_inst:n_inst + n_few],
        "X_te": x32[n_inst + n_few:],
        "Y_src_te": np.stack([b1[n_inst + n_few:], b2[n_inst + n_few:]], axis=1),
        "B3_te": b3[n_inst + n_few:],
        "B3p_te": b3_perp[n_inst + n_few:],
        "B2p_inst": b2_perp[:n_inst],
        "B2p_te": b2_perp[n_inst + n_few:],
    }


def make_family_b_seed(
    d: int,
    seed: int,
    p_override: Optional[int] = None,
    src_frac: float = 0.70,
    few_frac: float = 0.40,
) -> Dict[str, Any]:
    p = p_override if p_override is not None else (11 if d == 16 else 17)
    e, h_chk = make_helmert_embedding(p, seed=seed)
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    x_all = np.concatenate([e[aa], e[bb]], axis=1).astype(np.float32)
    ta = 2.0 * math.pi * aa / p
    tb = 2.0 * math.pi * bb / p
    b1 = ((np.cos(ta + tb) + np.sin(ta + tb)) > 0.0).astype(np.float32)
    b2 = ((np.cos(ta - tb) + np.sin(ta - tb)) > 0.0).astype(np.float32)
    b2b = ((np.cos(ta - tb) - np.sin(ta - tb)) > 0.0).astype(np.float32)
    b3 = ((np.cos(ta + tb) - np.sin(ta + tb)) > 0.0).astype(np.float32)

    rng = np.random.default_rng(seed + 50000)
    pi_rand = rng.permutation(p)
    ta_p = 2.0 * math.pi * pi_rand[aa] / p
    tb_p = 2.0 * math.pi * pi_rand[bb] / p
    b2_perp = ((np.cos(ta_p - tb_p) + np.sin(ta_p - tb_p)) > 0.0).astype(np.float32)
    b3_perp = ((np.cos(ta_p + tb_p) - np.sin(ta_p + tb_p)) > 0.0).astype(np.float32)

    jb = empirical_joint_bayes([b1, b2, b2b], b3)
    jb_perp = empirical_joint_bayes([b1, b2, b2b], b3_perp)
    perm_inst = rng.permutation(p * p)
    n_inst = int(src_frac * p * p)
    perm_few = rng.permutation(p * p)
    n_few = int(few_frac * p * p)
    tokens_all = np.stack([aa, bb], axis=1).astype(np.int64)
    return {
        "d_in": 2 * (p - 1),
        "p": p,
        "helmert_check": h_chk,
        "joint_bayes_B3": jb,
        "joint_bayes_B3_perp": jb_perp,
        "tokens_all": tokens_all,
        "tokens_inst": tokens_all[perm_inst[:n_inst]],
        "tokens_te": tokens_all[perm_inst[n_inst:]],
        "tokens_few": tokens_all[perm_few[:n_few]],
        "tokens_few_te": tokens_all[perm_few[n_few:]],
        "X_all": x_all,
        "X_inst": x_all[perm_inst[:n_inst]],
        "Y_src_inst": np.stack([b1[perm_inst[:n_inst]], b2[perm_inst[:n_inst]], b2b[perm_inst[:n_inst]]], axis=1),
        "X_te": x_all[perm_inst[n_inst:]],
        "Y_src_te": np.stack([b1[perm_inst[n_inst:]], b2[perm_inst[n_inst:]], b2b[perm_inst[n_inst:]]], axis=1),
        "B2p_inst": b2_perp[perm_inst[:n_inst]],
        "B2p_te": b2_perp[perm_inst[n_inst:]],
        "X_few": x_all[perm_few[:n_few]],
        "B3_few": b3[perm_few[:n_few]],
        "B3p_few": b3_perp[perm_few[:n_few]],
        "X_few_te": x_all[perm_few[n_few:]],
        "B3_te": b3[perm_few[n_few:]],
        "B3p_te": b3_perp[perm_few[n_few:]],
    }


def make_rho_linear_quad_data(
    d: int,
    rho1: float,
    seed: int,
    n_tr: int = 24000,
    n_te: int = 6000,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Exact mixed linear+quadratic target y = sgn(a1 w1^T x + a2 q(x)).

    Uses exact spec coefficients:
      rho1=0.25 -> (a1=0.315, a2=0.949)
      rho1=0.45 -> (a1=0.565, a2=0.825)
    Also returns homologous (B1, B2) sharing (w1, U0) and orthogonal (B1, B2_perp)
    for multi-instantiation C_core_layer1 testing.
    """
    dev = get_device() if device is None else device
    if abs(rho1 - 0.25) < 1e-3:
        a1, a2 = 0.315, 0.949
    elif abs(rho1 - 0.45) < 1e-3:
        a1, a2 = 0.565, 0.825
    else:
        a1 = float(rho1 * math.sqrt(math.pi / 2.0))
        a1 = max(0.0, min(0.999, a1))
        a2 = math.sqrt(max(1e-6, 1.0 - a1 * a1))

    rng = np.random.default_rng(seed)
    q_basis = sample_haar_ortho_np(d, rng)
    q_perp = sample_haar_ortho_np(d, rng)
    n_tot = n_tr + n_te
    x_np = rng.standard_normal((n_tot, d)).astype(np.float64)

    def _build_pair(basis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = x_np @ basis.T
        lin = s[:, 0]
        n_pairs = d // 2
        q_pos = (s[:, 0::2] * s[:, 1::2]).sum(axis=1) / math.sqrt(n_pairs)
        # B2 flips half the quadratic pair signs while sharing the exact same basis & w1
        signs = np.ones(n_pairs, dtype=np.float64)
        signs[n_pairs // 2:] = -1.0
        q_hom = ((s[:, 0::2] * s[:, 1::2]) * signs[None, :]).sum(axis=1) / math.sqrt(n_pairs)
        y1 = ((a1 * lin + a2 * q_pos) > 0.0).astype(np.float32)
        y2 = ((a1 * lin + a2 * q_hom) > 0.0).astype(np.float32)
        return y1, y2, lin

    b1, b2, lin1 = _build_pair(q_basis)
    b1_p, _, _ = _build_pair(q_perp)
    emp_rho1 = float(np.mean((2.0 * b1[n_tr:] - 1.0) * lin1[n_tr:]))
    return {
        "a1": a1, "a2": a2, "target_rho1": float(rho1), "empirical_rho1_test": emp_rho1,
        "X_tr": torch.tensor(x_np[:n_tr].astype(np.float32), device=dev),
        "X_te": torch.tensor(x_np[n_tr:].astype(np.float32), device=dev),
        "B1_tr": torch.tensor(b1[:n_tr], device=dev),
        "B1_te": torch.tensor(b1[n_tr:], device=dev),
        "B2_tr": torch.tensor(b2[:n_tr], device=dev),
        "B2_te": torch.tensor(b2[n_tr:], device=dev),
        "B2p_tr": torch.tensor(b1_p[:n_tr], device=dev),
        "B2p_te": torch.tensor(b1_p[n_tr:], device=dev),
    }


def make_task_t2_sequence_seed(
    seed: int,
    seq_len: int = 4,
    d_in: int = 16,
    r_sub: int = 4,
    n_inst: int = 8000,
    n_few: int = 400,
    n_te: int = 3000,
) -> Dict[str, Any]:
    """Task T2: Continuous 4-token compositional bilinear parity.

    x_1..x_T in R^{d_in}, shared concept subspace U_0 in R^{r x d_in}.
    4-cycle pairwise bilinear energies e_{ts}(U) = (x_t^T U^T U x_s) / sqrt(r)
    for (t,s) in {(0,1), (0,2), (1,3), (2,3)} with exact Walsh-Hadamard signs:
      B1 = sgn(+e01 + e02 + e13 + e23)
      B2 = sgn(+e01 - e02 + e13 - e23)
      B3 = sgn(+e01 - e02 - e13 + e23)   (Joint Bayes ~ 0.50 <= 0.55!)
      B2_perp, B3_perp use orthogonal subspace U_perp.
    """
    rng = np.random.default_rng(seed)
    q_all = sample_haar_ortho_np(d_in, rng)
    u0 = q_all[:r_sub]
    up = q_all[r_sub:2 * r_sub]
    n_tot = n_inst + n_few + n_te
    x = rng.standard_normal((n_tot, seq_len, d_in)).astype(np.float64)

    def _pair_energies(u: np.ndarray) -> np.ndarray:
        z = x @ u.T  # (N, T, r)
        pairs = ((0, 1), (0, 2), (1, 3), (2, 3))
        cols = [(z[:, t] * z[:, s]).sum(axis=-1) / math.sqrt(r_sub) for t, s in pairs]
        return np.stack(cols, axis=1)  # (N, 4)

    e0 = _pair_energies(u0)
    ep = _pair_energies(up)
    c1 = np.array([1, 1, 1, 1], dtype=np.float64)
    c2 = np.array([1, -1, 1, -1], dtype=np.float64)
    c3 = np.array([1, -1, -1, 1], dtype=np.float64)
    b1 = ((e0 @ c1) > 0.0).astype(np.float32)
    b2 = ((e0 @ c2) > 0.0).astype(np.float32)
    b3 = ((e0 @ c3) > 0.0).astype(np.float32)
    b2p = ((ep @ c2) > 0.0).astype(np.float32)
    b3p = ((ep @ c3) > 0.0).astype(np.float32)

    jb = empirical_joint_bayes([b1, b2], b3)
    jb_p = empirical_joint_bayes([b1, b2], b3p)
    assert jb <= 0.55 and jb_p <= 0.55, f"Task T2 Joint Bayes leakage: {jb:.4f}, {jb_p:.4f}"
    x32 = x.astype(np.float32)
    return {
        "seq_len": seq_len,
        "d_in": d_in,
        "joint_bayes_B3": jb,
        "joint_bayes_B3_perp": jb_p,
        "X_inst": x32[:n_inst],
        "Y_src_inst": np.stack([b1[:n_inst], b2[:n_inst]], axis=1),
        "X_few": x32[n_inst:n_inst + n_few],
        "B3_few": b3[n_inst:n_inst + n_few],
        "B3p_few": b3p[n_inst:n_inst + n_few],
        "X_te": x32[n_inst + n_few:],
        "Y_src_te": np.stack([b1[n_inst + n_few:], b2[n_inst + n_few:]], axis=1),
        "B3_te": b3[n_inst + n_few:],
        "B3p_te": b3p[n_inst + n_few:],
        "B2p_inst": b2p[:n_inst],
        "B2p_te": b2p[n_inst + n_few:],
    }


# ---------------------------------------------------------------------------
# Fast Batched MLP Training (Arbitrary Depth & Activation, Biased/Unbiased)
# ---------------------------------------------------------------------------

def apply_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    act = activation.lower()
    if act == "relu":
        return F.relu(x)
    if act == "gelu":
        return F.gelu(x)
    if act == "silu":
        return F.silu(x)
    if act == "tanh":
        return torch.tanh(x)
    if act == "leaky_relu":
        return F.leaky_relu(x, negative_slope=0.01)
    raise ValueError(f"Unsupported activation: {activation}")


def train_batched_mlp(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    dims: Sequence[int],
    activation: str = "relu",
    bias: bool = False,
    steps: int = 4000,
    lr: float = 5e-3,
    wd: float = 2e-2,
    batch_size: int = 512,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]]]:
    """Train B independent MLPs of arbitrary depth in parallel via torch.bmm."""
    dev = get_device() if device is None else device
    if x_tr.ndim != 3:
        raise ValueError("x_tr must have shape (B, N, d_in).")
    bsz_models, n_tr, _ = x_tr.shape
    if y_tr.ndim == 2:
        y_t = y_tr.unsqueeze(-1)
    else:
        y_t = y_tr
    assert y_t.shape[-1] == dims[-1], f"y_tr out dim {y_t.shape[-1]} != dims[-1] {dims[-1]}"

    torch.manual_seed(seed)
    ws: List[torch.Tensor] = []
    bs: Optional[List[torch.Tensor]] = [] if bias else None
    params: List[torch.Tensor] = []
    n_layers = len(dims) - 1
    for l_idx in range(n_layers):
        scale = math.sqrt(2.0 / dims[l_idx]) if l_idx < n_layers - 1 else math.sqrt(1.0 / dims[l_idx])
        w = (torch.randn(bsz_models, dims[l_idx + 1], dims[l_idx], device=dev) * scale).requires_grad_(True)
        ws.append(w)
        params.append(w)
        if bias and bs is not None:
            b = torch.zeros(bsz_models, dims[l_idx + 1], device=dev, requires_grad=True)
            bs.append(b)
            params.append(b)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    use_mb = batch_size < n_tr
    for _ in range(steps):
        if use_mb:
            idx = torch.randint(0, n_tr, (batch_size,), device=dev)
            xb = x_tr[:, idx, :]
            yb = y_t[:, idx, :]
        else:
            xb = x_tr
            yb = y_t
        h = xb
        for l_idx in range(n_layers):
            h = torch.bmm(h, ws[l_idx].transpose(1, 2))
            if bs is not None:
                h = h + bs[l_idx].unsqueeze(1)
            if l_idx < n_layers - 1:
                h = apply_activation(h, activation)
        loss = F.binary_cross_entropy_with_logits(h, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    return [w.detach() for w in ws], (None if bs is None else [b.detach() for b in bs])


def eval_batched_mlp_acc(
    ws: Sequence[torch.Tensor],
    bs: Optional[Sequence[torch.Tensor]],
    x: torch.Tensor,
    y: torch.Tensor,
    activation: str = "relu",
) -> Tuple[np.ndarray, np.ndarray]:
    y_t = y.unsqueeze(-1) if y.ndim == 2 else y
    n_layers = len(ws)
    with torch.no_grad():
        h = x
        for l_idx in range(n_layers):
            h = torch.bmm(h, ws[l_idx].transpose(1, 2))
            if bs is not None:
                h = h + bs[l_idx].unsqueeze(1)
            if l_idx < n_layers - 1:
                h = apply_activation(h, activation)
        acc = ((h > 0.0).float() == y_t).float().mean(dim=(1, 2)).cpu().numpy()
        loss = F.binary_cross_entropy_with_logits(h, y_t, reduction="none").mean(dim=(1, 2)).cpu().numpy()
    return acc, loss


def eval_single_mlp_np_acc(
    ws: Sequence[np.ndarray],
    bs: Optional[Sequence[Optional[np.ndarray]]],
    x_np: np.ndarray,
    y_np: np.ndarray,
    activation: str = "relu",
) -> float:
    h = np.asarray(x_np, dtype=np.float64)
    n_layers = len(ws)
    act = activation.lower()
    for l_idx in range(n_layers):
        h = h @ ws[l_idx].T
        if bs is not None and bs[l_idx] is not None:
            h = h + bs[l_idx]
        if l_idx < n_layers - 1:
            if act == "relu":
                h = np.maximum(0.0, h)
            elif act == "gelu":
                h = F.gelu(torch.from_numpy(h)).numpy()
            elif act == "silu":
                h = h / (1.0 + np.exp(-np.clip(h, -500.0, 500.0)))
            elif act == "tanh":
                h = np.tanh(h)
            else:
                h = apply_activation(torch.from_numpy(h), act).numpy()
    yt = y_np[:, None] if (h.ndim == 2 and y_np.ndim == 1) else y_np
    return float(np.mean((h > 0.0) == (yt > 0.5)))


def mlp_tensors_to_np(
    ws: Sequence[torch.Tensor],
    bs: Optional[Sequence[torch.Tensor]],
    idx: int,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]]]:
    wn = [w[idx].detach().cpu().to(torch.float64).numpy() for w in ws]
    bn = None if bs is None else [b[idx].detach().cpu().to(torch.float64).numpy() for b in bs]
    return wn, bn


# ---------------------------------------------------------------------------
# Per-Block Hidden Haar-O(d_hid) Rotational Symmetry-Breaking (ResMLP / Trans)
# ---------------------------------------------------------------------------

def _block_folding_stats_resmlp(
    model: smr.SmallResMLP,
    block_idx: int,
    z: torch.Tensor,
    q_mat: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """Compute (E_bend_raw, r_bend) for a ResMLP with optional hidden O(d_hid) Q in block_idx."""
    # Forward pass applying Q to w1 output & Q^T to w2 input inside block_idx (functional twin).
    h = z
    for idx, blk in enumerate(model.blocks):
        hn = blk.norm(h)
        pre = F.linear(hn, blk.w1.weight, blk.w1.bias)
        if q_mat is not None and idx == block_idx:
            pre = torch.matmul(pre, q_mat.transpose(-1, -2))
        act_h = blk.act(pre)
        if q_mat is not None and idx == block_idx:
            act_h = torch.matmul(act_h, q_mat)
        upd = F.linear(act_h, blk.w2.weight, blk.w2.bias)
        h = h + upd
    if model.final_norm is not None:
        h = model.final_norm(h)
    y = model.out_proj(h)
    # y shape (M, d_out)
    d_out = y.shape[-1]
    if d_out == 1:
        g = torch.autograd.grad(y.sum(), z, create_graph=False, retain_graph=False)[0]
        j = g.unsqueeze(1)
    else:
        grads = []
        for o in range(d_out):
            go = torch.autograd.grad(y[:, o].sum(), z, create_graph=False, retain_graph=(o < d_out - 1))[0]
            grads.append(go)
        j = torch.stack(grads, dim=1)
    with torch.no_grad():
        j_bar = j.mean(dim=0, keepdim=True)
        jc = j - j_bar
        sigma = torch.einsum("moi,moj->ij", jc, jc) / float(z.shape[0])
        sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
        eigs = torch.linalg.eigvalsh(sigma).clamp_min(0.0)
        esum = float(eigs.sum().item())
        if esum <= 1e-30:
            return 0.0, 0.0
        p = (eigs / esum).cpu().numpy()
        p = p[p > 0.0]
        rb = float(math.exp(-float(np.sum(p * np.log(p)))))
        return esum, rb


def compute_resmlp_block_z_rot_joint(
    model: smr.SmallResMLP,
    block_idx: int,
    n_probes: int = 512,
    n_rot: int = 16,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Compute Haar-O(d_hid) rotational Z_rot_joint inside one ResMLP block."""
    dev = get_device() if device is None else device
    m_copy = copy.deepcopy(model).to(device=dev, dtype=torch.float64)
    m_copy.eval()
    d_in = m_copy.d_in
    d_hid = m_copy.d_hidden
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    zh = torch.randn((n_probes // 2, d_in), generator=gen, dtype=torch.float64)
    z_base = torch.cat([zh, -zh], dim=0).to(device=dev)

    z0 = z_base.clone().detach().requires_grad_(True)
    e0, r0 = _block_folding_stats_resmlp(m_copy, block_idx, z0, q_mat=None)

    eq, rq = [], []
    for k in range(n_rot):
        qk = sample_haar_ortho_torch(d_hid, seed=int(seed) + 1009 * (k + 1) + 97 * block_idx, device=dev, dtype=torch.float64)
        zk = z_base.clone().detach().requires_grad_(True)
        ek, rk = _block_folding_stats_resmlp(m_copy, block_idx, zk, q_mat=qk)
        eq.append(ek)
        rq.append(rk)
    e_arr = np.asarray(eq, dtype=np.float64)
    r_arr = np.asarray(rq, dtype=np.float64)
    e_sd = float(np.std(e_arr, ddof=1)) if n_rot > 1 else 0.0
    r_sd = float(np.std(r_arr, ddof=1)) if n_rot > 1 else 0.0
    z_e = float((e0 - float(np.mean(e_arr))) / e_sd) if e_sd > 1e-15 else 0.0
    z_r = float(abs(r0 - float(np.mean(r_arr))) / r_sd) if r_sd > 1e-4 else 0.0
    z_j = float(math.sqrt(0.5 * (max(0.0, z_e) ** 2 + z_r ** 2)))
    return {
        "E_bend_raw": float(e0),
        "r_bend": float(r0),
        "Z_rot_energy": z_e,
        "Z_rot_rank": z_r,
        "Z_rot_joint": z_j,
    }


def _block_folding_stats_transformer_ffn(
    model: smr.SmallTransformer,
    layer_idx: int,
    h_in: torch.Tensor,
    q_mat: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    h = h_in
    for idx, blk in enumerate(model.blocks):
        bsz, seq_len, _ = h.shape
        hn = blk.norm1(h)
        q = blk.q_proj(hn).view(bsz, seq_len, blk.n_heads, blk.d_head).transpose(1, 2)
        k = blk.k_proj(hn).view(bsz, seq_len, blk.n_heads, blk.d_head).transpose(1, 2)
        v = blk.v_proj(hn).view(bsz, seq_len, blk.n_heads, blk.d_head).transpose(1, 2)
        sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(blk.d_head)
        if blk.causal:
            cm = torch.triu(torch.ones((seq_len, seq_len), device=h.device, dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(cm.unsqueeze(0).unsqueeze(0), float("-inf"))
        at = F.softmax(sc, dim=-1)
        ctx = torch.matmul(at, v).transpose(1, 2).contiguous().view(bsz, seq_len, blk.d_model)
        h = h + blk.o_proj(ctx)

        hf = blk.norm2(h)
        pre = blk.ff1(hf)
        if q_mat is not None and idx == layer_idx:
            pre = torch.matmul(pre, q_mat.transpose(-1, -2))
        act_f = blk.act(pre)
        if q_mat is not None and idx == layer_idx:
            act_f = torch.matmul(act_f, q_mat)
        h = h + blk.ff2(act_f)
    if model.final_norm is not None:
        h = model.final_norm(h)
    if model.pool == "last":
        hp = h[:, -1, :]
    elif model.pool == "mean":
        hp = h.mean(dim=1)
    else:
        hp = h
    y = model.head(hp)
    d_out = y.shape[-1]
    d_flat = h_in.shape[1] * h_in.shape[2]
    if d_out == 1:
        g = torch.autograd.grad(y.sum(), h_in, create_graph=False, retain_graph=False)[0]
        j = g.reshape(h_in.shape[0], 1, d_flat)
    else:
        grads = []
        for o in range(d_out):
            go = torch.autograd.grad(y[:, o].sum(), h_in, create_graph=False, retain_graph=(o < d_out - 1))[0]
            grads.append(go.reshape(h_in.shape[0], d_flat))
        j = torch.stack(grads, dim=1)
    with torch.no_grad():
        j_bar = j.mean(dim=0, keepdim=True)
        jc = j - j_bar
        sigma = torch.einsum("moi,moj->ij", jc, jc) / float(h_in.shape[0])
        sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
        eigs = torch.linalg.eigvalsh(sigma).clamp_min(0.0)
        esum = float(eigs.sum().item())
        if esum <= 1e-30:
            return 0.0, 0.0
        p = (eigs / esum).cpu().numpy()
        p = p[p > 0.0]
        rb = float(math.exp(-float(np.sum(p * np.log(p)))))
        return esum, rb


def compute_transformer_ffn_z_rot_joint(
    model: smr.SmallTransformer,
    layer_idx: int,
    seq_len: int = 2,
    n_probes: int = 128,
    n_rot: int = 12,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Compute Haar-O(d_ff) rotational Z_rot_joint for one Transformer FFN block."""
    dev = get_device() if device is None else device
    m_copy = copy.deepcopy(model).to(device=dev, dtype=torch.float64)
    m_copy.eval()
    dm = m_copy.d_model
    d_ff = m_copy.d_ff
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    zh = torch.randn((n_probes // 2, seq_len, dm), generator=gen, dtype=torch.float64)
    h_base = torch.cat([zh, -zh], dim=0).to(device=dev)

    h0 = h_base.clone().detach().requires_grad_(True)
    e0, r0 = _block_folding_stats_transformer_ffn(m_copy, layer_idx, h0, q_mat=None)

    eq, rq = [], []
    for k in range(n_rot):
        qk = sample_haar_ortho_torch(d_ff, seed=int(seed) + 2011 * (k + 1) + 131 * layer_idx, device=dev, dtype=torch.float64)
        hk = h_base.clone().detach().requires_grad_(True)
        ek, rk = _block_folding_stats_transformer_ffn(m_copy, layer_idx, hk, q_mat=qk)
        eq.append(ek)
        rq.append(rk)
    e_arr = np.asarray(eq, dtype=np.float64)
    r_arr = np.asarray(rq, dtype=np.float64)
    e_sd = float(np.std(e_arr, ddof=1)) if n_rot > 1 else 0.0
    r_sd = float(np.std(r_arr, ddof=1)) if n_rot > 1 else 0.0
    z_e = float((e0 - float(np.mean(e_arr))) / e_sd) if e_sd > 1e-15 else 0.0
    z_r = float(abs(r0 - float(np.mean(r_arr))) / r_sd) if r_sd > 1e-4 else 0.0
    z_j = float(math.sqrt(0.5 * (max(0.0, z_e) ** 2 + z_r ** 2)))
    return {
        "E_bend_raw": float(e0),
        "r_bend": float(r0),
        "Z_rot_energy": z_e,
        "Z_rot_rank": z_r,
        "Z_rot_joint": z_j,
    }


def apply_global_ortho_resmlp(data: Dict[str, Any], q_res: np.ndarray) -> Dict[str, Any]:
    """Apply exact global orthogonal residual rotation Q_res in O(d_model) to ResMLP dict."""
    out = copy.deepcopy(data)
    out["W_in"] = q_res @ np.asarray(out["W_in"], dtype=np.float64)
    for blk in out["blocks"]:
        blk["W1"] = np.asarray(blk["W1"], dtype=np.float64) @ q_res.T
        blk["W2"] = q_res @ np.asarray(blk["W2"], dtype=np.float64)
    out["W_out"] = np.asarray(out["W_out"], dtype=np.float64) @ q_res.T
    return out


def apply_global_ortho_transformer(data: Dict[str, Any], q_res: np.ndarray) -> Dict[str, Any]:
    """Apply exact global orthogonal residual rotation Q_res in O(d_model) to Transformer dict."""
    out = copy.deepcopy(data)
    out["token_embed"] = np.asarray(out["token_embed"], dtype=np.float64) @ q_res.T
    if out.get("pos_embed") is not None:
        out["pos_embed"] = np.asarray(out["pos_embed"], dtype=np.float64) @ q_res.T
    for blk in out["blocks"]:
        for key in ("W_Q", "W_K", "W_V"):
            arr = np.asarray(blk[key], dtype=np.float64)
            blk[key] = np.einsum("hdm,km->hdk", arr, q_res)
        arr_o = np.asarray(blk["W_O"], dtype=np.float64)
        blk["W_O"] = np.einsum("km,hmd->hkd", q_res, arr_o)
        blk["W_ff1"] = np.asarray(blk["W_ff1"], dtype=np.float64) @ q_res.T
        blk["W_ff2"] = q_res @ np.asarray(blk["W_ff2"], dtype=np.float64)
    out["W_head"] = np.asarray(out["W_head"], dtype=np.float64) @ q_res.T
    return out


def compute_continuous_transformer_overlap_null(
    raw_a: Dict[str, Any],
    raw_b: Dict[str, Any],
    n_null: int = 16,
    seed: int = 0,
    n_restarts: int = 4,
) -> Dict[str, Any]:
    """Exact Theorem-4 Haar-O(d_in) input-rotation null for continuous-input Transformers (Task T2).

    Where raw['token_embed'] stores W_in.T of shape (d_in, d_model), rotates input
    coordinates via E_b <- R_b^T E_b (equivalently W_in <- W_in R_b).
    """
    rng = np.random.default_rng(seed)
    d_in = int(raw_b["token_embed"].shape[0])
    samples: List[List[float]] = []
    for b_idx in range(max(2, int(n_null))):
        surr = copy.deepcopy(raw_b)
        r_b = sample_haar_ortho_np(d_in, rng)
        surr["token_embed"] = r_b.T @ np.asarray(surr["token_embed"], dtype=np.float64)
        ov = smr.compute_component_overlap_transformer(
            raw_a, surr, n_restarts=n_restarts, seed=int(seed) + 97 * (b_idx + 1)
        )
        samples.append([float(x) for x in ov["C_core_per_layer"]])
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "null_mean_per_layer": [float(x) for x in np.mean(arr, axis=0)],
        "null_std_per_layer": [float(x) for x in np.std(arr, axis=0, ddof=1)],
        "null_samples": samples,
        "n_null": int(arr.shape[0]),
        "null_mode": "continuous_input_haar_rotation",
    }
