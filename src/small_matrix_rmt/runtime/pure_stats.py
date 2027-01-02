"""Pure stdlib + NumPy statistical tests (zero torch, zero scipy, float64)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[Sequence[float], np.ndarray]
_FPMIN = 1e-300


def _to_1d_f64(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be non-empty and contain only finite values.")
    return arr


def _lentz_step(aa: float, c: float, d: float) -> Tuple[float, float, float]:
    d = 1.0 + aa * d
    if abs(d) < _FPMIN:
        d = _FPMIN
    c = 1.0 + aa / c
    if abs(c) < _FPMIN:
        c = _FPMIN
    d = 1.0 / d
    return c, d, d * c


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (_FPMIN if abs(d) < _FPMIN else d)
    h = d
    for m in range(1, 4097):
        m2 = 2 * m
        c, d, del_e = _lentz_step(m * (b - m) * x / ((qam + m2) * (a + m2)), c, d)
        h *= del_e
        c, d, del_o = _lentz_step(-(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)), c, d)
        h *= del_o
        if abs(del_o - 1.0) <= 3e-16:
            return h
    raise RuntimeError(f"Incomplete beta CF did not converge (a={a}, b={b}, x={x}).")


def _reg_beta_pair(a: float, b: float, x: float, omx: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
        raise ValueError(f"a and b must be finite and > 0, got a={a}, b={b}.")
    if not (math.isfinite(x) and 0.0 <= x <= 1.0):
        raise ValueError(f"x must lie in [0, 1], got x={x}.")
    if x == 0.0 or x == 1.0:
        return x
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_beta_pair(b, a, omx, x)
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(omx)
    )
    if log_bt < -745.0:
        return 0.0
    val = math.exp(log_bt) * _betacf(a, b, x) / a
    return min(1.0, max(0.0, val))


def reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) via modified Lentz continued fraction."""
    af, bf, xf = float(a), float(b), float(x)
    return _reg_beta_pair(af, bf, xf, 1.0 - xf)


def student_t_test(
    x: ArrayLike, y: Optional[ArrayLike] = None, paired: bool = False
) -> Dict[str, float]:
    """Two-sided one-sample, paired, or Welch two-sample Student's t-test."""
    xa = _to_1d_f64(x, "x")
    if y is None:
        if paired or xa.size < 2:
            raise ValueError("One-sample t-test requires paired=False and len(x) >= 2.")
        mean_diff, var_x, df = float(np.mean(xa)), float(np.var(xa, ddof=1)), float(xa.size - 1)
        if var_x == 0.0:
            t_stat = 0.0 if mean_diff == 0.0 else math.copysign(math.inf, mean_diff)
            return {"t_stat": t_stat, "df": df, "p_two_sided": 1.0 if mean_diff == 0.0 else 0.0, "mean_diff": mean_diff}
        t_stat = mean_diff / math.sqrt(var_x / xa.size)
    elif paired:
        ya = _to_1d_f64(y, "y")
        if xa.size != ya.size:
            raise ValueError("Paired samples x and y must have equal length.")
        return student_t_test(xa - ya)
    else:
        ya = _to_1d_f64(y, "y")
        if xa.size < 2 or ya.size < 2:
            raise ValueError("Welch t-test requires at least 2 observations per sample.")
        mean_diff = float(np.mean(xa) - np.mean(ya))
        vx, vy = float(np.var(xa, ddof=1)) / xa.size, float(np.var(ya, ddof=1)) / ya.size
        v_sum = vx + vy
        if v_sum == 0.0:
            df = float(xa.size + ya.size - 2)
            t_stat = 0.0 if mean_diff == 0.0 else math.copysign(math.inf, mean_diff)
            return {"t_stat": t_stat, "df": df, "p_two_sided": 1.0 if mean_diff == 0.0 else 0.0, "mean_diff": mean_diff}
        df = (v_sum * v_sum) / ((vx * vx) / (xa.size - 1) + (vy * vy) / (ya.size - 1))
        t_stat = mean_diff / math.sqrt(v_sum)
    t2 = t_stat * t_stat
    p_two = _reg_beta_pair(0.5 * df, 0.5, df / (df + t2), t2 / (df + t2))
    return {"t_stat": float(t_stat), "df": float(df), "p_two_sided": float(p_two), "mean_diff": float(mean_diff)}


def _average_ranks(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(values, kind="mergesort")
    sv = values[order]
    cuts = np.flatnonzero(sv[1:] != sv[:-1]) + 1
    starts, ends = np.concatenate(([0], cuts)), np.concatenate((cuts, [values.size]))
    ranks = np.empty(values.size, dtype=np.float64)
    for s, e in zip(starts, ends):
        ranks[order[s:e]] = 0.5 * (s + e + 1)
    return ranks, ends - starts


def _mw_exact_p(u_stat: float, nx: int, ny: int) -> float:
    max_u = nx * ny
    u_min = min(int(round(u_stat)), max_u - int(round(u_stat)))
    dp = [[1] + [0] * max_u for _ in range(nx + 1)]
    for n in range(1, ny + 1):
        for m in range(1, nx + 1):
            row, prev = dp[m], dp[m - 1]
            for k in range(n, m * n + 1):
                row[k] += prev[k - n]
    return min(1.0, 2.0 * (sum(dp[nx][: u_min + 1]) / math.comb(nx + ny, nx)))


def mann_whitney_u(
    x: ArrayLike, y: ArrayLike, continuity: bool = True, method: str = "auto"
) -> Dict[str, float]:
    """Two-sided Mann-Whitney U (exact DP for small no-tie, tie-corrected normal otherwise)."""
    if method not in ("auto", "exact", "asymptotic"):
        raise ValueError(f"method must be 'auto', 'exact', or 'asymptotic', got {method!r}.")
    xa, ya = _to_1d_f64(x, "x"), _to_1d_f64(y, "y")
    nx, ny = int(xa.size), int(ya.size)
    n_tot = nx + ny
    ranks, ties = _average_ranks(np.concatenate([xa, ya]))
    u_stat = float(np.sum(ranks[:nx]) - 0.5 * nx * (nx + 1))
    has_ties = bool(np.any(ties > 1))
    tc = ties.astype(np.float64)
    tie_corr = float(np.sum(tc * tc * tc - tc)) / float(n_tot * (n_tot - 1))
    var_u = (nx * ny / 12.0) * (n_tot + 1.0 - tie_corr)
    diff = u_stat - 0.5 * nx * ny
    if var_u <= 0.0:
        z_stat = 0.0
    elif continuity:
        mag = max(abs(diff) - 0.5, 0.0)
        z_stat = math.copysign(mag, diff) / math.sqrt(var_u) if mag > 0.0 else 0.0
    else:
        z_stat = diff / math.sqrt(var_u)
    if method == "exact" and has_ties:
        raise ValueError("method='exact' requires no ties.")
    if method == "exact" or (method == "auto" and not has_ties and nx <= 12 and ny <= 12):
        p_two = _mw_exact_p(u_stat, nx, ny)
    else:
        p_two = 1.0 if var_u <= 0.0 else float(math.erfc(abs(z_stat) / math.sqrt(2.0)))
    return {"u_stat": u_stat, "z_stat": float(z_stat), "p_two_sided": float(p_two), "auroc": u_stat / (nx * ny)}


def exact_signed_auroc(
    pos: ArrayLike, neg: ArrayLike, direction: int = 1, tol: float = 1e-12
) -> Dict[str, Any]:
    """Tie-tolerant pre-declared directional signed AUROC (never max(A, 1 - A))."""
    if direction not in (1, -1) or not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError(f"Expected direction in (+1, -1) and finite tol >= 0, got {direction}, {tol}.")
    p = _to_1d_f64(pos, "pos") * float(direction)
    n = np.sort(_to_1d_f64(neg, "neg") * float(direction))
    lt = np.searchsorted(n, p - tol, side="left")
    le = np.searchsorted(n, p + tol, side="right")
    ties = int(np.sum(le - lt))
    u_stat = float(np.sum(lt)) + 0.5 * ties
    return {
        "auroc": u_stat / float(p.size * n.size),
        "u_stat": u_stat,
        "ties": ties,
        "direction": int(direction),
        "tol": float(tol),
        "n_pos": int(p.size),
        "n_neg": int(n.size),
    }
