"""Gauge canonicalization, surgical perturbations, and alignment utilities.

Implements architecture-matched canonical gauge quotients in float64:
  1. ``canonical_balance_mlp``: Theorem 3 Grounded Graph-Laplacian balancing
     for arbitrary-depth (biased or unbiased) positively 1-homogeneous MLPs,
     invariant to machine precision under G_full = (P_l, D_l, gamma_l).
  2. ``canonical_balance_resmlp``: Exact 1-step closed-form within-block
     balancing for Pre-RMSNorm/Pre-LN residual MLP blocks
     ``h + W2 phi(W1 norm(h))``, preserving locked residual-stream scale.
  3. ``canonical_balance_attention_head`` & ``canonical_balance_transformer``:
     Exact GL(d_h)-invariant bilinear circuits M_QK = W_Q^T W_K and
     M_VO = W_O W_V with balanced SVD canonical factors.
  4. Surgical perturbation utilities for invariance checks and adversarial tests:
     ``apply_full_gauge_transform``, ``apply_one_sided_permutation``,
     ``apply_paired_orthogonal_rotation``, ``apply_residual_block_permutation``,
     ``apply_attention_head_gl_gauge``, ``apply_attention_head_permutation``,
     and ``apply_attention_broken_permutation``.
  5. ``align_networks_gauge``: Two-step Git Re-Basin Hungarian alignment
     supporting ``trunk_only=True`` (free-output trunk alignment).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


# ---------------------------------------------------------------------------
# Internal float64 helpers
# ---------------------------------------------------------------------------

def _to_numpy_f64(x: ArrayLike) -> np.ndarray:
    """Convert numpy array or torch tensor to contiguous float64 numpy array."""
    if isinstance(x, torch.Tensor):
        return np.asarray(x.detach().cpu().to(torch.float64).numpy(), dtype=np.float64, order="C").copy()
    return np.array(x, dtype=np.float64, copy=True, order="C")


def _normalize_weights_biases(
    weights: Sequence[ArrayLike],
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]], Tuple[int, ...]]:
    """Validate and convert layer weight/bias lists to float64 numpy arrays."""
    if len(weights) < 1:
        raise ValueError("weights must contain at least one layer matrix.")
    w_list = [_to_numpy_f64(w) for w in weights]
    for idx, w in enumerate(w_list):
        if w.ndim != 2:
            raise ValueError(f"Weight layer {idx} must be 2D, got shape {w.shape}.")
        if idx > 0 and w.shape[1] != w_list[idx - 1].shape[0]:
            raise ValueError(
                f"Shape mismatch between layer {idx - 1} {w_list[idx - 1].shape} and layer {idx} {w.shape}."
            )
    dims = (w_list[0].shape[1],) + tuple(w.shape[0] for w in w_list)

    b_list: Optional[List[Optional[np.ndarray]]] = None
    if biases is not None:
        if len(biases) != len(w_list):
            raise ValueError(f"biases length ({len(biases)}) must match weights length ({len(w_list)}).")
        b_list = []
        for idx, b in enumerate(biases):
            if b is None:
                b_list.append(None)
            else:
                b_arr = _to_numpy_f64(b)
                if b_arr.ndim != 1 or b_arr.shape[0] != w_list[idx].shape[0]:
                    raise ValueError(
                        f"Bias layer {idx} must have shape ({w_list[idx].shape[0]},), got {b_arr.shape}."
                    )
                b_list.append(b_arr)
    return w_list, b_list, dims


def _sample_haar_orthogonal_np(d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Q ~ Haar(O(d)) via QR with positive diagonal sign correction."""
    z = rng.standard_normal((d, d))
    q, r = np.linalg.qr(z)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    return q * diag[None, :]


def _sample_non_identity_perm(d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random non-identity permutation of length d (when d >= 2)."""
    p = rng.permutation(d)
    if d >= 2:
        for _ in range(16):
            if not np.array_equal(p, np.arange(d)):
                break
            p = rng.permutation(d)
        if np.array_equal(p, np.arange(d)):
            p = np.roll(np.arange(d), 1)
    return p.astype(np.int64)


def _sample_gl_np(d: int, rng: np.random.Generator, cond_scale: float = 1.5) -> np.ndarray:
    """Sample a well-conditioned invertible matrix in GL(d) via U diag(s) V^T."""
    u = _sample_haar_orthogonal_np(d, rng)
    v = _sample_haar_orthogonal_np(d, rng)
    log_span = math.log(max(float(cond_scale), 1.0001))
    s = np.exp(rng.uniform(-0.5 * log_span, 0.5 * log_span, size=d))
    return (u * s[None, :]) @ v.T


def _logsumexp_rows(log_mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute row-wise log(sum(exp(log_mat))) safely for masked entries."""
    out = np.full(log_mat.shape[0], -np.inf, dtype=np.float64)
    row_has = np.any(mask, axis=1)
    if not np.any(row_has):
        return out
    sub = np.where(mask[row_has], log_mat[row_has], -np.inf)
    m = np.max(sub, axis=1, keepdims=True)
    s = np.sum(np.exp(sub - m), axis=1)
    out[row_has] = m[:, 0] + np.log(s)
    return out


def _copy_block_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-copy an extracted ResMLP or Transformer weight dict."""
    return copy.deepcopy(data)


# ---------------------------------------------------------------------------
# 1. Theorem 3 Grounded Graph-Laplacian Balancing (MLP)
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
    """Compute Grounded Graph-Laplacian canonical balancing (Theorem 3a).

    Minimizes Phi(u) = sum_l ||D_l W_l D_{l-1}^{-1}||_F^2 with clamped boundary
    conditions u_0 = 0, u_L = 0 via overflow-proof log-space symmetric block
    coordinate descent. Strictly dead hidden neurons (||r_i||_2 <= dead_tol or
    ||c_i||_2 <= dead_tol) are pruned iteratively without changing tensor shapes.

    For biased positively 1-homogeneous activations (``relu`` or ``leaky_relu``),
    any zero-row neuron (``||r_i||_2 <= dead_tol``) with nonzero outgoing column
    and ``phi(b_i) != 0`` is functionally active: its exact constant contribution
    ``W_{l+1}[:, i] * phi(b_i)`` is folded into ``b_{l+1}`` before pruning so
    the functional mapping ``f(x)`` is preserved to machine precision.

    Returns:
        Dict with ``W_bal``, Frobenius-normalized ``W_hat``, ``b_bal``,
        canonicalized biases ``b_hat`` (or None), hidden log-scales ``u_star``,
        diagonal scales ``D_star``, layer Frobenius norms ``fro_norms``,
        ``scale_product``, ``alive_masks``, ``n_dead``, ``n_iter``,
        ``max_imbalance``, ``converged``, and ``dims``.
    """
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

    # Iteratively prune dead hidden neurons to a fixed point.
    # Zero-row neurons with active bias (phi(b_i) != 0) fold their exact offset into b_{l+1}.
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
                                    b_work[h + 1] = np.zeros(w_work[h + 1].shape[0], dtype=np.float64)
                                b_work[h + 1] = b_work[h + 1] + w_work[h + 1][:, i] * phi_b
                    b_work[h][newly_dead] = 0.0
                alive_masks[h] = new_alive
                w_work[h][newly_dead, :] = 0.0
                w_work[h + 1][:, newly_dead] = 0.0
                changed = True

    n_dead = int(sum(int(np.sum(~m)) for m in alive_masks))

    # Precompute log(W_ij^2) masks for overflow-proof exact log-space updates.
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


# ---------------------------------------------------------------------------
# 2. Pre-RMSNorm / Pre-LN Residual MLP Closed-Form 1-Step Balancing
# ---------------------------------------------------------------------------

def canonical_balance_resmlp(
    resmlp_blocks: Dict[str, Any],
    dead_tol: float = 0.0,
) -> Dict[str, Any]:
    """Closed-form 1-step within-block balancing for Pre-RMSNorm/Pre-LN ResMLP.

    For each residual block ``h + W2 phi(W1 norm(h))``, the residual stream locks
    both endpoints of the block, so minimizing ``||D W1||_F^2 + ||W2 D^{-1}||_F^2``
    has the exact closed-form unique optimum:
        d_i* = sqrt(||(W2)_{:, i}||_2 / ||(W1)_{i, :}||_2)
    which preserves exact residual-stream scale and absorbs both per-neuron
    positive rescaling ``D`` and within-block uniform positive scaling ``gamma``.

    ``W_in``, ``W_out``, and residual-stream scales are NOT altered, preserving
    the exact functional mapping ``f(x)`` for positively 1-homogeneous ``phi``.
    """
    data = _copy_block_dict(resmlp_blocks)
    balanced_blocks: List[Dict[str, Any]] = []
    n_dead_total = 0

    for blk in data["blocks"]:
        w1 = _to_numpy_f64(blk["W1"])
        w2 = _to_numpy_f64(blk["W2"])
        b1 = None if blk.get("b1") is None else _to_numpy_f64(blk["b1"])
        b2 = None if blk.get("b2") is None else _to_numpy_f64(blk["b2"])
        nw = None if blk.get("norm_weight") is None else _to_numpy_f64(blk["norm_weight"])
        norm_absorbed = False
        if nw is not None:
            # Absorb Pre-RMSNorm elementwise gain into downstream W1: W1 @ diag(g).
            w1 = w1 * nw[None, :]
            nw_canon: Optional[np.ndarray] = np.ones_like(nw)
            norm_absorbed = True
        else:
            nw_canon = None

        r_norms = np.linalg.norm(w1, axis=1)
        c_norms = np.linalg.norm(w2, axis=0)
        alive = (r_norms > dead_tol) & (c_norms > dead_tol)
        dead = ~alive
        n_dead = int(np.sum(dead))
        n_dead_total += n_dead

        w1_b = w1.copy()
        w2_b = w2.copy()
        b1_b = None if b1 is None else b1.copy()
        b2_b = None if b2 is None else b2.copy()
        d_star = np.ones(w1.shape[0], dtype=np.float64)

        if np.any(dead):
            w1_b[dead, :] = 0.0
            w2_b[:, dead] = 0.0
            if b1_b is not None:
                b1_b[dead] = 0.0

        if np.any(alive):
            log_d = 0.5 * (np.log(c_norms[alive]) - np.log(r_norms[alive]))
            d_star[alive] = np.exp(log_d)
            w1_b[alive, :] = w1_b[alive, :] * d_star[alive, None]
            w2_b[:, alive] = w2_b[:, alive] / d_star[None, alive]
            if b1_b is not None:
                b1_b[alive] = b1_b[alive] * d_star[alive]

        fro1 = float(np.linalg.norm(w1_b, ord="fro"))
        fro2 = float(np.linalg.norm(w2_b, ord="fro"))
        den1 = fro1 if fro1 > 0.0 else 1.0
        den2 = fro2 if fro2 > 0.0 else 1.0

        balanced_blocks.append(
            {
                "W1_bal": w1_b,
                "W2_bal": w2_b,
                "W1_hat": w1_b / den1,
                "W2_hat": w2_b / den2,
                "b1_bal": b1_b,
                "b2_bal": b2_b,
                "b1_hat": None if b1_b is None else b1_b / den1,
                "b2_hat": None if b2_b is None else b2_b / (den1 * den2),
                "norm_weight": nw_canon,
                "norm_absorbed": norm_absorbed,
                "D_star": d_star,
                "fro1": fro1,
                "fro2": fro2,
                "alive_mask": alive,
                "n_dead": n_dead,
            }
        )

    w_in = _to_numpy_f64(data["W_in"])
    w_out = _to_numpy_f64(data["W_out"])
    fnw = None if data.get("final_norm_weight") is None else _to_numpy_f64(data["final_norm_weight"])
    final_norm_absorbed = False
    if fnw is not None:
        # Absorb final Pre-RMSNorm elementwise gain into readout W_out: W_out @ diag(g_out).
        w_out = w_out * fnw[None, :]
        fnw_canon: Optional[np.ndarray] = np.ones_like(fnw)
        final_norm_absorbed = True
    else:
        fnw_canon = None
    fro_in = float(np.linalg.norm(w_in, ord="fro"))
    fro_out = float(np.linalg.norm(w_out, ord="fro"))

    return {
        "architecture": "resmlp",
        "d_in": int(data["d_in"]),
        "d_model": int(data["d_model"]),
        "d_hidden": int(data["d_hidden"]),
        "d_out": int(data["d_out"]),
        "n_blocks": len(balanced_blocks),
        "activation": data.get("activation", "relu"),
        "W_in": w_in,
        "W_in_hat": w_in / (fro_in if fro_in > 0.0 else 1.0),
        "b_in": None if data.get("b_in") is None else _to_numpy_f64(data["b_in"]),
        "final_norm_weight": fnw_canon,
        "final_norm_absorbed": final_norm_absorbed,
        "W_out": w_out,
        "W_out_hat": w_out / (fro_out if fro_out > 0.0 else 1.0),
        "b_out": None if data.get("b_out") is None else _to_numpy_f64(data["b_out"]),
        "blocks": balanced_blocks,
        "n_dead": n_dead_total,
    }


# ---------------------------------------------------------------------------
# 3. Attention Head GL(d_h)-Invariant Bilinear Circuits & Balanced SVD
# ---------------------------------------------------------------------------

def canonical_balance_attention_head(
    W_Q: ArrayLike,
    W_K: ArrayLike,
    W_V: ArrayLike,
    W_O: ArrayLike,
) -> Dict[str, Any]:
    """Compute GL(d_h)-invariant QK/VO bilinear circuits and balanced SVD factors.

    Given per-head matrices:
        W_Q: (d_h, d_model), W_K: (d_h, d_model)
        W_V: (d_h, d_model), W_O: (d_model, d_h)

    Computes the exact GL(d_h)-invariant bilinear products:
        M_QK = W_Q^T @ W_K    (d_model, d_model)
        M_VO = W_O   @ W_V    (d_model, d_model)

    and their balanced rank-<=d_h SVD canonicalizations:
        M_QK = U S V^T  =>  W_Q_bar = S^{1/2} U^T,  W_K_bar = S^{1/2} V^T
        M_VO = U S V^T  =>  W_O_bar = U S^{1/2},    W_V_bar = S^{1/2} V^T

    Every spectral invariant, Frobenius norm, and normalized circuit matrix
    ``M_QK_hat``, ``M_VO_hat`` is strictly invariant under arbitrary invertible
    head-space transforms ``(W_Q, W_K) -> (A^{-T} W_Q, A W_K)`` and
    ``(W_V, W_O) -> (B W_V, W_O B^{-1})``.
    """
    wq = _to_numpy_f64(W_Q)
    wk = _to_numpy_f64(W_K)
    wv = _to_numpy_f64(W_V)
    wo = _to_numpy_f64(W_O)

    if wq.ndim != 2 or wk.ndim != 2 or wv.ndim != 2 or wo.ndim != 2:
        raise ValueError("All attention head matrices must be 2D.")
    d_h, d_model = wq.shape
    if wk.shape != (d_h, d_model):
        raise ValueError(f"W_K shape {wk.shape} must match W_Q shape {(d_h, d_model)}.")
    if wv.shape != (d_h, d_model):
        raise ValueError(f"W_V shape {wv.shape} must match W_Q shape {(d_h, d_model)}.")
    if wo.shape != (d_model, d_h):
        raise ValueError(f"W_O shape {wo.shape} must be {(d_model, d_h)}.")

    m_qk = wq.T @ wk
    m_vo = wo @ wv

    u_qk, s_qk, vt_qk = np.linalg.svd(m_qk, full_matrices=False)
    u_qk_r = u_qk[:, :d_h]
    s_qk_r = s_qk[:d_h]
    vt_qk_r = vt_qk[:d_h, :]
    sqrt_s_qk = np.sqrt(np.maximum(s_qk_r, 0.0))
    wq_bar = sqrt_s_qk[:, None] * u_qk_r.T
    wk_bar = sqrt_s_qk[:, None] * vt_qk_r

    u_vo, s_vo, vt_vo = np.linalg.svd(m_vo, full_matrices=False)
    u_vo_r = u_vo[:, :d_h]
    s_vo_r = s_vo[:d_h]
    vt_vo_r = vt_vo[:d_h, :]
    sqrt_s_vo = np.sqrt(np.maximum(s_vo_r, 0.0))
    wo_bar = u_vo_r * sqrt_s_vo[None, :]
    wv_bar = sqrt_s_vo[:, None] * vt_vo_r

    fro_qk = float(np.linalg.norm(m_qk, ord="fro"))
    fro_vo = float(np.linalg.norm(m_vo, ord="fro"))

    return {
        "d_head": d_h,
        "d_model": d_model,
        "M_QK": m_qk,
        "M_VO": m_vo,
        "M_QK_hat": m_qk / (fro_qk if fro_qk > 0.0 else 1.0),
        "M_VO_hat": m_vo / (fro_vo if fro_vo > 0.0 else 1.0),
        "W_Q_bar": wq_bar,
        "W_K_bar": wk_bar,
        "W_V_bar": wv_bar,
        "W_O_bar": wo_bar,
        "sv_QK": s_qk_r,
        "sv_VO": s_vo_r,
        "fro_QK": fro_qk,
        "fro_VO": fro_vo,
    }


def canonical_balance_transformer(
    transformer_blocks: Dict[str, Any],
    dead_tol: float = 0.0,
) -> Dict[str, Any]:
    """Canonicalize every attention head (GL(d_h) SVD) and FFN block (1-step)."""
    data = _copy_block_dict(transformer_blocks)
    n_heads = int(data["n_heads"])
    canon_blocks: List[Dict[str, Any]] = []

    for blk in data["blocks"]:
        # Absorb Pre-RMSNorm norm1 gain into downstream W_Q, W_K, W_V before forming M_QK / M_VO.
        nw1 = None if blk.get("norm1_weight") is None else _to_numpy_f64(blk["norm1_weight"])
        heads = []
        for h in range(n_heads):
            wq_h = _to_numpy_f64(blk["W_Q"][h])
            wk_h = _to_numpy_f64(blk["W_K"][h])
            wv_h = _to_numpy_f64(blk["W_V"][h])
            wo_h = _to_numpy_f64(blk["W_O"][h])
            if nw1 is not None:
                wq_h = wq_h * nw1[None, :]
                wk_h = wk_h * nw1[None, :]
                wv_h = wv_h * nw1[None, :]
            heads.append(canonical_balance_attention_head(wq_h, wk_h, wv_h, wo_h))
        # Closed-form 1-step within-block balancing for FFN (absorbs norm2_weight into W_ff1).
        ff_res = canonical_balance_resmlp(
            {
                "d_in": data["d_model"],
                "d_model": data["d_model"],
                "d_hidden": data["d_ff"],
                "d_out": data["d_model"],
                "activation": data.get("activation", "relu"),
                "W_in": np.eye(data["d_model"], dtype=np.float64),
                "W_out": np.eye(data["d_model"], dtype=np.float64),
                "blocks": [
                    {
                        "W1": blk["W_ff1"],
                        "W2": blk["W_ff2"],
                        "b1": blk.get("b_ff1"),
                        "b2": blk.get("b_ff2"),
                        "norm_weight": blk.get("norm2_weight"),
                    }
                ],
            },
            dead_tol=dead_tol,
        )
        canon_blocks.append(
            {
                "heads": heads,
                "ffn": ff_res["blocks"][0],
                "norm1_weight": None if nw1 is None else np.ones_like(nw1),
                "norm1_absorbed": nw1 is not None,
            }
        )

    w_head = _to_numpy_f64(data["W_head"])
    fnw = None if data.get("final_norm_weight") is None else _to_numpy_f64(data["final_norm_weight"])
    final_norm_absorbed = False
    if fnw is not None:
        w_head = w_head * fnw[None, :]
        fnw_canon: Optional[np.ndarray] = np.ones_like(fnw)
        final_norm_absorbed = True
    else:
        fnw_canon = None

    return {
        "architecture": "transformer",
        "vocab_size": int(data["vocab_size"]),
        "d_model": int(data["d_model"]),
        "n_heads": n_heads,
        "d_head": int(data["d_head"]),
        "n_layers": len(canon_blocks),
        "d_ff": int(data["d_ff"]),
        "d_out": int(data["d_out"]),
        "activation": data.get("activation", "relu"),
        "token_embed": _to_numpy_f64(data["token_embed"]),
        "pos_embed": None if data.get("pos_embed") is None else _to_numpy_f64(data["pos_embed"]),
        "final_norm_weight": fnw_canon,
        "final_norm_absorbed": final_norm_absorbed,
        "W_head": w_head,
        "b_head": None if data.get("b_head") is None else _to_numpy_f64(data["b_head"]),
        "blocks": canon_blocks,
    }


# ---------------------------------------------------------------------------
# 4. Surgical Gauge & Adversarial Perturbation Utilities
# ---------------------------------------------------------------------------

def apply_full_gauge_transform(
    weights: Sequence[ArrayLike],
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
    perms: Optional[Sequence[ArrayLike]] = None,
    scales: Optional[Sequence[ArrayLike]] = None,
    layer_gammas: Optional[Sequence[float]] = None,
    seed: Optional[int] = None,
    scale_log10_range: float = 8.0,
    gamma_log10_range: float = 2.0,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]], Dict[str, Any]]:
    """Apply exact full ReLU gauge symmetry (P_l, D_l, gamma_l) in G_full.

    Transforms:
        W_tilde[l] = gamma_l * P_l @ D_l @ W_l @ D_{l-1}^{-1} @ P_{l-1}^T
        b_tilde[l] = (prod_{m=1}^l gamma_m) * P_l @ D_l @ b_l
    """
    w_list, b_list, dims = _normalize_weights_biases(weights, biases)
    n_layers = len(w_list)
    n_hidden = n_layers - 1
    rng = np.random.default_rng(seed)

    if perms is None:
        p_list = [rng.permutation(dims[l]) for l in range(1, n_layers)]
    else:
        if len(perms) != n_hidden:
            raise ValueError(f"perms must have length {n_hidden}, got {len(perms)}.")
        p_list = [np.asarray(p, dtype=np.int64) for p in perms]

    if scales is None:
        half_r = 0.5 * float(scale_log10_range)
        s_list = [
            np.power(10.0, rng.uniform(-half_r, half_r, size=dims[l]))
            for l in range(1, n_layers)
        ]
    else:
        if len(scales) != n_hidden:
            raise ValueError(f"scales must have length {n_hidden}, got {len(scales)}.")
        s_list = [_to_numpy_f64(s) for s in scales]
        for idx, s in enumerate(s_list):
            if np.any(s <= 0.0):
                raise ValueError(f"scales[{idx}] must be strictly positive.")

    if layer_gammas is None:
        half_g = 0.5 * float(gamma_log10_range)
        g_list = [float(10.0 ** rng.uniform(-half_g, half_g)) for _ in range(n_layers)]
    else:
        if len(layer_gammas) != n_layers:
            raise ValueError(f"layer_gammas must have length {n_layers}, got {len(layer_gammas)}.")
        g_list = [float(g) for g in layer_gammas]
        if any(g <= 0.0 for g in g_list):
            raise ValueError("layer_gammas must all be strictly positive.")

    p_all = [np.arange(dims[0], dtype=np.int64)] + p_list + [np.arange(dims[n_layers], dtype=np.int64)]
    d_all = [np.ones(dims[0], dtype=np.float64)] + s_list + [np.ones(dims[n_layers], dtype=np.float64)]

    w_tilde: List[np.ndarray] = []
    b_tilde: Optional[List[Optional[np.ndarray]]] = [] if b_list is not None else None
    cum_gamma = 1.0
    for l_idx in range(n_layers):
        gamma = g_list[l_idx]
        cum_gamma *= gamma
        w_s = (d_all[l_idx + 1][:, None] * w_list[l_idx]) / d_all[l_idx][None, :]
        w_t = gamma * w_s[p_all[l_idx + 1], :][:, p_all[l_idx]]
        w_tilde.append(w_t)
        if b_tilde is not None and b_list is not None:
            b_orig = b_list[l_idx]
            if b_orig is None:
                b_tilde.append(None)
            else:
                b_s = d_all[l_idx + 1] * b_orig
                b_tilde.append(cum_gamma * b_s[p_all[l_idx + 1]])

    return w_tilde, b_tilde, {"perms": p_list, "scales": s_list, "layer_gammas": g_list}


def apply_one_sided_permutation(
    weights: Sequence[ArrayLike],
    layer_idx: int,
    perm: Optional[ArrayLike] = None,
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
    seed: Optional[int] = None,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]], np.ndarray]:
    """Break cross-layer arrangement via one-sided hidden permutation Pi_l.

    Applies ``(W_l, W_{l+1}) -> (W_l, W_{l+1} @ Pi_l^T)`` at 1-indexed hidden
    layer ``layer_idx`` in ``{1, ..., L-1}``.
    """
    w_list, b_list, dims = _normalize_weights_biases(weights, biases)
    n_layers = len(w_list)
    if not (1 <= layer_idx <= n_layers - 1):
        raise ValueError(f"layer_idx must be in [1, {n_layers - 1}], got {layer_idx}.")
    d = dims[layer_idx]
    if perm is None:
        rng = np.random.default_rng(seed)
        p = _sample_non_identity_perm(d, rng)
    else:
        p = np.asarray(perm, dtype=np.int64)
        if p.shape != (d,):
            raise ValueError(f"perm must have shape ({d},), got {p.shape}.")

    w_new = [w.copy() for w in w_list]
    w_new[layer_idx] = w_new[layer_idx][:, p].copy()
    b_new = None if b_list is None else [None if b is None else b.copy() for b in b_list]
    return w_new, b_new, p


def apply_paired_orthogonal_rotation(
    weights: Sequence[ArrayLike],
    layer_idx: int,
    Q: Optional[ArrayLike] = None,
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
    seed: Optional[int] = None,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]], np.ndarray]:
    """Apply paired hidden orthogonal rotation Q_l in O(d_l).

    Applies ``(W_l, W_{l+1}) -> (Q_l @ W_l, W_{l+1} @ Q_l^T)`` and ``b_l -> Q_l @ b_l``
    at 1-indexed hidden layer ``layer_idx`` in ``{1, ..., L-1}``.
    """
    w_list, b_list, dims = _normalize_weights_biases(weights, biases)
    n_layers = len(w_list)
    if not (1 <= layer_idx <= n_layers - 1):
        raise ValueError(f"layer_idx must be in [1, {n_layers - 1}], got {layer_idx}.")
    d = dims[layer_idx]
    if Q is None:
        rng = np.random.default_rng(seed)
        q_mat = _sample_haar_orthogonal_np(d, rng)
    else:
        q_mat = _to_numpy_f64(Q)
        if q_mat.shape != (d, d):
            raise ValueError(f"Q must have shape ({d}, {d}), got {q_mat.shape}.")

    w_new = [w.copy() for w in w_list]
    w_new[layer_idx - 1] = q_mat @ w_new[layer_idx - 1]
    w_new[layer_idx] = w_new[layer_idx] @ q_mat.T
    b_new = None
    if b_list is not None:
        b_new = [None if b is None else b.copy() for b in b_list]
        if b_new[layer_idx - 1] is not None:
            b_new[layer_idx - 1] = q_mat @ b_new[layer_idx - 1]
    return w_new, b_new, q_mat


def apply_residual_block_permutation(
    resmlp_blocks: Dict[str, Any],
    perm: Optional[ArrayLike] = None,
    block_idx: Optional[int] = None,
    mode: str = "block",
    seed: Optional[int] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Apply either global residual-basis permutation P_res or a broken single-block permutation.

    Args:
        resmlp_blocks: Extracted ResMLP dict (from ``extract_resmlp_blocks``).
        perm: Optional 1D permutation of length ``d_model``.
        block_idx: If ``None``, applies the **exact global symmetry** ``P_res`` across
            ``W_in``, all blocks, norms, and ``W_out``. If an integer ``0 <= block_idx < n_blocks``,
            applies a **symmetry-breaking** permutation strictly to that block!
        mode: For single-block broken permutation: ``"block"`` (permutes both ``W1`` input cols
            and ``W2`` output rows of ``block_idx`` relative to the locked skip stream),
            ``"input"`` (only ``W1`` cols), or ``"output"`` (only ``W2`` rows).
        seed: RNG seed if ``perm`` is None.
    """
    data = _copy_block_dict(resmlp_blocks)
    d_model = int(data["d_model"])
    rng = np.random.default_rng(seed)

    if perm is None:
        p = _sample_non_identity_perm(d_model, rng)
    else:
        p = np.asarray(perm, dtype=np.int64)
        if p.shape != (d_model,):
            raise ValueError(f"perm must have shape ({d_model},), got {p.shape}.")

    if block_idx is None:
        data["W_in"] = _to_numpy_f64(data["W_in"])[p, :]
        if data.get("b_in") is not None:
            data["b_in"] = _to_numpy_f64(data["b_in"])[p]
        for blk in data["blocks"]:
            blk["W1"] = _to_numpy_f64(blk["W1"])[:, p]
            blk["W2"] = _to_numpy_f64(blk["W2"])[p, :]
            if blk.get("b2") is not None:
                blk["b2"] = _to_numpy_f64(blk["b2"])[p]
            if blk.get("norm_weight") is not None:
                blk["norm_weight"] = _to_numpy_f64(blk["norm_weight"])[p]
        if data.get("final_norm_weight") is not None:
            data["final_norm_weight"] = _to_numpy_f64(data["final_norm_weight"])[p]
        data["W_out"] = _to_numpy_f64(data["W_out"])[:, p]
        return data, p

    n_blocks = len(data["blocks"])
    if not (0 <= block_idx < n_blocks):
        raise ValueError(f"block_idx must be in [0, {n_blocks - 1}], got {block_idx}.")
    if mode not in {"block", "input", "output"}:
        raise ValueError(f"mode must be 'block', 'input', or 'output', got {mode!r}.")

    blk = data["blocks"][block_idx]
    if mode in {"block", "input"}:
        blk["W1"] = _to_numpy_f64(blk["W1"])[:, p]
        if blk.get("norm_weight") is not None:
            blk["norm_weight"] = _to_numpy_f64(blk["norm_weight"])[p]
    if mode in {"block", "output"}:
        blk["W2"] = _to_numpy_f64(blk["W2"])[p, :]
        if blk.get("b2") is not None:
            blk["b2"] = _to_numpy_f64(blk["b2"])[p]
    return data, p


def apply_attention_head_gl_gauge(
    transformer_blocks: Dict[str, Any],
    layer_idx: int,
    head_idx: int,
    A_qk: Optional[ArrayLike] = None,
    B_vo: Optional[ArrayLike] = None,
    seed: Optional[int] = None,
    cond_scale: float = 1.5,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Apply exact GL(d_h) head-space gauge transformation to one attention head.

    Transforms:
        W_Q^(h) -> A_qk^{-T} @ W_Q^(h),  W_K^(h) -> A_qk @ W_K^(h)
        W_V^(h) -> B_vo @ W_V^(h),       W_O^(h) -> W_O^(h) @ B_vo^{-1}
    (and transforms optional per-head biases ``b_Q, b_K, b_V`` consistently).

    Preserves the exact function of the Transformer, ``M_QK^(h)``, and ``M_VO^(h)``.
    """
    data = _copy_block_dict(transformer_blocks)
    n_layers = len(data["blocks"])
    n_heads = int(data["n_heads"])
    d_h = int(data["d_head"])
    if not (0 <= layer_idx < n_layers):
        raise ValueError(f"layer_idx must be in [0, {n_layers - 1}], got {layer_idx}.")
    if not (0 <= head_idx < n_heads):
        raise ValueError(f"head_idx must be in [0, {n_heads - 1}], got {head_idx}.")

    rng = np.random.default_rng(seed)
    a_mat = _sample_gl_np(d_h, rng, cond_scale=cond_scale) if A_qk is None else _to_numpy_f64(A_qk)
    b_mat = _sample_gl_np(d_h, rng, cond_scale=cond_scale) if B_vo is None else _to_numpy_f64(B_vo)
    if a_mat.shape != (d_h, d_h) or b_mat.shape != (d_h, d_h):
        raise ValueError(f"A_qk and B_vo must have shape ({d_h}, {d_h}).")

    a_inv_t = np.linalg.inv(a_mat).T
    b_inv = np.linalg.inv(b_mat)

    blk = data["blocks"][layer_idx]
    blk["W_Q"][head_idx] = a_inv_t @ _to_numpy_f64(blk["W_Q"][head_idx])
    blk["W_K"][head_idx] = a_mat @ _to_numpy_f64(blk["W_K"][head_idx])
    blk["W_V"][head_idx] = b_mat @ _to_numpy_f64(blk["W_V"][head_idx])
    blk["W_O"][head_idx] = _to_numpy_f64(blk["W_O"][head_idx]) @ b_inv

    if blk.get("b_Q") is not None:
        blk["b_Q"][head_idx] = a_inv_t @ _to_numpy_f64(blk["b_Q"][head_idx])
    if blk.get("b_K") is not None:
        blk["b_K"][head_idx] = a_mat @ _to_numpy_f64(blk["b_K"][head_idx])
    if blk.get("b_V") is not None:
        blk["b_V"][head_idx] = b_mat @ _to_numpy_f64(blk["b_V"][head_idx])

    return data, {"A_qk": a_mat, "B_vo": b_mat}


def apply_attention_head_permutation(
    transformer_blocks: Dict[str, Any],
    layer_idx: int,
    perm: Optional[ArrayLike] = None,
    seed: Optional[int] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Permute attention heads ``pi in S_H`` inside layer ``layer_idx`` (exact symmetry)."""
    data = _copy_block_dict(transformer_blocks)
    n_layers = len(data["blocks"])
    n_heads = int(data["n_heads"])
    if not (0 <= layer_idx < n_layers):
        raise ValueError(f"layer_idx must be in [0, {n_layers - 1}], got {layer_idx}.")

    if perm is None:
        rng = np.random.default_rng(seed)
        p = _sample_non_identity_perm(n_heads, rng)
    else:
        p = np.asarray(perm, dtype=np.int64)
        if p.shape != (n_heads,):
            raise ValueError(f"perm must have shape ({n_heads},), got {p.shape}.")

    blk = data["blocks"][layer_idx]
    for k in ("W_Q", "W_K", "W_V", "W_O"):
        blk[k] = _to_numpy_f64(blk[k])[p].copy()
    for k in ("b_Q", "b_K", "b_V"):
        if blk.get(k) is not None:
            blk[k] = _to_numpy_f64(blk[k])[p].copy()
    return data, p


def apply_attention_broken_permutation(
    transformer_blocks: Dict[str, Any],
    layer_idx: int,
    head_idx: int,
    circuit: str = "qk",
    perm: Optional[ArrayLike] = None,
    seed: Optional[int] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Break an attention head circuit via a one-sided permutation in d_h.

    Args:
        circuit: ``"qk"`` permutes rows of ``W_K^(h)`` relative to ``W_Q^(h)``;
            ``"vo"`` permutes cols of ``W_O^(h)`` relative to ``W_V^(h)``.
    """
    data = _copy_block_dict(transformer_blocks)
    n_layers = len(data["blocks"])
    n_heads = int(data["n_heads"])
    d_h = int(data["d_head"])
    if not (0 <= layer_idx < n_layers):
        raise ValueError(f"layer_idx must be in [0, {n_layers - 1}], got {layer_idx}.")
    if not (0 <= head_idx < n_heads):
        raise ValueError(f"head_idx must be in [0, {n_heads - 1}], got {head_idx}.")
    c = circuit.lower()
    if c not in {"qk", "vo"}:
        raise ValueError(f"circuit must be 'qk' or 'vo', got {circuit!r}.")

    if perm is None:
        rng = np.random.default_rng(seed)
        p = _sample_non_identity_perm(d_h, rng)
    else:
        p = np.asarray(perm, dtype=np.int64)
        if p.shape != (d_h,):
            raise ValueError(f"perm must have shape ({d_h},), got {p.shape}.")

    blk = data["blocks"][layer_idx]
    if c == "qk":
        blk["W_K"][head_idx] = _to_numpy_f64(blk["W_K"][head_idx])[p, :].copy()
        if blk.get("b_K") is not None:
            blk["b_K"][head_idx] = _to_numpy_f64(blk["b_K"][head_idx])[p].copy()
    else:
        blk["W_O"][head_idx] = _to_numpy_f64(blk["W_O"][head_idx])[:, p].copy()
    return data, p


# ---------------------------------------------------------------------------
# 5. Two-Step Free-Output Trunk Alignment (Git Re-Basin modulo G_full)
# ---------------------------------------------------------------------------

def _apply_perms_to_network(
    w_list: List[np.ndarray],
    b_list: Optional[List[Optional[np.ndarray]]],
    perms: List[np.ndarray],
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]]]:
    """Apply hidden permutations P_1..P_{L-1} so W_out[l] = P_{l+1} W[l] P_l^T."""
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
    """Git Re-Basin / Gauge-Aligned permutation matching modulo G_full.

    Canonicalizes both networks via Theorem 3 (removing D_l and gamma_l), then
    solves iterative Hungarian weight matching over hidden permutations
    P_1, ..., P_{L-1}. When ``trunk_only=True``, runs Two-Step Free-Output Trunk
    Alignment: readout ``W_L`` participates in Theorem 3 balancing but is strictly
    excluded from permutation matching so ``P_{L-1}`` is neither contaminated by
    readout sorting nor clamped to the identity.
    """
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

    def _update_layer(l_idx: int, p_all: List[np.ndarray], use_in: bool = True, use_out: bool = True) -> bool:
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
    "canonical_balance_mlp",
    "canonical_balance_resmlp",
    "canonical_balance_attention_head",
    "canonical_balance_transformer",
    "apply_full_gauge_transform",
    "apply_one_sided_permutation",
    "apply_paired_orthogonal_rotation",
    "apply_residual_block_permutation",
    "apply_attention_head_gl_gauge",
    "apply_attention_head_permutation",
    "apply_attention_broken_permutation",
    "align_networks_gauge",
]
