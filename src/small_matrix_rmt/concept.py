"""Multi-instantiation concept-core overlap, k* prediction, and Layer-k reset.

Implements:
  1. ``compute_concept_core_overlap``: Two-step free-output trunk alignment
     between two independent MLP instantiations returning per-layer
     ``C_core_per_layer``, ``C_core_layer1``, ``C_core_mean``, aligned trunks,
     and canonical average core.
  2. ``compute_component_overlap_resmlp``: Global residual-basis + within-block
     gauge-aligned overlap for Pre-RMSNorm ``SmallResMLP`` networks.
  3. ``compute_component_overlap_transformer``: GL(d_h) x S_H x P_res-aligned
     component overlap (``Emb``, ``Attn_QK``, ``Attn_VO``, ``FFN``) plus
     O(d_model)-invariant token-pullback overlap for ``SmallTransformer``.
  4. ``predict_optimal_reset_layer``: Data-free predictor of optimal reset depth
     ``k*`` from multi-instantiation ``C_core(l)`` profile (zero target-task peeking).
  5. ``apply_layer_k_reset``: Clean norm-matched Layer-k reset utility supporting
     ``SmallMLP``, ``SmallResMLP``, ``SmallTransformer``, and ``nn.Sequential``.
"""

from __future__ import annotations

import copy
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn

from .adapters import (
    HOMOGENEOUS_ACTIVATIONS,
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
    _to_numpy_f64,
    align_networks_gauge,
    canonical_balance_mlp,
    canonical_balance_resmlp,
    canonical_balance_transformer,
)
from .metrics import exact_qap_moments

ArrayLike = Union[np.ndarray, torch.Tensor]


def _unwrap_mlp_args(
    obj: Union[nn.Module, Sequence[ArrayLike]],
    biases: Optional[Sequence[Optional[ArrayLike]]] = None,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]]]:
    if isinstance(obj, nn.Module):
        ws, bs, _, _ = extract_sequential_linear_chain(obj)
        w_np = [_to_numpy_f64(w) for w in ws]
        if biases is not None:
            b_np: Optional[List[Optional[np.ndarray]]] = [
                None if b is None else _to_numpy_f64(b) for b in biases
            ]
        elif bs is not None:
            b_np = [None if b is None else _to_numpy_f64(b) for b in bs]
        else:
            b_np = None
        return w_np, b_np
    w_np = [_to_numpy_f64(w) for w in obj]
    b_np = None if biases is None else [None if b is None else _to_numpy_f64(b) for b in biases]
    return w_np, b_np


def _fro_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a, ord="fro"))
    nb = float(np.linalg.norm(b, ord="fro"))
    denom = na * nb
    if denom <= 1e-30:
        return 0.0
    return float(np.sum(a * b) / denom)


def _double_center_gram(g: np.ndarray) -> np.ndarray:
    row_m = g.mean(axis=1, keepdims=True)
    col_m = g.mean(axis=0, keepdims=True)
    tot_m = g.mean()
    return g - row_m - col_m + tot_m


def _kaiming_reset_linear(
    lin: nn.Linear,
    gen: torch.Generator,
    match_kaiming_norm: bool = True,
) -> None:
    """Reset a Linear layer with Kaiming-normal weights (optional exact norm match)."""
    d_out, d_in = lin.weight.shape
    target_fro = math.sqrt(2.0 * float(d_out))
    with torch.no_grad():
        w = torch.randn((d_out, d_in), generator=gen, dtype=torch.float64, device="cpu")
        if match_kaiming_norm:
            cur_fro = float(torch.linalg.norm(w, ord="fro").item())
            if cur_fro > 0.0:
                w = w * (target_fro / cur_fro)
        else:
            w = w * math.sqrt(2.0 / float(d_in))
        lin.weight.copy_(w.to(device=lin.weight.device, dtype=lin.weight.dtype))
        if lin.bias is not None:
            lin.bias.zero_()


# ---------------------------------------------------------------------------
# 1. MLP Concept-Core Overlap (Two-Step Free-Output Trunk Alignment)
# ---------------------------------------------------------------------------

def compute_concept_core_overlap(
    Ws_a: Union[nn.Module, Sequence[ArrayLike]],
    Ws_b: Union[nn.Module, Sequence[ArrayLike]],
    bs_a: Optional[Sequence[Optional[ArrayLike]]] = None,
    bs_b: Optional[Sequence[Optional[ArrayLike]]] = None,
    max_iter: int = 50,
    n_restarts: int = 10,
    seed: int = 0,
    bias_weight: float = 1.0,
    tol: float = 1e-13,
) -> Dict[str, Any]:
    """Compute gauge-invariant trunk overlap & aligned average core for MLPs.

    Accepts either PyTorch ``nn.Module`` instances (``SmallMLP`` or sequential
    linear chains) or raw sequences of weight matrices ``[W_1, ..., W_L]``.
    Uses Two-Step Free-Output Trunk Alignment so readout ``W_L`` participates in
    Theorem 3 balancing but is excluded from permutation matching.
    """
    wa, ba = _unwrap_mlp_args(Ws_a, bs_a)
    wb, bb = _unwrap_mlp_args(Ws_b, bs_b)

    al = align_networks_gauge(
        wa,
        wb,
        biases_a=ba,
        biases_b=bb,
        max_iter=max_iter,
        n_restarts=n_restarts,
        seed=seed,
        bias_weight=bias_weight,
        tol=tol,
        trunk_only=True,
    )
    n_layers = len(al["W_hat_a"])
    n_trunk = max(1, n_layers - 1)
    aligned_trunk_a = [w.copy() for w in al["W_hat_a"][:n_trunk]]
    aligned_trunk_b = [w.copy() for w in al["W_hat_b_aligned"][:n_trunk]]
    avg_core_trunk = [0.5 * (w_a + w_b) for w_a, w_b in zip(aligned_trunk_a, aligned_trunk_b)]

    aligned_biases_a: Optional[List[Optional[np.ndarray]]] = None
    aligned_biases_b: Optional[List[Optional[np.ndarray]]] = None
    avg_core_biases: Optional[List[Optional[np.ndarray]]] = None
    if al["b_hat_a"] is not None and al["b_hat_b_aligned"] is not None:
        aligned_biases_a = [None if b is None else b.copy() for b in al["b_hat_a"][:n_trunk]]
        aligned_biases_b = [None if b is None else b.copy() for b in al["b_hat_b_aligned"][:n_trunk]]
        avg_core_biases = [
            None if (b_a is None or b_b is None) else 0.5 * (b_a + b_b)
            for b_a, b_b in zip(aligned_biases_a, aligned_biases_b)
        ]

    c_per_layer = [float(c) for c in al["cosine_per_layer"]]
    c_mean = float(np.mean(c_per_layer)) if c_per_layer else 0.0

    return {
        "C_core_mean": c_mean,
        "C_core_global": float(al["cosine_sim"]),
        "C_core_per_layer": c_per_layer,
        "C_core_layer1": c_per_layer[0] if c_per_layer else 0.0,
        "C_core_with_bias": al["cosine_sim_with_bias"],
        "aligned_trunks": (aligned_trunk_a, aligned_trunk_b),
        "aligned_trunk_a": aligned_trunk_a,
        "aligned_trunk_b": aligned_trunk_b,
        "aligned_biases_a": aligned_biases_a,
        "aligned_biases_b": aligned_biases_b,
        "avg_core_trunk": avg_core_trunk,
        "avg_core_biases": avg_core_biases,
        "perms": al["perms"],
        "dims": al["dims"],
    }


# ---------------------------------------------------------------------------
# 2. Pre-RMSNorm ResMLP Component Overlap
# ---------------------------------------------------------------------------

def _orthogonal_procrustes(mat: np.ndarray) -> np.ndarray:
    """Return Q in O(d) maximizing Tr(Q^T mat) via SVD: mat = U S V^T => Q = U V^T."""
    u, _, vt = np.linalg.svd(mat, full_matrices=True)
    return u @ vt


def _sample_haar_orthogonal_np(d: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((d, d))
    q, r = np.linalg.qr(z)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    return q * diag[None, :]


def compute_component_overlap_resmlp(
    model_a: Union[SmallResMLP, Dict[str, Any]],
    model_b: Union[SmallResMLP, Dict[str, Any]],
    max_iter: int = 30,
    n_restarts: int = 6,
    seed: int = 0,
    use_procrustes: bool = True,
) -> Dict[str, Any]:
    """Compute residual-basis + within-block-P_l gauge-aligned ResMLP overlap.

    Canonicalizes within-block hidden scales via closed-form 1-step balancing,
    then jointly aligns the global residual basis (``Q_res in O(d)`` via SVD
    Procrustes when ``use_procrustes=True``, or ``P_res in S_d`` otherwise) and
    per-block hidden permutations ``P_1..P_B`` (readout ``W_out`` excluded).

    Returns ``C_core_per_layer = [C_in, C_block_1, ..., C_block_B]`` (length ``B + 1``)
    matching Law 6b Step 1 and ``apply_layer_k_reset`` verbatim.
    """
    raw_a = extract_resmlp_blocks(model_a) if isinstance(model_a, SmallResMLP) else model_a
    raw_b = extract_resmlp_blocks(model_b) if isinstance(model_b, SmallResMLP) else model_b
    ca = canonical_balance_resmlp(raw_a)
    cb = canonical_balance_resmlp(raw_b)

    if ca["n_blocks"] != cb["n_blocks"] or ca["d_model"] != cb["d_model"]:
        raise ValueError("ResMLP architectures must match in n_blocks and d_model.")

    n_blocks = int(ca["n_blocks"])
    d_model = int(ca["d_model"])
    d_hidden = int(ca["d_hidden"])

    w_in_a = ca["W_in_hat"]
    w_in_b = cb["W_in_hat"]
    w1_a = [b["W1_hat"] for b in ca["blocks"]]
    w2_a = [b["W2_hat"] for b in ca["blocks"]]
    w1_b = [b["W1_hat"] for b in cb["blocks"]]
    w2_b = [b["W2_hat"] for b in cb["blocks"]]

    def _score_q(q_res: np.ndarray, p_blks: List[np.ndarray]) -> float:
        s = float(np.sum(w_in_a * (q_res @ w_in_b)))
        for i in range(n_blocks):
            pb = p_blks[i]
            s += float(np.sum(w1_a[i] * ((w1_b[i][pb, :]) @ q_res.T)))
            s += float(np.sum(w2_a[i] * (q_res @ (w2_b[i][:, pb]))))
        return s

    def _update_q_res(p_blks: List[np.ndarray]) -> np.ndarray:
        sim = w_in_a @ w_in_b.T
        for i in range(n_blocks):
            pb = p_blks[i]
            sim += w1_a[i].T @ w1_b[i][pb, :]
            sim += w2_a[i] @ w2_b[i][:, pb].T
        if use_procrustes:
            return _orthogonal_procrustes(sim)
        _, col_ind = linear_sum_assignment(-sim)
        p_mat = np.zeros((d_model, d_model), dtype=np.float64)
        p_mat[np.arange(d_model), col_ind] = 1.0
        return p_mat

    def _update_p_blk(i: int, q_res: np.ndarray) -> np.ndarray:
        sim = w1_a[i] @ (w1_b[i] @ q_res.T).T + w2_a[i].T @ (q_res @ w2_b[i])
        _, col_ind = linear_sum_assignment(-sim)
        return col_ind.astype(np.int64, copy=True)

    rng = np.random.default_rng(seed)
    best_score = -float("inf")
    best_q_res = np.eye(d_model, dtype=np.float64)
    best_p_blks = [np.arange(d_hidden, dtype=np.int64) for _ in range(n_blocks)]

    for r in range(max(1, int(n_restarts))):
        if r == 0:
            sim_in = w_in_a @ w_in_b.T
            if use_procrustes:
                q_res = _orthogonal_procrustes(sim_in)
            else:
                _, col_in = linear_sum_assignment(-sim_in)
                q_res = np.zeros((d_model, d_model), dtype=np.float64)
                q_res[np.arange(d_model), col_in] = 1.0
            p_blks = [_update_p_blk(i, q_res) for i in range(n_blocks)]
        elif r == 1:
            q_res = np.eye(d_model, dtype=np.float64)
            p_blks = [np.arange(d_hidden, dtype=np.int64) for _ in range(n_blocks)]
        else:
            q_res = _sample_haar_orthogonal_np(d_model, rng) if use_procrustes else (
                np.eye(d_model, dtype=np.float64)[rng.permutation(d_model)]
            )
            p_blks = [rng.permutation(d_hidden).astype(np.int64) for _ in range(n_blocks)]

        prev_sc = _score_q(q_res, p_blks)
        for _ in range(max_iter):
            p_blks = [_update_p_blk(i, q_res) for i in range(n_blocks)]
            q_res = _update_q_res(p_blks)
            new_sc = _score_q(q_res, p_blks)
            if new_sc - prev_sc <= 1e-12:
                prev_sc = new_sc
                break
            prev_sc = new_sc

        if prev_sc > best_score:
            best_score = prev_sc
            best_q_res = q_res.copy()
            best_p_blks = [p.copy() for p in p_blks]

    c_in = _fro_cosine(w_in_a, best_q_res @ w_in_b)
    c_blocks: List[float] = []
    comp_map: Dict[str, float] = {"InProj": float(c_in)}
    for i in range(n_blocks):
        pb = best_p_blks[i]
        w1_al = w1_b[i][pb, :] @ best_q_res.T
        w2_al = best_q_res @ w2_b[i][:, pb]
        c_w1 = _fro_cosine(w1_a[i], w1_al)
        c_w2 = _fro_cosine(w2_a[i], w2_al)
        c_blk = 0.5 * (c_w1 + c_w2)
        c_blocks.append(float(c_blk))
        comp_map[f"Block{i + 1}"] = float(c_blk)
        comp_map[f"Block{i + 1}_W1"] = float(c_w1)
        comp_map[f"Block{i + 1}_W2"] = float(c_w2)

    c_core_per_layer = [float(c_in)] + c_blocks
    return {
        "C_in": float(c_in),
        "C_block_per_layer": c_blocks,
        "C_core_per_layer": c_core_per_layer,
        "C_core_layer1": float(c_in),
        "C_core_mean": float(np.mean(c_core_per_layer)),
        "component_overlaps": comp_map,
        "res_ortho": best_q_res,
        "res_perm": np.argmax(best_q_res, axis=1).astype(np.int64),
        "block_perms": best_p_blks,
        "objective": float(best_score),
    }


# ---------------------------------------------------------------------------
# 3. Transformer GL(d_h) x S_H x O(d_model) Component Overlap (Procrustes!)
# ---------------------------------------------------------------------------

def compute_component_overlap_transformer(
    model_a: Union[SmallTransformer, Dict[str, Any]],
    model_b: Union[SmallTransformer, Dict[str, Any]],
    max_iter: int = 20,
    n_restarts: int = 6,
    seed: int = 0,
    use_procrustes: bool = True,
) -> Dict[str, Any]:
    """Compute GL(d_h) x S_H x O(d_model)-invariant component overlap for Transformers.

    Uses Iterative Joint Residual-Stream Procrustes (Q_res in O(d_model)) alternating
    with exact Hungarian head matching (S_H) and FFN matching (S_{d_ff}) verbatim
    from Law 6b Step 1.

    Returns ``C_core_per_layer = [Emb, L1-Attn, L1-FFN, ..., L_L-Attn, L_L-FFN]``
    (length ``1 + 2 * n_layers``) matching Law 6b Step 1 & ``apply_layer_k_reset``.
    """
    raw_a = extract_transformer_blocks(model_a) if isinstance(model_a, SmallTransformer) else model_a
    raw_b = extract_transformer_blocks(model_b) if isinstance(model_b, SmallTransformer) else model_b
    ca = canonical_balance_transformer(raw_a)
    cb = canonical_balance_transformer(raw_b)

    if (
        ca["n_layers"] != cb["n_layers"]
        or ca["n_heads"] != cb["n_heads"]
        or ca["d_model"] != cb["d_model"]
        or ca["d_ff"] != cb["d_ff"]
    ):
        raise ValueError("Transformer architectures must match.")

    n_layers = int(ca["n_layers"])
    n_heads = int(ca["n_heads"])
    d_model = int(ca["d_model"])
    d_ff = int(ca["d_ff"])

    ea = ca["token_embed"]
    eb = cb["token_embed"]
    ea_fro = float(np.linalg.norm(ea, ord="fro"))
    eb_fro = float(np.linalg.norm(eb, ord="fro"))
    ea_hat = ea / (ea_fro if ea_fro > 0.0 else 1.0)
    eb_hat = eb / (eb_fro if eb_fro > 0.0 else 1.0)

    ga_c = _double_center_gram(ea_hat @ ea_hat.T)
    gb_c = _double_center_gram(eb_hat @ eb_hat.T)
    c_emb_gram = _fro_cosine(ga_c, gb_c)

    qk_a = [[h["M_QK_hat"] for h in b["heads"]] for b in ca["blocks"]]
    vo_a = [[h["M_VO_hat"] for h in b["heads"]] for b in ca["blocks"]]
    qk_b = [[h["M_QK_hat"] for h in b["heads"]] for b in cb["blocks"]]
    vo_b = [[h["M_VO_hat"] for h in b["heads"]] for b in cb["blocks"]]
    ff1_a = [b["ffn"]["W1_hat"] for b in ca["blocks"]]
    ff2_a = [b["ffn"]["W2_hat"] for b in ca["blocks"]]
    ff1_b = [b["ffn"]["W1_hat"] for b in cb["blocks"]]
    ff2_b = [b["ffn"]["W2_hat"] for b in cb["blocks"]]

    def _update_head_perm(l_idx: int, q_res: np.ndarray) -> np.ndarray:
        sim = np.zeros((n_heads, n_heads), dtype=np.float64)
        for ha in range(n_heads):
            for hb in range(n_heads):
                mq_b = q_res @ qk_b[l_idx][hb] @ q_res.T
                mv_b = q_res @ vo_b[l_idx][hb] @ q_res.T
                sim[ha, hb] = float(
                    np.sum(qk_a[l_idx][ha] * mq_b) + np.sum(vo_a[l_idx][ha] * mv_b)
                )
        _, col_ind = linear_sum_assignment(-sim)
        return col_ind.astype(np.int64, copy=True)

    def _update_ffn_perm(l_idx: int, q_res: np.ndarray) -> np.ndarray:
        sim = ff1_a[l_idx] @ (ff1_b[l_idx] @ q_res.T).T + ff2_a[l_idx].T @ (q_res @ ff2_b[l_idx])
        _, col_ind = linear_sum_assignment(-sim)
        return col_ind.astype(np.int64, copy=True)

    def _update_q_res(
        q_cur: np.ndarray,
        head_perms: List[np.ndarray],
        ffn_perms: List[np.ndarray],
    ) -> np.ndarray:
        g_q = ea_hat.T @ eb_hat
        for l_idx in range(n_layers):
            pf = ffn_perms[l_idx]
            g_q += ff1_a[l_idx].T @ ff1_b[l_idx][pf, :]
            g_q += ff2_a[l_idx] @ ff2_b[l_idx][:, pf].T
            hp = head_perms[l_idx]
            for ha in range(n_heads):
                hb = int(hp[ha])
                for ma, mb in ((qk_a[l_idx][ha], qk_b[l_idx][hb]), (vo_a[l_idx][ha], vo_b[l_idx][hb])):
                    g_q += ma @ q_cur @ mb.T + ma.T @ q_cur @ mb
        if use_procrustes:
            return _orthogonal_procrustes(g_q)
        _, col_ind = linear_sum_assignment(-g_q)
        p_mat = np.zeros((d_model, d_model), dtype=np.float64)
        p_mat[np.arange(d_model), col_ind] = 1.0
        return p_mat

    def _score(
        q_res: np.ndarray,
        head_perms: List[np.ndarray],
        ffn_perms: List[np.ndarray],
    ) -> float:
        s = float(np.sum(ea_hat * (eb_hat @ q_res.T)))
        for l_idx in range(n_layers):
            pf = ffn_perms[l_idx]
            s += float(np.sum(ff1_a[l_idx] * (ff1_b[l_idx][pf, :] @ q_res.T)))
            s += float(np.sum(ff2_a[l_idx] * (q_res @ ff2_b[l_idx][:, pf])))
            hp = head_perms[l_idx]
            for ha in range(n_heads):
                hb = int(hp[ha])
                s += float(np.sum(qk_a[l_idx][ha] * (q_res @ qk_b[l_idx][hb] @ q_res.T)))
                s += float(np.sum(vo_a[l_idx][ha] * (q_res @ vo_b[l_idx][hb] @ q_res.T)))
        return s

    rng = np.random.default_rng(seed)
    best_score = -float("inf")
    best_q_res = np.eye(d_model, dtype=np.float64)
    best_h_perms = [np.arange(n_heads, dtype=np.int64) for _ in range(n_layers)]
    best_f_perms = [np.arange(d_ff, dtype=np.int64) for _ in range(n_layers)]

    # Compute embedding Procrustes basis + nullspace restarts when vocab < d_model.
    g_e = ea_hat.T @ eb_hat
    u_e, s_e, vt_e = np.linalg.svd(g_e, full_matrices=True)
    rank_tol = 1e-10 * (float(s_e[0]) if s_e.size > 0 else 1.0)
    r_e = int(np.sum(s_e > rank_tol))

    for r in range(max(1, int(n_restarts))):
        if r == 0:
            if use_procrustes:
                q_res = u_e @ vt_e
            else:
                _, col_e = linear_sum_assignment(-g_e)
                q_res = np.zeros((d_model, d_model), dtype=np.float64)
                q_res[np.arange(d_model), col_e] = 1.0
        elif r == 1:
            q_res = np.eye(d_model, dtype=np.float64)
        elif use_procrustes and r_e < d_model and r < 4:
            # Perturb strictly in embedding nullspace when V < d_model.
            q_null = _sample_haar_orthogonal_np(d_model - r_e, rng)
            q_block = np.eye(d_model, dtype=np.float64)
            q_block[r_e:, r_e:] = q_null
            q_res = u_e @ q_block @ vt_e
        else:
            q_res = _sample_haar_orthogonal_np(d_model, rng) if use_procrustes else (
                np.eye(d_model, dtype=np.float64)[rng.permutation(d_model)]
            )

        h_perms = [_update_head_perm(l, q_res) for l in range(n_layers)]
        f_perms = [_update_ffn_perm(l, q_res) for l in range(n_layers)]
        cur_sc = _score(q_res, h_perms, f_perms)

        for _ in range(max_iter):
            new_hp = [_update_head_perm(l, q_res) for l in range(n_layers)]
            new_fp = [_update_ffn_perm(l, q_res) for l in range(n_layers)]
            cand_q = _update_q_res(q_res, new_hp, new_fp)
            cand_hp = [_update_head_perm(l, cand_q) for l in range(n_layers)]
            cand_fp = [_update_ffn_perm(l, cand_q) for l in range(n_layers)]
            cand_sc = _score(cand_q, cand_hp, cand_fp)
            if cand_sc > cur_sc + 1e-12:
                q_res, h_perms, f_perms, cur_sc = cand_q, cand_hp, cand_fp, cand_sc
            else:
                sc_pf = _score(q_res, new_hp, new_fp)
                if sc_pf > cur_sc + 1e-12:
                    h_perms, f_perms, cur_sc = new_hp, new_fp, sc_pf
                else:
                    break

        if cur_sc > best_score:
            best_score = cur_sc
            best_q_res = q_res.copy()
            best_h_perms = [p.copy() for p in h_perms]
            best_f_perms = [p.copy() for p in f_perms]

    c_emb = _fro_cosine(ea_hat, eb_hat @ best_q_res.T)
    comp_map: Dict[str, float] = {"Emb": float(c_emb), "Emb_Gram": float(c_emb_gram)}
    c_qk_layers: List[float] = []
    c_vo_layers: List[float] = []
    c_attn_layers: List[float] = []
    c_ffn_layers: List[float] = []
    c_qk_pull_layers: List[float] = []
    c_vo_pull_layers: List[float] = []
    c_core_ordered: List[float] = [float(c_emb)]

    for l_idx in range(n_layers):
        hp = best_h_perms[l_idx]
        pf = best_f_perms[l_idx]
        qk_vals, vo_vals, qk_pull, vo_pull = [], [], [], []
        for ha in range(n_heads):
            hb = int(hp[ha])
            mq_a, mv_a = qk_a[l_idx][ha], vo_a[l_idx][ha]
            mq_b = best_q_res @ qk_b[l_idx][hb] @ best_q_res.T
            mv_b = best_q_res @ vo_b[l_idx][hb] @ best_q_res.T
            qk_vals.append(_fro_cosine(mq_a, mq_b))
            vo_vals.append(_fro_cosine(mv_a, mv_b))
            qk_pull.append(_fro_cosine(ea_hat @ mq_a @ ea_hat.T, eb_hat @ qk_b[l_idx][hb] @ eb_hat.T))
            vo_pull.append(_fro_cosine(ea_hat @ mv_a @ ea_hat.T, eb_hat @ vo_b[l_idx][hb] @ eb_hat.T))

        c_qk = float(np.mean(qk_vals))
        c_vo = float(np.mean(vo_vals))
        c_attn = 0.5 * (c_qk + c_vo)
        c_ff1 = _fro_cosine(ff1_a[l_idx], ff1_b[l_idx][pf, :] @ best_q_res.T)
        c_ff2 = _fro_cosine(ff2_a[l_idx], best_q_res @ ff2_b[l_idx][:, pf])
        c_ffn = 0.5 * (c_ff1 + c_ff2)

        c_qk_layers.append(c_qk)
        c_vo_layers.append(c_vo)
        c_attn_layers.append(float(c_attn))
        c_ffn_layers.append(float(c_ffn))
        c_qk_pull_layers.append(float(np.mean(qk_pull)))
        c_vo_pull_layers.append(float(np.mean(vo_pull)))

        l_num = l_idx + 1
        comp_map[f"L{l_num}_Attn_QK"] = c_qk
        comp_map[f"L{l_num}_Attn_VO"] = c_vo
        comp_map[f"L{l_num}_Attn"] = float(c_attn)
        comp_map[f"L{l_num}_FFN"] = float(c_ffn)
        c_core_ordered.append(float(c_attn))
        c_core_ordered.append(float(c_ffn))

    return {
        "C_Emb": float(c_emb),
        "C_Emb_gram": float(c_emb_gram),
        "C_Attn_QK_per_layer": c_qk_layers,
        "C_Attn_VO_per_layer": c_vo_layers,
        "C_Attn_per_layer": c_attn_layers,
        "C_FFN_per_layer": c_ffn_layers,
        "C_Attn_QK_pullback_per_layer": c_qk_pull_layers,
        "C_Attn_VO_pullback_per_layer": c_vo_pull_layers,
        "C_core_per_layer": c_core_ordered,
        "C_core_mean": float(np.mean(c_core_ordered)),
        "component_overlaps": comp_map,
        "res_ortho": best_q_res,
        "res_perm": np.argmax(best_q_res, axis=1).astype(np.int64),
        "head_perms": best_h_perms,
        "ffn_perms": best_f_perms,
        "objective": float(best_score),
    }


# ---------------------------------------------------------------------------
# 4. Self-Contained Theorem-4 Overlap Null & Exact Data-Free k* Predictor
# ---------------------------------------------------------------------------

def compute_self_contained_overlap_null(
    model_a: Union[nn.Module, Sequence[ArrayLike], Dict[str, Any]],
    model_b: Union[nn.Module, Sequence[ArrayLike], Dict[str, Any]],
    n_null: int = 16,
    seed: int = 0,
    bs_a: Optional[Sequence[Optional[ArrayLike]]] = None,
    bs_b: Optional[Sequence[Optional[ArrayLike]]] = None,
    n_restarts: int = 4,
) -> Dict[str, Any]:
    """Compute self-contained Theorem-4 input-rotation / token-perm overlap null.

    Generates ``n_null`` rank-matched orthogonal-concept surrogates of ``model_b``
    strictly from ``(model_a, model_b)`` with zero external reference models:
      - Continuous-input MLP: ``W_1^(B, b) <- W_1^(B) R_b``, ``R_b ~ Haar(O(d_in))``
      - Pre-RMSNorm ResMLP:   ``W_in^(B, b) <- W_in^(B) R_b``, ``R_b ~ Haar(O(d_in))``
      - Discrete Transformer: ``E^(B, b) <- Pi_b E^(B)``, ``Pi_b ~ Unif(S_V)``

    Returns ``null_mean_per_layer``, ``null_std_per_layer``, ``null_samples``,
    ``n_null``, and ``null_mode``.
    """
    rng = np.random.default_rng(seed)
    n_draws = max(2, int(n_null))
    samples: List[List[float]] = []

    if isinstance(model_a, SmallTransformer) or (isinstance(model_a, dict) and model_a.get("architecture") == "transformer"):
        raw_a = extract_transformer_blocks(model_a) if isinstance(model_a, SmallTransformer) else model_a
        raw_b = extract_transformer_blocks(model_b) if isinstance(model_b, SmallTransformer) else model_b
        v_size = int(raw_b["vocab_size"])
        for b_idx in range(n_draws):
            surr = copy.deepcopy(raw_b)
            perm = rng.permutation(v_size)
            surr["token_embed"] = _to_numpy_f64(surr["token_embed"])[perm, :]
            ov = compute_component_overlap_transformer(
                raw_a, surr, n_restarts=n_restarts, seed=int(seed) + 97 * (b_idx + 1)
            )
            samples.append([float(x) for x in ov["C_core_per_layer"]])
        null_mode = "token_permutation"
    elif isinstance(model_a, SmallResMLP) or (isinstance(model_a, dict) and model_a.get("architecture") == "resmlp"):
        raw_a = extract_resmlp_blocks(model_a) if isinstance(model_a, SmallResMLP) else model_a
        raw_b = extract_resmlp_blocks(model_b) if isinstance(model_b, SmallResMLP) else model_b
        d_in = int(raw_b["d_in"])
        for b_idx in range(n_draws):
            surr = copy.deepcopy(raw_b)
            r_b = _sample_haar_orthogonal_np(d_in, rng)
            surr["W_in"] = _to_numpy_f64(surr["W_in"]) @ r_b
            ov = compute_component_overlap_resmlp(
                raw_a, surr, n_restarts=n_restarts, seed=int(seed) + 97 * (b_idx + 1)
            )
            samples.append([float(x) for x in ov["C_core_per_layer"]])
        null_mode = "input_haar_rotation"
    else:
        wa, ba = _unwrap_mlp_args(model_a, bs_a)
        wb, bb = _unwrap_mlp_args(model_b, bs_b)
        d_in = int(wb[0].shape[1])
        for b_idx in range(n_draws):
            r_b = _sample_haar_orthogonal_np(d_in, rng)
            wb_surr = [wb[0] @ r_b] + [w.copy() for w in wb[1:]]
            ov = compute_concept_core_overlap(
                wa, wb_surr, bs_a=ba, bs_b=bb, n_restarts=n_restarts, seed=int(seed) + 97 * (b_idx + 1)
            )
            samples.append([float(x) for x in ov["C_core_per_layer"]])
        null_mode = "input_haar_rotation"

    arr = np.asarray(samples, dtype=np.float64)
    return {
        "null_mean_per_layer": [float(x) for x in np.mean(arr, axis=0)],
        "null_std_per_layer": [float(x) for x in np.std(arr, axis=0, ddof=1)],
        "null_samples": samples,
        "n_null": n_draws,
        "null_mode": null_mode,
    }


def predict_optimal_reset_layer(
    c_core_per_layer: Sequence[float],
    null_mean_per_layer: Optional[Sequence[float]] = None,
    null_std_per_layer: Optional[Sequence[float]] = None,
    z_thresh: float = 2.0,
    retain_frac: float = 0.25,
    sd_floor: float = 0.02,
    null_per_layer: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Exact data-free predictor of optimal transfer reset depth k* (Law 6b Step 3).

    Verbatim rule from ``PAPER.md`` §2.5 (Law 6b):
      - ``delta_c[l] = C_core[l] - mu_null[l]``
      - ``z_core[l]  = delta_c[l] / max(sd_null[l], sd_floor)``
      - If ``z_core[1] <= z_thresh``: ``k_star_pred = 0``
      - Else: ``k_star_pred = max {k in 1..K : for all l <= k,
          z_core[l] > z_thresh and delta_c[l] > retain_frac * max_{j <= l} delta_c[j]}``
      - Also reports ``k_star_cliff = argmax_{l in 1..K-1} [delta_c[l] - delta_c[l+1]]``.
    """
    vals = [float(c) for c in c_core_per_layer]
    n = len(vals)
    if n == 0:
        raise ValueError("c_core_per_layer must be non-empty.")

    if null_mean_per_layer is None and null_per_layer is not None:
        null_mean_per_layer = null_per_layer

    delta_c: Optional[List[float]] = None
    z_core: Optional[List[float]] = None
    k_star_cliff = 0
    null_calibrated = False

    if null_mean_per_layer is not None:
        if len(null_mean_per_layer) != n:
            raise ValueError(
                f"null_mean_per_layer length ({len(null_mean_per_layer)}) must match ({n})."
            )
        mu_vals = [float(v) for v in null_mean_per_layer]
        delta_c = [v - m for v, m in zip(vals, mu_vals)]
        if null_std_per_layer is not None:
            if len(null_std_per_layer) != n:
                raise ValueError(
                    f"null_std_per_layer length ({len(null_std_per_layer)}) must match ({n})."
                )
            sd_vals = [float(s) for s in null_std_per_layer]
        else:
            sd_vals = [max(float(sd_floor), 0.05) for _ in range(n)]
        z_core = [d / max(s, float(sd_floor)) for d, s in zip(delta_c, sd_vals)]
        null_calibrated = True

        if z_core[0] <= float(z_thresh):
            k_star_pred = 0
            k_star_cliff = 0
            method = "null_z_prefix_zero"
        else:
            k_star_pred = 0
            running_max = -float("inf")
            for idx in range(n):
                running_max = max(running_max, delta_c[idx])
                if z_core[idx] > float(z_thresh) and delta_c[idx] > float(retain_frac) * running_max:
                    k_star_pred = idx + 1
                else:
                    break
            if n >= 2:
                drops = [delta_c[i] - delta_c[i + 1] for i in range(n - 1)]
                k_star_cliff = int(np.argmax(drops)) + 1
            else:
                k_star_cliff = 1
            method = "null_z_prefix"
    else:
        warnings.warn(
            "predict_optimal_reset_layer called without null calibration; "
            "deeper layers may exhibit rank-inflation bias. Pass null_mean_per_layer "
            "and null_std_per_layer from compute_self_contained_overlap_null.",
            UserWarning,
            stacklevel=2,
        )
        if vals[0] <= 0.25:
            k_star_pred = 0
            k_star_cliff = 0
            method = "uncalibrated_below_threshold"
        elif n == 1:
            k_star_pred = 1
            k_star_cliff = 1
            method = "uncalibrated_single_layer"
        else:
            drops = [vals[i] - vals[i + 1] for i in range(n - 1)]
            k_star_cliff = int(np.argmax(drops)) + 1
            k_star_pred = k_star_cliff
            method = "uncalibrated_cliff"

    return {
        "k_star_pred": int(k_star_pred),
        "k_star": int(k_star_pred),
        "k_star_cliff": int(k_star_cliff),
        "delta_c_per_layer": delta_c,
        "z_core_per_layer": z_core,
        "null_calibrated": bool(null_calibrated),
        "c_core_per_layer": vals,
        "z_thresh": float(z_thresh),
        "retain_frac": float(retain_frac),
        "sd_floor": float(sd_floor),
        "method": method,
    }


# ---------------------------------------------------------------------------
# 5. Layer-k Reset Utility
# ---------------------------------------------------------------------------

def apply_layer_k_reset(
    model: nn.Module,
    k: int,
    match_kaiming_norm: bool = True,
    seed: int = 0,
    inplace: bool = False,
    keep_components: Optional[Union[str, Set[str], Sequence[str]]] = None,
) -> nn.Module:
    """Keep the first ``k`` layers/blocks and reset layers ``k+1..L`` cleanly.

    Supports ``SmallMLP``, ``SmallResMLP``, ``SmallTransformer``, and ``nn.Sequential``
    linear chains. Reset layers are re-initialized with Kaiming-normal weights
    (optionally exact-matched to theoretical Kaiming Frobenius norm
    ``sqrt(2 * d_out)``) and zero biases.

    For ``SmallTransformer``, optional ``keep_components`` enables component-wise
    resetting using lowercase identifiers such as ``{"emb", "l1_attn", "l1_ffn",
    "l2_attn", "l2_ffn", "head"}`` or ``"all"``.
    """
    target = model if inplace else copy.deepcopy(model)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    if isinstance(target, SmallTransformer):
        if keep_components is not None:
            if isinstance(keep_components, str) and keep_components.lower() == "all":
                return target
            keep_set = {c.lower() for c in ([keep_components] if isinstance(keep_components, str) else keep_components)}
            with torch.no_grad():
                if "emb" not in keep_set:
                    w_e = torch.randn(
                        target.token_embed.weight.shape, generator=gen, dtype=torch.float64
                    )
                    if match_kaiming_norm:
                        cur = float(torch.linalg.norm(w_e, ord="fro").item())
                        w_e = w_e * (math.sqrt(float(target.vocab_size)) / max(cur, 1e-30))
                    else:
                        w_e = w_e / math.sqrt(float(target.d_model))
                    target.token_embed.weight.copy_(
                        w_e.to(device=target.token_embed.weight.device, dtype=target.token_embed.weight.dtype)
                    )
                    if target.pos_embed is not None:
                        w_p = torch.randn(
                            target.pos_embed.weight.shape, generator=gen, dtype=torch.float64
                        ) / math.sqrt(float(target.d_model))
                        target.pos_embed.weight.copy_(
                            w_p.to(device=target.pos_embed.weight.device, dtype=target.pos_embed.weight.dtype)
                        )
                for idx, blk in enumerate(target.blocks):
                    l_num = idx + 1
                    if f"l{l_num}_attn" not in keep_set and f"l{l_num}" not in keep_set:
                        for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj):
                            _kaiming_reset_linear(lin, gen, match_kaiming_norm=match_kaiming_norm)
                        if blk.norm1.weight is not None:
                            blk.norm1.weight.fill_(1.0)
                    if f"l{l_num}_ffn" not in keep_set and f"l{l_num}" not in keep_set:
                        for lin in (blk.ff1, blk.ff2):
                            _kaiming_reset_linear(lin, gen, match_kaiming_norm=match_kaiming_norm)
                        if blk.norm2.weight is not None:
                            blk.norm2.weight.fill_(1.0)
                if "head" not in keep_set:
                    _kaiming_reset_linear(target.head, gen, match_kaiming_norm=match_kaiming_norm)
                    if target.final_norm is not None and target.final_norm.weight is not None:
                        target.final_norm.weight.fill_(1.0)
            return target

        if not (0 <= k <= 1 + 2 * target.n_layers):
            raise ValueError(
                f"k must be in [0, {1 + 2 * target.n_layers}] for SmallTransformer, got {k}."
            )
        ordered = ["emb"]
        for l_num in range(1, target.n_layers + 1):
            ordered.append(f"l{l_num}_attn")
            ordered.append(f"l{l_num}_ffn")
        keep_set = set(ordered[:k])
        return apply_layer_k_reset(
            target,
            k=k,
            match_kaiming_norm=match_kaiming_norm,
            seed=seed,
            inplace=True,
            keep_components=keep_set,
        )

    if isinstance(target, SmallResMLP):
        if not (0 <= k <= target.n_blocks + 1):
            raise ValueError(
                f"k must be in [0, {target.n_blocks + 1}] for SmallResMLP "
                f"(0=Scratch, 1=Keep W_in, 2..{target.n_blocks + 1}=Keep W_in+B1..B{target.n_blocks}), got {k}."
            )
        with torch.no_grad():
            if k == 0:
                _kaiming_reset_linear(target.in_proj, gen, match_kaiming_norm=match_kaiming_norm)
            n_keep_blocks = max(0, k - 1)
            for idx in range(n_keep_blocks, target.n_blocks):
                blk = target.blocks[idx]
                _kaiming_reset_linear(blk.w1, gen, match_kaiming_norm=match_kaiming_norm)
                _kaiming_reset_linear(blk.w2, gen, match_kaiming_norm=match_kaiming_norm)
                if blk.norm.weight is not None:
                    blk.norm.weight.fill_(1.0)
            if target.final_norm is not None and target.final_norm.weight is not None:
                target.final_norm.weight.fill_(1.0)
            _kaiming_reset_linear(target.out_proj, gen, match_kaiming_norm=match_kaiming_norm)
        return target

    if isinstance(target, SmallMLP):
        linears = list(target.linears)
    else:
        linears = [m for m in target.modules() if isinstance(m, nn.Linear)]
        if not linears:
            raise ValueError(f"No nn.Linear layers found in {type(target).__name__}.")

    n_layers = len(linears)
    if not (0 <= k <= n_layers):
        raise ValueError(f"k must be in [0, {n_layers}], got {k}.")
    for idx in range(k, n_layers):
        _kaiming_reset_linear(linears[idx], gen, match_kaiming_norm=match_kaiming_norm)
    return target


# ---------------------------------------------------------------------------
# 6. v0.2.0: Active-Subspace Procrustes, Bilinear Pullback & Probe-CKA
# ---------------------------------------------------------------------------

def _linear_cka_np(h_a: np.ndarray, h_b: np.ndarray) -> float:
    """Exact Linear CKA between activation matrices (M, d_a) and (M, d_b)."""
    ha = h_a - h_a.mean(axis=0, keepdims=True)
    hb = h_b - h_b.mean(axis=0, keepdims=True)
    if ha.shape[0] < 2:
        return 0.0
    m = ha.shape[0]
    da, db = ha.shape[1], hb.shape[1]
    if max(da, db) <= m:
        num = float(np.sum((ha.T @ hb) ** 2))
        da_n = float(np.sum((ha.T @ ha) ** 2))
        db_n = float(np.sum((hb.T @ hb) ** 2))
    else:
        ka = ha @ ha.T
        kb = hb @ hb.T
        num = float(np.sum(ka * kb))
        da_n = float(np.sum(ka * ka))
        db_n = float(np.sum(kb * kb))
    denom = math.sqrt(max(da_n * db_n, 0.0))
    if denom <= 1e-30:
        return 0.0
    return float(max(0.0, min(1.0, num / denom)))


def _active_rank_from_sv(s: np.ndarray, energy_thresh: float = 0.99) -> int:
    s2 = s * s
    tot = float(np.sum(s2))
    if tot <= 1e-30:
        return 0
    cum = np.cumsum(s2) / tot
    idx = int(np.searchsorted(cum, float(energy_thresh)))
    return max(1, min(int(s.size), idx + 1))


def compute_active_subspace_procrustes(
    E_a: ArrayLike,
    E_b: ArrayLike,
    energy_thresh: float = 0.99,
) -> Dict[str, Any]:
    """Active-subspace-restricted orthogonal Procrustes (fixes V < d_model collapse).

    Retains ``r_act = min(rank_energy(E_a), rank_energy(E_b))`` right-singular
    directions of ``E_a`` and ``E_b`` (centered row-wise when ``V >= 2``) and
    solves ``O(r_act)`` Procrustes strictly inside the active subspace, eliminating
    the ``d_model - r_act`` unanchored nullspace degrees of freedom.
    """
    ea = _to_numpy_f64(E_a)
    eb = _to_numpy_f64(E_b)
    if ea.ndim != 2 or eb.ndim != 2:
        raise ValueError("E_a and E_b must be 2D matrices of shape (V, d_model).")
    if ea.shape != eb.shape:
        raise ValueError(f"Shape mismatch: {ea.shape} vs {eb.shape}.")

    v_sz, d_model = ea.shape
    ea_c = ea - ea.mean(axis=0, keepdims=True) if v_sz >= 2 else ea.copy()
    eb_c = eb - eb.mean(axis=0, keepdims=True) if v_sz >= 2 else eb.copy()

    _, sa, vta = np.linalg.svd(ea_c, full_matrices=False)
    _, sb, vtb = np.linalg.svd(eb_c, full_matrices=False)
    ra = _active_rank_from_sv(sa, energy_thresh=energy_thresh)
    rb = _active_rank_from_sv(sb, energy_thresh=energy_thresh)
    r_act = max(1, min(ra, rb, d_model))

    va = vta[:r_act, :].T  # (d_model, r_act)
    vb = vtb[:r_act, :].T  # (d_model, r_act)
    pa = ea_c @ va  # (V, r_act)
    pb = eb_c @ vb  # (V, r_act)
    na = float(np.linalg.norm(pa, ord="fro"))
    nb = float(np.linalg.norm(pb, ord="fro"))
    pa_hat = pa / max(na, 1e-30)
    pb_hat = pb / max(nb, 1e-30)

    q_act = _orthogonal_procrustes(pa_hat.T @ pb_hat)  # (r_act, r_act)
    cosine = float(np.sum(pa_hat * (pb_hat @ q_act.T)))
    return {
        "r_act": int(r_act),
        "d_model": int(d_model),
        "vocab_size": int(v_sz),
        "cosine": cosine,
        "Q_act": q_act,
        "V_a": va,
        "V_b": vb,
    }


def _zero_diag_double_center(g: np.ndarray, double_center: bool = True) -> np.ndarray:
    out = _double_center_gram(g) if double_center else g.copy()
    np.fill_diagonal(out, 0.0)
    return out


def compute_transformer_pullback_overlap(
    model_a: Union[SmallTransformer, SmallViT, Dict[str, Any]],
    model_b: Union[SmallTransformer, SmallViT, Dict[str, Any]],
    discrete_tokens: bool = True,
    n_null: int = 16,
    seed: int = 0,
    z_thresh: float = 2.0,
    retain_frac: float = 0.25,
    sd_floor: float = 0.02,
) -> Dict[str, Any]:
    """Zero-overfitting O(d_model) x GL(d_h) x S_H-invariant Transformer pullback overlap (§3.2).

    Pulls every component ``(M_QK, M_VO, FFN)`` back into input space via
    ``E_hat = E / ||E||_F`` (zero Procrustes parameters!) and computes exact
    analytical zero-diagonal ``S_V``-QAP z-score ``Z_emb_qap`` for discrete tokens
    plus Theorem-4 null-calibrated ``Z_core`` / ``k_star_pred``.
    """
    raw_a = extract_transformer_blocks(model_a) if isinstance(model_a, (SmallTransformer, SmallViT)) else model_a
    raw_b = extract_transformer_blocks(model_b) if isinstance(model_b, (SmallTransformer, SmallViT)) else model_b
    ca = canonical_balance_transformer(raw_a)
    cb = canonical_balance_transformer(raw_b)

    if ca["n_layers"] != cb["n_layers"] or ca["n_heads"] != cb["n_heads"]:
        raise ValueError("Transformer architectures must match in n_layers and n_heads.")

    n_layers = int(ca["n_layers"])
    n_heads = int(ca["n_heads"])
    rng = np.random.default_rng(seed)

    def _pullback_scores(c_a: Dict[str, Any], c_b: Dict[str, Any]) -> Tuple[List[float], Dict[str, float], Optional[float]]:
        ea = c_a["token_embed"]
        eb = c_b["token_embed"]
        ea_hat = ea / max(float(np.linalg.norm(ea, ord="fro")), 1e-30)
        eb_hat = eb / max(float(np.linalg.norm(eb, ord="fro")), 1e-30)

        ge_a = _zero_diag_double_center(ea_hat @ ea_hat.T, double_center=discrete_tokens)
        ge_b = _zero_diag_double_center(eb_hat @ eb_hat.T, double_center=discrete_tokens)
        c_emb = _fro_cosine(ge_a, ge_b)

        z_emb_qap: Optional[float] = None
        if discrete_tokens and ge_a.shape[0] >= 4:
            t_obs, mu_q, var_q, sa2, sb2 = exact_qap_moments(ge_a, ge_b)
            eps_t = 1e-12 * sa2 * sb2 / float(ge_a.shape[0] ** 2)
            if sa2 > 0.0 and sb2 > 0.0 and var_q > eps_t:
                z_emb_qap = float((t_obs - mu_q) / math.sqrt(var_q))

        ordered = [float(c_emb)]
        comp_map: Dict[str, float] = {"Emb": float(c_emb)}
        for l_idx in range(n_layers):
            ba, bb = c_a["blocks"][l_idx], c_b["blocks"][l_idx]
            pq_a = [_zero_diag_double_center(ea_hat @ h["M_QK_hat"] @ ea_hat.T, double_center=discrete_tokens) for h in ba["heads"]]
            pv_a = [_zero_diag_double_center(ea_hat @ h["M_VO_hat"] @ ea_hat.T, double_center=discrete_tokens) for h in ba["heads"]]
            pq_b = [_zero_diag_double_center(eb_hat @ h["M_QK_hat"] @ eb_hat.T, double_center=discrete_tokens) for h in bb["heads"]]
            pv_b = [_zero_diag_double_center(eb_hat @ h["M_VO_hat"] @ eb_hat.T, double_center=discrete_tokens) for h in bb["heads"]]

            sim = np.zeros((n_heads, n_heads), dtype=np.float64)
            for ha in range(n_heads):
                for hb in range(n_heads):
                    sim[ha, hb] = _fro_cosine(pq_a[ha], pq_b[hb]) + _fro_cosine(pv_a[ha], pv_b[hb])
            _, col_ind = linear_sum_assignment(-sim)
            c_qk = float(np.mean([_fro_cosine(pq_a[ha], pq_b[int(col_ind[ha])]) for ha in range(n_heads)]))
            c_vo = float(np.mean([_fro_cosine(pv_a[ha], pv_b[int(col_ind[ha])]) for ha in range(n_heads)]))
            c_attn = 0.5 * (c_qk + c_vo)

            fa1, fa2 = ba["ffn"]["W1_hat"], ba["ffn"]["W2_hat"]
            fb1, fb2 = bb["ffn"]["W1_hat"], bb["ffn"]["W2_hat"]
            pa_f = _zero_diag_double_center(ea_hat @ (fa1.T @ fa1 + fa2 @ fa2.T) @ ea_hat.T, double_center=discrete_tokens)
            pb_f = _zero_diag_double_center(eb_hat @ (fb1.T @ fb1 + fb2 @ fb2.T) @ eb_hat.T, double_center=discrete_tokens)
            ba_f = _zero_diag_double_center(ea_hat @ (fa2 @ fa1) @ ea_hat.T, double_center=discrete_tokens)
            bb_f = _zero_diag_double_center(eb_hat @ (fb2 @ fb1) @ eb_hat.T, double_center=discrete_tokens)
            c_ffn = 0.5 * (_fro_cosine(pa_f, pb_f) + _fro_cosine(ba_f, bb_f))

            l_num = l_idx + 1
            comp_map[f"L{l_num}_Attn_QK"] = c_qk
            comp_map[f"L{l_num}_Attn_VO"] = c_vo
            comp_map[f"L{l_num}_Attn"] = float(c_attn)
            comp_map[f"L{l_num}_FFN"] = float(c_ffn)
            ordered.append(float(c_attn))
            ordered.append(float(c_ffn))
        return ordered, comp_map, z_emb_qap

    c_ordered, comp_map, z_emb_qap = _pullback_scores(ca, cb)

    null_samples: List[List[float]] = []
    n_draws = max(2, int(n_null))
    eb_orig = cb["token_embed"].copy()
    for _ in range(n_draws):
        cb_surr = copy.deepcopy(cb)
        if discrete_tokens:
            perm = rng.permutation(eb_orig.shape[0])
            cb_surr["token_embed"] = eb_orig[perm, :]
        else:
            r_in = _sample_haar_orthogonal_np(eb_orig.shape[0], rng)
            cb_surr["token_embed"] = r_in @ eb_orig
        c_s, _, _ = _pullback_scores(ca, cb_surr)
        null_samples.append(c_s)

    arr = np.asarray(null_samples, dtype=np.float64)
    null_mean = [float(x) for x in np.mean(arr, axis=0)]
    null_std = [float(x) for x in np.std(arr, axis=0, ddof=1)]
    pred = predict_optimal_reset_layer(
        c_ordered,
        null_mean_per_layer=null_mean,
        null_std_per_layer=null_std,
        z_thresh=z_thresh,
        retain_frac=retain_frac,
        sd_floor=sd_floor,
    )
    return {
        "C_core_per_layer": c_ordered,
        "C_core_mean": float(np.mean(c_ordered)),
        "C_Emb": c_ordered[0],
        "Z_emb_qap": z_emb_qap,
        "component_overlaps": comp_map,
        "null_mode": "token_permutation" if discrete_tokens else "input_haar_rotation",
        "null_mean_per_layer": null_mean,
        "null_std_per_layer": null_std,
        "delta_c_per_layer": pred["delta_c_per_layer"],
        "z_core_per_layer": pred["z_core_per_layer"],
        "k_star_pred": pred["k_star_pred"],
        "k_star_cliff": pred["k_star_cliff"],
    }


def _collect_mlp_activations_torch(
    w_list: List[np.ndarray],
    b_list: Optional[List[Optional[np.ndarray]]],
    z: torch.Tensor,
    activation: str,
    negative_slope: float,
) -> List[np.ndarray]:
    acts: List[np.ndarray] = []
    h = z
    dev, dt = z.device, z.dtype
    for i in range(len(w_list) - 1):
        wi = torch.tensor(w_list[i], device=dev, dtype=dt)
        h = torch.matmul(h, wi.T)
        if b_list is not None and b_list[i] is not None:
            bi = torch.tensor(b_list[i], device=dev, dtype=dt)
            h = h + bi
        if activation == "relu":
            h = torch.relu(h)
        elif activation == "leaky_relu":
            h = torch.nn.functional.leaky_relu(h, negative_slope=negative_slope)
        elif activation == "gelu":
            h = torch.nn.functional.gelu(h)
        elif activation == "silu":
            h = torch.nn.functional.silu(h)
        elif activation == "tanh":
            h = torch.tanh(h)
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")
        acts.append(h.detach().cpu().numpy())
    return acts


def _collect_resmlp_activations_torch(
    canon: Dict[str, Any],
    eps_list: List[float],
    z: torch.Tensor,
    activation: str,
    negative_slope: float,
) -> List[np.ndarray]:
    acts: List[np.ndarray] = []
    dev, dt = z.device, z.dtype
    w_in = torch.tensor(canon["W_in"], device=dev, dtype=dt)
    h = torch.matmul(z, w_in.T)
    if canon.get("b_in") is not None:
        h = h + torch.tensor(canon["b_in"], device=dev, dtype=dt)
    acts.append(h.detach().cpu().numpy())

    for idx, blk in enumerate(canon["blocks"]):
        rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps_list[idx])
        hn = h * rms
        w1 = torch.tensor(blk["W1_bal"], device=dev, dtype=dt)
        w2 = torch.tensor(blk["W2_bal"], device=dev, dtype=dt)
        pre = torch.matmul(hn, w1.T)
        if blk.get("b1_bal") is not None:
            pre = pre + torch.tensor(blk["b1_bal"], device=dev, dtype=dt)
        if activation == "relu":
            ah = torch.relu(pre)
        elif activation == "leaky_relu":
            ah = torch.nn.functional.leaky_relu(pre, negative_slope=negative_slope)
        elif activation == "gelu":
            ah = torch.nn.functional.gelu(pre)
        elif activation == "silu":
            ah = torch.nn.functional.silu(pre)
        else:
            ah = torch.tanh(pre)
        dh = torch.matmul(ah, w2.T)
        if blk.get("b2_bal") is not None:
            dh = dh + torch.tensor(blk["b2_bal"], device=dev, dtype=dt)
        h = h + dh
        acts.append(h.detach().cpu().numpy())
    return acts


def _collect_transformer_states_torch(
    model: Union[SmallTransformer, SmallViT],
    inp: torch.Tensor,
    is_discrete: bool,
) -> List[np.ndarray]:
    states: List[np.ndarray] = []
    with torch.no_grad():
        if isinstance(model, SmallViT):
            h = model.patch_embed(inp).flatten(2).transpose(1, 2) if inp.ndim == 4 else (
                torch.matmul(inp, model.patch_embed.weight.reshape(model.d_model, model.patch_dim).T)
            )
            if model.cls_token is not None:
                h = torch.cat([model.cls_token.expand(h.shape[0], -1, -1), h], dim=1)
            if model.pos_embed is not None:
                h = h + model.pos_embed[:, : h.shape[1], :]
        elif is_discrete:
            h = model.token_embed(inp)
            if model.pos_embed is not None:
                pos = torch.arange(inp.shape[1], device=inp.device)
                h = h + model.pos_embed(pos).unsqueeze(0)
        else:
            h = inp
            if model.pos_embed is not None:
                pos = torch.arange(inp.shape[1], device=inp.device)
                h = h + model.pos_embed(pos).unsqueeze(0)

        states.append(h.reshape(h.shape[0], -1).detach().cpu().numpy())
        bsz, s_len, _ = h.shape
        for blk in model.blocks:
            h_n = blk.norm1(h)
            q = blk.q_proj(h_n).view(bsz, s_len, blk.n_heads, blk.d_head).transpose(1, 2)
            k = blk.k_proj(h_n).view(bsz, s_len, blk.n_heads, blk.d_head).transpose(1, 2)
            v = blk.v_proj(h_n).view(bsz, s_len, blk.n_heads, blk.d_head).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(blk.d_head))
            if blk.causal:
                cm = torch.triu(torch.ones((s_len, s_len), device=h.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(cm.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, s_len, blk.d_model)
            h = h + blk.o_proj(ctx)
            states.append(h.reshape(h.shape[0], -1).detach().cpu().numpy())

            h_f = blk.norm2(h)
            h = h + blk.ff2(blk.act(blk.ff1(h_f)))
            states.append(h.reshape(h.shape[0], -1).detach().cpu().numpy())
    return states


def compute_probe_cka_overlap(
    model_a: Union[nn.Module, Sequence[ArrayLike]],
    model_b: Union[nn.Module, Sequence[ArrayLike]],
    activation: Optional[str] = None,
    negative_slope: float = 0.01,
    n_probes: int = 1024,
    n_null: int = 32,
    seed: int = 0,
    discrete_tokens: Optional[bool] = None,
    seq_len: int = 2,
    retain_frac: float = 0.50,
    z_thresh: float = 2.0,
    sd_floor: float = 0.02,
    bs_a: Optional[Sequence[Optional[ArrayLike]]] = None,
    bs_b: Optional[Sequence[Optional[ArrayLike]]] = None,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
) -> Dict[str, Any]:
    """Data-free gauge-invariant Probe-CKA concept-core overlap (§3.2, Component 3).

    Strictly invariant to ``G_full`` (MLPs), ``O(d_model) x block-(P, D, gamma)``
    (ResMLPs), and ``GL(d_h) x S_H x O(d_model) x FFN-(P, D, gamma)`` (Transformers).
    Uses ``retain_frac = 0.50`` for squared-cosine CKA variance retention, unlocking
    true ``k* >= 2`` detection on hierarchical MLPs and ``Z_core(1) > 2.0`` on
    Transformers.
    """
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else str(device)))
    dt = torch.float64 if str(dtype).lower() in {"float64", "fp64", "double"} else torch.float32
    rng = np.random.default_rng(seed)
    n_draws = max(2, int(n_null))

    if isinstance(model_a, (SmallTransformer, SmallViT)):
        is_vit = isinstance(model_a, SmallViT)
        use_disc = (not is_vit) if discrete_tokens is None else bool(discrete_tokens)
        ma = copy.deepcopy(model_a).to(device=dev, dtype=dt).eval()
        mb = copy.deepcopy(model_b).to(device=dev, dtype=dt).eval()
        m_p = max(16, int(n_probes))
        t_eff = int(model_a.n_patches if is_vit and seq_len == 2 else seq_len)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        if is_vit:
            d_in_p = model_a.patch_dim
            zh = torch.randn((m_p // 2, t_eff, d_in_p), generator=gen, dtype=dt)
            z_in = torch.cat([zh, -zh], dim=0).to(dev)
            sa = _collect_transformer_states_torch(ma, z_in, is_discrete=False)
            sb = _collect_transformer_states_torch(mb, z_in, is_discrete=False)
            null_mode = "input_haar_rotation"
            null_samples = []
            for _ in range(n_draws):
                rb = torch.tensor(_sample_haar_orthogonal_np(d_in_p, rng), device=dev, dtype=dt)
                sb_n = _collect_transformer_states_torch(mb, torch.matmul(z_in, rb.T), is_discrete=False)
                null_samples.append([_linear_cka_np(a, b) for a, b in zip(sa, sb_n)])
        elif use_disc:
            v_sz = int(model_a.vocab_size)
            ids = torch.randint(0, v_sz, (m_p, t_eff), generator=gen, device="cpu").to(dev)
            sa = _collect_transformer_states_torch(ma, ids, is_discrete=True)
            sb = _collect_transformer_states_torch(mb, ids, is_discrete=True)
            null_mode = "token_permutation"
            null_samples = []
            for _ in range(n_draws):
                perm = torch.tensor(rng.permutation(v_sz), device=dev, dtype=torch.long)
                sb_n = _collect_transformer_states_torch(mb, perm[ids], is_discrete=True)
                null_samples.append([_linear_cka_np(a, b) for a, b in zip(sa, sb_n)])
        else:
            dm = int(model_a.d_model)
            zh = torch.randn((m_p // 2, t_eff, dm), generator=gen, dtype=dt)
            z_in = torch.cat([zh, -zh], dim=0).to(dev)
            sa = _collect_transformer_states_torch(ma, z_in, is_discrete=False)
            sb = _collect_transformer_states_torch(mb, z_in, is_discrete=False)
            null_mode = "input_haar_rotation"
            null_samples = []
            for _ in range(n_draws):
                rb = torch.tensor(_sample_haar_orthogonal_np(dm, rng), device=dev, dtype=dt)
                sb_n = _collect_transformer_states_torch(mb, torch.matmul(z_in, rb.T), is_discrete=False)
                null_samples.append([_linear_cka_np(a, b) for a, b in zip(sa, sb_n)])
        c_probe = [_linear_cka_np(a, b) for a, b in zip(sa, sb)]

    elif isinstance(model_a, SmallResMLP):
        act = (model_a.activation_name if activation is None else activation).lower()
        neg_s = float(model_a.negative_slope if activation is None else negative_slope)
        ca = canonical_balance_resmlp(extract_resmlp_blocks(model_a))
        cb = canonical_balance_resmlp(extract_resmlp_blocks(model_b))
        eps_a = [float(blk.norm.eps) for blk in model_a.blocks]
        eps_b = [float(blk.norm.eps) for blk in model_b.blocks]
        d_in = int(ca["d_in"])
        m_p = max(16, int(n_probes))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        zh = torch.randn((m_p // 2, d_in), generator=gen, dtype=dt)
        z_in = torch.cat([zh, -zh], dim=0).to(dev)
        ha = _collect_resmlp_activations_torch(ca, eps_a, z_in, act, neg_s)
        hb = _collect_resmlp_activations_torch(cb, eps_b, z_in, act, neg_s)
        c_probe = [_linear_cka_np(a, b) for a, b in zip(ha, hb)]
        null_mode = "input_haar_rotation"
        null_samples = []
        for _ in range(n_draws):
            rb = torch.tensor(_sample_haar_orthogonal_np(d_in, rng), device=dev, dtype=dt)
            hb_n = _collect_resmlp_activations_torch(cb, eps_b, torch.matmul(z_in, rb.T), act, neg_s)
            null_samples.append([_linear_cka_np(a, b) for a, b in zip(ha, hb_n)])
    else:
        wa, ba = _unwrap_mlp_args(model_a, bs_a)
        wb, bb = _unwrap_mlp_args(model_b, bs_b)
        act = ("relu" if activation is None else activation).lower()
        if isinstance(model_a, SmallMLP) and activation is None:
            act = model_a.activation_name
            negative_slope = model_a.negative_slope
        if act in HOMOGENEOUS_ACTIVATIONS:
            ca = canonical_balance_mlp(wa, ba, activation=act, negative_slope=negative_slope)
            cb = canonical_balance_mlp(wb, bb, activation=act, negative_slope=negative_slope)
            wa_e, ba_e = ca["W_hat"], ca["b_hat"]
            wb_e, bb_e = cb["W_hat"], cb["b_hat"]
        else:
            wa_e, ba_e = wa, ba
            wb_e, bb_e = wb, bb
        d_in = int(wa_e[0].shape[1])
        m_p = max(16, int(n_probes))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        zh = torch.randn((m_p // 2, d_in), generator=gen, dtype=dt)
        z_in = torch.cat([zh, -zh], dim=0).to(dev)
        ha = _collect_mlp_activations_torch(wa_e, ba_e, z_in, act, negative_slope)
        hb = _collect_mlp_activations_torch(wb_e, bb_e, z_in, act, negative_slope)
        c_probe = [_linear_cka_np(a, b) for a, b in zip(ha, hb)]
        null_mode = "input_haar_rotation"
        null_samples = []
        for _ in range(n_draws):
            rb = torch.tensor(_sample_haar_orthogonal_np(d_in, rng), device=dev, dtype=dt)
            hb_n = _collect_mlp_activations_torch(wb_e, bb_e, torch.matmul(z_in, rb.T), act, negative_slope)
            null_samples.append([_linear_cka_np(a, b) for a, b in zip(ha, hb_n)])

    arr = np.asarray(null_samples, dtype=np.float64)
    null_mean = [float(x) for x in np.mean(arr, axis=0)]
    null_std = [float(x) for x in np.std(arr, axis=0, ddof=1)]
    pred = predict_optimal_reset_layer(
        c_probe,
        null_mean_per_layer=null_mean,
        null_std_per_layer=null_std,
        z_thresh=z_thresh,
        retain_frac=retain_frac,
        sd_floor=sd_floor,
    )
    return {
        "C_probe_per_layer": c_probe,
        "C_core_per_layer": c_probe,
        "C_core_mean": float(np.mean(c_probe)) if c_probe else 0.0,
        "null_mode": null_mode,
        "null_mean_per_layer": null_mean,
        "null_std_per_layer": null_std,
        "delta_c_per_layer": pred["delta_c_per_layer"],
        "z_core_per_layer": pred["z_core_per_layer"],
        "k_star_pred": pred["k_star_pred"],
        "k_star_cliff": pred["k_star_cliff"],
        "retain_frac": float(retain_frac),
        "method": pred["method"],
    }


__all__ = [
    "compute_concept_core_overlap",
    "compute_component_overlap_resmlp",
    "compute_component_overlap_transformer",
    "compute_self_contained_overlap_null",
    "predict_optimal_reset_layer",
    "apply_layer_k_reset",
    "compute_active_subspace_procrustes",
    "compute_transformer_pullback_overlap",
    "compute_probe_cka_overlap",
]
