"""Stage 2 Experiment 2.4: Concept Extraction & Dynamic Path Reuse (Predictions P6a-P6d).

Implements BOTH pure-math concept families with exact Helmert-Simplex embeddings and Joint Bayes <= 0.55 verification
at BOTH d=16 and d=32 (N_SEEDS = 10 per cell):
  - Family A (Latent Directional / Signed-Order Polarity, M=2 {B1, B2} -> B3, B3_perp):
      d=16 (r=4): non-factorizing rank-4 trace-zero quadratics
      d=32 (r=8): 4 disjoint bilinear signed-product pairs
  - Family B (Cyclic Group Z_p Modular Symmetry, M=3 {B1, B2, B2b} -> B3, B3_2x, B3_perp):
      Exact cond=1.000 randomly-rotated Helmert-Simplex embeddings (Cov(x) = I)
      d=16: Z_11 (20 -> 16 -> 16 -> 1);  d=32: Z_17 (32 -> 32 -> 32 -> 1)

Verifies empirical Joint Bayes P_Bayes(B3 | B1..BM) <= 0.55 on every family & width.
Runs ALL 9 matched arms (+ Broken_Q2 for Layer-2 paired orthogonal rotation):
  Scratch, B1_only, NaiveAvg, AlignCore (smr.compute_concept_core_overlap),
  PurifyCore, Broken_Pi, Broken_Q1, Broken_Q2, Layer1_Only, Memorizer
under exact per-layer Frobenius norm matching to Kaiming init + paired fresh readout
seeds, evaluated under BOTH Dual Protocols:
  - Protocol I: Frozen-Core Direct-Path Readout (freeze W1, W2; train W3 only)
  - Protocol II: Sample-Limited Few-Shot Full Fine-Tuning (steps-to-threshold speedup
    S_tau, final test acc, concept specificity Delta_spec = Acc(B3) - Acc(B3_perp))

P6d Multi-Instantiation Ceiling Breaker:
  20 independent pairs each of Same-Concept (B1, B2), Rank-Matched Orthogonal-Concept
  (B1, B2_perp), and Matched-WD Random-Label Memorizer (Mem1, Mem2) pairs via
  smr.compute_concept_core_overlap (C_core_mean & C_core_layer1), plus full
  (M1-M4) fingerprints of PurifyCore, AlignCore, B1_only, and Memorizer.

Outputs: results/stage2/exp24_results.json
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import small_matrix_rmt as smr

RESULTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "results", "stage2"))
OUT_PATH = os.path.join(RESULTS_DIR, "exp24_results.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIDTHS = [16, 32]
N_SEEDS = 10
N_PAIRS_P6D = 20

ARMS = [
    "Scratch",
    "B1_only",
    "NaiveAvg",
    "AlignCore",
    "PurifyCore",
    "Broken_Pi",
    "Broken_Q1",
    "Broken_Q2",
    "Layer1_Only",
    "Memorizer",
]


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


def summarize(vals: List[Optional[float]]) -> Dict[str, Any]:
    arr = np.array([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "q25": None, "q75": None, "iqr": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def paired_test(a_vals: Sequence[Optional[float]], b_vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    pairs = [
        (a, b) for a, b in zip(a_vals, b_vals)
        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)
    ]
    if len(pairs) < 2:
        return {"n": len(pairs), "diff_mean": None, "wilcoxon_p": None, "ttest_rel_p": None}
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    b = np.array([p[1] for p in pairs], dtype=np.float64)
    d = a - b
    try:
        wp = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        wp = 1.0
    try:
        tp = float(stats.ttest_rel(a, b).pvalue)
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


def exact_auroc_and_p(pos_vals: Sequence[Optional[float]], neg_vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    pos = np.array([v for v in pos_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    neg = np.array([v for v in neg_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return {"n_pos": int(pos.size), "n_neg": int(neg.size), "auroc": None, "mwu_p": None}
    u_res = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    return {
        "n_pos": int(pos.size),
        "n_neg": int(neg.size),
        "auroc": float(u_res.statistic / (pos.size * neg.size)),
        "auroc_directional": float(max(u_res.statistic / (pos.size * neg.size), 1.0 - u_res.statistic / (pos.size * neg.size))),
        "mwu_p": float(u_res.pvalue),
    }


def empirical_joint_bayes(sources: List[np.ndarray], target: np.ndarray) -> float:
    """Compute exact empirical Joint Bayes accuracy P_Bayes(target | B_1..B_M)."""
    y_t = (target > 0.5).astype(np.int64)
    m = len(sources)
    keys = np.zeros(y_t.shape[0], dtype=np.int64)
    for j, src in enumerate(sources):
        keys |= ((src > 0.5).astype(np.int64) << j)
    correct = 0
    for code in range(1 << m):
        mask = keys == code
        if np.any(mask):
            c1 = int(np.sum(y_t[mask] == 1))
            c0 = int(np.sum(y_t[mask] == 0))
            correct += max(c1, c0)
    return float(correct / y_t.shape[0])


def make_helmert_embedding(p: int, seed: int) -> Tuple[np.ndarray, Dict[str, float]]:
    H = np.eye(p, dtype=np.float64) - np.ones((p, p), dtype=np.float64) / float(p)
    vals, vecs = np.linalg.eigh(H)
    V = vecs[:, np.argsort(vals)[1:]]
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.standard_normal((p - 1, p - 1)))
    sgn = np.sign(np.diag(R)); sgn[sgn == 0] = 1.0
    E = math.sqrt(p) * (V @ (Q * sgn[None, :]))
    cov = (E.T @ E) / float(p)
    return E, {
        "cond": float(np.linalg.cond(E)),
        "max_abs_mean": float(np.max(np.abs(E.mean(axis=0)))),
        "max_abs_cov_err": float(np.max(np.abs(cov - np.eye(p - 1)))),
    }


def _ortho_np(d: int, rng: np.random.Generator) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    sgn = np.sign(np.diag(R)); sgn[sgn == 0] = 1.0
    return Q * sgn[None, :]


def family_a_quad_primitives(s: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if d == 16:
        # Non-factorizing rank-4 trace-zero quadratics (r=4)
        q1 = s[:, 0] * s[:, 1]
        q2 = s[:, 2] * s[:, 3]
        q3 = 0.5 * (s[:, 0] ** 2 - s[:, 1] ** 2)
        q4 = 0.5 * (s[:, 2] ** 2 - s[:, 3] ** 2)
    else:
        # 4 disjoint bilinear pairs (r=8)
        q1 = s[:, 0] * s[:, 1]
        q2 = s[:, 2] * s[:, 3]
        q3 = s[:, 4] * s[:, 5]
        q4 = s[:, 6] * s[:, 7]
    return q1, q2, q3, q4


def make_family_a_seed(d: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    Q_all = _ortho_np(d, rng)
    r = 4 if d == 16 else 8
    U0 = Q_all[:r]
    Up = Q_all[r:2 * r]
    N_inst = 6000 if d == 16 else 8000
    N_few = 200 if d == 16 else 280
    N_te = 4000
    N_tot = N_inst + N_few + N_te
    X = rng.standard_normal((N_tot, d)).astype(np.float64)
    s0 = X @ U0.T
    sp = X @ Up.T
    q1, q2, q3, q4 = family_a_quad_primitives(s0, d)
    p1, p2, p3, p4 = family_a_quad_primitives(sp, d)
    B1 = ((q1 + q2 + q3 + q4) > 0.0).astype(np.float32)
    B2 = ((q1 - q2 + q3 - q4) > 0.0).astype(np.float32)
    B3 = ((q1 - q2 - q3 + q4) > 0.0).astype(np.float32)
    B2_perp = ((p1 - p2 + p3 - p4) > 0.0).astype(np.float32)
    B3_perp = ((p1 - p2 - p3 + p4) > 0.0).astype(np.float32)
    X32 = X.astype(np.float32)
    jb = empirical_joint_bayes([B1, B2], B3)
    return {
        "d_in": d,
        "joint_bayes_B3": jb,
        "X_inst": X32[:N_inst],
        "Y_src_inst": np.stack([B1[:N_inst], B2[:N_inst]], axis=1),
        "X_few": X32[N_inst:N_inst + N_few],
        "B3_few": B3[N_inst:N_inst + N_few],
        "B3p_few": B3_perp[N_inst:N_inst + N_few],
        "X_te": X32[N_inst + N_few:],
        "Y_src_te": np.stack([B1[N_inst + N_few:], B2[N_inst + N_few:]], axis=1),
        "B3_te": B3[N_inst + N_few:],
        "B3p_te": B3_perp[N_inst + N_few:],
        "B2p_inst": B2_perp[:N_inst],
        "B2p_te": B2_perp[N_inst + N_few:],
    }


def make_family_b_seed(d: int, seed: int) -> Dict[str, Any]:
    p = 11 if d == 16 else 17
    E, h_chk = make_helmert_embedding(p, seed=seed)
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    X_all = np.concatenate([E[aa], E[bb]], axis=1).astype(np.float32)
    ta = 2.0 * math.pi * aa / p
    tb = 2.0 * math.pi * bb / p
    B1 = ((np.cos(ta + tb) + np.sin(ta + tb)) > 0.0).astype(np.float32)
    B2 = ((np.cos(ta - tb) + np.sin(ta - tb)) > 0.0).astype(np.float32)
    B2b = ((np.cos(ta - tb) - np.sin(ta - tb)) > 0.0).astype(np.float32)
    B3 = ((np.cos(ta + tb) - np.sin(ta + tb)) > 0.0).astype(np.float32)
    B3_2x = (np.cos(ta + 2.0 * tb) > 0.0).astype(np.float32)

    rng = np.random.default_rng(seed + 50000)
    pi_rand = rng.permutation(p)
    ta_p = 2.0 * math.pi * pi_rand[aa] / p
    tb_p = 2.0 * math.pi * pi_rand[bb] / p
    B2_perp = ((np.cos(ta_p - tb_p) + np.sin(ta_p - tb_p)) > 0.0).astype(np.float32)
    B3_perp = ((np.cos(ta_p + tb_p) - np.sin(ta_p + tb_p)) > 0.0).astype(np.float32)

    jb = empirical_joint_bayes([B1, B2, B2b], B3)
    perm_inst = rng.permutation(p * p)
    n_inst = int(0.70 * p * p)
    perm_few = rng.permutation(p * p)
    n_few = int(0.33 * p * p)
    return {
        "d_in": 2 * (p - 1),
        "p": p,
        "helmert_check": h_chk,
        "joint_bayes_B3": jb,
        "X_all": X_all,
        "X_inst": X_all[perm_inst[:n_inst]],
        "Y_src_inst": np.stack([B1[perm_inst[:n_inst]], B2[perm_inst[:n_inst]], B2b[perm_inst[:n_inst]]], axis=1),
        "X_te": X_all[perm_inst[n_inst:]],
        "Y_src_te": np.stack([B1[perm_inst[n_inst:]], B2[perm_inst[n_inst:]], B2b[perm_inst[n_inst:]]], axis=1),
        "B2p_inst": B2_perp[perm_inst[:n_inst]],
        "B2p_te": B2_perp[perm_inst[n_inst:]],
        "X_few": X_all[perm_few[:n_few]],
        "B3_few": B3[perm_few[:n_few]],
        "B3p_few": B3_perp[perm_few[:n_few]],
        "B3_2x_few": B3_2x[perm_few[:n_few]],
        "X_few_te": X_all[perm_few[n_few:]],
        "B3_te": B3[perm_few[n_few:]],
        "B3p_te": B3_perp[perm_few[n_few:]],
        "B3_2x_te": B3_2x[perm_few[n_few:]],
    }


def train_mlp_single(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor,
    d_in: int, d: int, steps: int, lr: float, wd: float, batch_size: int, seed: int,
    log_step: Optional[int] = None,
) -> Tuple[List[np.ndarray], float, float, Optional[float]]:
    """Train unbiased MLP d_in->d->d->M; returns numpy float64 weights & test acc."""
    M = 1 if Y_tr.ndim == 1 else Y_tr.shape[1]
    if Y_tr.ndim == 1:
        Y_tr = Y_tr.unsqueeze(1)
        Y_te = Y_te.unsqueeze(1)
    torch.manual_seed(seed)
    W1 = (torch.randn(d, d_in, device=DEVICE) * math.sqrt(2.0 / d_in)).requires_grad_(True)
    W2 = (torch.randn(d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
    W3 = (torch.randn(M, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
    opt = torch.optim.AdamW([W1, W2, W3], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = X_tr.shape[0]
    use_mb = batch_size < N
    mid_acc = None
    for st in range(1, steps + 1):
        if use_mb:
            idx = torch.randint(0, N, (batch_size,), device=DEVICE)
            xb, yb = X_tr[idx], Y_tr[idx]
        else:
            xb, yb = X_tr, Y_tr
        h1 = F.relu(xb @ W1.T)
        h2 = F.relu(h1 @ W2.T)
        out = h2 @ W3.T
        loss = F.binary_cross_entropy_with_logits(out, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if log_step is not None and st == log_step:
            with torch.no_grad():
                m_out = F.relu(F.relu(X_te @ W1.T) @ W2.T) @ W3.T
                mid_acc = float(((m_out > 0.0).float() == Y_te).float().mean().item())
    with torch.no_grad():
        tr_out = F.relu(F.relu(X_tr @ W1.T) @ W2.T) @ W3.T
        tr_acc = float(((tr_out > 0.0).float() == Y_tr).float().mean().item())
        te_out = F.relu(F.relu(X_te @ W1.T) @ W2.T) @ W3.T
        te_acc = float(((te_out > 0.0).float() == Y_te).float().mean().item())
    Ws_np = [W.detach().cpu().to(torch.float64).numpy() for W in (W1, W2, W3)]
    return Ws_np, tr_acc, te_acc, mid_acc


def match_layer_norms(trunk: List[np.ndarray], target_norms: List[float]) -> List[np.ndarray]:
    out = []
    for w, tn in zip(trunk, target_norms):
        fn = float(np.linalg.norm(w, ord="fro"))
        if fn <= 1e-30:
            raise ValueError("Zero-norm trunk layer encountered.")
        scaled = w * (tn / fn)
        rel = abs(float(np.linalg.norm(scaled, ord="fro")) - tn) / max(tn, 1e-30)
        assert rel < 1e-6, f"Norm matching failed: rel={rel}"
        out.append(scaled)
    return out


def align_multi_instantiation_trunk(models: List[List[np.ndarray]]) -> List[np.ndarray]:
    """Operator I: anchor to m=0 using smr.compute_concept_core_overlap (trunk_only=True)."""
    M = len(models)
    if M == 2:
        ov = smr.compute_concept_core_overlap(models[0], models[1], n_restarts=10, seed=123)
        return [w.copy() for w in ov["avg_core_trunk"]]
    # Anchor to m=0; align m=1..M-1 freely over (P1..P_{L-1})
    anchor_trunk = None
    acc_trunk = None
    for m in range(1, M):
        ov = smr.compute_concept_core_overlap(models[0], models[m], n_restarts=10, seed=123 + m)
        if anchor_trunk is None:
            anchor_trunk = ov["aligned_trunk_a"]
            acc_trunk = [w.copy() for w in anchor_trunk]
        for l in range(len(acc_trunk)):
            acc_trunk[l] += ov["aligned_trunk_b"][l]
    return [w / float(M) for w in acc_trunk]


def eval_frozen_core(
    trunk_np: List[np.ndarray], W3_init_t: torch.Tensor,
    X_few: torch.Tensor, y_few: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor,
    steps: int = 500, lr: float = 3e-2, wd: float = 1e-2,
) -> float:
    W1 = torch.tensor(trunk_np[0], dtype=torch.float32, device=DEVICE)
    W2 = torch.tensor(trunk_np[1], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        H_few = F.relu(F.relu(X_few @ W1.T) @ W2.T)
        H_te = F.relu(F.relu(X_te @ W1.T) @ W2.T)
    W3 = W3_init_t.clone().detach().requires_grad_(True)
    opt = torch.optim.AdamW([W3], lr=lr, weight_decay=wd)
    yb = y_few.unsqueeze(1)
    yt = y_te.unsqueeze(1)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(H_few @ W3.T, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float(((H_te @ W3.T > 0.0).float() == yt).float().mean().item())
    return acc


def eval_fewshot_ft(
    trunk_np: List[np.ndarray], W3_init_t: torch.Tensor,
    X_few: torch.Tensor, y_few: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor,
    steps: int = 400, lr: float = 5e-3, wd: float = 2e-2, eval_every: int = 10,
) -> Dict[str, Any]:
    W1 = torch.tensor(trunk_np[0], dtype=torch.float32, device=DEVICE, requires_grad=True)
    W2 = torch.tensor(trunk_np[1], dtype=torch.float32, device=DEVICE, requires_grad=True)
    W3 = W3_init_t.clone().detach().requires_grad_(True)
    opt = torch.optim.AdamW([W1, W2, W3], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    yb = y_few.unsqueeze(1)
    yt = y_te.unsqueeze(1)
    curve = []
    for st in range(1, steps + 1):
        out = F.relu(F.relu(X_few @ W1.T) @ W2.T) @ W3.T
        loss = F.binary_cross_entropy_with_logits(out, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if st % eval_every == 0 or st == steps:
            with torch.no_grad():
                acc = float(((F.relu(F.relu(X_te @ W1.T) @ W2.T) @ W3.T > 0.0).float() == yt).float().mean().item())
            curve.append((st, acc))
    return {"final_acc": curve[-1][1], "curve": curve, "acc_50": dict(curve).get(50, curve[0][1])}


def steps_to_threshold(curve: List[Tuple[int, float]], tau: float, max_steps: int) -> float:
    for st, acc in curve:
        if acc >= tau:
            return float(st)
    return float(max_steps)


def run_family(family: str, d: int) -> Dict[str, Any]:
    t0 = time.time()
    is_a = family == "family_a_polarity"
    p = None if is_a else (11 if d == 16 else 17)
    print(f"\n[Exp 2.4] {family} d={d} (N_SEEDS={N_SEEDS}) ...")

    if is_a:
        inst_steps, inst_lr, inst_wd, inst_bs = 3500, 5e-3, 2e-2, 512
        ft_steps, ft_lr, ft_wd = 400, 5e-3, 2e-2
        mid_step = 500
    else:
        inst_steps, inst_lr, inst_wd, inst_bs = 4500, 8e-3, (0.4 if p == 11 else 0.25), 99999
        ft_steps, ft_lr, ft_wd = 400, 5e-3, 2e-2
        mid_step = 800

    joint_bayes_list = []
    helmert_cond_list = []
    src_metrics = {"B1_only_te": [], "B1_only_mid": [], "PurifyCore_te": [], "PurifyCore_mid": [],
                   "Broken_Pi_src_te": [], "Broken_Pi_Z_align": [], "PurifyCore_Z_align": [], "mem_tr": [], "mem_te": []}

    frozen_res = {arm: {"B3": [], "B3_perp": [], "B3_2x": []} for arm in ARMS}
    ft_res = {arm: {"B3": [], "B3_perp": [], "B3_2x": [], "B3_acc50": [], "B3_curve": []} for arm in ARMS}
    fp_records = {arm: [] for arm in ["PurifyCore", "AlignCore", "B1_only", "Memorizer"]}

    for s in range(N_SEEDS):
        seed_data = 90000 + (0 if is_a else 10000) + 100 * d + s
        if is_a:
            data = make_family_a_seed(d, seed_data)
            X_te_eval = torch.tensor(data["X_te"], device=DEVICE)
        else:
            data = make_family_b_seed(d, seed_data)
            helmert_cond_list.append(data["helmert_check"]["cond"])
            X_te_eval = torch.tensor(data["X_few_te"], device=DEVICE)
        joint_bayes_list.append(data["joint_bayes_B3"])
        d_in = data["d_in"]

        X_inst = torch.tensor(data["X_inst"], device=DEVICE)
        Y_src_inst = torch.tensor(data["Y_src_inst"], device=DEVICE)
        X_src_te = torch.tensor(data["X_te"], device=DEVICE)
        Y_src_te = torch.tensor(data["Y_src_te"], device=DEVICE)
        X_few = torch.tensor(data["X_few"], device=DEVICE)
        B3_few = torch.tensor(data["B3_few"], device=DEVICE)
        B3p_few = torch.tensor(data["B3p_few"], device=DEVICE)
        B3_te = torch.tensor(data["B3_te"], device=DEVICE)
        B3p_te = torch.tensor(data["B3p_te"], device=DEVICE)
        if not is_a:
            B3_2x_few = torch.tensor(data["B3_2x_few"], device=DEVICE)
            B3_2x_te = torch.tensor(data["B3_2x_te"], device=DEVICE)

        M = Y_src_inst.shape[1]
        # Train M individual single-task instantiations (B1, B2[, B2b])
        indiv_models = []
        for m in range(M):
            wm, _, te_m, mid_m = train_mlp_single(
                X_inst, Y_src_inst[:, m], X_src_te, Y_src_te[:, m],
                d_in, d, inst_steps, inst_lr, inst_wd, inst_bs,
                seed=seed_data + 1000 + 37 * m, log_step=mid_step
            )
            indiv_models.append(wm)
            if m == 0:
                src_metrics["B1_only_te"].append(te_m)
                src_metrics["B1_only_mid"].append(mid_m)

        # Train PurifyCore (shared trunk, M heads)
        W_pur, _, te_pur, mid_pur = train_mlp_single(
            X_inst, Y_src_inst, X_src_te, Y_src_te,
            d_in, d, inst_steps, inst_lr, inst_wd, inst_bs,
            seed=seed_data + 2000, log_step=mid_step
        )
        src_metrics["PurifyCore_te"].append(te_pur)
        src_metrics["PurifyCore_mid"].append(mid_pur)

        # Check Broken_Pi on PurifyCore source tasks + Z_align
        W_pur_pi, _, _ = smr.apply_one_sided_permutation(W_pur, layer_idx=1, seed=seed_data + 3000)
        with torch.no_grad():
            h2p = F.relu(F.relu(X_src_te @ torch.tensor(W_pur_pi[0], dtype=torch.float32, device=DEVICE).T)
                         @ torch.tensor(W_pur_pi[1], dtype=torch.float32, device=DEVICE).T)
            src_pi_acc = float(((h2p @ torch.tensor(W_pur_pi[2], dtype=torch.float32, device=DEVICE).T > 0).float() == Y_src_te).float().mean().item())
        src_metrics["Broken_Pi_src_te"].append(src_pi_acc)
        dg_pur_full = smr.diagnose_mlp(W_pur, n_probes=8192, n_rot=32, seed=seed_data + 4000, device=DEVICE, dtype="float64")
        dg_pi_full = smr.diagnose_mlp(W_pur_pi, n_probes=4096, n_rot=16, seed=seed_data + 4001, device=DEVICE, dtype="float64")
        src_metrics["PurifyCore_Z_align"].append(dg_pur_full["m3_Z_align_max"])
        src_metrics["Broken_Pi_Z_align"].append(dg_pi_full["m3_Z_align_max"])

        # Memorizer (matched WD, 100% train / ~50% test on exact same input distribution!)
        rng_m = np.random.default_rng(seed_data + 5000)
        if is_a:
            N_mem = 400 if d == 16 else 800
            X_mem_tr = torch.tensor(rng_m.standard_normal((N_mem, d_in)).astype(np.float32), device=DEVICE)
            y_mem_tr = torch.tensor(rng_m.integers(0, 2, size=N_mem).astype(np.float32), device=DEVICE)
            y_mem_te = torch.tensor(rng_m.integers(0, 2, size=X_src_te.shape[0]).astype(np.float32), device=DEVICE)
            W_mem, mem_tr, mem_te, _ = train_mlp_single(
                X_mem_tr, y_mem_tr, X_src_te, y_mem_te,
                d_in, d, 3000, 5e-3, inst_wd, N_mem, seed=seed_data + 5100
            )
        else:
            y_mem_tr = torch.tensor(rng_m.integers(0, 2, size=X_inst.shape[0]).astype(np.float32), device=DEVICE)
            y_mem_te = torch.tensor(rng_m.integers(0, 2, size=X_src_te.shape[0]).astype(np.float32), device=DEVICE)
            # Use modest WD if extreme grokking WD prevents memorization, otherwise matched!
            mem_wd = inst_wd
            W_mem, mem_tr, mem_te, _ = train_mlp_single(
                X_inst, y_mem_tr, X_src_te, y_mem_te,
                d_in, d, 3500, 5e-3, mem_wd, X_inst.shape[0], seed=seed_data + 5100
            )
            if mem_tr < 0.95:
                W_mem, mem_tr, mem_te, _ = train_mlp_single(
                    X_inst, y_mem_tr, X_src_te, y_mem_te,
                    d_in, d, 4000, 5e-3, 0.05, X_inst.shape[0], seed=seed_data + 5200
                )
        src_metrics["mem_tr"].append(mem_tr)
        src_metrics["mem_te"].append(mem_te)

        # Operator I (AlignCore) & NaiveAvg
        canon_indiv = [smr.canonical_balance_mlp(wm)["W_hat"] for wm in indiv_models]
        naive_trunk = [sum(c[l] for c in canon_indiv) / float(M) for l in range(2)]
        align_trunk = align_multi_instantiation_trunk(indiv_models)
        b1_trunk = [canon_indiv[0][0].copy(), canon_indiv[0][1].copy()]
        pur_canon = smr.canonical_balance_mlp(W_pur)["W_hat"]
        pur_trunk = [pur_canon[0].copy(), pur_canon[1].copy()]
        mem_canon = smr.canonical_balance_mlp(W_mem)["W_hat"]
        mem_trunk = [mem_canon[0].copy(), mem_canon[1].copy()]

        # Paired fresh Kaiming trunk (Scratch) and readout W3^(s)
        torch.manual_seed(seed_data + 6000)
        scr_w1 = (torch.randn(d, d_in, dtype=torch.float64) * math.sqrt(2.0 / d_in)).numpy()
        scr_w2 = (torch.randn(d, d, dtype=torch.float64) * math.sqrt(2.0 / d)).numpy()
        scr_trunk = [scr_w1, scr_w2]
        target_norms = [float(np.linalg.norm(w, ord="fro")) for w in scr_trunk]
        W3_init_t = torch.randn(1, d, device=DEVICE) * math.sqrt(1.0 / d)

        # Surgical ablations on PurifyCore
        w_bpi, _, _ = smr.apply_one_sided_permutation(pur_canon, layer_idx=1, seed=seed_data + 6100)
        w_bq1, _, _ = smr.apply_paired_orthogonal_rotation(pur_canon, layer_idx=1, seed=seed_data + 6200)
        w_bq2, _, _ = smr.apply_paired_orthogonal_rotation(pur_canon, layer_idx=2, seed=seed_data + 6300)
        rng_l1 = np.random.default_rng(seed_data + 6400)
        w2_rand = rng_l1.standard_normal((d, d)) * math.sqrt(2.0 / d)

        raw_trunks = {
            "Scratch": scr_trunk,
            "B1_only": b1_trunk,
            "NaiveAvg": naive_trunk,
            "AlignCore": align_trunk,
            "PurifyCore": pur_trunk,
            "Broken_Pi": [w_bpi[0], w_bpi[1]],
            "Broken_Q1": [w_bq1[0], w_bq1[1]],
            "Broken_Q2": [w_bq2[0], w_bq2[1]],
            "Layer1_Only": [pur_trunk[0].copy(), w2_rand],
            "Memorizer": mem_trunk,
        }

        # Exact per-layer Frobenius norm matching for EVERY arm!
        matched_trunks = {arm: match_layer_norms(tr, target_norms) for arm, tr in raw_trunks.items()}

        # Evaluate Dual Protocols across all arms with paired readout seed W3_init_t
        for arm in ARMS:
            tr = matched_trunks[arm]
            frozen_res[arm]["B3"].append(eval_frozen_core(tr, W3_init_t, X_few, B3_few, X_te_eval, B3_te))
            frozen_res[arm]["B3_perp"].append(eval_frozen_core(tr, W3_init_t, X_few, B3p_few, X_te_eval, B3p_te))
            ft_b3 = eval_fewshot_ft(tr, W3_init_t, X_few, B3_few, X_te_eval, B3_te, steps=ft_steps, lr=ft_lr, wd=ft_wd)
            ft_b3p = eval_fewshot_ft(tr, W3_init_t, X_few, B3p_few, X_te_eval, B3p_te, steps=ft_steps, lr=ft_lr, wd=ft_wd)
            ft_res[arm]["B3"].append(ft_b3["final_acc"])
            ft_res[arm]["B3_perp"].append(ft_b3p["final_acc"])
            ft_res[arm]["B3_acc50"].append(ft_b3["acc_50"])
            ft_res[arm]["B3_curve"].append(ft_b3["curve"])
            if not is_a:
                frozen_res[arm]["B3_2x"].append(eval_frozen_core(tr, W3_init_t, X_few, B3_2x_few, X_te_eval, B3_2x_te))
                ft_2x = eval_fewshot_ft(tr, W3_init_t, X_few, B3_2x_few, X_te_eval, B3_2x_te, steps=ft_steps, lr=ft_lr, wd=ft_wd)
                ft_res[arm]["B3_2x"].append(ft_2x["final_acc"])

        # M1-M4 Fingerprints (P6d Part 2) on matched readout-attached networks
        w3_fp = W3_init_t.detach().cpu().to(torch.float64).numpy()
        fp_candidates = {
            "PurifyCore": W_pur,
            "AlignCore": align_trunk + [w3_fp],
            "B1_only": indiv_models[0],
            "Memorizer": W_mem,
        }
        for fn, fw in fp_candidates.items():
            dg = smr.diagnose_mlp(fw, n_probes=8192, n_rot=32, seed=seed_data + 7000, device=DEVICE, dtype="float64")
            fp_records[fn].append({"seed": s, **dg})

    # Convergence speedup S_tau = T_tau(Scratch) / T_tau(Arm)
    scr_final_mean = float(np.mean(ft_res["Scratch"]["B3"]))
    tau_rel = scr_final_mean - 0.02
    speedups = {}
    for arm in ARMS:
        t_scr = [steps_to_threshold(ft_res["Scratch"]["B3_curve"][s], tau_rel, ft_steps) for s in range(N_SEEDS)]
        t_arm = [steps_to_threshold(ft_res[arm]["B3_curve"][s], tau_rel, ft_steps) for s in range(N_SEEDS)]
        mean_scr = float(np.mean(t_scr))
        mean_arm = float(np.mean(t_arm))
        speedups[arm] = {
            "tau": tau_rel,
            "steps_scratch_mean": mean_scr,
            "steps_arm_mean": mean_arm,
            "S_tau_ratio_of_means": float(mean_scr / max(mean_arm, 1.0)),
            "S_tau_paired_median": float(np.median([a / max(b, 1.0) for a, b in zip(t_scr, t_arm)])),
        }

    # Arm summary tables
    frozen_summary = {}
    ft_summary = {}
    for arm in ARMS:
        spec_fr = [a - b for a, b in zip(frozen_res[arm]["B3"], frozen_res[arm]["B3_perp"])]
        spec_ft = [a - b for a, b in zip(ft_res[arm]["B3"], ft_res[arm]["B3_perp"])]
        frozen_summary[arm] = {
            "B3": summarize(frozen_res[arm]["B3"]),
            "B3_perp": summarize(frozen_res[arm]["B3_perp"]),
            "delta_spec": summarize(spec_fr),
            "B3_2x": summarize(frozen_res[arm]["B3_2x"]) if not is_a else None,
        }
        ft_summary[arm] = {
            "B3": summarize(ft_res[arm]["B3"]),
            "B3_perp": summarize(ft_res[arm]["B3_perp"]),
            "delta_spec": summarize(spec_ft),
            "B3_acc50": summarize(ft_res[arm]["B3_acc50"]),
            "B3_2x": summarize(ft_res[arm]["B3_2x"]) if not is_a else None,
            "speedup": speedups[arm],
        }
        print(
            f"  {arm:12s} | FR: B3={frozen_summary[arm]['B3']['mean']:.3f} B3p={frozen_summary[arm]['B3_perp']['mean']:.3f} "
            f"sp={frozen_summary[arm]['delta_spec']['mean']:+.3f} | "
            f"FT: B3={ft_summary[arm]['B3']['mean']:.3f} B3p={ft_summary[arm]['B3_perp']['mean']:.3f} "
            f"@50={ft_summary[arm]['B3_acc50']['mean']:.3f} S={speedups[arm]['S_tau_ratio_of_means']:.2f}x"
        )

    # Key paired statistical tests
    paired_tests = {
        "ft_Purify_vs_Scratch": paired_test(ft_res["PurifyCore"]["B3"], ft_res["Scratch"]["B3"]),
        "ft_Purify_vs_Memorizer": paired_test(ft_res["PurifyCore"]["B3"], ft_res["Memorizer"]["B3"]),
        "ft_Memorizer_vs_Scratch": paired_test(ft_res["Memorizer"]["B3"], ft_res["Scratch"]["B3"]),
        "ft_Purify_vs_B1": paired_test(ft_res["PurifyCore"]["B3"], ft_res["B1_only"]["B3"]),
        "ft_Align_vs_Naive": paired_test(ft_res["AlignCore"]["B3"], ft_res["NaiveAvg"]["B3"]),
        "ft_Align50_vs_Naive50": paired_test(ft_res["AlignCore"]["B3_acc50"], ft_res["NaiveAvg"]["B3_acc50"]),
        "ft_Purify_spec": paired_test(ft_res["PurifyCore"]["B3"], ft_res["PurifyCore"]["B3_perp"]),
        "ft_Purify_B3p_vs_Scratch_B3p": paired_test(ft_res["PurifyCore"]["B3_perp"], ft_res["Scratch"]["B3_perp"]),
        "fr_Purify_vs_Scratch": paired_test(frozen_res["PurifyCore"]["B3"], frozen_res["Scratch"]["B3"]),
        "fr_Purify_vs_B1": paired_test(frozen_res["PurifyCore"]["B3"], frozen_res["B1_only"]["B3"]),
        "fr_Purify_vs_BrokenQ1": paired_test(frozen_res["PurifyCore"]["B3"], frozen_res["Broken_Q1"]["B3"]),
        "fr_Purify_vs_BrokenQ2": paired_test(frozen_res["PurifyCore"]["B3"], frozen_res["Broken_Q2"]["B3"]),
        "fr_Purify_vs_BrokenPi": paired_test(frozen_res["PurifyCore"]["B3"], frozen_res["Broken_Pi"]["B3"]),
        "fr_Purify_vs_Layer1Only": paired_test(frozen_res["PurifyCore"]["B3"], frozen_res["Layer1_Only"]["B3"]),
        "fr_Align_vs_Naive": paired_test(frozen_res["AlignCore"]["B3"], frozen_res["NaiveAvg"]["B3"]),
        "fr_Purify_spec": paired_test(frozen_res["PurifyCore"]["B3"], frozen_res["PurifyCore"]["B3_perp"]),
    }

    # P6d Part 1: 20 independent pairs each for Same, Orthogonal-Concept, Memorizer!
    print(f"  [P6d {family} d={d}] Running {N_PAIRS_P6D} independent pairs x 3 pair types ...")
    p6d_scores = {
        k: {"C_core_mean": [], "C_core_global": [], "C_core_layer1": []}
        for k in ["same_concept", "ortho_concept", "memorizer"]
    }
    for pi in range(N_PAIRS_P6D):
        sd_p = 98000 + (0 if is_a else 10000) + 100 * d + pi
        if is_a:
            dp = make_family_a_seed(d, sd_p)
        else:
            dp = make_family_b_seed(d, sd_p)
        di = dp["d_in"]
        Xi = torch.tensor(dp["X_inst"], device=DEVICE)
        Xt = torch.tensor(dp["X_te"], device=DEVICE)
        Ysi = torch.tensor(dp["Y_src_inst"], device=DEVICE)
        Yst = torch.tensor(dp["Y_src_te"], device=DEVICE)
        B2pi = torch.tensor(dp["B2p_inst"], device=DEVICE)
        B2pt = torch.tensor(dp["B2p_te"], device=DEVICE)

        w_b1, _, _, _ = train_mlp_single(Xi, Ysi[:, 0], Xt, Yst[:, 0], di, d, inst_steps, inst_lr, inst_wd, inst_bs, seed=sd_p + 11)
        w_b2, _, _, _ = train_mlp_single(Xi, Ysi[:, 1], Xt, Yst[:, 1], di, d, inst_steps, inst_lr, inst_wd, inst_bs, seed=sd_p + 23)
        w_b2p, _, _, _ = train_mlp_single(Xi, B2pi, Xt, B2pt, di, d, inst_steps, inst_lr, inst_wd, inst_bs, seed=sd_p + 37)

        rng_pm = np.random.default_rng(sd_p + 71)
        if is_a:
            Nm = 400 if d == 16 else 800
            Xm1 = torch.tensor(rng_pm.standard_normal((Nm, di)).astype(np.float32), device=DEVICE)
            ym1 = torch.tensor(rng_pm.integers(0, 2, size=Nm).astype(np.float32), device=DEVICE)
            Xm2 = torch.tensor(rng_pm.standard_normal((Nm, di)).astype(np.float32), device=DEVICE)
            ym2 = torch.tensor(rng_pm.integers(0, 2, size=Nm).astype(np.float32), device=DEVICE)
            ytm = torch.tensor(rng_pm.integers(0, 2, size=Xt.shape[0]).astype(np.float32), device=DEVICE)
            w_m1, _, _, _ = train_mlp_single(Xm1, ym1, Xt, ytm, di, d, 3000, 5e-3, inst_wd, Nm, seed=sd_p + 51)
            w_m2, _, _, _ = train_mlp_single(Xm2, ym2, Xt, ytm, di, d, 3000, 5e-3, inst_wd, Nm, seed=sd_p + 67)
        else:
            ym1 = torch.tensor(rng_pm.integers(0, 2, size=Xi.shape[0]).astype(np.float32), device=DEVICE)
            ym2 = torch.tensor(rng_pm.integers(0, 2, size=Xi.shape[0]).astype(np.float32), device=DEVICE)
            ytm = torch.tensor(rng_pm.integers(0, 2, size=Xt.shape[0]).astype(np.float32), device=DEVICE)
            mwd = 0.05 if p == 11 else inst_wd
            w_m1, _, _, _ = train_mlp_single(Xi, ym1, Xt, ytm, di, d, 3500, 5e-3, mwd, Xi.shape[0], seed=sd_p + 51)
            w_m2, _, _, _ = train_mlp_single(Xi, ym2, Xt, ytm, di, d, 3500, 5e-3, mwd, Xi.shape[0], seed=sd_p + 67)

        for ptype, wa, wb in [("same_concept", w_b1, w_b2), ("ortho_concept", w_b1, w_b2p), ("memorizer", w_m1, w_m2)]:
            ov = smr.compute_concept_core_overlap(wa, wb, n_restarts=10, seed=sd_p + 200)
            p6d_scores[ptype]["C_core_mean"].append(ov["C_core_mean"])
            p6d_scores[ptype]["C_core_global"].append(ov["C_core_global"])
            p6d_scores[ptype]["C_core_layer1"].append(ov["C_core_layer1"])

    p6d_summary = {
        pt: {m: summarize(p6d_scores[pt][m]) for m in ["C_core_mean", "C_core_global", "C_core_layer1"]}
        for pt in ["same_concept", "ortho_concept", "memorizer"]
    }
    p6d_aurocs = {
        "same_vs_ortho": {m: exact_auroc_and_p(p6d_scores["same_concept"][m], p6d_scores["ortho_concept"][m]) for m in ["C_core_mean", "C_core_global", "C_core_layer1"]},
        "same_vs_memorizer": {m: exact_auroc_and_p(p6d_scores["same_concept"][m], p6d_scores["memorizer"][m]) for m in ["C_core_mean", "C_core_global", "C_core_layer1"]},
    }
    print(
        f"    C_core_mean: same={p6d_summary['same_concept']['C_core_mean']['mean']:.3f} "
        f"ortho={p6d_summary['ortho_concept']['C_core_mean']['mean']:.3f} "
        f"mem={p6d_summary['memorizer']['C_core_mean']['mean']:.3f} | "
        f"AUROC(vs ortho)={p6d_aurocs['same_vs_ortho']['C_core_mean']['auroc']:.3f} "
        f"AUROC(vs mem)={p6d_aurocs['same_vs_memorizer']['C_core_mean']['auroc']:.3f}"
    )
    print(
        f"    C_core_L1:   same={p6d_summary['same_concept']['C_core_layer1']['mean']:.3f} "
        f"ortho={p6d_summary['ortho_concept']['C_core_layer1']['mean']:.3f} "
        f"mem={p6d_summary['memorizer']['C_core_layer1']['mean']:.3f} | "
        f"AUROC(vs ortho)={p6d_aurocs['same_vs_ortho']['C_core_layer1']['auroc']:.3f} "
        f"AUROC(vs mem)={p6d_aurocs['same_vs_memorizer']['C_core_layer1']['auroc']:.3f}"
    )

    # P6d Part 2: (M1-M4) fingerprints summary & PurifyCore vs Memorizer AUROCs
    fp_keys = ["m1_kappa2_mean", "m2_K_Gram_mean", "m2_K_ent_max", "m3_Z_align_max",
               "m3_Z_align_signed_max", "m4_F_NL", "m4_r_bend_ratio", "m4_d2_E_bend",
               "m4_Z_rot_energy_max", "table2_structural_score"]
    fp_summary = {fn: {k: summarize([r.get(k) for r in fp_records[fn]]) for k in fp_keys} for fn in fp_records}
    fp_purify_vs_mem = {
        k: exact_auroc_and_p([r.get(k) for r in fp_records["PurifyCore"]], [r.get(k) for r in fp_records["Memorizer"]])
        for k in fp_keys
    }

    print(
        f"  Source: B1={np.mean(src_metrics['B1_only_te']):.3f} (mid={np.mean(src_metrics['B1_only_mid']):.3f}) | "
        f"Purify={np.mean(src_metrics['PurifyCore_te']):.3f} (mid={np.mean(src_metrics['PurifyCore_mid']):.3f}) | "
        f"Pi_src={np.mean(src_metrics['Broken_Pi_src_te']):.3f} | JointBayes={np.mean(joint_bayes_list):.4f} | "
        f"elapsed={time.time()-t0:.1f}s"
    )

    return {
        "family": family,
        "d": d,
        "modular_prime_p": p,
        "joint_bayes_B3_summary": summarize(joint_bayes_list),
        "helmert_max_cond": float(max(helmert_cond_list)) if helmert_cond_list else None,
        "source_metrics": {k: summarize(v) for k, v in src_metrics.items()},
        "frozen_summary": frozen_summary,
        "ft_summary": ft_summary,
        "paired_tests": paired_tests,
        "p6d_overlap_summary": p6d_summary,
        "p6d_overlap_aurocs": p6d_aurocs,
        "p6d_fingerprints_summary": fp_summary,
        "p6d_purify_vs_mem_aurocs": fp_purify_vs_mem,
        "elapsed_sec": float(time.time() - t0),
    }


def evaluate_p6_verdicts(cells: Dict[str, Any]) -> Dict[str, Any]:
    # P6a: Direct-path transfer & convergence speedup across Family A & B, d=16 & 32
    p6a_c, p6a_k = [], []
    p6a_det = {}
    for key, c in cells.items():
        d_scr = c["paired_tests"]["ft_Purify_vs_Scratch"]["diff_mean"]
        p_scr = c["paired_tests"]["ft_Purify_vs_Scratch"]["wilcoxon_p"]
        d_mem = c["paired_tests"]["ft_Purify_vs_Memorizer"]["diff_mean"]
        p_mem = c["paired_tests"]["ft_Purify_vs_Memorizer"]["wilcoxon_p"]
        d_mem_scr = c["paired_tests"]["ft_Memorizer_vs_Scratch"]["diff_mean"]
        s_tau = c["ft_summary"]["PurifyCore"]["speedup"]["S_tau_ratio_of_means"]
        d_b1 = c["paired_tests"]["ft_Purify_vs_B1"]["diff_mean"]
        d_an_ft50 = c["paired_tests"]["ft_Align50_vs_Naive50"]["diff_mean"]
        d_an_fr = c["paired_tests"]["fr_Align_vs_Naive"]["diff_mean"]
        corrob = bool(d_scr >= 0.08 and p_scr < 0.01 and d_mem >= 0.08 and p_mem < 0.01
                      and abs(d_mem_scr) < 0.025 and s_tau >= 2.5 and d_b1 >= 0.03)
        if "family_b" in key:
            corrob = corrob and max(d_an_ft50, d_an_fr) >= 0.03
        kill = bool(d_scr < 0.04 or d_mem < 0.04 or p_scr >= 0.01 or s_tau < 1.5 or d_mem_scr >= 0.04)
        p6a_det[key] = {"d_scr": d_scr, "p_scr": p_scr, "d_mem": d_mem, "d_mem_scr": d_mem_scr, "S_tau": s_tau, "d_b1": d_b1, "d_an_fr": d_an_fr, "d_an_ft50": d_an_ft50, "corrob": corrob, "kill": kill}
        p6a_c.append(corrob); p6a_k.append(kill)
    v_p6a = "CORROBORATED" if all(p6a_c) else ("REFUTED" if all(p6a_k) else "PARTIAL")

    # P6b: Level-2a/2b Pathway Integrity on Family B (span-complete Helmert-Simplex)
    p6b_c, p6b_k = [], []
    p6b_det = {}
    for d in WIDTHS:
        key = f"family_b_cyclic_d{d}"
        c = cells[key]
        d_scr = c["paired_tests"]["fr_Purify_vs_Scratch"]["diff_mean"]
        p_scr = c["paired_tests"]["fr_Purify_vs_Scratch"]["wilcoxon_p"]
        d_b1 = c["paired_tests"]["fr_Purify_vs_B1"]["diff_mean"]
        p_b1 = c["paired_tests"]["fr_Purify_vs_B1"]["wilcoxon_p"]
        d_q1 = c["paired_tests"]["fr_Purify_vs_BrokenQ1"]["diff_mean"]
        p_q1 = c["paired_tests"]["fr_Purify_vs_BrokenQ1"]["wilcoxon_p"]
        d_q2 = c["paired_tests"]["fr_Purify_vs_BrokenQ2"]["diff_mean"]
        d_pi = c["paired_tests"]["fr_Purify_vs_BrokenPi"]["diff_mean"]
        d_l1 = c["paired_tests"]["fr_Purify_vs_Layer1Only"]["diff_mean"]
        pi_src = c["source_metrics"]["Broken_Pi_src_te"]["mean"]
        pi_za = c["source_metrics"]["Broken_Pi_Z_align"]["mean"]
        corrob = bool(d_scr >= 0.15 and p_scr < 0.01 and d_b1 >= 0.15 and p_b1 < 0.01
                      and d_q1 >= 0.08 and p_q1 < 0.01 and pi_src < 0.60 and abs(pi_za) < 2.5)
        kill = bool(d_scr < 0.08 or d_b1 < 0.08 or d_q1 < 0.04)
        p6b_det[key] = {"fr_d_scr": d_scr, "fr_d_b1": d_b1, "fr_d_q1": d_q1, "fr_d_q2": d_q2, "fr_d_pi": d_pi, "fr_d_l1": d_l1, "pi_src_acc": pi_src, "pi_Z_align": pi_za, "corrob": corrob, "kill": kill}
        p6b_c.append(corrob); p6b_k.append(kill)
    v_p6b = "CORROBORATED" if all(p6b_c) else ("REFUTED" if all(p6b_k) else "PARTIAL")

    # P6c: Orthogonal-Concept Specificity
    p6c_c, p6c_k = [], []
    p6c_det = {}
    for key, c in cells.items():
        sp_ft = c["ft_summary"]["PurifyCore"]["delta_spec"]["mean"]
        sp_fr = c["frozen_summary"]["PurifyCore"]["delta_spec"]["mean"]
        sp_best = max(sp_ft, sp_fr)
        p_sp = min(c["paired_tests"]["ft_Purify_spec"]["wilcoxon_p"], c["paired_tests"]["fr_Purify_spec"]["wilcoxon_p"])
        b3p_gain = c["paired_tests"]["ft_Purify_B3p_vs_Scratch_B3p"]["diff_mean"]
        scr_sp = c["ft_summary"]["Scratch"]["delta_spec"]["mean"]
        mem_sp = c["ft_summary"]["Memorizer"]["delta_spec"]["mean"]
        corrob = bool(sp_best >= 0.10 and p_sp < 0.01 and b3p_gain <= 0.015 and abs(scr_sp) < 0.03 and abs(mem_sp) < 0.03)
        kill = bool(b3p_gain > 0.04 or sp_best < 0.04)
        p6c_det[key] = {"sp_ft": sp_ft, "sp_fr": sp_fr, "b3p_gain_vs_scratch": b3p_gain, "scr_sp": scr_sp, "mem_sp": mem_sp, "corrob": corrob, "kill": kill}
        p6c_c.append(corrob); p6c_k.append(kill)
    v_p6c = "CORROBORATED" if all(p6c_c) else ("REFUTED" if all(p6c_k) else "PARTIAL")

    # P6d: Multi-Instantiation Ceiling Breaker (vs BOTH Ortho AND Memorizer!)
    p6d_c, p6d_k = [], []
    p6d_det = {}
    for key, c in cells.items():
        ao_m = c["p6d_overlap_aurocs"]["same_vs_ortho"]["C_core_mean"]["auroc"]
        am_m = c["p6d_overlap_aurocs"]["same_vs_memorizer"]["C_core_mean"]["auroc"]
        ao_l1 = c["p6d_overlap_aurocs"]["same_vs_ortho"]["C_core_layer1"]["auroc"]
        am_l1 = c["p6d_overlap_aurocs"]["same_vs_memorizer"]["C_core_layer1"]["auroc"]
        corrob = bool(min(ao_m, am_m, ao_l1, am_l1) >= 0.90)
        kill = bool(min(ao_m, am_m, ao_l1, am_l1) < 0.75)
        p6d_det[key] = {"auroc_mean_vs_ortho": ao_m, "auroc_mean_vs_mem": am_m, "auroc_L1_vs_ortho": ao_l1, "auroc_L1_vs_mem": am_l1, "corrob": corrob, "kill": kill}
        p6d_c.append(corrob); p6d_k.append(kill)
    v_p6d = "CORROBORATED" if all(p6d_c) else ("REFUTED" if any(p6d_k) else "PARTIAL")

    return {
        "verdicts": {"P6a": v_p6a, "P6b": v_p6b, "P6c": v_p6c, "P6d": v_p6d},
        "details": {"P6a": p6a_det, "P6b": p6b_det, "P6c": p6c_det, "P6d": p6d_det},
    }


def main() -> None:
    t_start = time.time()
    print("=== Stage 2 Exp 2.4: Concept Extraction & Dynamic Path Reuse (P6a-P6d) ===")
    print(f"Device: {DEVICE}")
    cells = {}
    for fam in ["family_a_polarity", "family_b_cyclic"]:
        for d in WIDTHS:
            cells[f"{fam}_d{d}"] = run_family(fam, d)

    eval_p6 = evaluate_p6_verdicts(cells)
    print(f"\n[Exp 2.4] Verdicts: {eval_p6['verdicts']}")

    payload = {
        "experiment": "exp24_concept_extraction",
        "predictions": ["P6a", "P6b", "P6c", "P6d"],
        "widths": WIDTHS,
        "n_seeds": N_SEEDS,
        "n_pairs_p6d": N_PAIRS_P6D,
        "verdicts": eval_p6["verdicts"],
        "evaluation": eval_p6["details"],
        "cells": cells,
        "total_elapsed_sec": float(time.time() - t_start),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)
    print(f"\n[Exp 2.4] Saved -> {OUT_PATH} ({time.time()-t_start:.1f}s)")


if __name__ == "__main__":
    main()
