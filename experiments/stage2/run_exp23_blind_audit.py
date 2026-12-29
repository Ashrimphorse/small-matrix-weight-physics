"""Stage 2 Experiment 2.3: Surgical Gauge/Arrangement Audit (P4) & Blind Pool (P5a/P5b).

Part A (P4): Converged high-folding models at d in {16, 32} (N_SEEDS = 12) across BOTH
  (i) isotropic quad_xor_deg2 and (ii) modular symmetry Z_11 / Z_17 (exact cond=1.000
  Helmert-Simplex embeddings). Applies:
    - Exact G_full (scale_log10_range=6.0, gamma_log10_range=2.0)
    - One-sided hidden permutation Pi_1 (and Pi_2 readout interface check)
    - Paired hidden orthogonal rotation Q_1 in O(d)
  Verifies <1e-10 invariance on M1-M3 & fixed-probe E_bend, classic HTSR failure under
  D_l, and exact detection AUROCs of (M3, M4) vs single-layer HTSR.

Part B (P5a & P5b): Uniform-architecture (d -> d -> d -> 1) blind checkpoint pool
  (N = 160 per width: 20 per sub-population across Pops 1-6 + 20 low-WD Mem + 20
  matched-WD Mem; ZERO input-shape or WD leakage!).
    - P5a: Pop (3) vs {(1),(2),(4),(5),(6)} using ONLY the pre-registered Table 2
      score from smr.diagnose_mlp (+ LOOCV linear check) vs classic HTSR.
    - P5b: Pop (3) Generalizers vs Pop (7b) Matched-WD Random-Label Memorizers (and
      Pop (7a) Low-WD Memorizers) across every pre-registered data-free feature,
      transparently reporting Outcome A vs Outcome B (Theorem 4 Ceiling).

Outputs: results/stage2/exp23_results.json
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
OUT_PATH = os.path.join(RESULTS_DIR, "exp23_results.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIDTHS = [16, 32]
N_SEEDS_P4 = 12
N_PER_POP = 20
MATCHED_WD = 2e-2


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
        return {"n": 0, "mean": None, "std": None, "median": None, "q25": None, "q75": None, "iqr": None, "min": None, "max": None}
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


def exact_auroc_and_p(pos_vals: Sequence[Optional[float]], neg_vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    """Exact rank-based AUROC (ties=0.5) and two-sided Mann-Whitney U p-value."""
    pos = np.array([v for v in pos_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    neg = np.array([v for v in neg_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return {"n_pos": int(pos.size), "n_neg": int(neg.size), "auroc": None, "auroc_abs": None, "mwu_p": None}
    u_res = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    auroc = float(u_res.statistic / (pos.size * neg.size))
    return {
        "n_pos": int(pos.size),
        "n_neg": int(neg.size),
        "auroc": auroc,
        "auroc_directional": float(max(auroc, 1.0 - auroc)),
        "mwu_p": float(u_res.pvalue),
    }


def loocv_linear_auroc(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Leak-free leave-one-out ridge-regularized standardized linear discriminant AUROC."""
    n = X.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Xtr, ytr = X[mask], y[mask]
        mu = Xtr.mean(axis=0)
        sd = np.maximum(Xtr.std(axis=0), 1e-8)
        Ztr = (Xtr - mu) / sd
        Zte = (X[i:i + 1] - mu) / sd
        # Class-balanced ridge linear discriminant
        yt = 2.0 * ytr - 1.0
        w_sample = np.where(ytr == 1, 0.5 / max(ytr.sum(), 1), 0.5 / max((1 - ytr).sum(), 1))
        Sw = (Ztr * w_sample[:, None]).T @ Ztr + 1.0 * np.eye(Ztr.shape[1])
        rhs = (Ztr * (w_sample * yt)[:, None]).sum(axis=0)
        beta = np.linalg.solve(Sw, rhs)
        scores[i] = float((Zte @ beta)[0])
    pos = scores[y == 1]
    neg = scores[y == 0]
    res = exact_auroc_and_p(pos, neg)
    res["pred_scores_mean_pos"] = float(pos.mean())
    res["pred_scores_mean_neg"] = float(neg.mean())
    return res


def make_helmert_embedding(p: int, seed: int) -> np.ndarray:
    H = np.eye(p, dtype=np.float64) - np.ones((p, p), dtype=np.float64) / float(p)
    vals, vecs = np.linalg.eigh(H)
    V = vecs[:, np.argsort(vals)[1:]]
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.standard_normal((p - 1, p - 1)))
    sgn = np.sign(np.diag(R)); sgn[sgn == 0] = 1.0
    return math.sqrt(p) * (V @ (Q * sgn[None, :]))


def train_batched_mlp(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, d_in: int, d: int, B: int,
    steps: int, lr: float, wd: float, batch_size: int, seed: int
) -> List[torch.Tensor]:
    torch.manual_seed(seed)
    W1 = (torch.randn(B, d, d_in, device=DEVICE) * math.sqrt(2.0 / d_in)).requires_grad_(True)
    W2 = (torch.randn(B, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
    W3 = (torch.randn(B, 1, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
    opt = torch.optim.AdamW([W1, W2, W3], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = X_tr.shape[1]
    use_mb = batch_size < N
    for _ in range(steps):
        if use_mb:
            idx = torch.randint(0, N, (batch_size,), device=DEVICE)
            xb, yb = X_tr[:, idx], Y_tr[:, idx]
        else:
            xb, yb = X_tr, Y_tr
        h1 = F.relu(torch.bmm(xb, W1.transpose(1, 2)))
        h2 = F.relu(torch.bmm(h1, W2.transpose(1, 2)))
        out = torch.bmm(h2, W3.transpose(1, 2)).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(out, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return [W1.detach(), W2.detach(), W3.detach()]


def eval_single_np_acc(w_list: List[np.ndarray], X_np: np.ndarray, Y_np: np.ndarray) -> float:
    h1 = np.maximum(0.0, X_np @ w_list[0].T)
    h2 = np.maximum(0.0, h1 @ w_list[1].T)
    out = (h2 @ w_list[2].T).squeeze(-1)
    return float(np.mean((out > 0.0) == (Y_np > 0.5)))


def mixed_deg23_signal(X: torch.Tensor) -> torch.Tensor:
    n_pairs = X.shape[-1] // 2
    x0, x1 = X[:, :, 0::2], X[:, :, 1::2]
    x2 = torch.roll(X, shifts=-2, dims=-1)[:, :, 0::2]
    return (x0 * x1).sum(dim=-1) / math.sqrt(n_pairs) + 0.8 * (x0 * x1 * x2).sum(dim=-1) / math.sqrt(n_pairs)


def run_p4_surgical(d: int) -> Dict[str, Any]:
    """Part A (P4): Exact G_full, Pi_1, Pi_2, and Q_1 on isotropic & modular circuits."""
    print(f"\n[Exp 2.3 Part A / P4] d={d}, N_SEEDS={N_SEEDS_P4} ...")
    p = 11 if d == 16 else 17
    out_circuits = {}

    # Circuit 1: Isotropic quad_xor_deg2
    torch.manual_seed(70000 + d)
    X_tr = torch.randn(N_SEEDS_P4, 32000, d, device=DEVICE)
    X_te = torch.randn(N_SEEDS_P4, 6000, d, device=DEVICE)
    Y_tr = ((X_tr[:, :, 0::2] * X_tr[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    Y_te = ((X_te[:, :, 0::2] * X_te[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    Ws_iso = train_batched_mlp(X_tr, Y_tr, d, d, N_SEEDS_P4, 4500, 5e-3, MATCHED_WD, 512, 70100 + d)

    # Circuit 2: Modular Z_p (exact cond=1.000 Helmert-Simplex)
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    ta, tb = 2.0 * math.pi * aa / p, 2.0 * math.pi * bb / p
    y_mod = ((np.cos(ta + tb) + np.sin(ta + tb)) > 0.0).astype(np.float32)
    xm_tr_l, ym_tr_l, xm_te_l, ym_te_l = [], [], [], []
    ntr = int(0.70 * p * p)
    for s in range(N_SEEDS_P4):
        E = make_helmert_embedding(p, seed=71000 + 100 * d + s)
        Xa = np.concatenate([E[aa], E[bb]], axis=1).astype(np.float32)
        perm = np.random.default_rng(72000 + 100 * d + s).permutation(p * p)
        xm_tr_l.append(Xa[perm[:ntr]]); ym_tr_l.append(y_mod[perm[:ntr]])
        xm_te_l.append(Xa[perm[ntr:]]); ym_te_l.append(y_mod[perm[ntr:]])
    Xm_tr = torch.tensor(np.stack(xm_tr_l), device=DEVICE)
    Ym_tr = torch.tensor(np.stack(ym_tr_l), device=DEVICE)
    Xm_te = torch.tensor(np.stack(xm_te_l), device=DEVICE)
    Ym_te = torch.tensor(np.stack(ym_te_l), device=DEVICE)
    # Multi-task-free single 1-bit modular model grokked with wd=0.5
    Ws_mod = train_batched_mlp(Xm_tr, Ym_tr, 2 * (p - 1), d, N_SEEDS_P4, 6000, 5e-3, 0.5, p * p, 70200 + d)

    for cname, Ws, Xte_t, Yte_t in [
        ("quad_xor_deg2", Ws_iso, X_te, Y_te),
        (f"modular_z{p}", Ws_mod, Xm_te, Ym_te),
    ]:
        recs = {k: [] for k in ["intact", "G_full", "Pi_1", "Pi_2", "Q_1"]}
        gfull_diffs = {"M1_kappa2": [], "M2_K_Gram": [], "M2_K_ent": [], "M3_Z_align": [], "M4_E_bend": [], "M4_F_NL": [], "M4_r_bend": [], "acc": [], "htsr_hill_raw_diff": [], "htsr_csn_raw_diff": [], "htsr_erank_raw_diff": []}
        pi1_spec_diffs = []
        q1_linprod_diffs = []
        q1_sv_diffs = []
        rbend_q1_deltas = []

        for s in range(N_SEEDS_P4):
            w_base = [Ws[0][s].detach().cpu().to(torch.float64).numpy(),
                      Ws[1][s].detach().cpu().to(torch.float64).numpy(),
                      Ws[2][s].detach().cpu().to(torch.float64).numpy()]
            X_ev = Xte_t[s].cpu().to(torch.float64).numpy()
            Y_ev = Yte_t[s].cpu().to(torch.float64).numpy()
            probe_seed = 99991
            diag_seed = 73000 + 100 * d + s

            w_g, _, _ = smr.apply_full_gauge_transform(
                w_base, seed=74000 + s, scale_log10_range=6.0, gamma_log10_range=2.0
            )
            w_pi1, _, _ = smr.apply_one_sided_permutation(w_base, layer_idx=1, seed=75000 + s)
            w_pi2, _, _ = smr.apply_one_sided_permutation(w_base, layer_idx=2, seed=76000 + s)
            w_q1, _, _ = smr.apply_paired_orthogonal_rotation(w_base, layer_idx=1, seed=77000 + s)

            # Check exact invariance of Pi_1 single-layer SVs & Q_1 W2@W1 + SVs
            pi1_spec_diffs.append(max(float(np.max(np.abs(np.linalg.svd(a, compute_uv=False) - np.linalg.svd(b, compute_uv=False)))) for a, b in zip(w_base, w_pi1)))
            q1_sv_diffs.append(max(float(np.max(np.abs(np.linalg.svd(a, compute_uv=False) - np.linalg.svd(b, compute_uv=False)))) for a, b in zip(w_base, w_q1)))
            q1_linprod_diffs.append(float(np.max(np.abs(w_base[1] @ w_base[0] - w_q1[1] @ w_q1[0]))))

            for mode, wm in [("intact", w_base), ("G_full", w_g), ("Pi_1", w_pi1), ("Pi_2", w_pi2), ("Q_1", w_q1)]:
                acc = eval_single_np_acc(wm, X_ev, Y_ev)
                dg = smr.diagnose_mlp(
                    wm, activation="relu", n_probes=8192, n_rot=32, n_null_samples=400,
                    seed=diag_seed, probe_seed=probe_seed, device=DEVICE, dtype="float64"
                )
                recs[mode].append({"seed": s, "test_acc": acc, **dg})

            di, dg_f, dq1 = recs["intact"][-1], recs["G_full"][-1], recs["Q_1"][-1]
            gfull_diffs["acc"].append(abs(di["test_acc"] - dg_f["test_acc"]))
            gfull_diffs["M1_kappa2"].append(abs(di["m1_kappa2_mean"] - dg_f["m1_kappa2_mean"]))
            gfull_diffs["M2_K_Gram"].append(abs(di["m2_K_Gram_mean"] - dg_f["m2_K_Gram_mean"]))
            gfull_diffs["M2_K_ent"].append(abs(di["m2_K_ent_max"] - dg_f["m2_K_ent_max"]))
            gfull_diffs["M3_Z_align"].append(abs(di["m3_Z_align_max"] - dg_f["m3_Z_align_max"]))
            gfull_diffs["M4_E_bend"].append(abs(di["m4_E_bend"] - dg_f["m4_E_bend"]))
            gfull_diffs["M4_F_NL"].append(abs(di["m4_F_NL"] - dg_f["m4_F_NL"]))
            gfull_diffs["M4_r_bend"].append(abs(di["m4_r_bend"] - dg_f["m4_r_bend"]))
            if di["htsr_alpha_hill_mean"] is not None and dg_f["htsr_alpha_hill_mean"] is not None:
                gfull_diffs["htsr_hill_raw_diff"].append(abs(di["htsr_alpha_hill_mean"] - dg_f["htsr_alpha_hill_mean"]))
            if di["htsr_alpha_csn_mean"] is not None and dg_f["htsr_alpha_csn_mean"] is not None:
                gfull_diffs["htsr_csn_raw_diff"].append(abs(di["htsr_alpha_csn_mean"] - dg_f["htsr_alpha_csn_mean"]))
            gfull_diffs["htsr_erank_raw_diff"].append(abs(di["htsr_erank_mean"] - dg_f["htsr_erank_mean"]))
            rbend_q1_deltas.append(dq1["m4_r_bend"] - di["m4_r_bend"])

        # Detection AUROCs: intact vs Pi_1, intact vs Pi_2, intact vs Q_1
        det_features = [
            "m3_Z_align_max", "m4_Z_rot_energy_max", "m4_F_NL", "m4_E_bend",
            "m4_r_bend_ratio", "table2_structural_score",
            "htsr_alpha_hill_mean", "htsr_alpha_csn_mean", "htsr_erank_mean", "htsr_PR_ratio_mean",
        ]
        aurocs = {}
        for mode in ["Pi_1", "Pi_2", "Q_1"]:
            aurocs[f"intact_vs_{mode}"] = {
                f: exact_auroc_and_p([r.get(f) for r in recs["intact"]], [r.get(f) for r in recs[mode]])
                for f in det_features
            }

        summaries = {
            mode: {
                k: summarize([r.get(k) for r in recs[mode]])
                for k in ["test_acc", "m1_kappa2_mean", "m3_Z_align_max", "m3_Z_align_signed_max",
                          "m4_F_NL", "m4_r_bend", "m4_r_bend_ratio", "m4_d2_E_bend",
                          "m4_Z_rot_energy_max", "htsr_alpha_hill_mean", "htsr_erank_mean", "table2_structural_score"]
            }
            for mode in ["intact", "G_full", "Pi_1", "Pi_2", "Q_1"]
        }
        max_gfull = {k: float(max(v)) if v else None for k, v in gfull_diffs.items()}
        print(
            f"  {cname:14s}: intact acc={summaries['intact']['test_acc']['mean']:.3f} | "
            f"Pi1 acc={summaries['Pi_1']['test_acc']['mean']:.3f} | Pi2 acc={summaries['Pi_2']['test_acc']['mean']:.3f} | "
            f"Q1 acc={summaries['Q_1']['test_acc']['mean']:.3f}"
        )
        print(
            f"    G_full max_diff: M1={max_gfull['M1_kappa2']:.1e} M2g={max_gfull['M2_K_Gram']:.1e} "
            f"M3={max_gfull['M3_Z_align']:.1e} Eb={max_gfull['M4_E_bend']:.1e} | HTSR hill diff={max_gfull['htsr_hill_raw_diff']:.2f}"
        )
        print(
            f"    AUROC Pi1: Z_align={aurocs['intact_vs_Pi_1']['m3_Z_align_max']['auroc']:.3f} "
            f"Z_rot={aurocs['intact_vs_Pi_1']['m4_Z_rot_energy_max']['auroc']:.3f} "
            f"HTSR_hill={aurocs['intact_vs_Pi_1']['htsr_alpha_hill_mean']['auroc']:.3f}"
        )
        print(
            f"    AUROC Pi2: Z_rot={aurocs['intact_vs_Pi_2']['m4_Z_rot_energy_max']['auroc']:.3f} "
            f"F_NL={aurocs['intact_vs_Pi_2']['m4_F_NL']['auroc']:.3f}"
        )
        print(
            f"    AUROC Q1:  Z_rot={aurocs['intact_vs_Q_1']['m4_Z_rot_energy_max']['auroc']:.3f} "
            f"HTSR_erank={aurocs['intact_vs_Q_1']['htsr_erank_mean']['auroc']:.3f} | "
            f"mean d(rbend)={np.mean(rbend_q1_deltas):+.2f}"
        )
        out_circuits[cname] = {
            "gfull_max_diffs": max_gfull,
            "pi1_max_sv_diff": float(max(pi1_spec_diffs)),
            "q1_max_sv_diff": float(max(q1_sv_diffs)),
            "q1_max_linprod_diff": float(max(q1_linprod_diffs)),
            "q1_rbend_delta_summary": summarize(rbend_q1_deltas),
            "summaries": summaries,
            "detection_aurocs": aurocs,
            "records": recs,
        }
    return out_circuits


def make_diag_spike_mlp(d: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    ws = [
        rng.standard_normal((d, d)) * math.sqrt(2.0 / d),
        rng.standard_normal((d, d)) * math.sqrt(2.0 / d),
        rng.standard_normal((1, d)) * math.sqrt(1.0 / d),
    ]
    # Strong diagonal entry spike on W_1 and W_2 (half single-entry, half multi-diag)
    if seed % 2 == 0:
        for l in [0, 1]:
            ws[l] = ws[l] + 5.0 * np.diag(rng.choice([-1.0, 1.0], size=d))
    else:
        for l in [0, 1]:
            idx = rng.integers(0, d, size=2)
            ws[l][idx[0], idx[1]] += 12.0 * rng.choice([-1.0, 1.0])
    return ws


def make_aligned_rank1_spike_mlp(d: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    u0 = rng.standard_normal(d); u0 /= np.linalg.norm(u0)
    u1 = rng.standard_normal(d); u1 /= np.linalg.norm(u1)
    u2 = rng.standard_normal(d); u2 /= np.linalg.norm(u2)
    u3 = np.array([1.0])
    s = 4.0
    ws = [
        rng.standard_normal((d, d)) * math.sqrt(2.0 / d) + s * np.outer(u1, u0),
        rng.standard_normal((d, d)) * math.sqrt(2.0 / d) + s * np.outer(u2, u1),
        rng.standard_normal((1, d)) * math.sqrt(1.0 / d) + s * np.outer(u3, u2),
    ]
    return ws


def run_p5_blind_pool(d: int) -> Dict[str, Any]:
    """Part B (P5a & P5b): Uniform d -> d -> d -> 1 blind pool (N=160 per width)."""
    print(f"\n[Exp 2.3 Part B / P5a & P5b] d={d}, N_PER_POP={N_PER_POP} (total {8*N_PER_POP} ckpts) ...")
    n_half = N_PER_POP // 2
    N_tr_gen = 32000
    N_te_gen = 4000
    N_mem = 400 if d == 16 else 800

    torch.manual_seed(80000 + d)
    X_gen_tr = torch.randn(n_half, N_tr_gen, d, device=DEVICE)
    X_gen_te = torch.randn(n_half, N_te_gen, d, device=DEVICE)
    w_star = F.normalize(torch.randn(n_half, d, 1, device=DEVICE), dim=1)
    y_lin_tr = (torch.bmm(X_gen_tr, w_star).squeeze(-1) > 0.0).float()
    y_lin_te = (torch.bmm(X_gen_te, w_star).squeeze(-1) > 0.0).float()
    y_quad_tr = ((X_gen_tr[:, :, 0::2] * X_gen_tr[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    y_quad_te = ((X_gen_te[:, :, 0::2] * X_gen_te[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    y_mix_tr = (mixed_deg23_signal(X_gen_tr) > 0.0).float()
    y_mix_te = (mixed_deg23_signal(X_gen_te) > 0.0).float()

    # Pop 2a: Weak / under-trained (40 steps on quad_xor)
    Ws_weak = train_batched_mlp(X_gen_tr, y_quad_tr, d, d, n_half, 40, 5e-3, MATCHED_WD, 512, 81100 + d)
    # Pop 2b: Linear collapsed
    Ws_lin = train_batched_mlp(X_gen_tr, y_lin_tr, d, d, n_half, 3000, 1e-2, MATCHED_WD, 512, 81200 + d)
    # Pop 3: High-folding generalizing (10 quad_xor + 10 mixed_deg23, ALL matched WD=2e-2 & exact d->d->d->1!)
    Ws_q = train_batched_mlp(X_gen_tr, y_quad_tr, d, d, n_half, 4500, 5e-3, MATCHED_WD, 512, 81300 + d)
    Ws_m = train_batched_mlp(X_gen_tr, y_mix_tr, d, d, n_half, 4500, 5e-3, MATCHED_WD, 512, 81400 + d)

    # Pop 7a (low WD = 1e-4) & Pop 7b (matched WD = 2e-2) Random-Label Memorizers
    torch.manual_seed(82000 + d)
    Xm_tr = torch.randn(N_PER_POP, N_mem, d, device=DEVICE)
    ym_tr = torch.randint(0, 2, (N_PER_POP, N_mem), device=DEVICE).float()
    Xm_te = torch.randn(N_PER_POP, N_te_gen, d, device=DEVICE)
    ym_te = torch.randint(0, 2, (N_PER_POP, N_te_gen), device=DEVICE).float()
    Ws_mem_low = train_batched_mlp(Xm_tr, ym_tr, d, d, N_PER_POP, 3000, 5e-3, 1e-4, N_mem, 82100 + d)
    Ws_mem_match = train_batched_mlp(Xm_tr, ym_tr, d, d, N_PER_POP, 3500, 5e-3, MATCHED_WD, N_mem, 82200 + d)

    def _to_np_list(Ws_b: List[torch.Tensor], i: int) -> List[np.ndarray]:
        return [Ws_b[l][i].detach().cpu().to(torch.float64).numpy() for l in range(3)]

    def _eval_acc_np(ws: List[np.ndarray], xt: torch.Tensor, yt: torch.Tensor, i: int) -> float:
        return eval_single_np_acc(ws, xt[i].cpu().to(torch.float64).numpy(), yt[i].cpu().to(torch.float64).numpy())

    pool: List[Tuple[str, str, List[np.ndarray], Optional[float], Optional[float], float]] = []
    # (population, subcohort, weights, train_acc, test_acc, wd)

    # Pop 1: Random Gaussian
    for s in range(N_PER_POP):
        rng = np.random.default_rng(83000 + 100 * d + s)
        ws = [
            rng.standard_normal((d, d)) * math.sqrt(2.0 / d),
            rng.standard_normal((d, d)) * math.sqrt(2.0 / d),
            rng.standard_normal((1, d)) * math.sqrt(1.0 / d),
        ]
        pool.append(("pop1_random", "random_kaiming", ws, None, None, 0.0))

    # Pop 2: Weak + Linear
    for s in range(n_half):
        ws = _to_np_list(Ws_weak, s)
        pool.append(("pop2_weak_linear", "weak_quad", ws, _eval_acc_np(ws, X_gen_tr, y_quad_tr, s), _eval_acc_np(ws, X_gen_te, y_quad_te, s), MATCHED_WD))
    for s in range(n_half):
        ws = _to_np_list(Ws_lin, s)
        pool.append(("pop2_weak_linear", "linear_deg1", ws, _eval_acc_np(ws, X_gen_tr, y_lin_tr, s), _eval_acc_np(ws, X_gen_te, y_lin_te, s), MATCHED_WD))

    # Pop 3: High-Folding Generalizing (+ Pop 4 Broken Pi_1 + Pop 5 Broken Q_1)
    pop3_ws = []
    for s in range(n_half):
        ws = _to_np_list(Ws_q, s)
        pop3_ws.append(("quad_xor_deg2", ws, _eval_acc_np(ws, X_gen_tr, y_quad_tr, s), _eval_acc_np(ws, X_gen_te, y_quad_te, s), X_gen_te[s], y_quad_te[s]))
    for s in range(n_half):
        ws = _to_np_list(Ws_m, s)
        pop3_ws.append(("mixed_deg23", ws, _eval_acc_np(ws, X_gen_tr, y_mix_tr, s), _eval_acc_np(ws, X_gen_te, y_mix_te, s), X_gen_te[s], y_mix_te[s]))

    for idx, (sub, ws, tr_a, te_a, xt_s, yt_s) in enumerate(pop3_ws):
        pool.append(("pop3_high_folding", sub, ws, tr_a, te_a, MATCHED_WD))
        w_pi, _, _ = smr.apply_one_sided_permutation(ws, layer_idx=1, seed=84000 + 100 * d + idx)
        te_pi = eval_single_np_acc(w_pi, xt_s.cpu().to(torch.float64).numpy(), yt_s.cpu().to(torch.float64).numpy())
        pool.append(("pop4_broken_pi", f"{sub}_Pi1", w_pi, None, te_pi, MATCHED_WD))
        w_q, _, _ = smr.apply_paired_orthogonal_rotation(ws, layer_idx=1, seed=85000 + 100 * d + idx)
        te_q = eval_single_np_acc(w_q, xt_s.cpu().to(torch.float64).numpy(), yt_s.cpu().to(torch.float64).numpy())
        pool.append(("pop5_broken_q", f"{sub}_Q1", w_q, None, te_q, MATCHED_WD))

    # Pop 6: Adversarial Noise Spoofs (half diag spike, half aligned rank-1)
    for s in range(n_half):
        pool.append(("pop6_spoofs", "diag_spike", make_diag_spike_mlp(d, 86000 + 100 * d + s), None, None, 0.0))
    for s in range(n_half):
        pool.append(("pop6_spoofs", "aligned_rank1", make_aligned_rank1_spike_mlp(d, 87000 + 100 * d + s), None, None, 0.0))

    # Pop 7a & 7b: Memorizers
    for s in range(N_PER_POP):
        ws = _to_np_list(Ws_mem_low, s)
        pool.append(("pop7a_mem_low_wd", "mem_low_wd", ws, _eval_acc_np(ws, Xm_tr, ym_tr, s), _eval_acc_np(ws, Xm_te, ym_te, s), 1e-4))
    for s in range(N_PER_POP):
        ws = _to_np_list(Ws_mem_match, s)
        pool.append(("pop7b_mem_matched_wd", "mem_matched_wd", ws, _eval_acc_np(ws, Xm_tr, ym_tr, s), _eval_acc_np(ws, Xm_te, ym_te, s), MATCHED_WD))

    # Diagnose all 160 checkpoints blindly (zero data/label info passed to diagnose_mlp!)
    records = []
    for idx, (pop, sub, ws, tr_a, te_a, wd) in enumerate(pool):
        dg = smr.diagnose_mlp(
            ws, activation="relu", n_probes=8192, n_rot=32, n_null_samples=400,
            seed=88000 + 1000 * d + idx, device=DEVICE, dtype="float64"
        )
        fro_norms = [float(np.linalg.norm(w, "fro")) for w in ws]
        # Compute classic HTSR proximity score -|alpha - 3| (higher = closer to HTSR sweet spot)
        hill_prox = -abs(dg["htsr_alpha_hill_mean"] - 3.0) if dg["htsr_alpha_hill_mean"] is not None else None
        csn_prox = -abs(dg["htsr_alpha_csn_mean"] - 3.0) if dg["htsr_alpha_csn_mean"] is not None else None
        records.append({
            "idx": idx,
            "population": pop,
            "subcohort": sub,
            "wd": wd,
            "train_acc": tr_a,
            "test_acc": te_a,
            "raw_fro_l1": fro_norms[0],
            "raw_fro_l2": fro_norms[1],
            "raw_fro_l3": fro_norms[2],
            "htsr_hill_prox3": hill_prox,
            "htsr_csn_prox3": csn_prox,
            **dg,
        })

    # Population summaries
    pop_names = ["pop1_random", "pop2_weak_linear", "pop3_high_folding", "pop4_broken_pi",
                 "pop5_broken_q", "pop6_spoofs", "pop7a_mem_low_wd", "pop7b_mem_matched_wd"]
    pop_summaries = {}
    for pn in pop_names:
        sub_r = [r for r in records if r["population"] == pn]
        pop_summaries[pn] = {
            k: summarize([r.get(k) for r in sub_r])
            for k in ["train_acc", "test_acc", "canon_scale_product", "raw_fro_l1", "raw_fro_l2",
                      "m1_kappa2_mean", "m2_K_Gram_mean", "m2_K_ent_max",
                      "m3_Z_align_max", "m3_Z_align_signed_max",
                      "m4_F_NL", "m4_r_bend_ratio", "m4_d2_E_bend", "m4_Z_rot_energy_max",
                      "htsr_alpha_hill_mean", "htsr_alpha_csn_mean", "htsr_erank_mean",
                      "table2_structural_score"]
        }
        verdict_counts = {}
        for r in sub_r:
            v = r["table2_verdict"]
            verdict_counts[v] = verdict_counts.get(v, 0) + 1
        pop_summaries[pn]["verdict_counts"] = verdict_counts
        print(
            f"  {pn:21s}: tr={pop_summaries[pn]['train_acc']['mean'] or -1:.3f} te={pop_summaries[pn]['test_acc']['mean'] or -1:.3f} | "
            f"T2={pop_summaries[pn]['table2_structural_score']['mean']:.3f} | "
            f"k2={pop_summaries[pn]['m1_kappa2_mean']['mean']:.2f} za={pop_summaries[pn]['m3_Z_align_signed_max']['mean']:.2f} "
            f"zrot={pop_summaries[pn]['m4_Z_rot_energy_max']['mean']:.2f} eb={pop_summaries[pn]['m4_d2_E_bend']['mean']:.3f} "
            f"kg={pop_summaries[pn]['m2_K_Gram_mean']['mean']:.2f}"
        )

    # P5a: Pop (3) vs {(1),(2),(4),(5),(6)}
    p5a_neg_pops = {"pop1_random", "pop2_weak_linear", "pop4_broken_pi", "pop5_broken_q", "pop6_spoofs"}
    p5a_pos = [r for r in records if r["population"] == "pop3_high_folding"]
    p5a_neg = [r for r in records if r["population"] in p5a_neg_pops]
    p5a_all = p5a_pos + p5a_neg
    y_p5a = np.array([1 if r["population"] == "pop3_high_folding" else 0 for r in p5a_all], dtype=np.int64)

    # Pre-registered Table 2 discrete macro-F1
    yhat_t2 = np.array([1 if r["table2_verdict"] == "high_folding_intact" else 0 for r in p5a_all], dtype=np.int64)
    f1_pos = (2 * ((y_p5a == 1) & (yhat_t2 == 1)).sum()) / max((y_p5a == 1).sum() + (yhat_t2 == 1).sum(), 1)
    f1_neg = (2 * ((y_p5a == 0) & (yhat_t2 == 0)).sum()) / max((y_p5a == 0).sum() + (yhat_t2 == 0).sum(), 1)
    macro_f1_t2 = float(0.5 * (f1_pos + f1_neg))

    # LOOCV linear checks
    def _feat_mat(recs_l: List[Dict[str, Any]], keys: List[str]) -> np.ndarray:
        return np.array([[0.0 if r.get(k) is None else float(r[k]) for k in keys] for r in recs_l], dtype=np.float64)

    suite_loocv = loocv_linear_auroc(
        _feat_mat(p5a_all, ["m3_Z_align_max", "m4_Z_rot_energy_max", "m4_F_NL", "m4_r_bend_ratio", "m2_K_ent_max"]),
        y_p5a,
    )
    htsr_loocv = loocv_linear_auroc(
        _feat_mat(p5a_all, ["htsr_alpha_hill_mean", "htsr_erank_mean"]),
        y_p5a,
    )

    p5a_eval = {
        "table2_structural_score": exact_auroc_and_p([r["table2_structural_score"] for r in p5a_pos], [r["table2_structural_score"] for r in p5a_neg]),
        "table2_discrete_macro_f1": macro_f1_t2,
        "table2_discrete_tp_fp_tn_fn": {
            "tp": int(((y_p5a == 1) & (yhat_t2 == 1)).sum()),
            "fp": int(((y_p5a == 0) & (yhat_t2 == 1)).sum()),
            "tn": int(((y_p5a == 0) & (yhat_t2 == 0)).sum()),
            "fn": int(((y_p5a == 1) & (yhat_t2 == 0)).sum()),
        },
        "suite_loocv_linear": suite_loocv,
        "htsr_hill_prox3": exact_auroc_and_p([r["htsr_hill_prox3"] for r in p5a_pos], [r["htsr_hill_prox3"] for r in p5a_neg]),
        "htsr_neg_hill": exact_auroc_and_p([-r["htsr_alpha_hill_mean"] for r in p5a_pos if r["htsr_alpha_hill_mean"] is not None], [-r["htsr_alpha_hill_mean"] for r in p5a_neg if r["htsr_alpha_hill_mean"] is not None]),
        "htsr_csn_prox3": exact_auroc_and_p([r["htsr_csn_prox3"] for r in p5a_pos], [r["htsr_csn_prox3"] for r in p5a_neg]),
        "htsr_erank": exact_auroc_and_p([r["htsr_erank_mean"] for r in p5a_pos], [r["htsr_erank_mean"] for r in p5a_neg]),
        "htsr_PR_ratio": exact_auroc_and_p([r["htsr_PR_ratio_mean"] for r in p5a_pos], [r["htsr_PR_ratio_mean"] for r in p5a_neg]),
        "htsr_loocv_linear": htsr_loocv,
    }
    p5a_eval["delta_auroc_vs_best_htsr"] = float(
        p5a_eval["table2_structural_score"]["auroc"] - max(
            x["auroc_directional"] for x in [
                p5a_eval["htsr_hill_prox3"], p5a_eval["htsr_erank"], p5a_eval["htsr_loocv_linear"]
            ] if x["auroc_directional"] is not None
        )
    )
    print(
        f"  [P5a d={d}] Table2 AUROC={p5a_eval['table2_structural_score']['auroc']:.4f} (macro-F1={macro_f1_t2:.3f}) | "
        f"LOOCV={suite_loocv['auroc']:.4f} | HTSR hill_prox3={p5a_eval['htsr_hill_prox3']['auroc']:.4f} "
        f"erank={p5a_eval['htsr_erank']['auroc']:.4f} htsr_loocv={htsr_loocv['auroc']:.4f}"
    )

    # P5b: Pop (3) Generalizers vs Pop (7b) Matched-WD Memorizers AND Pop (7a) Low-WD Memorizers
    p5b_features = [
        "m4_E_bend", "m4_d2_E_bend", "m2_K_Gram_mean", "m3_Z_align_signed_max",
        "m3_Z_align_max", "m4_F_NL", "m4_r_bend_ratio", "m4_Z_rot_energy_max",
        "m1_kappa2_mean", "m2_K_ent_max", "table2_structural_score",
        "canon_scale_product", "raw_fro_l1", "raw_fro_l2",
    ]
    mem_match = [r for r in records if r["population"] == "pop7b_mem_matched_wd"]
    mem_low = [r for r in records if r["population"] == "pop7a_mem_low_wd"]
    p5b_matched = {f: exact_auroc_and_p([r.get(f) for r in p5a_pos], [r.get(f) for r in mem_match]) for f in p5b_features}
    p5b_low_wd = {f: exact_auroc_and_p([r.get(f) for r in p5a_pos], [r.get(f) for r in mem_low]) for f in p5b_features}
    p5b_by_task = {}
    for sub in ["quad_xor_deg2", "mixed_deg23"]:
        p3_sub = [r for r in p5a_pos if r["subcohort"] == sub]
        p5b_by_task[sub] = {
            f: exact_auroc_and_p([r.get(f) for r in p3_sub], [r.get(f) for r in mem_match])
            for f in ["m4_E_bend", "m2_K_Gram_mean", "m3_Z_align_signed_max", "m4_F_NL", "m4_r_bend_ratio", "m4_Z_rot_energy_max", "table2_structural_score"]
        }

    # Pre-registered core data-free structural features for Outcome A vs Outcome B
    core_p5b = ["m4_E_bend", "m2_K_Gram_mean", "m3_Z_align_signed_max", "m4_F_NL", "m4_r_bend_ratio", "m4_Z_rot_energy_max"]
    best_f = max(core_p5b, key=lambda f: p5b_matched[f]["auroc_directional"] or 0.0)
    best_auroc = p5b_matched[best_f]["auroc_directional"]
    best_p = p5b_matched[best_f]["mwu_p"]
    print(
        f"  [P5b d={d}] Pop3 vs Matched-WD Mem: "
        + " ".join(f"{k.replace('m4_','').replace('m3_','').replace('m2_','')}={p5b_matched[k]['auroc']:.3f}" for k in core_p5b)
    )
    print(f"    Best pre-reg feature: {best_f} (dir_AUROC={best_auroc:.4f}, p={best_p:.2e})")

    return {
        "d": d,
        "matched_wd": MATCHED_WD,
        "n_mem_samples": N_mem,
        "pop_summaries": pop_summaries,
        "p5a_eval": p5a_eval,
        "p5b_matched_wd_eval": p5b_matched,
        "p5b_low_wd_eval": p5b_low_wd,
        "p5b_by_task_matched_wd": p5b_by_task,
        "p5b_best_feature": {"feature": best_f, "auroc_directional": best_auroc, "mwu_p": best_p},
        "records": records,
    }


def main() -> None:
    t_start = time.time()
    print("=== Stage 2 Exp 2.3: Surgical Audit (P4) & Blind Pool (P5a/P5b) ===")
    print(f"Device: {DEVICE}")

    p4_res = {}
    p5_res = {}
    for d in WIDTHS:
        p4_res[f"d{d}"] = run_p4_surgical(d)
        p5_res[f"d{d}"] = run_p5_blind_pool(d)

    # Honest verdicts
    p4_corrob = True
    p4_killed = False
    for d in WIDTHS:
        for cn, cr in p4_res[f"d{d}"].items():
            gd = cr["gfull_max_diffs"]
            if any((gd[k] or 0.0) > 1e-6 for k in ["M1_kappa2", "M2_K_Gram", "M2_K_ent", "M3_Z_align", "M4_E_bend"]):
                p4_killed = True
            if any((gd[k] or 0.0) > 1e-10 for k in ["M1_kappa2", "M2_K_Gram", "M2_K_ent", "M3_Z_align", "M4_E_bend"]):
                p4_corrob = False
            au_pi1 = max(cr["detection_aurocs"]["intact_vs_Pi_1"]["m3_Z_align_max"]["auroc_directional"],
                         cr["detection_aurocs"]["intact_vs_Pi_1"]["m4_Z_rot_energy_max"]["auroc_directional"])
            au_pi2 = max(cr["detection_aurocs"]["intact_vs_Pi_2"]["m4_Z_rot_energy_max"]["auroc_directional"],
                         cr["detection_aurocs"]["intact_vs_Pi_2"]["m4_F_NL"]["auroc_directional"])
            au_q1 = cr["detection_aurocs"]["intact_vs_Q_1"]["m4_Z_rot_energy_max"]["auroc_directional"]
            if min(au_pi1, au_pi2, au_q1) < 0.85:
                p4_killed = True
            if min(au_pi1, au_pi2, au_q1) <= 0.95:
                p4_corrob = False
    p4_verdict = "REFUTED" if p4_killed else ("CORROBORATED" if p4_corrob else "PARTIAL")

    p5a_corrob = all(
        p5_res[f"d{d}"]["p5a_eval"]["table2_structural_score"]["auroc"] >= 0.95
        and p5_res[f"d{d}"]["p5a_eval"]["table2_discrete_macro_f1"] >= 0.90
        and p5_res[f"d{d}"]["p5a_eval"]["htsr_hill_prox3"]["auroc_directional"] < 0.65
        for d in WIDTHS
    )
    p5a_killed = any(
        p5_res[f"d{d}"]["p5a_eval"]["table2_structural_score"]["auroc"] < 0.85
        or p5_res[f"d{d}"]["p5a_eval"]["delta_auroc_vs_best_htsr"] < 0.25
        for d in WIDTHS
    )
    p5a_verdict = "REFUTED" if p5a_killed else ("CORROBORATED" if p5a_corrob else "PARTIAL")

    # P5b dual outcome
    p5b_best_vals = [p5_res[f"d{d}"]["p5b_best_feature"]["auroc_directional"] for d in WIDTHS]
    p5b_best_ps = [p5_res[f"d{d}"]["p5b_best_feature"]["mwu_p"] for d in WIDTHS]
    if all(v >= 0.80 and p < 0.01 for v, p in zip(p5b_best_vals, p5b_best_ps)):
        p5b_verdict = "OUTCOME_A_COMPRESSIBILITY_SIGNAL"
    elif all(v < 0.75 for v in p5b_best_vals):
        p5b_verdict = "OUTCOME_B_THEOREM4_CEILING"
    else:
        p5b_verdict = "DUAL_MIXED_INTERMEDIATE"

    payload = {
        "experiment": "exp23_blind_audit",
        "predictions": ["P4", "P5a", "P5b"],
        "widths": WIDTHS,
        "n_seeds_p4": N_SEEDS_P4,
        "n_per_pop": N_PER_POP,
        "p4_verdict": p4_verdict,
        "p5a_verdict": p5a_verdict,
        "p5b_verdict": p5b_verdict,
        "p4_surgical": p4_res,
        "p5_blind_pool": p5_res,
        "total_elapsed_sec": float(time.time() - t_start),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)
    print(f"\n[Exp 2.3] P4={p4_verdict} | P5a={p5a_verdict} | P5b={p5b_verdict} | Saved -> {OUT_PATH} ({time.time()-t_start:.1f}s)")


if __name__ == "__main__":
    main()
