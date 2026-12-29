"""Stage 2 Experiment 2.2: Superposition-HTSR Inversion (P1) & Unfolding-Refolding (P3).

Part A (P1): Sweep superposed feature load K in {4, 8, 16, 32, 64, 96} at fixed
  hidden widths d in {16, 32} (N_SEEDS = 10 per cell) on:
    (i)  Sparse-feature hetero-associative router (K -> d -> d -> K, unbiased ReLU,
         Zipfian importance weights, random derangement target).
    (ii) Multi-feature Zipfian nonlinear task (d -> d -> d -> K) comparing wide
         unfolded teacher (d_big = 256 >> K) vs soft-logit distilled tiny student.
  Reports Spearman(K, kappa_2), kappa_2 vs mu_bal at K >= 2d, PR/d, and
  Spearman(alpha_hill, Acc).

Part B (P3): On sample/optimization-limited high-folding nonlinear tasks (mixed_deg23
  and quad_xor_deg2 at d in {16, 32}, N_SEEDS = 12 paired seeds), runs:
    - Fair LR x WD grid search for direct 1-bit hard-label scratch training on a
      held-out validation split (NEVER handicapping scratch!)
    - Weak/under-trained checkpoint reference snapshot (15% of training steps)
    - Scenario B1 (Strict Same-Data 1-Bit Teacher d_big=256 -> Soft-Logit Student d)
    - Scenario B2 (Continuous-Target Dark-Knowledge Teacher d_big=256 -> Soft-Logit Student d)
  Tests paired Delta Acc, Delta r_bend, Delta E_bend, Delta Z_align_max, Delta kappa_2.

Outputs: results/stage2/exp22_results.json
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import small_matrix_rmt as smr

RESULTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "results", "stage2"))
OUT_PATH = os.path.join(RESULTS_DIR, "exp22_results.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIDTHS = [16, 32]
K_LOADS = [4, 8, 16, 32, 64, 96]
N_SEEDS_P1 = 10
N_SEEDS_P3 = 12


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


def spearman_pair(xs: List[Optional[float]], ys: List[Optional[float]]) -> Dict[str, Any]:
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
    return {"n": len(pairs), "rho": float(res.statistic), "p": float(res.pvalue)}


def paired_test(a_vals: List[Optional[float]], b_vals: List[Optional[float]]) -> Dict[str, Any]:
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


def make_derangement(k: int, rng: np.random.Generator) -> np.ndarray:
    if k == 1:
        return np.array([0], dtype=np.int64)
    for _ in range(100):
        p = rng.permutation(k)
        if not np.any(p == np.arange(k)):
            return p
    return np.roll(np.arange(k), 1)


def sample_sparse_features(B: int, N: int, K: int, p_active: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    mask = (torch.rand((B, N, K), generator=g) < p_active).float()
    # Signed sparse features allow unbiased ReLU routing to represent all K features cleanly.
    signs = (torch.randint(0, 2, (B, N, K), generator=g).float() * 2.0 - 1.0)
    mags = 0.5 + torch.rand((B, N, K), generator=g)
    return (mask * signs * mags).to(DEVICE)


def run_p1_router(d: int) -> Dict[str, Any]:
    """Part A(i): Sparse-feature hetero-associative router K -> d -> d -> K."""
    print(f"  [P1-Router d={d}] Sweeping K={K_LOADS} ({N_SEEDS_P1} seeds each)...")
    by_k: Dict[str, Any] = {}
    all_k, all_k2, all_pr, all_hill, all_csn, all_acc, all_r2 = [], [], [], [], [], [], []
    bal_null = smr.get_balanced_gaussian_null((max(K_LOADS), d, d, max(K_LOADS)), n_samples=200, device=DEVICE)
    # Square d x d layer null (matches interior W_2 closely)
    sq_null = smr.get_balanced_gaussian_null((d, d, d, d), n_samples=400, device=DEVICE)
    mu_k2_w2_sq = float(sq_null["kappa2_mean"][1])
    sd_k2_w2_sq = float(sq_null["kappa2_std"][1])

    for K in K_LOADS:
        B = N_SEEDS_P1
        # Keep expected active count per sample around ~1.2-1.8 so superposition scales smoothly.
        p_active = min(0.25, max(0.03, 1.5 / K))
        X_tr = sample_sparse_features(B, 8000, K, p_active, seed=40000 + 100 * d + K)
        X_te = sample_sparse_features(B, 2000, K, p_active, seed=41000 + 100 * d + K)

        rng = np.random.default_rng(42000 + 100 * d + K)
        perm_list = [make_derangement(K, rng) for _ in range(B)]
        perm_t = torch.tensor(np.stack(perm_list), device=DEVICE)  # (B, K)
        Y_tr = torch.gather(X_tr, 2, perm_t.unsqueeze(1).expand(-1, X_tr.shape[1], -1))
        Y_te = torch.gather(X_te, 2, perm_t.unsqueeze(1).expand(-1, X_te.shape[1], -1))

        # Zipfian feature importance weights so K <= d displays heavy tail (Theorem 1a/1b).
        imp = torch.tensor([(k + 1) ** -0.8 for k in range(K)], device=DEVICE)
        imp = imp / imp.mean()

        torch.manual_seed(43000 + 100 * d + K)
        W1 = (torch.randn(B, d, K, device=DEVICE) * math.sqrt(2.0 / K)).requires_grad_(True)
        W2 = (torch.randn(B, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
        W3 = (torch.randn(B, K, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
        steps = 2200
        opt = torch.optim.AdamW([W1, W2, W3], lr=5e-3, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        bs = 256
        for _ in range(steps):
            idx = torch.randint(0, X_tr.shape[1], (bs,), device=DEVICE)
            xb = X_tr[:, idx]
            yb = Y_tr[:, idx]
            h1 = F.relu(torch.bmm(xb, W1.transpose(1, 2)))
            h2 = F.relu(torch.bmm(h1, W2.transpose(1, 2)))
            out = torch.bmm(h2, W3.transpose(1, 2))
            loss = (((out - yb) ** 2) * imp[None, None, :]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            h1 = F.relu(torch.bmm(X_te, W1.transpose(1, 2)))
            h2 = F.relu(torch.bmm(h1, W2.transpose(1, 2)))
            out = torch.bmm(h2, W3.transpose(1, 2))
            ss_res = (((out - Y_te) ** 2) * imp[None, None, :]).sum(dim=(1, 2))
            ss_tot = (((Y_te - Y_te.mean(dim=1, keepdim=True)) ** 2) * imp[None, None, :]).sum(dim=(1, 2))
            r2 = (1.0 - ss_res / ss_tot.clamp_min(1e-12)).cpu().numpy()
            # Weighted sign/recovery cosine per sample
            num = (out * Y_te).sum(dim=-1)
            den = (out.norm(dim=-1) * Y_te.norm(dim=-1)).clamp_min(1e-9)
            nz_mask = (Y_te.norm(dim=-1) > 0.1).float()
            cos_rec = ((num / den) * nz_mask).sum(dim=1) / nz_mask.sum(dim=1).clamp_min(1.0)
            cos_rec = cos_rec.cpu().numpy()
            # Also binary active-feature precision/accuracy (threshold |y_hat| > 0.25 vs |y| > 0.1)
            active_acc = (((out.abs() > 0.25) == (Y_te.abs() > 0.1)).float().mean(dim=(1, 2))).cpu().numpy()

        # Architecture-matched balanced null for (K, d, d, K)
        k_bal = smr.get_balanced_gaussian_null((K, d, d, K), n_samples=200, seed=202601 + K, device=DEVICE)
        mu_k2_w2_k = float(k_bal["kappa2_mean"][1])
        sd_k2_w2_k = float(k_bal["kappa2_std"][1])

        recs = []
        for s in range(B):
            w_list = [W1[s].detach(), W2[s].detach(), W3[s].detach()]
            canon = smr.canonical_balance_mlp(w_list)
            m1_w2 = smr.compute_matrix_m1(canon["W_hat"][1])
            m1_w1 = smr.compute_matrix_m1(canon["W_hat"][0])
            m1_w3 = smr.compute_matrix_m1(canon["W_hat"][2])
            ht_w2 = smr.compute_matrix_htsr_baselines(w_list[1])
            m3 = smr.compute_m3_cross_layer_alignment(canon["W_hat"])
            m2_w2 = smr.compute_matrix_m2(canon["W_hat"][1])
            rec = {
                "seed": s,
                "K": K,
                "r2_weighted": float(r2[s]),
                "cos_recovery": float(cos_rec[s]),
                "active_acc": float(active_acc[s]),
                "w2_kappa2": m1_w2["kappa2"],
                "w2_PR_ratio": m1_w2["PR_ratio"],
                "w2_Z_kappa2_bal": (m1_w2["kappa2"] - mu_k2_w2_k) / max(sd_k2_w2_k, 1e-12) if m1_w2["kappa2"] is not None else None,
                "w1_kappa2": m1_w1["kappa2"],
                "w1_PR_ratio": m1_w1["PR_ratio"],
                "w3_kappa2": m1_w3["kappa2"],
                "w3_PR_ratio": m1_w3["PR_ratio"],
                "w2_htsr_hill": ht_w2["alpha_hill"],
                "w2_htsr_csn": ht_w2["alpha_csn"],
                "w2_htsr_erank": ht_w2["erank"],
                "w2_K_Gram": m2_w2["K_Gram"],
                "w2_K_ent": m2_w2["K_ent"],
                "m3_Z_align_max": m3["Z_align_max"],
                "m3_Z_align_signed_max": m3["Z_align_signed_max"],
            }
            recs.append(rec)
            all_k.append(float(K))
            all_k2.append(rec["w2_kappa2"])
            all_pr.append(rec["w2_PR_ratio"])
            all_hill.append(rec["w2_htsr_hill"])
            all_csn.append(rec["w2_htsr_csn"])
            all_acc.append(rec["r2_weighted"])
            all_r2.append(rec["cos_recovery"])

        s_dict = {
            k: summarize([r.get(k) for r in recs])
            for k in ["r2_weighted", "cos_recovery", "active_acc", "w2_kappa2", "w2_PR_ratio",
                      "w2_Z_kappa2_bal", "w1_kappa2", "w3_kappa2", "w2_htsr_hill", "w2_htsr_csn",
                      "w2_htsr_erank", "m3_Z_align_signed_max"]
        }
        by_k[f"K{K}"] = {
            "K": K,
            "p_active": p_active,
            "mu_k2_w2_bal": mu_k2_w2_k,
            "sd_k2_w2_bal": sd_k2_w2_k,
            "wachter_kappa2_theory": float(2.0 - d / K) if K > d else None,
            "summary": s_dict,
            "records": recs,
        }
        print(
            f"    K={K:2d}: R2={s_dict['r2_weighted']['mean']:.3f} cos={s_dict['cos_recovery']['mean']:.3f} | "
            f"W2 k2={s_dict['w2_kappa2']['mean']:.2f} (null={mu_k2_w2_k:.2f}) PR/d={s_dict['w2_PR_ratio']['mean']:.3f} | "
            f"hill={s_dict['w2_htsr_hill']['mean']:.2f} za={s_dict['m3_Z_align_signed_max']['mean']:.2f}"
        )

    return {
        "d": d,
        "mu_k2_w2_square_null": mu_k2_w2_sq,
        "sd_k2_w2_square_null": sd_k2_w2_sq,
        "by_K": by_k,
        "correlations": {
            "spearman_K_w2_kappa2": spearman_pair(all_k, all_k2),
            "spearman_K_w2_PR_ratio": spearman_pair(all_k, all_pr),
            "spearman_hill_R2": spearman_pair(all_hill, all_acc),
            "spearman_hill_cos": spearman_pair(all_hill, all_r2),
            "spearman_csn_R2": spearman_pair(all_csn, all_acc),
        },
    }


def run_p1_multifeature_distill(d: int) -> Dict[str, Any]:
    """Part A(ii): Wide teacher (d_big=256 >> K) vs distilled tiny student (d) across K."""
    print(f"  [P1-Distill d={d}] Teacher(256) -> Student({d}) across K={K_LOADS} ({N_SEEDS_P1} seeds each)...")
    d_big = 256
    N_tr, N_te = 16000, 4000
    by_k: Dict[str, Any] = {}
    all_k, all_s_k2, all_s_pr, all_s_hill, all_s_acc = [], [], [], [], []
    all_t_pr, all_t_hill = [], []

    for K in K_LOADS:
        B = N_SEEDS_P1
        torch.manual_seed(50000 + 100 * d + K)
        X_tr = torch.randn(B, N_tr, d, device=DEVICE)
        X_te = torch.randn(B, N_te, d, device=DEVICE)
        V = F.normalize(torch.randn(B, K, d, device=DEVICE), dim=-1)  # K unit dirs in R^d
        # Balanced symmetric even nonlinear features: zero linear correlation!
        Y_tr = (torch.bmm(X_tr, V.transpose(1, 2)).abs() > 0.67449).float()
        Y_te = (torch.bmm(X_te, V.transpose(1, 2)).abs() > 0.67449).float()

        imp = torch.tensor([(k + 1) ** -0.7 for k in range(K)], device=DEVICE)
        imp = imp / imp.mean()

        # Train wide teachers sequentially or in mini-batch of 2 to keep VRAM super light & fast
        t_recs = []
        s_recs = []
        t_logits_all = []

        # Batch of 5 teachers at once (256x256x5 is tiny on 16GB RTX 4080!)
        for start in range(0, B, 5):
            end = min(B, start + 5)
            bc = end - start
            torch.manual_seed(51000 + 100 * d + 10 * K + start)
            Wt1 = (torch.randn(bc, d_big, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
            Wt2 = (torch.randn(bc, d_big, d_big, device=DEVICE) * math.sqrt(2.0 / d_big)).requires_grad_(True)
            Wt3 = (torch.randn(bc, K, d_big, device=DEVICE) * math.sqrt(1.0 / d_big)).requires_grad_(True)
            opt_t = torch.optim.AdamW([Wt1, Wt2, Wt3], lr=3e-3, weight_decay=1.5e-2)
            steps_t = 1400
            sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=steps_t)
            for _ in range(steps_t):
                idx = torch.randint(0, N_tr, (512,), device=DEVICE)
                xb = X_tr[start:end, idx]
                yb = Y_tr[start:end, idx]
                h1 = F.relu(torch.bmm(xb, Wt1.transpose(1, 2)))
                h2 = F.relu(torch.bmm(h1, Wt2.transpose(1, 2)))
                out = torch.bmm(h2, Wt3.transpose(1, 2))
                loss = (F.binary_cross_entropy_with_logits(out, yb, reduction="none") * imp[None, None, :]).mean()
                opt_t.zero_grad(set_to_none=True)
                loss.backward()
                opt_t.step()
                sched_t.step()

            with torch.no_grad():
                # Teacher train logits for distillation
                t_log_tr = []
                for c0 in range(0, N_tr, 2000):
                    xb = X_tr[start:end, c0:c0 + 2000]
                    h1 = F.relu(torch.bmm(xb, Wt1.transpose(1, 2)))
                    h2 = F.relu(torch.bmm(h1, Wt2.transpose(1, 2)))
                    t_log_tr.append(torch.bmm(h2, Wt3.transpose(1, 2)))
                t_logits_all.append(torch.cat(t_log_tr, dim=1))

                h1 = F.relu(torch.bmm(X_te[start:end], Wt1.transpose(1, 2)))
                h2 = F.relu(torch.bmm(h1, Wt2.transpose(1, 2)))
                out_te = torch.bmm(h2, Wt3.transpose(1, 2))
                acc_t = ((out_te > 0.0).float() == Y_te[start:end]).float().mean(dim=(1, 2)).cpu().numpy()
                wacc_t = (((out_te > 0.0).float() == Y_te[start:end]).float() * imp[None, None, :]).mean(dim=(1, 2)).cpu().numpy()

            for j in range(bc):
                w2_t = Wt2[j].detach()
                m1_t = smr.compute_matrix_m1(w2_t)
                ht_t = smr.compute_matrix_htsr_baselines(w2_t)
                t_recs.append({
                    "seed": start + j,
                    "acc": float(acc_t[j]),
                    "w_acc": float(wacc_t[j]),
                    "w2_kappa2": m1_t["kappa2"],
                    "w2_PR_ratio": m1_t["PR_ratio"],
                    "w2_htsr_hill": ht_t["alpha_hill"],
                    "w2_htsr_csn": ht_t["alpha_csn"],
                    "w2_htsr_erank": ht_t["erank"],
                })

        t_logits = torch.cat(t_logits_all, dim=0)  # (B, N_tr, K)

        # Train B distilled tiny students simultaneously
        torch.manual_seed(52000 + 100 * d + K)
        Ws1 = (torch.randn(B, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
        Ws2 = (torch.randn(B, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
        Ws3 = (torch.randn(B, K, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
        opt_s = torch.optim.AdamW([Ws1, Ws2, Ws3], lr=6e-3, weight_decay=1e-2)
        steps_s = 2200
        sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=steps_s)
        Temp = 2.0
        t_soft = torch.sigmoid(t_logits / Temp)
        for _ in range(steps_s):
            idx = torch.randint(0, N_tr, (512,), device=DEVICE)
            xb = X_tr[:, idx]
            yb = Y_tr[:, idx]
            sb = t_soft[:, idx]
            h1 = F.relu(torch.bmm(xb, Ws1.transpose(1, 2)))
            h2 = F.relu(torch.bmm(h1, Ws2.transpose(1, 2)))
            out = torch.bmm(h2, Ws3.transpose(1, 2))
            l_hard = (F.binary_cross_entropy_with_logits(out, yb, reduction="none") * imp[None, None, :]).mean()
            l_soft = (F.binary_cross_entropy_with_logits(out / Temp, sb, reduction="none") * imp[None, None, :]).mean() * (Temp * Temp)
            loss = 0.25 * l_hard + 0.75 * l_soft
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            sched_s.step()

        with torch.no_grad():
            h1 = F.relu(torch.bmm(X_te, Ws1.transpose(1, 2)))
            h2 = F.relu(torch.bmm(h1, Ws2.transpose(1, 2)))
            out_te = torch.bmm(h2, Ws3.transpose(1, 2))
            acc_s = ((out_te > 0.0).float() == Y_te).float().mean(dim=(1, 2)).cpu().numpy()
            wacc_s = (((out_te > 0.0).float() == Y_te).float() * imp[None, None, :]).mean(dim=(1, 2)).cpu().numpy()

        # Architecture-matched balanced null for (d, d, d, K)
        s_null = smr.get_balanced_gaussian_null((d, d, d, K), n_samples=200, seed=202650 + K, device=DEVICE)
        mu_k2_w2 = float(s_null["kappa2_mean"][1])
        sd_k2_w2 = float(s_null["kappa2_std"][1])

        for s in range(B):
            w_list = [Ws1[s].detach(), Ws2[s].detach(), Ws3[s].detach()]
            canon = smr.canonical_balance_mlp(w_list)
            m1_w2 = smr.compute_matrix_m1(canon["W_hat"][1])
            m1_w1 = smr.compute_matrix_m1(canon["W_hat"][0])
            ht_w2 = smr.compute_matrix_htsr_baselines(w_list[1])
            m3 = smr.compute_m3_cross_layer_alignment(canon["W_hat"])
            m4 = smr.compute_m4_nonlinear_folding(
                w_list, activation="relu", n_probes=4096, n_rot=16,
                seed=53000 + 100 * d + 10 * K + s, device=DEVICE, dtype="float64", canon=canon
            )
            rec = {
                "seed": s,
                "K": K,
                "acc": float(acc_s[s]),
                "w_acc": float(wacc_s[s]),
                "w2_kappa2": m1_w2["kappa2"],
                "w2_PR_ratio": m1_w2["PR_ratio"],
                "w2_Z_kappa2_bal": (m1_w2["kappa2"] - mu_k2_w2) / max(sd_k2_w2, 1e-12) if m1_w2["kappa2"] is not None else None,
                "w1_kappa2": m1_w1["kappa2"],
                "w2_htsr_hill": ht_w2["alpha_hill"],
                "w2_htsr_csn": ht_w2["alpha_csn"],
                "w2_htsr_erank": ht_w2["erank"],
                "m3_Z_align_signed_max": m3["Z_align_signed_max"],
                "m4_F_NL": m4["F_NL"],
                "m4_r_bend_ratio": m4["r_bend_ratio"],
                "m4_Z_rot_energy_max": m4["Z_rot_energy_max"],
            }
            s_recs.append(rec)
            all_k.append(float(K))
            all_s_k2.append(rec["w2_kappa2"])
            all_s_pr.append(rec["w2_PR_ratio"])
            all_s_hill.append(rec["w2_htsr_hill"])
            all_s_acc.append(rec["acc"])
            all_t_pr.append(t_recs[s]["w2_PR_ratio"])
            all_t_hill.append(t_recs[s]["w2_htsr_hill"])

        t_sum = {k: summarize([r.get(k) for r in t_recs]) for k in ["acc", "w_acc", "w2_kappa2", "w2_PR_ratio", "w2_htsr_hill", "w2_htsr_csn"]}
        s_sum = {k: summarize([r.get(k) for r in s_recs]) for k in ["acc", "w_acc", "w2_kappa2", "w2_PR_ratio", "w2_Z_kappa2_bal", "w2_htsr_hill", "w2_htsr_csn", "m4_F_NL", "m4_r_bend_ratio", "m4_Z_rot_energy_max", "m3_Z_align_signed_max"]}
        by_k[f"K{K}"] = {
            "K": K,
            "mu_k2_w2_bal": mu_k2_w2,
            "sd_k2_w2_bal": sd_k2_w2,
            "teacher_summary": t_sum,
            "student_summary": s_sum,
            "teacher_records": t_recs,
            "student_records": s_recs,
        }
        print(
            f"    K={K:2d}: T256(acc={t_sum['acc']['mean']:.3f},PR/d={t_sum['w2_PR_ratio']['mean']:.3f},hill={t_sum['w2_htsr_hill']['mean']:.2f},csn={t_sum['w2_htsr_csn']['mean']:.2f}) | "
            f"S{d}(acc={s_sum['acc']['mean']:.3f},k2={s_sum['w2_kappa2']['mean']:.2f}[null={mu_k2_w2:.2f}],PR/d={s_sum['w2_PR_ratio']['mean']:.3f},hill={s_sum['w2_htsr_hill']['mean']:.2f},rb/d={s_sum['m4_r_bend_ratio']['mean']:.3f})"
        )

    return {
        "d": d,
        "d_big": d_big,
        "by_K": by_k,
        "correlations": {
            "spearman_K_student_w2_kappa2": spearman_pair(all_k, all_s_k2),
            "spearman_K_student_w2_PR_ratio": spearman_pair(all_k, all_s_pr),
            "spearman_student_hill_acc": spearman_pair(all_s_hill, all_s_acc),
        },
        "teacher_overall_PR_ratio": summarize(all_t_pr),
        "teacher_overall_hill": summarize(all_t_hill),
    }


def make_p3_signal(X: torch.Tensor, task: str) -> torch.Tensor:
    d = X.shape[-1]
    n_pairs = d // 2
    if task == "quad_xor_deg2":
        return (X[:, :, 0::2] * X[:, :, 1::2]).sum(dim=-1) / math.sqrt(n_pairs)
    elif task == "mixed_deg23":
        x0 = X[:, :, 0::2]
        x1 = X[:, :, 1::2]
        x2 = torch.roll(X, shifts=-2, dims=-1)[:, :, 0::2]
        q = (x0 * x1).sum(dim=-1) / math.sqrt(n_pairs)
        c = (x0 * x1 * x2).sum(dim=-1) / math.sqrt(n_pairs)
        return q + 0.8 * c
    raise ValueError(task)


def train_student_batched(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    d: int,
    steps: int,
    lr: float,
    wd: float,
    batch_size: int,
    seed: int,
    soft_targets: Optional[torch.Tensor] = None,
    alpha_hard: float = 1.0,
    temp: float = 2.0,
    weak_step: Optional[int] = None,
) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]]]:
    B = X_tr.shape[0]
    torch.manual_seed(seed)
    W1 = (torch.randn(B, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
    W2 = (torch.randn(B, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
    W3 = (torch.randn(B, 1, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
    opt = torch.optim.AdamW([W1, W2, W3], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = X_tr.shape[1]
    weak_snap = None

    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,), device=DEVICE)
        xb = X_tr[:, idx]
        yb = Y_tr[:, idx]
        h1 = F.relu(torch.bmm(xb, W1.transpose(1, 2)))
        h2 = F.relu(torch.bmm(h1, W2.transpose(1, 2)))
        out = torch.bmm(h2, W3.transpose(1, 2)).squeeze(-1)
        if soft_targets is None:
            loss = F.binary_cross_entropy_with_logits(out, yb)
        else:
            sb = soft_targets[:, idx]
            l_hard = F.binary_cross_entropy_with_logits(out, yb)
            l_soft = F.binary_cross_entropy_with_logits(out / temp, sb) * (temp * temp)
            loss = alpha_hard * l_hard + (1.0 - alpha_hard) * l_soft
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if weak_step is not None and step == weak_step:
            weak_snap = [W1.detach().clone(), W2.detach().clone(), W3.detach().clone()]
    return [W1.detach(), W2.detach(), W3.detach()], weak_snap


def eval_student_acc(Ws: List[torch.Tensor], X: torch.Tensor, Y: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        h1 = F.relu(torch.bmm(X, Ws[0].transpose(1, 2)))
        h2 = F.relu(torch.bmm(h1, Ws[1].transpose(1, 2)))
        out = torch.bmm(h2, Ws[2].transpose(1, 2)).squeeze(-1)
        return ((out > 0.0).float() == Y).float().mean(dim=1).cpu().numpy()


def run_p3_task(d: int, task: str) -> Dict[str, Any]:
    """Part B (P3): Unfolding-Refolding vs Fairly HP-Tuned Scratch."""
    N_tr = 3000 if d == 16 else 6000
    N_val = 2000
    N_te = 4000
    steps = 2000
    bs = 512
    weak_step = int(0.15 * steps)
    d_big = 256
    print(f"  [P3 d={d} {task}] N_tr={N_tr}, fair 16-config HP grid on val split, {N_SEEDS_P3} paired seeds...")

    # Pilot validation set (3 seeds) for genuine fair scratch HP tuning
    torch.manual_seed(60000 + 100 * d + (0 if task == "mixed_deg23" else 50))
    Xv_tr = torch.randn(3, N_tr, d, device=DEVICE)
    Xv_va = torch.randn(3, N_val, d, device=DEVICE)
    Yv_tr = (make_p3_signal(Xv_tr, task) > 0.0).float()
    Yv_va = (make_p3_signal(Xv_va, task) > 0.0).float()

    lr_grid = [1e-3, 3e-3, 5e-3, 1e-2]
    wd_grid = [1e-3, 1e-2, 3e-2, 1e-1]
    grid_results = []
    best_hp = (3e-3, 1e-2)
    best_val_acc = -1.0
    for lr in lr_grid:
        for wd in wd_grid:
            Ws_g, _ = train_student_batched(Xv_tr, Yv_tr, d, steps, lr, wd, bs, seed=61000 + d)
            vacc = float(eval_student_acc(Ws_g, Xv_va, Yv_va).mean())
            grid_results.append({"lr": lr, "wd": wd, "val_acc": vacc})
            if vacc > best_val_acc:
                best_val_acc = vacc
                best_hp = (lr, wd)
    best_lr, best_wd = best_hp
    print(f"    Scratch best HP: lr={best_lr}, wd={best_wd} (val_acc={best_val_acc:.4f})")

    # Full paired N_SEEDS_P3 dataset
    torch.manual_seed(62000 + 100 * d + (0 if task == "mixed_deg23" else 50))
    X_tr = torch.randn(N_SEEDS_P3, N_tr, d, device=DEVICE)
    X_te = torch.randn(N_SEEDS_P3, N_te, d, device=DEVICE)
    F_tr = make_p3_signal(X_tr, task)
    F_te = make_p3_signal(X_te, task)
    Y_tr = (F_tr > 0.0).float()
    Y_te = (F_te > 0.0).float()

    # 1. Fairly tuned Scratch + weak snapshot
    init_seed = 63000 + 100 * d + (0 if task == "mixed_deg23" else 50)
    Ws_scr, Ws_weak = train_student_batched(
        X_tr, Y_tr, d, steps, best_lr, best_wd, bs, seed=init_seed, weak_step=weak_step
    )
    acc_scr = eval_student_acc(Ws_scr, X_te, Y_te)
    acc_weak = eval_student_acc(Ws_weak, X_te, Y_te)

    # 2. Train Wide Teacher (B1: exact same 1-bit hard labels!) & (B2: continuous dark knowledge)
    def train_teachers(continuous: bool) -> Tuple[torch.Tensor, np.ndarray]:
        logits_chunks = []
        accs = []
        for start in range(0, N_SEEDS_P3, 4):
            end = min(N_SEEDS_P3, start + 4)
            bc = end - start
            torch.manual_seed(64000 + (1000 if continuous else 0) + 100 * d + start)
            Wt1 = (torch.randn(bc, d_big, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
            Wt2 = (torch.randn(bc, d_big, d_big, device=DEVICE) * math.sqrt(2.0 / d_big)).requires_grad_(True)
            Wt3 = (torch.randn(bc, 1, d_big, device=DEVICE) * math.sqrt(1.0 / d_big)).requires_grad_(True)
            ot = torch.optim.AdamW([Wt1, Wt2, Wt3], lr=3e-3, weight_decay=2e-2)
            st = torch.optim.lr_scheduler.CosineAnnealingLR(ot, T_max=1600)
            for _ in range(1600):
                idx = torch.randint(0, N_tr, (512,), device=DEVICE)
                xb = X_tr[start:end, idx]
                h1 = F.relu(torch.bmm(xb, Wt1.transpose(1, 2)))
                h2 = F.relu(torch.bmm(h1, Wt2.transpose(1, 2)))
                out = torch.bmm(h2, Wt3.transpose(1, 2)).squeeze(-1)
                if continuous:
                    loss = F.mse_loss(out, F_tr[start:end, idx])
                else:
                    loss = F.binary_cross_entropy_with_logits(out, Y_tr[start:end, idx])
                ot.zero_grad(set_to_none=True)
                loss.backward()
                ot.step()
                st.step()
            with torch.no_grad():
                h1 = F.relu(torch.bmm(X_tr[start:end], Wt1.transpose(1, 2)))
                h2 = F.relu(torch.bmm(h1, Wt2.transpose(1, 2)))
                logits_chunks.append(torch.bmm(h2, Wt3.transpose(1, 2)).squeeze(-1))
                h1e = F.relu(torch.bmm(X_te[start:end], Wt1.transpose(1, 2)))
                h2e = F.relu(torch.bmm(h1e, Wt2.transpose(1, 2)))
                ote = torch.bmm(h2e, Wt3.transpose(1, 2)).squeeze(-1)
                accs.append(((ote > 0.0).float() == Y_te[start:end]).float().mean(dim=1).cpu().numpy())
        return torch.cat(logits_chunks, dim=0), np.concatenate(accs, axis=0)

    t1_logits, t1_acc = train_teachers(continuous=False)
    tc_logits, tc_acc = train_teachers(continuous=True)

    # Distill Scenario B1 (same-data 1-bit teacher, matched init_seed, steps, bs, lr, wd!)
    Temp_b1 = 2.0
    soft_b1 = torch.sigmoid(t1_logits / Temp_b1)
    Ws_d1, _ = train_student_batched(
        X_tr, Y_tr, d, steps, best_lr, best_wd, bs, seed=init_seed,
        soft_targets=soft_b1, alpha_hard=0.3, temp=Temp_b1
    )
    acc_d1 = eval_student_acc(Ws_d1, X_te, Y_te)

    # Distill Scenario B2 (continuous-target dark-knowledge teacher, standardized logits)
    tc_std = tc_logits.std(dim=1, keepdim=True).clamp_min(1e-6)
    Temp_b2 = 1.5
    soft_b2 = torch.sigmoid((tc_logits / tc_std) * 2.5 / Temp_b2)
    Ws_dc, _ = train_student_batched(
        X_tr, Y_tr, d, steps, best_lr, best_wd, bs, seed=init_seed,
        soft_targets=soft_b2, alpha_hard=0.1, temp=Temp_b2
    )
    acc_dc = eval_student_acc(Ws_dc, X_te, Y_te)

    # Diagnose all 4 arms
    arms = {
        "weak": (Ws_weak, acc_weak),
        "scratch_tuned": (Ws_scr, acc_scr),
        "distill_1bit_same_data": (Ws_d1, acc_d1),
        "distill_cont_teacher": (Ws_dc, acc_dc),
    }
    arm_records: Dict[str, List[Dict[str, Any]]] = {}
    arm_summaries: Dict[str, Dict[str, Any]] = {}
    diag_keys = ["test_acc", "m1_kappa2_mean", "m1_PR_ratio_mean", "m3_Z_align_max",
                 "m3_Z_align_signed_max", "m4_F_NL", "m4_r_bend", "m4_r_bend_ratio",
                 "m4_E_bend", "m4_d2_E_bend", "m4_Z_rot_energy_max", "htsr_alpha_hill_mean"]
    for aname, (Ws_a, acc_a) in arms.items():
        recs = []
        for s in range(N_SEEDS_P3):
            dg = smr.diagnose_mlp(
                [Ws_a[0][s], Ws_a[1][s], Ws_a[2][s]],
                activation="relu", n_probes=8192, n_rot=32, n_null_samples=400,
                seed=65000 + 100 * d + s, device=DEVICE, dtype="float64"
            )
            recs.append({"seed": s, "test_acc": float(acc_a[s]), **dg})
        arm_records[aname] = recs
        arm_summaries[aname] = {k: summarize([r.get(k) for r in recs]) for k in diag_keys}
        print(
            f"    {aname:23s}: acc={arm_summaries[aname]['test_acc']['mean']:.4f}±{arm_summaries[aname]['test_acc']['std']:.4f} | "
            f"rb={arm_summaries[aname]['m4_r_bend']['mean']:.2f} eb={arm_summaries[aname]['m4_d2_E_bend']['mean']:.3f} "
            f"|za|={arm_summaries[aname]['m3_Z_align_max']['mean']:.2f} k2={arm_summaries[aname]['m1_kappa2_mean']['mean']:.2f}"
        )

    paired_tests = {}
    for dname in ["distill_1bit_same_data", "distill_cont_teacher"]:
        paired_tests[f"{dname}_vs_scratch"] = {
            k: paired_test([r.get(k) for r in arm_records[dname]], [r.get(k) for r in arm_records["scratch_tuned"]])
            for k in ["test_acc", "m4_r_bend", "m4_E_bend", "m4_d2_E_bend", "m3_Z_align_max", "m1_kappa2_mean", "m4_Z_rot_energy_max"]
        }

    print(f"    Teachers: 1bit_T256={t1_acc.mean():.4f}, cont_T256={tc_acc.mean():.4f}")
    return {
        "d": d,
        "task": task,
        "n_train": N_tr,
        "n_test": N_te,
        "steps": steps,
        "scratch_hp_grid": grid_results,
        "scratch_best_hp": {"lr": best_lr, "wd": best_wd, "val_acc": best_val_acc},
        "teacher_1bit_acc": summarize(t1_acc.tolist()),
        "teacher_cont_acc": summarize(tc_acc.tolist()),
        "arm_summaries": arm_summaries,
        "paired_tests": paired_tests,
        "arm_records": arm_records,
    }


def evaluate_p1_verdict(p1_router: Dict[str, Any], p1_distill: Dict[str, Any]) -> Dict[str, Any]:
    details = {}
    corrob_flags = []
    killed_flags = []
    for d in WIDTHS:
        rk = f"d{d}"
        rr = p1_router[rk]
        rd = p1_distill[rk]
        rho_r = rr["correlations"]["spearman_K_w2_kappa2"]["rho"]
        p_r = rr["correlations"]["spearman_K_w2_kappa2"]["p"]
        rho_d = rd["correlations"]["spearman_K_student_w2_kappa2"]["rho"]
        p_d = rd["correlations"]["spearman_K_student_w2_kappa2"]["p"]
        rho_hill_r = rr["correlations"]["spearman_hill_R2"]["rho"]
        rho_hill_d = rd["correlations"]["spearman_student_hill_acc"]["rho"]

        strong_ks = [K for K in K_LOADS if K >= 2 * d]
        r_below_null = all(
            rr["by_K"][f"K{K}"]["summary"]["w2_kappa2"]["mean"]
            <= rr["by_K"][f"K{K}"]["mu_k2_w2_bal"] + 0.5 * rr["by_K"][f"K{K}"]["sd_k2_w2_bal"]
            for K in strong_ks
        )
        d_below_null = all(
            rd["by_K"][f"K{K}"]["student_summary"]["w2_kappa2"]["mean"]
            <= rd["by_K"][f"K{K}"]["mu_k2_w2_bal"] + 0.5 * rd["by_K"][f"K{K}"]["sd_k2_w2_bal"]
            for K in strong_ks
        )
        t_pr_ok = all(rd["by_K"][f"K{K}"]["teacher_summary"]["w2_PR_ratio"]["mean"] < 0.25 for K in strong_ks)
        s_pr_ok = all(rd["by_K"][f"K{K}"]["student_summary"]["w2_PR_ratio"]["mean"] > 0.35 for K in strong_ks)
        t_hill_vals = [rd["by_K"][f"K{K}"]["teacher_summary"]["w2_htsr_hill"]["mean"] for K in strong_ks]
        t_hill_in_24 = all(v is not None and 2.0 <= v <= 4.0 for v in t_hill_vals)

        corrob_d = bool(
            (rho_r is not None and rho_r < -0.80 and p_r < 0.01)
            and r_below_null
            and t_pr_ok and s_pr_ok
            and (rho_hill_r is not None and rho_hill_r > -0.25)
            and (rho_hill_d is not None and rho_hill_d > -0.25)
        )
        kill_d = bool(
            (rho_r is not None and rho_r > 0.0)
            or (rho_hill_r is not None and rho_hill_r < -0.50 and (rr["correlations"]["spearman_hill_R2"]["p"] or 1.0) < 0.01)
            or (rho_hill_d is not None and rho_hill_d < -0.50 and (rd["correlations"]["spearman_student_hill_acc"]["p"] or 1.0) < 0.01)
        )
        details[rk] = {
            "router_spearman_K_k2": rho_r,
            "distill_spearman_K_k2": rho_d,
            "router_strong_K_below_bal_plus_05sd": r_below_null,
            "distill_strong_K_below_bal_plus_05sd": d_below_null,
            "teacher_PR_lt_025_strong_K": t_pr_ok,
            "teacher_hill_in_2_4_strong_K": t_hill_in_24,
            "student_PR_gt_035_strong_K": s_pr_ok,
            "router_hill_vs_r2_rho": rho_hill_r,
            "distill_hill_vs_acc_rho": rho_hill_d,
            "corrob_d": corrob_d,
            "kill_d": kill_d,
        }
        corrob_flags.append(corrob_d)
        killed_flags.append(kill_d)

    if any(killed_flags):
        verdict = "REFUTED"
    elif all(corrob_flags):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"
    return {"verdict": verdict, "details": details}


def evaluate_p3_verdict(p3_results: Dict[str, Any]) -> Dict[str, Any]:
    details = {}
    for key, res in p3_results.items():
        for dname in ["distill_1bit_same_data", "distill_cont_teacher"]:
            pt = res["paired_tests"][f"{dname}_vs_scratch"]
            dacc = pt["test_acc"]["diff_mean"]
            p_w = pt["test_acc"]["wilcoxon_p"]
            s_rb = res["arm_summaries"]["scratch_tuned"]["m4_r_bend"]["mean"]
            d_rb = res["arm_summaries"][dname]["m4_r_bend"]["mean"]
            rb_pct = (d_rb - s_rb) / max(s_rb, 1e-9)
            d_eb = pt["m4_E_bend"]["diff_mean"]
            d_za = pt["m3_Z_align_max"]["diff_mean"]
            d_k2 = pt["m1_kappa2_mean"]["diff_mean"]
            corrob = bool(
                dacc is not None and dacc >= 0.05 and p_w is not None and p_w < 0.01
                and rb_pct >= 0.15 and d_eb > 0 and d_za > 0 and d_k2 <= 0.2
            )
            killed = bool(
                (dacc is not None and (dacc < 0.02 or (p_w is not None and p_w > 0.05)))
                or (dacc is not None and dacc > 0 and d_eb < 0 and d_za < 0)
            )
            details[f"{key}__{dname}"] = {
                "delta_acc": dacc,
                "wilcoxon_p": p_w,
                "rbend_rel_change": float(rb_pct),
                "delta_E_bend": d_eb,
                "delta_Z_align_max": d_za,
                "delta_kappa2": d_k2,
                "corrob": corrob,
                "killed": killed,
            }
    # Primary verdict based on strict same-data 1-bit teacher on mixed_deg23
    primary = [details[f"d{d}_mixed_deg23__distill_1bit_same_data"] for d in WIDTHS]
    if all(x["corrob"] for x in primary):
        verdict = "CORROBORATED"
    elif all(x["killed"] for x in primary):
        verdict = "REFUTED"
    else:
        verdict = "PARTIAL"
    return {"verdict": verdict, "details": details}


def main() -> None:
    t_start = time.time()
    print("=== Stage 2 Exp 2.2: Superposition-HTSR Inversion (P1) & Unfolding-Refolding (P3) ===")
    print(f"Device: {DEVICE}")

    p1_router = {}
    p1_distill = {}
    for d in WIDTHS:
        p1_router[f"d{d}"] = run_p1_router(d)
        p1_distill[f"d{d}"] = run_p1_multifeature_distill(d)
    p1_verdict = evaluate_p1_verdict(p1_router, p1_distill)
    print(f"\n[Exp 2.2 Part A / P1] Verdict = {p1_verdict['verdict']}")

    p3_results = {}
    for d in WIDTHS:
        for task in ["mixed_deg23", "quad_xor_deg2"]:
            p3_results[f"d{d}_{task}"] = run_p3_task(d, task)
    p3_verdict = evaluate_p3_verdict(p3_results)
    print(f"\n[Exp 2.2 Part B / P3] Verdict = {p3_verdict['verdict']}")

    payload = {
        "experiment": "exp22_superposition",
        "predictions": ["P1", "P3"],
        "widths": WIDTHS,
        "K_loads": K_LOADS,
        "n_seeds_p1": N_SEEDS_P1,
        "n_seeds_p3": N_SEEDS_P3,
        "p1_verdict": p1_verdict["verdict"],
        "p1_evaluation": p1_verdict["details"],
        "p3_verdict": p3_verdict["verdict"],
        "p3_evaluation": p3_verdict["details"],
        "p1_router": p1_router,
        "p1_distill": p1_distill,
        "p3_unfolding_refolding": p3_results,
        "total_elapsed_sec": float(time.time() - t_start),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)
    print(f"\n[Exp 2.2] Saved -> {OUT_PATH} ({time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
