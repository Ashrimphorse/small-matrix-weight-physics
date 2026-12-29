"""Experiment 1: Closing Audited Loopholes (Criteria C1-C4).

Sub-experiments (all multi-seed N >= 10, batched PyTorch CUDA, zero cherry-picking):
  1A (C1): Deconfounded P1 superposition check — iso-accuracy wide(256) vs tiny(16/32),
           fixed-K sparsity sweep, within-K weak vs converged, and K >= d/2 sweep.
  1B (C2): Non-zero-linear-correlation P5b memorizer stress test (rho_1 in {0.25, 0.45})
           vs matched-WD random-label memorizers, testing single-checkpoint metrics
           AND multi-instantiation C_core_layer1 / Z_core_layer1.
  1C (C3): Zero-parameter continuous 5-pillar S_struct vs legacy_table2_score vs HTSR
           on the uniform N=160/width blind pool + Audit G8 multi-head/4L single-interface
           Broken_Pi (proving Z_align_min catches what Z_align_max misses).
  1D (C4): Fully grokked Z_11 / Z_13 / Z_17 p-class & 1-bit P4 surgical closure +
           Family B strict above-chance speedup closure at tau in {0.55, 0.65, 0.75}.

Outputs: results/exp1_loopholes.json
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common  # noqa: E402
import small_matrix_rmt as smr  # noqa: E402

DEVICE = common.get_device()
OUT_PATH = os.path.join(common.RESULTS_DIR, "exp1_loopholes.json")


# ---------------------------------------------------------------------------
# Sub-Experiment 1A: Deconfounded P1 Superposition Check (Criterion C1)
# ---------------------------------------------------------------------------

def _make_derangement(k: int, rng: np.random.Generator) -> np.ndarray:
    if k == 1:
        return np.array([0], dtype=np.int64)
    for _ in range(100):
        p = rng.permutation(k)
        if not np.any(p == np.arange(k)):
            return p
    return np.roll(np.arange(k), 1)


def _sample_sparse_features(b: int, n: int, k: int, p_active: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    mask = (torch.rand((b, n, k), generator=g) < p_active).float()
    signs = torch.randint(0, 2, (b, n, k), generator=g).float() * 2.0 - 1.0
    mags = 0.5 + torch.rand((b, n, k), generator=g)
    return (mask * signs * mags).to(DEVICE)


def _eval_router_metrics(
    w_list: List[torch.Tensor],
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    imp: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        h1 = F.relu(torch.bmm(x_te, w_list[0].transpose(1, 2)))
        h2 = F.relu(torch.bmm(h1, w_list[1].transpose(1, 2)))
        out = torch.bmm(h2, w_list[2].transpose(1, 2))
        ss_res = (((out - y_te) ** 2) * imp[None, None, :]).sum(dim=(1, 2))
        ss_tot = (((y_te - y_te.mean(dim=1, keepdim=True)) ** 2) * imp[None, None, :]).sum(dim=(1, 2))
        r2 = (1.0 - ss_res / ss_tot.clamp_min(1e-12)).cpu().numpy()
        num = (out * y_te).sum(dim=-1)
        den = (out.norm(dim=-1) * y_te.norm(dim=-1)).clamp_min(1e-9)
        nz = (y_te.norm(dim=-1) > 0.1).float()
        cos_rec = (((num / den) * nz).sum(dim=1) / nz.sum(dim=1).clamp_min(1.0)).cpu().numpy()
    return r2, cos_rec


def _router_w2_diag(ws_single: List[torch.Tensor], dims: Tuple[int, ...], bal_null: Dict[str, Any]) -> Dict[str, Any]:
    w_np = [w.detach().cpu().to(torch.float64).numpy() for w in ws_single]
    canon = smr.canonical_balance_mlp(w_np)
    m1_w2 = smr.compute_matrix_m1(canon["W_hat"][1])
    ht_w2 = smr.compute_matrix_htsr_baselines(w_np[1])
    mu_b = float(bal_null["kappa2_mean"][1])
    sd_b = float(bal_null["kappa2_std"][1])
    return {
        "w2_kappa2": m1_w2["kappa2"],
        "w2_PR_ratio": m1_w2["PR_ratio"],
        "w2_Z_kappa2_bal": (m1_w2["kappa2"] - mu_b) / max(sd_b, 1e-12) if m1_w2["kappa2"] is not None else None,
        "w2_htsr_hill": ht_w2["alpha_hill"],
        "w2_htsr_csn": ht_w2["alpha_csn"],
        "w2_htsr_erank": ht_w2["erank"],
    }


def _train_router(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    imp: torch.Tensor,
    d: int,
    steps: int,
    lr: float,
    wd: float,
    seed: int,
    snap_step: Optional[int] = None,
    match_r2_targets: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    b, n_tr, k = x_tr.shape
    torch.manual_seed(seed)
    w1 = (torch.randn(b, d, k, device=DEVICE) * math.sqrt(2.0 / k)).requires_grad_(True)
    w2 = (torch.randn(b, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
    w3 = (torch.randn(b, k, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
    opt = torch.optim.AdamW([w1, w2, w3], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    snap_ws: Optional[List[torch.Tensor]] = None
    snap_r2: Optional[np.ndarray] = None
    snap_cos: Optional[np.ndarray] = None

    best_iso_ws: Optional[List[List[torch.Tensor]]] = None
    best_iso_gap: Optional[np.ndarray] = None
    best_iso_r2: Optional[np.ndarray] = None
    best_iso_step: Optional[List[int]] = None
    if match_r2_targets is not None:
        best_iso_ws = [[w1[s].detach().clone(), w2[s].detach().clone(), w3[s].detach().clone()] for s in range(b)]
        best_iso_gap = np.full(b, float("inf"), dtype=np.float64)
        best_iso_r2 = np.zeros(b, dtype=np.float64)
        best_iso_step = [0] * b

    bs = 256
    for st in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (bs,), device=DEVICE)
        xb, yb = x_tr[:, idx], y_tr[:, idx]
        h1 = F.relu(torch.bmm(xb, w1.transpose(1, 2)))
        h2 = F.relu(torch.bmm(h1, w2.transpose(1, 2)))
        out = torch.bmm(h2, w3.transpose(1, 2))
        loss = (((out - yb) ** 2) * imp[None, None, :]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if snap_step is not None and st == snap_step:
            snap_ws = [w1.detach().clone(), w2.detach().clone(), w3.detach().clone()]
            snap_r2, snap_cos = _eval_router_metrics(snap_ws, x_te, y_te, imp)

        if match_r2_targets is not None and (st == 1 or st % 10 == 0 or st == steps):
            r2_now, _ = _eval_router_metrics([w1.detach(), w2.detach(), w3.detach()], x_te, y_te, imp)
            for s in range(b):
                gap = abs(float(r2_now[s]) - float(match_r2_targets[s]))
                if gap < best_iso_gap[s]:
                    best_iso_gap[s] = gap
                    best_iso_r2[s] = float(r2_now[s])
                    best_iso_step[s] = st
                    best_iso_ws[s] = [w1[s].detach().clone(), w2[s].detach().clone(), w3[s].detach().clone()]

    final_ws = [w1.detach(), w2.detach(), w3.detach()]
    final_r2, final_cos = _eval_router_metrics(final_ws, x_te, y_te, imp)
    return {
        "final_ws": final_ws, "final_r2": final_r2, "final_cos": final_cos,
        "snap_ws": snap_ws, "snap_r2": snap_r2, "snap_cos": snap_cos,
        "iso_ws": best_iso_ws, "iso_r2": best_iso_r2, "iso_step": best_iso_step,
    }


def run_exp1a() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 1A / C1] Deconfounded P1 superposition checks...")
    n_seeds = 10
    results: Dict[str, Any] = {}

    for d in (16, 32):
        k_fix = 3 * d
        rng = np.random.default_rng(11000 + d)
        perms = torch.tensor(np.stack([_make_derangement(k_fix, rng) for _ in range(n_seeds)]), device=DEVICE)
        imp = torch.tensor([(k + 1) ** -0.75 for k in range(k_fix)], device=DEVICE)
        imp = imp / imp.mean()

        # 1A(i): Iso-accuracy width compression (wide=256 vs tiny=d at K=3d, p_active=0.05)
        x_tr = _sample_sparse_features(n_seeds, 8000, k_fix, 0.05, seed=11100 + d)
        x_te = _sample_sparse_features(n_seeds, 2000, k_fix, 0.05, seed=11200 + d)
        y_tr = torch.gather(x_tr, 2, perms.unsqueeze(1).expand(-1, x_tr.shape[1], -1))
        y_te = torch.gather(x_te, 2, perms.unsqueeze(1).expand(-1, x_te.shape[1], -1))

        tiny = _train_router(x_tr, y_tr, x_te, y_te, imp, d=d, steps=2200, lr=5e-3, wd=5e-3, seed=11300 + d)
        wide = _train_router(
            x_tr, y_tr, x_te, y_te, imp, d=256, steps=1200, lr=3e-3, wd=5e-3, seed=11400 + d,
            match_r2_targets=tiny["final_r2"],
        )
        null_t = smr.get_balanced_gaussian_null((k_fix, d, d, k_fix), n_samples=150, seed=202601 + k_fix, device=DEVICE)
        null_w = smr.get_balanced_gaussian_null((k_fix, 256, 256, k_fix), n_samples=60, seed=202602 + k_fix, device=DEVICE)
        iso_recs = []
        for s in range(n_seeds):
            dt = _router_w2_diag([tiny["final_ws"][0][s], tiny["final_ws"][1][s], tiny["final_ws"][2][s]], (k_fix, d, d, k_fix), null_t)
            dw = _router_w2_diag(wide["iso_ws"][s], (k_fix, 256, 256, k_fix), null_w)
            dw_full = _router_w2_diag([wide["final_ws"][0][s], wide["final_ws"][1][s], wide["final_ws"][2][s]], (k_fix, 256, 256, k_fix), null_w)
            iso_recs.append({
                "seed": s,
                "tiny_r2": float(tiny["final_r2"][s]),
                "wide_iso_r2": float(wide["iso_r2"][s]),
                "wide_iso_step": int(wide["iso_step"][s]),
                "wide_full_r2": float(wide["final_r2"][s]),
                "tiny_w2_kappa2": dt["w2_kappa2"],
                "tiny_w2_PR_ratio": dt["w2_PR_ratio"],
                "tiny_w2_hill": dt["w2_htsr_hill"],
                "wide_iso_w2_kappa2": dw["w2_kappa2"],
                "wide_iso_w2_PR_ratio": dw["w2_PR_ratio"],
                "wide_iso_w2_hill": dw["w2_htsr_hill"],
                "wide_full_w2_kappa2": dw_full["w2_kappa2"],
                "wide_full_w2_PR_ratio": dw_full["w2_PR_ratio"],
                "wide_full_w2_hill": dw_full["w2_htsr_hill"],
            })
        pr_mult = float(np.mean([r["tiny_w2_PR_ratio"] for r in iso_recs]) / max(np.mean([r["wide_iso_w2_PR_ratio"] for r in iso_recs]), 1e-12))
        iso_k2_test = common.paired_test([r["tiny_w2_kappa2"] for r in iso_recs], [r["wide_iso_w2_kappa2"] for r in iso_recs])
        print(
            f"  [d={d} Iso-Acc K={k_fix}] tiny R2={np.mean([r['tiny_r2'] for r in iso_recs]):.3f} "
            f"vs wide_iso R2={np.mean([r['wide_iso_r2'] for r in iso_recs]):.3f} | "
            f"PR/d tiny={np.mean([r['tiny_w2_PR_ratio'] for r in iso_recs]):.3f} vs wide_iso={np.mean([r['wide_iso_w2_PR_ratio'] for r in iso_recs]):.3f} "
            f"({pr_mult:.2f}x) | k2 p={iso_k2_test['wilcoxon_p']:.2e}"
        )

        # 1A(ii): Fixed-K sparsity-controlled superposition pressure sweep
        p_grid = [0.02, 0.04, 0.08, 0.16, 0.32]
        sp_by_p: Dict[str, Any] = {}
        all_p, all_sp_k2, all_sp_pr, all_sp_r2, all_sp_hill = [], [], [], [], []
        for pv in p_grid:
            xp_tr = _sample_sparse_features(n_seeds, 8000, k_fix, pv, seed=12000 + 100 * d + int(pv * 1000))
            xp_te = _sample_sparse_features(n_seeds, 2000, k_fix, pv, seed=12500 + 100 * d + int(pv * 1000))
            yp_tr = torch.gather(xp_tr, 2, perms.unsqueeze(1).expand(-1, xp_tr.shape[1], -1))
            yp_te = torch.gather(xp_te, 2, perms.unsqueeze(1).expand(-1, xp_te.shape[1], -1))
            res_p = _train_router(xp_tr, yp_tr, xp_te, yp_te, imp, d=d, steps=2200, lr=5e-3, wd=5e-3, seed=12900 + d + int(pv * 1000))
            recs_p = []
            for s in range(n_seeds):
                dg = _router_w2_diag([res_p["final_ws"][0][s], res_p["final_ws"][1][s], res_p["final_ws"][2][s]], (k_fix, d, d, k_fix), null_t)
                recs_p.append({"seed": s, "p_active": pv, "r2": float(res_p["final_r2"][s]), "cos_rec": float(res_p["final_cos"][s]), **dg})
                all_p.append(pv)
                all_sp_k2.append(dg["w2_kappa2"])
                all_sp_pr.append(dg["w2_PR_ratio"])
                all_sp_r2.append(float(res_p["final_r2"][s]))
                all_sp_hill.append(dg["w2_htsr_hill"])
            sp_by_p[f"p{pv:.2f}"] = {
                "p_active": pv,
                "summary": {k: common.summarize_array([r.get(k) for r in recs_p]) for k in ["r2", "cos_rec", "w2_kappa2", "w2_PR_ratio", "w2_htsr_hill"]},
                "records": recs_p,
            }
            print(
                f"    [d={d} Sparsity p={pv:.2f}] R2={np.mean([r['r2'] for r in recs_p]):.3f} | "
                f"k2={np.mean([r['w2_kappa2'] for r in recs_p]):.3f} | PR/d={np.mean([r['w2_PR_ratio'] for r in recs_p]):.3f} | "
                f"hill={np.mean([r['w2_htsr_hill'] for r in recs_p]):.3f}"
            )
        sp_corrs = {
            "spearman_p_active_kappa2": common.spearman_pair(all_p, all_sp_k2),
            "spearman_p_active_PR_ratio": common.spearman_pair(all_p, all_sp_pr),
            "spearman_p_active_R2": common.spearman_pair(all_p, all_sp_r2),
            "spearman_hill_R2": common.spearman_pair(all_sp_hill, all_sp_r2),
        }

        # 1A(iii): Within-K weak (20% steps) vs converged (100% steps) for K in {2d, 3d}
        within_k: Dict[str, Any] = {}
        for km in (2, 3):
            kv = km * d
            p_act = min(0.25, max(0.03, 1.5 / kv))
            rng_k = np.random.default_rng(13000 + 100 * d + kv)
            pk = torch.tensor(np.stack([_make_derangement(kv, rng_k) for _ in range(n_seeds)]), device=DEVICE)
            imp_k = torch.tensor([(k + 1) ** -0.75 for k in range(kv)], device=DEVICE)
            imp_k = imp_k / imp_k.mean()
            xk_tr = _sample_sparse_features(n_seeds, 8000, kv, p_act, seed=13100 + 100 * d + kv)
            xk_te = _sample_sparse_features(n_seeds, 2000, kv, p_act, seed=13200 + 100 * d + kv)
            yk_tr = torch.gather(xk_tr, 2, pk.unsqueeze(1).expand(-1, xk_tr.shape[1], -1))
            yk_te = torch.gather(xk_te, 2, pk.unsqueeze(1).expand(-1, xk_te.shape[1], -1))
            tr_res = _train_router(xk_tr, yk_tr, xk_te, yk_te, imp_k, d=d, steps=2200, lr=5e-3, wd=5e-3, seed=13300 + d + kv, snap_step=440)
            null_k = smr.get_balanced_gaussian_null((kv, d, d, kv), n_samples=150, seed=202601 + kv, device=DEVICE)
            w_recs, c_recs = [], []
            for s in range(n_seeds):
                dw = _router_w2_diag([tr_res["snap_ws"][0][s], tr_res["snap_ws"][1][s], tr_res["snap_ws"][2][s]], (kv, d, d, kv), null_k)
                dc = _router_w2_diag([tr_res["final_ws"][0][s], tr_res["final_ws"][1][s], tr_res["final_ws"][2][s]], (kv, d, d, kv), null_k)
                w_recs.append({"seed": s, "stage": "weak_20pct", "r2": float(tr_res["snap_r2"][s]), **dw})
                c_recs.append({"seed": s, "stage": "converged_100pct", "r2": float(tr_res["final_r2"][s]), **dc})
            pooled_hill = [r["w2_htsr_hill"] for r in w_recs + c_recs]
            pooled_r2 = [r["r2"] for r in w_recs + c_recs]
            within_k[f"K{kv}"] = {
                "K": kv,
                "p_active": p_act,
                "weak_summary": {k: common.summarize_array([r.get(k) for r in w_recs]) for k in ["r2", "w2_kappa2", "w2_PR_ratio", "w2_htsr_hill"]},
                "conv_summary": {k: common.summarize_array([r.get(k) for r in c_recs]) for k in ["r2", "w2_kappa2", "w2_PR_ratio", "w2_htsr_hill"]},
                "conv_minus_weak_kappa2": common.paired_test([r["w2_kappa2"] for r in c_recs], [r["w2_kappa2"] for r in w_recs]),
                "conv_minus_weak_PR_ratio": common.paired_test([r["w2_PR_ratio"] for r in c_recs], [r["w2_PR_ratio"] for r in w_recs]),
                "within_K_spearman_hill_R2": common.spearman_pair(pooled_hill, pooled_r2),
                "within_K_conv_only_spearman_hill_R2": common.spearman_pair([r["w2_htsr_hill"] for r in c_recs], [r["r2"] for r in c_recs]),
            }
            print(
                f"    [d={d} Within-K={kv}] weak R2={within_k[f'K{kv}']['weak_summary']['r2']['mean']:.3f} "
                f"k2={within_k[f'K{kv}']['weak_summary']['w2_kappa2']['mean']:.3f} -> "
                f"conv R2={within_k[f'K{kv}']['conv_summary']['r2']['mean']:.3f} "
                f"k2={within_k[f'K{kv}']['conv_summary']['w2_kappa2']['mean']:.3f} | "
                f"within-K rho(hill,R2)={within_k[f'K{kv}']['within_K_spearman_hill_R2']['rho']:.3f}"
            )

        # 1A(iv): Classic K >= d/2 sweep (excluding under-loaded K=4 outlier)
        k_sweep = [d // 2, d, 2 * d, 3 * d, 4 * d, 6 * d]
        sw_by_k: Dict[str, Any] = {}
        sk_all, sk_k2, sk_pr, sk_r2, sk_hill = [], [], [], [], []
        for kv in k_sweep:
            p_act = min(0.25, max(0.03, 1.5 / kv))
            rng_s = np.random.default_rng(14000 + 100 * d + kv)
            ps = torch.tensor(np.stack([_make_derangement(kv, rng_s) for _ in range(n_seeds)]), device=DEVICE)
            imp_s = torch.tensor([(k + 1) ** -0.8 for k in range(kv)], device=DEVICE)
            imp_s = imp_s / imp_s.mean()
            xs_tr = _sample_sparse_features(n_seeds, 8000, kv, p_act, seed=14100 + 100 * d + kv)
            xs_te = _sample_sparse_features(n_seeds, 2000, kv, p_act, seed=14200 + 100 * d + kv)
            ys_tr = torch.gather(xs_tr, 2, ps.unsqueeze(1).expand(-1, xs_tr.shape[1], -1))
            ys_te = torch.gather(xs_te, 2, ps.unsqueeze(1).expand(-1, xs_te.shape[1], -1))
            rs = _train_router(xs_tr, ys_tr, xs_te, ys_te, imp_s, d=d, steps=2200, lr=5e-3, wd=5e-3, seed=14300 + d + kv)
            null_s = smr.get_balanced_gaussian_null((kv, d, d, kv), n_samples=150, seed=202601 + kv, device=DEVICE)
            recs_s = []
            for s in range(n_seeds):
                dg = _router_w2_diag([rs["final_ws"][0][s], rs["final_ws"][1][s], rs["final_ws"][2][s]], (kv, d, d, kv), null_s)
                recs_s.append({"seed": s, "K": kv, "r2": float(rs["final_r2"][s]), **dg})
                sk_all.append(float(kv))
                sk_k2.append(dg["w2_kappa2"])
                sk_pr.append(dg["w2_PR_ratio"])
                sk_r2.append(float(rs["final_r2"][s]))
                sk_hill.append(dg["w2_htsr_hill"])
            sw_by_k[f"K{kv}"] = {
                "K": kv,
                "p_active": p_act,
                "mu_k2_bal": float(null_s["kappa2_mean"][1]),
                "wachter_k2_theory": float(2.0 - d / kv) if kv > d else None,
                "summary": {k: common.summarize_array([r.get(k) for r in recs_s]) for k in ["r2", "w2_kappa2", "w2_PR_ratio", "w2_htsr_hill"]},
            }
        sw_corrs = {
            "spearman_K_w2_kappa2": common.spearman_pair(sk_all, sk_k2),
            "spearman_K_w2_PR_ratio": common.spearman_pair(sk_all, sk_pr),
            "spearman_pooled_hill_R2": common.spearman_pair(sk_hill, sk_r2),
        }
        print(
            f"  [d={d} K-Sweep {k_sweep}] rho(K, k2)={sw_corrs['spearman_K_w2_kappa2']['rho']:.3f} "
            f"(p={sw_corrs['spearman_K_w2_kappa2']['p']:.2e}) | "
            f"rho(p_act, k2)={sp_corrs['spearman_p_active_kappa2']['rho']:.3f}"
        )
        results[f"d{d}"] = {
            "iso_accuracy_compression": {
                "K": k_fix,
                "tiny_summary": {k: common.summarize_array([r.get(k) for r in iso_recs]) for k in ["tiny_r2", "tiny_w2_kappa2", "tiny_w2_PR_ratio", "tiny_w2_hill"]},
                "wide_iso_summary": {k: common.summarize_array([r.get(k) for r in iso_recs]) for k in ["wide_iso_r2", "wide_iso_step", "wide_iso_w2_kappa2", "wide_iso_w2_PR_ratio", "wide_iso_w2_hill"]},
                "wide_full_summary": {k: common.summarize_array([r.get(k) for r in iso_recs]) for k in ["wide_full_r2", "wide_full_w2_kappa2", "wide_full_w2_PR_ratio", "wide_full_w2_hill"]},
                "PR_ratio_mult_tiny_over_wide_iso": pr_mult,
                "paired_kappa2_tiny_minus_wide_iso": iso_k2_test,
                "records": iso_recs,
            },
            "sparsity_sweep_fixed_K": {
                "K": k_fix,
                "by_p_active": sp_by_p,
                "correlations": sp_corrs,
            },
            "within_K_weak_vs_conv": within_k,
            "K_sweep_ge_half_d": {
                "K_values": k_sweep,
                "by_K": sw_by_k,
                "correlations": sw_corrs,
            },
        }

    # Evaluate Criterion C1 strictly
    c1_pass = True
    c1_kill = False
    for d_key in ("d16", "d32"):
        sub = results[d_key]
        pr_m = sub["iso_accuracy_compression"]["PR_ratio_mult_tiny_over_wide_iso"]
        k2_p = sub["iso_accuracy_compression"]["paired_kappa2_tiny_minus_wide_iso"]["wilcoxon_p"]
        k2_diff = sub["iso_accuracy_compression"]["paired_kappa2_tiny_minus_wide_iso"]["diff_mean"]
        sp_rho = sub["sparsity_sweep_fixed_K"]["correlations"]["spearman_p_active_kappa2"]["rho"]
        sp_p = sub["sparsity_sweep_fixed_K"]["correlations"]["spearman_p_active_kappa2"]["p"]
        sw_rho = sub["K_sweep_ge_half_d"]["correlations"]["spearman_K_w2_kappa2"]["rho"]
        sw_p = sub["K_sweep_ge_half_d"]["correlations"]["spearman_K_w2_kappa2"]["p"]
        wk_rhos = [v["within_K_spearman_hill_R2"]["rho"] for v in sub["within_K_weak_vs_conv"].values() if v["within_K_spearman_hill_R2"]["rho"] is not None]
        if pr_m < 1.8 or not (k2_diff < 0 and k2_p < 0.01):
            c1_pass = False
        if not (sp_rho is not None and sp_rho > 0.50 and sp_p < 0.01):
            c1_pass = False
        if not (sw_rho is not None and sw_rho < -0.80 and sw_p < 0.001):
            c1_pass = False
        if any(r <= -0.25 for r in wk_rhos):
            c1_pass = False
        if pr_m < 1.0 or any(
            v["within_K_spearman_hill_R2"]["rho"] is not None
            and v["within_K_spearman_hill_R2"]["rho"] < -0.50
            and v["within_K_spearman_hill_R2"]["p"] < 0.01
            for v in sub["within_K_weak_vs_conv"].values()
        ):
            c1_kill = True

    verdict = "REFUTED" if c1_kill else ("CORROBORATED" if c1_pass else "PARTIAL")
    print(f"[Exp 1A / C1] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {"criterion": "C1", "verdict": verdict, "elapsed_sec": time.time() - t0, "widths": results}


# ---------------------------------------------------------------------------
# Sub-Experiment 1B: Non-Zero-Linear-Correlation P5b Stress Test (Criterion C2)
# ---------------------------------------------------------------------------

def run_exp1b() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 1B / C2] Non-zero-linear-correlation P5b memorizer stress test...")
    n_seeds = 15
    wd_match = 2e-2
    cells: Dict[str, Any] = {}

    for d in (16, 32):
        n_mem = 400 if d == 16 else 800
        # Train matched-WD memorizers (2 independent sets for multi-instantiation Mem pairs!)
        torch.manual_seed(21000 + d)
        xm_tr = torch.randn(2 * n_seeds, n_mem, d, device=DEVICE)
        xm_te = torch.randn(2 * n_seeds, 2000, d, device=DEVICE)
        ym_tr = torch.randint(0, 2, (2 * n_seeds, n_mem), device=DEVICE).float()
        ym_te = torch.randint(0, 2, (2 * n_seeds, 2000), device=DEVICE).float()
        ws_mem, _ = common.train_batched_mlp(
            xm_tr, ym_tr, [d, d, d, 1], activation="relu", bias=False,
            steps=4500, lr=5e-3, wd=wd_match, batch_size=n_mem, seed=21100 + d, device=DEVICE,
        )
        mem_tr_acc, _ = common.eval_batched_mlp_acc(ws_mem, None, xm_tr, ym_tr)
        mem_te_acc, _ = common.eval_batched_mlp_acc(ws_mem, None, xm_te, ym_te)

        mem_diags = []
        mem_nps = []
        for s in range(2 * n_seeds):
            wn, _ = common.mlp_tensors_to_np(ws_mem, None, s)
            mem_nps.append(wn)
            if s < n_seeds:
                dg = smr.diagnose_mlp(wn, activation="relu", n_probes=8192, n_rot=32, seed=21200 + 100 * d + s, device=DEVICE)
                mem_diags.append({"seed": s, "train_acc": float(mem_tr_acc[s]), "test_acc": float(mem_te_acc[s]), **dg})

        # Multi-instantiation memorizer pair overlaps
        mem_pair_c1 = []
        mem_pair_z1 = []
        for s in range(n_seeds):
            ov = smr.compute_concept_core_overlap(mem_nps[s], mem_nps[n_seeds + s], seed=21300 + s)
            mem_pair_c1.append(float(ov["C_core_layer1"]))
            nl = smr.compute_self_contained_overlap_null(mem_nps[s], mem_nps[n_seeds + s], n_null=12, seed=21400 + s, n_restarts=3)
            pred = smr.predict_optimal_reset_layer(ov["C_core_per_layer"], nl["null_mean_per_layer"], nl["null_std_per_layer"])
            mem_pair_z1.append(float(pred["z_core_per_layer"][0]))
        print(
            f"  [d={d} Mem wd={wd_match}] tr={np.mean(mem_tr_acc):.3f} te={np.mean(mem_te_acc):.3f} | "
            f"|Za|={np.mean([r['m3_Z_align_max'] for r in mem_diags]):.2f} "
            f"FNL={np.mean([r['m4_F_NL'] for r in mem_diags]):.3f} "
            f"path={np.mean([r['canon_scale_product'] for r in mem_diags]):.1f} | "
            f"mem C1={np.mean(mem_pair_c1):.3f} Z1={np.mean(mem_pair_z1):.2f}"
        )

        for rho1 in (0.25, 0.45):
            # Build n_seeds data triples (B1, B2, B2_perp)
            xs_tr_l, xs_te_l = [], []
            b1_tr_l, b1_te_l, b2_tr_l, b2_te_l, bp_tr_l, bp_te_l = [], [], [], [], [], []
            emp_rhos = []
            for s in range(n_seeds):
                dat = common.make_rho_linear_quad_data(d, rho1, seed=22000 + 1000 * d + int(rho1 * 100) * 50 + s, device=DEVICE)
                emp_rhos.append(dat["empirical_rho1_test"])
                xs_tr_l.append(dat["X_tr"]); xs_te_l.append(dat["X_te"])
                b1_tr_l.append(dat["B1_tr"]); b1_te_l.append(dat["B1_te"])
                b2_tr_l.append(dat["B2_tr"]); b2_te_l.append(dat["B2_te"])
                bp_tr_l.append(dat["B2p_tr"]); bp_te_l.append(dat["B2p_te"])
            xg_tr = torch.stack(xs_tr_l, dim=0)
            xg_te = torch.stack(xs_te_l, dim=0)
            yb1_tr = torch.stack(b1_tr_l, dim=0); yb1_te = torch.stack(b1_te_l, dim=0)
            yb2_tr = torch.stack(b2_tr_l, dim=0); yb2_te = torch.stack(b2_te_l, dim=0)
            ybp_tr = torch.stack(bp_tr_l, dim=0); ybp_te = torch.stack(bp_te_l, dim=0)

            ws_b1, _ = common.train_batched_mlp(xg_tr, yb1_tr, [d, d, d, 1], steps=4000, lr=5e-3, wd=wd_match, batch_size=512, seed=23100 + d + int(rho1 * 100), device=DEVICE)
            ws_b2, _ = common.train_batched_mlp(xg_tr, yb2_tr, [d, d, d, 1], steps=4000, lr=5e-3, wd=wd_match, batch_size=512, seed=23200 + d + int(rho1 * 100), device=DEVICE)
            ws_bp, _ = common.train_batched_mlp(xg_tr, ybp_tr, [d, d, d, 1], steps=4000, lr=5e-3, wd=wd_match, batch_size=512, seed=23300 + d + int(rho1 * 100), device=DEVICE)

            b1_te_acc, _ = common.eval_batched_mlp_acc(ws_b1, None, xg_te, yb1_te)
            b2_te_acc, _ = common.eval_batched_mlp_acc(ws_b2, None, xg_te, yb2_te)
            bp_te_acc, _ = common.eval_batched_mlp_acc(ws_bp, None, xg_te, ybp_te)

            gen_diags = []
            same_c1, same_z1, ortho_c1, ortho_z1 = [], [], [], []
            for s in range(n_seeds):
                w1n, _ = common.mlp_tensors_to_np(ws_b1, None, s)
                w2n, _ = common.mlp_tensors_to_np(ws_b2, None, s)
                wpn, _ = common.mlp_tensors_to_np(ws_bp, None, s)
                dg = smr.diagnose_mlp(w1n, activation="relu", n_probes=8192, n_rot=32, seed=24000 + 100 * d + s, device=DEVICE)
                gen_diags.append({"seed": s, "test_acc": float(b1_te_acc[s]), **dg})

                ov_s = smr.compute_concept_core_overlap(w1n, w2n, seed=24100 + s)
                nl_s = smr.compute_self_contained_overlap_null(w1n, w2n, n_null=12, seed=24200 + s, n_restarts=3)
                pr_s = smr.predict_optimal_reset_layer(ov_s["C_core_per_layer"], nl_s["null_mean_per_layer"], nl_s["null_std_per_layer"])
                same_c1.append(float(ov_s["C_core_layer1"]))
                same_z1.append(float(pr_s["z_core_per_layer"][0]))

                ov_o = smr.compute_concept_core_overlap(w1n, wpn, seed=24300 + s)
                nl_o = smr.compute_self_contained_overlap_null(w1n, wpn, n_null=12, seed=24400 + s, n_restarts=3)
                pr_o = smr.predict_optimal_reset_layer(ov_o["C_core_per_layer"], nl_o["null_mean_per_layer"], nl_o["null_std_per_layer"])
                ortho_c1.append(float(ov_o["C_core_layer1"]))
                ortho_z1.append(float(pr_o["z_core_per_layer"][0]))

            # Compute AUROCs (single-checkpoint: B1 vs Mem1)
            feat_list = [
                "m3_Z_align_max", "m3_Z_align_min", "m3_Z_align_signed_max",
                "m4_F_NL", "m4_r_bend_ratio", "m4_E_bend", "canon_scale_product",
                "S_struct", "legacy_table2_score",
            ]
            single_aurocs = {
                f: common.auroc_stats(
                    [r.get(f) for r in gen_diags],
                    [r.get(f) for r in mem_diags],
                    expected_direction=-1 if f == "canon_scale_product" else 1,
                )
                for f in feat_list
            }
            multi_aurocs = {
                "C_core_layer1_same_vs_ortho": common.exact_auroc_and_p(same_c1, ortho_c1),
                "C_core_layer1_same_vs_mem": common.exact_auroc_and_p(same_c1, mem_pair_c1),
                "Z_core_layer1_same_vs_ortho": common.exact_auroc_and_p(same_z1, ortho_z1),
                "Z_core_layer1_same_vs_mem": common.exact_auroc_and_p(same_z1, mem_pair_z1),
            }
            ck = f"d{d}_rho{int(rho1 * 100)}"
            cells[ck] = {
                "d": d,
                "target_rho1": rho1,
                "empirical_rho1_mean": float(np.mean(emp_rhos)),
                "b1_test_acc": common.summarize_array(b1_te_acc.tolist()),
                "b2_test_acc": common.summarize_array(b2_te_acc.tolist()),
                "bp_test_acc": common.summarize_array(bp_te_acc.tolist()),
                "gen_summary": {k: common.summarize_array([r.get(k) for r in gen_diags]) for k in ["test_acc"] + feat_list},
                "mem_summary": {k: common.summarize_array([r.get(k) for r in mem_diags]) for k in ["train_acc", "test_acc"] + feat_list},
                "single_ckpt_aurocs_gen_vs_mem": single_aurocs,
                "multi_inst_summary": {
                    "same_C1": common.summarize_array(same_c1),
                    "ortho_C1": common.summarize_array(ortho_c1),
                    "mem_C1": common.summarize_array(mem_pair_c1),
                    "same_Z1": common.summarize_array(same_z1),
                    "ortho_Z1": common.summarize_array(ortho_z1),
                    "mem_Z1": common.summarize_array(mem_pair_z1),
                },
                "multi_inst_aurocs": multi_aurocs,
            }
            print(
                f"  [{ck} emp_rho={np.mean(emp_rhos):.3f}] acc={np.mean(b1_te_acc):.3f} FNL={cells[ck]['gen_summary']['m4_F_NL']['mean']:.3f} | "
                f"AUROC |Za|={single_aurocs['m3_Z_align_max']['auroc_signed']:.3f} "
                f"path={single_aurocs['canon_scale_product']['auroc_signed']:.3f} "
                f"FNL={single_aurocs['m4_F_NL']['auroc_signed']:.3f} | "
                f"C1(s/o)={multi_aurocs['C_core_layer1_same_vs_ortho']['auroc']:.3f} "
                f"C1(s/m)={multi_aurocs['C_core_layer1_same_vs_mem']['auroc']:.3f} "
                f"Z1(s/o)={multi_aurocs['Z_core_layer1_same_vs_ortho']['auroc']:.3f}"
            )

    # Evaluate Criterion C2 strictly
    stress_real = all(cells[f"d{d}_rho45"]["gen_summary"]["m4_F_NL"]["mean"] < 0.90 for d in (16, 32))
    single_survives = all(
        (
            cells[ck]["single_ckpt_aurocs_gen_vs_mem"]["m3_Z_align_max"]["auroc_signed"] >= 0.90
            and cells[ck]["single_ckpt_aurocs_gen_vs_mem"]["m3_Z_align_max"]["mwu_p"] < 0.001
        )
        or (
            cells[ck]["single_ckpt_aurocs_gen_vs_mem"]["canon_scale_product"]["auroc_signed"] >= 0.90
            and cells[ck]["single_ckpt_aurocs_gen_vs_mem"]["canon_scale_product"]["mwu_p"] < 0.001
        )
        for ck in cells
    )
    multi_survives = all(
        cells[ck]["multi_inst_aurocs"]["C_core_layer1_same_vs_ortho"]["auroc"] >= 0.90
        and cells[ck]["multi_inst_aurocs"]["C_core_layer1_same_vs_mem"]["auroc"] >= 0.90
        for ck in cells
    )
    single_killed = any(
        cells[f"d{d}_rho45"]["single_ckpt_aurocs_gen_vs_mem"]["m3_Z_align_max"]["auroc_signed"] < 0.75
        and cells[f"d{d}_rho45"]["single_ckpt_aurocs_gen_vs_mem"]["canon_scale_product"]["auroc_signed"] < 0.75
        for d in (16, 32)
    )
    multi_killed = any(
        cells[ck]["multi_inst_aurocs"]["C_core_layer1_same_vs_ortho"]["auroc"] < 0.80
        or cells[ck]["multi_inst_aurocs"]["C_core_layer1_same_vs_mem"]["auroc"] < 0.80
        for ck in cells
    )

    if single_killed and multi_killed:
        verdict = "REFUTED"
    elif stress_real and single_survives and multi_survives:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"
    print(f"[Exp 1B / C2] stress_real={stress_real} single={single_survives} multi={multi_survives} -> {verdict} ({time.time() - t0:.1f}s)")
    return {
        "criterion": "C2",
        "verdict": verdict,
        "stress_real_fnl_lt_090_at_rho45": stress_real,
        "single_ckpt_survives_ge_090": single_survives,
        "multi_inst_survives_ge_090": multi_survives,
        "elapsed_sec": time.time() - t0,
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# Sub-Experiment 1C: S_struct Blind Pool & Audit G8 Multi-Head/4L Broken_Pi (C3)
# ---------------------------------------------------------------------------

def _make_diag_spike_mlp(d: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    ws = [
        rng.standard_normal((d, d)) * math.sqrt(2.0 / d),
        rng.standard_normal((d, d)) * math.sqrt(2.0 / d),
        rng.standard_normal((1, d)) * math.sqrt(1.0 / d),
    ]
    if seed % 2 == 0:
        for l_idx in (0, 1):
            ws[l_idx] = ws[l_idx] + 5.0 * np.diag(rng.choice([-1.0, 1.0], size=d))
    else:
        for l_idx in (0, 1):
            idx = rng.integers(0, d, size=2)
            ws[l_idx][idx[0], idx[1]] += 12.0 * rng.choice([-1.0, 1.0])
    return ws


def _loocv_linear_auroc(x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    n = x.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        xtr, ytr = x[mask], y[mask]
        mu = xtr.mean(axis=0)
        sd = np.maximum(xtr.std(axis=0), 1e-8)
        ztr = (xtr - mu) / sd
        zte = (x[i:i + 1] - mu) / sd
        yt = 2.0 * ytr - 1.0
        ws = np.where(ytr == 1, 0.5 / max(ytr.sum(), 1), 0.5 / max((1 - ytr).sum(), 1))
        sw = (ztr * ws[:, None]).T @ ztr + np.eye(ztr.shape[1])
        rhs = (ztr * (ws * yt)[:, None]).sum(axis=0)
        beta = np.linalg.solve(sw, rhs)
        scores[i] = float((zte @ beta)[0])
    return common.exact_auroc_and_p(scores[y == 1], scores[y == 0])


def run_exp1c() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 1C / C3] Continuous S_struct blind pool & Audit G8 Z_align_min test...")
    n_pop = 20
    blind_res: Dict[str, Any] = {}
    g8_res: Dict[str, Any] = {}

    for d in (16, 32):
        # Build all 8 sub-populations (160 total, uniform d->d->d->1)
        torch.manual_seed(31000 + d)
        x_tr = torch.randn(n_pop, 32000, d, device=DEVICE)
        x_te = torch.randn(n_pop, 4000, d, device=DEVICE)

        # Pop 2: linear_deg1
        w_star = F.normalize(torch.randn(n_pop, d, 1, device=DEVICE), dim=1)
        y_lin = (torch.bmm(x_tr, w_star).squeeze(-1) > 0.0).float()
        ws_lin, _ = common.train_batched_mlp(x_tr, y_lin, [d, d, d, 1], steps=3000, lr=1e-2, wd=2e-2, batch_size=512, seed=31100 + d, device=DEVICE)

        # Pop 3: 10 quad_xor_deg2 + 10 mixed_deg23
        y_quad = ((x_tr[:10, :, 0::2] * x_tr[:10, :, 1::2]).sum(dim=-1) > 0.0).float()
        y_mix = (common.mixed_deg23_signal(x_tr[10:]) > 0.0).float()
        ws_q, _ = common.train_batched_mlp(x_tr[:10], y_quad, [d, d, d, 1], steps=4500, lr=5e-3, wd=2e-2, batch_size=512, seed=31200 + d, device=DEVICE)
        ws_m, _ = common.train_batched_mlp(x_tr[10:], y_mix, [d, d, d, 1], steps=4500, lr=5e-3, wd=2e-2, batch_size=512, seed=31300 + d, device=DEVICE)

        pop3_ws = []
        pop3_sub = []
        for i in range(10):
            wn, _ = common.mlp_tensors_to_np(ws_q, None, i)
            pop3_ws.append(wn); pop3_sub.append("quad_xor_deg2")
        for i in range(10):
            wn, _ = common.mlp_tensors_to_np(ws_m, None, i)
            pop3_ws.append(wn); pop3_sub.append("mixed_deg23")

        # Pop 7a (low WD=1e-4) and Pop 7b (matched WD=0.02) memorizers
        n_mem = 400 if d == 16 else 800
        torch.manual_seed(31400 + d)
        xm_tr = torch.randn(n_pop, n_mem, d, device=DEVICE)
        ym_tr = torch.randint(0, 2, (n_pop, n_mem), device=DEVICE).float()
        ws_mem_low, _ = common.train_batched_mlp(xm_tr, ym_tr, [d, d, d, 1], steps=4000, lr=5e-3, wd=1e-4, batch_size=n_mem, seed=31500 + d, device=DEVICE)
        ws_mem_mat, _ = common.train_batched_mlp(xm_tr, ym_tr, [d, d, d, 1], steps=4500, lr=5e-3, wd=2e-2, batch_size=n_mem, seed=31600 + d, device=DEVICE)

        pool_records: List[Dict[str, Any]] = []
        def _add_pop(pop_name: str, w_models: List[List[np.ndarray]], subtypes: Optional[List[str]] = None) -> None:
            for idx, wm in enumerate(w_models):
                dg = smr.diagnose_mlp(wm, activation="relu", n_probes=8192, n_rot=32, seed=32000 + 1000 * d + len(pool_records), device=DEVICE)
                pool_records.append({
                    "pop": pop_name,
                    "subtype": pop_name if subtypes is None else subtypes[idx],
                    "is_pop3": 1 if pop_name == "pop3_high_fold" else 0,
                    **dg,
                })

        # Pop 1: Random Kaiming
        rand_ws = []
        for i in range(n_pop):
            rg = np.random.default_rng(32100 + 100 * d + i)
            rand_ws.append([
                rg.standard_normal((d, d)) * math.sqrt(2.0 / d),
                rg.standard_normal((d, d)) * math.sqrt(2.0 / d),
                rg.standard_normal((1, d)) * math.sqrt(1.0 / d),
            ])
        _add_pop("pop1_random", rand_ws)
        _add_pop("pop2_linear", [common.mlp_tensors_to_np(ws_lin, None, i)[0] for i in range(n_pop)])
        _add_pop("pop3_high_fold", pop3_ws, subtypes=pop3_sub)
        _add_pop("pop4_broken_pi", [smr.apply_one_sided_permutation(wm, layer_idx=1, seed=32200 + i)[0] for i, wm in enumerate(pop3_ws)])
        _add_pop("pop5_broken_q", [smr.apply_paired_orthogonal_rotation(wm, layer_idx=1, seed=32300 + i)[0] for i, wm in enumerate(pop3_ws)])
        _add_pop("pop6_diag_spike", [_make_diag_spike_mlp(d, seed=32400 + 100 * d + i) for i in range(n_pop)])
        _add_pop("pop7a_mem_low_wd", [common.mlp_tensors_to_np(ws_mem_low, None, i)[0] for i in range(n_pop)])
        _add_pop("pop7b_mem_matched_wd", [common.mlp_tensors_to_np(ws_mem_mat, None, i)[0] for i in range(n_pop)])

        # Evaluate P5a pool (Pops 1-6, N=120) and Full pool (Pops 1-7b, N=160)
        p5a_recs = [r for r in pool_records if r["pop"] in {
            "pop1_random", "pop2_linear", "pop3_high_fold", "pop4_broken_pi", "pop5_broken_q", "pop6_diag_spike"
        }]
        score_keys = ["S_struct", "legacy_table2_score", "htsr_alpha_hill_mean", "htsr_alpha_csn_mean", "htsr_erank_mean", "htsr_PR_ratio_mean"]

        p5a_auroc = {}
        full_auroc = {}
        for sk in score_keys:
            p5a_auroc[sk] = common.exact_auroc_and_p(
                [r.get(sk) for r in p5a_recs if r["is_pop3"] == 1],
                [r.get(sk) for r in p5a_recs if r["is_pop3"] == 0],
            )
            full_auroc[sk] = common.exact_auroc_and_p(
                [r.get(sk) for r in pool_records if r["is_pop3"] == 1],
                [r.get(sk) for r in pool_records if r["is_pop3"] == 0],
            )

        # HTSR LOOCV baseline on P5a (N=120)
        ht_feats = ["htsr_alpha_hill_mean", "htsr_alpha_csn_mean", "htsr_erank_mean", "htsr_PR_ratio_mean"]
        x_ht = np.array([[0.0 if r.get(f) is None else float(r[f]) for f in ht_feats] for r in p5a_recs], dtype=np.float64)
        y_ht = np.array([r["is_pop3"] for r in p5a_recs], dtype=np.int64)
        ht_loocv = _loocv_linear_auroc(x_ht, y_ht)

        f1_s_struct_p5a = common.binary_macro_f1(
            [r["is_pop3"] for r in p5a_recs], [r["S_struct"] for r in p5a_recs], threshold=0.5
        )
        f1_legacy_p5a = common.binary_macro_f1(
            [r["is_pop3"] for r in p5a_recs], [r["legacy_table2_score"] for r in p5a_recs], threshold=0.5
        )
        f1_s_struct_full = common.binary_macro_f1(
            [r["is_pop3"] for r in pool_records], [r["S_struct"] for r in pool_records], threshold=0.5
        )

        # Count mixed_deg23 false negatives at threshold 0.50
        mix_recs = [r for r in p5a_recs if r["subtype"] == "mixed_deg23"]
        mix_fn_s = int(sum(1 for r in mix_recs if r["S_struct"] < 0.5))
        mix_fn_leg = int(sum(1 for r in mix_recs if r["legacy_table2_score"] < 0.5))

        best_htsr_p5a = max(
            p5a_auroc[k]["auroc_unsigned_max"]
            for k in ht_feats
            if p5a_auroc[k]["auroc_unsigned_max"] is not None
        )
        blind_res[f"d{d}"] = {
            "n_total": len(pool_records),
            "n_p5a_pool": len(p5a_recs),
            "p5a_aurocs": p5a_auroc,
            "full_160_aurocs": full_auroc,
            "htsr_loocv_p5a": ht_loocv,
            "best_single_htsr_p5a_auroc": float(best_htsr_p5a),
            "s_struct_macro_f1_050_p5a": f1_s_struct_p5a,
            "legacy_macro_f1_050_p5a": f1_legacy_p5a,
            "s_struct_macro_f1_050_full": f1_s_struct_full,
            "mixed_deg23_fn_s_struct": mix_fn_s,
            "mixed_deg23_fn_legacy": mix_fn_leg,
            "mixed_deg23_S_struct_summary": common.summarize_array([r["S_struct"] for r in mix_recs]),
            "mixed_deg23_Z_rot_joint_summary": common.summarize_array([r["m4_Z_rot_joint_max"] for r in mix_recs]),
            "mixed_deg23_Z_rot_energy_summary": common.summarize_array([r["m4_Z_rot_energy_max"] for r in mix_recs]),
            "pop_summaries": {
                pn: {
                    k: common.summarize_array([r.get(k) for r in pool_records if r["pop"] == pn])
                    for k in ["S_struct", "legacy_table2_score", "m3_Z_align_min", "m4_Z_rot_joint_max", "m4_F_NL", "m4_r_bend_ratio", "m2_R_trap_max"]
                }
                for pn in sorted({r["pop"] for r in pool_records})
            },
        }
        print(
            f"  [d={d} Blind P5a] S_struct AUROC={p5a_auroc['S_struct']['auroc']:.4f} F1={f1_s_struct_p5a['macro_f1']:.4f} "
            f"(mixFN={mix_fn_s}/10) | legacy={p5a_auroc['legacy_table2_score']['auroc']:.4f} F1={f1_legacy_p5a['macro_f1']:.4f} "
            f"(mixFN={mix_fn_leg}/10) | best_HTSR={best_htsr_p5a:.4f} LOOCV={ht_loocv['auroc']:.4f} | "
            f"full160 S_struct={full_auroc['S_struct']['auroc']:.4f}"
        )

        # Part 2: Audit G8 — Multi-head 3L (d->d->d->3) AND Deep 4L scalar (d->d->d->d->1) single-interface Broken_Pi
        n_g8 = 12
        # Multi-head 3L on Family A (3 distinct Walsh-Hadamard constraints on shared U_0)
        mh_xtr, mh_ytr, mh_xte, mh_yte = [], [], [], []
        for s in range(n_g8):
            rg = np.random.default_rng(33000 + 100 * d + s)
            q_all = common.sample_haar_ortho_np(d, rg)
            u0 = q_all[:(4 if d == 16 else 8)]
            x_s = rg.standard_normal((10000, d)).astype(np.float64)
            q1, q2, q3, q4 = common.family_a_quad_primitives(x_s @ u0.T, d)
            y3 = np.stack([
                (q1 + q2 + q3 + q4) > 0.0,
                (q1 - q2 + q3 - q4) > 0.0,
                (q1 + q2 - q3 - q4) > 0.0,
            ], axis=1).astype(np.float32)
            mh_xtr.append(x_s[:8000].astype(np.float32)); mh_ytr.append(y3[:8000])
            mh_xte.append(x_s[8000:].astype(np.float32)); mh_yte.append(y3[8000:])
        mh_xt = torch.tensor(np.stack(mh_xtr), device=DEVICE)
        mh_yt = torch.tensor(np.stack(mh_ytr), device=DEVICE)
        mh_xe = torch.tensor(np.stack(mh_xte), device=DEVICE)
        mh_ye = torch.tensor(np.stack(mh_yte), device=DEVICE)
        ws_mh, _ = common.train_batched_mlp(mh_xt, mh_yt, [d, d, d, 3], steps=4500, lr=5e-3, wd=2e-2, batch_size=512, seed=33100 + d, device=DEVICE)
        mh_acc, _ = common.eval_batched_mlp_acc(ws_mh, None, mh_xe, mh_ye)

        # Deep 4L scalar on quad_xor_deg2
        torch.manual_seed(33200 + d)
        d4_xt = torch.randn(n_g8, 32000, d, device=DEVICE)
        d4_xe = torch.randn(n_g8, 4000, d, device=DEVICE)
        d4_yt = ((d4_xt[:, :, 0::2] * d4_xt[:, :, 1::2]).sum(dim=-1) > 0.0).float()
        d4_ye = ((d4_xe[:, :, 0::2] * d4_xe[:, :, 1::2]).sum(dim=-1) > 0.0).float()
        ws_d4, _ = common.train_batched_mlp(d4_xt, d4_yt, [d, d, d, d, 1], steps=5000, lr=4e-3, wd=2e-2, batch_size=512, seed=33300 + d, device=DEVICE)
        d4_acc, _ = common.eval_batched_mlp_acc(ws_d4, None, d4_xe, d4_ye)

        for tag, ws_b, acc_arr in [("multihead_3L", ws_mh, mh_acc), ("deep_4L_scalar", ws_d4, d4_acc)]:
            int_r, pi1_r = [], []
            for s in range(n_g8):
                wn, _ = common.mlp_tensors_to_np(ws_b, None, s)
                wp, _, _ = smr.apply_one_sided_permutation(wn, layer_idx=1, seed=33400 + s)
                di = smr.diagnose_mlp(wn, activation="relu", n_probes=4096, n_rot=24, seed=33500 + s, device=DEVICE)
                dp = smr.diagnose_mlp(wp, activation="relu", n_probes=4096, n_rot=24, seed=33500 + s, device=DEVICE)
                int_r.append(di); pi1_r.append(dp)
            a_min = common.exact_auroc_and_p([r["m3_Z_align_min"] for r in int_r], [r["m3_Z_align_min"] for r in pi1_r])
            a_max = common.exact_auroc_and_p([r["m3_Z_align_max"] for r in int_r], [r["m3_Z_align_max"] for r in pi1_r])
            a_ss = common.exact_auroc_and_p([r["S_struct"] for r in int_r], [r["S_struct"] for r in pi1_r])
            ss_drop = float(np.mean([r["S_struct"] for r in int_r]) - np.mean([r["S_struct"] for r in pi1_r]))
            g8_res[f"d{d}_{tag}"] = {
                "intact_test_acc": common.summarize_array(acc_arr.tolist()),
                "n_valid_interfaces": int(int_r[0]["m3_n_valid_interfaces"]),
                "auroc_Z_align_min": a_min,
                "auroc_Z_align_max": a_max,
                "auroc_S_struct": a_ss,
                "S_struct_intact_mean": float(np.mean([r["S_struct"] for r in int_r])),
                "S_struct_Pi1_mean": float(np.mean([r["S_struct"] for r in pi1_r])),
                "S_struct_drop": ss_drop,
                "Z_align_min_intact_mean": float(np.mean([r["m3_Z_align_min"] for r in int_r])),
                "Z_align_min_Pi1_mean": float(np.mean([r["m3_Z_align_min"] for r in pi1_r])),
                "Z_align_max_intact_mean": float(np.mean([r["m3_Z_align_max"] for r in int_r])),
                "Z_align_max_Pi1_mean": float(np.mean([r["m3_Z_align_max"] for r in pi1_r])),
            }
            print(
                f"  [G8 d={d} {tag}] acc={np.mean(acc_arr):.3f} | "
                f"Z_min AUROC={a_min['auroc']:.3f} ({g8_res[f'd{d}_{tag}']['Z_align_min_intact_mean']:.2f}->{g8_res[f'd{d}_{tag}']['Z_align_min_Pi1_mean']:.2f}) | "
                f"Z_max AUROC={a_max['auroc']:.3f} | S_struct drop={ss_drop:.3f}"
            )

    # Evaluate Criterion C3 strictly
    c3_pass = True
    c3_kill = False
    for d_key in ("d16", "d32"):
        br = blind_res[d_key]
        ss_a = br["p5a_aurocs"]["S_struct"]["auroc"]
        ss_f1 = br["s_struct_macro_f1_050_p5a"]["macro_f1"]
        mfn = br["mixed_deg23_fn_s_struct"]
        b_ht = br["best_single_htsr_p5a_auroc"]
        l_ht = br["htsr_loocv_p5a"]["auroc"]
        if ss_a < 0.97 or ss_f1 < 0.90 or mfn > 1 or (ss_a - b_ht) < 0.18 or (ss_a - l_ht) < 0.22:
            c3_pass = False
        if ss_a < 0.92 or mfn >= 3:
            c3_kill = True
    for gkey, gv in g8_res.items():
        if gv["auroc_Z_align_min"]["auroc"] < 0.95 or gv["S_struct_drop"] < 0.50:
            c3_pass = False
        if gv["auroc_Z_align_min"]["auroc"] < 0.85:
            c3_kill = True

    verdict = "REFUTED" if c3_kill else ("CORROBORATED" if c3_pass else "PARTIAL")
    print(f"[Exp 1C / C3] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {"criterion": "C3", "verdict": verdict, "elapsed_sec": time.time() - t0, "blind_pool": blind_res, "g8_single_interface": g8_res}


# ---------------------------------------------------------------------------
# Sub-Experiment 1D: Fully Grokked Z_p & Strict Above-Chance Speedup (C4)
# ---------------------------------------------------------------------------

def _train_batched_ce_mlp(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    dims: Sequence[int],
    steps: int,
    lr: float,
    wd: float,
    seed: int,
    betas: Tuple[float, float] = (0.9, 0.98),
) -> List[torch.Tensor]:
    b = x_tr.shape[0]
    torch.manual_seed(seed)
    ws = [
        (torch.randn(b, dims[l + 1], dims[l], device=DEVICE) * (math.sqrt(2.0 / dims[l]) if l < len(dims) - 2 else math.sqrt(1.0 / dims[l]))).requires_grad_(True)
        for l in range(len(dims) - 1)
    ]
    # Constant LR + betas=(0.9, 0.98) per standard modular-grokking recipe (avoid premature LR decay).
    opt = torch.optim.AdamW(ws, lr=lr, weight_decay=wd, betas=betas)
    for _ in range(steps):
        h = x_tr
        for l_idx in range(len(ws)):
            h = torch.bmm(h, ws[l_idx].transpose(1, 2))
            if l_idx < len(ws) - 1:
                h = F.relu(h)
        loss = F.cross_entropy(h.reshape(-1, dims[-1]), y_tr.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return [w.detach() for w in ws]


def _eval_ce_np_acc(ws: List[np.ndarray], x_np: np.ndarray, y_np: np.ndarray) -> float:
    h = np.asarray(x_np, dtype=np.float64)
    for l_idx in range(len(ws)):
        h = h @ ws[l_idx].T
        if l_idx < len(ws) - 1:
            h = np.maximum(0.0, h)
    return float(np.mean(np.argmax(h, axis=1) == y_np))


def _train_family_b_transfer_arm(
    init_trunk: List[np.ndarray],
    x_few: torch.Tensor,
    y_few: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    y_perp_te: torch.Tensor,
    readout_seed: int,
    steps: int = 600,
    lr: float = 5e-3,
    wd: float = 0.3,
    eval_every: int = 10,
) -> Dict[str, Any]:
    d = init_trunk[0].shape[0]
    w1 = torch.tensor(init_trunk[0], dtype=torch.float32, device=DEVICE, requires_grad=True)
    w2 = torch.tensor(init_trunk[1], dtype=torch.float32, device=DEVICE, requires_grad=True)
    torch.manual_seed(readout_seed)
    w3 = (torch.randn(1, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
    with torch.no_grad():
        w3.mul_(math.sqrt(2.0) / torch.linalg.norm(w3, ord="fro").clamp_min(1e-12))
    opt = torch.optim.AdamW([w1, w2, w3], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.2)
    curve: List[Tuple[int, float]] = []
    for st in range(1, steps + 1):
        out = (F.relu(F.relu(x_few @ w1.T) @ w2.T) @ w3.T).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(out, y_few)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if st == 1 or st % eval_every == 0 or st == steps:
            with torch.no_grad():
                to = (F.relu(F.relu(x_te @ w1.T) @ w2.T) @ w3.T).squeeze(-1)
                acc = float(((to > 0.0).float() == y_te).float().mean().item())
            curve.append((st, acc))
    final_acc = curve[-1][1]
    return {"final_acc": final_acc, "curve": curve}


def _steps_to_threshold(curve: List[Tuple[int, float]], tau: float, t_max: int) -> Tuple[bool, int]:
    for st, acc in curve:
        if acc >= tau:
            return True, st
    return False, t_max


def run_exp1d() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 1D / C4] Grokked Z_11/Z_13/Z_17 P4 closure & above-chance Family B speedup...")
    n_p4 = 12
    p4_results: Dict[str, Any] = {}

    # Part 1a: p-class modular addition grokking (Z11, Z13, Z17 at d=16/32 + Z17 d=64 ref)
    for p, d, sp, n_st in ((11, 16, 0.80, 7000), (13, 16, 0.80, 7000), (17, 32, 0.80, 7000), (17, 64, 0.70, 5000)):
        aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
        aa, bb = aa.ravel(), bb.ravel()
        y_all = ((aa + bb) % p).astype(np.int64)
        n_tr = int(sp * p * p)
        xt_l, yt_l, xe_l, ye_l = [], [], [], []
        for s in range(n_p4):
            e, _ = common.make_helmert_embedding(p, seed=41000 + 100 * p + s)
            xa = np.concatenate([e[aa], e[bb]], axis=1).astype(np.float32)
            perm = np.random.default_rng(42000 + 100 * p + s).permutation(p * p)
            xt_l.append(xa[perm[:n_tr]]); yt_l.append(y_all[perm[:n_tr]])
            xe_l.append(xa[perm[n_tr:]]); ye_l.append(y_all[perm[n_tr:]])
        xt = torch.tensor(np.stack(xt_l), device=DEVICE)
        yt = torch.tensor(np.stack(yt_l), device=DEVICE)
        xe = torch.tensor(np.stack(xe_l), device=DEVICE)
        ye = torch.tensor(np.stack(ye_l), device=DEVICE)
        d_in = 2 * (p - 1)
        ws_ce = _train_batched_ce_mlp(xt, yt, [d_in, d, d, p], steps=n_st, lr=1e-2, wd=1.0, seed=43000 + p + d)

        recs = {m: [] for m in ("intact", "G_full", "Pi_1", "Pi_2", "Q_1")}
        g_diffs = []
        for s in range(n_p4):
            wb = [w[s].cpu().to(torch.float64).numpy() for w in ws_ce]
            xev = xe[s].cpu().to(torch.float64).numpy()
            yev = ye[s].cpu().numpy()
            wg, _, _ = smr.apply_full_gauge_transform(wb, seed=43100 + s, scale_log10_range=6.0, gamma_log10_range=2.0)
            wp1, _, _ = smr.apply_one_sided_permutation(wb, layer_idx=1, seed=43200 + s)
            wp2, _, _ = smr.apply_one_sided_permutation(wb, layer_idx=2, seed=43300 + s)
            wq1, _, _ = smr.apply_paired_orthogonal_rotation(wb, layer_idx=1, seed=43400 + s)
            for m, wm in (("intact", wb), ("G_full", wg), ("Pi_1", wp1), ("Pi_2", wp2), ("Q_1", wq1)):
                dg = smr.diagnose_mlp(wm, activation="relu", n_probes=4096, n_rot=24, seed=43500 + s, probe_seed=88811, device=DEVICE)
                recs[m].append({"test_acc": _eval_ce_np_acc(wm, xev, yev), **dg})
            di, df = recs["intact"][-1], recs["G_full"][-1]
            g_diffs.append(max(
                abs(di["test_acc"] - df["test_acc"]),
                abs(di["m1_kappa2_mean"] - df["m1_kappa2_mean"]),
                abs(di["m3_Z_align_min"] - df["m3_Z_align_min"]),
                abs(di["m4_F_NL"] - df["m4_F_NL"]),
                abs(di["m4_E_bend"] - df["m4_E_bend"]),
            ))
        key = f"pclass_Z{p}_d{d}"
        aurocs = {}
        for m in ("Pi_1", "Pi_2", "Q_1"):
            aurocs[f"intact_vs_{m}"] = {
                f: common.exact_auroc_and_p([r.get(f) for r in recs["intact"]], [r.get(f) for r in recs[m]])
                for f in ("m3_Z_align_min", "m3_Z_align_max", "m4_Z_rot_joint_max", "m4_F_NL", "S_struct", "htsr_alpha_hill_mean")
            }
        p4_results[key] = {
            "mode": "p_class_ce", "p": p, "d": d,
            "intact_test_acc": common.summarize_array([r["test_acc"] for r in recs["intact"]]),
            "pi1_test_acc": common.summarize_array([r["test_acc"] for r in recs["Pi_1"]]),
            "pi2_test_acc": common.summarize_array([r["test_acc"] for r in recs["Pi_2"]]),
            "q1_test_acc": common.summarize_array([r["test_acc"] for r in recs["Q_1"]]),
            "gfull_max_diff": float(max(g_diffs)),
            "aurocs": aurocs,
        }
        print(
            f"  [{key}] acc={p4_results[key]['intact_test_acc']['mean']:.3f} g_diff={max(g_diffs):.1e} | "
            f"Pi1(Zmin={aurocs['intact_vs_Pi_1']['m3_Z_align_min']['auroc']:.3f}, S={aurocs['intact_vs_Pi_1']['S_struct']['auroc']:.3f}) "
            f"Pi2(Zmin={aurocs['intact_vs_Pi_2']['m3_Z_align_min']['auroc']:.3f}, S={aurocs['intact_vs_Pi_2']['S_struct']['auroc']:.3f}) "
            f"Q1(ZrotJ={aurocs['intact_vs_Q_1']['m4_Z_rot_joint_max']['auroc']:.3f}, S={aurocs['intact_vs_Q_1']['S_struct']['auroc']:.3f})"
        )

    # Part 1b: Converged 1-bit modular addition (Z13 d=16, Z17 d=32; 80% split, wd=1.5, 10000 steps)
    for p, d in ((13, 16), (17, 32)):
        aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
        aa, bb = aa.ravel(), bb.ravel()
        ta, tb = 2.0 * math.pi * aa / p, 2.0 * math.pi * bb / p
        y_all = ((np.cos(ta + tb) + np.sin(ta + tb)) > 0.0).astype(np.float32)
        n_tr = int(0.80 * p * p)
        xt_l, yt_l, xe_l, ye_l = [], [], [], []
        for s in range(n_p4):
            e, _ = common.make_helmert_embedding(p, seed=44000 + 100 * p + s)
            xa = np.concatenate([e[aa], e[bb]], axis=1).astype(np.float32)
            perm = np.random.default_rng(45000 + 100 * p + s).permutation(p * p)
            xt_l.append(xa[perm[:n_tr]]); yt_l.append(y_all[perm[:n_tr]])
            xe_l.append(xa[perm[n_tr:]]); ye_l.append(y_all[perm[n_tr:]])
        xt = torch.tensor(np.stack(xt_l), device=DEVICE)
        yt = torch.tensor(np.stack(yt_l), device=DEVICE)
        xe = torch.tensor(np.stack(xe_l), device=DEVICE)
        ye = torch.tensor(np.stack(ye_l), device=DEVICE)
        d_in = 2 * (p - 1)
        # Constant LR 5e-3, betas=(0.9, 0.98), wd=0.8, 8000 steps
        torch.manual_seed(46000 + p)
        w1 = (torch.randn(n_p4, d, d_in, device=DEVICE) * math.sqrt(2.0 / d_in)).requires_grad_(True)
        w2 = (torch.randn(n_p4, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
        w3 = (torch.randn(n_p4, 1, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
        opt = torch.optim.AdamW([w1, w2, w3], lr=5e-3, weight_decay=0.8, betas=(0.9, 0.98))
        for _ in range(8000):
            out = torch.bmm(F.relu(torch.bmm(F.relu(torch.bmm(xt, w1.transpose(1, 2))), w2.transpose(1, 2))), w3.transpose(1, 2)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(out, yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        ws_1b = [w1.detach(), w2.detach(), w3.detach()]

        recs = {m: [] for m in ("intact", "G_full", "Pi_1", "Pi_2", "Q_1")}
        g_diffs = []
        for s in range(n_p4):
            wb = [w[s].cpu().to(torch.float64).numpy() for w in ws_1b]
            xev = xe[s].cpu().to(torch.float64).numpy()
            yev = ye[s].cpu().to(torch.float64).numpy()
            wg, _, _ = smr.apply_full_gauge_transform(wb, seed=46100 + s, scale_log10_range=6.0, gamma_log10_range=2.0)
            wp1, _, _ = smr.apply_one_sided_permutation(wb, layer_idx=1, seed=46200 + s)
            wp2, _, _ = smr.apply_one_sided_permutation(wb, layer_idx=2, seed=46300 + s)
            wq1, _, _ = smr.apply_paired_orthogonal_rotation(wb, layer_idx=1, seed=46400 + s)
            for m, wm in (("intact", wb), ("G_full", wg), ("Pi_1", wp1), ("Pi_2", wp2), ("Q_1", wq1)):
                dg = smr.diagnose_mlp(wm, activation="relu", n_probes=8192, n_rot=32, seed=46500 + s, probe_seed=88812, device=DEVICE)
                recs[m].append({"test_acc": common.eval_single_mlp_np_acc(wm, None, xev, yev), **dg})
            di, df = recs["intact"][-1], recs["G_full"][-1]
            g_diffs.append(max(
                abs(di["test_acc"] - df["test_acc"]),
                abs(di["m1_kappa2_mean"] - df["m1_kappa2_mean"]),
                abs(di["m3_Z_align_min"] - df["m3_Z_align_min"]),
                abs(di["m4_F_NL"] - df["m4_F_NL"]),
                abs(di["m4_E_bend"] - df["m4_E_bend"]),
            ))
        key = f"bit1_Z{p}_d{d}"
        aurocs = {}
        for m in ("Pi_1", "Pi_2", "Q_1"):
            aurocs[f"intact_vs_{m}"] = {
                f: common.exact_auroc_and_p([r.get(f) for r in recs["intact"]], [r.get(f) for r in recs[m]])
                for f in ("m3_Z_align_min", "m4_Z_rot_joint_max", "m4_F_NL", "S_struct", "htsr_alpha_hill_mean")
            }
        p4_results[key] = {
            "mode": "1bit_bce", "p": p, "d": d,
            "intact_test_acc": common.summarize_array([r["test_acc"] for r in recs["intact"]]),
            "gfull_max_diff": float(max(g_diffs)),
            "aurocs": aurocs,
        }
        print(
            f"  [{key}] acc={p4_results[key]['intact_test_acc']['mean']:.3f} g_diff={max(g_diffs):.1e} | "
            f"Pi1(Zmin={aurocs['intact_vs_Pi_1']['m3_Z_align_min']['auroc']:.3f}) "
            f"Pi2(FNL={aurocs['intact_vs_Pi_2']['m4_F_NL']['auroc']:.3f}, S={aurocs['intact_vs_Pi_2']['S_struct']['auroc']:.3f}) "
            f"Q1(ZrotJ={aurocs['intact_vs_Q_1']['m4_Z_rot_joint_max']['auroc']:.3f}, S={aurocs['intact_vs_Q_1']['S_struct']['auroc']:.3f})"
        )

    # Part 2: Strict Above-Chance Family B Speedup (Z13 d=16, Z17 d=32, N=10 seeds)
    n_sp = 10
    speedup_results: Dict[str, Any] = {}
    taus = [0.55, 0.65, 0.75]
    t_max = 600
    for p, d in ((13, 16), (17, 32)):
        d_in = 2 * (p - 1)
        tn = common.kaiming_target_norms([d_in, d, d, 1])[:2]
        arm_accs: Dict[str, List[float]] = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only")}
        arm_perp: Dict[str, List[float]] = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only")}
        arm_ttau: Dict[str, Dict[str, List[int]]] = {a: {f"tau{int(t*100)}": [] for t in taus} for a in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only")}
        arm_cross: Dict[str, Dict[str, List[int]]] = {a: {f"tau{int(t*100)}": [] for t in taus} for a in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only")}
        src_accs = []
        jb_vals = []

        for s in range(n_sp):
            dat = common.make_family_b_seed(d, seed=47000 + 100 * p + s, p_override=p, src_frac=0.70, few_frac=0.40)
            jb_vals.append(dat["joint_bayes_B3"])
            x_inst = torch.tensor(dat["X_inst"], device=DEVICE).unsqueeze(0)
            y_src = torch.tensor(dat["Y_src_inst"], device=DEVICE).unsqueeze(0)
            x_src_te = torch.tensor(dat["X_te"], device=DEVICE).unsqueeze(0)
            y_src_te = torch.tensor(dat["Y_src_te"], device=DEVICE).unsqueeze(0)
            ws_pc, _ = common.train_batched_mlp(x_inst, y_src, [d_in, d, d, 3], steps=7000, lr=4e-3, wd=0.8, batch_size=dat["X_inst"].shape[0], seed=47100 + 100 * p + s, device=DEVICE)
            s_acc, _ = common.eval_batched_mlp_acc(ws_pc, None, x_src_te, y_src_te)
            src_accs.append(float(s_acc[0]))
            w_pc_np, _ = common.mlp_tensors_to_np(ws_pc, None, 0)

            # Low-WD (wd=0.02 vs source wd=0.8) random-label memorizer trunk
            torch.manual_seed(47200 + 100 * p + s)
            y_rand = torch.randint(0, 2, (1, dat["X_inst"].shape[0], 3), device=DEVICE).float()
            ws_mem, _ = common.train_batched_mlp(x_inst, y_rand, [d_in, d, d, 3], steps=4000, lr=4e-3, wd=0.02, batch_size=dat["X_inst"].shape[0], seed=47300 + 100 * p + s, device=DEVICE)
            w_mem_np, _ = common.mlp_tensors_to_np(ws_mem, None, 0)

            # Prepare exact norm-matched initial trunks
            rg = np.random.default_rng(47400 + 100 * p + s)
            t_scratch = common.match_layer_norms_np([
                rg.standard_normal((d, d_in)) * math.sqrt(2.0 / d_in),
                rg.standard_normal((d, d)) * math.sqrt(2.0 / d),
            ], tn)
            t_mem = common.match_layer_norms_np(w_mem_np[:2], tn)
            t_pc = common.match_layer_norms_np(w_pc_np[:2], tn)
            t_l1 = common.match_layer_norms_np([w_pc_np[0].copy(), rg.standard_normal((d, d)) * math.sqrt(2.0 / d)], tn)

            xf = torch.tensor(dat["X_few"], device=DEVICE)
            b3f = torch.tensor(dat["B3_few"], device=DEVICE)
            bpf = torch.tensor(dat["B3p_few"], device=DEVICE)
            xfte = torch.tensor(dat["X_few_te"], device=DEVICE)
            b3te = torch.tensor(dat["B3_te"], device=DEVICE)
            bpte = torch.tensor(dat["B3p_te"], device=DEVICE)
            r_seed = 47500 + 100 * p + s

            for a_name, trk in (("Scratch", t_scratch), ("Memorizer", t_mem), ("PurifyCore", t_pc), ("Layer1_Only", t_l1)):
                res_b3 = _train_family_b_transfer_arm(trk, xf, b3f, xfte, b3te, bpte, readout_seed=r_seed, steps=t_max)
                res_bp = _train_family_b_transfer_arm(trk, xf, bpf, xfte, bpte, b3te, readout_seed=r_seed, steps=t_max)
                arm_accs[a_name].append(res_b3["final_acc"])
                arm_perp[a_name].append(res_bp["final_acc"])
                for tau in taus:
                    tk = f"tau{int(tau * 100)}"
                    ok, st = _steps_to_threshold(res_b3["curve"], tau, t_max)
                    arm_cross[a_name][tk].append(1 if ok else 0)
                    arm_ttau[a_name][tk].append(st)

        cell_sp = {
            "p": p, "d": d,
            "joint_bayes_max": float(max(jb_vals)),
            "source_test_acc": common.summarize_array(src_accs),
            "arms": {},
        }
        for a_name in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only"):
            tau_stats = {}
            for tau in taus:
                tk = f"tau{int(tau * 100)}"
                med_s = float(np.median(arm_ttau["Scratch"][tk]))
                med_a = float(np.median(arm_ttau[a_name][tk]))
                tau_stats[tk] = {
                    "crossing_rate": float(np.mean(arm_cross[a_name][tk])),
                    "median_steps": med_a,
                    "speedup_vs_scratch": float(med_s / max(med_a, 1.0)),
                }
            cell_sp["arms"][a_name] = {
                "B3_final_acc": common.summarize_array(arm_accs[a_name]),
                "B3_perp_final_acc": common.summarize_array(arm_perp[a_name]),
                "delta_spec": float(np.mean(np.array(arm_accs[a_name]) - np.array(arm_perp[a_name]))),
                "acc_vs_scratch": common.paired_test(arm_accs[a_name], arm_accs["Scratch"]),
                "thresholds": tau_stats,
            }
        speedup_results[f"Z{p}_d{d}"] = cell_sp
        print(
            f"  [Speedup Z{p}_d{d}] src={np.mean(src_accs):.3f} jb={max(jb_vals):.3f} | "
            f"Scr={np.mean(arm_accs['Scratch']):.3f} Mem={np.mean(arm_accs['Memorizer']):.3f} "
            f"PC={np.mean(arm_accs['PurifyCore']):.3f} L1={np.mean(arm_accs['Layer1_Only']):.3f}"
        )
        for tau in taus:
            tk = f"tau{int(tau * 100)}"
            print(
                f"    {tk}: Scr(c={cell_sp['arms']['Scratch']['thresholds'][tk]['crossing_rate']:.2f}, T={cell_sp['arms']['Scratch']['thresholds'][tk]['median_steps']:.0f}) | "
                f"PC(c={cell_sp['arms']['PurifyCore']['thresholds'][tk]['crossing_rate']:.2f}, T={cell_sp['arms']['PurifyCore']['thresholds'][tk]['median_steps']:.0f}, S={cell_sp['arms']['PurifyCore']['thresholds'][tk]['speedup_vs_scratch']:.2f}x) | "
                f"L1(c={cell_sp['arms']['Layer1_Only']['thresholds'][tk]['crossing_rate']:.2f}, T={cell_sp['arms']['Layer1_Only']['thresholds'][tk]['median_steps']:.0f}, S={cell_sp['arms']['Layer1_Only']['thresholds'][tk]['speedup_vs_scratch']:.2f}x)"
            )

    # Evaluate Criterion C4 strictly
    pclass_ok = all(
        p4_results[k]["intact_test_acc"]["mean"] > 0.90
        and p4_results[k]["gfull_max_diff"] < 1e-12
        and p4_results[k]["aurocs"]["intact_vs_Pi_1"]["m3_Z_align_min"]["auroc"] >= 0.92
        and p4_results[k]["aurocs"]["intact_vs_Pi_2"]["m3_Z_align_min"]["auroc"] >= 0.92
        and max(
            p4_results[k]["aurocs"]["intact_vs_Q_1"]["m4_Z_rot_joint_max"]["auroc"],
            p4_results[k]["aurocs"]["intact_vs_Q_1"]["S_struct"]["auroc"],
        ) >= 0.92
        for k in p4_results if k.startswith("pclass_")
    )
    bit1_ok = p4_results["bit1_Z17_d32"]["intact_test_acc"]["mean"] >= 0.80 and all(
        max(
            p4_results["bit1_Z17_d32"]["aurocs"][f"intact_vs_{m}"][f]["auroc"]
            for f in ("m3_Z_align_min", "m4_Z_rot_joint_max", "m4_F_NL", "S_struct")
        ) >= 0.92
        for m in ("Pi_1", "Pi_2", "Q_1")
    )
    sp_ok = True
    sp_kill = False
    for sk, sv in speedup_results.items():
        mem_gap = abs(sv["arms"]["Memorizer"]["acc_vs_scratch"]["diff_mean"])
        best_tau_ok = False
        best_any_gain = False
        for tk in ("tau55", "tau65"):
            sc_c = sv["arms"]["Scratch"]["thresholds"][tk]["crossing_rate"]
            for a_n in ("PurifyCore", "Layer1_Only"):
                ac = sv["arms"][a_n]["thresholds"][tk]["crossing_rate"]
                sp = sv["arms"][a_n]["thresholds"][tk]["speedup_vs_scratch"]
                if (ac >= 0.80 and sp >= 2.5) or (tk == "tau65" and ac >= 0.80 and sc_c <= 0.20):
                    best_tau_ok = True
                if sp >= 1.5 or (ac - sc_c) >= 0.30:
                    best_any_gain = True
        if not best_tau_ok or mem_gap >= 0.03:
            sp_ok = False
        if not best_any_gain:
            sp_kill = True

    p4_kill = any(
        v["intact_test_acc"]["mean"] > 0.85 and any(
            max(v["aurocs"][f"intact_vs_{m}"][f]["auroc"] for f in v["aurocs"][f"intact_vs_{m}"]) < 0.85
            for m in ("Pi_1", "Pi_2", "Q_1")
        )
        for v in p4_results.values()
    )
    verdict = "REFUTED" if (p4_kill or sp_kill) else ("CORROBORATED" if (pclass_ok and bit1_ok and sp_ok) else "PARTIAL")
    print(f"[Exp 1D / C4] pclass_ok={pclass_ok} bit1_ok={bit1_ok} sp_ok={sp_ok} -> {verdict} ({time.time() - t0:.1f}s)")
    return {
        "criterion": "C4",
        "verdict": verdict,
        "pclass_ok": pclass_ok,
        "bit1_ok": bit1_ok,
        "speedup_ok": sp_ok,
        "elapsed_sec": time.time() - t0,
        "p4_grokked_closure": p4_results,
        "family_b_above_chance_speedup": speedup_results,
    }


def main() -> None:
    t_all = time.time()
    print(f"=== Experiment 1 (C1-C4) on {torch.cuda.get_device_name(0)} ===")
    out = {
        "experiment": "exp1_loophole_closures",
        "device": torch.cuda.get_device_name(0),
        "small_matrix_rmt_version": smr.__version__,
        "exp1a_C1": run_exp1a(),
        "exp1b_C2": run_exp1b(),
        "exp1c_C3": run_exp1c(),
        "exp1d_C4": run_exp1d(),
    }
    out["total_elapsed_sec"] = time.time() - t_all
    common.save_json_strict(OUT_PATH, out)
    print(f"\nSaved {OUT_PATH} ({out['total_elapsed_sec']:.1f}s total).")
    print("Verdicts:", {k: out[k]["verdict"] for k in ("exp1a_C1", "exp1b_C2", "exp1c_C3", "exp1d_C4")})


if __name__ == "__main__":
    main()
