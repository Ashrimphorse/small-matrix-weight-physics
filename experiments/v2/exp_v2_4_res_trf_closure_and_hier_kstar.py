"""Suite 4 (v0.2.0-rev): Residual/Transformer Closure (V4), Hierarchical k*=2 (V9), and Loose-Ends (V10).

Audit-hardened revision:
  - V4: Separates PURE within-FFN D_ell (P_ell=I, Q_res=I, c=1.0) from hidden permutation
        P_ell in Transformer gauge checks (verifies pure_ffn_D_max_diff < 1e-12 on
        S_struct_trf, cs_p_rot, m4_Z_rot_joint_*, l*_ffn_Z_rot_joint, m4_E_bend, m4_F_NL,
        m4_dirichlet_wh!); logs c=1.0 attn_vo_E/s4 diffs AND global c=2.7 m4_E_bend diff
        directly into JSON; single pre-declared primary metric per surgical break +
        Holm-Bonferroni secondary + paired Wilcoxon p_paired.
  - V9: Keeps exact |s_{2j}| - |s_{2j+1}| quadratic task; computes and logs 500,000-draw
        Monte Carlo joint_bayes_500k (~0.5312) directly into JSON; exposes BOTH FR
        (Frozen-Core) and FT (Fine-Tuning, k_emp_FT) prominently in summary fields!
  - V10: Verifies new safe CLI (weights_only=True + --config, friendly error without
         --config, --n-rot 0 fail-closed on ResMLP, --fast anchored wrapper on CharGPT).

Outputs: results/v2/exp_v2_4_closure_hier.json
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXP_DIR.parent
RESULTS_V2 = REPO_ROOT / "results" / "v2"
RESULTS_V2.mkdir(parents=True, exist_ok=True)
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import common  # noqa: E402
import exp2_cross_architecture as exp2  # noqa: E402
import small_matrix_rmt as smr  # noqa: E402

DEVICE = common.get_device()
OUT_PATH = RESULTS_V2 / "exp_v2_4_closure_hier.json"
N_SEEDS = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _attach_holm_secondary(
    metric_dict: Dict[str, Dict[str, Any]],
    primary_key: str,
    p_field: str = "mwu_p",
) -> Dict[str, Dict[str, Any]]:
    sec_p = {k: v.get(p_field) for k, v in metric_dict.items() if k != primary_key}
    adj = common.holm_bonferroni(sec_p)
    for k, v in metric_dict.items():
        v["role"] = "primary" if k == primary_key else "secondary"
        v["holm_p_secondary"] = None if k == primary_key else adj[k]
    return metric_dict


def _make_surg_bundle(
    intact_dgs: List[Dict[str, Any]],
    broken_dgs: List[Dict[str, Any]],
    metric_keys: Sequence[str],
    primary_key: str,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for m in metric_keys:
        iv = [r[m] for r in intact_dgs]
        bv = [r[m] for r in broken_dgs]
        au = common.auroc_stats(iv, bv, expected_direction=+1)
        pw = common.paired_wilcoxon_stats(iv, bv, direction=+1)
        au["p_paired"] = pw["p_paired"]
        au["p_paired_one_sided"] = pw["p_paired_one_sided"]
        au["win_frac_paired"] = pw["win_frac"]
        au["diff_mean_paired"] = pw["diff_mean"]
        au["diff_median_paired"] = pw["diff_median"]
        out[m] = au
    return _attach_holm_secondary(out, primary_key, p_field="p_paired")


# ---------------------------------------------------------------------------
# True 2-Layer Hierarchical Concept Generator (|s_{2j}| - |s_{2j+1}| quadratics)
# ---------------------------------------------------------------------------

def _hier_k2_eval_tasks(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact implemented hierarchical concept formula: u_j = |s_{2j}| - |s_{2j+1}|."""
    u_feat = np.stack([np.abs(s[:, 2 * j]) - np.abs(s[:, 2 * j + 1]) for j in range(4)], axis=1)
    q1 = u_feat[:, 0] * u_feat[:, 1]
    q2 = u_feat[:, 2] * u_feat[:, 3]
    q3 = 0.5 * (u_feat[:, 0] ** 2 - u_feat[:, 1] ** 2)
    q4 = 0.5 * (u_feat[:, 2] ** 2 - u_feat[:, 3] ** 2)
    b1 = ((q1 + q2 + q3 + q4) > 0.0).astype(np.float32)
    b2 = ((q1 - q2 + q3 - q4) > 0.0).astype(np.float32)
    b3 = ((q1 - q2 - q3 + q4) > 0.0).astype(np.float32)
    return b1, b2, b3


def compute_hier_joint_bayes_500k(seed: int = 90500, n_draws: int = 500_000) -> Dict[str, Any]:
    """Compute exact 500,000-draw Monte Carlo theoretical Joint Bayes for |s_{2j}| - |s_{2j+1}|."""
    rng = np.random.default_rng(int(seed))
    s = rng.standard_normal((int(n_draws), 8))
    b1, b2, b3 = _hier_k2_eval_tasks(s)
    jb = common.empirical_joint_bayes([b1, b2], b3)
    se = float(math.sqrt(jb * (1.0 - jb) / float(n_draws)))
    cond_probs = {}
    for c1 in (0, 1):
        for c2 in (0, 1):
            mask = (b1 == c1) & (b2 == c2)
            cond_probs[f"P(B3=1|{c1},{c2})"] = float(np.mean(b3[mask]))
    return {
        "formula": "u_j = |s_{2j}| - |s_{2j+1}|, q1=u0*u1, q2=u2*u3, q3=0.5*(u0^2-u1^2), q4=0.5*(u2^2-u3^2)",
        "n_draws": int(n_draws),
        "seed": int(seed),
        "joint_bayes_500k": float(jb),
        "mc_se": se,
        "conditional_probs": cond_probs,
    }


def make_hierarchical_k2_seed(
    d: int = 32,
    seed: int = 0,
    n_inst: int = 16000,
    n_few: int = 400,
    n_te: int = 4000,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    q_all = common.sample_haar_ortho_np(d, rng)
    u0 = q_all[:8]
    up = q_all[8:16]
    n_tot = n_inst + n_few + n_te
    x = rng.standard_normal((n_tot, d)).astype(np.float64)

    b1, b2, b3 = _hier_k2_eval_tasks(x @ u0.T)
    _, b2p, b3p = _hier_k2_eval_tasks(x @ up.T)
    jb = common.empirical_joint_bayes([b1, b2], b3)
    jb_p = common.empirical_joint_bayes([b1, b2], b3p)
    assert jb <= 0.55 and jb_p <= 0.55, f"Hierarchical JB leakage: {jb:.4f}, {jb_p:.4f}"

    x32 = x.astype(np.float32)
    return {
        "d_in": d,
        "joint_bayes_B3": jb,
        "joint_bayes_B3_perp": jb_p,
        "X_inst": x32[:n_inst],
        "Y_src_inst": np.stack([b1[:n_inst], b2[:n_inst]], axis=1),
        "B1_inst": b1[:n_inst],
        "B2_inst": b2[:n_inst],
        "B2p_inst": b2p[:n_inst],
        "X_few": x32[n_inst:n_inst + n_few],
        "B3_few": b3[n_inst:n_inst + n_few],
        "B3p_few": b3p[n_inst:n_inst + n_few],
        "X_te": x32[n_inst + n_few:],
        "Y_src_te": np.stack([b1[n_inst + n_few:], b2[n_inst + n_few:]], axis=1),
        "B3_te": b3[n_inst + n_few:],
        "B3p_te": b3p[n_inst + n_few:],
    }


def _loso_unbiased_peak(mat: np.ndarray, baseline_k: int) -> Dict[str, Any]:
    n, _ = mat.shape
    diffs = []
    chosen_ks = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        k_hat = int(np.argmax(mat[mask].mean(axis=0)))
        chosen_ks.append(k_hat)
        diffs.append(float(mat[i, k_hat] - mat[i, baseline_k]))
    t_stat = common.paired_test(diffs, [0.0] * n)
    return {
        "baseline_k": int(baseline_k),
        "chosen_ks": chosen_ks,
        "chosen_k_mode": int(max(set(chosen_ks), key=chosen_ks.count)),
        "diff_mean": t_stat["diff_mean"],
        "diff_median": t_stat["diff_median"],
        "wilcoxon_p": t_stat["wilcoxon_p"],
    }


def _stratified_perm_test_kstar(
    preds_same: Sequence[int],
    preds_ortho: Sequence[int],
    preds_mem: Sequence[int],
    n_draws: int = 10000,
    seed: int = 202610,
) -> Dict[str, Any]:
    y = np.array([1] * len(preds_same) + [0] * (len(preds_ortho) + len(preds_mem)), dtype=np.int64)
    s = np.array(list(preds_same) + list(preds_ortho) + list(preds_mem), dtype=np.float64)
    obs = float(s[y == 1].mean() - s[y == 0].mean())
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_draws):
        yp = rng.permutation(y)
        stat = float(s[yp == 1].mean() - s[yp == 0].mean())
        if stat >= obs - 1e-12:
            ge += 1
    return {
        "n_draws": int(n_draws),
        "obs_mean_diff_same_minus_ctrl": obs,
        "perm_p_one_sided": float((ge + 1) / (n_draws + 1)),
    }


# ---------------------------------------------------------------------------
# V4: Residual & Transformer Closure Verification (N = 10 seeds)
# ---------------------------------------------------------------------------

def _v4_resmlp_closure() -> Dict[str, Any]:
    print("\n[V4-A] 4-Block Pre-RMSNorm ResMLP Closure (d=32, N=10)...")
    d, n_blocks = 32, 4
    torch.manual_seed(71000)
    x_tr = torch.randn(N_SEEDS, 32000, d, device=DEVICE)
    x_te = torch.randn(N_SEEDS, 4000, d, device=DEVICE)
    y_tr = ((x_tr[:, :, 0::2] * x_tr[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    y_te = ((x_te[:, :, 0::2] * x_te[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    pack = exp2.train_batched_resmlp(x_tr, y_tr, d, d, d, 1, n_blocks=n_blocks, activation="relu", steps=4000, lr=4e-3, wd=2e-2, seed=71100)

    torch.manual_seed(71200)
    xm = torch.randn(N_SEEDS, 800, d, device=DEVICE)
    ym = torch.randint(0, 2, (N_SEEDS, 800), device=DEVICE).float()
    pack_mem = exp2.train_batched_resmlp(xm, ym, d, d, d, 1, n_blocks=n_blocks, activation="relu", steps=4500, lr=4e-3, wd=2e-2, batch_size=800, seed=71300)

    g_diffs_exact: Dict[str, List[float]] = {"P_res": [], "Q_res": [], "within_blk_PD": [], "within_blk_pure_D": [], "global_c": []}
    g_diffs_mc_nrot: Dict[str, List[float]] = {"P_res": [], "Q_res": [], "within_blk_PD": [], "global_c": []}
    int_dgs, mem_dgs, rand_dgs, lin_dgs, blkq_dgs, resperm_dgs = [], [], [], [], [], []
    int_accs, mem_tr_accs = [], []
    fail_closed_ok = True

    def _collect_exact_keys(da: Dict[str, Any], db: Dict[str, Any]) -> float:
        keys = (
            "m4_dirichlet_wh", "m4_E_bend", "res_rho_sum", "res_stream_energy_ratio",
            "res_jac_stream_amp", "m3_dag_Z_comp_rms", "m2_R_trap_orth", "m4_F_NL",
            "res_blk_gain_mean", "cs_p_align", "cs_p_fold", "cs_p_rank", "cs_p_trap",
        )
        return float(max(abs(da[k] - db[k]) for k in keys if da.get(k) is not None and db.get(k) is not None))

    def _collect_mc_keys(da: Dict[str, Any], db: Dict[str, Any]) -> float:
        keys = ("S_struct_res", "m4_Z_rot_joint_max", "m4_Z_rot_joint_min", "cs_p_rot")
        return float(max(abs(da[k] - db[k]) for k in keys if da.get(k) is not None and db.get(k) is not None))

    for s in range(N_SEEDS):
        mod = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        mod_mem = exp2.batched_resmlp_to_module(pack_mem, s, eps=1e-12, dtype=torch.float64)
        raw = mod.extract_weight_blocks()
        int_accs.append(exp2.eval_resmlp_acc(mod, x_te[s], y_te[s]))
        mem_tr_accs.append(exp2.eval_resmlp_acc(mod_mem, xm[s], ym[s]))

        di = smr.diagnose_resmlp(mod, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE)
        dm = smr.diagnose_resmlp(mod_mem, n_probes=512, n_rot=12, seed=71500 + s, device=DEVICE)
        int_dgs.append(di)
        mem_dgs.append(dm)

        if s == 0:
            dfc1 = smr.diagnose_resmlp(mod, n_probes=128, compute_m4=False, device=DEVICE)
            dfc2 = smr.diagnose_resmlp(mod, n_probes=128, compute_m4=True, n_rot=0, device=DEVICE)
            if dfc1["S_struct_res"] is not None or dfc2["S_struct_res"] is not None:
                fail_closed_ok = False
            if di["S_struct_res"] is None or di["S_struct_status"] != "complete":
                fail_closed_ok = False

        rng = np.random.default_rng(71600 + s)
        raw_p, _ = smr.apply_residual_block_permutation(raw, block_idx=None, seed=71600 + s)
        mp = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        mp.load_weight_blocks(raw_p)
        dp_r = smr.diagnose_resmlp(mp, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE)
        g_diffs_exact["P_res"].append(_collect_exact_keys(di, dp_r))
        g_diffs_mc_nrot["P_res"].append(_collect_mc_keys(di, dp_r))

        q_res = common.sample_haar_ortho_np(d, rng)
        raw_q = common.apply_global_ortho_resmlp(raw, q_res)
        mq = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        mq.load_weight_blocks(raw_q)
        dq_r = smr.diagnose_resmlp(mq, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE)
        g_diffs_exact["Q_res"].append(_collect_exact_keys(di, dq_r))
        g_diffs_mc_nrot["Q_res"].append(_collect_mc_keys(di, dq_r))

        # Pure within-block D (P_h = I) — exact even on S_struct_res / Z_rot!
        raw_d = copy.deepcopy(raw)
        for bi in range(n_blocks):
            dh = np.power(10.0, rng.uniform(-1.5, 1.5, size=d))
            raw_d["blocks"][bi]["W1"] = dh[:, None] * raw_d["blocks"][bi]["W1"]
            raw_d["blocks"][bi]["W2"] = raw_d["blocks"][bi]["W2"] / dh[None, :]
        md = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        md.load_weight_blocks(raw_d)
        dd_r = smr.diagnose_resmlp(md, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE)
        g_diffs_exact["within_blk_pure_D"].append(max(_collect_exact_keys(di, dd_r), _collect_mc_keys(di, dd_r)))

        raw_pd = copy.deepcopy(raw)
        for bi in range(n_blocks):
            ph = rng.permutation(d)
            dh = np.power(10.0, rng.uniform(-1.5, 1.5, size=d))
            raw_pd["blocks"][bi]["W1"] = (dh[:, None] * raw_pd["blocks"][bi]["W1"])[ph, :]
            raw_pd["blocks"][bi]["W2"] = (raw_pd["blocks"][bi]["W2"] / dh[None, :])[:, ph]
        mpd = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        mpd.load_weight_blocks(raw_pd)
        dpd_r = smr.diagnose_resmlp(mpd, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE)
        g_diffs_exact["within_blk_PD"].append(_collect_exact_keys(di, dpd_r))
        g_diffs_mc_nrot["within_blk_PD"].append(_collect_mc_keys(di, dpd_r))

        raw_c = copy.deepcopy(raw)
        c_val = 3.7
        raw_c["W_in"] = c_val * raw_c["W_in"]
        for bi in range(n_blocks):
            raw_c["blocks"][bi]["W2"] = c_val * raw_c["blocks"][bi]["W2"]
        mc = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        mc.load_weight_blocks(raw_c)
        dc_r = smr.diagnose_resmlp(mc, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE)
        g_diffs_exact["global_c"].append(_collect_exact_keys(di, dc_r))
        g_diffs_mc_nrot["global_c"].append(_collect_mc_keys(di, dc_r))

        torch.manual_seed(71800 + s)
        m_rand = smr.SmallResMLP(d, d, 1, n_blocks=n_blocks, d_hidden=d, activation="relu", bias=False, eps=1e-12, norm_affine=False, use_final_norm=True).to(DEVICE, dtype=torch.float64)
        rand_dgs.append(smr.diagnose_resmlp(m_rand, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE))

        m_lin = smr.SmallResMLP(d, d, 1, n_blocks=n_blocks, d_hidden=d, activation="leaky_relu", negative_slope=1.0, bias=False, eps=1e-12, norm_affine=False, use_final_norm=True).to(DEVICE, dtype=torch.float64)
        m_lin.load_weight_blocks(raw)
        lin_dgs.append(smr.diagnose_resmlp(m_lin, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE))

        raw_bq = copy.deepcopy(raw)
        for bi in range(n_blocks):
            qh = common.sample_haar_ortho_np(d, rng)
            raw_bq["blocks"][bi]["W1"] = qh @ raw_bq["blocks"][bi]["W1"]
            raw_bq["blocks"][bi]["W2"] = raw_bq["blocks"][bi]["W2"] @ qh.T
        m_bq = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        m_bq.load_weight_blocks(raw_bq)
        blkq_dgs.append(smr.diagnose_resmlp(m_bq, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE))

        raw_rp = copy.deepcopy(raw)
        for bi in range(n_blocks):
            pr = rng.permutation(d)
            raw_rp["blocks"][bi]["W1"] = raw_rp["blocks"][bi]["W1"][:, pr]
        m_rp = exp2.batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        m_rp.load_weight_blocks(raw_rp)
        resperm_dgs.append(smr.diagnose_resmlp(m_rp, n_probes=512, n_rot=12, seed=71400 + s, device=DEVICE))

    mem_sep = _attach_holm_secondary(
        {
            "m4_dirichlet_wh": common.auroc_stats([r["m4_dirichlet_wh"] for r in int_dgs], [r["m4_dirichlet_wh"] for r in mem_dgs], expected_direction=-1),
            "res_rho_sum": common.auroc_stats([r["res_rho_sum"] for r in int_dgs], [r["res_rho_sum"] for r in mem_dgs], expected_direction=-1),
            "res_stream_energy_ratio": common.auroc_stats([r["res_stream_energy_ratio"] for r in int_dgs], [r["res_stream_energy_ratio"] for r in mem_dgs], expected_direction=-1),
            "res_jac_stream_amp": common.auroc_stats([r["res_jac_stream_amp"] for r in int_dgs], [r["res_jac_stream_amp"] for r in mem_dgs], expected_direction=-1),
            "legacy_m3_res_Z_comp_max_dir_plus1": common.auroc_stats([r["m3_res_Z_comp_max"] for r in int_dgs], [r["m3_res_Z_comp_max"] for r in mem_dgs], expected_direction=+1),
        },
        primary_key="m4_dirichlet_wh",
    )
    surg = {
        "BlkQ": _make_surg_bundle(int_dgs, blkq_dgs, ("m4_Z_rot_joint_min", "S_struct_res"), primary_key="m4_Z_rot_joint_min"),
        "ResPerm": _make_surg_bundle(int_dgs, resperm_dgs, ("S_struct_res", "m3_res_Z_align_min"), primary_key="S_struct_res"),
    }

    int_s = [r["S_struct_res"] for r in int_dgs]
    neg_pool = [r["S_struct_res"] for r in (rand_dgs + lin_dgs + blkq_dgs + resperm_dgs)]
    pool_auroc = common.auroc_stats(int_s, neg_pool, expected_direction=+1)
    pair_aurocs = {
        "vs_rand": common.auroc_stats(int_s, [r["S_struct_res"] for r in rand_dgs], expected_direction=+1),
        "vs_linear": common.auroc_stats(int_s, [r["S_struct_res"] for r in lin_dgs], expected_direction=+1),
        "vs_broken_blkQ": common.auroc_stats(int_s, [r["S_struct_res"] for r in blkq_dgs], expected_direction=+1),
        "vs_broken_resPerm": common.auroc_stats(int_s, [r["S_struct_res"] for r in resperm_dgs], expected_direction=+1),
    }
    max_g = {k: float(max(v)) for k, v in g_diffs_exact.items()}
    max_g_mc = {k: float(max(v)) for k, v in g_diffs_mc_nrot.items()}
    print(
        f"  [ResMLP] acc={np.mean(int_accs):.3f} mem_tr={np.mean(mem_tr_accs):.3f} fail_closed={fail_closed_ok} "
        f"| g_exact={max(max_g.values()):.2e} pure_D={max_g['within_blk_pure_D']:.2e} | S_struct 5-pop AUROC={pool_auroc['auroc_signed']:.4f}"
    )
    return {
        "fail_closed_verified": fail_closed_ok,
        "intact_test_acc": common.summarize_array(int_accs),
        "mem_train_acc": common.summarize_array(mem_tr_accs),
        "gauge_max_diffs": max_g,
        "gauge_mc_nrot_diffs": max_g_mc,
        "S_struct_5pop_means": {
            "Intact": float(np.mean(int_s)),
            "Rand": float(np.mean([r["S_struct_res"] for r in rand_dgs])),
            "Linear": float(np.mean([r["S_struct_res"] for r in lin_dgs])),
            "Broken_BlkQ": float(np.mean([r["S_struct_res"] for r in blkq_dgs])),
            "Broken_ResPerm_All": float(np.mean([r["S_struct_res"] for r in resperm_dgs])),
        },
        "S_struct_5pop_pool_auroc": pool_auroc,
        "S_struct_pairwise_aurocs": pair_aurocs,
        "mem_separation": mem_sep,
        "surgical_detection": surg,
        "means_gen_vs_mem": {
            k: {
                "gen": float(np.mean([r[k] for r in int_dgs])),
                "mem": float(np.mean([r[k] for r in mem_dgs])),
            }
            for k in ("m4_dirichlet_wh", "res_rho_sum", "res_stream_energy_ratio", "res_jac_stream_amp")
        },
    }


def _v4_transformer_closure(task: str) -> Dict[str, Any]:
    print(f"\n[V4-B] 2L Transformer Closure: {task} (d=32, H=2, d_h=16, N=10)...")
    is_t1 = (task == "T1_Z17")
    p, seq_len, d_in_cont, n_src_out = 17, (2 if is_t1 else 4), (None if is_t1 else 16), (3 if is_t1 else 2)

    x_inst_l, y_inst_l, x_te_l, y_te_l = [], [], [], []
    for s in range(N_SEEDS):
        if is_t1:
            dat = common.make_family_b_seed(32, seed=81000 + s, p_override=p, src_frac=0.75, few_frac=0.35)
            x_inst_l.append(dat["tokens_inst"])
            y_inst_l.append(dat["Y_src_inst"])
            x_te_l.append(dat["tokens_te"])
            y_te_l.append(dat["Y_src_te"])
        else:
            dat = common.make_task_t2_sequence_seed(seed=82000 + s, seq_len=4, d_in=16, r_sub=4, n_inst=8000, n_few=400, n_te=3000)
            x_inst_l.append(dat["X_inst"])
            y_inst_l.append(dat["Y_src_inst"])
            x_te_l.append(dat["X_te"])
            y_te_l.append(dat["Y_src_te"])

    if is_t1:
        x_inst = torch.tensor(np.stack(x_inst_l), dtype=torch.long, device=DEVICE)
        x_te = torch.tensor(np.stack(x_te_l), dtype=torch.long, device=DEVICE)
        bs_src, steps_src, wd_src = int(x_inst.shape[1]), 6000, 0.35
    else:
        x_inst = torch.tensor(np.stack(x_inst_l), dtype=torch.float32, device=DEVICE)
        x_te = torch.tensor(np.stack(x_te_l), dtype=torch.float32, device=DEVICE)
        bs_src, steps_src, wd_src = 512, 4500, 0.02
    y_inst = torch.tensor(np.stack(y_inst_l), dtype=torch.float32, device=DEVICE)
    y_te = torch.tensor(np.stack(y_te_l), dtype=torch.float32, device=DEVICE)

    gen_pack = exp2.train_batched_transformer(
        x_inst, y_inst, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=n_src_out,
        seq_len=seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont,
        steps=steps_src, lr=4e-3, wd=wd_src, batch_size=bs_src, seed=83000 + (0 if is_t1 else 100),
    )

    torch.manual_seed(84000 + (0 if is_t1 else 100))
    if is_t1:
        mem_x = x_inst
        mem_y = torch.randint(0, 2, (N_SEEDS, x_inst.shape[1], n_src_out), device=DEVICE).float()
        mem_steps, mem_bs, mem_wd = 4500, int(x_inst.shape[1]), 0.02
    else:
        mem_x = x_inst[:, :800, :]
        mem_y = torch.randint(0, 2, (N_SEEDS, 800, n_src_out), device=DEVICE).float()
        mem_steps, mem_bs, mem_wd = 4000, 800, 0.02
    mem_pack = exp2.train_batched_transformer(
        mem_x, mem_y, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=n_src_out,
        seq_len=seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont,
        steps=mem_steps, lr=4e-3, wd=mem_wd, batch_size=mem_bs, seed=84100 + (0 if is_t1 else 100),
    )

    pure_d_keys = (
        "S_struct_trf", "cs_p_rot", "m4_Z_rot_joint_max", "m4_Z_rot_joint_min",
        "l1_ffn_Z_rot_joint", "l2_ffn_Z_rot_joint", "m4_E_bend", "m4_F_NL", "m4_dirichlet_wh",
    )
    pure_d_diffs: Dict[str, List[float]] = {k: [] for k in pure_d_keys}
    g_c1_vo_e, g_c1_vo_s4, g_c27_ebend = [], [], []
    int_dgs, mem_dgs, rand_dgs = [], [], []
    brk: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ("HeadQK", "HeadVO", "FFN_Pi", "FFN_Q", "ResAttnFFN")}
    int_accs, mem_tr_accs, g_diffs_exact, g_diffs_mc = [], [], [], []
    fail_closed_ok = True

    def _trf_gdiff_exact(da: Dict[str, Any], db: Dict[str, Any]) -> float:
        keys = (
            "m4_dirichlet_wh", "m4_E_bend", "res_rho_tot_sum", "res_stream_energy_ratio",
            "attn_qk_s4_min", "attn_qk_E_min",
            "attn_head_sharp_min", "attn_head_out_energy_min", "m3_Z_comp_rms",
            "m4_F_NL", "m2_R_trap_orth", "cs_p_align", "cs_p_fold", "cs_p_rank", "cs_p_trap",
        )
        return float(max(abs(da[k] - db[k]) for k in keys if da.get(k) is not None and db.get(k) is not None))

    def _trf_gdiff_mc(da: Dict[str, Any], db: Dict[str, Any]) -> float:
        keys = ("S_struct_trf", "m4_Z_rot_joint_max", "m4_Z_rot_joint_min", "cs_p_rot")
        return float(max(abs(da[k] - db[k]) for k in keys if da.get(k) is not None and db.get(k) is not None))

    def _apply_trf_gauge_t(raw_t: Dict[str, Any], wit_in: Optional[np.ndarray], seed: int, include_p_ff: bool, c_val: float) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
        rg = np.random.default_rng(seed)
        d_g = copy.deepcopy(raw_t)
        for li in range(2):
            for hi in range(2):
                d_g, _ = smr.apply_attention_head_gl_gauge(d_g, li, hi, seed=seed + 100 + 10 * li + hi, cond_scale=6.0)
            d_g, _ = smr.apply_attention_head_permutation(d_g, li, seed=seed + 200 + 10 * li)
            df = np.power(10.0, rg.uniform(-1.0, 1.0, size=32))
            if include_p_ff:
                pf = rg.permutation(32)
                d_g["blocks"][li]["W_ff1"] = (df[:, None] * d_g["blocks"][li]["W_ff1"])[pf, :]
                d_g["blocks"][li]["W_ff2"] = (d_g["blocks"][li]["W_ff2"] / df[None, :])[:, pf]
            else:
                d_g["blocks"][li]["W_ff1"] = df[:, None] * d_g["blocks"][li]["W_ff1"]
                d_g["blocks"][li]["W_ff2"] = d_g["blocks"][li]["W_ff2"] / df[None, :]
        q_res = common.sample_haar_ortho_np(32, rg)
        d_q = common.apply_global_ortho_transformer(d_g, q_res)
        if abs(c_val - 1.0) > 1e-15:
            d_q["token_embed"] = c_val * d_q["token_embed"]
            if d_q.get("pos_embed") is not None:
                d_q["pos_embed"] = c_val * d_q["pos_embed"]
            for li in range(2):
                d_q["blocks"][li]["W_O"] = c_val * d_q["blocks"][li]["W_O"]
                d_q["blocks"][li]["W_ff2"] = c_val * d_q["blocks"][li]["W_ff2"]
            wi_q = (c_val * (q_res @ wit_in)) if wit_in is not None else None
        else:
            wi_q = (q_res @ wit_in) if wit_in is not None else None
        return d_q, wi_q

    for s in range(N_SEEDS):
        mt, wit = exp2.batched_transformer_to_module(gen_pack, s, eps=1e-12, dtype=torch.float64)
        mm, wim = exp2.batched_transformer_to_module(mem_pack, s, eps=1e-12, dtype=torch.float64)
        int_accs.append(exp2.eval_transformer_acc(mt, x_te[s], y_te[s], w_in_np=wit))
        mem_tr_accs.append(exp2.eval_transformer_acc(mm, mem_x[s], mem_y[s], w_in_np=wim))

        di = smr.diagnose_transformer(mt, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wit, device=DEVICE)
        dm = smr.diagnose_transformer(mm, seq_len=seq_len, n_probes=256, n_rot=10, seed=85100 + s, compute_m4=True, w_in_np=wim, device=DEVICE)
        int_dgs.append(di)
        mem_dgs.append(dm)

        if s == 0:
            dfc1 = smr.diagnose_transformer(mt, seq_len=seq_len, n_probes=64, compute_m4=False, w_in_np=wit, device=DEVICE)
            dfc2 = smr.diagnose_transformer(mt, seq_len=seq_len, n_probes=64, compute_m4=True, n_rot=0, w_in_np=wit, device=DEVICE)
            if dfc1["S_struct_trf"] is not None or dfc2["S_struct_trf"] is not None:
                fail_closed_ok = False
            if di["S_struct_trf"] is None or di["S_struct_status"] != "complete":
                fail_closed_ok = False

        raw_t = mt.extract_weight_blocks()
        rg = np.random.default_rng(85200 + s)

        # (1) PURE within-FFN D_ell (P_ell = I, Q_res = I, c = 1.0) — MUST be < 1e-12 on S_struct_trf, cs_p_rot, Z_rot!
        d_pure_d = copy.deepcopy(raw_t)
        for li in range(2):
            df = np.power(10.0, rg.uniform(-1.5, 1.5, size=32))
            d_pure_d["blocks"][li]["W_ff1"] = df[:, None] * d_pure_d["blocks"][li]["W_ff1"]
            d_pure_d["blocks"][li]["W_ff2"] = d_pure_d["blocks"][li]["W_ff2"] / df[None, :]
        mpd = copy.deepcopy(mt)
        mpd.load_weight_blocks(d_pure_d)
        r_pd = smr.diagnose_transformer(mpd, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wit, device=DEVICE)
        for k in pure_d_keys:
            pure_d_diffs[k].append(float(abs(di[k] - r_pd[k])))

        # (2) c = 1.0 combined transform (verifies attn_vo_E_min & attn_vo_s4_min directly!)
        d_c1, wi_c1 = _apply_trf_gauge_t(raw_t, wit, seed=85250 + s, include_p_ff=True, c_val=1.0)
        mc1 = copy.deepcopy(mt)
        mc1.load_weight_blocks(d_c1)
        r_c1 = smr.diagnose_transformer(mc1, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wi_c1, device=DEVICE)
        g_c1_vo_e.append(float(abs(di["attn_vo_E_min"] - r_c1["attn_vo_E_min"])))
        g_c1_vo_s4.append(float(abs(di["attn_vo_s4_min"] - r_c1["attn_vo_s4_min"])))

        # (3) Global c = 2.7 combined transform (verifies m4_E_bend & full exact suite!)
        d_c27, wi_c27 = _apply_trf_gauge_t(raw_t, wit, seed=85250 + s, include_p_ff=True, c_val=2.7)
        mq = copy.deepcopy(mt)
        mq.load_weight_blocks(d_c27)
        dq = smr.diagnose_transformer(mq, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wi_c27, device=DEVICE)
        g_c27_ebend.append(float(abs(di["m4_E_bend"] - dq["m4_E_bend"])))
        g_diffs_exact.append(_trf_gdiff_exact(di, dq))
        g_diffs_mc.append(_trf_gdiff_mc(di, dq))

        torch.manual_seed(85500 + s)
        m_rand = smr.SmallTransformer(
            vocab_size=(p if is_t1 else 16), d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=n_src_out,
            max_seq_len=seq_len, activation="relu", bias=False, eps=1e-12, norm_affine=False,
            causal=False, pool="mean", use_pos_embed=True, use_final_norm=True,
        ).to(DEVICE, dtype=torch.float64)
        wi_r = (np.random.default_rng(85500 + s).standard_normal((32, 16)) / math.sqrt(16.0)) if not is_t1 else None
        if wi_r is not None:
            with torch.no_grad():
                m_rand.token_embed.weight.copy_(torch.tensor(wi_r.T, device=DEVICE, dtype=torch.float64))
        rand_dgs.append(smr.diagnose_transformer(m_rand, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wi_r, device=DEVICE))

        d_qk, _ = smr.apply_attention_broken_permutation(raw_t, 0, 0, circuit="qk", seed=85600 + s)
        m_qk = copy.deepcopy(mt)
        m_qk.load_weight_blocks(d_qk)
        brk["HeadQK"].append(smr.diagnose_transformer(m_qk, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wit, device=DEVICE))

        d_vo, _ = smr.apply_attention_broken_permutation(raw_t, 0, 0, circuit="vo", seed=85700 + s)
        m_vo = copy.deepcopy(mt)
        m_vo.load_weight_blocks(d_vo)
        brk["HeadVO"].append(smr.diagnose_transformer(m_vo, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wit, device=DEVICE))

        d_fp = copy.deepcopy(raw_t)
        d_fp["blocks"][0]["W_ff2"] = d_fp["blocks"][0]["W_ff2"][:, rg.permutation(32)]
        m_fp = copy.deepcopy(mt)
        m_fp.load_weight_blocks(d_fp)
        brk["FFN_Pi"].append(smr.diagnose_transformer(m_fp, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wit, device=DEVICE))

        d_fq = copy.deepcopy(raw_t)
        qf = common.sample_haar_ortho_np(32, rg)
        d_fq["blocks"][0]["W_ff1"] = qf @ d_fq["blocks"][0]["W_ff1"]
        d_fq["blocks"][0]["W_ff2"] = d_fq["blocks"][0]["W_ff2"] @ qf.T
        m_fq = copy.deepcopy(mt)
        m_fq.load_weight_blocks(d_fq)
        brk["FFN_Q"].append(smr.diagnose_transformer(m_fq, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wit, device=DEVICE))

        d_rf = copy.deepcopy(raw_t)
        d_rf["blocks"][0]["W_ff1"] = d_rf["blocks"][0]["W_ff1"][:, rg.permutation(32)]
        m_rf = copy.deepcopy(mt)
        m_rf.load_weight_blocks(d_rf)
        brk["ResAttnFFN"].append(smr.diagnose_transformer(m_rf, seq_len=seq_len, n_probes=256, n_rot=10, seed=85000 + s, compute_m4=True, w_in_np=wit, device=DEVICE))

    pure_d_max_by_key = {k: float(max(v)) for k, v in pure_d_diffs.items()}
    pure_d_max_overall = float(max(pure_d_max_by_key.values()))
    c1_vo_info = {
        "attn_vo_E_min_max_diff": float(max(g_c1_vo_e)),
        "attn_vo_s4_min_max_diff": float(max(g_c1_vo_s4)),
        "max_diff": float(max(g_c1_vo_e + g_c1_vo_s4)),
    }

    if is_t1:
        mem_sep = _attach_holm_secondary(
            {
                "attn_qk_s4_min": common.auroc_stats([r["attn_qk_s4_min"] for r in int_dgs], [r["attn_qk_s4_min"] for r in mem_dgs], expected_direction=-1),
                "attn_head_sharp_min": common.auroc_stats([r["attn_head_sharp_min"] for r in int_dgs], [r["attn_head_sharp_min"] for r in mem_dgs], expected_direction=-1),
                "attn_qk_kappa2_min": common.auroc_stats([r["attn_qk_kappa2_min"] for r in int_dgs], [r["attn_qk_kappa2_min"] for r in mem_dgs], expected_direction=+1),
                "ffn_m3_Z_align_min": common.auroc_stats([r["ffn_m3_Z_align_min"] for r in int_dgs], [r["ffn_m3_Z_align_min"] for r in mem_dgs], expected_direction=+1),
                "m4_dirichlet_wh": common.auroc_stats([r["m4_dirichlet_wh"] for r in int_dgs], [r["m4_dirichlet_wh"] for r in mem_dgs], expected_direction=-1),
            },
            primary_key="attn_qk_s4_min",
        )
    else:
        mem_sep = _attach_holm_secondary(
            {
                "m4_dirichlet_wh": common.auroc_stats([r["m4_dirichlet_wh"] for r in int_dgs], [r["m4_dirichlet_wh"] for r in mem_dgs], expected_direction=-1),
                "res_rho_tot_sum": common.auroc_stats([r["res_rho_tot_sum"] for r in int_dgs], [r["res_rho_tot_sum"] for r in mem_dgs], expected_direction=-1),
                "res_stream_energy_ratio": common.auroc_stats([r["res_stream_energy_ratio"] for r in int_dgs], [r["res_stream_energy_ratio"] for r in mem_dgs], expected_direction=-1),
                "attn_qk_s4_min": common.auroc_stats([r["attn_qk_s4_min"] for r in int_dgs], [r["attn_qk_s4_min"] for r in mem_dgs], expected_direction=-1),
                "attn_head_sharp_min": common.auroc_stats([r["attn_head_sharp_min"] for r in int_dgs], [r["attn_head_sharp_min"] for r in mem_dgs], expected_direction=-1),
            },
            primary_key="m4_dirichlet_wh",
        )

    surg = {
        "HeadQK": _make_surg_bundle(int_dgs, brk["HeadQK"], ("attn_qk_E_min", "attn_qk_s4_min", "attn_head_sharp_min", "attn_qk_fro_rel_min", "attn_qk_kappa2_min", "S_struct_trf"), primary_key="attn_qk_E_min"),
        "HeadVO": _make_surg_bundle(int_dgs, brk["HeadVO"], ("attn_vo_E_min", "attn_vo_s4_min", "attn_head_out_energy_min", "attn_vo_fro_rel_min", "attn_vo_kappa2_min", "S_struct_trf"), primary_key="attn_vo_E_min"),
        "FFN_Pi": _make_surg_bundle(int_dgs, brk["FFN_Pi"], ("ffn_m3_Z_align_min", "S_struct_trf"), primary_key="ffn_m3_Z_align_min"),
        "FFN_Q": _make_surg_bundle(int_dgs, brk["FFN_Q"], ("m4_Z_rot_joint_min", "l1_ffn_Z_rot_joint", "m4_Z_rot_joint_max", "S_struct_trf"), primary_key="m4_Z_rot_joint_min"),
        "ResAttnFFN": _make_surg_bundle(int_dgs, brk["ResAttnFFN"], ("m3_Z_comp_rms", "S_struct_trf"), primary_key="m3_Z_comp_rms"),
    }
    s_vs_rand = common.auroc_stats([r["S_struct_trf"] for r in int_dgs], [r["S_struct_trf"] for r in rand_dgs], expected_direction=+1)
    s_pool = common.auroc_stats(
        [r["S_struct_trf"] for r in int_dgs],
        [r["S_struct_trf"] for r in (rand_dgs + brk["FFN_Q"] + brk["FFN_Pi"] + brk["ResAttnFFN"])],
        expected_direction=+1,
    )
    print(
        f"  [{task}] acc={np.mean(int_accs):.3f} mem_tr={np.mean(mem_tr_accs):.3f} fail_closed={fail_closed_ok} "
        f"| g_exact={max(g_diffs_exact):.2e} pure_D={pure_d_max_overall:.2e} c1_vo={c1_vo_info['max_diff']:.2e} c27_ebend={max(g_c27_ebend):.2e}"
    )
    print(
        f"    S_trf vsRand={s_vs_rand['auroc_signed']:.3f} pool={s_pool['auroc_signed']:.3f} (p={s_pool['mwu_p']:.3f}) | "
        f"Prim: QK_E={surg['HeadQK']['attn_qk_E_min']['auroc_signed']:.3f} VO_E={surg['HeadVO']['attn_vo_E_min']['auroc_signed']:.3f} "
        f"FFN_Pi={surg['FFN_Pi']['ffn_m3_Z_align_min']['auroc_signed']:.3f} FFN_Q_min={surg['FFN_Q']['m4_Z_rot_joint_min']['auroc_signed']:.3f} "
        f"ResAF={surg['ResAttnFFN']['m3_Z_comp_rms']['auroc_signed']:.3f}"
    )

    return {
        "task": task,
        "train_wd": wd_src,
        "mem_wd": mem_wd,
        "fail_closed_verified": fail_closed_ok,
        "intact_test_acc": common.summarize_array(int_accs),
        "mem_train_acc": common.summarize_array(mem_tr_accs),
        "gauge_full_max_diff": float(max(g_diffs_exact)),
        "pure_ffn_D_max_diff": pure_d_max_overall,
        "pure_ffn_D_max_diff_by_key": pure_d_max_by_key,
        "gauge_c1_vo_max_diff": c1_vo_info,
        "gauge_c27_m4_E_bend_max_diff": float(max(g_c27_ebend)),
        "gauge_mc_nrot_pff_max_diff": float(max(g_diffs_mc)),
        "S_struct_vs_rand_auroc": s_vs_rand,
        "S_struct_pool_auroc": s_pool,
        "S_struct_means": {
            "Intact": float(np.mean([r["S_struct_trf"] for r in int_dgs])),
            "Rand": float(np.mean([r["S_struct_trf"] for r in rand_dgs])),
            "FFN_Q": float(np.mean([r["S_struct_trf"] for r in brk["FFN_Q"]])),
            "FFN_Pi": float(np.mean([r["S_struct_trf"] for r in brk["FFN_Pi"]])),
            "ResAttnFFN": float(np.mean([r["S_struct_trf"] for r in brk["ResAttnFFN"]])),
        },
        "primary_metrics": {
            "HeadQK": "attn_qk_E_min",
            "HeadVO": "attn_vo_E_min",
            "FFN_Pi": "ffn_m3_Z_align_min",
            "FFN_Q": "m4_Z_rot_joint_min",
            "ResAttnFFN": "m3_Z_comp_rms",
        },
        "mem_separation": mem_sep,
        "surgical_detection": surg,
    }


def run_v4() -> Dict[str, Any]:
    t0 = time.time()
    res_d = _v4_resmlp_closure()
    t1_d = _v4_transformer_closure("T1_Z17")
    t2_d = _v4_transformer_closure("T2_ContSeq")

    g_max_all = max(
        max(res_d["gauge_max_diffs"].values()),
        t1_d["gauge_full_max_diff"],
        t2_d["gauge_full_max_diff"],
        t1_d["pure_ffn_D_max_diff"],
        t2_d["pure_ffn_D_max_diff"],
    )
    pure_ffn_d_max_all = max(t1_d["pure_ffn_D_max_diff"], t2_d["pure_ffn_D_max_diff"])
    fc_ok = res_d["fail_closed_verified"] and t1_d["fail_closed_verified"] and t2_d["fail_closed_verified"]
    s_ok = (
        res_d["S_struct_5pop_pool_auroc"]["auroc_signed"] >= 0.90
        and t1_d["S_struct_vs_rand_auroc"]["auroc_signed"] >= 0.90
        and t2_d["S_struct_vs_rand_auroc"]["auroc_signed"] >= 0.90
    )
    mem_res_ok = all(res_d["mem_separation"][k]["auroc_signed"] >= 0.90 for k in ("m4_dirichlet_wh", "res_rho_sum", "res_stream_energy_ratio"))
    mem_t2_ok = all(t2_d["mem_separation"][k]["auroc_signed"] >= 0.90 for k in ("m4_dirichlet_wh", "res_rho_tot_sum", "attn_qk_s4_min"))
    mem_t1_ok = all(t1_d["mem_separation"][k]["auroc_signed"] >= 0.90 for k in ("attn_qk_s4_min", "attn_head_sharp_min"))
    mem_kill = (
        any(res_d["mem_separation"][k]["auroc_signed"] < 0.80 for k in ("m4_dirichlet_wh", "res_rho_sum", "res_stream_energy_ratio"))
        or any(t2_d["mem_separation"][k]["auroc_signed"] < 0.80 for k in ("m4_dirichlet_wh", "res_rho_tot_sum", "attn_qk_s4_min"))
        or any(t1_d["mem_separation"][k]["auroc_signed"] < 0.80 for k in ("attn_qk_s4_min", "attn_head_sharp_min"))
    )

    # STRICT single pre-declared primary metrics (ZERO best-of-k!)
    qk_prim = [td["surgical_detection"]["HeadQK"]["attn_qk_E_min"]["auroc_signed"] for td in (t1_d, t2_d)]
    vo_prim = [td["surgical_detection"]["HeadVO"]["attn_vo_E_min"]["auroc_signed"] for td in (t1_d, t2_d)]
    head_ok = all(a >= 0.85 for a in qk_prim + vo_prim)
    head_kill = any(a < 0.75 for a in qk_prim + vo_prim)

    if (g_max_all > 1e-8) or (not fc_ok) or mem_kill or head_kill:
        verdict = "REFUTED"
    elif (g_max_all < 1e-11) and (pure_ffn_d_max_all < 1e-12) and s_ok and mem_res_ok and mem_t2_ok and mem_t1_ok and head_ok:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"[V4 Closure Gate] Verdict={verdict} | g_max={g_max_all:.2e} pure_ffn_D={pure_ffn_d_max_all:.2e} head_qk={qk_prim} head_vo={vo_prim} ({time.time() - t0:.1f}s)")
    return {
        "criterion": "V4",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "ResMLP_4Blk": res_d,
        "T1_Z17": t1_d,
        "T2_ContSeq": t2_d,
        "gate_checks": {
            "gauge_max_all": g_max_all,
            "pure_ffn_D_max_all": pure_ffn_d_max_all,
            "pure_ffn_D_lt_1e12": bool(pure_ffn_d_max_all < 1e-12),
            "fail_closed_ok": fc_ok,
            "S_struct_ok": s_ok,
            "mem_res_ok": mem_res_ok,
            "mem_t2_ok": mem_t2_ok,
            "mem_t1_ok": mem_t1_ok,
            "head_qk_primary_E_min": qk_prim,
            "head_vo_primary_E_min": vo_prim,
            "head_ok": head_ok,
        },
    }


# ---------------------------------------------------------------------------
# V9: Hierarchical k*=2 (4L/5L ReLU) & Fixed Transformer Z_core (N = 10)
# ---------------------------------------------------------------------------

def _ft_mlp_exact_norm(
    base_model: smr.SmallMLP,
    ref_model: smr.SmallMLP,
    k_keep: int,
    x_few: torch.Tensor,
    y_few: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    freeze_kept: bool,
    steps: int,
    lr: float,
    wd: float,
    seed: int,
) -> Tuple[float, float]:
    m = smr.apply_layer_k_reset(base_model, k=k_keep, match_kaiming_norm=True, seed=seed, inplace=False).to(DEVICE)
    nm = smr.match_all_parameter_norms(m, ref_model, include_biases=False, include_norms=False, inplace=True)
    assert nm["max_rel_diff"] < 1e-6, f"Norm match failed: {nm['max_rel_diff']}"

    if freeze_kept:
        for i in range(min(k_keep, len(m.linears))):
            for p in m.linears[i].parameters():
                p.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    if not params:
        return 0.5, nm["max_rel_diff"]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.2)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(m(x_few).squeeze(-1), y_few)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    with torch.no_grad():
        acc = float(((m(x_te).squeeze(-1) > 0.0).float() == y_te).float().mean().item())
    return acc, nm["max_rel_diff"]


def _v9_hierarchical_cell(cell_name: str, depth: int, seed_base: int) -> Dict[str, Any]:
    print(f"\n[V9] {cell_name} (depth={depth}, d=32, N={N_SEEDS}, batched GPU)...")
    d = 32
    k_max = depth - 1
    dims_src = [d] * depth + [2]
    dims_tgt = [d] * depth + [1]
    steps_src, lr_src, wd_src = 6000, 4e-3, 0.02
    steps_ft, lr_ft, wd_ft = 500, 4e-3, 0.02

    datasets = [make_hierarchical_k2_seed(d=d, seed=seed_base + s, n_inst=16000, n_few=400, n_te=4000) for s in range(N_SEEDS)]
    jbs = [dat["joint_bayes_B3"] for dat in datasets]
    x_inst_b = torch.tensor(np.stack([dat["X_inst"] for dat in datasets]), device=DEVICE)
    y_src_b = torch.tensor(np.stack([dat["Y_src_inst"] for dat in datasets]), device=DEVICE)
    x_te_b = torch.tensor(np.stack([dat["X_te"] for dat in datasets]), device=DEVICE)
    y_src_te_b = torch.tensor(np.stack([dat["Y_src_te"] for dat in datasets]), device=DEVICE)
    y_bp_b = torch.tensor(np.stack([dat["B2p_inst"] for dat in datasets]), device=DEVICE)

    ws_pc_b, _ = common.train_batched_mlp(x_inst_b, y_src_b, dims_src, "relu", steps=steps_src, lr=lr_src, wd=wd_src, batch_size=512, seed=seed_base + 100, device=DEVICE)
    src_accs_arr, _ = common.eval_batched_mlp_acc(ws_pc_b, None, x_te_b, y_src_te_b, "relu")
    src_accs = [float(v) for v in src_accs_arr]

    ws_b1_b, _ = common.train_batched_mlp(x_inst_b, y_src_b[:, :, 0], dims_tgt, "relu", steps=steps_src, lr=lr_src, wd=wd_src, batch_size=512, seed=seed_base + 200, device=DEVICE)
    ws_b2_b, _ = common.train_batched_mlp(x_inst_b, y_src_b[:, :, 1], dims_tgt, "relu", steps=steps_src, lr=lr_src, wd=wd_src, batch_size=512, seed=seed_base + 300, device=DEVICE)
    ws_bp_b, _ = common.train_batched_mlp(x_inst_b, y_bp_b, dims_tgt, "relu", steps=steps_src, lr=lr_src, wd=wd_src, batch_size=512, seed=seed_base + 400, device=DEVICE)

    torch.manual_seed(seed_base + 500)
    xm_b = torch.randn(N_SEEDS, 800, d, device=DEVICE)
    ym_b = torch.randint(0, 2, (N_SEEDS, 800), device=DEVICE).float()
    ws_mem_b, _ = common.train_batched_mlp(xm_b, ym_b, dims_tgt, "relu", steps=4500, lr=4e-3, wd=0.02, batch_size=800, seed=seed_base + 500, device=DEVICE)

    ft_b3, fr_b3, ft_bp, fr_bp = [], [], [], []
    probe_k_same, probe_k_ortho, probe_k_mem = [], [], []
    wt_k_same, wt_k_ortho, wt_k_mem = [], [], []
    probe_z_all, wt_z_all = [], []
    max_norm_diffs = []

    for s in range(N_SEEDS):
        dat = datasets[s]

        def _mk_mlp(ws_t: List[torch.Tensor], out_d: int, idx_s: int) -> smr.SmallMLP:
            wn, _ = common.mlp_tensors_to_np(ws_t, None, idx_s)
            m = smr.SmallMLP([d] * depth + [out_d], activation="relu", bias=False).to(DEVICE)
            m.load_weights(wn)
            return m

        m_b1 = _mk_mlp(ws_b1_b, 1, s)
        m_b2 = _mk_mlp(ws_b2_b, 1, s)
        m_bp = _mk_mlp(ws_bp_b, 1, s)
        m_mem = _mk_mlp(ws_mem_b, 1, s)

        p_same = smr.compute_probe_cka_overlap(m_b1, m_b2, activation="relu", n_probes=1024, n_null=32, seed=seed_base + 600 + s, retain_frac=0.50, device=DEVICE)
        p_orth = smr.compute_probe_cka_overlap(m_b1, m_bp, activation="relu", n_probes=1024, n_null=32, seed=seed_base + 610 + s, retain_frac=0.50, device=DEVICE)
        p_mem = smr.compute_probe_cka_overlap(m_b1, m_mem, activation="relu", n_probes=1024, n_null=32, seed=seed_base + 620 + s, retain_frac=0.50, device=DEVICE)
        probe_k_same.append(int(p_same["k_star_pred"]))
        probe_k_ortho.append(int(p_orth["k_star_pred"]))
        probe_k_mem.append(int(p_mem["k_star_pred"]))
        probe_z_all.append(p_same["z_core_per_layer"])

        ov_s = smr.compute_concept_core_overlap(m_b1, m_b2, n_restarts=6, seed=seed_base + 700 + s)
        nu_s = smr.compute_self_contained_overlap_null(m_b1, m_b2, n_null=16, seed=seed_base + 700 + s, n_restarts=4)
        pr_s = smr.predict_optimal_reset_layer(ov_s["C_core_per_layer"], nu_s["null_mean_per_layer"], nu_s["null_std_per_layer"])
        ov_o = smr.compute_concept_core_overlap(m_b1, m_bp, n_restarts=6, seed=seed_base + 710 + s)
        nu_o = smr.compute_self_contained_overlap_null(m_b1, m_bp, n_null=16, seed=seed_base + 710 + s, n_restarts=4)
        pr_o = smr.predict_optimal_reset_layer(ov_o["C_core_per_layer"], nu_o["null_mean_per_layer"], nu_o["null_std_per_layer"])
        ov_m = smr.compute_concept_core_overlap(m_b1, m_mem, n_restarts=6, seed=seed_base + 720 + s)
        nu_m = smr.compute_self_contained_overlap_null(m_b1, m_mem, n_null=16, seed=seed_base + 720 + s, n_restarts=4)
        pr_m = smr.predict_optimal_reset_layer(ov_m["C_core_per_layer"], nu_m["null_mean_per_layer"], nu_m["null_std_per_layer"])
        wt_k_same.append(int(pr_s["k_star_pred"]))
        wt_k_ortho.append(int(pr_o["k_star_pred"]))
        wt_k_mem.append(int(pr_m["k_star_pred"]))
        wt_z_all.append(pr_s["z_core_per_layer"])

        ref_tgt = smr.SmallMLP(dims_tgt, activation="relu", bias=False).to(DEVICE)
        with torch.no_grad():
            for l_i in range(len(ref_tgt.linears)):
                nn.init.kaiming_normal_(ref_tgt.linears[l_i].weight, nonlinearity="relu")
                cur_n = float(torch.linalg.norm(ref_tgt.linears[l_i].weight.double()).item())
                tgt_n = math.sqrt(2.0 * float(ref_tgt.linears[l_i].weight.shape[0]))
                ref_tgt.linears[l_i].weight.mul_(tgt_n / cur_n)

        base_tgt = smr.SmallMLP(dims_tgt, activation="relu", bias=False).to(DEVICE)
        w_pc_np, _ = common.mlp_tensors_to_np(ws_pc_b, None, s)
        w_init_head = np.random.default_rng(seed_base + 800 + s).standard_normal((1, d)) * math.sqrt(2.0 / d)
        base_tgt.load_weights(w_pc_np[:-1] + [w_init_head])

        xf = torch.tensor(dat["X_few"], device=DEVICE)
        b3f = torch.tensor(dat["B3_few"], device=DEVICE)
        bpf = torch.tensor(dat["B3p_few"], device=DEVICE)
        xt = torch.tensor(dat["X_te"], device=DEVICE)
        b3t = torch.tensor(dat["B3_te"], device=DEVICE)
        bpt = torch.tensor(dat["B3p_te"], device=DEVICE)

        row_ft, row_fr, row_ftp, row_frp = [], [], [], []
        for k in range(k_max + 1):
            a_ft, nd1 = _ft_mlp_exact_norm(base_tgt, ref_tgt, k, xf, b3f, xt, b3t, False, steps_ft, lr_ft, wd_ft, seed_base + 900 + s)
            a_fr, nd2 = _ft_mlp_exact_norm(base_tgt, ref_tgt, k, xf, b3f, xt, b3t, True, steps_ft, lr_ft, wd_ft, seed_base + 900 + s)
            a_ftp, _ = _ft_mlp_exact_norm(base_tgt, ref_tgt, k, xf, bpf, xt, bpt, False, steps_ft, lr_ft, wd_ft, seed_base + 900 + s)
            a_frp, _ = _ft_mlp_exact_norm(base_tgt, ref_tgt, k, xf, bpf, xt, bpt, True, steps_ft, lr_ft, wd_ft, seed_base + 900 + s)
            row_ft.append(a_ft)
            row_fr.append(a_fr)
            row_ftp.append(a_ftp)
            row_frp.append(a_frp)
            max_norm_diffs.extend([nd1, nd2])
        ft_b3.append(row_ft)
        fr_b3.append(row_fr)
        ft_bp.append(row_ftp)
        fr_bp.append(row_frp)

    ft_arr = np.asarray(ft_b3, dtype=np.float64)
    fr_arr = np.asarray(fr_b3, dtype=np.float64)
    k_emp_fr = int(np.argmax(fr_arr.mean(axis=0)))
    k_emp_ft = int(np.argmax(ft_arr.mean(axis=0)))

    fr_probe_accs = [float(fr_arr[s, max(0, min(k_max, probe_k_same[s]))]) for s in range(N_SEEDS)]
    ft_probe_accs = [float(ft_arr[s, max(0, min(k_max, probe_k_same[s]))]) for s in range(N_SEEDS)]
    fr_wt_accs = [float(fr_arr[s, max(0, min(k_max, wt_k_same[s]))]) for s in range(N_SEEDS)]

    probe_vs_k1_fr = common.paired_test(fr_probe_accs, fr_arr[:, 1].tolist())
    probe_vs_k1_ft = common.paired_test(ft_probe_accs, ft_arr[:, 1].tolist())
    probe_vs_all_fr = common.paired_test(fr_probe_accs, fr_arr[:, k_max].tolist())
    probe_vs_all_ft = common.paired_test(ft_probe_accs, ft_arr[:, k_max].tolist())
    probe_vs_wt_fr = common.paired_test(fr_probe_accs, fr_wt_accs)

    loso_fr_vs_k1 = _loso_unbiased_peak(fr_arr, baseline_k=1)
    loso_fr_vs_all = _loso_unbiased_peak(fr_arr, baseline_k=k_max)
    loso_ft_vs_k1 = _loso_unbiased_peak(ft_arr, baseline_k=1)
    loso_ft_vs_all = _loso_unbiased_peak(ft_arr, baseline_k=k_max)
    perm_probe = _stratified_perm_test_kstar(probe_k_same, probe_k_ortho, probe_k_mem, n_draws=10000, seed=seed_base + 1234)
    ortho_rej = float(np.mean([1 if k == 0 else 0 for k in probe_k_ortho]))
    mem_rej = float(np.mean([1 if k == 0 else 0 for k in probe_k_mem]))

    print(
        f"  [{cell_name}] src={np.mean(src_accs):.3f} emp_JB={max(jbs):.3f} | "
        f"FR={[round(float(x), 3) for x in fr_arr.mean(axis=0)]} k_emp_FR={k_emp_fr} | "
        f"FT={[round(float(x), 3) for x in ft_arr.mean(axis=0)]} k_emp_FT={k_emp_ft} (KeepAll={k_max})"
    )
    print(
        f"    FR Probe-vs-k1={probe_vs_k1_fr['diff_mean']:+.3f} (p={probe_vs_k1_fr['wilcoxon_p']:.2e}) | "
        f"FR vs-KeepAll={probe_vs_all_fr['diff_mean']:+.3f} | FT vs-KeepAll={probe_vs_all_ft['diff_mean']:+.3f} | "
        f"ctrl_rej o={ortho_rej:.2f} m={mem_rej:.2f}"
    )

    return {
        "cell": cell_name,
        "depth": depth,
        "K_max": k_max,
        "joint_bayes_max": float(max(jbs)),
        "source_acc_intact": common.summarize_array(src_accs),
        "norm_match_max_rel_diff": float(max(max_norm_diffs)),
        "FR_B3_mean_by_k": [float(x) for x in fr_arr.mean(axis=0)],
        "FT_B3_mean_by_k": [float(x) for x in ft_arr.mean(axis=0)],
        "FR_B3_perp_mean_by_k": [float(x) for x in np.asarray(fr_bp).mean(axis=0)],
        "FT_B3_perp_mean_by_k": [float(x) for x in np.asarray(ft_bp).mean(axis=0)],
        "k_emp_FR": k_emp_fr,
        "k_emp_FT": k_emp_ft,
        "FT_peaks_at_keep_all": bool(k_emp_ft == k_max),
        "probe_cka": {
            "k_star_same": probe_k_same,
            "k_star_same_median": float(np.median(probe_k_same)),
            "k_star_ortho": probe_k_ortho,
            "k_star_mem": probe_k_mem,
            "ortho_rejection_rate": ortho_rej,
            "mem_rejection_rate": mem_rej,
            "z_core_mean_by_layer": [float(x) for x in np.mean(probe_z_all, axis=0)],
            "perm_test_10k": perm_probe,
        },
        "legacy_weight_zcore": {
            "k_star_same": wt_k_same,
            "k_star_same_median": float(np.median(wt_k_same)),
            "k_star_ortho": wt_k_ortho,
            "k_star_mem": wt_k_mem,
            "z_core_mean_by_layer": [float(x) for x in np.mean(wt_z_all, axis=0)],
        },
        "comparisons": {
            "FR_probe_vs_k1": probe_vs_k1_fr,
            "FT_probe_vs_k1": probe_vs_k1_ft,
            "FR_probe_vs_keepall": probe_vs_all_fr,
            "FT_probe_vs_keepall": probe_vs_all_ft,
            "FR_probe_vs_legacy_weight": probe_vs_wt_fr,
            "FR_LOSO_vs_k1": loso_fr_vs_k1,
            "FR_LOSO_vs_keepall": loso_fr_vs_all,
            "FT_LOSO_vs_k1": loso_ft_vs_k1,
            "FT_LOSO_vs_keepall": loso_ft_vs_all,
        },
    }


def _v9_transformer_zcore(task: str, seed_base: int) -> Dict[str, Any]:
    print(f"\n[V9-Trf] Fixed Transformer Z_core: {task} (d=32, H=2, N={N_SEEDS})...")
    is_t1 = (task == "T1_Z17")
    p, seq_len, d_in_cont = 17, (2 if is_t1 else 4), (None if is_t1 else 16)

    x_l, yb1_l, yb2_l, ybp_l = [], [], [], []
    for s in range(N_SEEDS):
        if is_t1:
            dat = common.make_family_b_seed(32, seed=seed_base + s, p_override=p, src_frac=0.75, few_frac=0.35)
            x_l.append(dat["tokens_inst"])
        else:
            dat = common.make_task_t2_sequence_seed(seed=seed_base + s, seq_len=4, d_in=16, r_sub=4, n_inst=8000, n_few=400, n_te=3000)
            x_l.append(dat["X_inst"])
        yb1_l.append(dat["Y_src_inst"][:, 0:1])
        yb2_l.append(dat["Y_src_inst"][:, 1:2])
        ybp_l.append(dat["B2p_inst"][:, None])

    if is_t1:
        x_inst = torch.tensor(np.stack(x_l), dtype=torch.long, device=DEVICE)
        bs_s, steps_s, wd_s = int(x_inst.shape[1]), 6000, 0.35
        mem_x = x_inst
        mem_y1 = torch.randint(0, 2, (N_SEEDS, x_inst.shape[1], 1), device=DEVICE).float()
        mem_y2 = torch.randint(0, 2, (N_SEEDS, x_inst.shape[1], 1), device=DEVICE).float()
        mem_steps, mem_bs = 4500, int(x_inst.shape[1])
    else:
        x_inst = torch.tensor(np.stack(x_l), dtype=torch.float32, device=DEVICE)
        bs_s, steps_s, wd_s = 512, 4500, 0.02
        mem_x = x_inst[:, :800, :]
        mem_y1 = torch.randint(0, 2, (N_SEEDS, 800, 1), device=DEVICE).float()
        mem_y2 = torch.randint(0, 2, (N_SEEDS, 800, 1), device=DEVICE).float()
        mem_steps, mem_bs = 4000, 800

    p_b1 = exp2.train_batched_transformer(x_inst, torch.tensor(np.stack(yb1_l), dtype=torch.float32, device=DEVICE), 32, 2, 2, 32, 1, seq_len, p if is_t1 else None, d_in_cont, steps_s, 4e-3, wd_s, bs_s, seed_base + 100)
    p_b2 = exp2.train_batched_transformer(x_inst, torch.tensor(np.stack(yb2_l), dtype=torch.float32, device=DEVICE), 32, 2, 2, 32, 1, seq_len, p if is_t1 else None, d_in_cont, steps_s, 4e-3, wd_s, bs_s, seed_base + 200)
    p_bp = exp2.train_batched_transformer(x_inst, torch.tensor(np.stack(ybp_l), dtype=torch.float32, device=DEVICE), 32, 2, 2, 32, 1, seq_len, p if is_t1 else None, d_in_cont, steps_s, 4e-3, wd_s, bs_s, seed_base + 300)
    p_m1 = exp2.train_batched_transformer(mem_x, mem_y1, 32, 2, 2, 32, 1, seq_len, p if is_t1 else None, d_in_cont, mem_steps, 4e-3, 0.02, mem_bs, seed_base + 400)
    p_m2 = exp2.train_batched_transformer(mem_x, mem_y2, 32, 2, 2, 32, 1, seq_len, p if is_t1 else None, d_in_cont, mem_steps, 4e-3, 0.02, mem_bs, seed_base + 500)

    pb_z_same, pb_k_same, pb_k_ortho, pb_k_mem = [], [], [], []
    z_qap_same, z_qap_ortho, z_qap_mem = [], [], []
    cka_z_same, cka_k_same, cka_k_ortho, cka_k_mem = [], [], [], []
    norm_diffs = []

    for s in range(N_SEEDS):
        mb1, _ = exp2.batched_transformer_to_module(p_b1, s)
        mb2, _ = exp2.batched_transformer_to_module(p_b2, s)
        mbp, _ = exp2.batched_transformer_to_module(p_bp, s)
        mm1, _ = exp2.batched_transformer_to_module(p_m1, s)
        mm2, _ = exp2.batched_transformer_to_module(p_m2, s)

        if s == 0:
            m_rst = smr.apply_layer_k_reset(mb1, k=1, match_kaiming_norm=True, seed=seed_base + s, inplace=False)
            nm = smr.match_all_parameter_norms(m_rst, mb1, include_biases=False, include_norms=False, inplace=True)
            assert nm["max_rel_diff"] < 1e-6, f"Transformer norm match failed: {nm['max_rel_diff']}"
            norm_diffs.append(nm["max_rel_diff"])

        pb_s = smr.compute_transformer_pullback_overlap(mb1, mb2, discrete_tokens=is_t1, n_null=16, seed=seed_base + 600 + s)
        pb_o = smr.compute_transformer_pullback_overlap(mb1, mbp, discrete_tokens=is_t1, n_null=16, seed=seed_base + 610 + s)
        pb_m = smr.compute_transformer_pullback_overlap(mm1, mm2, discrete_tokens=is_t1, n_null=16, seed=seed_base + 620 + s)
        pb_z_same.append(pb_s["z_core_per_layer"])
        pb_k_same.append(int(pb_s["k_star_pred"]))
        pb_k_ortho.append(int(pb_o["k_star_pred"]))
        pb_k_mem.append(int(pb_m["k_star_pred"]))
        if is_t1:
            z_qap_same.append(pb_s["Z_emb_qap"])
            z_qap_ortho.append(pb_o["Z_emb_qap"])
            z_qap_mem.append(pb_m["Z_emb_qap"])

            ck_s = smr.compute_probe_cka_overlap(mb1, mb2, discrete_tokens=True, seq_len=2, n_probes=1024, n_null=32, seed=seed_base + 700 + s, retain_frac=0.50, device=DEVICE)
            ck_o = smr.compute_probe_cka_overlap(mb1, mbp, discrete_tokens=True, seq_len=2, n_probes=1024, n_null=32, seed=seed_base + 710 + s, retain_frac=0.50, device=DEVICE)
            ck_m = smr.compute_probe_cka_overlap(mm1, mm2, discrete_tokens=True, seq_len=2, n_probes=1024, n_null=32, seed=seed_base + 720 + s, retain_frac=0.50, device=DEVICE)
            cka_z_same.append(ck_s["z_core_per_layer"])
            cka_k_same.append(int(ck_s["k_star_pred"]))
            cka_k_ortho.append(int(ck_o["k_star_pred"]))
            cka_k_mem.append(int(ck_m["k_star_pred"]))

    prim_k_same = cka_k_same if is_t1 else pb_k_same
    prim_k_ortho = cka_k_ortho if is_t1 else pb_k_ortho
    prim_k_mem = cka_k_mem if is_t1 else pb_k_mem
    prim_z_same = cka_z_same if is_t1 else pb_z_same
    prim_method = "token_probe_cka" if is_t1 else "pullback_gram"

    z1_mean = float(np.mean([row[0] for row in prim_z_same]))
    pos_rate = float(np.mean([1 if k >= 1 else 0 for k in prim_k_same]))
    o_rej = float(np.mean([1 if k == 0 else 0 for k in prim_k_ortho]))
    m_rej = float(np.mean([1 if k == 0 else 0 for k in prim_k_mem]))
    print(f"  [{task} | {prim_method}] Z(1)={z1_mean:.2f} | k*>=1 rate={pos_rate:.2f} | ctrl_rej o={o_rej:.2f} m={m_rej:.2f}")

    return {
        "task": task,
        "primary_method": prim_method,
        "primary_z1_mean": z1_mean,
        "primary_z_mean_by_layer": [float(x) for x in np.mean(prim_z_same, axis=0)],
        "primary_k_ge1_rate": pos_rate,
        "primary_k_same": prim_k_same,
        "primary_ortho_rejection_rate": o_rej,
        "primary_mem_rejection_rate": m_rej,
        "pullback": {
            "z_mean_by_layer": [float(x) for x in np.mean(pb_z_same, axis=0)],
            "k_same": pb_k_same,
            "k_ortho": pb_k_ortho,
            "k_mem": pb_k_mem,
            "Z_emb_qap_same_mean": float(np.mean(z_qap_same)) if z_qap_same else None,
            "Z_emb_qap_ortho_mean": float(np.mean(z_qap_ortho)) if z_qap_ortho else None,
            "Z_emb_qap_mem_mean": float(np.mean(z_qap_mem)) if z_qap_mem else None,
        },
        "token_probe_cka": {
            "z_mean_by_layer": [float(x) for x in np.mean(cka_z_same, axis=0)] if cka_z_same else None,
            "k_same": cka_k_same if cka_k_same else None,
            "k_ortho": cka_k_ortho if cka_k_ortho else None,
            "k_mem": cka_k_mem if cka_k_mem else None,
        } if is_t1 else None,
        "norm_match_max_rel_diff": float(max(norm_diffs)) if norm_diffs else None,
    }


def run_v9() -> Dict[str, Any]:
    t0 = time.time()
    jb500 = compute_hier_joint_bayes_500k(seed=90500, n_draws=500_000)
    print(f"\n[V9] Exact 500k-MC theoretical Joint Bayes = {jb500['joint_bayes_500k']:.5f} +/- {jb500['mc_se']:.5f}")

    h4 = _v9_hierarchical_cell("Hier_4L_ReLU", depth=4, seed_base=91000)
    h5 = _v9_hierarchical_cell("Hier_5L_ReLU", depth=5, seed_base=92000)
    t1_z = _v9_transformer_zcore("T1_Z17", seed_base=93000)
    t2_z = _v9_transformer_zcore("T2_ContSeq", seed_base=94000)

    hier_ok = all(
        c["k_emp_FR"] >= 2
        and c["comparisons"]["FR_LOSO_vs_k1"]["wilcoxon_p"] < 0.01
        and c["comparisons"]["FR_LOSO_vs_keepall"]["wilcoxon_p"] < 0.01
        and c["probe_cka"]["k_star_same_median"] >= 2.0
        and c["comparisons"]["FR_probe_vs_k1"]["diff_mean"] > 0.0
        and c["comparisons"]["FR_probe_vs_k1"]["wilcoxon_p"] < 0.01
        and c["probe_cka"]["ortho_rejection_rate"] >= 0.90
        and c["probe_cka"]["mem_rejection_rate"] >= 0.90
        for c in (h4, h5)
    )
    hier_kill = any(
        c["k_emp_FR"] < 2
        or c["comparisons"]["FR_probe_vs_k1"]["diff_mean"] <= 0.0
        or c["probe_cka"]["ortho_rejection_rate"] < 0.75
        or c["probe_cka"]["mem_rejection_rate"] < 0.75
        for c in (h4, h5)
    )
    trf_ok = all(
        tz["primary_z1_mean"] > 2.0
        and tz["primary_k_ge1_rate"] >= 0.70
        and tz["primary_ortho_rejection_rate"] >= 0.90
        and tz["primary_mem_rejection_rate"] >= 0.90
        for tz in (t1_z, t2_z)
    )
    trf_kill = any(
        tz["primary_ortho_rejection_rate"] < 0.75 or tz["primary_mem_rejection_rate"] < 0.75
        for tz in (t1_z, t2_z)
    )

    if hier_kill or trf_kill:
        verdict = "REFUTED"
    elif hier_ok and trf_ok:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"[V9 Hier k*=2 + Trf Z_core] Verdict={verdict} | FR k_emp=({h4['k_emp_FR']},{h5['k_emp_FR']}) FT k_emp=({h4['k_emp_FT']},{h5['k_emp_FT']}) ({time.time() - t0:.1f}s)")
    return {
        "criterion": "V9",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "hierarchical_task_joint_bayes_500k": jb500,
        "Hier_4L_ReLU": h4,
        "Hier_5L_ReLU": h5,
        "T1_Z17": t1_z,
        "T2_ContSeq": t2_z,
        "summary_protocol_peaks": {
            "Hier_4L_k_emp_FR": h4["k_emp_FR"],
            "Hier_4L_k_emp_FT": h4["k_emp_FT"],
            "Hier_4L_FT_vs_keepall_diff": h4["comparisons"]["FT_probe_vs_keepall"]["diff_mean"],
            "Hier_5L_k_emp_FR": h5["k_emp_FR"],
            "Hier_5L_k_emp_FT": h5["k_emp_FT"],
            "Hier_5L_FT_vs_keepall_diff": h5["comparisons"]["FT_probe_vs_keepall"]["diff_mean"],
            "note": "Interior k* peaks hold under Frozen-Core (FR); under Fine-Tuning (FT), Keep All (k=3/4) achieves peak accuracy.",
        },
        "gate_checks": {"hier_ok": hier_ok, "hier_kill": hier_kill, "trf_ok": trf_ok, "trf_kill": trf_kill},
    }


# ---------------------------------------------------------------------------
# V10: Historical Loose-End Verification (Norm Match, CPU, Safe CLI)
# ---------------------------------------------------------------------------

def run_v10() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[V10] Historical Loose-End Verification (Norm Match, CPU Fallback, Safe CLI)...")
    norm_checks: Dict[str, Any] = {}
    arch_specs = [
        ("SmallMLP", lambda: smr.SmallMLP([16, 32, 32, 4], activation="gelu", bias=True)),
        ("SmallResMLP", lambda: smr.SmallResMLP(16, 32, 4, n_blocks=2, d_hidden=32, activation="relu", use_final_norm=True)),
        ("SmallTransformer", lambda: smr.SmallTransformer(vocab_size=17, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=2, max_seq_len=8, use_final_norm=True)),
        ("SmallViT", lambda: smr.SmallViT(img_size=28, patch_size=7, in_chans=1, n_classes=10, d_model=32, n_heads=2, n_layers=2, pool="cls", use_final_norm=True)),
        ("SmallCharGPT", lambda: smr.SmallCharGPT(vocab_size=65, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_seq_len=64)),
    ]
    for name, fn in arch_specs:
        torch.manual_seed(101)
        m_ref = fn()
        torch.manual_seed(202)
        m_tgt = fn()
        with torch.no_grad():
            for p in m_tgt.parameters():
                if p.ndim >= 2:
                    p.mul_(2.3)
        nm = smr.match_all_parameter_norms(m_tgt, m_ref, include_biases=False, include_norms=False, inplace=True)
        norm_checks[name] = {
            "n_matched": nm["n_matched"],
            "max_rel_diff": nm["max_rel_diff"],
            "has_embed_or_conv": any(any(tok in k for tok in ("embed", "cls_token", "pos_embed")) for k in nm["matched_names"]),
            "ok": bool(nm["max_rel_diff"] < 1e-6 and nm["n_matched"] > 0),
        }
        print(f"  [NormMatch {name}] n_matched={nm['n_matched']} max_rel_diff={nm['max_rel_diff']:.2e}")

    env_cpu = os.environ.copy()
    env_cpu["CUDA_VISIBLE_DEVICES"] = "-1"
    cpu_code = (
        "import torch, small_matrix_rmt as smr; "
        "assert not torch.cuda.is_available(); "
        "m = smr.SmallMLP([16,32,32,2], activation='gelu'); "
        "r1 = smr.diagnose_model(m, n_probes=128, n_rot=6, device='cpu'); "
        "mr = smr.SmallResMLP(16,32,2,n_blocks=2,use_final_norm=True); "
        "r2 = smr.diagnose_resmlp(mr, n_probes=128, n_rot=4, device='cpu'); "
        "mt = smr.SmallTransformer(vocab_size=17,d_model=32,n_heads=2,n_layers=2,d_ff=32,d_out=2,use_final_norm=True); "
        "r3 = smr.diagnose_transformer(mt, seq_len=3, n_probes=64, n_rot=4, device='cpu'); "
        "smr.attach_lora_to_model(mt, rank=8, target_names=('q_proj','v_proj')); "
        "r4 = smr.diagnose_lora_model(mt); "
        "k2 = smr.fast_hutchinson_kappa2(torch.randn(128,128), device='cpu'); "
        "vjp = smr.fast_vjp_m4_bending(m, 16, n_probes=64, n_vjp_dirs=4, device='cpu'); "
        "assert r1['S_struct'] is not None and r2['S_struct_res'] is not None and r3['S_struct_trf'] is not None; "
        "assert r4['n_adapters'] == 4 and k2['kappa2'] is not None and vjp['dirichlet_wh'] is not None; "
        "print('CPU_SMOKE_OK')"
    )
    cp = subprocess.run([sys.executable, "-c", cpu_code], env=env_cpu, capture_output=True, text=True, timeout=120)
    cpu_ok = cp.returncode == 0 and "CPU_SMOKE_OK" in cp.stdout
    print(f"  [CPU Smoke] ok={cpu_ok} rc={cp.returncode}")
    if not cpu_ok:
        print("  CPU stderr:", cp.stderr[-500:])

    # Safe CLI checks (weights_only=True + --config, ResMLP --n-rot 0 fail-closed, CharGPT --fast!)
    cli_checks: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        p_a = Path(td) / "ckpt_a.pt"
        p_b = Path(td) / "ckpt_b.pt"
        p_res = Path(td) / "resmlp_sd.pt"
        p_gpt = Path(td) / "chargpt_sd.pt"
        torch.manual_seed(303)
        ma = smr.SmallMLP([16, 32, 32, 2], activation="relu")
        mb = smr.SmallMLP([16, 32, 32, 2], activation="relu")
        m_res = smr.SmallResMLP(16, 32, 2, n_blocks=2, d_hidden=32, activation="relu", use_final_norm=True)
        m_gpt = smr.SmallCharGPT(vocab_size=32, d_model=16, n_heads=2, n_layers=2, d_ff=32, max_seq_len=16)

        torch.save({"arch": "mlp", "config": {"dims": [16, 32, 32, 2], "activation": "relu", "bias": False}, "state_dict": ma.state_dict()}, p_a)
        torch.save({"arch": "mlp", "config": {"dims": [16, 32, 32, 2], "activation": "relu", "bias": False}, "state_dict": mb.state_dict()}, p_b)
        torch.save(m_res.state_dict(), p_res)
        torch.save(m_gpt.state_dict(), p_gpt)
        res_cfg = json.dumps({"d_in": 16, "d_model": 32, "d_out": 2, "n_blocks": 2, "d_hidden": 32, "activation": "relu", "use_final_norm": True})
        gpt_cfg = json.dumps({"vocab_size": 32, "d_model": 16, "n_heads": 2, "n_layers": 2, "d_ff": 32, "max_seq_len": 16})

        specs = [
            ("diagnose", [sys.executable, "-m", "small_matrix_rmt.cli", "diagnose", "--ckpt", str(p_a), "--device", "cpu", "--n-probes", "128", "--n-rot", "6", "--json"], None),
            ("compare", [sys.executable, "-m", "small_matrix_rmt.cli", "compare", "--ckpt-a", str(p_a), "--ckpt-b", str(p_b), "--method", "probe-cka", "--n-null", "6", "--device", "cpu", "--json"], None),
            ("benchmark", [sys.executable, "-m", "small_matrix_rmt.cli", "benchmark", "--widths", "16", "32", "--d-out", "64", "--device", "cpu", "--n-probes", "64", "--json"], None),
            ("resmlp_weights_only_nrot0_fail_closed", [sys.executable, "-m", "small_matrix_rmt.cli", "diagnose", "--ckpt", str(p_res), "--arch", "resmlp", "--config", res_cfg, "--device", "cpu", "--n-probes", "64", "--n-rot", "0", "--json"], "nrot0_fc"),
            ("chargpt_weights_only_fast", [sys.executable, "-m", "small_matrix_rmt.cli", "diagnose", "--ckpt", str(p_gpt), "--arch", "chargpt", "--config", gpt_cfg, "--seq-len", "4", "--device", "cpu", "--n-probes", "64", "--fast", "--json"], "gpt_fast"),
        ]
        for cmd_name, cmd_args, check_tag in specs:
            r = subprocess.run(cmd_args, env=env_cpu, capture_output=True, text=True, timeout=120)
            valid_json = False
            extra_ok = True
            if r.returncode == 0:
                try:
                    payload = json.loads(r.stdout)
                    valid_json = True
                    if check_tag == "nrot0_fc":
                        extra_ok = (payload.get("S_struct_res") is None and payload.get("S_struct") is None)
                    elif check_tag == "gpt_fast":
                        extra_ok = (payload.get("dirichlet_wh") is not None and float(payload["dirichlet_wh"]) >= 1.0)
                except json.JSONDecodeError:
                    valid_json = False
                    extra_ok = False
            else:
                extra_ok = False
            cli_checks[cmd_name] = {"rc": r.returncode, "valid_json": valid_json, "extra_ok": extra_ok}
            print(f"  [CLI {cmd_name}] rc={r.returncode} valid_json={valid_json} extra_ok={extra_ok}")
            if not (r.returncode == 0 and valid_json and extra_ok):
                print("    stdout:", r.stdout[-300:], "stderr:", r.stderr[-300:])

    all_norm_ok = all(v["ok"] for v in norm_checks.values())
    all_cli_ok = all(v["rc"] == 0 and v["valid_json"] and v["extra_ok"] for v in cli_checks.values())
    verdict = "CORROBORATED" if (all_norm_ok and cpu_ok and all_cli_ok) else "PARTIAL"
    print(f"[V10 Loose-End Closure] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {
        "criterion": "V10",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "norm_matching": norm_checks,
        "cpu_smoke_ok": cpu_ok,
        "cli_checks": cli_checks,
    }


def main() -> None:
    t_all = time.time()
    print(f"=== Suite 4 (V4, V9, V10 — audit-revised) on {torch.cuda.get_device_name(0)} | smr v{smr.__version__} ===")
    v4 = run_v4()
    v9 = run_v9()
    v10 = run_v10()
    out = {
        "suite": "exp_v2_4_res_trf_closure_and_hier_kstar",
        "device": torch.cuda.get_device_name(0),
        "small_matrix_rmt_version": smr.__version__,
        "V4": v4,
        "V9": v9,
        "V10": v10,
        "total_elapsed_sec": time.time() - t_all,
    }
    common.save_json_strict(str(OUT_PATH), out)
    print(f"\nSaved {OUT_PATH} ({out['total_elapsed_sec']:.1f}s total).")
    print("Verdicts:", {k: out[k]["verdict"] for k in ("V4", "V9", "V10")})


if __name__ == "__main__":
    main()
