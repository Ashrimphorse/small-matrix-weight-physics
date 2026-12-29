"""Experiment 3: Static-Execution vs. Dynamic-Reuse Layer-Split Law (P7).

Progressive Layer-k Reset Sweep across ALL 5 architectures (7 architecture-task cells,
N = 10 seeds each, d = 32, exact Kaiming Frobenius norm matching & paired readout seeds):
  1. 4-Layer ReLU MLP (32->32->32->32->1, k in 0..3) — Family A (Polarity)
  2. 4-Layer ReLU MLP (32->32->32->32->1, k in 0..3) — Family B (Z_17)
  3. 5-Layer ReLU MLP (32->32->32->32->32->1, k in 0..4) — Family A
  4. 4-Layer GELU MLP (32->32->32->32->1, k in 0..3) — Family A
  5. 4-Block Pre-RMSNorm ResMLP (W_in + B1..B4, k in 0..5) — Family A
  6. 2-Layer Tiny Transformer (d=32, H=2, d_h=16, k in 0..5 + Attn/FFN ablations) — T1 (Z_17)
  7. 2-Layer Tiny Transformer (d=32, H=2, d_h=16, k in 0..5 + Attn/FFN ablations) — T2 (ContSeq)

For EVERY cell, predicts k*_pred strictly DATA-FREE from independent (B1, B2)
instantiations via self-contained Theorem-4 input-rotation / token-permutation null
(ZERO target B3 access!), tests negative-control (Ortho & Memorizer) k*_pred == 0 rate,
and evaluates Spearman(Z_core(l), marginal_transfer_gain(l)) pooled across all layers.

Outputs: results/exp3_layer_split.json
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common  # noqa: E402
import exp2_cross_architecture as exp2  # noqa: E402
import small_matrix_rmt as smr  # noqa: E402

DEVICE = common.get_device()
OUT_PATH = os.path.join(common.RESULTS_DIR, "exp3_layer_split.json")
N_SEEDS = 10
N_NULL = 16


def _summarize_curve_cell(
    cell_name: str,
    k_labels: List[str],
    layer_labels: List[str],
    static_src: List[List[float]],      # (N, K+1)
    ft_b3: List[List[float]],           # (N, K+1)
    ft_perp: List[List[float]],         # (N, K+1)
    fr_b3: Optional[List[List[float]]], # (N, K+1)
    c_core_same: List[List[float]],     # (N, K)
    z_core_same: List[List[float]],     # (N, K)
    delta_c_same: List[List[float]],    # (N, K)
    k_pred_same: List[int],
    k_cliff_same: List[int],
    k_pred_ortho: List[int],
    k_pred_mem: List[int],
    src_acc_intact: List[float],
    jb_max: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    k_max = len(k_labels) - 1
    ft_arr = np.asarray(ft_b3, dtype=np.float64)     # (N, K+1)
    fp_arr = np.asarray(ft_perp, dtype=np.float64)
    st_arr = np.asarray(static_src, dtype=np.float64)
    mean_ft = ft_arr.mean(axis=0)
    mean_fp = fp_arr.mean(axis=0)
    mean_st = st_arr.mean(axis=0)

    k_emp = int(np.argmax(mean_ft))
    k_pred_med = int(round(float(np.median(k_pred_same))))
    k_pred_mode = int(max(set(k_pred_same), key=k_pred_same.count))

    # Mean-curve gain of k*_emp vs Scratch (k=0) and Keep All (k=K)
    gain_vs_scratch = common.paired_test(ft_arr[:, k_emp].tolist(), ft_arr[:, 0].tolist())
    gain_vs_keepall = common.paired_test(ft_arr[:, k_emp].tolist(), ft_arr[:, k_max].tolist())
    dspec_k_emp = float(mean_ft[k_emp] - mean_fp[k_emp])

    # Per-seed oracle capture ratio: (Acc(k*_pred[s]) - Acc(0)) / (Acc(k*_emp) - Acc(0))
    oracle_den = float(mean_ft[k_emp] - mean_ft[0])
    pred_accs = [float(ft_arr[s, max(0, min(k_max, k_pred_same[s]))]) for s in range(len(k_pred_same))]
    oracle_ratio = float((np.mean(pred_accs) - mean_ft[0]) / oracle_den) if oracle_den > 1e-6 else 1.0
    pred_at_med_ratio = float((mean_ft[k_pred_med] - mean_ft[0]) / oracle_den) if oracle_den > 1e-6 else 1.0

    # Marginal transfer gain per layer l=1..K
    marg = np.diff(ft_arr, axis=1)  # (N, K)
    z_arr = np.asarray(z_core_same, dtype=np.float64)
    dc_arr = np.asarray(delta_c_same, dtype=np.float64)
    c_arr = np.asarray(c_core_same, dtype=np.float64)

    sp_z_marg = common.spearman_pair(z_arr.ravel().tolist(), marg.ravel().tolist())
    sp_dc_marg = common.spearman_pair(dc_arr.ravel().tolist(), marg.ravel().tolist())
    sp_z_marg_means = common.spearman_pair(z_arr.mean(axis=0).tolist(), marg.mean(axis=0).tolist())

    static_max_lt_k = float(np.max(mean_st[:k_max]))
    ortho_fp_rate = float(np.mean([1 if k >= 1 else 0 for k in k_pred_ortho]))
    mem_fp_rate = float(np.mean([1 if k >= 1 else 0 for k in k_pred_mem]))

    print(
        f"  [{cell_name}] src={np.mean(src_acc_intact):.3f} max_static(k<K)={static_max_lt_k:.3f} | "
        f"FT={[round(float(x), 3) for x in mean_ft]} | k_emp={k_emp} k_pred(mode/med)={k_pred_mode}/{k_pred_med} "
        f"| vsScr={gain_vs_scratch['diff_mean']:+.3f} vsAll={gain_vs_keepall['diff_mean']:+.3f} "
        f"(p={gain_vs_keepall['wilcoxon_p']:.2e}) dspec={dspec_k_emp:+.3f} oracle={oracle_ratio:.3f} | "
        f"Z_mean={[round(float(x), 2) for x in z_arr.mean(axis=0)]} | "
        f"rho(Z,marg)={sp_z_marg['rho'] if sp_z_marg['rho'] is not None else float('nan'):.3f} | "
        f"ctrl_FP o={ortho_fp_rate:.2f} m={mem_fp_rate:.2f}"
    )

    out = {
        "cell": cell_name,
        "K_max": k_max,
        "k_labels": k_labels,
        "layer_labels": layer_labels,
        "joint_bayes_max": float(jb_max),
        "source_acc_intact": common.summarize_array(src_acc_intact),
        "static_source_mean_by_k": [float(x) for x in mean_st],
        "static_source_max_below_K": static_max_lt_k,
        "ft_B3_mean_by_k": [float(x) for x in mean_ft],
        "ft_B3_std_by_k": [float(x) for x in ft_arr.std(axis=0, ddof=1)],
        "ft_B3_perp_mean_by_k": [float(x) for x in mean_fp],
        "fr_B3_mean_by_k": None if fr_b3 is None else [float(x) for x in np.asarray(fr_b3).mean(axis=0)],
        "marginal_gain_mean_by_layer": [float(x) for x in marg.mean(axis=0)],
        "C_core_mean_by_layer": [float(x) for x in c_arr.mean(axis=0)],
        "delta_C_mean_by_layer": [float(x) for x in dc_arr.mean(axis=0)],
        "Z_core_mean_by_layer": [float(x) for x in z_arr.mean(axis=0)],
        "k_star_emp": k_emp,
        "k_star_pred_per_seed": [int(x) for x in k_pred_same],
        "k_star_cliff_per_seed": [int(x) for x in k_cliff_same],
        "k_star_pred_mode": k_pred_mode,
        "k_star_pred_median": k_pred_med,
        "k_star_pred_ortho_per_seed": [int(x) for x in k_pred_ortho],
        "k_star_pred_mem_per_seed": [int(x) for x in k_pred_mem],
        "ortho_false_pos_rate": ortho_fp_rate,
        "mem_false_pos_rate": mem_fp_rate,
        "gain_k_emp_vs_scratch": gain_vs_scratch,
        "gain_k_emp_vs_keepall": gain_vs_keepall,
        "delta_spec_at_k_emp": dspec_k_emp,
        "oracle_capture_ratio_per_seed_pred": oracle_ratio,
        "oracle_capture_ratio_at_median_pred": pred_at_med_ratio,
        "spearman_Z_core_vs_marg": sp_z_marg,
        "spearman_delta_C_vs_marg": sp_dc_marg,
        "spearman_Z_mean_vs_marg_mean": sp_z_marg_means,
        "raw_ft_b3": [[float(v) for v in row] for row in ft_b3],
        "raw_z_core": [[float(v) for v in row] for row in z_core_same],
        "raw_delta_c": [[float(v) for v in row] for row in delta_c_same],
        "raw_marginal_gain": [[float(v) for v in row] for row in marg.tolist()],
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Generic MLP Layer-k Reset Runner (4L ReLU A/B, 5L ReLU A, 4L GELU A)
# ---------------------------------------------------------------------------

def _ft_mlp_module(
    model_init: smr.SmallMLP,
    x_few: torch.Tensor,
    y_few: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    k_freeze: Optional[int],
    steps: int,
    lr: float,
    wd: float,
) -> float:
    m = copy.deepcopy(model_init).to(DEVICE)
    if k_freeze is not None:
        for i in range(min(k_freeze, len(m.linears))):
            for p in m.linears[i].parameters():
                p.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    if not params:
        return 0.5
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
        return float(((m(x_te).squeeze(-1) > 0.0).float() == y_te).float().mean().item())


def run_mlp_cell(
    cell_name: str,
    depth: int,
    activation: str,
    family: str,
    seed_base: int,
) -> Dict[str, Any]:
    d = 32
    p = 17
    is_fam_b = (family == "B")
    d_in = 2 * (p - 1) if is_fam_b else d
    n_src_out = 3 if is_fam_b else 2
    k_max = depth - 1
    dims_src = [d_in] + [d] * k_max + [n_src_out]
    dims_tgt = [d_in] + [d] * k_max + [1]

    static_src, ft_b3, ft_perp, fr_b3 = [], [], [], []
    c_same, z_same, dc_same = [], [], []
    kp_same, kc_same, kp_ortho, kp_mem = [], [], [], []
    src_accs, jbs = [], []

    steps_src = 7000 if is_fam_b else 5000
    wd_src = 0.8 if is_fam_b else 0.02
    lr_src = 4e-3 if is_fam_b else 5e-3
    steps_ft = 500 if is_fam_b else 420
    wd_ft = 0.3 if is_fam_b else 0.02
    lr_ft = 5e-3

    for s in range(N_SEEDS):
        if is_fam_b:
            dat = common.make_family_b_seed(d, seed=seed_base + s, p_override=p, src_frac=0.70, few_frac=0.40)
            x_te_ft = torch.tensor(dat["X_few_te"], device=DEVICE)
            bs_src = dat["X_inst"].shape[0]
        else:
            dat = common.make_family_a_seed(d, seed=seed_base + s, n_inst=8000, n_few=280, n_te=3000)
            x_te_ft = torch.tensor(dat["X_te"], device=DEVICE)
            bs_src = 512
        jbs.append(dat["joint_bayes_B3"])

        x_inst = torch.tensor(dat["X_inst"], device=DEVICE).unsqueeze(0)
        y_src = torch.tensor(dat["Y_src_inst"], device=DEVICE).unsqueeze(0)
        x_src_te = torch.tensor(dat["X_te"], device=DEVICE).unsqueeze(0)
        y_src_te = torch.tensor(dat["Y_src_te"], device=DEVICE).unsqueeze(0)

        # PurifyCore
        ws_pc, _ = common.train_batched_mlp(x_inst, y_src, dims_src, activation=activation, steps=steps_src, lr=lr_src, wd=wd_src, batch_size=bs_src, seed=seed_base + 100 + s, device=DEVICE)
        s_acc, _ = common.eval_batched_mlp_acc(ws_pc, None, x_src_te, y_src_te, activation=activation)
        src_accs.append(float(s_acc[0]))
        w_pc_np, _ = common.mlp_tensors_to_np(ws_pc, None, 0)

        # Independent single-constraint models: B1, B2, B2_perp
        y_b1 = y_src[:, :, 0]
        y_b2 = y_src[:, :, 1]
        y_bp = torch.tensor(dat["B2p_inst"], device=DEVICE).unsqueeze(0)
        ws_b1, _ = common.train_batched_mlp(x_inst, y_b1, dims_tgt, activation=activation, steps=steps_src, lr=lr_src, wd=wd_src, batch_size=bs_src, seed=seed_base + 200 + s, device=DEVICE)
        ws_b2, _ = common.train_batched_mlp(x_inst, y_b2, dims_tgt, activation=activation, steps=steps_src, lr=lr_src, wd=wd_src, batch_size=bs_src, seed=seed_base + 300 + s, device=DEVICE)
        ws_bp, _ = common.train_batched_mlp(x_inst, y_bp, dims_tgt, activation=activation, steps=steps_src, lr=lr_src, wd=wd_src, batch_size=bs_src, seed=seed_base + 400 + s, device=DEVICE)

        # Matched-WD random-label memorizer pair
        torch.manual_seed(seed_base + 500 + s)
        n_mem = dat["X_inst"].shape[0] if is_fam_b else 800
        xm_mem = x_inst[:, :n_mem, :]
        ym1 = torch.randint(0, 2, (1, n_mem), device=DEVICE).float()
        ym2 = torch.randint(0, 2, (1, n_mem), device=DEVICE).float()
        ws_m1, _ = common.train_batched_mlp(xm_mem, ym1, dims_tgt, activation=activation, steps=4000, lr=5e-3, wd=0.02, batch_size=n_mem, seed=seed_base + 600 + s, device=DEVICE)
        ws_m2, _ = common.train_batched_mlp(xm_mem, ym2, dims_tgt, activation=activation, steps=4000, lr=5e-3, wd=0.02, batch_size=n_mem, seed=seed_base + 700 + s, device=DEVICE)

        wb1, _ = common.mlp_tensors_to_np(ws_b1, None, 0)
        wb2, _ = common.mlp_tensors_to_np(ws_b2, None, 0)
        wbp, _ = common.mlp_tensors_to_np(ws_bp, None, 0)
        wm1, _ = common.mlp_tensors_to_np(ws_m1, None, 0)
        wm2, _ = common.mlp_tensors_to_np(ws_m2, None, 0)

        # Data-free prediction (ZERO B3 access!)
        ov_s = smr.compute_concept_core_overlap(wb1, wb2, seed=seed_base + 800 + s)
        nl_s = smr.compute_self_contained_overlap_null(wb1, wb2, n_null=N_NULL, seed=seed_base + 900 + s, n_restarts=4)
        pr_s = smr.predict_optimal_reset_layer(ov_s["C_core_per_layer"], nl_s["null_mean_per_layer"], nl_s["null_std_per_layer"])
        c_same.append(ov_s["C_core_per_layer"])
        z_same.append(pr_s["z_core_per_layer"])
        dc_same.append(pr_s["delta_c_per_layer"])
        kp_same.append(pr_s["k_star_pred"])
        kc_same.append(pr_s["k_star_cliff"])

        ov_o = smr.compute_concept_core_overlap(wb1, wbp, seed=seed_base + 1000 + s)
        nl_o = smr.compute_self_contained_overlap_null(wb1, wbp, n_null=N_NULL, seed=seed_base + 1100 + s, n_restarts=4)
        kp_ortho.append(smr.predict_optimal_reset_layer(ov_o["C_core_per_layer"], nl_o["null_mean_per_layer"], nl_o["null_std_per_layer"])["k_star_pred"])

        ov_m = smr.compute_concept_core_overlap(wm1, wm2, seed=seed_base + 1200 + s)
        nl_m = smr.compute_self_contained_overlap_null(wm1, wm2, n_null=N_NULL, seed=seed_base + 1300 + s, n_restarts=4)
        kp_mem.append(smr.predict_optimal_reset_layer(ov_m["C_core_per_layer"], nl_m["null_mean_per_layer"], nl_m["null_std_per_layer"])["k_star_pred"])

        # Layer-k reset sweep on PurifyCore
        m_src = smr.SmallMLP(dims_src, activation=activation, bias=False).to(DEVICE)
        m_src.load_weights(w_pc_np)
        xf = torch.tensor(dat["X_few"], device=DEVICE)
        b3f = torch.tensor(dat["B3_few"], device=DEVICE)
        bpf = torch.tensor(dat["B3p_few"], device=DEVICE)
        b3t = torch.tensor(dat["B3_te"], device=DEVICE)
        bpt = torch.tensor(dat["B3p_te"], device=DEVICE)

        row_st, row_ft, row_fp, row_fr = [], [], [], []
        rseed = seed_base + 1400 + s
        for k in range(k_max + 1):
            # Static source accuracy (keep readout m_src.linears[-1] intact when k == k_max!)
            m_st = copy.deepcopy(m_src)
            if k < k_max:
                smr.apply_layer_k_reset(m_st, k=k, match_kaiming_norm=True, seed=rseed + 100 * k, inplace=True)
            m_st.eval()
            with torch.no_grad():
                st_out = m_st(x_src_te.squeeze(0))
                row_st.append(float(((st_out > 0.0).float() == y_src_te.squeeze(0)).float().mean().item()))

            # Dynamic B3 / B3_perp transfer (fresh paired readout + exact norm-matched weights)
            m_tr = smr.SmallMLP(dims_tgt, activation=activation, bias=False).to(DEVICE)
            tgt_w = [w.copy() for w in w_pc_np[:k_max]] + [
                np.random.default_rng(rseed).standard_normal((1, d)) * math.sqrt(1.0 / d)
            ]
            m_tr.load_weights(tgt_w)
            smr.apply_layer_k_reset(m_tr, k=k, match_kaiming_norm=True, seed=rseed + 100 * k, inplace=True)
            common.match_module_linear_norms(m_tr)

            row_ft.append(_ft_mlp_module(m_tr, xf, b3f, x_te_ft, b3t, k_freeze=None, steps=steps_ft, lr=lr_ft, wd=wd_ft))
            row_fp.append(_ft_mlp_module(m_tr, xf, bpf, x_te_ft, bpt, k_freeze=None, steps=steps_ft, lr=lr_ft, wd=wd_ft))
            row_fr.append(_ft_mlp_module(m_tr, xf, b3f, x_te_ft, b3t, k_freeze=(k if k > 0 else None), steps=steps_ft, lr=lr_ft, wd=wd_ft))

        static_src.append(row_st); ft_b3.append(row_ft); ft_perp.append(row_fp); fr_b3.append(row_fr)

    k_labels = ["Scratch"] + [f"Keep_L1..{k}" if k > 1 else "Keep_L1" for k in range(1, k_max)] + ["Keep_All"]
    layer_labels = [f"L{l}" for l in range(1, k_max + 1)]
    return _summarize_curve_cell(
        cell_name, k_labels, layer_labels, static_src, ft_b3, ft_perp, fr_b3,
        c_same, z_same, dc_same, kp_same, kc_same, kp_ortho, kp_mem, src_accs, max(jbs),
    )


# ---------------------------------------------------------------------------
# 4-Block Pre-RMSNorm ResMLP Layer-k Reset Runner
# ---------------------------------------------------------------------------

def run_resmlp_cell(seed_base: int) -> Dict[str, Any]:
    d = 32
    n_blocks = 4
    k_max = n_blocks + 1  # 5: [W_in, B1, B2, B3, B4]
    static_src, ft_b3, ft_perp, fr_b3 = [], [], [], []
    c_same, z_same, dc_same = [], [], []
    kp_same, kc_same, kp_ortho, kp_mem = [], [], [], []
    src_accs, jbs = [], []

    for s in range(N_SEEDS):
        dat = common.make_family_a_seed(d, seed=seed_base + s, n_inst=8000, n_few=280, n_te=3000)
        jbs.append(dat["joint_bayes_B3"])
        xi = torch.tensor(dat["X_inst"], device=DEVICE).unsqueeze(0)
        ys = torch.tensor(dat["Y_src_inst"], device=DEVICE).unsqueeze(0)
        xst = torch.tensor(dat["X_te"], device=DEVICE).unsqueeze(0)
        yst = torch.tensor(dat["Y_src_te"], device=DEVICE).unsqueeze(0)

        pc_p = exp2.train_batched_resmlp(xi, ys, d, d, d, 2, n_blocks=n_blocks, steps=4500, lr=4e-3, wd=2e-2, seed=seed_base + 100 + s)
        m_pc = exp2.batched_resmlp_to_module(pc_p, 0)
        src_accs.append(exp2.eval_resmlp_acc(m_pc, xst.squeeze(0), yst.squeeze(0)))

        b1_p = exp2.train_batched_resmlp(xi, ys[:, :, 0], d, d, d, 1, n_blocks=n_blocks, steps=4500, lr=4e-3, wd=2e-2, seed=seed_base + 200 + s)
        b2_p = exp2.train_batched_resmlp(xi, ys[:, :, 1], d, d, d, 1, n_blocks=n_blocks, steps=4500, lr=4e-3, wd=2e-2, seed=seed_base + 300 + s)
        ybp = torch.tensor(dat["B2p_inst"], device=DEVICE).unsqueeze(0)
        bp_p = exp2.train_batched_resmlp(xi, ybp, d, d, d, 1, n_blocks=n_blocks, steps=4500, lr=4e-3, wd=2e-2, seed=seed_base + 400 + s)

        torch.manual_seed(seed_base + 500 + s)
        xm = xi[:, :800, :]
        ym1 = torch.randint(0, 2, (1, 800), device=DEVICE).float()
        ym2 = torch.randint(0, 2, (1, 800), device=DEVICE).float()
        m1_p = exp2.train_batched_resmlp(xm, ym1, d, d, d, 1, n_blocks=n_blocks, steps=4000, lr=4e-3, wd=2e-2, batch_size=800, seed=seed_base + 600 + s)
        m2_p = exp2.train_batched_resmlp(xm, ym2, d, d, d, 1, n_blocks=n_blocks, steps=4000, lr=4e-3, wd=2e-2, batch_size=800, seed=seed_base + 700 + s)

        mb1 = exp2.batched_resmlp_to_module(b1_p, 0)
        mb2 = exp2.batched_resmlp_to_module(b2_p, 0)
        mbp = exp2.batched_resmlp_to_module(bp_p, 0)
        mm1 = exp2.batched_resmlp_to_module(m1_p, 0)
        mm2 = exp2.batched_resmlp_to_module(m2_p, 0)

        # Data-free prediction
        ov_s = smr.compute_component_overlap_resmlp(mb1, mb2, seed=seed_base + 800 + s)
        nl_s = smr.compute_self_contained_overlap_null(mb1, mb2, n_null=N_NULL, seed=seed_base + 900 + s, n_restarts=4)
        pr_s = smr.predict_optimal_reset_layer(ov_s["C_core_per_layer"], nl_s["null_mean_per_layer"], nl_s["null_std_per_layer"])
        c_same.append(ov_s["C_core_per_layer"]); z_same.append(pr_s["z_core_per_layer"]); dc_same.append(pr_s["delta_c_per_layer"])
        kp_same.append(pr_s["k_star_pred"]); kc_same.append(pr_s["k_star_cliff"])

        ov_o = smr.compute_component_overlap_resmlp(mb1, mbp, seed=seed_base + 1000 + s)
        nl_o = smr.compute_self_contained_overlap_null(mb1, mbp, n_null=N_NULL, seed=seed_base + 1100 + s, n_restarts=4)
        kp_ortho.append(smr.predict_optimal_reset_layer(ov_o["C_core_per_layer"], nl_o["null_mean_per_layer"], nl_o["null_std_per_layer"])["k_star_pred"])

        ov_m = smr.compute_component_overlap_resmlp(mm1, mm2, seed=seed_base + 1200 + s)
        nl_m = smr.compute_self_contained_overlap_null(mm1, mm2, n_null=N_NULL, seed=seed_base + 1300 + s, n_restarts=4)
        kp_mem.append(smr.predict_optimal_reset_layer(ov_m["C_core_per_layer"], nl_m["null_mean_per_layer"], nl_m["null_std_per_layer"])["k_star_pred"])

        xf = torch.tensor(dat["X_few"], device=DEVICE)
        b3f = torch.tensor(dat["B3_few"], device=DEVICE)
        bpf = torch.tensor(dat["B3p_few"], device=DEVICE)
        xt = torch.tensor(dat["X_te"], device=DEVICE)
        b3t = torch.tensor(dat["B3_te"], device=DEVICE)
        bpt = torch.tensor(dat["B3p_te"], device=DEVICE)
        rseed = seed_base + 1400 + s

        row_st, row_ft, row_fp, row_fr = [], [], [], []
        for k in range(k_max + 1):
            m_st = copy.deepcopy(m_pc)
            if k < k_max:
                saved_out = m_st.out_proj.weight.detach().clone()
                smr.apply_layer_k_reset(m_st, k=k, match_kaiming_norm=True, seed=rseed + 100 * k, inplace=True)
                with torch.no_grad():
                    m_st.out_proj.weight.copy_(saved_out)
            row_st.append(exp2.eval_resmlp_acc(m_st, xst.squeeze(0), yst.squeeze(0)))

            m_tr = smr.SmallResMLP(d, d, 1, n_blocks=n_blocks, d_hidden=d, activation="relu", bias=False, norm_affine=False, use_final_norm=True).to(DEVICE)
            bd = m_pc.extract_weight_blocks()
            bd["W_out"] = np.random.default_rng(rseed).standard_normal((1, d)) * math.sqrt(1.0 / d)
            m_tr.load_weight_blocks(bd)
            smr.apply_layer_k_reset(m_tr, k=k, match_kaiming_norm=True, seed=rseed + 100 * k, inplace=True)
            common.match_module_linear_norms(m_tr)

            def _ft_res(m_base: smr.SmallResMLP, yf_t: torch.Tensor, yt_t: torch.Tensor, freeze_k: Optional[int]) -> float:
                mm = copy.deepcopy(m_base).to(DEVICE)
                if freeze_k is not None:
                    if freeze_k >= 1:
                        for p in mm.in_proj.parameters(): p.requires_grad_(False)
                    for bi in range(max(0, freeze_k - 1)):
                        for p in mm.blocks[bi].parameters(): p.requires_grad_(False)
                opt = torch.optim.AdamW([p for p in mm.parameters() if p.requires_grad], lr=4e-3, weight_decay=2e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=450, eta_min=8e-4)
                for _ in range(450):
                    loss = F.binary_cross_entropy_with_logits(mm(xf).squeeze(-1), yf_t)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                return exp2.eval_resmlp_acc(mm, xt, yt_t)

            row_ft.append(_ft_res(m_tr, b3f, b3t, None))
            row_fp.append(_ft_res(m_tr, bpf, bpt, None))
            row_fr.append(_ft_res(m_tr, b3f, b3t, k if k > 0 else None))
        static_src.append(row_st); ft_b3.append(row_ft); ft_perp.append(row_fp); fr_b3.append(row_fr)

    return _summarize_curve_cell(
        "ResMLP_4Blk_FamA",
        ["Scratch", "Keep_Win", "Keep_Win+B1", "Keep_Win+B1..2", "Keep_Win+B1..3", "Keep_All"],
        ["W_in", "Blk1", "Blk2", "Blk3", "Blk4"],
        static_src, ft_b3, ft_perp, fr_b3,
        c_same, z_same, dc_same, kp_same, kc_same, kp_ortho, kp_mem, src_accs, max(jbs),
    )


# ---------------------------------------------------------------------------
# 2-Layer Tiny Transformer Component-Wise Layer-k Reset Runner (T1 & T2)
# ---------------------------------------------------------------------------

def run_transformer_cell(task: str, seed_base: int) -> Dict[str, Any]:
    is_t1 = (task == "T1_Z17")
    p = 17
    seq_len = 2 if is_t1 else 4
    d_in_cont = None if is_t1 else 16
    n_src_out = 3 if is_t1 else 2
    v_sz = p if is_t1 else 16
    k_max = 5  # [Emb, L1_Attn, L1_FFN, L2_Attn, L2_FFN]
    ordered = ["emb", "l1_attn", "l1_ffn", "l2_attn", "l2_ffn"]

    static_src, ft_b3, ft_perp = [], [], []
    attn_only_b3, ffn_only_b3 = [], []
    c_same, z_same, dc_same = [], [], []
    kp_same, kc_same, kp_ortho, kp_mem = [], [], [], []
    src_accs, jbs = [], []

    for s in range(N_SEEDS):
        if is_t1:
            dat = common.make_family_b_seed(32, seed=seed_base + s, p_override=p, src_frac=0.75, few_frac=0.35)
            xi = torch.tensor(dat["tokens_inst"], dtype=torch.long, device=DEVICE).unsqueeze(0)
            xst = torch.tensor(dat["tokens_te"], dtype=torch.long, device=DEVICE).unsqueeze(0)
            xf_np, xt_np = dat["tokens_few"], dat["tokens_few_te"]
            bs_src, steps_src, wd_src, wd_ft = int(xi.shape[1]), 6000, 0.35, 0.30
        else:
            dat = common.make_task_t2_sequence_seed(seed=seed_base + s, seq_len=4, d_in=16, r_sub=4, n_inst=8000, n_few=400, n_te=3000)
            xi = torch.tensor(dat["X_inst"], dtype=torch.float32, device=DEVICE).unsqueeze(0)
            xst = torch.tensor(dat["X_te"], dtype=torch.float32, device=DEVICE).unsqueeze(0)
            xf_np, xt_np = dat["X_few"], dat["X_te"]
            bs_src, steps_src, wd_src, wd_ft = 512, 4500, 0.02, 0.02
        jbs.append(dat["joint_bayes_B3"])
        ys = torch.tensor(dat["Y_src_inst"], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        yst = torch.tensor(dat["Y_src_te"], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        ybp = torch.tensor(dat["B2p_inst"], dtype=torch.float32, device=DEVICE).unsqueeze(0)

        pc_p = exp2.train_batched_transformer(xi, ys, 32, 2, 2, 32, n_src_out, seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont, steps=steps_src, lr=4e-3, wd=wd_src, batch_size=bs_src, seed=seed_base + 100 + s)
        m_pc, wi_pc = exp2.batched_transformer_to_module(pc_p, 0)
        src_accs.append(exp2.eval_transformer_acc(m_pc, xst.squeeze(0), yst.squeeze(0), w_in_np=wi_pc))

        b1_p = exp2.train_batched_transformer(xi, ys[:, :, 0], 32, 2, 2, 32, 1, seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont, steps=steps_src, lr=4e-3, wd=wd_src, batch_size=bs_src, seed=seed_base + 200 + s)
        b2_p = exp2.train_batched_transformer(xi, ys[:, :, 1], 32, 2, 2, 32, 1, seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont, steps=steps_src, lr=4e-3, wd=wd_src, batch_size=bs_src, seed=seed_base + 300 + s)
        bp_p = exp2.train_batched_transformer(xi, ybp, 32, 2, 2, 32, 1, seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont, steps=steps_src, lr=4e-3, wd=wd_src, batch_size=bs_src, seed=seed_base + 400 + s)

        torch.manual_seed(seed_base + 500 + s)
        n_mem = int(xi.shape[1]) if is_t1 else 800
        xm = xi[:, :n_mem]
        ym1 = torch.randint(0, 2, (1, n_mem), device=DEVICE).float()
        ym2 = torch.randint(0, 2, (1, n_mem), device=DEVICE).float()
        m1_p = exp2.train_batched_transformer(xm, ym1, 32, 2, 2, 32, 1, seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont, steps=4000, lr=4e-3, wd=0.02, batch_size=n_mem, seed=seed_base + 600 + s)
        m2_p = exp2.train_batched_transformer(xm, ym2, 32, 2, 2, 32, 1, seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont, steps=4000, lr=4e-3, wd=0.02, batch_size=n_mem, seed=seed_base + 700 + s)

        mb1, _ = exp2.batched_transformer_to_module(b1_p, 0)
        mb2, _ = exp2.batched_transformer_to_module(b2_p, 0)
        mbp, _ = exp2.batched_transformer_to_module(bp_p, 0)
        mm1, _ = exp2.batched_transformer_to_module(m1_p, 0)
        mm2, _ = exp2.batched_transformer_to_module(m2_p, 0)

        def _pred_pair(ma: smr.SmallTransformer, mb: smr.SmallTransformer, pseed: int) -> Dict[str, Any]:
            ov = smr.compute_component_overlap_transformer(ma, mb, seed=pseed)
            if is_t1:
                nl = smr.compute_self_contained_overlap_null(ma, mb, n_null=N_NULL, seed=pseed + 37, n_restarts=4)
            else:
                nl = common.compute_continuous_transformer_overlap_null(
                    ma.extract_weight_blocks(), mb.extract_weight_blocks(), n_null=N_NULL, seed=pseed + 37, n_restarts=4
                )
            pr = smr.predict_optimal_reset_layer(ov["C_core_per_layer"], nl["null_mean_per_layer"], nl["null_std_per_layer"])
            return {"ov": ov, "pr": pr}

        ps = _pred_pair(mb1, mb2, seed_base + 800 + s)
        po = _pred_pair(mb1, mbp, seed_base + 1000 + s)
        pm = _pred_pair(mm1, mm2, seed_base + 1200 + s)
        c_same.append(ps["ov"]["C_core_per_layer"])
        z_same.append(ps["pr"]["z_core_per_layer"])
        dc_same.append(ps["pr"]["delta_c_per_layer"])
        kp_same.append(ps["pr"]["k_star_pred"])
        kc_same.append(ps["pr"]["k_star_cliff"])
        kp_ortho.append(po["pr"]["k_star_pred"])
        kp_mem.append(pm["pr"]["k_star_pred"])

        rseed = seed_base + 1400 + s

        def _ft_keep(keep_set: set, yf_np: np.ndarray, yt_np: np.ndarray, st_k: int) -> float:
            torch.manual_seed(rseed + st_k)
            m = smr.SmallTransformer(
                vocab_size=v_sz, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=1,
                max_seq_len=seq_len, activation="relu", bias=False, norm_affine=False,
                causal=False, pool="mean", use_pos_embed=True, use_final_norm=True,
            ).to(DEVICE)
            bd = m_pc.extract_weight_blocks()
            bd["W_head"] = np.random.default_rng(rseed).standard_normal((1, 32)) * math.sqrt(1.0 / 32)
            m.load_weight_blocks(bd)
            smr.apply_layer_k_reset(m, k=0, match_kaiming_norm=True, seed=rseed + st_k, inplace=True, keep_components=keep_set)
            common.match_module_linear_norms(m)
            wi_p = None
            if not is_t1:
                if "emb" in keep_set:
                    wi_p = torch.tensor(wi_pc, dtype=torch.float32, device=DEVICE, requires_grad=True)
                else:
                    wi_init = torch.randn(32, 16, device=DEVICE) * math.sqrt(2.0 / 16)
                    wi_init.mul_(math.sqrt(64.0) / torch.linalg.norm(wi_init, ord="fro").clamp_min(1e-12))
                    wi_p = wi_init.requires_grad_(True)
            params = list(m.parameters()) + ([wi_p] if wi_p is not None else [])
            xf_t = torch.tensor(xf_np, dtype=(torch.long if is_t1 else torch.float32), device=DEVICE)
            xt_t = torch.tensor(xt_np, dtype=(torch.long if is_t1 else torch.float32), device=DEVICE)
            yf_t = torch.tensor(yf_np, dtype=torch.float32, device=DEVICE)
            yt_t = torch.tensor(yt_np, dtype=torch.float32, device=DEVICE)
            opt = torch.optim.AdamW(params, lr=4e-3, weight_decay=wd_ft)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400, eta_min=8e-4)
            for _ in range(400):
                out = m(xf_t).squeeze(-1) if is_t1 else m.forward_embeddings(torch.matmul(xf_t, wi_p.T), add_pos_embed=True).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(out, yf_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            with torch.no_grad():
                to = m(xt_t).squeeze(-1) if is_t1 else m.forward_embeddings(torch.matmul(xt_t, wi_p.T), add_pos_embed=True).squeeze(-1)
                return float(((to > 0.0).float() == yt_t).float().mean().item())

        row_st, row_ft, row_fp = [], [], []
        for k in range(k_max + 1):
            ks_static = set(ordered[:k]) | {"head"}
            m_st = copy.deepcopy(m_pc)
            if k < k_max:
                smr.apply_layer_k_reset(m_st, k=k, match_kaiming_norm=True, seed=rseed + 100 * k, inplace=True, keep_components=ks_static)
            wi_st = wi_pc if (is_t1 or k >= 1) else (np.random.default_rng(rseed + 100 * k).standard_normal((32, 16)) * math.sqrt(2.0 / 16))
            row_st.append(exp2.eval_transformer_acc(m_st, xst.squeeze(0), yst.squeeze(0), w_in_np=(None if is_t1 else wi_st)))

            ks_tr = set(ordered[:k])
            row_ft.append(_ft_keep(ks_tr, dat["B3_few"], dat["B3_te"], 100 * k))
            row_fp.append(_ft_keep(ks_tr, dat["B3p_few"], dat["B3p_te"], 100 * k))

        attn_only_b3.append(_ft_keep({"emb", "l1_attn", "l2_attn"}, dat["B3_few"], dat["B3_te"], 901))
        ffn_only_b3.append(_ft_keep({"emb", "l1_ffn", "l2_ffn"}, dat["B3_few"], dat["B3_te"], 902))
        static_src.append(row_st); ft_b3.append(row_ft); ft_perp.append(row_fp)

    return _summarize_curve_cell(
        f"Transformer_2L_{task}",
        ["Scratch", "Keep_Emb", "Keep_Emb+L1A", "Keep_Emb+L1", "Keep_Emb+L1+L2A", "Keep_All"],
        ["Emb", "L1_Attn", "L1_FFN", "L2_Attn", "L2_FFN"],
        static_src, ft_b3, ft_perp, None,
        c_same, z_same, dc_same, kp_same, kc_same, kp_ortho, kp_mem, src_accs, max(jbs),
        extra={
            "component_ablations": {
                "attn_only_B3_acc": common.summarize_array(attn_only_b3),
                "ffn_only_B3_acc": common.summarize_array(ffn_only_b3),
                "attn_minus_ffn": common.paired_test(attn_only_b3, ffn_only_b3),
            }
        },
    )


def main() -> None:
    t_all = time.time()
    print(f"=== Experiment 3: Law 6 Layer-Split & Data-Free k* (P7) on {torch.cuda.get_device_name(0)} ===")
    cells = {
        "MLP_4L_ReLU_FamA": run_mlp_cell("MLP_4L_ReLU_FamA", 4, "relu", "A", seed_base=91000),
        "MLP_4L_ReLU_FamB_Z17": run_mlp_cell("MLP_4L_ReLU_FamB_Z17", 4, "relu", "B", seed_base=92000),
        "MLP_5L_ReLU_FamA": run_mlp_cell("MLP_5L_ReLU_FamA", 5, "relu", "A", seed_base=93000),
        "MLP_4L_GELU_FamA": run_mlp_cell("MLP_4L_GELU_FamA", 4, "gelu", "A", seed_base=94000),
        "ResMLP_4Blk_FamA": run_resmlp_cell(seed_base=95000),
        "Transformer_2L_T1_Z17": run_transformer_cell("T1_Z17", seed_base=96000),
        "Transformer_2L_T2_ContSeq": run_transformer_cell("T2_ContSeq", seed_base=97000),
    }

    # Global pooled Spearman(Z_core(l), marginal_transfer_gain(l))
    all_z, all_dc, all_m = [], [], []
    deep_z, deep_m = [], []
    n_cells = len(cells)
    n_interior = 0
    n_match_pm1 = 0
    n_exact = 0
    n_keepall_max = 0
    n_miss_ge2 = 0
    oracle_ratios = []
    ortho_fps, mem_fps = [], []

    for ck, cv in cells.items():
        rz = np.asarray(cv["raw_z_core"], dtype=np.float64)
        rdc = np.asarray(cv["raw_delta_c"], dtype=np.float64)
        rm = np.asarray(cv["raw_marginal_gain"], dtype=np.float64)
        all_z.extend(rz.ravel().tolist())
        all_dc.extend(rdc.ravel().tolist())
        all_m.extend(rm.ravel().tolist())
        if cv["K_max"] >= 3:
            deep_z.extend(rz.ravel().tolist())
            deep_m.extend(rm.ravel().tolist())

        ke = cv["k_star_emp"]
        kp = cv["k_star_pred_median"]
        if ke == cv["K_max"]:
            n_keepall_max += 1
        elif (
            1 <= ke < cv["K_max"]
            and cv["gain_k_emp_vs_scratch"]["diff_mean"] >= 0.10
            and cv["gain_k_emp_vs_keepall"]["diff_mean"] >= 0.025
            and cv["gain_k_emp_vs_keepall"]["wilcoxon_p"] < 0.01
            and cv["delta_spec_at_k_emp"] >= 0.10
        ):
            n_interior += 1
        if abs(kp - ke) <= 1:
            n_match_pm1 += 1
        if kp == ke:
            n_exact += 1
        if abs(kp - ke) >= 2:
            n_miss_ge2 += 1
        oracle_ratios.append(cv["oracle_capture_ratio_at_median_pred"])
        ortho_fps.append(cv["ortho_false_pos_rate"])
        mem_fps.append(cv["mem_false_pos_rate"])

    pooled_sp_z = common.spearman_pair(all_z, all_m)
    pooled_sp_dc = common.spearman_pair(all_dc, all_m)
    deep_sp_z = common.spearman_pair(deep_z, deep_m)
    mean_oracle = float(np.mean(oracle_ratios))
    ctrl_zero_rate = float(1.0 - np.mean(ortho_fps + mem_fps))

    p7_pass = (
        n_interior >= 4
        and n_match_pm1 >= (n_cells - 1)
        and n_exact >= 3
        and mean_oracle >= 0.90
        and ctrl_zero_rate >= 0.85
        and pooled_sp_z["rho"] is not None
        and pooled_sp_z["rho"] > 0.65
        and pooled_sp_z["p"] < 0.001
    )
    p7_kill = (
        n_keepall_max >= 4
        or n_miss_ge2 >= 3
        or (pooled_sp_z["rho"] is not None and pooled_sp_z["rho"] < 0.40)
        or (1.0 - ctrl_zero_rate) > 0.30
    )
    verdict = "REFUTED" if p7_kill else ("CORROBORATED" if p7_pass else "PARTIAL")

    print(
        f"\n[Exp 3 / P7 SUMMARY] interior={n_interior}/{n_cells} exact={n_exact}/{n_cells} pm1={n_match_pm1}/{n_cells} "
        f"keepall_max={n_keepall_max}/{n_cells} oracle={mean_oracle:.3f} ctrl_k0={ctrl_zero_rate:.3f} | "
        f"pooled rho(Z,marg)={pooled_sp_z['rho']:.3f} (p={pooled_sp_z['p']:.2e}) -> {verdict}"
    )
    out = {
        "experiment": "exp3_layer_split_law",
        "prediction": "P7",
        "verdict": verdict,
        "device": torch.cuda.get_device_name(0),
        "small_matrix_rmt_version": smr.__version__,
        "n_seeds": N_SEEDS,
        "n_null_surrogates": N_NULL,
        "total_elapsed_sec": time.time() - t_all,
        "aggregate_metrics": {
            "n_cells": n_cells,
            "n_interior_strict_pass": n_interior,
            "n_keepall_is_max": n_keepall_max,
            "n_k_star_exact_match": n_exact,
            "n_k_star_within_pm1": n_match_pm1,
            "n_k_star_miss_ge2": n_miss_ge2,
            "mean_oracle_capture_ratio": mean_oracle,
            "control_predicts_zero_rate": ctrl_zero_rate,
            "ortho_false_pos_rate_mean": float(np.mean(ortho_fps)),
            "mem_false_pos_rate_mean": float(np.mean(mem_fps)),
            "pooled_spearman_Z_core_vs_marg": pooled_sp_z,
            "pooled_spearman_delta_C_vs_marg": pooled_sp_dc,
            "deep_Kge3_spearman_Z_core_vs_marg": deep_sp_z,
        },
        "cells": cells,
    }
    common.save_json_strict(OUT_PATH, out)
    print(f"Saved {OUT_PATH} ({out['total_elapsed_sec']:.1f}s total).")


if __name__ == "__main__":
    main()
