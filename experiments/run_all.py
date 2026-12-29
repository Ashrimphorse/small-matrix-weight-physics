"""Sequential runner & master scorecard builder for the verification experiment suite.

Runs exp1_loophole_closures.py, exp2_cross_architecture.py, and exp3_layer_split_law.py
strictly sequentially on CUDA (never concurrent!), verifies exit code 0 + JSON validity
(allow_nan=False), and writes results/master_summary.json combining Stage 2 baseline
continuity with all core validation pre-registered criteria (C1-C4, X1-X4, P7).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common  # noqa: E402
import small_matrix_rmt as smr  # noqa: E402


def _run_script(script_name: str) -> float:
    path = os.path.join(SCRIPT_DIR, script_name)
    t0 = time.time()
    print(f"\n==================== Running {script_name} ====================", flush=True)
    proc = subprocess.run([sys.executable, "-u", path], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{script_name} exited with code {proc.returncode}")
    dt = time.time() - t0
    print(f"==================== Finished {script_name} in {dt:.1f}s ====================", flush=True)
    return dt


def build_master_summary(elapsed_map: Dict[str, float]) -> Dict[str, Any]:
    s2_path = os.path.join(common.RESULTS_DIR, "stage2_baseline_scorecard.json")
    e1_path = os.path.join(common.RESULTS_DIR, "exp1_loopholes.json")
    e2_path = os.path.join(common.RESULTS_DIR, "exp2_cross_arch.json")
    e3_path = os.path.join(common.RESULTS_DIR, "exp3_layer_split.json")

    with open(s2_path, "r", encoding="utf-8") as f:
        s2 = json.load(f)
    with open(e1_path, "r", encoding="utf-8") as f:
        e1 = json.load(f)
    with open(e2_path, "r", encoding="utf-8") as f:
        e2 = json.load(f)
    with open(e3_path, "r", encoding="utf-8") as f:
        e3 = json.load(f)

    verdicts = {
        "C1": e1["exp1a_C1"]["verdict"],
        "C2": e1["exp1b_C2"]["verdict"],
        "C3": e1["exp1c_C3"]["verdict"],
        "C4": e1["exp1d_C4"]["verdict"],
        "X1": e2["exp2a_X1"]["verdict"],
        "X2": e2["exp2b_X2"]["verdict"],
        "X3": e2["exp2c_X3"]["verdict"],
        "X4": e2["exp2d_X4"]["verdict"],
        "P7": e3["verdict"],
    }
    tally: Dict[str, int] = {}
    for v in verdicts.values():
        tally[v] = tally.get(v, 0) + 1

    stage2_verdicts = {k: v.get("strict_verdict") for k, v in s2.get("predictions", {}).items()}

    # Concise headline metrics dictionary for downstream docs/figures
    headlines = {
        "C1_P1_simpsons_closure": {
            "verdict": verdicts["C1"],
            "d16_iso_PR_mult": e1["exp1a_C1"]["widths"]["d16"]["iso_accuracy_compression"]["PR_ratio_mult_tiny_over_wide_iso"],
            "d32_iso_PR_mult": e1["exp1a_C1"]["widths"]["d32"]["iso_accuracy_compression"]["PR_ratio_mult_tiny_over_wide_iso"],
            "d16_sparsity_rho_p_k2": e1["exp1a_C1"]["widths"]["d16"]["sparsity_sweep_fixed_K"]["correlations"]["spearman_p_active_kappa2"],
            "d32_sparsity_rho_p_k2": e1["exp1a_C1"]["widths"]["d32"]["sparsity_sweep_fixed_K"]["correlations"]["spearman_p_active_kappa2"],
            "d16_K_sweep_rho_K_k2": e1["exp1a_C1"]["widths"]["d16"]["K_sweep_ge_half_d"]["correlations"]["spearman_K_w2_kappa2"],
            "d32_K_sweep_rho_K_k2": e1["exp1a_C1"]["widths"]["d32"]["K_sweep_ge_half_d"]["correlations"]["spearman_K_w2_kappa2"],
        },
        "C2_rho1_mem_stress": {
            "verdict": verdicts["C2"],
            "stress_real_fnl_lt_090": e1["exp1b_C2"]["stress_real_fnl_lt_090_at_rho45"],
            "single_ckpt_survives": e1["exp1b_C2"]["single_ckpt_survives_ge_090"],
            "multi_inst_survives": e1["exp1b_C2"]["multi_inst_survives_ge_090"],
            "cells": {
                ck: {
                    "F_NL_mean": cv["gen_summary"]["m4_F_NL"]["mean"],
                    "Z_align_auroc": cv["single_ckpt_aurocs_gen_vs_mem"]["m3_Z_align_max"]["auroc"],
                    "path_norm_auroc_raw": cv["single_ckpt_aurocs_gen_vs_mem"]["canon_scale_product"]["auroc"],
                    "path_norm_auroc": 1.0 - cv["single_ckpt_aurocs_gen_vs_mem"]["canon_scale_product"]["auroc"],
                    "C1_same_vs_ortho": cv["multi_inst_aurocs"]["C_core_layer1_same_vs_ortho"]["auroc"],
                    "C1_same_vs_mem": cv["multi_inst_aurocs"]["C_core_layer1_same_vs_mem"]["auroc"],
                }
                for ck, cv in e1["exp1b_C2"]["cells"].items()
            },
        },
        "C3_S_struct_and_Z_align_min": {
            "verdict": verdicts["C3"],
            "d16_S_struct_p5a_auroc": e1["exp1c_C3"]["blind_pool"]["d16"]["p5a_aurocs"]["S_struct"]["auroc"],
            "d16_S_struct_p5a_f1": e1["exp1c_C3"]["blind_pool"]["d16"]["s_struct_macro_f1_050_p5a"]["macro_f1"],
            "d16_legacy_p5a_auroc": e1["exp1c_C3"]["blind_pool"]["d16"]["p5a_aurocs"]["legacy_table2_score"]["auroc"],
            "d16_mixed_deg23_fn": e1["exp1c_C3"]["blind_pool"]["d16"]["mixed_deg23_fn_s_struct"],
            "d32_S_struct_p5a_auroc": e1["exp1c_C3"]["blind_pool"]["d32"]["p5a_aurocs"]["S_struct"]["auroc"],
            "d32_S_struct_p5a_f1": e1["exp1c_C3"]["blind_pool"]["d32"]["s_struct_macro_f1_050_p5a"]["macro_f1"],
            "d32_legacy_p5a_auroc": e1["exp1c_C3"]["blind_pool"]["d32"]["p5a_aurocs"]["legacy_table2_score"]["auroc"],
            "d32_mixed_deg23_fn": e1["exp1c_C3"]["blind_pool"]["d32"]["mixed_deg23_fn_s_struct"],
            "g8_single_interface": {
                gk: {
                    "Z_min_auroc": gv["auroc_Z_align_min"]["auroc"],
                    "Z_max_auroc": gv["auroc_Z_align_max"]["auroc"],
                    "S_struct_drop": gv["S_struct_drop"],
                }
                for gk, gv in e1["exp1c_C3"]["g8_single_interface"].items()
            },
        },
        "C4_grokked_Zp_and_speedup": {
            "verdict": verdicts["C4"],
            "pclass_ok": e1["exp1d_C4"]["pclass_ok"],
            "bit1_ok": e1["exp1d_C4"]["bit1_ok"],
            "speedup_ok": e1["exp1d_C4"]["speedup_ok"],
            "p4_accs": {k: v["intact_test_acc"]["mean"] for k, v in e1["exp1d_C4"]["p4_grokked_closure"].items()},
            "speedups": {
                k: {
                    "tau55_PC": v["arms"]["PurifyCore"]["thresholds"]["tau55"],
                    "tau65_PC": v["arms"]["PurifyCore"]["thresholds"]["tau65"],
                    "tau55_L1": v["arms"]["Layer1_Only"]["thresholds"]["tau55"],
                    "tau65_L1": v["arms"]["Layer1_Only"]["thresholds"]["tau65"],
                    "tau55_Scr": v["arms"]["Scratch"]["thresholds"]["tau55"],
                    "tau65_Scr": v["arms"]["Scratch"]["thresholds"]["tau65"],
                }
                for k, v in e1["exp1d_C4"]["family_b_above_chance_speedup"].items()
            },
        },
        "X1_smooth_and_biased_relu": {
            "verdict": verdicts["X1"],
            "variants": {
                vn: {
                    "rbend_mult": vv["p2_rbend_mult"],
                    "gauge_max_diff": vv["gauge_max_diff"],
                    "PC_minus_Scr": vv["pc_vs_scratch"]["diff_mean"],
                    "PC_delta_spec": vv["pc_delta_spec"],
                }
                for vn, vv in e2["exp2a_X1"]["variants"].items()
            },
        },
        "X2_deep_4L_5L_mlps": {
            "verdict": verdicts["X2"],
            "configs": {
                cn: {
                    "acc": cv["intact_test_acc"]["mean"],
                    "gauge_max_diff": cv["gauge_max_diff"],
                    "mem_Zmin_auroc": cv["mem_separation"]["m3_Z_align_min"]["auroc"],
                    "mem_Zrms_auroc": cv["mem_separation"]["m3_Z_align_RMS"]["auroc"],
                }
                for cn, cv in e2["exp2b_X2"]["configs"].items()
            },
        },
        "X3_resmlp_4blk": {
            "verdict": verdicts["X3"],
            "acc": e2["exp2c_X3"]["intact_test_acc"]["mean"],
            "gauge_max_diffs": e2["exp2c_X3"]["gauge_max_diffs"],
            "PC_minus_Scr": e2["exp2c_X3"]["pc_vs_scratch"]["diff_mean"],
            "PC_delta_spec": e2["exp2c_X3"]["pc_delta_spec"],
        },
        "X4_transformer_2L": {
            "verdict": verdicts["X4"],
            "T1_Z17": {
                "tiny_acc": e2["exp2d_X4"]["T1_Z17"]["tiny_test_acc"]["mean"],
                "wide_acc": e2["exp2d_X4"]["T1_Z17"]["wide_test_acc"]["mean"],
                "PR_qk_t_vs_w": [e2["exp2d_X4"]["T1_Z17"]["tiny_PR_qk_mean"], e2["exp2d_X4"]["T1_Z17"]["wide_PR_qk_mean"]],
                "PR_vo_t_vs_w": [e2["exp2d_X4"]["T1_Z17"]["tiny_PR_vo_mean"], e2["exp2d_X4"]["T1_Z17"]["wide_PR_vo_mean"]],
                "gauge_local_max": e2["exp2d_X4"]["T1_Z17"]["gauge_GL_SH_FFN_max_diff"],
                "gauge_Qres_max": e2["exp2d_X4"]["T1_Z17"]["gauge_full_Qres_max_diff"],
                "PC_minus_Scr": e2["exp2d_X4"]["T1_Z17"]["pc_vs_scratch"]["diff_mean"],
                "PC_delta_spec": e2["exp2d_X4"]["T1_Z17"]["pc_delta_spec"],
            },
            "T2_ContSeq": {
                "tiny_acc": e2["exp2d_X4"]["T2_ContSeq"]["tiny_test_acc"]["mean"],
                "wide_acc": e2["exp2d_X4"]["T2_ContSeq"]["wide_test_acc"]["mean"],
                "PR_qk_t_vs_w": [e2["exp2d_X4"]["T2_ContSeq"]["tiny_PR_qk_mean"], e2["exp2d_X4"]["T2_ContSeq"]["wide_PR_qk_mean"]],
                "PR_vo_t_vs_w": [e2["exp2d_X4"]["T2_ContSeq"]["tiny_PR_vo_mean"], e2["exp2d_X4"]["T2_ContSeq"]["wide_PR_vo_mean"]],
                "gauge_local_max": e2["exp2d_X4"]["T2_ContSeq"]["gauge_GL_SH_FFN_max_diff"],
                "gauge_Qres_max": e2["exp2d_X4"]["T2_ContSeq"]["gauge_full_Qres_max_diff"],
                "PC_minus_Scr": e2["exp2d_X4"]["T2_ContSeq"]["pc_vs_scratch"]["diff_mean"],
                "PC_delta_spec": e2["exp2d_X4"]["T2_ContSeq"]["pc_delta_spec"],
            },
        },
        "P7_layer_split_law": {
            "verdict": verdicts["P7"],
            "aggregate": e3["aggregate_metrics"],
            "per_cell": {
                ck: {
                    "k_emp": cv["k_star_emp"],
                    "k_pred_median": cv["k_star_pred_median"],
                    "k_pred_mode": cv["k_star_pred_mode"],
                    "vs_scratch": cv["gain_k_emp_vs_scratch"]["diff_mean"],
                    "vs_keepall": cv["gain_k_emp_vs_keepall"]["diff_mean"],
                    "vs_keepall_p": cv["gain_k_emp_vs_keepall"]["wilcoxon_p"],
                    "oracle_ratio": cv["oracle_capture_ratio_at_median_pred"],
                    "static_max_lt_K": cv["static_source_max_below_K"],
                    "rho_Z_marg": cv["spearman_Z_core_vs_marg"]["rho"],
                }
                for ck, cv in e3["cells"].items()
            },
        },
    }

    master = {
        "suite": "Small-Matrix Weight Physics — Unified Empirical Verification",
        "domain_coupling": "ZERO (100% pure mathematical/algorithmic benchmarks)",
        "small_matrix_rmt_version": smr.__version__,
        "device": e1["device"],
        "elapsed_sec": elapsed_map,
        "stage2_baseline_verdicts": stage2_verdicts,
        "stage3_verdicts": verdicts,
        "stage3_verdict_tally": tally,
        "headlines": headlines,
        "result_files": {
            "stage2_baseline": "results/stage2_baseline_scorecard.json",
            "exp1_loopholes": "results/exp1_loopholes.json",
            "exp2_cross_arch": "results/exp2_cross_arch.json",
            "exp3_layer_split": "results/exp3_layer_split.json",
            "master_summary": "results/master_summary.json",
        },
    }
    out_path = os.path.join(common.RESULTS_DIR, "master_summary.json")
    common.save_json_strict(out_path, master)
    print(f"\nSaved {out_path}!")
    print("Core Validation Verdicts:", verdicts)
    print("Tally:", tally)
    return master


def main() -> None:
    only_summary = "--summary-only" in sys.argv
    elapsed: Dict[str, float] = {}
    if not only_summary:
        for script in (
            "exp1_loophole_closures.py",
            "exp2_cross_architecture.py",
            "exp3_layer_split_law.py",
        ):
            elapsed[script] = _run_script(script)
    build_master_summary(elapsed)


if __name__ == "__main__":
    main()
