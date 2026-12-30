"""Master aggregator for v0.2.0 pre-registered verification suite (V1-V10).

Reads:
  - results/v2/exp_v2_1_vision_lora.json      (V1, V3)
  - results/v2/exp_v2_2_gpt_dynamics.json     (V2, V5, V6)
  - results/v2/exp_v2_3_phase_scalability.json (V7, V8)
  - results/v2/exp_v2_4_closure_hier.json     (V4, V9, V10)

Writes:
  - results/v2/v2_master_summary.json (strict allow_nan=False JSON scorecard)

Optional ``--run`` flag executes all 4 GPU experiment suites sequentially first.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXP_DIR.parent
RESULTS_V2 = REPO_ROOT / "results" / "v2"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import common  # noqa: E402

SUITE_SCRIPTS: List[str] = [
    "exp_v2_4_res_trf_closure_and_hier_kstar.py",
    "exp_v2_1_real_vision_and_lora.py",
    "exp_v2_2_real_gpt_and_dynamics.py",
    "exp_v2_3_width_phase_diagram.py",
]

SUITE_FILES: Dict[str, str] = {
    "V1": "exp_v2_1_vision_lora.json",
    "V2": "exp_v2_2_gpt_dynamics.json",
    "V3": "exp_v2_1_vision_lora.json",
    "V4": "exp_v2_4_closure_hier.json",
    "V5": "exp_v2_2_gpt_dynamics.json",
    "V6": "exp_v2_2_gpt_dynamics.json",
    "V7": "exp_v2_3_phase_scalability.json",
    "V8": "exp_v2_3_phase_scalability.json",
    "V9": "exp_v2_4_closure_hier.json",
    "V10": "exp_v2_4_closure_hier.json",
}

TITLES: Dict[str, str] = {
    "V1": "Real Vision Benchmarks (Fashion-MNIST & CIFAR-10: MLP, ResMLP, ViT + Superclass Transfer)",
    "V2": "Real Text Benchmark (Tiny-Shakespeare 2L Causal Char-GPT)",
    "V3": "Real LoRA Adapters (r in {8,16,32}, Theorem 3f GL(r) Invariance & C_LoRA)",
    "V4": "Residual & Transformer Closure (S_struct_res/trf, Gen<Mem Sign Fix, Per-Head Breaks)",
    "V5": "Training Dynamics Movie #1 (Grokking Early-Warning Lead-Time on Z_17 & Z_23)",
    "V6": "Training Dynamics Movies #2 & #3 (FMNIST Bifurcation & Char-GPT Emergence)",
    "V7": "Ultra-Mini to Medium Width Phase Diagram (d=8..256, Superposition & Real Data)",
    "V8": "O(M d^2) Hutch++ / Batched VJP Scalability Benchmark (CUDA d=8..1024 + CPU)",
    "V9": "Hierarchical k*>=2 (Hier_4L/5L Probe-CKA) & Fixed Transformer Z_core",
    "V10": "Historical Loose-End Closure (Full-Tensor Norm Matching, CPU Fallback, CLI)",
}


def _headline_for(vid: str, sec: Dict[str, Any]) -> Dict[str, Any]:
    if vid == "V1":
        gc = sec.get("gate_checks", {})
        tr = sec.get("FMNIST_superclass_transfer", {})
        ns = sec.get("v1_partial_label_noise_sweep", {})
        return {
            "mem_cell_primary_D_WH": gc.get("mem_cell_primary_D_WH"),
            "mem_ok": gc.get("mem_ok"),
            "surg_ok_mlp": gc.get("surg_ok_mlp"),
            "surg_ok_resmlp": gc.get("surg_ok_resmlp"),
            "surg_ok_vit": gc.get("surg_ok_vit"),
            "transfer_primary_arm": tr.get("primary_arm"),
            "fmnist_transfer_classes_disjoint": tr.get("classes_strictly_disjoint"),
            "fmnist_transfer_diff": tr.get("primary_vs_scratch", {}).get("diff_mean"),
            "fmnist_transfer_p": tr.get("primary_vs_scratch", {}).get("wilcoxon_p"),
            "fmnist_transfer_bonf_p": tr.get("primary_vs_scratch", {}).get("bonferroni_p_3arms"),
            "fmnist_shuffled_gain": tr.get("shuffled_gain_vs_chance"),
            "partial_noise_0v40_D_WH_auroc": ns.get("clean_vs_40pct", {}).get("m4_dirichlet_wh", {}).get("auroc_signed"),
            "partial_noise_0v40_S_res_auroc": ns.get("clean_vs_40pct", {}).get("S_struct_res", {}).get("auroc_signed"),
        }
    if vid == "V2":
        return {
            "gen_val_ppl_mean": sec.get("gen_val_ppl", {}).get("mean"),
            "mem_train_acc_mean": sec.get("mem_train_acc", {}).get("mean"),
            "mem_val_ce_mean": sec.get("mem_val_ce", {}).get("mean"),
            "mem_val_ppl_clamped_at_exp20": sec.get("mem_val_ppl_clamped_at_exp20"),
            "min_D_WH_across_runs": sec.get("min_D_WH_across_runs"),
            "gauge_max_diff": sec.get("gauge_max_diff"),
            "gauge_c1_vo_max_diff": sec.get("gauge_c1_vo_max_diff", {}).get("max_diff"),
            "gauge_c27_m4_E_bend_max_diff": sec.get("gauge_c27_m4_E_bend_max_diff"),
            "D_WH_mem_auroc": sec.get("mem_separation", {}).get("m4_dirichlet_wh", {}).get("auroc_signed"),
            "rho_tot_mem_auroc": sec.get("mem_separation", {}).get("res_rho_tot_sum", {}).get("auroc_signed"),
            "HeadQK_E_auroc": sec.get("surgical_detection", {}).get("HeadQK", {}).get("attn_qk_E_min", {}).get("auroc_signed"),
            "HeadVO_E_auroc": sec.get("surgical_detection", {}).get("HeadVO", {}).get("attn_vo_E_min", {}).get("auroc_signed"),
            "FFN_Pi_auroc": sec.get("surgical_detection", {}).get("FFN_Pi", {}).get("ffn_m3_Z_align_min", {}).get("auroc_signed"),
            "FFN_Q_zr_min_auroc": sec.get("surgical_detection", {}).get("FFN_Q", {}).get("m4_Z_rot_joint_min", {}).get("auroc_signed"),
        }
    if vid == "V3":
        return sec.get("gate_checks", {})
    if vid == "V4":
        return sec.get("gate_checks", {})
    if vid == "V5":
        gc = sec.get("gate_checks", {})
        return {
            "Z17_grokked": sec.get("Z_17", {}).get("n_grokked"),
            "Z23_grokked": sec.get("Z_23", {}).get("n_grokked"),
            "test_acc_self_lead_exact_zero": gc.get("test_acc_self_lead_exact_zero"),
            "beats_test_acc_both_tasks": gc.get("invariants_causally_lead_test_acc_both_tasks_p05"),
            "beats_both_controls_both_tasks": gc.get("invariants_causally_beat_both_controls_both_tasks"),
            "Z17_causal_lead_z_core_l2": sec.get("Z_17", {}).get("causal_lead_summary", {}).get("z_core_l2", {}).get("lead_vs_test_acc_causal", {}).get("median"),
            "Z17_causal_lead_m1_kappa2": sec.get("Z_17", {}).get("causal_lead_summary", {}).get("m1_kappa2_mean", {}).get("lead_vs_test_acc_causal", {}).get("median"),
            "Z17_causal_lead_param_l2": sec.get("Z_17", {}).get("causal_lead_summary", {}).get("param_l2_norm", {}).get("lead_vs_test_acc_causal", {}).get("median"),
            "Z23_causal_lead_z_core_l2": sec.get("Z_23", {}).get("causal_lead_summary", {}).get("z_core_l2", {}).get("lead_vs_test_acc_causal", {}).get("median"),
            "Z23_causal_lead_m1_kappa2": sec.get("Z_23", {}).get("causal_lead_summary", {}).get("m1_kappa2_mean", {}).get("lead_vs_test_acc_causal", {}).get("median"),
            "Z23_causal_lead_param_l2": sec.get("Z_23", {}).get("causal_lead_summary", {}).get("param_l2_norm", {}).get("lead_vs_test_acc_causal", {}).get("median"),
        }
    if vid == "V6":
        m2 = sec.get("movie2_fmnist_bifurcation", {})
        m3 = sec.get("movie3_shakespeare_emergence", {})
        gc = sec.get("gate_checks", {})
        return {
            "m2_final_auroc_D_WH": m2.get("final_auroc_D_WH"),
            "m2_t_sep_D_WH": m2.get("t_sep_D_WH_auroc_090"),
            "m2_state_at_t_sep": m2.get("state_at_t_sep_D_WH"),
            "m3_start_ppl": m3.get("start_val_ppl"),
            "m3_final_ppl": m3.get("final_val_ppl"),
            "m3_min_D_WH": m3.get("min_D_WH_across_frames"),
            "m3_raw_signed_cnt": gc.get("m3_raw_signed_cnt_rho_le_neg080"),
            "m3_detrended_signed_cnt": gc.get("m3_detrended_signed_cnt"),
        }
    if vid == "V7":
        return sec.get("gate_checks", {})
    if vid == "V8":
        return {
            **sec.get("gate_checks", {}),
            "cuda_m4_loglog_slope_128_to_1024": sec.get("cuda_m4_loglog_slope_128_to_1024"),
            "cuda_multi_out_m4_loglog_slope_128_to_1024": sec.get("cuda_multi_out_m4_loglog_slope_128_to_1024"),
            "cpu_m4_loglog_slope_128_to_512": sec.get("cpu_m4_loglog_slope_128_to_512"),
            "cpu_multi_out_m4_loglog_slope_128_to_512": sec.get("cpu_multi_out_m4_loglog_slope_128_to_512"),
        }
    if vid == "V9":
        return {
            **sec.get("gate_checks", {}),
            "joint_bayes_500k": sec.get("hierarchical_task_joint_bayes_500k", {}).get("joint_bayes_500k"),
            "Hier_4L_k_emp_FR": sec.get("Hier_4L_ReLU", {}).get("k_emp_FR"),
            "Hier_4L_k_emp_FT": sec.get("Hier_4L_ReLU", {}).get("k_emp_FT"),
            "Hier_4L_probe_med": sec.get("Hier_4L_ReLU", {}).get("probe_cka", {}).get("k_star_same_median"),
            "Hier_5L_k_emp_FR": sec.get("Hier_5L_ReLU", {}).get("k_emp_FR"),
            "Hier_5L_k_emp_FT": sec.get("Hier_5L_ReLU", {}).get("k_emp_FT"),
            "Hier_5L_probe_med": sec.get("Hier_5L_ReLU", {}).get("probe_cka", {}).get("k_star_same_median"),
            "T1_z1_mean": sec.get("T1_Z17", {}).get("primary_z1_mean"),
            "T2_z1_mean": sec.get("T2_ContSeq", {}).get("primary_z1_mean"),
        }
    if vid == "V10":
        return {
            "cpu_smoke_ok": sec.get("cpu_smoke_ok"),
            "all_norms_ok": all(v.get("ok") for v in sec.get("norm_matching", {}).values()),
            "all_cli_ok": all(v.get("rc") == 0 and v.get("valid_json") and v.get("extra_ok", True) for v in sec.get("cli_checks", {}).values()),
        }
    return {}


def aggregate() -> Dict[str, Any]:
    cache: Dict[str, Dict[str, Any]] = {}
    scorecard: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    device = None
    smr_ver = None
    total_sec = 0.0

    for i in range(1, 11):
        vid = f"V{i}"
        fname = SUITE_FILES[vid]
        if fname not in cache:
            fpath = RESULTS_V2 / fname
            with fpath.open("r", encoding="utf-8") as f:
                cache[fname] = json.load(f)
            device = device or cache[fname].get("device")
            smr_ver = smr_ver or cache[fname].get("small_matrix_rmt_version")
            total_sec += float(cache[fname].get("total_elapsed_sec", 0.0))

        sec = cache[fname][vid]
        verdict = str(sec["verdict"])
        counts[verdict] += 1
        scorecard.append({
            "criterion": vid,
            "title": TITLES[vid],
            "source_file": f"results/v2/{fname}",
            "verdict": verdict,
            "elapsed_sec": float(sec.get("elapsed_sec", 0.0)),
            "headline": _headline_for(vid, sec),
        })

    summary = {
        "release": "v0.2.0",
        "small_matrix_rmt_version": smr_ver,
        "device": device,
        "total_gpu_suite_elapsed_sec": total_sec,
        "verdict_counts": dict(counts),
        "scorecard": scorecard,
    }
    out_path = RESULTS_V2 / "v2_master_summary.json"
    common.save_json_strict(str(out_path), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and/or aggregate v0.2.0 suites (V1-V10).")
    parser.add_argument("--run", action="store_true", help="Run all 4 GPU suites sequentially before aggregating.")
    args = parser.parse_args()

    if args.run:
        t0 = time.time()
        for script in SUITE_SCRIPTS:
            print(f"\n>>> Running {script} ...")
            rc = subprocess.run([sys.executable, str(SCRIPT_DIR / script)], check=False).returncode
            if rc != 0:
                raise RuntimeError(f"Suite {script} failed with exit code {rc}")
        print(f"\nAll 4 suites finished in {time.time() - t0:.1f}s.")

    summary = aggregate()
    print("\n=== v0.2.0 Pre-Registered Verdict Scorecard (V1-V10) ===")
    for row in summary["scorecard"]:
        print(f"  {row['criterion']:>3s} | {row['verdict']:<12s} | {row['elapsed_sec']:6.1f}s | {row['title']}")
    print("Counts:", summary["verdict_counts"])
    print(f"Saved {RESULTS_V2 / 'v2_master_summary.json'}")


if __name__ == "__main__":
    main()
