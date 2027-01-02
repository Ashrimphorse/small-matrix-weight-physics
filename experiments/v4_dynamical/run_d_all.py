"""Master runner & SHA-256 aggregator for v1.1.0 dynamical verification suites (D1-D5, N=5).

Execution order when ``--run`` is passed (sequential on single RTX 4080 GPU):
  1. exp_d1_u11_u5_dc_treadmill.py
  2. exp_d2_u6_recurrent_crouzeix.py
  3. exp_d3_u7_open_ecology.py
  4. exp_d4_u8_fair_quota_distill.py
  5. exp_d5_diagnostics_runtime.py

Reads all 5 JSON files under ``results/v4_dynamical/`` and writes
``results/v4_dynamical/d_master_summary.json`` (strict ``allow_nan=False``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
REPO_ROOT = EXP_ROOT.parent
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results" / "v4_dynamical"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import small_matrix_rmt as smr  # noqa: E402

SUITE_SCRIPTS: List[str] = [
    "exp_d1_u11_u5_dc_treadmill.py",
    "exp_d2_u6_recurrent_crouzeix.py",
    "exp_d3_u7_open_ecology.py",
    "exp_d4_u8_fair_quota_distill.py",
    "exp_d5_diagnostics_runtime.py",
]

SUITE_FILES: Dict[str, str] = {
    "D1": "exp_d1_u11_u5_dc_treadmill.json",
    "D2": "exp_d2_u6_recurrent_crouzeix.json",
    "D3": "exp_d3_u7_open_ecology.json",
    "D4": "exp_d4_u8_fair_quota_distill.json",
    "D5": "exp_d5_diagnostics_runtime.json",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _headline(did: str, data: Dict[str, Any]) -> Dict[str, Any]:
    if did == "D1":
        d1a = data["D1a_radial_cone"]
        d1b = data["D1b_dc_treadmill"]
        c = d1a["cells"]
        a = d1b["arms"]
        sw = d1b["cancellation_sweep"]
        i128 = sw["mu_grid"].index(128.0)
        return {
            "ceil_r4_d4": d1a["ceil_r4_d4"],
            "ceil_r4_d32": d1a["ceil_r4_d32"],
            "d4_unbiased_acc": c["d4_mlp_unbiased"]["acc_summary"]["mean"],
            "d4_biased_acc": c["d4_mlp_biased"]["acc_summary"]["mean"],
            "d4_resmlp_acc": c["d4_resmlp"]["acc_summary"]["mean"],
            "d32_unbiased_acc": c["d32_mlp_unbiased"]["acc_summary"]["mean"],
            "d32_biased_acc": c["d32_mlp_biased"]["acc_summary"]["mean"],
            "d32_resmlp_acc": c["d32_resmlp"]["acc_summary"]["mean"],
            "d32_unbiased_xperp": c["d32_mlp_unbiased"]["x_perp_delta_summary"]["mean"],
            "d32_biased_xperp": c["d32_mlp_biased"]["x_perp_delta_summary"]["mean"],
            "det_fp32_mu_norm": a["uncentered_detached_bn_fp32"]["mu_norm_summary"]["mean"],
            "diff_bn_mu_norm": a["centered_diff_bn_fp32"]["mu_norm_summary"]["mean"],
            "det_fp32_pr": a["uncentered_detached_bn_fp32"]["uncentered_pr_summary"]["mean"],
            "diff_bn_pr": a["centered_diff_bn_fp32"]["uncentered_pr_summary"]["mean"],
            "diff_ln_pr": a["centered_diff_ln_fp32"]["uncentered_pr_summary"]["mean"],
            "det_fp32_sig_r2": a["uncentered_detached_bn_fp32"]["sig_r2_summary"]["mean"],
            "diff_bn_sig_r2": a["centered_diff_bn_fp32"]["sig_r2_summary"]["mean"],
            "diff_bn_gdc0": a["centered_diff_bn_fp32"]["dc_grad_step0_summary"]["mean"],
            "det_fp32_gdc0": a["uncentered_detached_bn_fp32"]["dc_grad_step0_summary"]["mean"],
            "bf16_cancel_at_128": sw["bf16_rel_err_mean"][i128],
            "bf16_cancel_at_512": sw["bf16_rel_err_mean"][-1],
        }
    if did == "D2":
        d2a = data["D2a_recurrent_haar"]
        causal = d2a["D2a_causal_haar_temporal"]
        aniso = d2a["D2a_same_operator_anisotropic_free_prob"]
        diag = d2a["D2a_driven_cov_confound_diagnostic"]
        d2b = data["D2b_crouzeix_stability"]
        return {
            "causal_haar_fp_mean": causal["untrained_haar_fp_summary"]["mean"],
            "causal_haar_fp_per_seed": causal["untrained_haar_fp_per_seed"],
            "aniso_voiculescu_fp_mean": aniso["n_fp_voiculescu_aniso_summary"]["mean"],
            "aniso_haar_fp_mean": aniso["n_fp_haar_aniso_summary"]["mean"],
            "aniso_discrepancy_haar_minus_free_mean": aniso["discrepancy_haar_minus_free_summary"]["mean"],
            "diag_covx_free_spikes_mean": diag["n_eig_gt_free_summary"]["mean"],
            "diag_covx_static_haar_rhat_mean": diag["static_haar_r_hat_spikes_summary"]["mean"],
            "trained_lin_r2_mean": causal["trained_nonlinear_gru"]["lin_r2_summary"]["mean"],
            "trained_val_acc_mean": causal["trained_nonlinear_gru"]["val_acc_pooled_summary"]["mean"],
            "trained_k_star_per_seed": causal["trained_nonlinear_gru"]["k_star_pred_per_seed"],
            "trained_z_mean_per_layer": causal["trained_nonlinear_gru"]["z_cond_per_layer_mean"],
            "cont_nn_alpha_W": d2b["continuous_non_normal"]["numerical_abscissa_summary"]["mean"],
            "cont_nn_peak_gain": d2b["continuous_non_normal"]["peak_gain_summary"]["mean"],
            "disc_nn_op_norm": d2b["discrete_non_normal"]["operator_norm_summary"]["mean"],
            "disc_nn_peak_gain": d2b["discrete_non_normal"]["peak_gain_summary"]["mean"],
        }
    if did == "D3":
        gens = data["generations"]
        osens = data["order_sensitivity"]
        tg = data["triple_gate"]
        return {
            "r_new_mean_by_gen": [g["r_new_summary"]["mean"] for g in gens],
            "ov_mean_g0_g2": [gens[g]["ov_summary"]["mean"] for g in (0, 1, 2)],
            "ortho_max_g1_g2": [gens[g]["ortho_fro_max"] for g in (1, 2)],
            "d_wh_means": [
                osens["d_wh_gen0_summary"]["mean"],
                osens["d_wh_gen1_summary"]["mean"],
                osens["d_wh_gen2_summary"]["mean"],
            ],
            "ou_flip_means": [
                osens["ou_flip_gen0_summary"]["mean"],
                osens["ou_flip_gen1_summary"]["mean"],
                osens["ou_flip_gen2_summary"]["mean"],
            ],
            "borell_lb": osens["borell_lb"],
            "admitted_counts": {k: v["admitted_count"] for k, v in tg.items()},
        }
    if did == "D4":
        d4a = data["D4a_fair_quotas"]
        f_arm = data["D4bc_etf_lock_and_feedback"]["wd_sweep_and_lock"]["frozen_biasF_wd0.015"]
        u_arm = data["D4bc_etf_lock_and_feedback"]["wd_sweep_and_lock"]["unfrozen_biasT_wd0.015"]
        fb = data["D4bc_etf_lock_and_feedback"]["p_perp_feedback"]
        d4d = data["D4d_distillation"]
        return {
            "seq_gs_min_cap_mean": d4a["seq_gs_min_cap_summary"]["mean"],
            "wf_min_cap_mean": d4a["water_filling_min_cap_summary"]["mean"],
            "frozen_core_leak_max": f_arm["core_leak_summary"]["max"],
            "frozen_d_cone_max": f_arm["d_cone_summary"]["max"],
            "frozen_acc_mean": f_arm["acc_summary"]["mean"],
            "unfrozen_core_leak_mean": u_arm["core_leak_summary"]["mean"],
            "unfrozen_d_cone_mean": u_arm["d_cone_summary"]["mean"],
            "fb_ortho_max": fb["ortho_fro_summary"]["max"],
            "fb_ov_mean": fb["ov_summary"]["mean"],
            "distill_r2_mean": d4d["distill_r2_summary"]["mean"],
            "round_trip_ov_u0_mean": d4d["round_trip_ov_u0_summary"]["mean"],
            "round_trip_delta_sub_mean": d4d["round_trip_delta_sub_summary"]["mean"],
            "round_trip_delta_cone_mean": d4d["round_trip_delta_cone_summary"]["mean"],
            "round_trip_delta_func_mean": d4d["round_trip_delta_func_summary"]["mean"],
            "round_trip_composite_c025_mean": d4d["round_trip_composite_c025_summary"]["mean"],
            "fp64_stream_max": d4d["fp64_stream_max_diff_summary"]["max"],
        }
    if did == "D5":
        return {
            "pooled_fnl_mean": data["D5a_per_head_vjp"]["pooled_fnl_summary"]["mean"],
            "head1_fnl_mean": data["D5a_per_head_vjp"]["head1_fnl_summary"]["mean"],
            "head1_dwh_mean": data["D5a_per_head_vjp"]["head1_dwh_summary"]["mean"],
            "health_probe_tpr": data["D5b_health_probe"]["tpr"],
            "health_probe_fpr": data["D5b_health_probe"]["fpr"],
            "chunk_vram_savings_pct_mean": data["D5c_chunked_scratchpad"]["savings_pct_summary"]["mean"],
            "chunk_max_diff_max": data["D5c_chunked_scratchpad"]["max_diff_summary"]["max"],
            "runtime_scipy_max_err": data["D5d_runtime_parity"]["scipy_parity"]["overall_max_err"],
            "fp64_recurrent_stream_max": data["D5d_runtime_parity"]["fp64_recurrent_3l_d64"]["overall_max_stream_diff"],
        }
    return {}


def aggregate() -> Dict[str, Any]:
    scorecard: List[Dict[str, Any]] = []
    sha_table: Dict[str, str] = {}
    counts: Counter = Counter()
    total_sec = 0.0
    gpu_name = None
    smr_ver = None

    for did in ("D1", "D2", "D3", "D4", "D5"):
        fname = SUITE_FILES[did]
        fpath = RESULTS_DIR / fname
        digest = _sha256_file(fpath)
        sha_table[fname] = digest
        with fpath.open("r", encoding="utf-8") as f:
            data = json.load(f)
        smr.assert_finite_json(data)
        verdict = str(data["verdict"])
        counts[verdict] += 1
        total_sec += float(data.get("elapsed_sec", 0.0))
        gpu_name = gpu_name or data.get("gpu_name")
        smr_ver = smr_ver or data.get("small_matrix_rmt_version")
        scorecard.append(
            {
                "criterion": did,
                "title": str(data.get("title", "")),
                "source_file": f"results/v4_dynamical/{fname}",
                "sha256": digest,
                "verdict": verdict,
                "kill_triggered": bool(data.get("kill_triggered", False)),
                "kill_reasons": list(data.get("kill_reasons", [])),
                "elapsed_sec": float(data.get("elapsed_sec", 0.0)),
                "headline": _headline(did, data),
            }
        )

    summary = {
        "release": "v1.1.0",
        "scope": "v1.1.0_lightweight_prototype_verification_N5",
        "n_seeds": 5,
        "seeds": [0, 1, 2, 3, 4],
        "small_matrix_rmt_version": smr_ver,
        "gpu_name": gpu_name,
        "total_elapsed_sec": float(total_sec),
        "verdict_counts": dict(counts),
        "sha256_files": sha_table,
        "scorecard": scorecard,
    }
    smr.assert_finite_json(summary)
    out_path = RESULTS_DIR / "d_master_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(f"d_master_summary.json SHA-256: {_sha256_file(out_path)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and/or aggregate v1.1.0 dynamical suites (D1-D5, N=5).")
    parser.add_argument("--run", action="store_true", help="Run D1 -> D2 -> D3 -> D4 -> D5 sequentially before aggregating.")
    args = parser.parse_args()

    if args.run:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR)
        t0 = time.perf_counter()
        for script in SUITE_SCRIPTS:
            print(f"\n>>> Running {script} ...")
            rc = subprocess.run([sys.executable, "-B", str(SCRIPT_DIR / script)], env=env, check=False).returncode
            if rc != 0:
                raise RuntimeError(f"Suite {script} failed with exit code {rc}")
        print(f"\nAll 5 dynamical suites finished in {time.perf_counter() - t0:.1f}s.")

    summary = aggregate()
    print("\n=== v1.1.0 Pre-Registered Verdict Scorecard (D1-D5, N=5) ===")
    for row in summary["scorecard"]:
        print(f"  {row['criterion']} | {row['verdict']:<12s} | {row['elapsed_sec']:6.1f}s | sha256={row['sha256']} | {row['title']}")
    print("Counts:", summary["verdict_counts"])


if __name__ == "__main__":
    main()
