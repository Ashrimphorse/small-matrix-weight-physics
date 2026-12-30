"""Master runner & SHA-256 aggregator for unified v1.0.0 suites (U1-U4).

Execution order when ``--run`` is passed (sequential on single GPU):
  1. exp_u3_partial_closures.py
  2. exp_u1_symmetry_matching.py
  3. exp_u2_outline_scratchpad.py
  4. exp_u4_real_concept_programming.py

Reads all 4 JSON files under ``results/v3_unified/`` and writes
``results/v3_unified/u_master_summary.json`` (strict ``allow_nan=False``)
containing the U1-U4 verdict scorecard, headline metrics, and full
64-hex SHA-256 digests of every generated suite JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
REPO_ROOT = EXP_ROOT.parent
RESULTS_DIR = REPO_ROOT / "results" / "v3_unified"

if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

import common  # noqa: E402

SUITE_SCRIPTS: List[str] = [
    "exp_u3_partial_closures.py",
    "exp_u1_symmetry_matching.py",
    "exp_u2_outline_scratchpad.py",
    "exp_u4_real_concept_programming.py",
]

SUITE_FILES: Dict[str, str] = {
    "U1": "exp_u1_symmetry_matching.json",
    "U2": "exp_u2_outline_scratchpad.json",
    "U3": "exp_u3_partial_closures.json",
    "U4": "exp_u4_real_concept_programming.json",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _headline(uid: str, data: Dict[str, Any]) -> Dict[str, Any]:
    if uid == "U1":
        ms = data["mlp_5l"]["summary"]
        rad = data["mlp_5l"]["radial_control_summary"]
        return {
            "R2H_sign_zero_ov_nuis": [ms["R2H_Mult"]["sign_zero"]["ov_U0"]["mean"], ms["R2H_Mult"]["sign_zero"]["nuisLeak"]["mean"]],
            "Shift_c1.5_median_ov_nuis": [ms["Shift_c1.5"]["median_sign"]["ov_U0"]["mean"], ms["Shift_c1.5"]["median_sign"]["nuisLeak"]["mean"]],
            "AsymBias_0.5_median_ov_nuis": [ms["AsymBias_0.5"]["median_sign"]["ov_U0"]["mean"], ms["AsymBias_0.5"]["median_sign"]["nuisLeak"]["mean"]],
            "AddShift_Mono_pairwise_ov_nuis": [ms["AddShift_Mono"]["pairwise_rank"]["ov_U0"]["mean"], ms["AddShift_Mono"]["pairwise_rank"]["nuisLeak"]["mean"]],
            "PhaseRot_SO2_chirality_ov_nuis": [ms["PhaseRot_SO2"]["angular_sector_1bit"]["ov_U0"]["mean"], ms["PhaseRot_SO2"]["angular_sector_1bit"]["nuisLeak"]["mean"]],
            "Cyclic_Wrap2pi_parity_ov_nuis": [ms["Cyclic_Wrap2pi"]["cyclic_parity_1bit"]["ov_U0"]["mean"], ms["Cyclic_Wrap2pi"]["cyclic_parity_1bit"]["nuisLeak"]["mean"]],
            "Radial_sign_zero_acc": rad["sign_zero_mult_acc"]["mean"],
            "Radial_pure_rmsnorm_acc": rad["pure_core_rmsnorm_acc"]["mean"],
            "Radial_clean_threshold_acc": rad["radial_threshold_clean_acc"]["mean"],
            "checks": data["checks"],
        }
    if uid == "U2":
        cl = data["U2A_Clean_DiamondMoat_D2"]["summaries"]
        nu = data["U2A_Nuis_DiamondMoat_D2"]["summaries"]
        dr = data["U2B_MultiGen_G6_Procrustes"]
        return {
            "clean_ETF_SP": cl["ETF_Outline_Plus_Scratchpad"]["mean"],
            "clean_ETF_M1": cl["ETF_SingleModel_M1"]["mean"],
            "clean_SingleCut": cl["SingleCut_RepCore_Distill"]["mean"],
            "clean_Unaligned": cl["Unaligned_Scratchpad"]["mean"],
            "clean_PurifyCore_k1": cl["PurifyCore_k1"]["mean"],
            "clean_B1_only_k2": cl["B1_only_k2"]["mean"],
            "clean_PurifyCore_k2": cl["PurifyCore_k2"]["mean"],
            "clean_Scratch": cl["Scratch"]["mean"],
            "nuis_ETF_SP": nu["ETF_Outline_Plus_Scratchpad"]["mean"],
            "nuis_ETF_M1": nu["ETF_SingleModel_M1"]["mean"],
            "nuis_SingleCut": nu["SingleCut_RepCore_Distill"]["mean"],
            "nuis_Unaligned": nu["Unaligned_Scratchpad"]["mean"],
            "nuis_PurifyCore_k1": nu["PurifyCore_k1"]["mean"],
            "nuis_B1_only_k2": nu["B1_only_k2"]["mean"],
            "nuis_PurifyCore_k2": nu["PurifyCore_k2"]["mean"],
            "nuis_Scratch": nu["Scratch"]["mean"],
            "g6_dsub_dir_mean": dr["dsub_dir_per_gen_mean"][-1],
            "g6_aligned_res_drift": dr["aligned_res_drift_per_gen_mean"][-1],
            "g6_unaligned_res_drift": dr["unaligned_res_drift_per_gen_mean"][-1],
            "g6_aligned_fr_res_g0": dr["aligned_fr_res_gen0_head_per_gen_mean"][-1],
            "g6_unaligned_fr_res_g0": dr["unaligned_fr_res_gen0_head_per_gen_mean"][-1],
            "g6_alg_unit_max_drift": dr["algebraic_rotation_unit_check"]["aligned_max_drift_all_seeds_gens"],
            "checks": data["checks"],
        }
    if uid == "U3":
        u3a = data["U3a_stiefel_vjp"]
        u3b = data["U3b_part3_disclosures"]
        return {
            "U3a_verdict": u3a["verdict"],
            "U3a_max_F_NL_err": max(v["rel_err_summary"]["F_NL"]["mean"] for v in u3a["vjp_vs_exact_multi_out_64"].values()),
            "U3a_max_D_WH_err": max(v["rel_err_summary"]["dirichlet_wh"]["mean"] for v in u3a["vjp_vs_exact_multi_out_64"].values()),
            "U3a_d128_haar16_F_NL": u3a["haar_stiefel_k16_n10"]["d=128"]["rel_err_summary"]["F_NL"]["mean"],
            "U3a_d128_haar32_F_NL": u3a["haar_stiefel_k32_n10"]["d=128"]["rel_err_summary"]["F_NL"]["mean"],
            "U3a_d128_pca32_F_NL": u3a["vjp_vs_exact_multi_out_64"]["d=128"]["rel_err_summary"]["F_NL"]["mean"],
            "U3a_d128_pop8192_pca32_F_NL": u3a["pop_reference_m8192_checks"]["d=128"]["OutputPCA_K32"]["F_NL"]["mean"],
            "U3a_d1024_ms": u3a["d1024_independent_sketch_median_ms"],
            "U3b_verdict": u3b["verdict"],
            "U3b_P4_ETF": u3b["p4_4a_disjoint_xfew"]["summaries"]["ETF"]["mean"],
            "U3b_P4_ZeroPad": u3b["p4_4a_disjoint_xfew"]["summaries"]["ZeroPad_RankR"]["mean"],
            "U3b_P6_rho_6pt": u3b["p6_6a_disjoint_xfew_bugfix2"]["composite_spearman_10k"]["spearman_rho"],
            "U3b_P6_rho_4pt": u3b["p6_6a_disjoint_xfew_bugfix2"]["composite_spearman_4pt_nonconstructed"]["spearman_rho"],
            "U3b_Leap4_1Bit4D_va": u3b["matched_d_aux_4_leap4"]["summaries"]["1Bit_Aligned_4D"]["va"]["mean"],
            "U3b_Leap4_cMSE4D_va": u3b["matched_d_aux_4_leap4"]["summaries"]["Corrupt_MSE_4D"]["va"]["mean"],
            "U3b_Leap4_cHub4D_ov": u3b["matched_d_aux_4_leap4"]["summaries"]["Corrupt_Huber_4D"]["ov_warm"]["mean"],
        }
    if uid == "U4":
        u4a = data["U4a_fmnist_concept_program"]
        u4b = data["U4b_shakespeare_lora_r16"]
        return {
            "U4a_verdict": u4a["verdict"],
            "U4a_R2H_Localized": u4a["regimes"]["FMNIST_R2H_Mult"]["summaries"]["ConceptProgram_Localized"]["mean"],
            "U4a_R2H_ETF_k1": u4a["regimes"]["FMNIST_R2H_Mult"]["summaries"]["CompileProgram_ETF_k1"]["mean"],
            "U4a_R2H_Matched_k2": u4a["regimes"]["FMNIST_R2H_Mult"]["summaries"]["ConceptProgram_Matched_k2"]["mean"],
            "U4a_R2H_MSE": u4a["regimes"]["FMNIST_R2H_Mult"]["summaries"]["MSE_Cont_k2"]["mean"],
            "U4a_R2H_Mismatched1B": u4a["regimes"]["FMNIST_R2H_Mult"]["summaries"]["Mismatched_1Bit_k2"]["mean"],
            "U4a_R2H_Scratch": u4a["regimes"]["FMNIST_R2H_Mult"]["summaries"]["Scratch"]["mean"],
            "U4a_Add_Localized": u4a["regimes"]["FMNIST_AddShift_Pos"]["summaries"]["ConceptProgram_Localized"]["mean"],
            "U4a_Add_ETF_k1": u4a["regimes"]["FMNIST_AddShift_Pos"]["summaries"]["CompileProgram_ETF_k1"]["mean"],
            "U4a_Add_Matched_k2": u4a["regimes"]["FMNIST_AddShift_Pos"]["summaries"]["ConceptProgram_Matched_k2"]["mean"],
            "U4a_Add_Mismatched1B": u4a["regimes"]["FMNIST_AddShift_Pos"]["summaries"]["Mismatched_1Bit_k2"]["mean"],
            "U4a_Add_Scratch": u4a["regimes"]["FMNIST_AddShift_Pos"]["summaries"]["Scratch"]["mean"],
            "U4b_verdict": u4b["verdict"],
            "U4b_gl16_max_err": u4b["gl16_float64_max_err"],
            "U4b_Z_base_auroc": u4b["z_base_auroc_signed"]["auroc_signed"],
            "U4b_C_orth_auroc": u4b["c_lora_same_vs_orth_auroc_signed"]["auroc_signed"],
            "U4b_C_mem_auroc": u4b["c_lora_same_vs_mem_auroc_signed"]["auroc_signed"],
            "U4b_TSV_tuned_mean_ppl": u4b["ppl_summaries"]["TSV_ETF_Polar_tuned"]["mean"]["mean"],
            "U4b_TSV_fixed_mean_ppl": u4b["ppl_summaries"]["TSV_ETF_Polar_fixed_0.7"]["mean"]["mean"],
            "U4b_Avg_mean_ppl": u4b["ppl_summaries"]["NaiveAvg"]["mean"]["mean"],
            "U4b_TA_tuned_mean_ppl": u4b["ppl_summaries"]["TaskArith_tuned"]["mean"]["mean"],
            "U4b_TA_untuned_mean_ppl": u4b["ppl_summaries"]["TaskArith_untuned_1.0"]["mean"]["mean"],
        }
    return {}


def aggregate() -> Dict[str, Any]:
    scorecard: List[Dict[str, Any]] = []
    sha_table: Dict[str, str] = {}
    counts: Counter = Counter()
    total_sec = 0.0
    gpu_name = None
    smr_ver = None

    for uid in ("U1", "U2", "U3", "U4"):
        fname = SUITE_FILES[uid]
        fpath = RESULTS_DIR / fname
        digest = _sha256_file(fpath)
        sha_table[fname] = digest
        with fpath.open("r", encoding="utf-8") as f:
            data = json.load(f)
        verdict = str(data["verdict"])
        counts[verdict] += 1
        total_sec += float(data.get("elapsed_sec", 0.0))
        gpu_name = gpu_name or data.get("gpu_name")
        smr_ver = smr_ver or data.get("small_matrix_rmt_version")
        scorecard.append({
            "criterion": uid,
            "title": str(data.get("title", "")),
            "source_file": f"results/v3_unified/{fname}",
            "sha256": digest,
            "verdict": verdict,
            "kill_triggered": bool(data.get("kill_triggered", False)),
            "kill_reasons": list(data.get("kill_reasons", [])),
            "elapsed_sec": float(data.get("elapsed_sec", 0.0)),
            "headline": _headline(uid, data),
        })

    summary = {
        "release": "v1.0.0",
        "small_matrix_rmt_version": smr_ver,
        "gpu_name": gpu_name,
        "total_elapsed_sec": total_sec,
        "verdict_counts": dict(counts),
        "sha256_files": sha_table,
        "scorecard": scorecard,
    }
    out_path = RESULTS_DIR / "u_master_summary.json"
    common.save_json_strict(str(out_path), summary)
    summary_sha = _sha256_file(out_path)
    print(f"u_master_summary.json SHA-256: {summary_sha}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and/or aggregate v1.0.0 unified suites (U1-U4).")
    parser.add_argument("--run", action="store_true", help="Run U3 -> U1 -> U2 -> U4 sequentially before aggregating.")
    args = parser.parse_args()

    if args.run:
        t0 = time.time()
        for script in SUITE_SCRIPTS:
            print(f"\n>>> Running {script} ...")
            rc = subprocess.run([sys.executable, str(SCRIPT_DIR / script)], check=False).returncode
            if rc != 0:
                raise RuntimeError(f"Suite {script} failed with exit code {rc}")
        print(f"\nAll 4 unified suites finished in {time.time() - t0:.1f}s.")

    summary = aggregate()
    print("\n=== v1.0.0 Pre-Registered Verdict Scorecard (U1-U4) ===")
    for row in summary["scorecard"]:
        print(f"  {row['criterion']} | {row['verdict']:<12s} | {row['elapsed_sec']:6.1f}s | sha256={row['sha256'][:16]}... | {row['title']}")
    print("Counts:", summary["verdict_counts"])


if __name__ == "__main__":
    main()
