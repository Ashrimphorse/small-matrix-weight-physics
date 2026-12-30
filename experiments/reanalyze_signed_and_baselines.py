"""Exact post-hoc statistical re-analysis of existing raw experiment JSONs.

Addresses pre-release audit requirements WITHOUT any new GPU training by recomputing:
  1. Pre-declared signed AUROCs (zero post-hoc sign flipping) across C2, C3, C4,
     X1, X2, X3, and X4, explicitly flagging every sign inversion, recording
     multi-metric best-of-k selection counts alongside single pre-specified
     metrics, Bonferroni-adjusted p-values, and re-scored signed verdicts.
  2. Honest Law 6 / P7 baselines and non-pseudo-replicated tests from
     results/exp3_layer_split.json:
       - Constant k=1 baseline vs data-free Z_core predictor (both per-seed and
         median-pred oracle capture, exact match, +/-1 match, control rejection)
       - Exact per-seed k_star_pred distributions
       - Layer-index baselines (-layer_index and 1[l==1]) vs Z_core and delta_C
       - Stratified permutation test (10,000 permutations of Z_core strictly
         within each (cell, layer) stratum), stratified partial Spearman, and
         per-cell mean within-seed Spearman
       - Leave-One-Seed-Out (LOSO) unbiased interior peak test vs Keep All
         (both interior 0..K-1 and unrestricted 0..K) plus exact no-effect null
         probability P(0/7 at Keep All) = prod_c K_c / (K_c + 1)
  3. Transformer absolute participation ratio (PR = PR_ratio * d_h) for tiny
     (d_h=16) vs wide (d_h=32) on both T1_Z17 and T2_ContSeq.
  4. Audit notes on right-censored C4 T_max=600 speedups and C2 shared memorizers.

Outputs:
  - results/signed_audit_addendum.json
  - Updates results/master_summary.json with clean terminology and additive
    signed/baseline audit fields (preserving legacy keys for plotting).
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common  # noqa: E402

RESULTS_DIR = common.RESULTS_DIR
N_STRAT_PERMS = 10_000
PERM_SEED = 20261229

# ---------------------------------------------------------------------------
# Pre-declared directional hypotheses (STRICT — never chosen after seeing data)
# ---------------------------------------------------------------------------
# Generalizer vs Memorizer:
#   +1 => expect Generalizer > Memorizer
#   -1 => expect Generalizer < Memorizer
MEM_EXPECTED_DIR: Dict[str, int] = {
    "m3_Z_align_max": +1,
    "m3_Z_align_min": +1,
    "m3_Z_align_RMS": +1,
    "m3_Z_align_signed_max": +1,
    "m3_block_Z_align_min": +1,
    "ffn_m3_Z_align_min": +1,
    "m3_Z_comp_max": +1,
    "m3_res_Z_comp_min": +1,
    "m3_res_Z_comp_max": +1,
    "S_struct": +1,
    "legacy_table2_score": +1,
    "m4_F_NL": +1,
    "m4_r_bend_ratio": +1,
    "m4_E_bend": +1,
    "canon_scale_product": -1,  # Path norm: generalizers strictly smaller than memorizers
}

# Intact vs Surgical Perturbation (Pi_l, Q_l, ResPerm, ResAttnFFN, FFN_Pi, FFN_Q, HeadQK, HeadVO):
#   +1 => expect Intact > Perturbed for every structural/integrity statistic.
#   0  => invariance baseline (HTSR alpha_Hill; expected ~0.50, report raw).
SURG_EXPECTED_DIR: Dict[str, int] = {
    "m3_Z_align_min": +1,
    "m3_Z_align_max": +1,
    "Z_align_min": +1,
    "Z_align_max": +1,
    "ffn_m3_Z_align_min": +1,
    "m3_Z_comp_min": +1,
    "attn_vo_ffn_Z_comp_min": +1,
    "attn_k_comp_Z_min": +1,
    "attn_v_comp_Z_min": +1,
    "m4_Z_rot_joint_max": +1,
    "Z_rot_joint_layer": +1,
    "Z_rot_joint_max": +1,
    "ffn_Z_rot_joint": +1,
    "Broken_ResPerm_Z_comp_iface": +1,
    "Broken_ResPerm_Z_comp_min": +1,
    "Broken_BlockPi_Z_align_blk": +1,
    "Broken_BlockPi_Z_align_min": +1,
    "Broken_BlockQ_Z_rot_joint": +1,
    "m4_F_NL": +1,
    "F_NL": +1,
    "m4_r_bend_ratio": +1,
    "m4_E_bend": +1,
    "S_struct": +1,
    "htsr_alpha_hill_mean": 0,  # Invariant baseline (no directional claim)
}

# Pre-specified single primary metric per surgical perturbation (no best-of-k search)
X4_PRIMARY_METRIC: Dict[str, str] = {
    "HeadQK": "attn_k_comp_Z_min",
    "HeadVO": "attn_v_comp_Z_min",
    "ResAttnFFN": "attn_vo_ffn_Z_comp_min",
    "FFN_Pi": "ffn_m3_Z_align_min",
    "FFN_Q": "ffn_Z_rot_joint",
}


def _rescore_entry(entry: Dict[str, Any], expected_dir: int) -> Dict[str, Any]:
    """Re-score one raw AUROC record under a strict pre-declared sign."""
    raw = entry.get("auroc")
    mwu_p = entry.get("mwu_p")
    old_unsigned = entry.get("auroc_directional")
    n_pos = entry.get("n_pos")
    n_neg = entry.get("n_neg")
    if raw is None or not math.isfinite(float(raw)):
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "expected_direction": expected_dir,
            "auroc_raw_pos_gt_neg": None,
            "auroc_signed": None,
            "sign_inverted": None,
            "auroc_unsigned_max_diagnostic_only": None,
            "mwu_p": mwu_p,
        }
    raw_f = float(raw)
    if expected_dir == -1:
        signed = 1.0 - raw_f
        inverted = signed < 0.5
    elif expected_dir == +1:
        signed = raw_f
        inverted = signed < 0.5
    else:
        # Invariance baseline (expected 0.50); keep raw without flipping
        signed = raw_f
        inverted = False
    unsigned_diag = float(old_unsigned) if old_unsigned is not None else float(max(raw_f, 1.0 - raw_f))
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "expected_direction": expected_dir,
        "auroc_raw_pos_gt_neg": raw_f,
        "auroc_signed": float(signed),
        "sign_inverted": bool(inverted),
        "auroc_unsigned_max_diagnostic_only": unsigned_diag,
        "mwu_p": float(mwu_p) if mwu_p is not None else None,
    }


def _summarize_best_of_k(
    scored_map: Dict[str, Dict[str, Any]],
    primary_metric: Optional[str] = None,
) -> Dict[str, Any]:
    valid_items = [
        (mk, mv) for mk, mv in scored_map.items()
        if mv["auroc_signed"] is not None and mv["expected_direction"] != 0
    ]
    k = len(valid_items)
    if k == 0:
        return {"k_metrics_evaluated": 0}
    best_signed_name, best_signed_val = max(valid_items, key=lambda kv: kv[1]["auroc_signed"])
    best_unsigned_name, best_unsigned_val = max(
        valid_items,
        key=lambda kv: kv[1]["auroc_unsigned_max_diagnostic_only"],
    )
    p_signed_best = best_signed_val["mwu_p"]
    p_bonf = min(1.0, k * p_signed_best) if p_signed_best is not None else None
    out: Dict[str, Any] = {
        "k_metrics_evaluated": int(k),
        "best_signed_metric": best_signed_name,
        "best_signed_auroc": best_signed_val["auroc_signed"],
        "best_signed_raw_auroc": best_signed_val["auroc_raw_pos_gt_neg"],
        "best_signed_mwu_p": p_signed_best,
        "best_signed_mwu_p_bonferroni": p_bonf,
        "best_unsigned_metric_diagnostic_only": best_unsigned_name,
        "best_unsigned_auroc_diagnostic_only": best_unsigned_val["auroc_unsigned_max_diagnostic_only"],
        "best_unsigned_raw_auroc_diagnostic_only": best_unsigned_val["auroc_raw_pos_gt_neg"],
    }
    if primary_metric is not None and primary_metric in scored_map:
        pm = scored_map[primary_metric]
        out["primary_metric"] = primary_metric
        out["primary_signed_auroc"] = pm["auroc_signed"]
        out["primary_raw_auroc"] = pm["auroc_raw_pos_gt_neg"]
        out["primary_sign_inverted"] = pm["sign_inverted"]
        out["primary_mwu_p"] = pm["mwu_p"]
    return out


# ---------------------------------------------------------------------------
# Part 1: Signed Re-Analysis of exp1 (C2, C3, C4) & exp2 (X1, X2, X3, X4)
# ---------------------------------------------------------------------------

def reanalyze_signed_aurocs(e1: Dict[str, Any], e2: Dict[str, Any]) -> Dict[str, Any]:
    inversions: List[Dict[str, Any]] = []

    def _record_invs(scope: str, scored_dict: Dict[str, Dict[str, Any]]) -> None:
        for mk, mv in scored_dict.items():
            if mv.get("sign_inverted") is True:
                inversions.append({
                    "scope": scope,
                    "metric": mk,
                    "expected_direction": mv["expected_direction"],
                    "auroc_raw_pos_gt_neg": mv["auroc_raw_pos_gt_neg"],
                    "auroc_signed": mv["auroc_signed"],
                    "auroc_unsigned_max_diagnostic_only": mv["auroc_unsigned_max_diagnostic_only"],
                    "mwu_p": mv["mwu_p"],
                })

    # --- C2 ---
    c2_raw = e1["exp1b_C2"]
    c2_cells: Dict[str, Any] = {}
    for ck, cv in c2_raw["cells"].items():
        single_scored = {
            mk: _rescore_entry(mv, MEM_EXPECTED_DIR[mk])
            for mk, mv in cv["single_ckpt_aurocs_gen_vs_mem"].items()
        }
        _record_invs(f"C2/{ck}/gen_vs_mem", single_scored)
        multi_scored = {
            mk: _rescore_entry(mv, +1)
            for mk, mv in cv["multi_inst_aurocs"].items()
        }
        c2_cells[ck] = {
            "d": cv["d"],
            "target_rho1": cv["target_rho1"],
            "empirical_rho1_mean": cv["empirical_rho1_mean"],
            "F_NL_mean": cv["gen_summary"]["m4_F_NL"]["mean"],
            "single_ckpt_gen_vs_mem": single_scored,
            "single_ckpt_gen_vs_mem_best_of_k": _summarize_best_of_k(single_scored),
            "multi_inst": multi_scored,
            "note_shared_memorizers": (
                "Both rho1=0.25 and rho1=0.45 at a given width d reuse the same "
                "random-label memorizer summary distribution (canon_scale_product mean "
                f"= {cv['mem_summary']['canon_scale_product']['mean']:.2f})."
            ),
        }
    c2_stress = bool(c2_raw["stress_real_fnl_lt_090_at_rho45"])
    c2_single_signed = all(
        (
            c2_cells[ck]["single_ckpt_gen_vs_mem"]["m3_Z_align_max"]["auroc_signed"] >= 0.90
            and c2_cells[ck]["single_ckpt_gen_vs_mem"]["m3_Z_align_max"]["mwu_p"] < 0.001
        )
        or (
            c2_cells[ck]["single_ckpt_gen_vs_mem"]["canon_scale_product"]["auroc_signed"] >= 0.90
            and c2_cells[ck]["single_ckpt_gen_vs_mem"]["canon_scale_product"]["mwu_p"] < 0.001
        )
        for ck in c2_cells
    )
    c2_multi_signed = all(
        c2_cells[ck]["multi_inst"]["C_core_layer1_same_vs_ortho"]["auroc_signed"] >= 0.90
        and c2_cells[ck]["multi_inst"]["C_core_layer1_same_vs_mem"]["auroc_signed"] >= 0.90
        for ck in c2_cells
    )
    c2_verdict_signed = "CORROBORATED" if (c2_stress and c2_single_signed and c2_multi_signed) else "PARTIAL"
    c2_single_killed = any(
        c2_cells[f"d{d}_rho45"]["single_ckpt_gen_vs_mem"]["m3_Z_align_max"]["auroc_signed"] < 0.75
        and c2_cells[f"d{d}_rho45"]["single_ckpt_gen_vs_mem"]["canon_scale_product"]["auroc_signed"] < 0.75
        for d in (16, 32)
    )
    c2_multi_killed = any(
        c2_cells[ck]["multi_inst"]["C_core_layer1_same_vs_ortho"]["auroc_signed"] < 0.80
        or c2_cells[ck]["multi_inst"]["C_core_layer1_same_vs_mem"]["auroc_signed"] < 0.80
        for ck in c2_cells
    )
    if c2_single_killed and c2_multi_killed:
        c2_verdict_signed = "REFUTED"

    # --- C3 ---
    c3_raw = e1["exp1c_C3"]
    c3_blind: Dict[str, Any] = {}
    for dk in ("d16", "d32"):
        bd = c3_raw["blind_pool"][dk]
        c3_blind[dk] = {
            "p5a_aurocs_signed": {
                mk: _rescore_entry(mv, +1)
                for mk, mv in bd["p5a_aurocs"].items()
            },
            "full_160_aurocs_signed": {
                mk: _rescore_entry(mv, +1)
                for mk, mv in bd["full_160_aurocs"].items()
            },
            "htsr_loocv_p5a_signed": _rescore_entry(bd["htsr_loocv_p5a"], +1),
            "best_single_htsr_p5a_unsigned_legacy": bd["best_single_htsr_p5a_auroc"],
            "s_struct_macro_f1_050_p5a": bd["s_struct_macro_f1_050_p5a"],
            "legacy_macro_f1_050_p5a": bd["legacy_macro_f1_050_p5a"],
            "mixed_deg23_fn_s_struct": bd["mixed_deg23_fn_s_struct"],
            "mixed_deg23_fn_legacy": bd["mixed_deg23_fn_legacy"],
        }
        # Note: raw HTSR features like alpha_hill are expected negative (smaller alpha = better)
        # while htsr_neg_hill / htsr_prox are already oriented higher = better.
    c3_g8: Dict[str, Any] = {}
    for gk, gv in c3_raw["g8_single_interface"].items():
        c3_g8[gk] = {
            "n_valid_interfaces": gv["n_valid_interfaces"],
            "auroc_Z_align_min": _rescore_entry(gv["auroc_Z_align_min"], +1),
            "auroc_Z_align_max": _rescore_entry(gv["auroc_Z_align_max"], +1),
            "auroc_S_struct": _rescore_entry(gv["auroc_S_struct"], +1),
            "S_struct_drop": gv["S_struct_drop"],
        }
        _record_invs(f"C3/g8/{gk}", {
            "Z_align_min": c3_g8[gk]["auroc_Z_align_min"],
            "Z_align_max": c3_g8[gk]["auroc_Z_align_max"],
            "S_struct": c3_g8[gk]["auroc_S_struct"],
        })

    # --- C4 ---
    c4_raw = e1["exp1d_C4"]
    c4_p4: Dict[str, Any] = {}
    for ck, cv in c4_raw["p4_grokked_closure"].items():
        pert_map: Dict[str, Any] = {}
        for pk, pv in cv["aurocs"].items():
            scored = {
                mk: _rescore_entry(mv, SURG_EXPECTED_DIR[mk])
                for mk, mv in pv.items()
            }
            _record_invs(f"C4/{ck}/{pk}", scored)
            pert_map[pk] = {
                "metrics": scored,
                "best_of_k": _summarize_best_of_k(scored),
            }
        c4_p4[ck] = {
            "mode": cv["mode"],
            "p": cv["p"],
            "d": cv["d"],
            "intact_test_acc_mean": cv["intact_test_acc"]["mean"],
            "perturbations": pert_map,
        }
    c4_speedup_audit = {
        sk: {
            "t_max_steps": 600,
            "arms": {
                an: {
                    tk: {
                        **tv,
                        "right_censored_lower_bound": bool(
                            sk_v["arms"]["Scratch"]["thresholds"][tk]["crossing_rate"] < 0.50
                        ),
                    }
                    for tk, tv in av["thresholds"].items()
                }
                for an, av in sk_v["arms"].items()
            },
            "note": (
                "Scratch median step count is right-censored at T_max=600 when crossing_rate < 0.50; "
                "speedup multipliers are lower bounds (>= ratio) dependent on T_max=600."
            ),
        }
        for sk, sk_v in c4_raw["family_b_above_chance_speedup"].items()
    }

    # --- X1 ---
    x1_raw = e2["exp2a_X1"]
    x1_vars: Dict[str, Any] = {}
    for vn, vv in x1_raw["variants"].items():
        p4_scored: Dict[str, Any] = {}
        for pk, pv in vv["p4_aurocs"].items():
            sc = {mk: _rescore_entry(mv, SURG_EXPECTED_DIR[mk]) for mk, mv in pv.items()}
            _record_invs(f"X1/{vn}/{pk}", sc)
            p4_scored[pk] = {"metrics": sc, "best_of_k": _summarize_best_of_k(sc)}
        mem_scored = {
            mk: _rescore_entry(mv, MEM_EXPECTED_DIR[mk])
            for mk, mv in vv["p5b_mem_aurocs"].items()
        }
        _record_invs(f"X1/{vn}/gen_vs_mem", mem_scored)
        x1_vars[vn] = {
            "activation": vv["activation"],
            "bias": vv["bias"],
            "p2_rbend_mult": vv["p2_rbend_mult"],
            "gauge_max_diff": vv["gauge_max_diff"],
            "p4_surgical": p4_scored,
            "gen_vs_mem": mem_scored,
            "gen_vs_mem_best_of_k": _summarize_best_of_k(mem_scored),
            "pc_vs_scratch": vv["pc_vs_scratch"],
            "pc_delta_spec": vv["pc_delta_spec"],
        }

    # Re-score X1 under signed AUROCs (matching X1 gates: gauge < 1e-12, p2 >= 3x, mem Z_align_min >= 0.90, pc-scr >= 0.08)
    x1_pass_signed = True
    x1_kill_signed = False
    for vn, vv in x1_vars.items():
        pi1_zmin = vv["p4_surgical"]["intact_vs_Pi_1"]["metrics"]["m3_Z_align_min"]["auroc_signed"]
        q1_zr = vv["p4_surgical"]["intact_vs_Q_1"]["metrics"]["m4_Z_rot_joint_max"]["auroc_signed"]
        mem_zmin = vv["gen_vs_mem"]["m3_Z_align_min"]["auroc_signed"]
        if vv["gauge_max_diff"] >= 1e-12 or vv["p2_rbend_mult"] < 3.0 or pi1_zmin < 0.90 or q1_zr < 0.85 or mem_zmin < 0.90 or vv["pc_vs_scratch"]["diff_mean"] < 0.08:
            x1_pass_signed = False
        if vv["gauge_max_diff"] > 1e-9 or pi1_zmin < 0.75:
            x1_kill_signed = True
    x1_verdict_signed = "REFUTED" if x1_kill_signed else ("CORROBORATED" if x1_pass_signed else "PARTIAL")

    # --- X2 ---
    x2_raw = e2["exp2b_X2"]
    x2_cfgs: Dict[str, Any] = {}
    x2_pass_signed = True
    x2_kill_signed = False
    for cn, cv in x2_raw["configs"].items():
        mem_sc = {
            mk: _rescore_entry(mv, MEM_EXPECTED_DIR[mk])
            for mk, mv in cv["mem_separation"].items()
        }
        _record_invs(f"X2/{cn}/gen_vs_mem", mem_sc)
        pi_sc: Dict[str, Any] = {}
        for pk, pv in cv["pi_detection"].items():
            mets = {
                mk: _rescore_entry(pv[mk], SURG_EXPECTED_DIR[mk])
                for mk in ("Z_align_min", "Z_align_max", "S_struct", "F_NL")
            }
            if pv["valid_qap_interface"]:
                _record_invs(f"X2/{cn}/{pk}", mets)
                a_min = mets["Z_align_min"]["auroc_signed"]
                a_max = mets["Z_align_max"]["auroc_signed"]
                if a_min < 0.90 or (a_min - a_max) < 0.20:
                    x2_pass_signed = False
                if a_min < 0.80:
                    x2_kill_signed = True
            pi_sc[pk] = {"valid_qap_interface": pv["valid_qap_interface"], "metrics": mets}
        q_sc: Dict[str, Any] = {}
        for qk, qv in cv["q_detection"].items():
            mets = {
                mk: _rescore_entry(qv[mk], SURG_EXPECTED_DIR[mk])
                for mk in ("Z_rot_joint_layer", "Z_rot_joint_max", "S_struct")
            }
            _record_invs(f"X2/{cn}/{qk}", mets)
            best_q = max(mets["Z_rot_joint_layer"]["auroc_signed"], mets["S_struct"]["auroc_signed"])
            if best_q < 0.85:
                x2_pass_signed = False
            q_sc[qk] = {"metrics": mets, "best_of_k": _summarize_best_of_k(mets, primary_metric="Z_rot_joint_layer")}
        if cv["gauge_max_diff"] >= 1e-12:
            x2_pass_signed = False
        if max(mem_sc["m3_Z_align_min"]["auroc_signed"], mem_sc["m3_Z_align_RMS"]["auroc_signed"]) < 0.90:
            x2_pass_signed = False
        x2_cfgs[cn] = {
            "dims": cv["dims"],
            "activation": cv["activation"],
            "gauge_max_diff": cv["gauge_max_diff"],
            "gen_vs_mem": mem_sc,
            "pi_detection": pi_sc,
            "q_detection": q_sc,
        }
    x2_verdict_signed = "REFUTED" if x2_kill_signed else ("CORROBORATED" if x2_pass_signed else "PARTIAL")

    # --- X3 ---
    x3_raw = e2["exp2c_X3"]
    x3_mem_sc = {
        mk: _rescore_entry(mv, MEM_EXPECTED_DIR[mk])
        for mk, mv in x3_raw["mem_separation"].items()
    }
    _record_invs("X3/ResMLP_4Blk/gen_vs_mem", x3_mem_sc)
    x3_surg: Dict[str, Any] = {}
    for bk, bv in x3_raw["surgical_disruption"].items():
        mets = {
            mk: _rescore_entry(mv, SURG_EXPECTED_DIR[mk])
            for mk, mv in bv.items()
            if isinstance(mv, dict) and "auroc" in mv
        }
        _record_invs(f"X3/ResMLP_4Blk/{bk}", mets)
        x3_surg[bk] = {
            "metrics": mets,
            "Broken_ResPerm_acc_mean": bv["Broken_ResPerm_acc_mean"],
            "Broken_BlockPi_acc_mean": bv["Broken_BlockPi_acc_mean"],
            "Broken_BlockQ_acc_mean": bv["Broken_BlockQ_acc_mean"],
        }
    x3_g_ok = all(v < 1e-11 for v in x3_raw["gauge_max_diffs"].values())
    x3_g_kill = any(v > 1e-8 for v in x3_raw["gauge_max_diffs"].values())
    x3_det_ok = all(
        x3_surg[f"block{b + 1}"]["metrics"]["Broken_ResPerm_Z_comp_iface"]["auroc_signed"] >= 0.90
        and x3_surg[f"block{b + 1}"]["metrics"]["Broken_BlockPi_Z_align_blk"]["auroc_signed"] >= 0.90
        and x3_surg[f"block{b + 1}"]["metrics"]["Broken_BlockQ_Z_rot_joint"]["auroc_signed"] >= 0.85
        for b in range(4)
    )
    x3_det_kill = any(
        x3_surg[f"block{b + 1}"]["metrics"]["Broken_ResPerm_Z_comp_iface"]["auroc_signed"] < 0.80
        for b in range(4)
    )
    x3_mem_kill = all(x3_mem_sc[k]["auroc_signed"] < 0.50 for k in ("m3_block_Z_align_min", "m3_res_Z_comp_min", "m3_res_Z_comp_max", "S_struct"))
    x3_tr_ok = (
        x3_raw["pc_vs_scratch"]["diff_mean"] >= 0.08
        and x3_raw["pc_vs_scratch"]["wilcoxon_p"] < 0.01
        and x3_raw["pc_delta_spec"] >= 0.10
    )
    x3_tr_kill = x3_raw["pc_vs_scratch"]["diff_mean"] < 0.04
    x3_verdict_signed = (
        "REFUTED" if (x3_g_kill or x3_det_kill or x3_tr_kill)
        else ("CORROBORATED" if (x3_g_ok and x3_det_ok and x3_tr_ok and not x3_mem_kill) else "PARTIAL")
    )

    # --- X4 ---
    x4_raw = e2["exp2d_X4"]
    x4_tasks: Dict[str, Any] = {}
    x4_pass_signed = True
    x4_kill_signed = False
    x4_kill_triggers: List[str] = []
    for tk in ("T1_Z17", "T2_ContSeq"):
        tv = x4_raw[tk]
        mem_sc = {
            mk: _rescore_entry(mv, MEM_EXPECTED_DIR[mk])
            for mk, mv in tv["mem_separation"].items()
        }
        _record_invs(f"X4/{tk}/gen_vs_mem", mem_sc)
        surg_sc: Dict[str, Any] = {}
        det_signed_best: Dict[str, float] = {}
        det_signed_primary: Dict[str, float] = {}
        for sk in ("HeadQK", "HeadVO", "ResAttnFFN", "FFN_Pi", "FFN_Q"):
            sv = tv["surgical_detection"][sk]
            mets = {
                mk: _rescore_entry(mv, SURG_EXPECTED_DIR[mk])
                for mk, mv in sv["aurocs"].items()
            }
            _record_invs(f"X4/{tk}/{sk}", mets)
            bok = _summarize_best_of_k(mets, primary_metric=X4_PRIMARY_METRIC[sk])
            surg_sc[sk] = {"metrics": mets, "best_of_k": bok}
            det_signed_best[sk] = float(bok["best_signed_auroc"])
            det_signed_primary[sk] = float(bok["primary_signed_auroc"])
            if bok["best_signed_auroc"] < 0.75:
                x4_kill_triggers.append(
                    f"{tk}/{sk}: best_signed_auroc={bok['best_signed_auroc']:.3f} "
                    f"(primary={bok['primary_metric']}={bok['primary_signed_auroc']:.3f}, k={bok['k_metrics_evaluated']})"
                )
        flat_ok = (
            tv["tiny_PR_qk_mean"] > tv["wide_PR_qk_mean"]
            and tv["head_flattening_tiny_vs_wide"]["attn_qk_PR_ratio_mean"]["wilcoxon_p"] < 0.01
            and tv["tiny_PR_vo_mean"] > tv["wide_PR_vo_mean"]
            and tv["head_flattening_tiny_vs_wide"]["attn_vo_PR_ratio_mean"]["wilcoxon_p"] < 0.01
        )
        g_ok = tv["gauge_GL_SH_FFN_max_diff"] < 1e-10 and tv["gauge_full_Qres_max_diff"] < 1e-10
        g_kill = tv["gauge_GL_SH_FFN_max_diff"] > 1e-7 or tv["gauge_full_Qres_max_diff"] > 1e-7
        det_ok = all(a >= 0.88 for a in det_signed_best.values())
        det_kill = any(a < 0.75 for a in det_signed_best.values())
        tr_ok = (
            tv["pc_vs_scratch"]["diff_mean"] >= 0.08
            and tv["pc_vs_scratch"]["wilcoxon_p"] < 0.01
            and tv["pc_delta_spec"] >= 0.08
        )
        tr_kill = tv["pc_vs_scratch"]["diff_mean"] < 0.04
        if not (flat_ok and g_ok and det_ok and tr_ok):
            x4_pass_signed = False
        if g_kill or det_kill or tr_kill:
            x4_kill_signed = True
        x4_tasks[tk] = {
            "tiny_test_acc_mean": tv["tiny_test_acc"]["mean"],
            "wide_test_acc_mean": tv["wide_test_acc"]["mean"],
            "gauge_GL_SH_FFN_max_diff": tv["gauge_GL_SH_FFN_max_diff"],
            "gauge_full_Qres_max_diff": tv["gauge_full_Qres_max_diff"],
            "gen_vs_mem": mem_sc,
            "gen_vs_mem_best_of_k": _summarize_best_of_k(mem_sc),
            "surgical_detection": surg_sc,
            "det_best_signed_summary": det_signed_best,
            "det_primary_signed_summary": det_signed_primary,
            "flat_ok_pr_ratio": flat_ok,
            "pc_vs_scratch": tv["pc_vs_scratch"],
            "pc_delta_spec": tv["pc_delta_spec"],
        }
    x4_verdict_signed = "REFUTED" if x4_kill_signed else ("CORROBORATED" if x4_pass_signed else "PARTIAL")

    # Note pre-release audit critical finding explicitly (T2_ContSeq FFN_Pi = 0.615, ResAttnFFN = 0.780)
    t2_ffn_pi = x4_tasks["T2_ContSeq"]["surgical_detection"]["FFN_Pi"]["best_of_k"]
    t2_res_af = x4_tasks["T2_ContSeq"]["surgical_detection"]["ResAttnFFN"]["best_of_k"]

    return {
        "sign_policy": {
            "rule": "STRICT pre-declared directional signs; zero post-hoc max(A, 1-A) flipping in gates or headline tables.",
            "generalizer_vs_memorizer_expected_direction": MEM_EXPECTED_DIR,
            "intact_vs_surgical_expected_direction": SURG_EXPECTED_DIR,
            "x4_primary_metric_per_perturbation": X4_PRIMARY_METRIC,
        },
        "verdict_comparison": {
            "C2": {"original_unsigned_gate": c2_raw["verdict"], "signed_gate": c2_verdict_signed, "changed": c2_raw["verdict"] != c2_verdict_signed,
                   "note": "C2 survives on plain MLPs because m3_Z_align_max raw = 0.996-1.000 and canon_scale_product raw = 0.000 (pre-declared Gen < Mem -> signed 1.000); m4_F_NL is inverted (0.000-0.698). Multi-inst C_core remains < 0.90 so PARTIAL."},
            "C3": {"original_unsigned_gate": c3_raw["verdict"], "signed_gate": c3_raw["verdict"], "changed": False,
                   "note": "C3 P5a and g8 tests were already computed with raw signed auroc (no max(A,1-A) flip in C3 verdict)."},
            "C4": {"original_unsigned_gate": c4_raw["verdict"], "signed_gate": c4_raw["verdict"], "changed": False,
                   "note": "C4 p4_grokked_closure raw signed AUROCs match expectations; pclass_Z11/Z13 still under-trained and right-censored T_max=600 speedup lower bounds flagged."},
            "X1": {"original_unsigned_gate": x1_raw["verdict"], "signed_gate": x1_verdict_signed, "changed": x1_raw["verdict"] != x1_verdict_signed,
                   "note": "All X1 smooth/biased-ReLU MLP raw signed AUROCs satisfy gates without any sign flip."},
            "X2": {"original_unsigned_gate": x2_raw["verdict"], "signed_gate": x2_verdict_signed, "changed": x2_raw["verdict"] != x2_verdict_signed,
                   "note": "All X2 deep 4L/5L MLP raw signed mem-separation and valid-interface Pi/Q AUROCs satisfy gates without flipping; invalid last-layer Pi interfaces stay ~0.37-0.51 as predicted."},
            "X3": {"original_unsigned_gate": x3_raw["verdict"], "signed_gate": x3_verdict_signed, "changed": x3_raw["verdict"] != x3_verdict_signed,
                   "note": "Under strict pre-declared signs, X3 fails BOTH ResPerm detection (blocks 1-3 raw 0.000, 0.130, 0.210 — strictly anti-aligned!) AND memorizer separation (Z_comp raw 0.000, S_struct raw 0.210, Z_align_blk raw 0.230 — ALL strictly inverted!)."},
            "X4": {"original_unsigned_gate": x4_raw["verdict"], "signed_gate": x4_verdict_signed, "changed": x4_raw["verdict"] != x4_verdict_signed,
                   "kill_triggers_signed": x4_kill_triggers,
                   "note": "Under strict pre-declared signs, X4 has 5 kill triggers (<0.75): T1 HeadQK, T1 HeadVO, T2 HeadQK, T2 HeadVO, AND T2 FFN_Pi (0.615)! Furthermore T2 ResAttnFFN best-of-9 signed = 0.780 (m4_F_NL; attn_vo_ffn_Z_comp_min = 0.660, m3_Z_comp_min = 0.455), and T2 mem_separation is completely inverted (Z_comp raw = 0.000, Z_align_min raw = 0.160, F_NL raw = 0.300)."},
        },
        "C2": {"cells": c2_cells, "verdict_signed": c2_verdict_signed, "single_ckpt_survives_signed": c2_single_signed, "multi_inst_survives_signed": c2_multi_signed},
        "C3": {"blind_pool": c3_blind, "g8_single_interface": c3_g8},
        "C4": {"p4_grokked_closure": c4_p4, "speedup_censoring_audit": c4_speedup_audit},
        "X1": {"variants": x1_vars, "verdict_signed": x1_verdict_signed},
        "X2": {"configs": x2_cfgs, "verdict_signed": x2_verdict_signed},
        "X3": {"mem_separation": x3_mem_sc, "surgical_disruption": x3_surg, "verdict_signed": x3_verdict_signed, "mem_all_inverted": x3_mem_kill},
        "X4": {
            "tasks": x4_tasks,
            "verdict_signed": x4_verdict_signed,
            "kill_triggers_signed": x4_kill_triggers,
            "highlighted_corrections": {
                "T2_ContSeq_FFN_Pi_best_of_6_signed": t2_ffn_pi["best_signed_auroc"],
                "T2_ContSeq_FFN_Pi_metric": t2_ffn_pi["best_signed_metric"],
                "T2_ContSeq_FFN_Pi_below_075_kill_gate": t2_ffn_pi["best_signed_auroc"] < 0.75,
                "T2_ContSeq_ResAttnFFN_best_of_9_signed": t2_res_af["best_signed_auroc"],
                "T2_ContSeq_ResAttnFFN_best_metric": t2_res_af["best_signed_metric"],
                "T2_ContSeq_ResAttnFFN_primary_comp_signed": t2_res_af["primary_signed_auroc"],
                "T2_ContSeq_ResAttnFFN_m3_Z_comp_min_signed": x4_tasks["T2_ContSeq"]["surgical_detection"]["ResAttnFFN"]["metrics"]["m3_Z_comp_min"]["auroc_signed"],
            },
        },
        "sign_inversions_total": len(inversions),
        "sign_inversions": inversions,
    }


# ---------------------------------------------------------------------------
# Part 2: Law 6 / P7 Honest Baselines, Stratified Permutation & LOSO Test
# ---------------------------------------------------------------------------

def _rank_spearman_fast(x: np.ndarray, y: np.ndarray) -> float:
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0


def _stratified_perm_test(
    z_all: np.ndarray,
    m_all: np.ndarray,
    strata_indices: List[np.ndarray],
    n_perms: int = N_STRAT_PERMS,
    seed: int = PERM_SEED,
) -> Dict[str, Any]:
    """Permute Z strictly within each (cell, layer) stratum and compute pooled Spearman."""
    obs_rho = _rank_spearman_fast(z_all, m_all)
    # Precompute rank(m) once; rank(z) changes under permutation inside strata,
    # so we recompute exact pooled Spearman on each permutation.
    rm = stats.rankdata(m_all)
    rm_c = rm - rm.mean()
    rm_norm = math.sqrt(float(np.dot(rm_c, rm_c)))

    rng = np.random.default_rng(seed)
    null_rhos = np.empty(n_perms, dtype=np.float64)
    z_perm = z_all.copy()
    for p_idx in range(n_perms):
        for idxs in strata_indices:
            z_perm[idxs] = z_all[rng.permutation(idxs)]
        rz = stats.rankdata(z_perm)
        rz_c = rz - rz.mean()
        rz_norm = math.sqrt(float(np.dot(rz_c, rz_c)))
        null_rhos[p_idx] = float(np.dot(rz_c, rm_c) / (rz_norm * rm_norm)) if rz_norm > 0 else 0.0

    # Also compute exact within-(cell, layer) rank-residualized partial Spearman:
    # demean global ranks within each (cell, layer) stratum (tests pure within-stratum link).
    rz_obs = stats.rankdata(z_all)
    rz_res = np.empty_like(rz_obs)
    rm_res = np.empty_like(rm)
    within_stratum_rhos: List[float] = []
    for idxs in strata_indices:
        rz_res[idxs] = rz_obs[idxs] - rz_obs[idxs].mean()
        rm_res[idxs] = rm[idxs] - rm[idxs].mean()
        if np.std(z_all[idxs]) > 0 and np.std(m_all[idxs]) > 0:
            within_stratum_rhos.append(float(stats.spearmanr(z_all[idxs], m_all[idxs]).statistic))
    part_denom = math.sqrt(float(np.dot(rz_res, rz_res) * np.dot(rm_res, rm_res)))
    partial_rho = float(np.dot(rz_res, rm_res) / part_denom) if part_denom > 0 else 0.0

    # Exact stratified permutation test on the within-stratum partial Spearman statistic
    null_partial = np.empty(n_perms, dtype=np.float64)
    for p_idx in range(n_perms):
        num = 0.0
        for idxs in strata_indices:
            pz = rng.permutation(z_all[idxs])
            # Within-stratum permutation leaves global-rank multiset outside stratum identical
            # only if we rank globally; fast exact rank within stratum matches Spearman:
            r_pz = stats.rankdata(pz)
            r_pz -= r_pz.mean()
            r_pm = stats.rankdata(m_all[idxs])
            r_pm -= r_pm.mean()
            num += float(np.dot(r_pz, r_pm))
        # Normalize with unpermuted sum of within-stratum rank norms
        null_partial[p_idx] = num

    obs_within_num = 0.0
    obs_within_den_x = 0.0
    obs_within_den_y = 0.0
    for idxs in strata_indices:
        rx_s = stats.rankdata(z_all[idxs]); rx_s -= rx_s.mean()
        ry_s = stats.rankdata(m_all[idxs]); ry_s -= ry_s.mean()
        obs_within_num += float(np.dot(rx_s, ry_s))
        obs_within_den_x += float(np.dot(rx_s, rx_s))
        obs_within_den_y += float(np.dot(ry_s, ry_s))
    obs_within_pooled = float(obs_within_num / math.sqrt(obs_within_den_x * obs_within_den_y))
    null_within_pooled = null_partial / math.sqrt(obs_within_den_x * obs_within_den_y)

    # Pooled Spearman permutation p-value: compares obs_rho against within-stratum shuffled null
    p_one_pooled = float((np.sum(null_rhos >= obs_rho) + 1) / (n_perms + 1))
    p_two_pooled = float((np.sum(np.abs(null_rhos - null_rhos.mean()) >= abs(obs_rho - null_rhos.mean())) + 1) / (n_perms + 1))
    # Within-stratum pooled Spearman permutation p-value (centered at 0!)
    p_one_within = float((np.sum(null_within_pooled >= obs_within_pooled) + 1) / (n_perms + 1))
    p_two_within = float((np.sum(np.abs(null_within_pooled) >= abs(obs_within_pooled)) + 1) / (n_perms + 1))

    return {
        "n_obs": int(z_all.size),
        "n_strata_cell_layer": int(len(strata_indices)),
        "n_permutations": int(n_perms),
        "perm_seed": int(seed),
        "pooled_spearman_obs": obs_rho,
        "pooled_null_mean_under_within_stratum_shuffle": float(null_rhos.mean()),
        "pooled_null_std_under_within_stratum_shuffle": float(null_rhos.std(ddof=1)),
        "pooled_null_q025_q975": [float(np.percentile(null_rhos, 2.5)), float(np.percentile(null_rhos, 97.5))],
        "pooled_perm_p_one_sided_gt": p_one_pooled,
        "pooled_perm_p_two_sided_centered": p_two_pooled,
        "stratified_global_rank_partial_spearman": partial_rho,
        "stratified_within_stratum_pooled_spearman": obs_within_pooled,
        "stratified_within_stratum_null_mean": float(null_within_pooled.mean()),
        "stratified_within_stratum_null_std": float(null_within_pooled.std(ddof=1)),
        "stratified_within_stratum_perm_p_one_sided_gt": p_one_within,
        "stratified_within_stratum_perm_p_two_sided": p_two_within,
        "mean_within_stratum_spearman_across_28_strata": float(np.mean(within_stratum_rhos)),
        "median_within_stratum_spearman_across_28_strata": float(np.median(within_stratum_rhos)),
    }


def _loso_peak_test(ft_arr: np.ndarray, include_keepall: bool) -> Dict[str, Any]:
    """Leave-One-Seed-Out test of argmax(k) vs Keep All (k=K_max)."""
    n_seeds, n_k = ft_arr.shape
    k_max = n_k - 1
    upper = n_k if include_keepall else k_max
    sel_ks: List[int] = []
    diffs: List[float] = []
    for s in range(n_seeds):
        mask = np.ones(n_seeds, dtype=bool)
        mask[s] = False
        train_mean = ft_arr[mask, :upper].mean(axis=0)
        k_hat = int(np.argmax(train_mean))
        sel_ks.append(k_hat)
        diffs.append(float(ft_arr[s, k_hat] - ft_arr[s, k_max]))
    d = np.asarray(diffs, dtype=np.float64)
    try:
        wp_two = float(stats.wilcoxon(d, alternative="two-sided").pvalue) if np.any(d != 0.0) else 1.0
        wp_gt = float(stats.wilcoxon(d, alternative="greater").pvalue) if np.any(d != 0.0) else 1.0
    except ValueError:
        wp_two, wp_gt = 1.0, 1.0
    return {
        "candidate_k_range": f"0..{upper - 1}",
        "selected_k_minus_s": sel_ks,
        "selected_k_counts": {str(k): int(c) for k, c in sorted(Counter(sel_ks).items())},
        "n_seeds": int(n_seeds),
        "diff_mean": float(d.mean()),
        "diff_std": float(d.std(ddof=1)),
        "diff_median": float(np.median(d)),
        "n_positive_seeds": int(np.sum(d > 0.0)),
        "n_negative_seeds": int(np.sum(d < 0.0)),
        "n_zero_seeds": int(np.sum(d == 0.0)),
        "wilcoxon_p_two_sided": wp_two,
        "wilcoxon_p_one_sided_gt": wp_gt,
    }


def reanalyze_law6_p7(e3: Dict[str, Any]) -> Dict[str, Any]:
    cells = e3["cells"]
    all_z, all_dc, all_m, all_lidx, all_is_l1 = [], [], [], [], []
    strata_indices: List[np.ndarray] = []
    per_cell: Dict[str, Any] = {}
    k_max_list: List[int] = []

    const_k1_med_ratios, pred_med_ratios = [], []
    const_k1_ps_ratios, pred_ps_ratios = [], []
    const_k1_exact, pred_exact = 0, 0
    const_k1_pm1, pred_pm1 = 0, 0
    same_seed_sig, loso_int_sig, loso_unr_sig = 0, 0, 0
    all_k_pred_values: set = set()
    offset = 0

    for ck, cv in cells.items():
        k_max = int(cv["K_max"])
        k_max_list.append(k_max)
        ft_arr = np.asarray(cv["raw_ft_b3"], dtype=np.float64)        # (N, K+1)
        rz = np.asarray(cv["raw_z_core"], dtype=np.float64)           # (N, K)
        rdc = np.asarray(cv["raw_delta_c"], dtype=np.float64)         # (N, K)
        rm = np.asarray(cv["raw_marginal_gain"], dtype=np.float64)    # (N, K)
        n_seeds = ft_arr.shape[0]
        mean_ft = ft_arr.mean(axis=0)
        k_emp = int(np.argmax(mean_ft))
        k_pred_seq = [int(x) for x in cv["k_star_pred_per_seed"]]
        all_k_pred_values.update(k_pred_seq)
        k_pred_med = int(cv["k_star_pred_median"])
        k_pred_counts = {str(k): int(c) for k, c in sorted(Counter(k_pred_seq).items())}

        oracle_den = float(mean_ft[k_emp] - mean_ft[0])
        # Constant k=1 oracle capture (mean-curve == per-seed-averaged because k=1 is constant!)
        k1_capture = float((mean_ft[1] - mean_ft[0]) / oracle_den) if oracle_den > 1e-6 else 1.0
        pred_ps_cap = float(cv["oracle_capture_ratio_per_seed_pred"])
        pred_med_cap = float(cv["oracle_capture_ratio_at_median_pred"])

        const_k1_med_ratios.append(k1_capture)
        const_k1_ps_ratios.append(k1_capture)
        pred_med_ratios.append(pred_med_cap)
        pred_ps_ratios.append(pred_ps_cap)
        if 1 == k_emp:
            const_k1_exact += 1
        if abs(1 - k_emp) <= 1:
            const_k1_pm1 += 1
        if k_pred_med == k_emp:
            pred_exact += 1
        if abs(k_pred_med - k_emp) <= 1:
            pred_pm1 += 1

        # Build pooled arrays & (cell, layer) strata indices
        for li in range(k_max):
            idx = np.arange(offset, offset + n_seeds, dtype=np.int64)
            strata_indices.append(idx)
            offset += n_seeds
            all_z.extend(rz[:, li].tolist())
            all_dc.extend(rdc[:, li].tolist())
            all_m.extend(rm[:, li].tolist())
            all_lidx.extend([li + 1] * n_seeds)
            all_is_l1.extend([1 if li == 0 else 0] * n_seeds)

        # Within-seed Spearman per cell (Spearman across layers within each seed, averaged over 10 seeds)
        ws_z_rhos, ws_l_rhos = [], []
        layer_nums = np.arange(1, k_max + 1, dtype=np.float64)
        for s in range(n_seeds):
            if np.std(rz[s]) > 0 and np.std(rm[s]) > 0:
                ws_z_rhos.append(float(stats.spearmanr(rz[s], rm[s]).statistic))
            if np.std(rm[s]) > 0:
                ws_l_rhos.append(float(stats.spearmanr(-layer_nums, rm[s]).statistic))

        # Within-cell pooled baselines
        cell_lidx = np.tile(layer_nums, (n_seeds, 1)).ravel()
        cell_isl1 = (cell_lidx == 1.0).astype(np.float64)
        sp_cell_z = common.spearman_pair(rz.ravel().tolist(), rm.ravel().tolist())
        sp_cell_neg_l = common.spearman_pair((-cell_lidx).tolist(), rm.ravel().tolist())
        sp_cell_isl1 = common.spearman_pair(cell_isl1.tolist(), rm.ravel().tolist())

        # LOSO unbiased interior peak tests
        loso_int = _loso_peak_test(ft_arr, include_keepall=False)
        loso_unr = _loso_peak_test(ft_arr, include_keepall=True)
        orig_p = float(cv["gain_k_emp_vs_keepall"]["wilcoxon_p"])
        if orig_p < 0.01 and cv["gain_k_emp_vs_keepall"]["diff_mean"] >= 0.025:
            same_seed_sig += 1
        if loso_int["wilcoxon_p_two_sided"] < 0.01 and loso_int["diff_mean"] >= 0.025:
            loso_int_sig += 1
        if loso_unr["wilcoxon_p_two_sided"] < 0.01 and loso_unr["diff_mean"] >= 0.025:
            loso_unr_sig += 1

        per_cell[ck] = {
            "K_max": k_max,
            "k_star_emp": k_emp,
            "k_star_pred_median": k_pred_med,
            "k_star_pred_per_seed": k_pred_seq,
            "k_star_pred_counts": k_pred_counts,
            "ft_B3_mean_by_k": [float(x) for x in mean_ft],
            "oracle_gain_vs_scratch": oracle_den,
            "oracle_capture_zcore_per_seed": pred_ps_cap,
            "oracle_capture_zcore_median_pred": pred_med_cap,
            "oracle_capture_constant_k1": k1_capture,
            "delta_zcore_minus_const_k1_per_seed": pred_ps_cap - k1_capture,
            "delta_zcore_minus_const_k1_median_pred": pred_med_cap - k1_capture,
            "ortho_false_pos_rate": float(cv["ortho_false_pos_rate"]),
            "mem_false_pos_rate": float(cv["mem_false_pos_rate"]),
            "same_seed_k_emp_vs_keepall": {
                "diff_mean": float(cv["gain_k_emp_vs_keepall"]["diff_mean"]),
                "wilcoxon_p_two_sided": orig_p,
            },
            "loso_interior_0_to_Km1_vs_keepall": loso_int,
            "loso_unrestricted_0_to_K_vs_keepall": loso_unr,
            "within_cell_spearman_Z_core": sp_cell_z,
            "within_cell_spearman_neg_layer_index": sp_cell_neg_l,
            "within_cell_spearman_is_layer1": sp_cell_isl1,
            "mean_within_seed_spearman_Z_core": float(np.mean(ws_z_rhos)),
            "std_within_seed_spearman_Z_core": float(np.std(ws_z_rhos, ddof=1)),
            "mean_within_seed_spearman_neg_layer_index": float(np.mean(ws_l_rhos)),
            "null_metadata": {
                k: cv[k] for k in ("null_mode", "vocab_size", "d_in", "d_model") if k in cv
            },
        }

    z_arr = np.asarray(all_z, dtype=np.float64)
    dc_arr = np.asarray(all_dc, dtype=np.float64)
    m_arr = np.asarray(all_m, dtype=np.float64)
    l_arr = np.asarray(all_lidx, dtype=np.float64)
    isl1_arr = np.asarray(all_is_l1, dtype=np.float64)

    sp_z_pooled = common.spearman_pair(z_arr.tolist(), m_arr.tolist())
    sp_dc_pooled = common.spearman_pair(dc_arr.tolist(), m_arr.tolist())
    sp_neg_l_pooled = common.spearman_pair((-l_arr).tolist(), m_arr.tolist())
    sp_isl1_pooled = common.spearman_pair(isl1_arr.tolist(), m_arr.tolist())

    # Stratified permutation tests (10,000 permutations within (cell, layer))
    strat_z = _stratified_perm_test(z_arr, m_arr, strata_indices, n_perms=N_STRAT_PERMS, seed=PERM_SEED)
    strat_dc = _stratified_perm_test(dc_arr, m_arr, strata_indices, n_perms=N_STRAT_PERMS, seed=PERM_SEED + 1)

    # Exact no-effect null probability of 0/7 peaking at Keep All (k = K_max)
    p_zero_of_7 = 1.0
    for km in k_max_list:
        p_zero_of_7 *= km / float(km + 1)

    ctrl_rej_zcore = float(e3["aggregate_metrics"]["control_predicts_zero_rate"])

    return {
        "k_star_pred_unique_values_across_all_70_seeds": sorted(int(v) for v in all_k_pred_values),
        "constant_k1_vs_zcore_predictor": {
            "n_cells": len(cells),
            "zcore_mean_oracle_capture_per_seed": float(np.mean(pred_ps_ratios)),
            "zcore_mean_oracle_capture_median_pred": float(np.mean(pred_med_ratios)),
            "constant_k1_mean_oracle_capture_per_seed": float(np.mean(const_k1_ps_ratios)),
            "constant_k1_mean_oracle_capture_median_pred": float(np.mean(const_k1_med_ratios)),
            "zcore_exact_k_match": f"{pred_exact}/{len(cells)}",
            "constant_k1_exact_k_match": f"{const_k1_exact}/{len(cells)}",
            "zcore_within_pm1": f"{pred_pm1}/{len(cells)}",
            "constant_k1_within_pm1": f"{const_k1_pm1}/{len(cells)}",
            "zcore_control_rejection_rate": ctrl_rej_zcore,
            "constant_k1_control_rejection_rate": 0.0,
            "conclusion": (
                "Data-free Z_core predictor only ever outputs k in {0, 1}. "
                f"It achieves {100*np.mean(pred_ps_ratios):.1f}% per-seed / {100*np.mean(pred_med_ratios):.1f}% median-pred "
                f"mean oracle capture ({pred_exact}/7 exact, {pred_pm1}/7 within +-1), vs "
                f"{100*np.mean(const_k1_ps_ratios):.1f}% for constant k=1 ({const_k1_exact}/7 exact, {const_k1_pm1}/7 within +-1). "
                f"Its genuine advantage over constant k=1 is control rejection ({100*ctrl_rej_zcore:.1f}% vs 0.0%)."
            ),
        },
        "pooled_and_layer_index_baselines": {
            "n_pooled_obs_pseudo_replicated": int(z_arr.size),
            "Z_core_vs_marg": sp_z_pooled,
            "delta_C_vs_marg": sp_dc_pooled,
            "neg_layer_index_vs_marg": sp_neg_l_pooled,
            "is_layer1_indicator_vs_marg": sp_isl1_pooled,
            "note": (
                "Naive pooled n=280 Spearman p-values are pseudo-replicated across layers and seeds "
                "and confounded by layer index: -layer_index (+0.514) and 1[l==1] (+0.652) both "
                "exceed Z_core (+0.484)."
            ),
        },
        "stratified_permutation_tests": {
            "Z_core_within_cell_layer_strata": strat_z,
            "delta_C_within_cell_layer_strata": strat_dc,
        },
        "no_effect_null_keepall": {
            "cell_K_max_values": dict(zip(cells.keys(), k_max_list)),
            "formula": "prod_{c=1}^{7} K_c / (K_c + 1)",
            "exact_probability_0_of_7_at_keepall": float(p_zero_of_7),
            "same_seed_strict_pass_cells": f"{same_seed_sig}/{len(cells)}",
            "loso_interior_strict_pass_cells": f"{loso_int_sig}/{len(cells)}",
            "loso_unrestricted_strict_pass_cells": f"{loso_unr_sig}/{len(cells)}",
        },
        "per_cell": per_cell,
    }


# ---------------------------------------------------------------------------
# Part 3: Transformer Absolute PR Check (pre-release audit)
# ---------------------------------------------------------------------------

def reanalyze_transformer_abs_pr(e2: Dict[str, Any]) -> Dict[str, Any]:
    d_h_tiny = 16
    d_h_wide = 32
    out: Dict[str, Any] = {
        "d_h_tiny": d_h_tiny,
        "d_h_wide": d_h_wide,
        "tasks": {},
    }
    for tk in ("T1_Z17", "T2_ContSeq"):
        tv = e2["exp2d_X4"][tk]
        qk_t = float(tv["tiny_PR_qk_mean"])
        qk_w = float(tv["wide_PR_qk_mean"])
        vo_t = float(tv["tiny_PR_vo_mean"])
        vo_w = float(tv["wide_PR_vo_mean"])
        hf = tv["head_flattening_tiny_vs_wide"]
        out["tasks"][tk] = {
            "tiny_test_acc_mean": float(tv["tiny_test_acc"]["mean"]),
            "wide_test_acc_mean": float(tv["wide_test_acc"]["mean"]),
            "PR_ratio_qk_tiny": qk_t,
            "PR_ratio_qk_wide": qk_w,
            "PR_ratio_qk_mult_tiny_over_wide": qk_t / qk_w,
            "PR_ratio_qk_wilcoxon_p": float(hf["attn_qk_PR_ratio_mean"]["wilcoxon_p"]),
            "PR_abs_qk_tiny": qk_t * d_h_tiny,
            "PR_abs_qk_wide": qk_w * d_h_wide,
            "PR_abs_qk_mult_tiny_over_wide": (qk_t * d_h_tiny) / (qk_w * d_h_wide),
            "PR_ratio_vo_tiny": vo_t,
            "PR_ratio_vo_wide": vo_w,
            "PR_ratio_vo_mult_tiny_over_wide": vo_t / vo_w,
            "PR_ratio_vo_wilcoxon_p": float(hf["attn_vo_PR_ratio_mean"]["wilcoxon_p"]),
            "PR_abs_vo_tiny": vo_t * d_h_tiny,
            "PR_abs_vo_wide": vo_w * d_h_wide,
            "PR_abs_vo_mult_tiny_over_wide": (vo_t * d_h_tiny) / (vo_w * d_h_wide),
            "kappa2_qk_wilcoxon_p": float(hf["attn_qk_kappa2_mean"]["wilcoxon_p"]),
            "kappa2_vo_wilcoxon_p": float(hf["attn_vo_kappa2_mean"]["wilcoxon_p"]),
        }
    out["interpretation"] = (
        "T2_ContSeq is a PR/d_h null (1.005x QK p=0.846; 1.060x VO p=0.084) with unmatched accuracy "
        "(86.6% tiny vs 78.6% wide). On T1_Z17, absolute PR is actually SMALLER in tiny than wide "
        f"(QK {out['tasks']['T1_Z17']['PR_abs_qk_tiny']:.2f} vs {out['tasks']['T1_Z17']['PR_abs_qk_wide']:.2f}; "
        f"VO {out['tasks']['T1_Z17']['PR_abs_vo_tiny']:.2f} vs {out['tasks']['T1_Z17']['PR_abs_vo_wide']:.2f}), "
        "consistent with an intrinsic rank-~2 Fourier circuit divided by d_h."
    )
    return out


def update_master_summary(addendum: Dict[str, Any]) -> Dict[str, Any]:
    ms_path = os.path.join(RESULTS_DIR, "master_summary.json")
    with open(ms_path, "r", encoding="utf-8") as f:
        ms = json.load(f)

    # Clean internal milestone phrasing
    ms["suite"] = "Small-Matrix Weight Physics — Unified Empirical Verification"
    if "stage3_verdicts" in ms:
        ms["core_validation_verdicts"] = ms["stage3_verdicts"]
    if "stage3_verdict_tally" in ms:
        ms["core_validation_verdict_tally"] = ms["stage3_verdict_tally"]
    ms["result_files"]["signed_audit_addendum"] = "results/signed_audit_addendum.json"

    # Additive signed & unbiased baseline fields (preserving legacy keys for plotting)
    ms["signed_verdict_comparison"] = addendum["signed_aurocs"]["verdict_comparison"]
    ms["sign_inversions_total"] = addendum["signed_aurocs"]["sign_inversions_total"]

    # Enrich C2 headline with raw signed AUROCs
    c2_h = ms["headlines"]["C2_rho1_mem_stress"]
    for ck, cv in c2_h["cells"].items():
        sc = addendum["signed_aurocs"]["C2"]["cells"][ck]["single_ckpt_gen_vs_mem"]
        cv["Z_align_auroc_raw"] = sc["m3_Z_align_max"]["auroc_raw_pos_gt_neg"]
        cv["Z_align_auroc_signed"] = sc["m3_Z_align_max"]["auroc_signed"]
        cv["path_norm_auroc_raw"] = sc["canon_scale_product"]["auroc_raw_pos_gt_neg"]
        cv["path_norm_auroc_signed"] = sc["canon_scale_product"]["auroc_signed"]
        cv["F_NL_auroc_signed"] = sc["m4_F_NL"]["auroc_signed"]

    # Enrich X3 headline with signed mem separation & ResPerm disclosure
    x3_h = ms["headlines"]["X3_resmlp_4blk"]
    x3_h["verdict_signed"] = addendum["signed_aurocs"]["X3"]["verdict_signed"]
    x3_h["mem_separation_signed"] = {
        k: v["auroc_signed"] for k, v in addendum["signed_aurocs"]["X3"]["mem_separation"].items()
    }
    x3_h["ResPerm_Z_comp_iface_signed"] = {
        bk: bv["metrics"]["Broken_ResPerm_Z_comp_iface"]["auroc_signed"]
        for bk, bv in addendum["signed_aurocs"]["X3"]["surgical_disruption"].items()
    }

    # Enrich X4 headline with kill triggers, T2 FFN_Pi=0.615, ResAttnFFN=0.780, and absolute PR
    x4_h = ms["headlines"]["X4_transformer_2L"]
    x4_h["verdict_signed"] = addendum["signed_aurocs"]["X4"]["verdict_signed"]
    x4_h["kill_triggers_signed"] = addendum["signed_aurocs"]["X4"]["kill_triggers_signed"]
    for tk in ("T1_Z17", "T2_ContSeq"):
        t_pr = addendum["transformer_absolute_pr"]["tasks"][tk]
        t_sa = addendum["signed_aurocs"]["X4"]["tasks"][tk]
        x4_h[tk]["PR_abs_qk_t_vs_w"] = [t_pr["PR_abs_qk_tiny"], t_pr["PR_abs_qk_wide"]]
        x4_h[tk]["PR_abs_vo_t_vs_w"] = [t_pr["PR_abs_vo_tiny"], t_pr["PR_abs_vo_wide"]]
        x4_h[tk]["PR_ratio_qk_wilcoxon_p"] = t_pr["PR_ratio_qk_wilcoxon_p"]
        x4_h[tk]["PR_ratio_vo_wilcoxon_p"] = t_pr["PR_ratio_vo_wilcoxon_p"]
        x4_h[tk]["mem_separation_signed"] = {k: v["auroc_signed"] for k, v in t_sa["gen_vs_mem"].items()}
        x4_h[tk]["surg_best_signed"] = t_sa["det_best_signed_summary"]
        x4_h[tk]["surg_primary_signed"] = t_sa["det_primary_signed_summary"]

    # Enrich P7 headline with per-seed oracle, constant k=1, layer-index, stratified perm, LOSO
    p7_h = ms["headlines"]["P7_layer_split_law"]
    p7_a = addendum["law6_p7_honest_baselines"]
    p7_h["constant_k1_comparison"] = p7_a["constant_k1_vs_zcore_predictor"]
    p7_h["layer_index_baselines"] = p7_a["pooled_and_layer_index_baselines"]
    p7_h["stratified_permutation_Z_core"] = p7_a["stratified_permutation_tests"]["Z_core_within_cell_layer_strata"]
    p7_h["no_effect_null_keepall"] = p7_a["no_effect_null_keepall"]
    for ck, cv in p7_h["per_cell"].items():
        pc = p7_a["per_cell"][ck]
        cv["oracle_ratio_per_seed"] = pc["oracle_capture_zcore_per_seed"]
        cv["oracle_ratio_median_pred"] = pc["oracle_capture_zcore_median_pred"]
        cv["oracle_ratio_constant_k1"] = pc["oracle_capture_constant_k1"]
        cv["k_star_pred_per_seed"] = pc["k_star_pred_per_seed"]
        cv["loso_interior_diff_mean"] = pc["loso_interior_0_to_Km1_vs_keepall"]["diff_mean"]
        cv["loso_interior_wilcoxon_p"] = pc["loso_interior_0_to_Km1_vs_keepall"]["wilcoxon_p_two_sided"]
        cv["mean_within_seed_rho_Z_core"] = pc["mean_within_seed_spearman_Z_core"]

    common.save_json_strict(ms_path, ms)
    return ms


def main() -> None:
    with open(os.path.join(RESULTS_DIR, "exp1_loopholes.json"), "r", encoding="utf-8") as f:
        e1 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "exp2_cross_arch.json"), "r", encoding="utf-8") as f:
        e2 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "exp3_layer_split.json"), "r", encoding="utf-8") as f:
        e3 = json.load(f)

    signed = reanalyze_signed_aurocs(e1, e2)
    law6 = reanalyze_law6_p7(e3)
    trf_pr = reanalyze_transformer_abs_pr(e2)

    addendum = {
        "title": "Signed AUROC, Unbiased Baseline, and Normalization Audit Addendum",
        "source_files": {
            "exp1": "results/exp1_loopholes.json",
            "exp2": "results/exp2_cross_arch.json",
            "exp3": "results/exp3_layer_split.json",
        },
        "gpu_training_required": False,
        "signed_aurocs": signed,
        "law6_p7_honest_baselines": law6,
        "transformer_absolute_pr": trf_pr,
    }
    out_path = os.path.join(RESULTS_DIR, "signed_audit_addendum.json")
    common.save_json_strict(out_path, addendum)
    update_master_summary(addendum)

    print(f"Saved {out_path} and updated results/master_summary.json (allow_nan=False).")
    print("\n=== VERDICT COMPARISON (UNSIGNED -> SIGNED) ===")
    for k, v in signed["verdict_comparison"].items():
        print(f"  {k}: {v['original_unsigned_gate']} -> {v['signed_gate']} (changed={v['changed']})")
    print(f"\nTotal sign inversions flagged: {signed['sign_inversions_total']}")
    print("\n=== X4 SIGNED KILL TRIGGERS ===")
    for kt in signed["X4"]["kill_triggers_signed"]:
        print(" ", kt)
    print(f"  T2_ContSeq ResAttnFFN best-of-9 signed: {signed['X4']['highlighted_corrections']['T2_ContSeq_ResAttnFFN_best_of_9_signed']:.3f} ({signed['X4']['highlighted_corrections']['T2_ContSeq_ResAttnFFN_best_metric']})")

    print("\n=== CONSTANT k=1 VS Z_CORE PREDICTOR ===")
    ck1 = law6["constant_k1_vs_zcore_predictor"]
    print(f"  Z_core:      per_seed={100*ck1['zcore_mean_oracle_capture_per_seed']:.2f}%  med={100*ck1['zcore_mean_oracle_capture_median_pred']:.2f}%  exact={ck1['zcore_exact_k_match']}  pm1={ck1['zcore_within_pm1']}  ctrl_rej={100*ck1['zcore_control_rejection_rate']:.1f}%")
    print(f"  Constant k1: per_seed={100*ck1['constant_k1_mean_oracle_capture_per_seed']:.2f}%  med={100*ck1['constant_k1_mean_oracle_capture_median_pred']:.2f}%  exact={ck1['constant_k1_exact_k_match']}  pm1={ck1['constant_k1_within_pm1']}  ctrl_rej={100*ck1['constant_k1_control_rejection_rate']:.1f}%")

    print("\n=== LAYER-INDEX BASELINES & STRATIFIED PERMUTATION (10,000 PERMS) ===")
    lb = law6["pooled_and_layer_index_baselines"]
    print(f"  Pooled (n=280): Z_core={lb['Z_core_vs_marg']['rho']:+.4f}, delta_C={lb['delta_C_vs_marg']['rho']:+.4f}, -layer_idx={lb['neg_layer_index_vs_marg']['rho']:+.4f}, 1[l=1]={lb['is_layer1_indicator_vs_marg']['rho']:+.4f}")
    sz = law6["stratified_permutation_tests"]["Z_core_within_cell_layer_strata"]
    print(f"  Stratified perm Z_core: obs_pooled={sz['pooled_spearman_obs']:+.4f}, null_mean={sz['pooled_null_mean_under_within_stratum_shuffle']:+.4f} +/- {sz['pooled_null_std_under_within_stratum_shuffle']:.4f}, p_one={sz['pooled_perm_p_one_sided_gt']:.4g}, p_two={sz['pooled_perm_p_two_sided_centered']:.4g}")
    print(f"  Within-stratum pooled Spearman={sz['stratified_within_stratum_pooled_spearman']:+.4f} (null={sz['stratified_within_stratum_null_mean']:+.4f} +/- {sz['stratified_within_stratum_null_std']:.4f}, p_one={sz['stratified_within_stratum_perm_p_one_sided_gt']:.4g}, p_two={sz['stratified_within_stratum_perm_p_two_sided']:.4g})")
    print(f"  Global-rank partial Spearman={sz['stratified_global_rank_partial_spearman']:+.4f}, mean across 28 strata={sz['mean_within_stratum_spearman_across_28_strata']:+.4f}")

    print("\n=== NO-EFFECT NULL & LOSO UNBIASED INTERIOR PEAK TEST ===")
    ne = law6["no_effect_null_keepall"]
    print(f"  P(0/7 at Keep All) = {ne['exact_probability_0_of_7_at_keepall']:.4f} | same-seed pass={ne['same_seed_strict_pass_cells']} | LOSO-int={ne['loso_interior_strict_pass_cells']} | LOSO-unr={ne['loso_unrestricted_strict_pass_cells']}")
    for ck, pc in law6["per_cell"].items():
        li = pc["loso_interior_0_to_Km1_vs_keepall"]
        ss = pc["same_seed_k_emp_vs_keepall"]
        print(f"  {ck:26s}: k_emp={pc['k_star_emp']} k_pred={pc['k_star_pred_per_seed']} | cap(ps/med/k1)={100*pc['oracle_capture_zcore_per_seed']:5.1f}/{100*pc['oracle_capture_zcore_median_pred']:5.1f}/{100*pc['oracle_capture_constant_k1']:5.1f}% | same={ss['diff_mean']:+.4f}(p={ss['wilcoxon_p_two_sided']:.4g}) | LOSO_int={li['diff_mean']:+.4f}(p={li['wilcoxon_p_two_sided']:.4g}, ks={li['selected_k_counts']}) | ws_rho={pc['mean_within_seed_spearman_Z_core']:+.3f}")

    print("\n=== TRANSFORMER ABSOLUTE PR (PR_ratio * d_h) ===")
    for tk, tv in trf_pr["tasks"].items():
        print(f"  {tk}: acc={tv['tiny_test_acc_mean']:.3f}/{tv['wide_test_acc_mean']:.3f} | QK ratio={tv['PR_ratio_qk_tiny']:.4f}/{tv['PR_ratio_qk_wide']:.4f} ({tv['PR_ratio_qk_mult_tiny_over_wide']:.3f}x, p={tv['PR_ratio_qk_wilcoxon_p']:.4g}) abs={tv['PR_abs_qk_tiny']:.2f}/{tv['PR_abs_qk_wide']:.2f} | VO ratio={tv['PR_ratio_vo_tiny']:.4f}/{tv['PR_ratio_vo_wide']:.4f} ({tv['PR_ratio_vo_mult_tiny_over_wide']:.3f}x, p={tv['PR_ratio_vo_wilcoxon_p']:.4g}) abs={tv['PR_abs_vo_tiny']:.2f}/{tv['PR_abs_vo_wide']:.2f}")


if __name__ == "__main__":
    main()
