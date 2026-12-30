"""Suite 3 (v0.2.0-rev): Ultra-Mini to Medium Width Phase Diagram (V7) & O(Md^2) Scalability (V8).

Audit-hardened revision:
  - V7-A (Superposition): Logs shape-matched element-shuffled AND row-shuffled nulls
         alongside Wishart null to explicitly test the denominator-artefact hypothesis!
  - V7-B (FMNIST MLP): Uses tie-tolerant common.auroc_stats (tol=1e-12) so HTSR
         alpha_Hill on Pi_1 is identically 0.5000 across all widths d=8..256!
  - V7-C (Char-GPT): Re-run with fixed Stiefel cov_y_proj (D_WH >= 1.0!).
  - V8 (Scalability): Benchmarks BOTH scalar (d_out=1) AND multi-output (d_out=64,
       n_vjp_dirs=16, truly exercising Stiefel projection!) on CUDA d=32..1024
       AND CPU d=32..512 (compute-bound O(M d^2) slope without CUDA launch floor);
       measures exact Hutch++ error up to d=512 (no nulls at 256, 512); measures
       multi-output d_out=64 VJP-vs-exact error across 5 seeds at d=32, 64, 128;
       computes bootstrap 95% CIs on D_WH!

Outputs: results/v2/exp_v2_3_phase_scalability.json
"""

from __future__ import annotations

import copy
import math
import sys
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
for p in (str(SCRIPT_DIR), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common  # noqa: E402
import datasets as ds  # noqa: E402
import small_matrix_rmt as smr  # noqa: E402

DEVICE = common.get_device()
OUT_PATH = RESULTS_V2 / "exp_v2_3_phase_scalability.json"


# ---------------------------------------------------------------------------
# V7-A: Controlled Superposition Sweep (K in {16, 32, 64}, d in {8..256})
# ---------------------------------------------------------------------------

def _shuffled_matrix_kappa2_nulls(w_np: np.ndarray, n_draws: int = 16, seed: int = 0) -> Tuple[float, float]:
    """Compute shape-matched element-shuffled and per-row-permuted kappa2 nulls."""
    rng = np.random.default_rng(int(seed))
    flat = w_np.ravel()
    k2_elem = []
    k2_row = []
    for _ in range(n_draws):
        w_el = rng.permutation(flat).reshape(w_np.shape)
        k2_elem.append(smr.compute_matrix_m1(w_el)["kappa2"])
        w_rw = w_np.copy()
        for r_i in range(w_np.shape[0]):
            w_rw[r_i] = w_rw[r_i, rng.permutation(w_np.shape[1])]
        k2_row.append(smr.compute_matrix_m1(w_rw)["kappa2"])
    return float(np.mean(k2_elem)), float(np.mean(k2_row))


def _v7_superposition_sweep() -> Dict[str, Any]:
    print("\n[V7-A] Controlled Superposition Phase Diagram (K in {16,32,64} x d in {8..256}, N=6, +shuffled nulls)...")
    k_vals = (16, 32, 64)
    d_vals = (8, 16, 32, 64, 128, 256)
    n_seeds = 6
    p_active = 0.05

    grid: Dict[str, Any] = {}
    dc_map: Dict[str, Any] = {}
    boundary_tests: Dict[str, Any] = {}
    boundary_tests_elem_ratio: Dict[str, Any] = {}
    boundary_tests_row_ratio: Dict[str, Any] = {}

    for K in k_vals:
        rows_k = []
        sub_k2, sup_k2 = [], []
        sub_el, sup_el = [], []
        sub_rw, sup_rw = [], []
        imp = torch.tensor([(i + 1.0) ** (-0.7) for i in range(K)], device=DEVICE, dtype=torch.float32).unsqueeze(0)
        for d in d_vals:
            k2s, prs, k2m_s, hills, hill_fails, csns, rec_losses = [], [], [], [], 0, [], []
            el_nulls, rw_nulls = [], []
            for s in range(n_seeds):
                torch.manual_seed(70000 + 1000 * K + 10 * d + s)
                w_enc = (torch.randn(d, K, device=DEVICE) * (1.0 / math.sqrt(float(K)))).requires_grad_(True)
                w_dec = (torch.randn(K, d, device=DEVICE) * (1.0 / math.sqrt(float(d)))).requires_grad_(True)
                b_dec = torch.zeros(K, device=DEVICE, requires_grad=True)
                opt = torch.optim.AdamW([w_enc, w_dec, b_dec], lr=5e-3, weight_decay=0.01)
                for _ in range(1200):
                    mask = (torch.rand(512, K, device=DEVICE) < p_active).float()
                    x = mask * torch.rand(512, K, device=DEVICE)
                    h = x @ w_enc.T
                    y = F.relu(h @ w_dec.T + b_dec)
                    loss = (imp * (y - x) ** 2).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    mask_t = (torch.rand(1024, K, device=DEVICE) < p_active).float()
                    xt = mask_t * torch.rand(1024, K, device=DEVICE)
                    rec_losses.append(float((imp * (F.relu((xt @ w_enc.T) @ w_dec.T + b_dec) - xt) ** 2).mean().item()))

                wd_np = w_dec.detach().cpu().double().numpy()
                m_np = (w_dec.detach() @ w_enc.detach()).cpu().double().numpy()
                m1 = smr.compute_matrix_m1(wd_np)
                m1_op = smr.compute_matrix_m1(m_np)
                ht = smr.compute_matrix_htsr_baselines(wd_np)
                el_n, rw_n = _shuffled_matrix_kappa2_nulls(wd_np, n_draws=12, seed=70900 + 1000 * K + 10 * d + s)

                k2s.append(m1["kappa2"])
                el_nulls.append(el_n)
                rw_nulls.append(rw_n)
                k2m_s.append(m1_op["kappa2"])
                prs.append(m1["PR_ratio"])
                if ht["alpha_hill"] is not None:
                    hills.append(ht["alpha_hill"])
                else:
                    hill_fails += 1
                if ht["alpha_csn"] is not None:
                    csns.append(ht["alpha_csn"])

                if d < K:
                    sub_k2.append(m1["kappa2"])
                    sub_el.append(m1["kappa2"] / max(el_n, 1e-12))
                    sub_rw.append(m1["kappa2"] / max(rw_n, 1e-12))
                elif d > K:
                    sup_k2.append(m1["kappa2"])
                    sup_el.append(m1["kappa2"] / max(el_n, 1e-12))
                    sup_rw.append(m1["kappa2"] / max(rw_n, 1e-12))

            k2_mean = float(np.mean(k2s))
            wish_n = float(smr.wishart_kappa2_null(K, d))
            el_mean = float(np.mean(el_nulls))
            rw_mean = float(np.mean(rw_nulls))
            row = {
                "K": K,
                "d": d,
                "K_over_d": float(K / d),
                "tau_d_over_K": float(d / K),
                "kappa2_mean": k2_mean,
                "kappa2_std": float(np.std(k2s, ddof=1)),
                "kappa2_operator_mean": float(np.mean(k2m_s)),
                "wishart_null_kappa2": wish_n,
                "elem_shuffled_null_kappa2": el_mean,
                "row_shuffled_null_kappa2": rw_mean,
                "kappa2_excess_ratio": float(k2_mean / wish_n),
                "kappa2_over_elem_shuffled": float(k2_mean / max(el_mean, 1e-12)),
                "kappa2_over_row_shuffled": float(k2_mean / max(rw_mean, 1e-12)),
                "PR_ratio_mean": float(np.mean(prs)),
                "alpha_hill_mean": float(np.mean(hills)) if hills else None,
                "alpha_hill_std": float(np.std(hills, ddof=1)) if len(hills) > 1 else None,
                "alpha_hill_fail_rate": float(hill_fails / n_seeds),
                "alpha_csn_mean": float(np.mean(csns)) if csns else None,
                "recon_mse_mean": float(np.mean(rec_losses)),
                "kappa2_raw": [float(v) for v in k2s],
            }
            rows_k.append(row)

        k2_means = [r["kappa2_mean"] for r in rows_k]
        mid_k2 = 0.5 * (min(k2_means) + max(k2_means))
        diffs = [k2_means[i + 1] - k2_means[i] for i in range(len(d_vals) - 1)]
        idx_jump = int(np.argmax(diffs))
        dc_jump = float(0.5 * (d_vals[idx_jump] + d_vals[idx_jump + 1]))
        dc_mid = next((float(r["d"]) for r in rows_k if r["kappa2_mean"] >= mid_k2), float(d_vals[-1]))
        dc_map[f"K={K}"] = {"d_c_max_jump": dc_jump, "d_c_midpoint": dc_mid, "d_c_equals_K_ratio": float(dc_mid / K)}
        boundary_tests[f"K={K}"] = common.auroc_stats(sup_k2, sub_k2, expected_direction=+1)
        boundary_tests_elem_ratio[f"K={K}"] = common.auroc_stats(sup_el, sub_el, expected_direction=+1)
        boundary_tests_row_ratio[f"K={K}"] = common.auroc_stats(sup_rw, sub_rw, expected_direction=+1)
        grid[f"K={K}"] = rows_k
        print(
            f"  [K={K:2d}] k2={[round(r['kappa2_mean'], 2) for r in rows_k]} | "
            f"k2/wish={[round(r['kappa2_excess_ratio'], 2) for r in rows_k]} | "
            f"k2/elem_shuf={[round(r['kappa2_over_elem_shuffled'], 2) for r in rows_k]} | "
            f"k2/row_shuf={[round(r['kappa2_over_row_shuffled'], 2) for r in rows_k]} | "
            f"sup>sub AUROC={boundary_tests[f'K={K}']['auroc_signed']:.3f}"
        )

    return {
        "k_vals": list(k_vals),
        "d_vals": list(d_vals),
        "grid": grid,
        "crossover_dc": dc_map,
        "sup_vs_sub_tests": boundary_tests,
        "sup_vs_sub_elem_shuffled_ratio_tests": boundary_tests_elem_ratio,
        "sup_vs_sub_row_shuffled_ratio_tests": boundary_tests_row_ratio,
        "denominator_artefact_note": "Compare kappa2_excess_ratio (divides by Wishart null peaking at d=K) against shape-matched elem_shuffled and row_shuffled nulls to isolate genuine superposition geometry from square-aspect-ratio Marchenko-Pastur denominator curvature.",
    }


# ---------------------------------------------------------------------------
# V7-B: Real Fashion-MNIST MLP Width Sweep (d in {8, 16, 32, 64, 128, 256})
# ---------------------------------------------------------------------------

def _v7_fmnist_width_sweep(fm: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[V7-B] Real Fashion-MNIST SmallMLP Width Sweep (d in {8..256}, N=6, tie-tolerant AUROC tol=1e-12)...")
    d_vals = (8, 16, 32, 64, 128, 256)
    n_seeds = 6
    rows = []
    p64 = ds.fit_pca_features(fm["X_train"], fm["X_test"], n_components=64)
    z_tr = torch.tensor(p64["Z_train"], device=DEVICE)
    z_te = torch.tensor(p64["Z_test"], device=DEVICE)
    y_tr = torch.tensor(fm["y_train"], dtype=torch.long, device=DEVICE)
    y_te = torch.tensor(fm["y_test"], dtype=torch.long, device=DEVICE)

    for d in d_vals:
        accs, k2s, prs, hills, hill_fails, s_ints, s_pis, h_pis = [], [], [], [], 0, [], [], []
        n_rot_use = 12 if d <= 64 else (8 if d <= 128 else 6)
        n_pr_use = 1024 if d <= 64 else 512
        for s in range(n_seeds):
            torch.manual_seed(74000 + 10 * d + s)
            m = smr.SmallMLP([64, d, d, 10], activation="relu", bias=False).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3 if d <= 64 else 2e-3, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500, eta_min=2e-4)
            for _ in range(1500):
                idx = torch.randint(0, z_tr.shape[0], (512,), device=DEVICE)
                loss = F.cross_entropy(m(z_tr[idx]), y_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                accs.append(float((m(z_te).argmax(-1) == y_te).float().mean().item()))

            w, _ = m.extract_weights()
            k2_w = smr.fast_hutchinson_kappa2(w[1], n_probes=64, device=DEVICE)["kappa2"]
            k2s.append(k2_w)
            ht = smr.compute_matrix_htsr_baselines(w[1])
            if ht["alpha_hill"] is not None:
                hills.append(ht["alpha_hill"])
            else:
                hill_fails += 1

            di = smr.diagnose_mlp(w, activation="relu", n_probes=n_pr_use, n_rot=n_rot_use, seed=74500 + s, device=DEVICE, dtype="float32")
            wp, _, _ = smr.apply_one_sided_permutation(w, layer_idx=1, seed=74600 + s)
            dp = smr.diagnose_mlp(wp, activation="relu", n_probes=n_pr_use, n_rot=n_rot_use, seed=74500 + s, device=DEVICE, dtype="float32")
            prs.append(di["m1_PR_ratio_mean"])
            s_ints.append(di["S_struct"])
            s_pis.append(dp["S_struct"])
            ht_p = smr.compute_matrix_htsr_baselines(wp[1])
            h_pis.append(ht_p["alpha_hill"] if ht_p["alpha_hill"] is not None else float("nan"))

        au_s = common.auroc_stats(s_ints, s_pis, expected_direction=+1, tol=1e-12)["auroc_signed"]
        h_valid_i = [v for v in hills if math.isfinite(v)]
        h_valid_p = [v for v in h_pis if math.isfinite(v)]
        au_h = common.auroc_stats(h_valid_i, h_valid_p, expected_direction=-1, tol=1e-12)["auroc_signed"] if (h_valid_i and h_valid_p) else None
        if au_h is not None:
            assert abs(au_h - 0.5) < 1e-12, f"Expected exact 0.5000 tie on HTSR alpha_Hill Pi_1 at d={d}, got {au_h}"
        row = {
            "d": d,
            "test_acc_mean": float(np.mean(accs)),
            "kappa2_w2_mean": float(np.mean(k2s)),
            "PR_ratio_mean": float(np.mean(prs)),
            "alpha_hill_mean": float(np.mean(hills)) if hills else None,
            "alpha_hill_std": float(np.std(hills, ddof=1)) if len(hills) > 1 else None,
            "alpha_hill_fail_rate": float(hill_fails / n_seeds),
            "S_struct_intact_mean": float(np.mean(s_ints)),
            "S_struct_Pi1_auroc": au_s,
            "alpha_hill_Pi1_auroc_dir_neg1": au_h,
        }
        rows.append(row)
        print(
            f"  [d={d:3d}] acc={row['test_acc_mean']:.3f} k2={row['kappa2_w2_mean']:.2f} PR/d={row['PR_ratio_mean']:.2f} "
            f"hill={row['alpha_hill_mean'] if row['alpha_hill_mean'] is not None else float('nan'):.2f} (fail={row['alpha_hill_fail_rate']:.2f}) | "
            f"Pi1 AUROC: S_struct={au_s:.3f} vs hill={au_h if au_h is not None else float('nan'):.4f}"
        )
    return {"d_vals": list(d_vals), "auroc_tie_tol": 1e-12, "rows": rows}


# ---------------------------------------------------------------------------
# V7-C: Real Tiny-Shakespeare SmallCharGPT Width Sweep (d in {16, 32, 64, 128})
# ---------------------------------------------------------------------------

def _v7_shakespeare_width_sweep(sh: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[V7-C] Real Tiny-Shakespeare SmallCharGPT Width Sweep (d in {16,32,64,128}, N=4, fixed cov_y_proj)...")
    tr_ids = torch.tensor(sh["train_ids"], dtype=torch.long, device=DEVICE)
    val_ids = torch.tensor(sh["val_ids"], dtype=torch.long, device=DEVICE)
    v_sz = int(sh["vocab_size"])
    d_vals = (16, 32, 64, 128)
    n_seeds = 4
    seq_len = 64
    rows = []
    min_dwh_all = float("inf")

    for d in d_vals:
        n_heads = 2 if d <= 32 else 4
        ppls, k2s, prs, hills, d_whs, s_ints, s_brks, sharps = [], [], [], [], [], [], [], []
        for s in range(n_seeds):
            torch.manual_seed(76000 + 10 * d + s)
            m = smr.SmallCharGPT(vocab_size=v_sz, d_model=d, n_heads=n_heads, n_layers=2, d_ff=d * 2, max_seq_len=seq_len, activation="gelu", eps=1e-10, norm_affine=True, use_final_norm=True).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3 if d <= 64 else 1.5e-3, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=2e-4)
            for _ in range(2000):
                starts = torch.randint(0, tr_ids.shape[0] - seq_len - 1, (64,), device=DEVICE)
                offs = torch.arange(seq_len, device=DEVICE)
                idx = starts.unsqueeze(1) + offs.unsqueeze(0)
                loss = F.cross_entropy(m(tr_ids[idx]).reshape(-1, v_sz), tr_ids[idx + 1].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                starts = torch.randint(0, val_ids.shape[0] - seq_len - 1, (256,), device=DEVICE)
                offs = torch.arange(seq_len, device=DEVICE)
                idx = starts.unsqueeze(1) + offs.unsqueeze(0)
                vppl = float(math.exp(F.cross_entropy(m(val_ids[idx]).reshape(-1, v_sz), val_ids[idx + 1].reshape(-1)).item()))
            ppls.append(vppl)

            di = smr.diagnose_transformer(m, seq_len=8, n_probes=64, n_rot=6, seed=76500 + s, compute_m4=True, device=DEVICE, dtype="float32")
            k2s.append(di["m1_kappa2_mean"])
            prs.append(di["attn_qk_PR_ratio_mean"])
            d_whs.append(di["m4_dirichlet_wh"])
            min_dwh_all = min(min_dwh_all, float(di["m4_dirichlet_wh"]))
            sharps.append(di["attn_head_sharp_mean"])
            s_ints.append(di["S_struct_trf"])
            ah_vals = [smr.compute_matrix_htsr_baselines(mod.weight.detach())["alpha_hill"] for mod in m.modules() if isinstance(mod, nn.Linear)]
            ah_vals = [v for v in ah_vals if v is not None]
            hills.append(float(np.mean(ah_vals)) if ah_vals else None)

            raw = m.extract_weight_blocks()
            d_vo, _ = smr.apply_attention_broken_permutation(raw, 0, 0, circuit="vo", seed=76600 + s)
            m_vo = copy.deepcopy(m)
            m_vo.load_weight_blocks(d_vo)
            dv = smr.diagnose_transformer(m_vo, seq_len=8, n_probes=64, n_rot=0, seed=76500 + s, compute_m4=False, device=DEVICE, dtype="float32")
            s_brks.append(di["attn_vo_E_min"] - dv["attn_vo_E_min"])

        row = {
            "d_model": d,
            "n_heads": n_heads,
            "d_head": d // n_heads,
            "val_ppl_mean": float(np.mean(ppls)),
            "m1_kappa2_mean": float(np.mean(k2s)),
            "attn_qk_PR_ratio_mean": float(np.mean(prs)),
            "m4_dirichlet_wh_mean": float(np.mean(d_whs)),
            "m4_dirichlet_wh_min": float(min(d_whs)),
            "attn_head_sharp_mean": float(np.mean(sharps)),
            "S_struct_trf_mean": float(np.mean(s_ints)),
            "htsr_alpha_hill_mean": float(np.mean([v for v in hills if v is not None])) if any(v is not None for v in hills) else None,
            "vo_E_min_drop_on_break_mean": float(np.mean(s_brks)),
        }
        rows.append(row)
        print(
            f"  [d={d:3d}, H={n_heads}] ppl={row['val_ppl_mean']:.2f} k2={row['m1_kappa2_mean']:.2f} PR/dh={row['attn_qk_PR_ratio_mean']:.2f} "
            f"D_WH={row['m4_dirichlet_wh_mean']:.3f} (min={row['m4_dirichlet_wh_min']:.3f}) S={row['S_struct_trf_mean']:.3f} vo_drop={row['vo_E_min_drop_on_break_mean']:+.3f}"
        )
    return {"d_vals": list(d_vals), "min_D_WH_across_runs": min_dwh_all, "rows": rows}


def run_v7(fm: Dict[str, Any], sh: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    sup = _v7_superposition_sweep()
    fmn = _v7_fmnist_width_sweep(fm)
    gpt = _v7_shakespeare_width_sweep(sh)

    dc16 = sup["crossover_dc"]["K=16"]["d_c_midpoint"]
    dc32 = sup["crossover_dc"]["K=32"]["d_c_midpoint"]
    dc64 = sup["crossover_dc"]["K=64"]["d_c_midpoint"]
    mono_dc = (dc16 <= dc32 <= dc64) and (dc16 < dc64)

    fmn_by_d = {r["d"]: r for r in fmn["rows"]}
    s_wide_ok = all(fmn_by_d[d]["S_struct_Pi1_auroc"] >= 0.80 for d in (128, 256))
    s_beats_hill_small = all(
        (fmn_by_d[d]["alpha_hill_Pi1_auroc_dir_neg1"] is None)
        or (fmn_by_d[d]["S_struct_Pi1_auroc"] >= fmn_by_d[d]["alpha_hill_Pi1_auroc_dir_neg1"])
        for d in (8, 16, 32)
    )
    sup_p_ok = all(v["mwu_p"] < 0.01 for v in sup["sup_vs_sub_tests"].values() if v["mwu_p"] is not None)
    hill_pi1_exact_half = all(
        (r["alpha_hill_Pi1_auroc_dir_neg1"] is None) or abs(r["alpha_hill_Pi1_auroc_dir_neg1"] - 0.5) < 1e-12
        for r in fmn["rows"]
    )

    if (not mono_dc) or (not s_wide_ok):
        verdict = "REFUTED" if (not s_wide_ok or dc16 > dc64) else "PARTIAL"
    elif mono_dc and sup_p_ok and s_beats_hill_small and s_wide_ok:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(
        f"[V7 Width Phase Diagram] Verdict={verdict} | d_c(16,32,64)=({dc16:.0f},{dc32:.0f},{dc64:.0f}) "
        f"hill_Pi1_exact_0.5={hill_pi1_exact_half} min_D_WH_gpt={gpt['min_D_WH_across_runs']:.3f} ({time.time() - t0:.1f}s)"
    )
    return {
        "criterion": "V7",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "superposition_sweep": sup,
        "fmnist_mlp_width_sweep": fmn,
        "shakespeare_chargpt_width_sweep": gpt,
        "gate_checks": {
            "d_c_16_32_64": [dc16, dc32, dc64],
            "monotonic_dc": mono_dc,
            "sup_vs_sub_p_ok": sup_p_ok,
            "s_beats_hill_small": s_beats_hill_small,
            "s_wide_128_256_ok": s_wide_ok,
            "htsr_alpha_hill_pi1_exact_0500": hill_pi1_exact_half,
            "gpt_min_D_WH_ge_1": bool(gpt["min_D_WH_across_runs"] >= 1.0),
        },
    }


# ---------------------------------------------------------------------------
# V8: O(M d^2) Scalability Benchmark (Scalar + Multi-Output d_out=64 + CPU)
# ---------------------------------------------------------------------------

def _fit_loglog_slope(rows: List[Dict[str, Any]], min_w: int, key: str = "m4_ms") -> Optional[float]:
    hi = [r for r in rows if r["width"] >= min_w]
    if len(hi) < 2:
        return None
    xs = np.log([float(r["width"]) for r in hi])
    ys = np.log([max(float(r[key]), 1e-3) for r in hi])
    return float(np.polyfit(xs, ys, 1)[0])


def run_v8() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[V8] O(M d^2) Scalability Benchmark (CUDA scalar d_out=1 + multi-output d_out=64, CPU d=32..512, exact Hutch++ up to d=512)...")
    cuda_widths = [32, 64, 128, 256, 512, 1024]
    cpu_widths = [32, 64, 128, 256, 512]

    cuda_scalar = smr.benchmark_scalability(
        widths=cuda_widths, device=DEVICE, n_probes=256, n_vjp_dirs=16, hutch_probes=64,
        d_out=1, dtype="float32", include_exact_up_to=512, seed=80000,
    )
    cuda_multi = smr.benchmark_scalability(
        widths=cuda_widths, device=DEVICE, n_probes=256, n_vjp_dirs=16, hutch_probes=64,
        d_out=64, dtype="float32", include_exact_up_to=512, seed=80000,
    )
    cpu_scalar = smr.benchmark_scalability(
        widths=cpu_widths, device="cpu", n_probes=128, n_vjp_dirs=8, hutch_probes=64,
        d_out=1, dtype="float32", include_exact_up_to=512, seed=80000,
    )
    cpu_multi = smr.benchmark_scalability(
        widths=cpu_widths, device="cpu", n_probes=128, n_vjp_dirs=8, hutch_probes=64,
        d_out=64, dtype="float32", include_exact_up_to=512, seed=80000,
    )

    # Multi-output d_out=64 VJP-vs-Exact error across 5 seeds at d in {32, 64, 128}
    vjp_multi_checks: Dict[str, Any] = {}
    for d in (32, 64, 128):
        errs_by_k: Dict[str, List[float]] = {"F_NL": [], "dirichlet_wh": [], "E_bend": [], "r_bend": []}
        out_exact_flags = []
        for s in range(5):
            torch.manual_seed(81000 + 10 * d + s)
            mlp = smr.SmallMLP([d, d, d, 64], activation="gelu", bias=False).to(DEVICE)
            ex = smr.compute_m4_module(mlp, input_shape=d, n_probes=256, seed=81500 + s, device=DEVICE, dtype="float64")
            fa = smr.fast_vjp_m4_bending(mlp, d, n_probes=256, n_vjp_dirs=16, seed=81500 + s, device=DEVICE, dtype="float64")
            out_exact_flags.append(bool(fa["output_exact"]))
            for k in errs_by_k:
                errs_by_k[k].append(float(abs(fa[k] - ex[k]) / max(abs(ex[k]), 1e-12)))
        assert not any(out_exact_flags), f"Multi-output d_out=64 failed to trigger Stiefel projection at d={d}!"
        vjp_multi_checks[f"d={d}"] = {
            "d_out": 64,
            "n_vjp_dirs": 16,
            "n_seeds": 5,
            "output_exact": False,
            "rel_err_summary": {k: common.summarize_array(v) for k, v in errs_by_k.items()},
        }
        print(
            f"  [Multi-out d_out=64 VJP vs Exact d={d:3d}] mean/max rel_err: "
            + ", ".join(f"{k}={np.mean(v):.2%}/{np.max(v):.2%}" for k, v in errs_by_k.items())
        )

    # Scalar d_out=1 sanity check (explicitly labeled tautological exact autograd path)
    vjp_scalar_checks: Dict[str, Any] = {}
    for d in (32, 64):
        torch.manual_seed(82000 + d)
        mlp = smr.SmallMLP([d, d, d, 1], activation="gelu", bias=False).to(DEVICE)
        ex = smr.compute_m4_module(mlp, input_shape=d, n_probes=512, seed=82100, device=DEVICE, dtype="float64")
        fa = smr.fast_vjp_m4_bending(mlp, d, n_probes=512, n_vjp_dirs=16, seed=82100, device=DEVICE, dtype="float64")
        errs = {k: float(abs(fa[k] - ex[k]) / max(abs(ex[k]), 1e-12)) for k in ("F_NL", "dirichlet_wh", "E_bend", "r_bend")}
        vjp_scalar_checks[f"d={d}"] = {
            "note": "scalar_d_out_1_exact_autograd_sanity_check_tautological",
            "output_exact": bool(fa["output_exact"]),
            "rel_err": errs,
        }

    # Bootstrap 95% CIs on D_WH across 10 independent probe draws (d_out=64, fixed cov_y_proj!)
    dwh_boot_cis: Dict[str, Any] = {}
    for d in cuda_widths:
        torch.manual_seed(83000 + d)
        mlp = smr.SmallMLP([d, d, d, 64], activation="gelu", bias=False).to(DEVICE)
        dwh_draws = [
            float(smr.fast_vjp_m4_bending(mlp, d, n_probes=256, n_vjp_dirs=16, seed=83500 + s, device=DEVICE, dtype="float32")["dirichlet_wh"])
            for s in range(10)
        ]
        ci = common.bootstrap_ci(dwh_draws, n_boot=2000, ci=0.95, seed=83900 + d)
        ci["min_draw"] = float(min(dwh_draws))
        ci["max_draw"] = float(max(dwh_draws))
        ci["all_draws_ge_1"] = bool(min(dwh_draws) >= 1.0)
        dwh_boot_cis[f"d={d}"] = ci
    print("  [D_WH 95% Bootstrap CIs, d_out=64, K=16]")
    for k, ci in dwh_boot_cis.items():
        print(f"    {k:6s}: mean={ci['mean']:.4f} 95% CI=[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] min_draw={ci['min_draw']:.4f}")

    # Slopes
    slope_cuda_s = _fit_loglog_slope(cuda_scalar["results"], 128)
    slope_cuda_m = _fit_loglog_slope(cuda_multi["results"], 128)
    slope_cpu_s = _fit_loglog_slope(cpu_scalar["results"], 128)
    slope_cpu_m = _fit_loglog_slope(cpu_multi["results"], 128)

    print("  [CUDA Multi-Out d_out=64 Table]")
    for r in cuda_multi["results"]:
        print(f"    d={r['width']:4d} | k2={r['kappa2_ms']:6.2f}ms (err={r['kappa2_hutchpp_rel_err']}) | m4={r['m4_ms']:6.2f}ms ({r['m4_rank_method']}) | D_WH={r['m4_dirichlet_wh']:.4f} | VRAM={r['peak_cuda_mb']}MB")
    print(f"  [CPU Multi-Out d_out=64 Table] slope(128..512)={slope_cpu_m:.2f} (scalar={slope_cpu_s:.2f})")
    for r in cpu_multi["results"]:
        print(f"    d={r['width']:4d} | k2={r['kappa2_ms']:7.2f}ms (err={r['kappa2_hutchpp_rel_err']}) | m4={r['m4_ms']:7.2f}ms")
    print(f"  [CUDA slopes 128..1024] scalar={slope_cuda_s:.2f} multi_out={slope_cuda_m:.2f}")

    k2_errs_512 = [r["kappa2_hutchpp_rel_err"] for r in cuda_multi["results"] if r["width"] <= 512 and r["kappa2_hutchpp_rel_err"] is not None]
    assert len(k2_errs_512) == 5, f"Missing Hutch++ exact error values up to d=512: {k2_errs_512}"
    multi_mean_errs = [v["rel_err_summary"][k]["mean"] for v in vjp_multi_checks.values() for k in ("F_NL", "dirichlet_wh", "E_bend", "r_bend")]
    rt_256_m = next(r["m4_ms"] for r in cuda_multi["results"] if r["width"] == 256) / 1000.0
    rt_512_m = next(r["m4_ms"] for r in cuda_multi["results"] if r["width"] == 512) / 1000.0
    rt_1024_m = next(r["m4_ms"] for r in cuda_multi["results"] if r["width"] == 1024) / 1000.0
    max_k2_err = float(max(k2_errs_512))
    max_multi_mean_err = float(max(multi_mean_errs))
    all_dwh_ci_ge_1 = all(ci["ci_low"] >= 1.0 for ci in dwh_boot_cis.values())

    if max_k2_err > 0.10 or max_multi_mean_err > 0.15 or rt_512_m > 3.0:
        verdict = "REFUTED"
    elif max_k2_err < 0.05 and max_multi_mean_err < 0.08 and rt_256_m < 1.0 and rt_512_m < 1.0 and len(cpu_multi["results"]) == 5:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(
        f"[V8 Scalability] Verdict={verdict} | max_k2_err(<=512)={max_k2_err:.2%} "
        f"max_multi_VJP_mean_err={max_multi_mean_err:.2%} rt_512_multi={rt_512_m*1000:.1f}ms "
        f"rt_1024_multi={rt_1024_m*1000:.1f}ms all_DWH_CI_low_ge_1={all_dwh_ci_ge_1} ({time.time() - t0:.1f}s)"
    )
    return {
        "criterion": "V8",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "cuda_benchmark": cuda_scalar,
        "cuda_benchmark_multi_out_64": cuda_multi,
        "cpu_benchmark": cpu_scalar,
        "cpu_benchmark_multi_out_64": cpu_multi,
        "vjp_vs_exact_multi_out_64": vjp_multi_checks,
        "vjp_vs_exact_scalar_sanity": vjp_scalar_checks,
        "dwh_bootstrap_ci95_multi_out_64": dwh_boot_cis,
        "cuda_m4_loglog_slope_128_to_1024": slope_cuda_s,
        "cuda_multi_out_m4_loglog_slope_128_to_1024": slope_cuda_m,
        "cpu_m4_loglog_slope_128_to_512": slope_cpu_s,
        "cpu_multi_out_m4_loglog_slope_128_to_512": slope_cpu_m,
        "gate_checks": {
            "max_hutchpp_rel_err_up_to_512": max_k2_err,
            "max_multi_out_vjp_mean_rel_err": max_multi_mean_err,
            "rt_256_multi_sec": rt_256_m,
            "rt_512_multi_sec": rt_512_m,
            "rt_1024_multi_sec": rt_1024_m,
            "cpu_ok": len(cpu_scalar["results"]) == 5 and len(cpu_multi["results"]) == 5,
            "all_dwh_ci95_low_ge_1": all_dwh_ci_ge_1,
        },
    }


def main() -> None:
    t_all = time.time()
    print(f"=== Suite 3 (V7, V8 — audit-revised) on {torch.cuda.get_device_name(0)} | smr v{smr.__version__} ===")
    fm = ds.load_fashion_mnist(normalize=True)
    sh = ds.load_tiny_shakespeare(train_frac=0.90)

    v7 = run_v7(fm, sh)
    v8 = run_v8()
    out = {
        "suite": "exp_v2_3_width_phase_diagram",
        "device": torch.cuda.get_device_name(0),
        "small_matrix_rmt_version": smr.__version__,
        "V7": v7,
        "V8": v8,
        "total_elapsed_sec": time.time() - t_all,
    }
    common.save_json_strict(str(OUT_PATH), out)
    print(f"\nSaved {OUT_PATH} ({out['total_elapsed_sec']:.1f}s total).")
    print("Verdicts:", {k: out[k]["verdict"] for k in ("V7", "V8")})


if __name__ == "__main__":
    main()
