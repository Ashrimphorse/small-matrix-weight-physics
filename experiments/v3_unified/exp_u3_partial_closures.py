"""Pre-registered Experiment U3: Targeted Closure of Fixable PARTIALs (V8 + Part 3 Disclosures #1 & #2).

Two sub-suites on NVIDIA CUDA GPU (N = 10 seeds per cell):
  - U3a (Corollary U3.1 — Closing Part 1 V8):
      Independent-Sketch Output-PCA Hutch++ Stiefel VJP (n_vjp_dirs=32,
      output_variance_reduction="pca_stiefel", independent_sketch=True, n_sketch=64)
      on SmallMLP([d, d, d, 64], activation="gelu", bias=False):
        * N = 10 seeds at d in {32, 64, 128} vs exact compute_m4_module (float64)
          (plus N = 3 Haar K=16 reference comparison)
        * CUDA wall-clock, Hutch++ kappa2 error (<=512), & VRAM sweep d in {32..1024}
        * CPU scaling sweep d in {32..512}
        * 10-draw bootstrap 95% CIs on D_WH across all 6 CUDA widths
  - U3b (Closing Part 3 Disclosures #1 & #2 + Bugfix #2):
      1. Clean 3-way disjoint X_few (n_few=500 -> X_va=2000) P4(4a) check:
         ETF vs ZeroPad_RankR, HeavyTail, HalfCone, Scratch (N = 10 seeds)
      2. Clean 3-way disjoint X_few P6(6a) end-to-end check with Bugfix #2 exact
         zero-row limit (delta_sub=sqrt(2), delta_cone=2-1/r) + 10k-perm
         seed-stratified Spearman composite rho (N = 10 seeds)
      3. Matched d_aux = 4 Leap-4 Anchor Check (R2H_NuisMod_Heavy, N = 10 seeds):
         1Bit_Aligned_4D vs Clean_MSE_4D, Corrupt_MSE_4D, Corrupt_Huber_4D,
         WrongBasin_4D, Scratch

Combined U3 verdict: CORROBORATED iff U3a & U3b both corroborate; REFUTED if either kills.
Strict JSON output (allow_nan=False) with zero personal paths.
"""

from __future__ import annotations

import copy
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
EXP_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
OUT_PATH = REPO_ROOT / "results" / "v3_unified" / "exp_u3_partial_closures.json"

for _p in (str(SRC_DIR), str(EXP_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import small_matrix_rmt as smr  # noqa: E402
import common  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_SEEDS = 10
D_IN = 32
D_HID = 32
R_CONCEPT = 4
N_TR = 4000
N_FEW = 500
N_VA = 2000
RANK_TOL = 1e-7
N_PERM = 10000
GAMMA_NUIS = 2.2


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _assert_three_way_disjoint(x_tr: np.ndarray, x_few: np.ndarray, x_va: np.ndarray) -> None:
    def _keys(arr: np.ndarray) -> set:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        return {hashlib.blake2b(a[i].tobytes(), digest_size=12).digest() for i in range(a.shape[0])}

    k_tr, k_few, k_va = _keys(x_tr), _keys(x_few), _keys(x_va)
    assert len(k_tr & k_few) == 0, "Split leakage between X_tr and X_few!"
    assert len(k_tr & k_va) == 0, "Split leakage between X_tr and X_va!"
    assert len(k_few & k_va) == 0, "Split leakage between X_few and X_va!"


def _haar_rot(r: int, rng: np.random.Generator) -> np.ndarray:
    q, rm = np.linalg.qr(rng.standard_normal((r, r)))
    return q * np.where(np.diag(rm) >= 0.0, 1.0, -1.0)[None, :]


def _fit_loglog_slope(rows: List[Dict[str, Any]], min_w: int, key: str = "m4_ms") -> float | None:
    hi = [r for r in rows if r["width"] >= min_w]
    if len(hi) < 2:
        return None
    xs = np.log([float(r["width"]) for r in hi])
    ys = np.log([max(float(r[key]), 1e-3) for r in hi])
    return float(np.polyfit(xs, ys, 1)[0])


# =============================================================================
# U3a: Corollary U3.1 Independent-Sketch Output-PCA Hutch++ Stiefel VJP
# =============================================================================

def _run_u3a() -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n[U3a] Independent-Sketch Output-PCA Hutch++ Stiefel VJP (K=32, d_out=64, N={N_SEEDS})...")

    # 1. Exact vs Fast VJP relative error at d in {32, 64, 128} (N=10 seeds)
    #    Budget-matched separation: Haar_Stiefel_K16 (N=10) -> Haar_Stiefel_K32 (N=10) -> OutputPCA_K32 (N=10)
    #    Error-definition separation: same-probe exact (M=256) vs independent population exact (M_pop=8192).
    vjp_checks: Dict[str, Any] = {}
    haar16_ref: Dict[str, Any] = {}
    haar32_ref: Dict[str, Any] = {}
    pop_ref_checks: Dict[str, Any] = {}
    gain_decomp: Dict[str, Any] = {}
    u3a_tests: Dict[str, Any] = {}
    metrics_keys = ("F_NL", "dirichlet_wh", "E_bend", "r_bend")

    for d in (32, 64, 128):
        errs_pca = {k: [] for k in metrics_keys}
        errs_haar32 = {k: [] for k in metrics_keys}
        errs_haar16 = {k: [] for k in metrics_keys}
        pop_errs_pca = {k: [] for k in metrics_keys}
        pop_errs_haar32 = {k: [] for k in metrics_keys}
        pop_errs_haar16 = {k: [] for k in metrics_keys}
        pop_errs_ex256 = {k: [] for k in metrics_keys}
        for s in range(N_SEEDS):
            torch.manual_seed(81000 + 10 * d + s)
            mlp = smr.SmallMLP([d, d, d, 64], activation="gelu", bias=False).to(DEVICE)
            ex = smr.compute_m4_module(mlp, input_shape=d, n_probes=256, seed=81500 + s, device=DEVICE, dtype="float64")
            ex_pop = smr.compute_m4_module(mlp, input_shape=d, n_probes=8192, seed=91500 + 10 * d + s, device=DEVICE, dtype="float64")
            fa = smr.fast_vjp_m4_bending(
                mlp, d, n_probes=256, n_vjp_dirs=32,
                output_variance_reduction="pca_stiefel",
                independent_sketch=True, n_sketch=64,
                seed=81500 + s, device=DEVICE, dtype="float64",
            )
            fh32 = smr.fast_vjp_m4_bending(
                mlp, d, n_probes=256, n_vjp_dirs=32,
                output_variance_reduction="none",
                seed=81500 + s, device=DEVICE, dtype="float64",
            )
            fh16 = smr.fast_vjp_m4_bending(
                mlp, d, n_probes=256, n_vjp_dirs=16,
                output_variance_reduction="none",
                seed=81500 + s, device=DEVICE, dtype="float64",
            )
            assert not bool(fa["output_exact"]), f"Expected Stiefel VJP projection for d_out=64, K=32 at d={d}"
            for k in metrics_keys:
                errs_pca[k].append(float(abs(fa[k] - ex[k]) / max(abs(ex[k]), 1e-12)))
                errs_haar32[k].append(float(abs(fh32[k] - ex[k]) / max(abs(ex[k]), 1e-12)))
                errs_haar16[k].append(float(abs(fh16[k] - ex[k]) / max(abs(ex[k]), 1e-12)))
                pop_errs_pca[k].append(float(abs(fa[k] - ex_pop[k]) / max(abs(ex_pop[k]), 1e-12)))
                pop_errs_haar32[k].append(float(abs(fh32[k] - ex_pop[k]) / max(abs(ex_pop[k]), 1e-12)))
                pop_errs_haar16[k].append(float(abs(fh16[k] - ex_pop[k]) / max(abs(ex_pop[k]), 1e-12)))
                pop_errs_ex256[k].append(float(abs(ex[k] - ex_pop[k]) / max(abs(ex_pop[k]), 1e-12)))

        vjp_checks[f"d={d}"] = {
            "d_out": 64,
            "n_vjp_dirs": 32,
            "n_seeds": N_SEEDS,
            "error_definition": "relative error vs exact compute_m4_module on identical M=256 probes (isolates output-sketch noise)",
            "rel_err_summary": {k: common.summarize_array(errs_pca[k]) for k in metrics_keys},
            "raw_rel_err": errs_pca,
        }
        haar32_ref[f"d={d}"] = {
            "d_out": 64,
            "n_vjp_dirs": 32,
            "n_seeds": N_SEEDS,
            "rel_err_summary": {k: common.summarize_array(errs_haar32[k]) for k in metrics_keys},
            "raw_rel_err": errs_haar32,
        }
        haar16_ref[f"d={d}"] = {
            "d_out": 64,
            "n_vjp_dirs": 16,
            "n_seeds": N_SEEDS,
            "rel_err_summary": {k: common.summarize_array(errs_haar16[k]) for k in metrics_keys},
            "raw_rel_err": errs_haar16,
            "mean_rel_err": {k: float(np.mean(errs_haar16[k])) for k in metrics_keys},
        }
        pop_ref_checks[f"d={d}"] = {
            "m_pop": 8192,
            "n_seeds": N_SEEDS,
            "error_definition": "relative error vs independent exact compute_m4_module on M_pop=8192 probes (includes M=256 input-probe sampling variance)",
            "OutputPCA_K32": {k: common.summarize_array(pop_errs_pca[k]) for k in metrics_keys},
            "Haar_Stiefel_K32": {k: common.summarize_array(pop_errs_haar32[k]) for k in metrics_keys},
            "Haar_Stiefel_K16": {k: common.summarize_array(pop_errs_haar16[k]) for k in metrics_keys},
            "Exact_M256_SamplingFloor": {k: common.summarize_array(pop_errs_ex256[k]) for k in metrics_keys},
        }
        gain_decomp[f"d={d}"] = {}
        u3a_tests[f"d={d}"] = {}
        for k in metrics_keys:
            m16 = float(np.mean(errs_haar16[k]))
            m32 = float(np.mean(errs_haar32[k]))
            mp = float(np.mean(errs_pca[k]))
            gain_decomp[f"d={d}"][k] = {
                "haar16_mean": m16,
                "haar32_mean": m32,
                "output_pca_k32_mean": mp,
                "budget_gain_haar16_to_haar32": float(m16 / max(m32, 1e-12)),
                "method_gain_haar32_to_pca32": float(m32 / max(mp, 1e-12)),
                "total_gain_haar16_to_pca32": float(m16 / max(mp, 1e-12)),
            }
            u3a_tests[f"d={d}"][f"pca32_vs_haar32_{k}"] = common.paired_wilcoxon_stats(errs_pca[k], errs_haar32[k], direction=0)
            u3a_tests[f"d={d}"][f"haar32_vs_haar16_{k}"] = common.paired_wilcoxon_stats(errs_haar32[k], errs_haar16[k], direction=0)

        print(
            f"  [U3a d={d:3d}] Same-probe F_NL: Haar16={np.mean(errs_haar16['F_NL']):.2%} -> Haar32={np.mean(errs_haar32['F_NL']):.2%} -> PCA32={np.mean(errs_pca['F_NL']):.2%} "
            f"(budget={gain_decomp[f'd={d}']['F_NL']['budget_gain_haar16_to_haar32']:.2f}x, method={gain_decomp[f'd={d}']['F_NL']['method_gain_haar32_to_pca32']:.2f}x) | "
            f"Pop8192 F_NL: Ex256={np.mean(pop_errs_ex256['F_NL']):.2%}, PCA32={np.mean(pop_errs_pca['F_NL']):.2%}"
        )

    p_map_u3a = {
        f"{dk}.{tn}": rec["p_paired"]
        for dk, sub in u3a_tests.items()
        for tn, rec in sub.items()
    }
    adj_u3a = common.holm_bonferroni(p_map_u3a)
    for dk, sub in u3a_tests.items():
        for tn, rec in sub.items():
            rec["p_holm"] = adj_u3a[f"{dk}.{tn}"]

    # 2. CUDA & CPU scaling sweeps (d_out=64, n_vjp_dirs=32)
    cuda_widths = [32, 64, 128, 256, 512, 1024]
    cpu_widths = [32, 64, 128, 256, 512]
    cuda_multi = smr.benchmark_scalability(
        widths=cuda_widths, device=DEVICE, n_probes=256, n_vjp_dirs=32,
        hutch_probes=64, d_out=64, dtype="float32", include_exact_up_to=512, seed=80000,
    )
    cpu_multi = smr.benchmark_scalability(
        widths=cpu_widths, device="cpu", n_probes=128, n_vjp_dirs=32,
        hutch_probes=64, d_out=64, dtype="float32", include_exact_up_to=512, seed=80000,
    )

    # Also record dedicated float32 K=32 pca_stiefel independent_sketch=True timing at d=1024
    torch.manual_seed(80000 + 1024)
    mlp_1024 = smr.SmallMLP([1024, 1024, 1024, 64], activation="gelu", bias=False).to(DEVICE)
    _ = smr.fast_vjp_m4_bending(
        mlp_1024, 1024, n_probes=64, n_vjp_dirs=32,
        output_variance_reduction="pca_stiefel", independent_sketch=True, n_sketch=64,
        seed=0, device=DEVICE, dtype="float32",
    )
    t1024_runs = [
        float(smr.fast_vjp_m4_bending(
            mlp_1024, 1024, n_probes=256, n_vjp_dirs=32,
            output_variance_reduction="pca_stiefel", independent_sketch=True, n_sketch=64,
            seed=i, device=DEVICE, dtype="float32",
        )["elapsed_ms"])
        for i in range(5)
    ]
    rt_1024_ms = float(np.median(t1024_runs))

    # 3. 10-draw bootstrap 95% CIs on D_WH across all 6 CUDA widths (d_out=64)
    dwh_boot_cis: Dict[str, Any] = {}
    for d in cuda_widths:
        torch.manual_seed(83000 + d)
        mlp_d = smr.SmallMLP([d, d, d, 64], activation="gelu", bias=False).to(DEVICE)
        draws = [
            float(smr.fast_vjp_m4_bending(
                mlp_d, d, n_probes=256, n_vjp_dirs=32,
                output_variance_reduction="pca_stiefel",
                independent_sketch=True, n_sketch=64,
                seed=83500 + s, device=DEVICE, dtype="float32",
            )["dirichlet_wh"])
            for s in range(10)
        ]
        ci = common.bootstrap_ci(draws, n_boot=2000, ci=0.95, seed=83900 + d)
        ci["min_draw"] = float(min(draws))
        ci["max_draw"] = float(max(draws))
        ci["all_draws_ge_1"] = bool(min(draws) >= 1.0)
        dwh_boot_cis[f"d={d}"] = ci
        print(f"  [U3a D_WH CI d={d:4d}] mean={ci['mean']:.4f} 95% CI=[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] min={ci['min_draw']:.4f}")

    max_err_fnl = float(max(v["rel_err_summary"]["F_NL"]["mean"] for v in vjp_checks.values()))
    max_err_dwh = float(max(v["rel_err_summary"]["dirichlet_wh"]["mean"] for v in vjp_checks.values()))
    max_err_eb = float(max(v["rel_err_summary"]["E_bend"]["mean"] for v in vjp_checks.values()))
    max_err_rb = float(max(v["rel_err_summary"]["r_bend"]["mean"] for v in vjp_checks.values()))
    k2_errs_512 = [float(r["kappa2_hutchpp_rel_err"]) for r in cuda_multi["results"] if r["width"] <= 512 and r["kappa2_hutchpp_rel_err"] is not None]
    max_k2_err = float(max(k2_errs_512))
    all_ci_ge_1 = all(ci["ci_low"] >= 1.0 for ci in dwh_boot_cis.values())

    c_err = max(max_err_fnl, max_err_dwh, max_err_eb, max_err_rb) < 0.05
    c_rt = rt_1024_ms < 120.0
    c_k2 = max_k2_err <= 0.05
    c_cpu = len(cpu_multi["results"]) == 5

    kills: List[str] = []
    if max(max_err_fnl, max_err_dwh) >= 0.05:
        kills.append("U3a:F_NL_or_D_WH_err_ge_5pct")
    if rt_1024_ms >= 250.0:
        kills.append("U3a:d1024_rt_ge_250ms")
    if not all_ci_ge_1:
        kills.append("U3a:D_WH_ci95_low_lt_1")

    if len(kills) > 0:
        verdict = "REFUTED"
    elif c_err and c_rt and c_k2 and all_ci_ge_1 and c_cpu:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(
        f"  [U3a] Verdict={verdict} | max_err(F_NL={max_err_fnl:.2%}, D_WH={max_err_dwh:.2%}, E_bend={max_err_eb:.2%}, r_bend={max_err_rb:.2%}) "
        f"| d1024={rt_1024_ms:.1f}ms | k2_err512={max_k2_err:.2%} | all_CI>=1={all_ci_ge_1} ({time.time() - t0:.1f}s)"
    )
    return {
        "verdict": verdict,
        "kill_triggered": len(kills) > 0,
        "kill_reasons": kills,
        "elapsed_sec": float(time.time() - t0),
        "vjp_vs_exact_multi_out_64": vjp_checks,
        "haar_stiefel_k32_n10": haar32_ref,
        "haar_stiefel_k16_n10": haar16_ref,
        "pop_reference_m8192_checks": pop_ref_checks,
        "budget_vs_method_gain_decomposition": gain_decomp,
        "tests_two_sided_holm": u3a_tests,
        "cuda_benchmark_multi_out_64": cuda_multi,
        "cpu_benchmark_multi_out_64": cpu_multi,
        "d1024_independent_sketch_median_ms": rt_1024_ms,
        "d1024_independent_sketch_runs_ms": t1024_runs,
        "dwh_bootstrap_ci95_multi_out_64": dwh_boot_cis,
        "cuda_slope_128_to_1024": _fit_loglog_slope(cuda_multi["results"], 128),
        "cpu_slope_128_to_512": _fit_loglog_slope(cpu_multi["results"], 128),
        "checks": {
            "all_four_metrics_lt_5pct": bool(c_err),
            "d1024_rt_lt_120ms": bool(c_rt),
            "hutchpp_k2_err_le_5pct": bool(c_k2),
            "all_dwh_ci95_low_ge_1": bool(all_ci_ge_1),
            "cpu_sweep_ok": bool(c_cpu),
        },
    }


# =============================================================================
# U3b: Clean 3-Way Disjoint X_few P4(4a)/P6(6a) + Bugfix #2 + Matched d_aux=4 Leap-4
# =============================================================================

def _eval_fr_bnew_disjoint(w_core: np.ndarray, ds: Dict[str, Any], seed: int, steps: int = 400) -> float:
    if float(np.linalg.norm(w_core, "fro")) < RANK_TOL:
        return 0.5
    xf = torch.tensor(ds["X_few"], dtype=torch.float32, device=DEVICE)
    yf = torch.tensor(ds["splits"]["few"]["b_new"][:, None], dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(ds["X_va"], dtype=torch.float32, device=DEVICE)
    yv = ds["splits"]["va"]["b_new"]
    wt = torch.tensor(w_core, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        hf = F.relu(xf @ wt.T)
        hv = F.relu(xv @ wt.T)
        mu = hf.mean(dim=0, keepdim=True)
        sd = hf.std(dim=0, keepdim=True).clamp(min=1e-6)
        hf, hv = (hf - mu) / sd, (hv - mu) / sd
    _set_seed(seed + 8888)
    head = smr.SmallMLP(dims=[w_core.shape[0], 32, 1], activation="relu", bias=True).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-2, fused=(DEVICE.type == "cuda"))
    rng = np.random.default_rng(seed + 8889)
    n_f = int(hf.shape[0])
    for _ in range(steps):
        idx = torch.tensor(rng.integers(0, n_f, size=min(256, n_f)), dtype=torch.long, device=DEVICE)
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(head(hf[idx]), yf[idx]).backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        pred = (head(hv).squeeze(-1) > 0.0).cpu().numpy().astype(np.float64)
    return float(np.mean(pred == yv))


def _match_w(w_raw: np.ndarray, ref_model: nn.Module) -> Tuple[np.ndarray, float]:
    if float(np.linalg.norm(w_raw, "fro")) < RANK_TOL:
        return np.zeros_like(w_raw, dtype=np.float64), 0.0
    m = copy.deepcopy(ref_model).to(DEVICE)
    with torch.no_grad():
        m.linears[0].weight.copy_(torch.tensor(w_raw, dtype=torch.float32, device=DEVICE))
    nm = smr.full_tensor_norm_match(m, ref_model, inplace=True, tol=1e-6, strict=True)
    return m.linears[0].weight.detach().double().cpu().numpy().copy(), float(nm["max_rel_err"])


def _train_m3_window(ds: Dict[str, Any], seed: int) -> List[np.ndarray]:
    u0 = ds["U0"]
    x_tr_np = ds["X_tr"]
    ex = u0.copy()
    rng_t = np.random.default_rng(seed + 1234)
    ws = []
    for m in range(3):
        v_nm = smr.sample_orthonormal_basis(2, D_IN, seed=seed + 300 + m * 29, exclude_basis=ex)
        ex = np.vstack([ex, v_nm])
        rot = _haar_rot(R_CONCEPT, rng_t)
        zt = x_tr_np @ (rot @ u0).T
        nt = x_tr_np @ v_nm.T
        st = zt[:, 0] * zt[:, 1] + zt[:, 2] * zt[:, 3]
        ntc = nt[:, 0] * nt[:, 1]
        yt = ((st / max(float(np.std(st)), 1e-6)) + GAMMA_NUIS * (ntc / max(float(np.std(ntc)), 1e-6)) > 0.0).astype(np.float64)
        _set_seed(seed * 100 + m)
        mod = smr.SmallMLP(dims=[D_IN, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
        xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
        ytt = torch.tensor(yt[:, None], dtype=torch.float32, device=DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=2e-2, fused=(DEVICE.type == "cuda"))
        rng_b = np.random.default_rng(seed * 100 + m + 77)
        for _ in range(1000):
            idx = torch.tensor(rng_b.integers(0, xt.shape[0], size=256), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(mod(xt[idx]), ytt[idx]).backward()
            opt.step()
        w1 = mod.linears[0].weight.detach().double().cpu().numpy().copy()
        ws.append(w1[rng_t.permutation(D_HID)])
    return ws


def _train_m3_lazy(ds: Dict[str, Any], seed: int) -> List[np.ndarray]:
    alpha = 50.0
    lr = 1.0 / (alpha ** 2)
    xt = torch.tensor(ds["X_tr"], dtype=torch.float32, device=DEVICE)
    ws = []
    for m, tk in enumerate(("b_src", "b_new", "b_leap4")):
        yt = torch.tensor(ds["splits"]["tr"][tk][:, None], dtype=torch.float32, device=DEVICE)
        _set_seed(seed * 100 + 50 + m)
        mod = smr.SmallMLP(dims=[D_IN, 256, 1], activation="relu", bias=False).to(DEVICE)
        with torch.no_grad():
            f0 = mod(xt).detach()
        opt = torch.optim.SGD(mod.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
        rng_b = np.random.default_rng(seed * 100 + 99 + m)
        for _ in range(2500):
            idx = rng_b.integers(0, xt.shape[0], size=256)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(alpha * (mod(xt[idx]) - f0[idx]), yt[idx]).backward()
            opt.step()
        ws.append(mod.linears[0].weight.detach().double().cpu().numpy().copy())
    return ws


def _train_m3_wd_collapse(ds: Dict[str, Any], seed: int) -> List[np.ndarray]:
    xt = torch.tensor(ds["X_tr"], dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ds["splits"]["tr"]["b_src"][:, None], dtype=torch.float32, device=DEVICE)
    ws = []
    for m in range(3):
        _set_seed(seed * 100 + 80 + m)
        mod = smr.SmallMLP(dims=[D_IN, D_HID, D_HID, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=15.0)
        rng_b = np.random.default_rng(seed * 100 + 180 + m)
        for _ in range(1200):
            idx = rng_b.integers(0, xt.shape[0], size=256)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(mod(xt[idx]), yt[idx]).backward()
            opt.step()
        ws.append(mod.linears[0].weight.detach().double().cpu().numpy().copy())
    return ws


def _run_u3b() -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n[U3b] Clean 3-Way Disjoint X_few P4(4a)/P6(6a) + Bugfix #2 + Matched d_aux=4 Leap-4 (N={N_SEEDS})...")

    # --- (1) Clean 3-way disjoint X_few P4(4a) & P6(6a) ---
    arms_4a = ("ETF", "ZeroPad_RankR", "HeavyTail", "HalfCone", "Scratch")
    res_4a: Dict[str, List[float]] = {a: [] for a in arms_4a}
    regimes_6a = (
        "Oracle_ETF",
        "Window_ProjMean_ETF",
        "Window_ProjMean_Proj",
        "Window_SVD_NaiveAvg_Raw",
        "Outside_Lazy_ETF",
        "Outside_WDCollapse_ETF",
    )
    recs_6a: List[Dict[str, Any]] = []
    recs_6a_by_reg: Dict[str, List[Dict[str, Any]]] = {r: [] for r in regimes_6a}
    max_norm_err = 0.0
    jb_logs: List[Dict[str, Any]] = []

    for sd in range(N_SEEDS):
        ds = smr.generate_primitive1_dataset(
            n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
            regime="R0_Clean", seed=sd, verify_jb=True, jb_max=0.55,
        )
        _assert_three_way_disjoint(ds["X_tr"], ds["X_few"], ds["X_va"])
        jb_logs.append({"seed": int(sd), "jb_tr": float(ds["jb_bnew_given_bsrc_tr"]), "jb_va": float(ds["jb_bnew_given_bsrc_va"])})
        u0 = ds["U0"]
        _set_seed(sd + 100)
        ref_m = smr.SmallMLP(dims=[D_IN, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
        t_norm = float(torch.linalg.norm(ref_m.linears[0].weight.detach().double()).item())

        # P4(4a) on strictly disjoint X_few
        for arm in arms_4a:
            kw: Dict[str, Any] = dict(d_hid=D_HID, ref_model=ref_m, seed=sd + 10, tol=1e-6)
            if arm == "HeavyTail":
                kw["skew_ratio"] = 20.0
            if arm == "HalfCone":
                kw["half_cone_spread"] = 0.80
            c = smr.build_geometry_core(u0, mode=arm, **kw)
            max_norm_err = max(max_norm_err, float(c["norm_match"]["max_rel_err"]))
            res_4a[arm].append(_eval_fr_bnew_disjoint(c["W_core"], ds, seed=sd))

        # P6(6a) with Bugfix #2 exact zero-row limit (sqrt(2), 2 - 1/r) on strictly disjoint X_few
        w_or, ne_or = _match_w(smr.compile_etf_core(u0, d_out=D_HID, seed=sd, target_norm=t_norm), ref_m)
        fr_or = _eval_fr_bnew_disjoint(w_or, ds, seed=sd)
        w_win = _train_m3_window(ds, seed=sd)
        pm_win = smr.grassmann_proj_mean(w_win, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=sd, canonical_balance=False)
        w_pm_etf, ne1 = _match_w(smr.compile_etf_core(pm_win["U0_hat"], d_out=D_HID, seed=sd + 1, target_norm=t_norm), ref_m)
        w_pm_proj, ne2 = _match_w(smr.compile_proj_core(w_win[0], pm_win["U0_hat"], target_norm=t_norm), ref_m)
        w_svd_raw, ne3 = _match_w(smr.svd_naive_avg_raw(w_win, r=R_CONCEPT, canonical_balance=False, target_norm=t_norm), ref_m)
        w_lz = _train_m3_lazy(ds, seed=sd)
        pm_lz = smr.grassmann_proj_mean(w_lz, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=sd, canonical_balance=False)
        w_lz_etf, ne4 = _match_w(smr.compile_etf_core(pm_lz["U0_hat"], d_out=D_HID, seed=sd + 2, target_norm=t_norm), ref_m)
        w_wd = _train_m3_wd_collapse(ds, seed=sd)
        wd_collapsed = min(float(np.linalg.norm(w, "fro")) for w in w_wd) < 1e-4
        w_wd_core = np.zeros((D_HID, D_IN), dtype=np.float64) if wd_collapsed else smr.compile_etf_core(
            smr.grassmann_proj_mean(w_wd, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=sd, canonical_balance=False)["U0_hat"],
            d_out=D_HID, seed=sd + 3, target_norm=t_norm,
        )
        max_norm_err = max(max_norm_err, ne_or, ne1, ne2, ne3, ne4)

        items_6a = [
            ("Oracle_ETF", w_or, u0, fr_or),
            ("Window_ProjMean_ETF", w_pm_etf, pm_win["U0_hat"], _eval_fr_bnew_disjoint(w_pm_etf, ds, seed=sd)),
            ("Window_ProjMean_Proj", w_pm_proj, pm_win["U0_hat"], _eval_fr_bnew_disjoint(w_pm_proj, ds, seed=sd)),
            ("Window_SVD_NaiveAvg_Raw", w_svd_raw, None, _eval_fr_bnew_disjoint(w_svd_raw, ds, seed=sd)),
            ("Outside_Lazy_ETF", w_lz_etf, pm_lz["U0_hat"], _eval_fr_bnew_disjoint(w_lz_etf, ds, seed=sd)),
            ("Outside_WDCollapse_ETF", w_wd_core, np.zeros((0, D_IN)), _eval_fr_bnew_disjoint(w_wd_core, ds, seed=sd)),
        ]
        for rname, wc, u_hc, frc in items_6a:
            dr = smr.compute_round_trip_defect(wc, u0, fr_core=frc, fr_oracle=fr_or, U_hat=u_hc, n_z=4096, rank_tol=RANK_TOL, seed=sd)
            dr["seed"] = int(sd)
            dr["regime"] = rname
            recs_6a.append(dr)
            recs_6a_by_reg[rname].append(dr)

    # Verify Bugfix #2 exact zero-row boundary on Outside_WDCollapse_ETF
    wd_dsub_mean = float(np.mean([r["delta_sub"] for r in recs_6a_by_reg["Outside_WDCollapse_ETF"]]))
    wd_dcone_mean = float(np.mean([r["delta_cone"] for r in recs_6a_by_reg["Outside_WDCollapse_ETF"]]))
    expected_zero_dsub = math.sqrt(2.0)
    expected_zero_dcone = 2.0 - 1.0 / float(R_CONCEPT)
    zero_check = smr.compute_round_trip_defect(np.zeros((D_HID, D_IN)), np.eye(R_CONCEPT, D_IN), fr_core=0.5, fr_oracle=0.95, U_hat=np.zeros((0, D_IN)), n_z=512, rank_tol=RANK_TOL, seed=0)
    bugfix2_exact_ok = (
        abs(float(zero_check["delta_sub"]) - expected_zero_dsub) < 1e-12
        and abs(float(zero_check["delta_cone"]) - expected_zero_dcone) < 1e-12
    )
    assert bugfix2_exact_ok, f"Bugfix #2 mismatch: {zero_check}"

    sp_6a = smr.seed_stratified_perm_spearman(
        [r["composite_c025"] for r in recs_6a],
        [r["delta_func"] for r in recs_6a],
        [r["seed"] for r in recs_6a],
        n_perm=N_PERM, seed=303,
    )
    # Non-constructed 4-point Spearman excluding constructed Oracle_ETF & Outside_WDCollapse_ETF endpoints
    non_constructed_regs = {
        "Window_ProjMean_ETF",
        "Window_ProjMean_Proj",
        "Window_SVD_NaiveAvg_Raw",
        "Outside_Lazy_ETF",
    }
    recs_6a_4pt = [r for r in recs_6a if r["regime"] in non_constructed_regs]
    sp_6a_4pt = smr.seed_stratified_perm_spearman(
        [r["composite_c025"] for r in recs_6a_4pt],
        [r["delta_func"] for r in recs_6a_4pt],
        [r["seed"] for r in recs_6a_4pt],
        n_perm=N_PERM, seed=304,
    )

    tests_4a = {
        f"ETF_vs_{a}": common.paired_wilcoxon_stats(res_4a["ETF"], res_4a[a], direction=0)
        for a in arms_4a if a != "ETF"
    }
    print(f"  [U3b P4(4a) X_few] " + " | ".join(f"{a}={np.mean(res_4a[a]):.4f}" for a in arms_4a))
    print(
        f"  [U3b P6(6a) X_few Bugfix#2] rho_6pt={sp_6a['spearman_rho']:.4f} (p2={sp_6a['p_two_sided']:.5f}) | "
        f"rho_4pt={sp_6a_4pt['spearman_rho']:.4f} (p2={sp_6a_4pt['p_two_sided']:.5f}) | "
        f"WD(d_sub={wd_dsub_mean:.3f}, d_cone={wd_dcone_mean:.3f})"
    )

    # --- (2) Matched d_aux = 4 Leap-4 Anchor Check (R2H_NuisMod_Heavy, N=10) ---
    arms_l4 = ("Scratch", "1Bit_Aligned_4D", "Clean_MSE_4D", "Corrupt_MSE_4D", "Corrupt_Huber_4D", "WrongBasin_4D")
    res_l4: Dict[str, Dict[str, List[float]]] = {a: {"va": [], "ov_warm": [], "ov_ft": []} for a in arms_l4}
    for sd in range(N_SEEDS):
        ds = smr.generate_primitive1_dataset(
            n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
            regime="R2H_NuisMod_Heavy", seed=sd, verify_jb=True, jb_max=0.55,
        )
        _assert_three_way_disjoint(ds["X_tr"], ds["X_few"], ds["X_va"])
        xt = torch.tensor(ds["X_tr"], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(ds["X_va"], dtype=torch.float32, device=DEVICE)
        yl_tr = torch.tensor(ds["splits"]["tr"]["b_leap4"][:, None], dtype=torch.float32, device=DEVICE)
        yl_va = ds["splits"]["va"]["b_leap4"]
        z_tr = ds["X_tr"] @ ds["U0"].T
        alpha_tr = ds["splits"]["tr"]["alpha"][:, None]
        z_corr_tr = alpha_tr * z_tr
        b_half_tr = (z_corr_tr > 0.0).astype(np.float32)

        for arm in arms_l4:
            _set_seed(sd + 100)
            trunk = smr.SmallMLP(dims=[D_IN, D_HID, D_HID, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
            if arm != "Scratch":
                aux_head = nn.Linear(D_HID, 4, bias=False).to(DEVICE)
                if arm == "1Bit_Aligned_4D":
                    yt_aux = torch.tensor(b_half_tr, dtype=torch.float32, device=DEVICE)
                elif arm == "WrongBasin_4D":
                    yt_aux = torch.tensor(ds["splits"]["tr"]["b_seed_wrong"], dtype=torch.float32, device=DEVICE)
                elif arm == "Clean_MSE_4D":
                    yt_aux = torch.tensor(z_tr, dtype=torch.float32, device=DEVICE)
                else:
                    yt_aux = torch.tensor(z_corr_tr, dtype=torch.float32, device=DEVICE)
                params = list(trunk.linears[:4].parameters()) + list(aux_head.parameters())
                opt_w = torch.optim.AdamW(params, lr=3e-3, weight_decay=2e-2, fused=(DEVICE.type == "cuda"))
                rng_w = np.random.default_rng(sd + 111)
                for _ in range(600):
                    idx = torch.tensor(rng_w.integers(0, xt.shape[0], size=256), dtype=torch.long, device=DEVICE)
                    opt_w.zero_grad(set_to_none=True)
                    h = xt[idx]
                    for lin in trunk.linears[:-1]:
                        h = F.relu(lin(h))
                    out = aux_head(h)
                    if arm in ("1Bit_Aligned_4D", "WrongBasin_4D"):
                        loss = F.binary_cross_entropy_with_logits(out, yt_aux[idx])
                    elif arm == "Corrupt_Huber_4D":
                        loss = F.huber_loss(out, yt_aux[idx], delta=1.0)
                    else:
                        loss = F.mse_loss(out, yt_aux[idx])
                    if not torch.isfinite(loss):
                        break
                    loss.backward()
                    if arm == "Corrupt_MSE_4D":
                        torch.nn.utils.clip_grad_norm_(params, 100.0)
                    opt_w.step()
            ov_w = float(smr.subspace_overlap_u0(trunk.linears[0].weight.detach().double().cpu().numpy(), ds["U0"], r=R_CONCEPT))
            opt_m = torch.optim.AdamW(trunk.parameters(), lr=3e-3, weight_decay=1e-2, fused=(DEVICE.type == "cuda"))
            rng_m = np.random.default_rng(sd + 333)
            for _ in range(1200):
                idx = torch.tensor(rng_m.integers(0, xt.shape[0], size=256), dtype=torch.long, device=DEVICE)
                opt_m.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(trunk(xt[idx]), yl_tr[idx]).backward()
                opt_m.step()
            trunk.eval()
            with torch.no_grad():
                va = float(((trunk(xv).squeeze(-1) > 0.0).cpu().numpy() == (yl_va > 0.5)).mean())
            ov_f = float(smr.subspace_overlap_u0(trunk.linears[0].weight.detach().double().cpu().numpy(), ds["U0"], r=R_CONCEPT))
            res_l4[arm]["va"].append(va)
            res_l4[arm]["ov_warm"].append(ov_w)
            res_l4[arm]["ov_ft"].append(ov_f)

    tests_l4 = {
        f"1Bit4D_vs_{a}": {
            "va": common.paired_wilcoxon_stats(res_l4["1Bit_Aligned_4D"]["va"], res_l4[a]["va"], direction=0),
            "ov_warm": common.paired_wilcoxon_stats(res_l4["1Bit_Aligned_4D"]["ov_warm"], res_l4[a]["ov_warm"], direction=0),
        }
        for a in arms_l4 if a != "1Bit_Aligned_4D"
    }
    # Step-down Holm-Bonferroni correction across ALL 14 paired Wilcoxon tests in U3b
    p_map_u3b: Dict[str, float] = {}
    for k4, rec4 in tests_4a.items():
        p_map_u3b[f"p4.{k4}"] = rec4["p_paired"]
    for kl, sub in tests_l4.items():
        p_map_u3b[f"leap4.{kl}.va"] = sub["va"]["p_paired"]
        p_map_u3b[f"leap4.{kl}.ov_warm"] = sub["ov_warm"]["p_paired"]
    adj_u3b = common.holm_bonferroni(p_map_u3b)
    for k4, rec4 in tests_4a.items():
        rec4["p_holm"] = adj_u3b[f"p4.{k4}"]
    for kl, sub in tests_l4.items():
        sub["va"]["p_holm"] = adj_u3b[f"leap4.{kl}.va"]
        sub["ov_warm"]["p_holm"] = adj_u3b[f"leap4.{kl}.ov_warm"]
    holm_u3b_info = {
        "n_tests_total": len(adj_u3b),
        "n_p_holm_lt_0.05": sum(1 for v in adj_u3b.values() if v is not None and v < 0.05),
        "n_p_holm_lt_0.01": sum(1 for v in adj_u3b.values() if v is not None and v < 0.01),
        "adjusted_p_values": adj_u3b,
    }
    print("  [U3b Matched d_aux=4 Leap-4]")
    for a in arms_l4:
        print(f"    {a:<18s}: va={np.mean(res_l4[a]['va']):.4f} | ov_warm={np.mean(res_l4[a]['ov_warm']):.4f}")

    # Exact §4.3 U3b CORROBORATE / KILL checks
    c_p4 = (
        tests_4a["ETF_vs_ZeroPad_RankR"]["diff_mean"] >= 0.08
        and tests_4a["ETF_vs_ZeroPad_RankR"]["p_paired"] < 0.01
        and tests_4a["ETF_vs_HalfCone"]["diff_mean"] >= 0.05
        and tests_4a["ETF_vs_HalfCone"]["p_paired"] < 0.01
        and tests_4a["ETF_vs_Scratch"]["diff_mean"] >= 0.25
        and tests_4a["ETF_vs_Scratch"]["p_paired"] < 0.01
        and tests_4a["ETF_vs_HeavyTail"]["diff_mean"] > 0.0
        and tests_4a["ETF_vs_HeavyTail"]["p_paired"] < 0.01
    )
    c_p6 = (sp_6a["spearman_rho"] >= 0.90 and sp_6a["p_two_sided"] < 0.001 and bugfix2_exact_ok)
    c_l4 = (
        float(np.mean(res_l4["1Bit_Aligned_4D"]["va"])) >= 0.80
        and float(np.mean(res_l4["1Bit_Aligned_4D"]["ov_warm"])) >= 0.95
        and tests_l4["1Bit4D_vs_Corrupt_MSE_4D"]["va"]["diff_mean"] >= 0.15
        and tests_l4["1Bit4D_vs_Corrupt_MSE_4D"]["ov_warm"]["diff_mean"] >= 0.30
        and tests_l4["1Bit4D_vs_Corrupt_MSE_4D"]["va"]["p_paired"] < 0.01
        and tests_l4["1Bit4D_vs_Corrupt_Huber_4D"]["ov_warm"]["diff_mean"] >= 0.15
        and tests_l4["1Bit4D_vs_Corrupt_Huber_4D"]["ov_warm"]["p_paired"] < 0.01
        and tests_l4["1Bit4D_vs_Corrupt_Huber_4D"]["va"]["p_paired"] < 0.05
        and tests_l4["1Bit4D_vs_WrongBasin_4D"]["va"]["p_paired"] < 0.01
        and tests_l4["1Bit4D_vs_Scratch"]["va"]["p_paired"] < 0.01
    )

    kills: List[str] = []
    if tests_4a["ETF_vs_ZeroPad_RankR"]["p_paired"] >= 0.05 or tests_4a["ETF_vs_ZeroPad_RankR"]["diff_mean"] <= 0.0:
        kills.append("U3b:ETF_vs_ZeroPad_not_sig")
    if tests_4a["ETF_vs_HalfCone"]["p_paired"] >= 0.05 or tests_4a["ETF_vs_HalfCone"]["diff_mean"] <= 0.0:
        kills.append("U3b:ETF_vs_HalfCone_not_sig")
    if tests_l4["1Bit4D_vs_Corrupt_MSE_4D"]["va"]["p_paired"] >= 0.05 or tests_l4["1Bit4D_vs_Corrupt_MSE_4D"]["va"]["diff_mean"] <= 0.0:
        kills.append("U3b:1Bit4D_vs_CorruptMSE_not_sig")
    if tests_l4["1Bit4D_vs_Corrupt_Huber_4D"]["ov_warm"]["p_paired"] >= 0.05 or tests_l4["1Bit4D_vs_Corrupt_Huber_4D"]["ov_warm"]["diff_mean"] <= 0.0:
        kills.append("U3b:1Bit4D_vs_CorruptHuber_ov_not_sig")

    if len(kills) > 0:
        verdict = "REFUTED"
    elif c_p4 and c_p6 and c_l4:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"  [U3b] Verdict={verdict} | checks=(p4={c_p4}, p6={c_p6}, l4={c_l4}) | kills={kills} ({time.time() - t0:.1f}s)")
    return {
        "verdict": verdict,
        "kill_triggered": len(kills) > 0,
        "kill_reasons": kills,
        "elapsed_sec": float(time.time() - t0),
        "max_norm_rel_err": float(max_norm_err),
        "jb_logs": jb_logs,
        "bugfix2_exact_zero_boundary_ok": bool(bugfix2_exact_ok),
        "bugfix2_zero_check": zero_check,
        "p4_4a_disjoint_xfew": {
            "summaries": {a: common.summarize_array(res_4a[a]) for a in arms_4a},
            "tests_two_sided": tests_4a,
            "raw_fr_few": res_4a,
        },
        "p6_6a_disjoint_xfew_bugfix2": {
            "composite_spearman_10k": sp_6a,
            "composite_spearman_4pt_nonconstructed": sp_6a_4pt,
            "wd_collapse_d_sub_mean": wd_dsub_mean,
            "wd_collapse_d_cone_mean": wd_dcone_mean,
            "expected_zero_d_sub": expected_zero_dsub,
            "expected_zero_d_cone": expected_zero_dcone,
            "summaries": {
                r: {
                    k: common.summarize_array([row[k] for row in recs_6a_by_reg[r]])
                    for k in ("delta_sub", "delta_cone", "delta_func", "composite_c025", "fr_core")
                }
                for r in regimes_6a
            },
        },
        "matched_d_aux_4_leap4": {
            "huber_delta_note": "fixed delta=1.0 (consistent with Part 3 P3)",
            "summaries": {
                a: {k: common.summarize_array(res_l4[a][k]) for k in ("va", "ov_warm", "ov_ft")}
                for a in arms_l4
            },
            "tests_two_sided": tests_l4,
            "raw": res_l4,
        },
        "holm_bonferroni_u3b": holm_u3b_info,
        "checks": {"p4_4a_xfew": bool(c_p4), "p6_6a_bugfix2": bool(c_p6), "matched_d_aux4_leap4": bool(c_l4)},
    }


def main() -> None:
    t_all = time.time()
    print(f"=== Experiment U3: Partial Closures (U3a V8 VJP + U3b Disclosures #1/#2) on {DEVICE} | smr v{smr.__version__} ===")
    u3a = _run_u3a()
    u3b = _run_u3b()

    if u3a["kill_triggered"] or u3b["kill_triggered"]:
        verdict = "REFUTED"
    elif u3a["verdict"] == "CORROBORATED" and u3b["verdict"] == "CORROBORATED":
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"\n[U3 Combined] Verdict={verdict} (U3a={u3a['verdict']}, U3b={u3b['verdict']}) | elapsed={time.time() - t_all:.1f}s")
    payload = {
        "criterion": "U3",
        "title": "Targeted Closure of Fixable PARTIALs (Cor. U3.1 Stiefel VJP + Disjoint X_few P4/P6 Bugfix#2 + Matched d_aux=4 Leap-4)",
        "verdict": verdict,
        "kill_triggered": bool(u3a["kill_triggered"] or u3b["kill_triggered"]),
        "kill_reasons": list(u3a["kill_reasons"]) + list(u3b["kill_reasons"]),
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "small_matrix_rmt_version": smr.__version__,
        "elapsed_sec": float(time.time() - t_all),
        "U3a_stiefel_vjp": u3a,
        "U3b_part3_disclosures": u3b,
    }
    common.save_json_strict(str(OUT_PATH), payload)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
