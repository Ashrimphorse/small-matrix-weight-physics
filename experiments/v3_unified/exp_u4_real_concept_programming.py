"""Pre-registered Experiment U4: End-to-End Real-Data Concept-Level Weight-Space Programming.

Two real-data suites on NVIDIA CUDA GPU (N = 10 seeds each):
  - U4a (Real Fashion-MNIST 100% Class- & Image-Disjoint Transfer):
      Source classes {0:T-shirt, 1:Trouser, 2:Pullover, 4:Coat} (24,000 train)
      -> unseen target {3:Dress, 6:Shirt} (balanced n_few=32, 2,000 test).
      Two corrupted source regimes:
        1. FMNIST_R2H_Mult: multiplicative heavy-tail nuisance (selects sign_zero)
        2. FMNIST_AddShift_Pos: exp(0.5 b_pm) + 2.0 > 2.0 (selects pairwise_rank / median_sign;
           sign_zero collapses to constant +1!)
      Full ConceptProgram flow: select_onebit_quotient -> instantiate ->
      diagnose_model (D_WH) -> compute_probe_cka_overlap (localizing k*>=2 while
      rejecting Footwear {5,7,9} & random-label Mem >= 90%) -> transfer k*=2
      norm-matched (< 1e-6) vs MSE_Cont, Mismatched_1Bit, Huber_Adapt, NaiveAvg,
      Scratch (+ shuffled-label target control).
  - U4b (Real Tiny-Shakespeare LoRA r=16 End-to-End Programming):
      10 independent seeds: SmallCharGPT (d=64, H=4, L=2, V=65) + balanced
      LoRA r=16 adapters (LA1, LA2 on Domain A; LB1 on Domain B; rank-matched
      Spectral Surrogate; random-label memorizer).
        1. canonical_balance_lora float64 GL(16) invariance <= 1e-12 (raw > 5x)
        2. |Z_base| Spectral-Surrogate gate (signed AUROC >= 0.95)
        3. C_LoRA_subspace routing (same_vs_orth & same_vs_mem signed AUROC >= 0.95)
        4. compose_lora_tsv_polar (scale=0.7) vs NaiveAvg & TaskArith on held-out
           (PPL_A, PPL_B) mean and worst-case (p_2 < 0.01) + same-concept merge PPL.

Datasets load strictly via SMR_DATA_DIR outside releases/.
Strict JSON output (allow_nan=False) with zero personal paths.
"""

from __future__ import annotations

import copy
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
V2_EXP_DIR = EXP_ROOT / "v2"
SRC_DIR = REPO_ROOT / "src"
OUT_PATH = REPO_ROOT / "results" / "v3_unified" / "exp_u4_real_concept_programming.json"

for _p in (str(SRC_DIR), str(EXP_ROOT), str(V2_EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import small_matrix_rmt as smr  # noqa: E402
import common  # noqa: E402
import datasets as ds_v2  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_SEEDS = 10


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# U4a: Real Fashion-MNIST End-to-End ConceptProgram
# =============================================================================

def _fit_pca_source_only(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    src_classes: Tuple[int, ...] = (0, 1, 2, 4),
    n_components: int = 32,
) -> Dict[str, Any]:
    """Fit PCA STRICTLY on source-class training images (zero target/footwear images in fit)."""
    src_mask = np.isin(y_train, list(src_classes))
    assert np.all(np.isin(y_train[src_mask], list(src_classes)))
    assert not np.any(np.isin(y_train[src_mask], [3, 5, 6, 7, 8, 9]))

    x_tr_f = x_train.reshape(x_train.shape[0], -1).astype(np.float64)
    x_te_f = x_test.reshape(x_test.shape[0], -1).astype(np.float64)
    x_fit = x_tr_f[src_mask]
    mu = x_fit.mean(axis=0, keepdims=True)
    x_fit_c = x_fit - mu
    cov = (x_fit_c.T @ x_fit_c) / max(float(x_fit_c.shape[0] - 1), 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    k = int(n_components)
    comps = eigvecs[:, :k]
    var_k = eigvals[:k]
    scale = np.sqrt(np.maximum(var_k, 1e-12))[None, :]
    z_tr = ((x_tr_f - mu) @ comps) / scale
    z_te = ((x_te_f - mu) @ comps) / scale
    return {
        "Z_train": z_tr.astype(np.float32),
        "Z_test": z_te.astype(np.float32),
        "explained_variance_ratio": float(np.sum(var_k) / max(float(np.sum(eigvals)), 1e-30)),
        "pca_fit_classes": list(src_classes),
        "pca_fit_n_images": int(np.sum(src_mask)),
        "pca_target_images_in_fit": int(np.sum(np.isin(y_train[src_mask], [3, 6]))),
        "pca_footwear_images_in_fit": int(np.sum(np.isin(y_train[src_mask], [5, 7, 9]))),
    }


def _train_fmnist_src(x_src_t: torch.Tensor, y_arr: np.ndarray, loss_mode: str, sd: int, steps: int = 1600) -> smr.SmallMLP:
    _set_seed(sd)
    out_d = int(y_arr.shape[1])
    m = smr.SmallMLP([32, 32, 32, 32, out_d], activation="relu", bias=False).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.02, fused=(DEVICE.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-4)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(sd + 19)
    n_s = int(x_src_t.shape[0])

    if loss_mode == "sign_zero":
        y_bit = (y_arr > 0.0).astype(np.float32)
        yt = torch.tensor(y_bit, device=DEVICE)
    elif loss_mode == "shifted_sign_zero_1.5":
        y_bit = (y_arr > 1.5).astype(np.float32)
        mean_b = float(np.mean(y_bit))
        assert 0.10 < mean_b < 0.90, f"Degenerate shifted_sign_zero_1.5 mean={mean_b:.4f}"
        yt = torch.tensor(y_bit, device=DEVICE)
    elif loss_mode == "quantile_80":
        q80 = np.quantile(y_arr, 0.80, axis=0, keepdims=True)
        y_bit = (y_arr > q80).astype(np.float32)
        mean_b = float(np.mean(y_bit))
        assert 0.10 < mean_b < 0.90, f"Degenerate quantile_80 mean={mean_b:.4f}"
        yt = torch.tensor(y_bit, device=DEVICE)
    elif loss_mode == "median_sign":
        cols = [smr.median_sign_1bit_target(y_arr[:, j]) for j in range(out_d)]
        yt = torch.tensor(np.column_stack(cols).astype(np.float32), device=DEVICE)
    elif loss_mode == "pairwise_rank":
        yt = torch.tensor(y_arr.astype(np.float32), device=DEVICE)
    elif loss_mode == "huber_adapt":
        yt = torch.tensor(y_arr.astype(np.float32), device=DEVICE)
        delta = float(smr.adaptive_mad_delta(y_arr[:, 0], c=1.345))
    else:
        yt = torch.tensor(y_arr.astype(np.float32), device=DEVICE)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if loss_mode == "pairwise_rank":
            i1 = torch.randint(0, n_s, (512,), generator=gen, device=DEVICE)
            i2 = torch.randint(0, n_s, (512,), generator=gen, device=DEVICE)
            lbl = (yt[i1] > yt[i2]).float()
            loss = F.binary_cross_entropy_with_logits(m(x_src_t[i1]) - m(x_src_t[i2]), lbl)
        else:
            idx = torch.randint(0, n_s, (512,), generator=gen, device=DEVICE)
            out = m(x_src_t[idx])
            if loss_mode in ("sign_zero", "median_sign", "shifted_sign_zero_1.5", "quantile_80"):
                loss = F.binary_cross_entropy_with_logits(out, yt[idx])
            elif loss_mode == "huber_adapt":
                loss = F.huber_loss(out, yt[idx], delta=delta)
            else:
                loss = F.mse_loss(out, yt[idx])
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 100.0)
        opt.step()
        sched.step()
    m.eval()
    return m


def _run_u4a(fm: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n[U4a] Real Fashion-MNIST Source-Only-PCA ConceptProgram (N={N_SEEDS}, n_few=32)...")
    p32 = _fit_pca_source_only(fm["X_train"], fm["y_train"], fm["X_test"], src_classes=(0, 1, 2, 4), n_components=32)
    assert p32["pca_target_images_in_fit"] == 0 and p32["pca_footwear_images_in_fit"] == 0
    z_tr, y_tr = p32["Z_train"], fm["y_train"]
    z_te, y_te = p32["Z_test"], fm["y_test"]

    src_mask = np.isin(y_tr, [0, 1, 2, 4])
    tgt_tr_mask = np.isin(y_tr, [3, 6])
    tgt_te_mask = np.isin(y_te, [3, 6])
    fw_mask = np.isin(y_tr, [5, 7, 9])

    x_src, y_src_cls = z_tr[src_mask], y_tr[src_mask]
    b1_pm = np.isin(y_src_cls, [0, 2]).astype(np.float64) * 2.0 - 1.0
    b2_pm = np.isin(y_src_cls, [0, 1]).astype(np.float64) * 2.0 - 1.0
    y_clean_2 = np.column_stack([b1_pm, b2_pm])

    rng_n = np.random.default_rng(42)
    alpha_nuis = np.exp(1.2 * (x_src[:, 24] + 0.7 * x_src[:, 25])) * (1.0 + rng_n.pareto(1.25, size=x_src.shape[0]))
    x_src_t = torch.tensor(x_src, dtype=torch.float32, device=DEVICE)

    x_fw = z_tr[fw_mask]
    y_fw = (y_tr[fw_mask] == 9).astype(np.float64)[:, None]
    x_fw_t = torch.tensor(x_fw, dtype=torch.float32, device=DEVICE)

    x_tgt_pool = z_tr[tgt_tr_mask]
    y_tgt_pool = (y_tr[tgt_tr_mask] == 6).astype(np.float32)
    x_tgt_te = torch.tensor(z_te[tgt_te_mask], dtype=torch.float32, device=DEVICE)
    y_tgt_te = torch.tensor((y_te[tgt_te_mask] == 6).astype(np.float32), device=DEVICE)

    q_mult_info = smr.select_onebit_quotient("multiplicative")
    q_add_info = smr.select_onebit_quotient("additive_shift_mult")
    q_mult = str(q_mult_info["quotient"])
    q_add = str(q_add_info["quotient"])
    print(f"  select_onebit_quotient: multiplicative->{q_mult}, additive_shift_mult->{q_add}")

    y_r2h = alpha_nuis[:, None] * y_clean_2
    y_add_mult = alpha_nuis[:, None] * y_clean_2 + 2.5
    q80_add = np.quantile(y_add_mult, 0.80, axis=0, keepdims=True)
    mis_stats = {
        "FMNIST_R2H_Mult": {"mode": "shifted_sign_zero_1.5", "positive_frac": float(np.mean(y_r2h > 1.5))},
        "FMNIST_AddShift_Pos": {"mode": "quantile_80", "positive_frac": float(np.mean(y_add_mult > q80_add))},
    }
    assert 0.10 < mis_stats["FMNIST_R2H_Mult"]["positive_frac"] < 0.90
    assert 0.10 < mis_stats["FMNIST_AddShift_Pos"]["positive_frac"] < 0.90

    regimes = [
        ("FMNIST_R2H_Mult", "multiplicative", y_r2h, q_mult, "shifted_sign_zero_1.5"),
        ("FMNIST_AddShift_Pos", "additive_shift_mult", y_add_mult, q_add, "quantile_80"),
    ]
    arms = (
        "ConceptProgram_Localized",
        "CompileProgram_ETF_k1",
        "ConceptProgram_Matched_k2",
        "MSE_Cont_k2",
        "Mismatched_1Bit_k2",
        "Huber_Adapt_k2",
        "NaiveAvg_k2",
        "Scratch",
    )
    all_reg_out: Dict[str, Any] = {}
    max_norm_err = 0.0

    for reg_name, noise_geom, y_obs, matched_mode, mis_1bit_mode in regimes:
        recs: Dict[str, List[float]] = {a: [] for a in arms}
        shuf_accs: List[float] = []
        dwh_match, dwh_mse, dwh_mis = [], [], []
        k_same, k_fw, k_mem, k_used_loc = [], [], [], []
        prog_k2_list: List[float] = []
        fw_rej, mem_rej = 0, 0

        for sd in range(N_SEEDS):
            m_match = _train_fmnist_src(x_src_t, y_obs, matched_mode, sd * 100 + 1)
            m_b1 = _train_fmnist_src(x_src_t, y_obs[:, 0:1], matched_mode, sd * 100 + 2)
            m_b2 = _train_fmnist_src(x_src_t, y_obs[:, 1:2], matched_mode, sd * 100 + 3)
            m_mse = _train_fmnist_src(x_src_t, y_obs, "mse", sd * 100 + 4)
            m_hub = _train_fmnist_src(x_src_t, y_obs, "huber_adapt", sd * 100 + 5)
            m_mis = _train_fmnist_src(x_src_t, y_obs, mis_1bit_mode, sd * 100 + 6)

            m_fw = _train_fmnist_src(x_fw_t, y_fw, "sign_zero", sd * 100 + 7, steps=800)
            rng_m = np.random.default_rng(500 + sd)
            idx_mem = rng_m.choice(x_src.shape[0], size=1000, replace=False)
            y_mem = rng_m.integers(0, 2, size=(1000, 1)).astype(np.float64)
            m_mem = _train_fmnist_src(x_src_t[idx_mem], y_mem, "sign_zero", sd * 100 + 8, steps=1200)

            dg_m = smr.diagnose_model(m_match, n_probes=512, n_rot=6, seed=sd, device=DEVICE)
            dg_e = smr.diagnose_model(m_mse, n_probes=512, n_rot=6, seed=sd, device=DEVICE)
            dg_x = smr.diagnose_model(m_mis, n_probes=512, n_rot=6, seed=sd, device=DEVICE)
            dwh_match.append(float(dg_m["m4_dirichlet_wh"]))
            dwh_mse.append(float(dg_e["m4_dirichlet_wh"]))
            dwh_mis.append(float(dg_x["m4_dirichlet_wh"]))

            ck_same = smr.compute_probe_cka_overlap(m_b1, m_b2, activation="relu", n_probes=512, n_null=16, seed=sd, retain_frac=0.50, device=DEVICE)
            ck_fw = smr.compute_probe_cka_overlap(m_b1, m_fw, activation="relu", n_probes=512, n_null=16, seed=sd + 30, retain_frac=0.50, device=DEVICE)
            ck_mem = smr.compute_probe_cka_overlap(m_b1, m_mem, activation="relu", n_probes=512, n_null=16, seed=sd + 60, retain_frac=0.50, device=DEVICE)
            k_st = int(ck_same["k_star_pred"])
            k_same.append(k_st)
            k_fw.append(int(ck_fw["k_star_pred"]))
            k_mem.append(int(ck_mem["k_star_pred"]))
            if int(ck_fw["k_star_pred"]) == 0:
                fw_rej += 1
            if int(ck_mem["k_star_pred"]) == 0:
                mem_rej += 1

            # Genuine smr.compile_program call (GrassmannCore-ProjMean + ETF Layer-1 compilation from [m_b1, m_b2])
            prog_etf = smr.compile_program(
                [copy.deepcopy(m_b1).cpu(), copy.deepcopy(m_b2).cpu()],
                compile_mode="etf",
                noise_geometry=noise_geom,
                depth_k=1,
                extraction_mode="proj_mean",
                r_concept=4,
                d_out=32,
                target_norm="kaiming",
                diagnose=True,
                localize=False,
                n_probes=256,
                n_null=16,
                seed=sd,
            )
            prog_k2_list.append(float(prog_etf.core.kappa2))

            # NaiveAvg of B1, B2
            m_na = copy.deepcopy(m_b1)
            with torch.no_grad():
                for i in range(2):
                    wa = m_b1.linears[i].weight.data
                    wb = m_b2.linears[i].weight.data
                    m_na.linears[i].weight.copy_(0.5 * (wa / wa.norm() + wb / wb.norm()))

            rng_f = np.random.default_rng(700 + sd)
            i_p, i_n = np.where(y_tgt_pool > 0.5)[0], np.where(y_tgt_pool < 0.5)[0]
            f_idx = np.concatenate([rng_f.choice(i_p, 16, replace=False), rng_f.choice(i_n, 16, replace=False)])
            xf = torch.tensor(x_tgt_pool[f_idx], dtype=torch.float32, device=DEVICE)
            yf = torch.tensor(y_tgt_pool[f_idx], dtype=torch.float32, device=DEVICE)
            yf_shuf = yf[torch.tensor(rng_f.permutation(32), dtype=torch.long, device=DEVICE)]

            _set_seed(sd + 900)
            m_ref = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False).to(DEVICE)
            with torch.no_grad():
                for lin in m_ref.linears:
                    nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
                    lin.weight.mul_(math.sqrt(2.0 * float(lin.weight.shape[0])) / float(lin.weight.double().norm().item()))

            def _to_1out_k(src_m: smr.SmallMLP, k_copy: int) -> smr.SmallMLP:
                m1 = copy.deepcopy(m_ref)
                if k_copy > 0:
                    k_eff = min(int(k_copy), len(m1.linears) - 1)
                    with torch.no_grad():
                        for i in range(k_eff):
                            m1.linears[i].weight.copy_(src_m.linears[i].weight)
                    nm = smr.match_all_parameter_norms(m1, m_ref, include_biases=False, include_norms=False, inplace=True)
                    nonlocal max_norm_err
                    max_norm_err = max(max_norm_err, float(nm["max_rel_diff"]))
                    assert float(nm["max_rel_diff"]) < 1e-6
                return m1

            def _to_1out_etf_w1(w_core: np.ndarray) -> smr.SmallMLP:
                m1 = copy.deepcopy(m_ref)
                with torch.no_grad():
                    m1.linears[0].weight.copy_(torch.tensor(w_core, dtype=torch.float32, device=DEVICE))
                nm = smr.match_all_parameter_norms(m1, m_ref, include_biases=False, include_norms=False, inplace=True)
                nonlocal max_norm_err
                max_norm_err = max(max_norm_err, float(nm["max_rel_diff"]))
                assert float(nm["max_rel_diff"]) < 1e-6
                return m1

            # Localized k* (fail-closed to Scratch when k* == 0!)
            k_used = min(max(k_st, 0), 3)
            k_used_loc.append(k_used)
            m_loc = _to_1out_k(m_match, k_used)
            m_etf_k1 = _to_1out_etf_w1(prog_etf.core.W_core)

            cand = {
                "ConceptProgram_Localized": m_loc,
                "CompileProgram_ETF_k1": m_etf_k1,
                "ConceptProgram_Matched_k2": _to_1out_k(m_match, 2),
                "MSE_Cont_k2": _to_1out_k(m_mse, 2),
                "Mismatched_1Bit_k2": _to_1out_k(m_mis, 2),
                "Huber_Adapt_k2": _to_1out_k(m_hub, 2),
                "NaiveAvg_k2": _to_1out_k(m_na, 2),
                "Scratch": copy.deepcopy(m_ref),
            }
            for nm_a, mdl in cand.items():
                opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=0.02)
                for _ in range(250):
                    opt.zero_grad()
                    F.binary_cross_entropy_with_logits(mdl(xf).squeeze(-1), yf).backward()
                    opt.step()
                mdl.eval()
                with torch.no_grad():
                    acc = float(((mdl(x_tgt_te).squeeze(-1) > 0.0).float() == y_tgt_te).float().mean().item())
                recs[nm_a].append(acc)

            m_shuf = _to_1out_k(m_match, k_used)
            opt_sh = torch.optim.AdamW(m_shuf.parameters(), lr=4e-3, weight_decay=0.02)
            for _ in range(250):
                opt_sh.zero_grad()
                F.binary_cross_entropy_with_logits(m_shuf(xf).squeeze(-1), yf_shuf).backward()
                opt_sh.step()
            m_shuf.eval()
            with torch.no_grad():
                shuf_accs.append(float(((m_shuf(x_tgt_te).squeeze(-1) > 0.0).float() == y_tgt_te).float().mean().item()))

        tests: Dict[str, Any] = {}
        for p_arm, p_pref in (("ConceptProgram_Localized", "Loc"), ("ConceptProgram_Matched_k2", "Matched_k2")):
            for a in arms:
                if a == p_arm:
                    continue
                if p_arm == "ConceptProgram_Matched_k2" and a == "ConceptProgram_Localized":
                    continue
                tests[f"{p_pref}_vs_{a}"] = common.paired_wilcoxon_stats(recs[p_arm], recs[a], direction=0)
        tests["ETF_k1_vs_NaiveAvg_k2"] = common.paired_wilcoxon_stats(recs["CompileProgram_ETF_k1"], recs["NaiveAvg_k2"], direction=0)
        tests["ETF_k1_vs_Scratch"] = common.paired_wilcoxon_stats(recs["CompileProgram_ETF_k1"], recs["Scratch"], direction=0)

        fw_rej_rate = float(fw_rej / N_SEEDS)
        mem_rej_rate = float(mem_rej / N_SEEDS)
        shuf_mean = float(np.mean(shuf_accs))

        all_reg_out[reg_name] = {
            "noise_geometry": noise_geom,
            "matched_quotient": matched_mode,
            "mismatched_1bit_mode": mis_1bit_mode,
            "mismatched_1bit_positive_frac": mis_stats[reg_name]["positive_frac"],
            "compile_program_etf_kappa2_mean": float(np.mean(prog_k2_list)),
            "summaries": {a: common.summarize_array(recs[a]) for a in arms},
            "tests_two_sided": tests,
            "probe_cka_k_star_same": k_same,
            "k_used_localized": k_used_loc,
            "probe_cka_k_star_footwear": k_fw,
            "probe_cka_k_star_mem": k_mem,
            "footwear_reject_rate": fw_rej_rate,
            "mem_reject_rate": mem_rej_rate,
            "dwh_matched_summary": common.summarize_array(dwh_match),
            "dwh_mse_summary": common.summarize_array(dwh_mse),
            "dwh_mismatched_1bit_summary": common.summarize_array(dwh_mis),
            "shuffled_control_summary": common.summarize_array(shuf_accs),
            "raw_accs": recs,
        }
        print(
            f"  [{reg_name}] q={matched_mode} mis={mis_1bit_mode}({mis_stats[reg_name]['positive_frac']:.2f}) "
            f"k*_same={k_same} fw={fw_rej_rate:.0%} mem={mem_rej_rate:.0%} shuf={shuf_mean:.4f} "
            f"DWH(m={np.mean(dwh_match):.2f},mse={np.mean(dwh_mse):.2f},mis={np.mean(dwh_mis):.2f}) | "
            + " | ".join(f"{a[:10]}={np.mean(recs[a]):.4f}" for a in arms)
        )

    # Strict Holm-Bonferroni across all U4a paired Wilcoxon tests
    p_map_u4a = {
        f"{rn}.{tn}": rec["p_paired"]
        for rn, rdata in all_reg_out.items()
        for tn, rec in rdata["tests_two_sided"].items()
    }
    adj_u4a = common.holm_bonferroni(p_map_u4a)
    for rn, rdata in all_reg_out.items():
        for tn, rec in rdata["tests_two_sided"].items():
            rec["p_holm"] = adj_u4a[f"{rn}.{tn}"]

    reg_ok = {}
    reg_ok_fixed_k2 = {}
    kills: List[str] = []
    for reg_name in ("FMNIST_R2H_Mult", "FMNIST_AddShift_Pos"):
        t = all_reg_out[reg_name]["tests_two_sided"]
        sh_m = float(all_reg_out[reg_name]["shuffled_control_summary"]["mean"])
        fw_r = float(all_reg_out[reg_name]["footwear_reject_rate"])
        mm_r = float(all_reg_out[reg_name]["mem_reject_rate"])
        mis_key_loc = "Loc_vs_MSE_Cont_k2" if reg_name == "FMNIST_R2H_Mult" else "Loc_vs_Mismatched_1Bit_k2"
        mis_key_k2 = "Matched_k2_vs_MSE_Cont_k2" if reg_name == "FMNIST_R2H_Mult" else "Matched_k2_vs_Mismatched_1Bit_k2"
        ok_loc = (
            t["Loc_vs_Scratch"]["diff_mean"] >= 0.02
            and t["Loc_vs_Scratch"]["p_paired"] < 0.05
            and t[mis_key_loc]["diff_mean"] >= 0.025
            and t[mis_key_loc]["p_paired"] < 0.01
            and t["Loc_vs_NaiveAvg_k2"]["diff_mean"] > 0.0
            and t["Loc_vs_NaiveAvg_k2"]["p_paired"] < 0.05
            and fw_r >= 0.90
            and mm_r >= 0.90
            and abs(sh_m - 0.5) < 0.03
        )
        ok_k2 = (
            t["Matched_k2_vs_Scratch"]["diff_mean"] >= 0.02
            and t["Matched_k2_vs_Scratch"]["p_paired"] < 0.05
            and t[mis_key_k2]["diff_mean"] >= 0.025
            and t[mis_key_k2]["p_paired"] < 0.01
            and t["Matched_k2_vs_NaiveAvg_k2"]["diff_mean"] > 0.0
            and t["Matched_k2_vs_NaiveAvg_k2"]["p_paired"] < 0.05
            and fw_r >= 0.90
            and mm_r >= 0.90
            and abs(sh_m - 0.5) < 0.03
        )
        reg_ok[reg_name] = bool(ok_loc)
        reg_ok_fixed_k2[reg_name] = bool(ok_k2)
        if t["Loc_vs_Scratch"]["diff_mean"] <= 0.0 or t["Loc_vs_Scratch"]["p_paired"] >= 0.05:
            kills.append(f"U4a:{reg_name}_Loc_vs_Scratch_not_sig")
        if t[mis_key_loc]["diff_mean"] <= 0.0 or t[mis_key_loc]["p_paired"] >= 0.05:
            kills.append(f"U4a:{reg_name}_Loc_vs_Mismatched_not_sig")

    verdict = "REFUTED" if kills else ("CORROBORATED" if all(reg_ok.values()) else "PARTIAL")
    print(f"  [U4a] Verdict={verdict} | reg_ok_loc={reg_ok} | reg_ok_k2={reg_ok_fixed_k2} | kills={kills} | max_norm_err={max_norm_err:.2e} ({time.time() - t0:.1f}s)")
    return {
        "verdict": verdict,
        "kill_triggered": len(kills) > 0,
        "kill_reasons": kills,
        "elapsed_sec": float(time.time() - t0),
        "max_norm_rel_err": float(max_norm_err),
        "pca_isolation": {k: p32[k] for k in ("explained_variance_ratio", "pca_fit_classes", "pca_fit_n_images", "pca_target_images_in_fit", "pca_footwear_images_in_fit")},
        "selector_map": {"multiplicative": q_mult_info, "additive_shift_mult": q_add_info},
        "mismatched_1bit_stats": mis_stats,
        "holm_bonferroni_u4a": {
            "n_tests_total": len(adj_u4a),
            "n_p_holm_lt_0.05": sum(1 for v in adj_u4a.values() if v is not None and v < 0.05),
            "n_p_holm_lt_0.01": sum(1 for v in adj_u4a.values() if v is not None and v < 0.01),
            "adjusted_p_values": adj_u4a,
        },
        "regimes": all_reg_out,
        "checks": reg_ok,
        "checks_fixed_k2": reg_ok_fixed_k2,
    }


# =============================================================================
# U4b: Real Tiny-Shakespeare LoRA r=16 End-to-End Programming
# =============================================================================

def _eval_ppl(m: nn.Module, ids_ev: torch.Tensor, v_sz: int, n_span: int = 8192) -> float:
    m.eval()
    span = min(int(n_span), int(ids_ev.shape[0]) - 17)
    span = (span // 16) * 16
    with torch.no_grad():
        st = torch.arange(0, span, 16, device=DEVICE)
        idx = st.unsqueeze(1) + torch.arange(16, device=DEVICE).unsqueeze(0)
        loss = F.cross_entropy(m(ids_ev[idx]).reshape(-1, v_sz), ids_ev[idx + 1].reshape(-1))
    return float(math.exp(min(float(loss.item()), 20.0)))


def _fit_lora(bb: nn.Module, ids_src: torch.Tensor, v_sz: int, sd: int, steps: int = 500, random_labels: bool = False) -> smr.SmallCharGPT:
    _set_seed(sd)
    m = copy.deepcopy(bb).to(DEVICE)
    smr.attach_lora_to_model(
        m, rank=16, alpha=32.0,
        target_names=("q_proj", "k_proj", "v_proj", "o_proj", "ff1", "ff2"),
        freeze_base=True,
    )
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad],
        lr=3e-3, weight_decay=0.02, fused=(DEVICE.type == "cuda"),
    )
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(sd + 404)
    n_len = int(ids_src.shape[0])
    for _ in range(steps):
        st = torch.randint(0, n_len - 17, (32,), generator=gen, device=DEVICE)
        idx = st.unsqueeze(1) + torch.arange(16, device=DEVICE).unsqueeze(0)
        xb = ids_src[idx]
        if random_labels:
            yb = torch.randint(0, v_sz, xb.shape, generator=gen, device=DEVICE)
        else:
            yb = ids_src[idx + 1]
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(xb).reshape(-1, v_sz), yb.reshape(-1)).backward()
        opt.step()
    m.eval()
    return m


def _make_spectral_surrogate(bb: nn.Module, ref_lora: nn.Module, seed: int) -> smr.SmallCharGPT:
    m_sur = copy.deepcopy(bb).to(DEVICE)
    smr.attach_lora_to_model(
        m_sur, rank=16, alpha=32.0,
        target_names=("q_proj", "k_proj", "v_proj", "o_proj", "ff1", "ff2"),
        freeze_base=True,
    )
    rng_s = np.random.default_rng(seed)
    lora_mods = [mm for mm in m_sur.modules() if isinstance(mm, smr.LoRALinear)]
    for mod, pa in zip(lora_mods, smr.extract_lora_pairs(ref_lora)):
        dw = np.asarray(pa["DeltaW"], dtype=np.float64)
        _, sv, _ = np.linalg.svd(dw, full_matrices=False)
        u_r, _ = np.linalg.qr(rng_s.standard_normal((dw.shape[0], 16)))
        v_r, _ = np.linalg.qr(rng_s.standard_normal((dw.shape[1], 16)))
        sq = np.sqrt(np.maximum(sv[:16] / float(mod.scaling), 0.0))
        with torch.no_grad():
            mod.lora_B.copy_(torch.tensor(u_r * sq[None, :], dtype=mod.lora_B.dtype, device=DEVICE))
            mod.lora_A.copy_(torch.tensor(sq[:, None] * v_r.T, dtype=mod.lora_A.dtype, device=DEVICE))
    m_sur.eval()
    return m_sur


def _run_u4b(sh: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n[U4b] Real Tiny-Shakespeare LoRA r=16 End-to-End Programming (Disjoint val_tune/val_eval, N={N_SEEDS})...")
    tr_ids = torch.tensor(sh["train_ids"], dtype=torch.long, device=DEVICE)
    va_ids = torch.tensor(sh["val_ids"], dtype=torch.long, device=DEVICE)
    half_va = int(va_ids.shape[0]) // 2
    assert half_va >= 8220, f"Validation split too short for disjoint val_tune/val_eval: {half_va}"
    va_tune_ids = va_ids[:half_va]
    va_eval_ids = va_ids[half_va:]
    v_sz = int(sh["vocab_size"])
    third = int(tr_ids.shape[0]) // 3

    LAM_GRID: Tuple[float, ...] = (0.3, 0.5, 0.7, 1.0)
    SCALE_GRID: Tuple[float, ...] = (0.5, 0.7, 0.85, 1.0)

    gl_errs64: List[float] = []
    raw_ratio_breaks: List[float] = []
    z_base_healthy: List[float] = []
    z_base_surr: List[float] = []
    c_same_list: List[float] = []
    c_orth_list: List[float] = []
    c_mem_list: List[float] = []

    ppl_same_merge: List[float] = []
    chosen_lam_list: List[float] = []
    chosen_scale_list: List[float] = []
    tune_curves_ta: List[Dict[str, float]] = []
    tune_curves_tsv: List[Dict[str, float]] = []

    model_keys = (
        "Base",
        "LA1",
        "LB1",
        "NaiveAvg",
        "TaskArith_untuned_1.0",
        "TaskArith_tuned",
        "TSV_ETF_Polar_fixed_0.7",
        "TSV_ETF_Polar_tuned",
    )
    ppl_res: Dict[str, Dict[str, List[float]]] = {
        k: {"A": [], "B": [], "mean": [], "worst": []}
        for k in model_keys
    }

    for sd in range(N_SEEDS):
        ts = time.time()
        _set_seed(42 + sd * 100)
        bb = smr.SmallCharGPT(
            vocab_size=v_sz, d_model=64, n_heads=4, n_layers=2, d_ff=128,
            max_seq_len=32, activation="relu", bias=False, norm_affine=False,
        ).to(DEVICE)
        opt_b = torch.optim.AdamW(bb.parameters(), lr=4e-3, weight_decay=0.02, fused=(DEVICE.type == "cuda"))
        gen_b = torch.Generator(device=DEVICE)
        gen_b.manual_seed(900 + sd)
        for _ in range(500):
            st = torch.randint(0, third - 33, (64,), generator=gen_b, device=DEVICE)
            idx = st.unsqueeze(1) + torch.arange(32, device=DEVICE).unsqueeze(0)
            opt_b.zero_grad(set_to_none=True)
            F.cross_entropy(bb(tr_ids[idx]).reshape(-1, v_sz), tr_ids[idx + 1].reshape(-1)).backward()
            opt_b.step()
        bb.eval()

        rng_p = np.random.default_rng(77 + sd * 31)
        perm_a = torch.tensor(rng_p.permutation(v_sz), dtype=torch.long, device=DEVICE)
        perm_b = torch.tensor(rng_p.permutation(v_sz), dtype=torch.long, device=DEVICE)
        tr_a1 = perm_a[tr_ids[third : 2 * third]]
        tr_a2 = perm_a[tr_ids[2 * third :]]
        tr_b1 = perm_b[tr_ids[third : 2 * third]]
        va_tune_a = perm_a[va_tune_ids]
        va_tune_b = perm_b[va_tune_ids]
        va_eval_a = perm_a[va_eval_ids]
        va_eval_b = perm_b[va_eval_ids]

        la1 = _fit_lora(bb, tr_a1, v_sz, sd=sd * 10 + 1, steps=500)
        la2 = _fit_lora(bb, tr_a2, v_sz, sd=sd * 10 + 2, steps=500)
        lb1 = _fit_lora(bb, tr_b1, v_sz, sd=sd * 10 + 3, steps=500)
        lmem = _fit_lora(bb, tr_ids[third : third + 4096], v_sz, sd=sd * 10 + 4, steps=500, random_labels=True)
        lsur = _make_spectral_surrogate(bb, la1, seed=123 + sd)

        # 1. Float64 GL(16) invariance check vs raw factor ratio break
        la_f64 = copy.deepcopy(la1).double()
        la_g64 = copy.deepcopy(la1).double()
        ratio_max = 1.0
        for mod in la_g64.modules():
            if isinstance(mod, smr.LoRALinear):
                bn, an, _ = smr.apply_lora_gl_gauge(
                    mod.lora_B.detach().double(), mod.lora_A.detach().double(),
                    seed=9 + sd, cond_scale=1e3,
                )
                r_raw = float(np.linalg.norm(bn) / max(np.linalg.norm(an), 1e-30))
                ratio_max = max(ratio_max, r_raw, 1.0 / max(r_raw, 1e-30))
                with torch.no_grad():
                    mod.lora_B.data = torch.tensor(bn, dtype=torch.float64, device=DEVICE)
                    mod.lora_A.data = torch.tensor(an, dtype=torch.float64, device=DEVICE)
        d64_a = smr.diagnose_lora_model(la_f64)
        d64_g = smr.diagnose_lora_model(la_g64)
        gl_err = max(abs(float(d64_a[k]) - float(d64_g[k])) for k in ("kappa2_mean", "Z_base_mean", "norm_ratio_mean") if d64_a[k] is not None)
        gl_errs64.append(gl_err)
        raw_ratio_breaks.append(ratio_max)

        # 2. |Z_base| Spectral Surrogate Gate
        z_h = abs(float(smr.diagnose_lora_model(la1)["Z_base_mean"]))
        z_s = abs(float(smr.diagnose_lora_model(lsur)["Z_base_mean"]))
        z_base_healthy.append(z_h)
        z_base_surr.append(z_s)

        # 3. C_LoRA_subspace routing
        c_same = float(smr.compute_lora_concept_overlap(la1, la2)["C_LoRA_subspace_mean"])
        c_orth = float(smr.compute_lora_concept_overlap(la1, lb1)["C_LoRA_subspace_mean"])
        c_mem = float(smr.compute_lora_concept_overlap(la1, lmem)["C_LoRA_subspace_mean"])
        c_same_list.append(c_same)
        c_orth_list.append(c_orth)
        c_mem_list.append(c_mem)

        # Same-concept routed merge (LA1 + LA2) on held-out val_eval
        m_same = copy.deepcopy(bb).to(DEVICE)
        with torch.no_grad():
            for p1, p2 in zip(smr.extract_lora_pairs(la1), smr.extract_lora_pairs(la2)):
                dw = 0.5 * (
                    torch.tensor(p1["DeltaW"], dtype=torch.float32, device=DEVICE)
                    + torch.tensor(p2["DeltaW"], dtype=torch.float32, device=DEVICE)
                )
                dict(m_same.named_modules())[p1["name"]].weight.add_(dw)
        ppl_same_merge.append(_eval_ppl(m_same, va_eval_a, v_sz))

        # 4. Disjoint val_tune hyperparameter sweep for TaskArith(lambda) and TSV_ETF_Polar(scale)
        pairs_a = smr.extract_lora_pairs(la1)
        pairs_b = smr.extract_lora_pairs(lb1)

        def _build_ta(lam: float) -> nn.Module:
            mt = copy.deepcopy(bb).to(DEVICE)
            with torch.no_grad():
                for pa, pb in zip(pairs_a, pairs_b):
                    a = torch.tensor(pa["DeltaW"], dtype=torch.float32, device=DEVICE)
                    b = torch.tensor(pb["DeltaW"], dtype=torch.float32, device=DEVICE)
                    dict(mt.named_modules())[pa["name"]].weight.add_(float(lam) * (a + b))
            return mt

        tc_ta: Dict[str, float] = {}
        best_lam, best_ta_tune = 1.0, float("inf")
        ta_models: Dict[float, nn.Module] = {}
        for lam in LAM_GRID:
            mt = _build_ta(lam)
            ta_models[lam] = mt
            pm = 0.5 * (_eval_ppl(mt, va_tune_a, v_sz) + _eval_ppl(mt, va_tune_b, v_sz))
            tc_ta[f"{lam:.2f}"] = pm
            if pm < best_ta_tune:
                best_ta_tune = pm
                best_lam = lam
        chosen_lam_list.append(float(best_lam))
        tune_curves_ta.append(tc_ta)

        tc_tsv: Dict[str, float] = {}
        best_s, best_tsv_tune = 0.7, float("inf")
        tsv_models: Dict[float, nn.Module] = {}
        for sc in SCALE_GRID:
            ms = smr.compose_lora_tsv_polar(bb, [la1, lb1], scale=sc, rank_per_adapter=16).to(DEVICE)
            tsv_models[sc] = ms
            pm = 0.5 * (_eval_ppl(ms, va_tune_a, v_sz) + _eval_ppl(ms, va_tune_b, v_sz))
            tc_tsv[f"{sc:.2f}"] = pm
            if pm < best_tsv_tune:
                best_tsv_tune = pm
                best_s = sc
        chosen_scale_list.append(float(best_s))
        tune_curves_tsv.append(tc_tsv)

        # Evaluate ALL candidates strictly on held-out val_eval
        m_avg = ta_models[0.5]
        eval_list = [
            ("Base", bb),
            ("LA1", la1),
            ("LB1", lb1),
            ("NaiveAvg", m_avg),
            ("TaskArith_untuned_1.0", ta_models[1.0]),
            ("TaskArith_tuned", ta_models[best_lam]),
            ("TSV_ETF_Polar_fixed_0.7", tsv_models[0.7]),
            ("TSV_ETF_Polar_tuned", tsv_models[best_s]),
        ]
        for nm_m, md in eval_list:
            pa_v = _eval_ppl(md, va_eval_a, v_sz)
            pb_v = _eval_ppl(md, va_eval_b, v_sz)
            ppl_res[nm_m]["A"].append(pa_v)
            ppl_res[nm_m]["B"].append(pb_v)
            ppl_res[nm_m]["mean"].append(0.5 * (pa_v + pb_v))
            ppl_res[nm_m]["worst"].append(max(pa_v, pb_v))

        print(
            f"  [U4b] sd={sd} lam*={best_lam:.2f} s*={best_s:.2f} | "
            f"val_eval mean: TSV*={ppl_res['TSV_ETF_Polar_tuned']['mean'][-1]:.2f} "
            f"TSV.7={ppl_res['TSV_ETF_Polar_fixed_0.7']['mean'][-1]:.2f} "
            f"Avg={ppl_res['NaiveAvg']['mean'][-1]:.2f} "
            f"TA*={ppl_res['TaskArith_tuned']['mean'][-1]:.2f} "
            f"TA1={ppl_res['TaskArith_untuned_1.0']['mean'][-1]:.2f} ({time.time() - ts:.1f}s)"
        )

    au_zbase = common.auroc_stats(z_base_healthy, z_base_surr, expected_direction=+1)
    au_c_orth = common.auroc_stats(c_same_list, c_orth_list, expected_direction=+1)
    au_c_mem = common.auroc_stats(c_same_list, c_mem_list, expected_direction=+1)

    ppl_tests = {
        "TSV_tuned_vs_NaiveAvg_mean": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_tuned"]["mean"], ppl_res["NaiveAvg"]["mean"], direction=0),
        "TSV_tuned_vs_NaiveAvg_worst": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_tuned"]["worst"], ppl_res["NaiveAvg"]["worst"], direction=0),
        "TSV_tuned_vs_TA_tuned_mean": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_tuned"]["mean"], ppl_res["TaskArith_tuned"]["mean"], direction=0),
        "TSV_tuned_vs_TA_tuned_worst": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_tuned"]["worst"], ppl_res["TaskArith_tuned"]["worst"], direction=0),
        "TSV_tuned_vs_TA_untuned_mean": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_tuned"]["mean"], ppl_res["TaskArith_untuned_1.0"]["mean"], direction=0),
        "TSV_fixed_vs_NaiveAvg_mean": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_fixed_0.7"]["mean"], ppl_res["NaiveAvg"]["mean"], direction=0),
        "TSV_fixed_vs_NaiveAvg_worst": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_fixed_0.7"]["worst"], ppl_res["NaiveAvg"]["worst"], direction=0),
        "TSV_fixed_vs_TA_untuned_mean": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_fixed_0.7"]["mean"], ppl_res["TaskArith_untuned_1.0"]["mean"], direction=0),
        "TSV_fixed_vs_TA_untuned_worst": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_fixed_0.7"]["worst"], ppl_res["TaskArith_untuned_1.0"]["worst"], direction=0),
        "TSV_fixed_vs_TA_tuned_mean": common.paired_wilcoxon_stats(ppl_res["TSV_ETF_Polar_fixed_0.7"]["mean"], ppl_res["TaskArith_tuned"]["mean"], direction=0),
    }
    p_map_u4b = {k: v["p_paired"] for k, v in ppl_tests.items()}
    adj_u4b = common.holm_bonferroni(p_map_u4b)
    for k, v in ppl_tests.items():
        v["p_holm"] = adj_u4b[k]

    max_gl = float(max(gl_errs64))
    min_raw_break = float(min(raw_ratio_breaks))
    c_gl = max_gl <= 1e-12
    c_zbase = float(au_zbase["auroc_signed"]) >= 0.95
    c_route = float(au_c_orth["auroc_signed"]) >= 0.95 and float(au_c_mem["auroc_signed"]) >= 0.95
    c_tsv_tuned = (
        ppl_tests["TSV_tuned_vs_NaiveAvg_mean"]["diff_mean"] < 0.0 and ppl_tests["TSV_tuned_vs_NaiveAvg_mean"]["p_paired"] < 0.01
        and ppl_tests["TSV_tuned_vs_NaiveAvg_worst"]["diff_mean"] < 0.0 and ppl_tests["TSV_tuned_vs_NaiveAvg_worst"]["p_paired"] < 0.01
        and ppl_tests["TSV_tuned_vs_TA_tuned_mean"]["diff_mean"] < 0.0 and ppl_tests["TSV_tuned_vs_TA_tuned_mean"]["p_paired"] < 0.01
        and ppl_tests["TSV_tuned_vs_TA_tuned_worst"]["diff_mean"] < 0.0 and ppl_tests["TSV_tuned_vs_TA_tuned_worst"]["p_paired"] < 0.01
    )

    kills: List[str] = []
    if float(au_zbase["auroc_signed"]) < 0.85:
        kills.append("U4b:Z_base_auroc_lt_0.85")
    if float(au_c_orth["auroc_signed"]) < 0.85 or float(au_c_mem["auroc_signed"]) < 0.85:
        kills.append("U4b:C_LoRA_auroc_lt_0.85")
    if ppl_tests["TSV_tuned_vs_TA_tuned_mean"]["diff_mean"] >= 0.0 or ppl_tests["TSV_tuned_vs_TA_tuned_mean"]["p_paired"] >= 0.05:
        kills.append("U4b:TSV_tuned_vs_TA_tuned_mean_not_sig")

    verdict = "REFUTED" if kills else ("CORROBORATED" if all((c_gl, c_zbase, c_route, c_tsv_tuned)) else "PARTIAL")
    print(
        f"  [U4b] Verdict={verdict} | max_GL={max_gl:.2e} |Z_base|={au_zbase['auroc_signed']:.4f} "
        f"C_orth={au_c_orth['auroc_signed']:.4f} C_mem={au_c_mem['auroc_signed']:.4f} | "
        f"TSV*={np.mean(ppl_res['TSV_ETF_Polar_tuned']['mean']):.2f} Avg={np.mean(ppl_res['NaiveAvg']['mean']):.2f} "
        f"TA*={np.mean(ppl_res['TaskArith_tuned']['mean']):.2f} TA1={np.mean(ppl_res['TaskArith_untuned_1.0']['mean']):.2f} ({time.time() - t0:.1f}s)"
    )
    return {
        "verdict": verdict,
        "kill_triggered": len(kills) > 0,
        "kill_reasons": kills,
        "elapsed_sec": float(time.time() - t0),
        "val_split_protocol": {
            "total_val_tokens": int(va_ids.shape[0]),
            "val_tune_range": [0, half_va],
            "val_eval_range": [half_va, int(va_ids.shape[0])],
            "disjoint_verified": True,
            "task_arith_lambda_grid": list(LAM_GRID),
            "tsv_polar_scale_grid": list(SCALE_GRID),
            "eval_span_tokens": 8192,
            "chosen_task_arith_lambda_per_seed": chosen_lam_list,
            "chosen_tsv_polar_scale_per_seed": chosen_scale_list,
            "val_tune_curves_task_arith": tune_curves_ta,
            "val_tune_curves_tsv_polar": tune_curves_tsv,
        },
        "gl16_float64_max_err": max_gl,
        "raw_factor_ratio_min_break": min_raw_break,
        "z_base_healthy_summary": common.summarize_array(z_base_healthy),
        "z_base_surrogate_summary": common.summarize_array(z_base_surr),
        "z_base_auroc_signed": au_zbase,
        "c_lora_same_summary": common.summarize_array(c_same_list),
        "c_lora_orth_summary": common.summarize_array(c_orth_list),
        "c_lora_mem_summary": common.summarize_array(c_mem_list),
        "c_lora_same_vs_orth_auroc_signed": au_c_orth,
        "c_lora_same_vs_mem_auroc_signed": au_c_mem,
        "same_concept_merge_ppl_a": common.summarize_array(ppl_same_merge),
        "ppl_summaries": {
            k: {m: common.summarize_array(v[m]) for m in ("A", "B", "mean", "worst")}
            for k, v in ppl_res.items()
        },
        "ppl_tests_two_sided": ppl_tests,
        "holm_bonferroni_u4b": {
            "n_tests_total": len(adj_u4b),
            "n_p_holm_lt_0.05": sum(1 for v in adj_u4b.values() if v is not None and v < 0.05),
            "n_p_holm_lt_0.01": sum(1 for v in adj_u4b.values() if v is not None and v < 0.01),
            "adjusted_p_values": adj_u4b,
        },
        "ppl_raw": ppl_res,
        "checks": {
            "gl16_float64_le_1e-12": bool(c_gl),
            "z_base_surrogate_ge_0.95": bool(c_zbase),
            "c_lora_routing_ge_0.95": bool(c_route),
            "tsv_tuned_beats_avg_and_ta_tuned": bool(c_tsv_tuned),
        },
    }


def main() -> None:
    t_all = time.time()
    print(f"=== Experiment U4: End-to-End Real-Data Concept Programming on {DEVICE} | smr v{smr.__version__} ===")
    fm = ds_v2.load_fashion_mnist(normalize=True)
    sh = ds_v2.load_tiny_shakespeare(train_frac=0.90)

    u4a = _run_u4a(fm)
    u4b = _run_u4b(sh)

    if u4a["kill_triggered"] or u4b["kill_triggered"]:
        verdict = "REFUTED"
    elif u4a["verdict"] == "CORROBORATED" and u4b["verdict"] == "CORROBORATED":
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"\n[U4 Combined] Verdict={verdict} (U4a={u4a['verdict']}, U4b={u4b['verdict']}) | elapsed={time.time() - t_all:.1f}s")
    payload = {
        "criterion": "U4",
        "title": "End-to-End Real-Data Concept-Level Weight-Space Programming (Fashion-MNIST Disjoint + Tiny-Shakespeare LoRA r=16)",
        "verdict": verdict,
        "kill_triggered": bool(u4a["kill_triggered"] or u4b["kill_triggered"]),
        "kill_reasons": list(u4a["kill_reasons"]) + list(u4b["kill_reasons"]),
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "small_matrix_rmt_version": smr.__version__,
        "elapsed_sec": float(time.time() - t_all),
        "U4a_fmnist_concept_program": u4a,
        "U4b_shakespeare_lora_r16": u4b,
    }
    common.save_json_strict(str(OUT_PATH), payload)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
