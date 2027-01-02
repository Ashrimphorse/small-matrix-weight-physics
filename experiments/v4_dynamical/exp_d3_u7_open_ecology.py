"""D3 (N=5, RTX 4080): Theorem U7 (Open Multi-Gen Ecology Stopping, Order-Sensitivity & Triple-Gate).

Lightweight prototype verification suite for small-matrix-weight-physics v1.1.0.
Outputs results/v4_dynamical/exp_d3_u7_open_ecology.json (strict allow_nan=False).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results" / "v4_dynamical"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import small_matrix_rmt as smr  # noqa: E402
from small_matrix_rmt import runtime as rt  # noqa: E402

SEEDS: List[int] = [0, 1, 2, 3, 4]


def _get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for D3 verification.")
    return torch.device("cuda")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float encountered in JSON payload: {v!r}")
        return v
    return obj


def _summarize(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _safe_stat_dict(d: Dict[str, float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        fv = float(v)
        if math.isfinite(fv):
            out[k] = fv
        else:
            out[k] = None
            out[f"{k}_is_inf"] = True
            out[f"{k}_sign"] = 1 if fv > 0 else -1
    return out


def _compare_paired(a: Sequence[float], b: Sequence[float], direction: str = "gt") -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    wins = int(np.sum(xa > xb)) if direction == "gt" else int(np.sum(xa < xb))
    return {
        "n": int(xa.size),
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "diff_mean": float(np.mean(diff)),
        "diff_std": float(np.std(diff, ddof=1)) if xa.size > 1 else 0.0,
        "wins_a_over_b": f"{wins}/{int(xa.size)}",
        "wins_count": wins,
        "direction": direction,
        "paired_t_test": _safe_stat_dict(rt.student_t_test(xa, xb, paired=True)),
        "mann_whitney_u": _safe_stat_dict(rt.mann_whitney_u(xa, xb)),
    }


def _empirical_sensitivity(func_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, sigma: float = 0.05, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    fx = func_fn(x)
    if fx.ndim == 1:
        fx = fx[:, None]
    fc = fx - fx.mean(axis=0, keepdims=True)
    var_tot = float(np.mean(np.sum(fc * fc, axis=1)))
    if var_tot <= 1e-30:
        return 0.0
    eps = rng.standard_normal(x.shape)
    fx_p = func_fn(x + sigma * eps)
    if fx_p.ndim == 1:
        fx_p = fx_p[:, None]
    diff_sq = float(np.mean(np.sum((fx_p - fx) ** 2, axis=1)))
    return diff_sq / (sigma * sigma * var_tot)


def run_d3_all(device: torch.device) -> Dict[str, Any]:
    d_in = 32
    n_tr, n_va = 6000, 4096
    rho_ou = 0.95
    borell_lb = float(math.acos(rho_ou) / math.pi)

    gen_r_new: List[List[int]] = [[] for _ in range(4)]
    gen_z_max: List[List[float]] = [[] for _ in range(4)]
    gen_top_ev: List[List[float]] = [[] for _ in range(4)]
    gen_null_mu: List[List[float]] = [[] for _ in range(4)]
    gen_lam_free: List[List[float]] = [[] for _ in range(4)]
    gen_disc: List[List[float]] = [[] for _ in range(4)]
    gen_ov: List[List[float]] = [[] for _ in range(4)]
    gen_ortho: List[List[float]] = [[] for _ in range(4)]
    gen_rank_agree: List[List[bool]] = [[] for _ in range(4)]

    dwh_g0, dwh_g1, dwh_g2 = [], [], []
    flip_g0, flip_g1, flip_g2 = [], [], []

    tg_records: Dict[str, List[Dict[str, Any]]] = {
        "Core_A_Robust": [],
        "Core_B_Conflicting": [],
        "Core_C_BrittleHF": [],
    }

    for seed in SEEDS:
        rng = np.random.default_rng(4000 + seed)
        u_all = smr.sample_orthonormal_basis(8, d_in, seed=4010 + seed)
        u_g0, u_g1, u_g2 = u_all[0:4], u_all[4:6], u_all[6:8]
        x_tr = rng.standard_normal((n_tr, d_in))
        x_va = rng.standard_normal((n_va, d_in))
        z0, z1, z2 = x_tr @ u_g0.T, x_tr @ u_g1.T, x_tr @ u_g2.T

        y_g0 = (z0 > 0.0).astype(np.float32)
        y_g1 = ((z1[:, 0] * z1[:, 1] + 0.5 * z0[:, 0] * z1[:, 0]) > 0.0).astype(np.float32)[:, None]
        y_g2 = ((np.abs(z2[:, 0]) + np.abs(z2[:, 1]) - 1.6 + 0.4 * z2[:, 0] * z2[:, 1] * z0[:, 1]) > 0.0).astype(np.float32)[:, None]

        u_accum = np.zeros((0, d_in), dtype=np.float64)
        xt = torch.tensor(x_tr, dtype=torch.float32, device=device)

        # (a) Open Multi-Gen Ecology: Gen-0 -> Gen-3 natural stopping
        for gen in range(4):
            r_acc = u_accum.shape[0]
            if r_acc == 0:
                c_perp = np.eye(d_in, dtype=np.float64)
                etf_block = None
            else:
                _, _, vt_a = np.linalg.svd(u_accum, full_matrices=True)
                c_perp = vt_a[r_acc:].copy()
                # Directly use v1.1.0 CenteredETFBlock for frozen accumulated core
                etf_block = smr.CenteredETFBlock(
                    u_accum,
                    d_core=max(16, 2 * r_acc),
                    d_perp=0,
                    center_relu=True,
                    norm_mode="none",
                    freeze_etf=True,
                    use_etf_bias=False,
                    target_norm="kaiming",
                    seed=seed * 10 + gen,
                ).to(device)

            d_rem = int(c_perp.shape[0])
            c_perp_t = torch.tensor(c_perp, dtype=torch.float32, device=device)
            w_perp_list: List[np.ndarray] = []

            for m in range(4):
                torch.manual_seed(4100 + seed * 100 + gen * 20 + m)
                v_n = smr.sample_orthonormal_basis(3, d_in, seed=4200 + seed * 100 + gen * 20 + m, exclude_basis=u_all)
                zn = x_tr @ v_n.T
                y_nuis = ((zn[:, 0] * zn[:, 1] + 0.5 * zn[:, 2]) > 0.0).astype(np.float32)[:, None]
                if gen == 0:
                    ym = np.hstack([y_g0, y_nuis])
                elif gen == 1:
                    ym = np.hstack([y_g0, y_g1, y_nuis])
                else:
                    ym = np.hstack([y_g0, y_g1, y_g2, y_nuis])
                yt = torch.tensor(ym, dtype=torch.float32, device=device)
                d_core_dim = 0 if etf_block is None else int(etf_block.d_core)
                w_p = nn.Linear(d_rem, 24, bias=True).to(device)
                head = nn.Sequential(nn.Linear(d_core_dim + 24, 48), nn.ReLU(), nn.Linear(48, ym.shape[1])).to(device)
                opt = torch.optim.AdamW(list(w_p.parameters()) + list(head.parameters()), lr=4e-3, weight_decay=2e-2)
                g_dl = torch.Generator(device=device)
                g_dl.manual_seed(4400 + seed * 100 + gen * 20 + m)
                for _ in range(450):
                    idx = torch.randint(0, n_tr, (256,), generator=g_dl, device=device)
                    xb = xt[idx]
                    hp = F.relu(w_p(F.linear(xb, c_perp_t)))
                    if etf_block is not None:
                        feat = torch.cat([etf_block.forward_core_pre(xb), hp], dim=-1)
                    else:
                        feat = hp
                    loss = F.binary_cross_entropy_with_logits(head(feat), yt[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                w_perp_list.append(w_p.weight.detach().double().cpu().numpy())

            # Use v1.1.0 r_list="gd_sv15" (GD + sv15 cross-check!)
            pm = smr.grassmann_proj_mean(
                w_perp_list,
                r_list="gd_sv15",
                use_deflated_null=True,
                n_null=32,
                z_stop=3.0,
                seed=4300 + seed * 10 + gen,
                canonical_balance=False,
            )
            r_new = int(pm["r_hat"])
            u_new_full = (pm["U0_hat"] @ c_perp) if r_new > 0 else np.zeros((0, d_in), dtype=np.float64)
            if gen == 0 and r_new > 0:
                ov = float(smr.subspace_overlap(u_new_full, u_g0))
            elif gen == 1 and r_new > 0:
                ov = float(smr.subspace_overlap(u_new_full, u_g1))
            elif gen == 2 and r_new > 0:
                ov = float(smr.subspace_overlap(u_new_full, u_g2))
            else:
                ov = 0.0
            ortho = float(np.linalg.norm(u_new_full @ u_accum.T, "fro")) if (r_new > 0 and r_acc > 0) else 0.0

            gen_r_new[gen].append(r_new)
            gen_z_max[gen].append(float(pm["z_scores"][0]) if len(pm["z_scores"]) > 0 else 0.0)
            gen_top_ev[gen].append(float(pm["evals"][0]) if len(pm["evals"]) > 0 else 0.0)
            gen_null_mu[gen].append(float(pm["null_means"][0]) if len(pm["null_means"]) > 0 else 0.0)
            gen_lam_free[gen].append(float(pm["lambda_plus_free"]))
            gen_disc[gen].append(float(pm["discrepancy_haar_minus_free"]) if pm["discrepancy_haar_minus_free"] is not None else 0.0)
            gen_ov[gen].append(ov)
            gen_ortho[gen].append(ortho)
            gen_rank_agree[gen].append(bool(pm["rank_crosscheck"]["agreement_exact"]))

            if r_new > 0:
                u_accum = np.vstack([u_accum, u_new_full])
                q_a, _ = np.linalg.qr(u_accum.T, mode="reduced")
                u_accum = q_a.T

        # (b) Order-Sensitivity Monotonicity (D_WH & Borell OU flip rate)
        s0 = _empirical_sensitivity(lambda X, u=u_g0: (X @ u.T)[:, :4], x_va, sigma=0.05, seed=10 + seed)
        s1 = _empirical_sensitivity(
            lambda X, u=u_g1: np.column_stack([(X @ u.T)[:, 0] * (X @ u.T)[:, 1], (X @ u.T)[:, 0] ** 2 - 1.0]),
            x_va,
            sigma=0.05,
            seed=20 + seed,
        )
        s2 = _empirical_sensitivity(
            lambda X, u=u_all: ((X @ u[:3].T)[:, 0] * (X @ u[:3].T)[:, 1] * (X @ u[:3].T)[:, 2])[:, None],
            x_va,
            sigma=0.05,
            seed=30 + seed,
        )
        dwh_g0.append(s0)
        dwh_g1.append(s1)
        dwh_g2.append(s2)

        x_ou_eval = rng.standard_normal((100_000, d_in))
        x_ou = rho_ou * x_ou_eval + math.sqrt(1.0 - rho_ou * rho_ou) * rng.standard_normal(x_ou_eval.shape)
        za, zb = x_ou_eval @ u_all.T, x_ou @ u_all.T
        f0 = float(np.mean((za[:, 0] > 0) != (zb[:, 0] > 0)))
        f1 = float(np.mean((za[:, 0] * za[:, 1] > 0) != (zb[:, 0] * zb[:, 1] > 0)))
        f2 = float(np.mean((za[:, 0] * za[:, 1] * za[:, 2] > 0) != (zb[:, 0] * zb[:, 1] * zb[:, 2] > 0)))
        flip_g0.append(f0)
        flip_g1.append(f1)
        flip_g2.append(f2)

        # (c) Triple-Gate Admission using v1.1.0 smr.triple_gate_admit
        def _build_feats(X: np.ndarray) -> np.ndarray:
            Z = X @ u_g0.T
            return np.column_stack([
                Z[:, 0],
                Z[:, 1],
                Z[:, 0] * Z[:, 1],          # col 2: Core_A_Robust
                Z[:, 2] ** 2 - 1.0,         # col 3: Core_B_Conflicting (zero-utility distractor)
                np.cos(5.0 * Z[:, 3]),      # col 4: Core_C_BrittleHF
            ])

        f_tr = _build_feats(x_tr)
        f_va = _build_feats(x_va)
        zt_s, zv_s = x_tr @ u_g0.T, x_va @ u_g0.T
        y_tg_tr = 0.8 * zt_s[:, 0] + 0.8 * zt_s[:, 1] + 1.0 * (zt_s[:, 0] * zt_s[:, 1]) + 0.15 * np.cos(5.0 * zt_s[:, 3])
        y_tg_va = 0.8 * zv_s[:, 0] + 0.8 * zv_s[:, 1] + 1.0 * (zv_s[:, 0] * zv_s[:, 1]) + 0.15 * np.cos(5.0 * zv_s[:, 3])
        w_lin, _, _, _ = np.linalg.lstsq(f_tr, y_tg_tr, rcond=None)
        eval_mse = lambda f_arr: float(np.mean((f_arr @ w_lin - y_tg_va) ** 2))

        for name, col_idx, sens_fn in [
            ("Core_A_Robust", 2, lambda X, _u, u=u_g0: _empirical_sensitivity(lambda xx: ((xx @ u.T)[:, 0] * (xx @ u.T)[:, 1])[:, None], X, sigma=0.05, seed=90 + seed)),
            ("Core_B_Conflicting", 3, lambda X, _u, u=u_g0: _empirical_sensitivity(lambda xx: (((xx @ u.T)[:, 2] ** 2) - 1.0)[:, None], X, sigma=0.05, seed=91 + seed)),
            ("Core_C_BrittleHF", 4, lambda X, _u, u=u_g0: _empirical_sensitivity(lambda xx: np.cos(5.0 * (xx @ u.T)[:, 3])[:, None], X, sigma=0.05, seed=92 + seed)),
        ]:
            u_cand = np.zeros((1, f_va.shape[1]), dtype=np.float64)
            u_cand[0, col_idx] = 1.0
            res = smr.triple_gate_admit(
                haar_stat=6.0,
                eval_fn=eval_mse,
                features=f_va,
                U_cand=u_cand,
                sens_fn=sens_fn,
                X_probe=x_va,
                z_stop=2.5,
                tau_zero=0.05,
                tau_flip=0.20,
                tau_sens=5.0,
            )
            tg_records[name].append(res)

        print(
            f"  [D3] seed={seed}: r_new={[gen_r_new[g][-1] for g in range(4)]}, "
            f"z0={[round(gen_z_max[g][-1], 2) for g in range(4)]}, "
            f"D_WH=({s0:.2f}<{s1:.2f}<{s2:.2f}), "
            f"flip=({f0:.3f}<{f1:.3f}<{f2:.3f})"
        )

    generations_out = []
    for g in range(4):
        generations_out.append(
            {
                "gen": g,
                "r_new_per_seed": gen_r_new[g],
                "r_new_summary": _summarize([float(x) for x in gen_r_new[g]]),
                "z_max_per_seed": gen_z_max[g],
                "z_max_summary": _summarize(gen_z_max[g]),
                "top_ev_per_seed": gen_top_ev[g],
                "null_mu_per_seed": gen_null_mu[g],
                "lambda_plus_free_per_seed": gen_lam_free[g],
                "discrepancy_haar_minus_free_per_seed": gen_disc[g],
                "ov_per_seed": gen_ov[g],
                "ov_summary": _summarize(gen_ov[g]),
                "ortho_fro_per_seed": gen_ortho[g],
                "ortho_fro_max": float(max(gen_ortho[g])),
                "gd_sv15_exact_agreement_count": int(sum(gen_rank_agree[g])),
            }
        )

    tg_summary = {}
    for name, recs in tg_records.items():
        ratios = [r["flip_over_zero_ratio"] for r in recs if r["flip_over_zero_ratio"] is not None and math.isfinite(r["flip_over_zero_ratio"])]
        tg_summary[name] = {
            "per_seed": recs,
            "admitted_count": int(sum(1 for r in recs if r["admitted"])),
            "gate1_pass_count": int(sum(1 for r in recs if r["gate1_haar"])),
            "gate2_pass_count": int(sum(1 for r in recs if r["gate2_causal"])),
            "gate3_pass_count": int(sum(1 for r in recs if r["gate3_sens"])),
            "d_zero_summary": _summarize([r["delta_zero"] for r in recs]),
            "d_flip_summary": _summarize([r["delta_flip"] for r in recs]),
            "flip_over_zero_ratio_summary": _summarize(ratios) if ratios else None,
            "s_pert_summary": _summarize([r["s_pert"] for r in recs]),
        }

    return {
        "generations": generations_out,
        "order_sensitivity": {
            "rho_ou": rho_ou,
            "borell_lb": borell_lb,
            "d_wh_gen0_per_seed": dwh_g0,
            "d_wh_gen1_per_seed": dwh_g1,
            "d_wh_gen2_per_seed": dwh_g2,
            "d_wh_gen0_summary": _summarize(dwh_g0),
            "d_wh_gen1_summary": _summarize(dwh_g1),
            "d_wh_gen2_summary": _summarize(dwh_g2),
            "ou_flip_gen0_per_seed": flip_g0,
            "ou_flip_gen1_per_seed": flip_g1,
            "ou_flip_gen2_per_seed": flip_g2,
            "ou_flip_gen0_summary": _summarize(flip_g0),
            "ou_flip_gen1_summary": _summarize(flip_g1),
            "ou_flip_gen2_summary": _summarize(flip_g2),
            "comparisons": {
                "d_wh_gen1_vs_gen0": _compare_paired(dwh_g1, dwh_g0, "gt"),
                "d_wh_gen2_vs_gen1": _compare_paired(dwh_g2, dwh_g1, "gt"),
                "ou_flip_gen1_vs_gen0": _compare_paired(flip_g1, flip_g0, "gt"),
                "ou_flip_gen2_vs_gen1": _compare_paired(flip_g2, flip_g1, "gt"),
            },
        },
        "triple_gate": tg_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = _get_device()
    print(f"=== Running D3 (N=5, RTX 4080: {torch.cuda.get_device_name(device)}) ===")
    res = run_d3_all(device)

    gens = res["generations"]
    osens = res["order_sensitivity"]
    tg = res["triple_gate"]

    g0_g2_ov_ok = all(gens[g]["ov_summary"]["mean"] >= 0.95 for g in (0, 1, 2))
    g1_g2_ortho_ok = all(gens[g]["ortho_fro_max"] < 1e-12 for g in (1, 2))
    g3_stop_count = int(sum(1 for r in gens[3]["r_new_per_seed"] if r == 0))
    dwh_mono_5of5 = all(
        osens["d_wh_gen0_per_seed"][i] < osens["d_wh_gen1_per_seed"][i] < osens["d_wh_gen2_per_seed"][i]
        for i in range(len(SEEDS))
    )
    flip_ge_borell_mean = bool(
        osens["ou_flip_gen0_summary"]["mean"] >= osens["borell_lb"]
        and all(
            osens["ou_flip_gen0_per_seed"][i] < osens["ou_flip_gen1_per_seed"][i] < osens["ou_flip_gen2_per_seed"][i]
            for i in range(len(SEEDS))
        )
    )
    flip_ge_borell_all5 = bool(
        all(
            osens["ou_flip_gen0_per_seed"][i] >= osens["borell_lb"]
            and osens["ou_flip_gen0_per_seed"][i] < osens["ou_flip_gen1_per_seed"][i] < osens["ou_flip_gen2_per_seed"][i]
            for i in range(len(SEEDS))
        )
    )

    gates = {
        "gen0_to_gen2_ov_ge_095": bool(g0_g2_ov_ok),
        "gen1_to_gen2_ortho_lt_1e12": bool(g1_g2_ortho_ok),
        "gen3_stops_ge_4of5": bool(g3_stop_count >= 4),
        "gen3_stops_exact_5of5": bool(g3_stop_count == 5),
        "d_wh_strict_mono_5of5": bool(dwh_mono_5of5),
        "ou_flip_strict_mono_mean_ge_borell": flip_ge_borell_mean,
        "ou_flip_strict_mono_ge_borell_5of5": flip_ge_borell_all5,
        "triple_gate_admits_core_a_5of5": bool(tg["Core_A_Robust"]["admitted_count"] == 5),
        "triple_gate_rejects_core_b_5of5": bool(tg["Core_B_Conflicting"]["admitted_count"] == 0),
        "triple_gate_rejects_core_c_5of5": bool(tg["Core_C_BrittleHF"]["admitted_count"] == 0),
    }

    kill_reasons: List[str] = []
    if gens[3]["r_new_summary"]["mean"] >= 1.0:
        kill_reasons.append(f"gen3_mean_r_new={gens[3]['r_new_summary']['mean']:.2f} >= 1.0")
    if not dwh_mono_5of5:
        kill_reasons.append("d_wh_monotonicity_violated")
    if tg["Core_B_Conflicting"]["admitted_count"] > 0:
        kill_reasons.append("core_b_conflicting_admitted")
    if tg["Core_C_BrittleHF"]["admitted_count"] > 0:
        kill_reasons.append("core_c_brittle_admitted")

    if kill_reasons:
        verdict = "REFUTED"
    elif all(gates.values()):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    elapsed = float(time.perf_counter() - t0)
    payload = _json_safe(
        {
            "suite": "D3",
            "title": "Theorem U7 (Open Multi-Gen Concept Ecology Stopping, Order-Sensitivity & Triple-Gate Admission)",
            "scope": "v1.1.0_lightweight_prototype_verification_N5",
            "n_seeds": len(SEEDS),
            "seeds": SEEDS,
            "small_matrix_rmt_version": smr.__version__,
            "torch_version": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(device),
            "elapsed_sec": elapsed,
            "verdict": verdict,
            "kill_triggered": bool(kill_reasons),
            "kill_reasons": kill_reasons,
            "gates": gates,
            **res,
        }
    )
    smr.assert_finite_json(payload)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp_d3_u7_open_ecology.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"=== D3 Finished: {verdict} in {elapsed:.1f}s -> results/v4_dynamical/{out_path.name} ===")
    for k, v in gates.items():
        if not v:
            print(f"  [GATE FAIL] {k}")


if __name__ == "__main__":
    main()
