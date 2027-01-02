"""D1 (N=5, RTX 4080): Corollary U1.1 (Radial Cone Obstruction) & Theorem U5 (ReLU-ETF DC Treadmill).

Lightweight prototype verification suite for small-matrix-weight-physics v1.1.0.
Outputs results/v4_dynamical/exp_d1_u11_u5_dc_treadmill.json (strict allow_nan=False).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats
from scipy.integrate import quad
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
STEP_GRID: List[int] = [0, 50, 100, 200, 400, 600, 800, 1000, 1250, 1500, 1750, 2000, 2250, 2500]
MU_GRID: List[float] = [0.5, 4.0, 16.0, 64.0, 128.0, 256.0, 512.0]


def _get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for D1 verification.")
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
    t_res = _safe_stat_dict(rt.student_t_test(xa, xb, paired=True))
    mw_res = _safe_stat_dict(rt.mann_whitney_u(xa, xb))
    if direction == "gt":
        wins = int(np.sum(xa > xb))
    else:
        wins = int(np.sum(xa < xb))
    return {
        "n": int(xa.size),
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "diff_mean": float(np.mean(diff)),
        "diff_std": float(np.std(diff, ddof=1)) if xa.size > 1 else 0.0,
        "wins_a_over_b": f"{wins}/{int(xa.size)}",
        "wins_count": wins,
        "direction": direction,
        "paired_t_test": t_res,
        "mann_whitney_u": mw_res,
    }


def _uncentered_pr_np(h: np.ndarray) -> float:
    m = (h.T @ h) / float(h.shape[0])
    s1 = float(np.trace(m))
    s2 = float(np.sum(m * m))
    return (s1 * s1) / max(s2, 1e-30)


def exact_conic_bayes_ceiling(r: int, d_in: int) -> float:
    """Exact Beta-Chi2 conic Bayes ceiling for Y = 1[||z||_2^2 > med(chi2_r)]."""
    if d_in == r:
        return 0.5
    d_perp = d_in - r
    tau = float(stats.chi2.ppf(0.5, df=r))
    a_param, b_param = 0.5 * r, 0.5 * d_perp

    def integrand(t: float) -> float:
        if t <= 1e-12 or t >= 1.0 - 1e-12:
            return 0.0
        pdf = float(stats.beta.pdf(t, a_param, b_param))
        p_pos = 1.0 - float(stats.chi2.cdf(tau / t, df=d_in))
        return pdf * abs(2.0 * p_pos - 1.0)

    val, _ = quad(integrand, 0.0, 1.0, limit=250)
    return float(0.5 + 0.5 * val)


def run_d1a_radial_cone(device: torch.device) -> Dict[str, Any]:
    """Cor. U1.1: unbiased ReLU MLP vs biased ReLU MLP vs Pre-RMSNorm ResMLP."""
    ceil_r4_d4 = exact_conic_bayes_ceiling(4, 4)
    ceil_r4_d32 = exact_conic_bayes_ceiling(4, 32)
    print(f"  [D1a] Exact conic Bayes ceiling: (r=4, d=4)={ceil_r4_d4:.6f}, (r=4, d=32)={ceil_r4_d32:.6f}")

    cells: Dict[str, Any] = {}
    for d_in in (4, 32):
        r = 4
        for arch_name in ("mlp_unbiased", "mlp_biased", "resmlp"):
            accs: List[float] = []
            x_perp_deltas: List[float] = []
            for seed in SEEDS:
                torch.manual_seed(100 + seed)
                rng = np.random.default_rng(100 + seed)
                n_tr, n_va = 6000, 2000
                x_tr = rng.standard_normal((n_tr, d_in))
                x_va = rng.standard_normal((n_va, d_in))
                u0 = np.eye(r, d_in, dtype=np.float64)
                r2_tr = np.sum((x_tr @ u0.T) ** 2, axis=1)
                r2_va = np.sum((x_va @ u0.T) ** 2, axis=1)
                tau = float(np.median(r2_tr))
                y_tr = (r2_tr > tau).astype(np.float32)
                y_va = (r2_va > tau).astype(np.float32)

                if arch_name == "mlp_unbiased":
                    model: nn.Module = smr.SmallMLP((d_in, 64, 64, 64, 1), activation="relu", bias=False).to(device)
                elif arch_name == "mlp_biased":
                    model = smr.SmallMLP((d_in, 64, 64, 64, 1), activation="relu", bias=True).to(device)
                else:
                    model = smr.SmallResMLP(
                        d_in=d_in,
                        d_model=64,
                        d_hidden=64,
                        d_out=1,
                        n_blocks=3,
                        activation="relu",
                        bias=False,
                        use_final_norm=False,
                    ).to(device)

                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
                xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
                yt = torch.tensor(y_tr[:, None], dtype=torch.float32, device=device)
                xv = torch.tensor(x_va, dtype=torch.float32, device=device)
                gen = torch.Generator(device=device)
                gen.manual_seed(1000 + seed)

                model.train()
                for _ in range(400):
                    idx = torch.randint(0, n_tr, (256,), generator=gen, device=device)
                    loss = F.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                model.eval()
                with torch.no_grad():
                    preds = (model(xv).squeeze(-1).cpu().numpy() > 0.0).astype(np.float32)
                    acc = float(np.mean(preds == y_va))
                    if d_in > r:
                        x_va_shuf = x_va.copy()
                        x_va_shuf[:, r:] = rng.standard_normal((n_va, d_in - r))
                        p1 = torch.sigmoid(model(xv)).squeeze(-1).cpu().numpy()
                        p2 = torch.sigmoid(
                            model(torch.tensor(x_va_shuf, dtype=torch.float32, device=device))
                        ).squeeze(-1).cpu().numpy()
                        leak = float(np.mean(np.abs(p1 - p2)))
                    else:
                        leak = 0.0
                accs.append(acc)
                x_perp_deltas.append(leak)

            key = f"d{d_in}_{arch_name}"
            cells[key] = {
                "d_in": d_in,
                "r": r,
                "arch": arch_name,
                "acc_per_seed": accs,
                "acc_summary": _summarize(accs),
                "x_perp_delta_per_seed": x_perp_deltas,
                "x_perp_delta_summary": _summarize(x_perp_deltas),
            }
            print(
                f"  [D1a] {key:18s}: acc={np.mean(accs):.4f}+/-{np.std(accs, ddof=1):.4f} "
                f"x_perp_delta={np.mean(x_perp_deltas):.4f}"
            )

    comparisons = {
        "d4_biased_vs_unbiased_acc": _compare_paired(
            cells["d4_mlp_biased"]["acc_per_seed"], cells["d4_mlp_unbiased"]["acc_per_seed"], "gt"
        ),
        "d4_resmlp_vs_unbiased_acc": _compare_paired(
            cells["d4_resmlp"]["acc_per_seed"], cells["d4_mlp_unbiased"]["acc_per_seed"], "gt"
        ),
        "d32_biased_vs_unbiased_acc": _compare_paired(
            cells["d32_mlp_biased"]["acc_per_seed"], cells["d32_mlp_unbiased"]["acc_per_seed"], "gt"
        ),
        "d32_resmlp_vs_unbiased_acc": _compare_paired(
            cells["d32_resmlp"]["acc_per_seed"], cells["d32_mlp_unbiased"]["acc_per_seed"], "gt"
        ),
        "d32_unbiased_vs_biased_xperp_delta": _compare_paired(
            cells["d32_mlp_unbiased"]["x_perp_delta_per_seed"],
            cells["d32_mlp_biased"]["x_perp_delta_per_seed"],
            "gt",
        ),
    }

    return {
        "ceil_r4_d4": ceil_r4_d4,
        "ceil_r4_d32": ceil_r4_d32,
        "cells": cells,
        "comparisons": comparisons,
    }


def run_d1b_dc_treadmill(device: torch.device) -> Dict[str, Any]:
    """Thm U5: ReLU-ETF DC treadmill on CenteredETFBlock (detached vs diff_bn vs diff_ln)."""
    d_in, r, d_core = 32, 8, 32
    n_tr, n_va = 4096, 1024
    steps = STEP_GRID[-1]
    step_set = set(STEP_GRID)
    arms = (
        "uncentered_detached_bn_bf16",
        "uncentered_detached_bn_fp32",
        "centered_diff_bn_fp32",
        "centered_diff_ln_fp32",
    )

    arm_results: Dict[str, Any] = {}
    for arm in arms:
        is_centered = arm.startswith("centered")
        norm_mode = "detached_bn" if "detached_bn" in arm else ("diff_bn" if "diff_bn" in arm else "diff_ln")
        use_bf16 = "bf16" in arm

        g0_list: List[float] = []
        mu_list: List[float] = []
        pr_list: List[float] = []
        gate_sat_list: List[float] = []
        bf16_err_list: List[float] = []
        sig_r2_list: List[float] = []
        mu_traj_all = np.zeros((len(SEEDS), len(STEP_GRID)), dtype=np.float64)
        pr_traj_all = np.zeros((len(SEEDS), len(STEP_GRID)), dtype=np.float64)

        for s_idx, seed in enumerate(SEEDS):
            torch.manual_seed(600 + seed)
            rng = np.random.default_rng(600 + seed)
            u0 = smr.sample_orthonormal_basis(r, d_in, seed=600 + seed)
            x_tr = rng.standard_normal((n_tr, d_in))
            x_va = rng.standard_normal((n_va, d_in))
            z_tr, z_va = x_tr @ u0.T, x_va @ u0.T
            f_tr = z_tr[:, 0] * z_tr[:, 1] + z_tr[:, 2] * z_tr[:, 3] + 0.8 * z_tr[:, 4] - 0.6 * z_tr[:, 5]
            f_va = z_va[:, 0] * z_va[:, 1] + z_va[:, 2] * z_va[:, 3] + 0.8 * z_va[:, 4] - 0.6 * z_va[:, 5]
            y_tr = (f_tr + 2.0 + 0.5 * rng.standard_normal(n_tr)).astype(np.float32)

            # Reuse v1.1.0 CenteredETFBlock directly (etf_proj, mu_relu, forward_core_pre, _apply_norm)
            block = smr.CenteredETFBlock(
                u0,
                d_core=d_core,
                d_perp=0,
                center_relu=is_centered,
                norm_mode=norm_mode,
                freeze_etf=True,
                use_etf_bias=False,
                target_norm="kaiming",
                seed=seed,
            ).to(device)
            mix = nn.Linear(d_core, d_core, bias=True).to(device)
            nn.init.eye_(mix.weight)
            nn.init.zeros_(mix.bias)
            head = nn.Sequential(
                nn.Linear(d_core, 32, bias=False),
                nn.GELU(),
                nn.Linear(32, 1, bias=False),
            ).to(device)
            gate_w = torch.ones(d_core, device=device) / math.sqrt(d_core)

            opt = torch.optim.AdamW(
                [
                    {"params": [mix.weight, head[0].weight, head[2].weight], "weight_decay": 2e-2},
                    {"params": [mix.bias], "weight_decay": 0.0},
                ],
                lr=5e-2,
            )

            xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
            yt = torch.tensor(y_tr[:, None], dtype=torch.float32, device=device)
            xv = torch.tensor(x_va, dtype=torch.float32, device=device)
            gen = torch.Generator(device=device)
            gen.manual_seed(2000 + seed)

            def _fwd(xb: torch.Tensor):
                h_c = block.forward_core_pre(xb)
                h_pre_fp32 = mix(h_c)
                if use_bf16:
                    h_pre_q = h_pre_fp32.to(torch.bfloat16).float()
                    h_pre = h_pre_fp32 + (h_pre_q - h_pre_fp32).detach()
                else:
                    h_pre = h_pre_fp32
                h_n = block._apply_norm(h_pre)
                return h_n, h_pre, h_pre_fp32

            # Step-0 exact DC gradient check
            block.train()
            h_n0, h_pre0, _ = _fwd(xt[:256])
            h_pre0.retain_grad()
            loss0 = F.mse_loss(head(h_n0), yt[:256])
            loss0.backward()
            g_pre0 = h_pre0.grad.detach()
            dc_g = float(g_pre0.mean(dim=0).norm().item()) if "bn" in norm_mode else float(g_pre0.mean(dim=-1).norm().item())
            g0_list.append(dc_g)
            opt.zero_grad()

            cp_ptr = 0
            if 0 in step_set:
                with torch.no_grad():
                    was_tr = block.training
                    block.eval()
                    hp0 = mix(block.forward_core_pre(xv)).cpu().numpy().astype(np.float64)
                    mu_traj_all[s_idx, cp_ptr] = float(np.linalg.norm(hp0.mean(axis=0)))
                    pr_traj_all[s_idx, cp_ptr] = _uncentered_pr_np(hp0)
                    if was_tr:
                        block.train()
                cp_ptr += 1

            for step in range(1, steps + 1):
                idx = torch.randint(0, n_tr, (256,), generator=gen, device=device)
                h_n, _, _ = _fwd(xt[idx])
                loss = F.mse_loss(head(h_n), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

                if step in step_set:
                    with torch.no_grad():
                        hp_cp = mix(block.forward_core_pre(xv)).cpu().numpy().astype(np.float64)
                        mu_traj_all[s_idx, cp_ptr] = float(np.linalg.norm(hp_cp.mean(axis=0)))
                        pr_traj_all[s_idx, cp_ptr] = _uncentered_pr_np(hp_cp)
                    cp_ptr += 1

            block.eval()
            with torch.no_grad():
                h_nv, _, h_prev_fp32 = _fwd(xv)
                hp_np = h_prev_fp32.cpu().numpy().astype(np.float64)
                mu_nrm = float(np.linalg.norm(hp_np.mean(axis=0)))
                pr_v = _uncentered_pr_np(hp_np)

                hp_bf16 = h_prev_fp32.to(torch.bfloat16).float()
                hc_fp32 = h_prev_fp32 - h_prev_fp32.mean(dim=0, keepdim=True)
                hc_bf16 = hp_bf16 - hp_bf16.mean(dim=0, keepdim=True)
                rel_cancel = float((hc_bf16 - hc_fp32).norm() / hc_fp32.norm().clamp_min(1e-12))

                g_pre = h_prev_fp32 @ gate_w
                sig_p = torch.sigmoid(g_pre) * (1.0 - torch.sigmoid(g_pre))
                gate_sat = float((sig_p < 1e-3).float().mean().item())

                pred_v = head(h_nv).squeeze(-1).cpu().numpy().astype(np.float64)
                pc = pred_v - pred_v.mean()
                fc = f_va - f_va.mean()
                corr = float(np.dot(pc, fc) / max(np.linalg.norm(pc) * np.linalg.norm(fc), 1e-12))
                r2_sig = corr * corr

            mu_list.append(mu_nrm)
            pr_list.append(pr_v)
            gate_sat_list.append(gate_sat)
            bf16_err_list.append(rel_cancel)
            sig_r2_list.append(r2_sig)

        arm_results[arm] = {
            "center_relu": is_centered,
            "norm_mode": norm_mode,
            "use_bf16": use_bf16,
            "dc_grad_step0_per_seed": g0_list,
            "dc_grad_step0_summary": _summarize(g0_list),
            "mu_norm_per_seed": mu_list,
            "mu_norm_summary": _summarize(mu_list),
            "uncentered_pr_per_seed": pr_list,
            "uncentered_pr_summary": _summarize(pr_list),
            "gate_sat_per_seed": gate_sat_list,
            "gate_sat_summary": _summarize(gate_sat_list),
            "bf16_cancel_rel_err_per_seed": bf16_err_list,
            "bf16_cancel_rel_err_summary": _summarize(bf16_err_list),
            "sig_r2_per_seed": sig_r2_list,
            "sig_r2_summary": _summarize(sig_r2_list),
            "trajectory": {
                "step_grid": list(STEP_GRID),
                "mu_norm_mean": np.mean(mu_traj_all, axis=0).tolist(),
                "mu_norm_std": np.std(mu_traj_all, axis=0, ddof=1).tolist(),
                "uncentered_pr_mean": np.mean(pr_traj_all, axis=0).tolist(),
                "uncentered_pr_std": np.std(pr_traj_all, axis=0, ddof=1).tolist(),
            },
        }
        print(
            f"  [D1b] {arm:28s}: |g_DC(0)|={np.mean(g0_list):.2e}  ||mu||_2={np.mean(mu_list):6.2f}  "
            f"PR={np.mean(pr_list):5.2f}  gate_sat={np.mean(gate_sat_list):.3f}  "
            f"bf16_err={np.mean(bf16_err_list):.4f}  sig_R2={np.mean(sig_r2_list):.4f}"
        )

    # Exact CUDA BF16 vs FP32 cancellation sweep over mu_grid
    bf16_sweep_mean: List[float] = []
    bf16_sweep_std: List[float] = []
    fp32_sweep_mean: List[float] = []
    fp32_sweep_std: List[float] = []
    bf16_sweep_raw: Dict[str, List[float]] = {}
    fp32_sweep_raw: Dict[str, List[float]] = {}
    for mu_val in MU_GRID:
        errs_bf: List[float] = []
        errs_fp: List[float] = []
        for seed in SEEDS:
            gen = torch.Generator(device=device)
            gen.manual_seed(3000 + int(mu_val * 10) + seed)
            tilde_64 = torch.randn((4096, 32), generator=gen, device=device, dtype=torch.float64)
            x64 = tilde_64 + float(mu_val)
            x_bf = x64.to(torch.bfloat16)
            xc_bf = (x_bf.float() - x_bf.float().mean(dim=0, keepdim=True)).double()
            x_fp = x64.to(torch.float32)
            xc_fp = (x_fp - x_fp.mean(dim=0, keepdim=True)).double()
            xc_ref = tilde_64 - tilde_64.mean(dim=0, keepdim=True)
            denom = xc_ref.norm().clamp_min(1e-12)
            errs_bf.append(float(((xc_bf - xc_ref).norm() / denom).item()))
            errs_fp.append(float(((xc_fp - xc_ref).norm() / denom).item()))
        bf16_sweep_mean.append(float(np.mean(errs_bf)))
        bf16_sweep_std.append(float(np.std(errs_bf, ddof=1)))
        fp32_sweep_mean.append(float(np.mean(errs_fp)))
        fp32_sweep_std.append(float(np.std(errs_fp, ddof=1)))
        bf16_sweep_raw[str(mu_val)] = errs_bf
        fp32_sweep_raw[str(mu_val)] = errs_fp
    print(
        "  [D1b] CUDA BF16 cancellation sweep: "
        + ", ".join(f"mu={m:g}:{e:.4f}" for m, e in zip(MU_GRID, bf16_sweep_mean))
    )

    comparisons = {
        "diff_bn_vs_detached_fp32_mu_norm": _compare_paired(
            arm_results["centered_diff_bn_fp32"]["mu_norm_per_seed"],
            arm_results["uncentered_detached_bn_fp32"]["mu_norm_per_seed"],
            "lt",
        ),
        "diff_bn_vs_detached_fp32_pr": _compare_paired(
            arm_results["centered_diff_bn_fp32"]["uncentered_pr_per_seed"],
            arm_results["uncentered_detached_bn_fp32"]["uncentered_pr_per_seed"],
            "gt",
        ),
        "diff_bn_vs_detached_fp32_sig_r2": _compare_paired(
            arm_results["centered_diff_bn_fp32"]["sig_r2_per_seed"],
            arm_results["uncentered_detached_bn_fp32"]["sig_r2_per_seed"],
            "gt",
        ),
        "diff_bn_vs_detached_bf16_sig_r2": _compare_paired(
            arm_results["centered_diff_bn_fp32"]["sig_r2_per_seed"],
            arm_results["uncentered_detached_bn_bf16"]["sig_r2_per_seed"],
            "gt",
        ),
        "diff_ln_vs_detached_fp32_pr": _compare_paired(
            arm_results["centered_diff_ln_fp32"]["uncentered_pr_per_seed"],
            arm_results["uncentered_detached_bn_fp32"]["uncentered_pr_per_seed"],
            "gt",
        ),
    }

    return {
        "step_grid": list(STEP_GRID),
        "arms": arm_results,
        "cancellation_sweep": {
            "mu_grid": list(MU_GRID),
            "bf16_rel_err_mean": bf16_sweep_mean,
            "bf16_rel_err_std": bf16_sweep_std,
            "fp32_rel_err_mean": fp32_sweep_mean,
            "fp32_rel_err_std": fp32_sweep_std,
            "bf16_rel_err_per_seed": bf16_sweep_raw,
            "fp32_rel_err_per_seed": fp32_sweep_raw,
        },
        "comparisons": comparisons,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = _get_device()
    print(f"=== Running D1 (N=5, RTX 4080: {torch.cuda.get_device_name(device)}) ===")
    d1a = run_d1a_radial_cone(device)
    d1b = run_d1b_dc_treadmill(device)

    # Pre-registered CORROBORATE / KILL gates (v110_design_spec.md §3.1)
    c = d1a["cells"]
    a = d1b["arms"]
    sw = d1b["cancellation_sweep"]
    idx_128 = MU_GRID.index(128.0)

    d4_unb = c["d4_mlp_unbiased"]["acc_summary"]["mean"]
    d4_bia = c["d4_mlp_biased"]["acc_summary"]["mean"]
    d4_res = c["d4_resmlp"]["acc_summary"]["mean"]
    d32_unb = c["d32_mlp_unbiased"]["acc_summary"]["mean"]
    d32_bia = c["d32_mlp_biased"]["acc_summary"]["mean"]
    d32_res = c["d32_resmlp"]["acc_summary"]["mean"]
    d32_leak_u = c["d32_mlp_unbiased"]["x_perp_delta_summary"]["mean"]
    d32_leak_b = c["d32_mlp_biased"]["x_perp_delta_summary"]["mean"]

    g_dc_bn = a["centered_diff_bn_fp32"]["dc_grad_step0_summary"]["mean"]
    mu_bn = a["centered_diff_bn_fp32"]["mu_norm_summary"]["mean"]
    mu_det = a["uncentered_detached_bn_fp32"]["mu_norm_summary"]["mean"]
    pr_bn = a["centered_diff_bn_fp32"]["uncentered_pr_summary"]["mean"]
    pr_det = a["uncentered_detached_bn_fp32"]["uncentered_pr_summary"]["mean"]
    r2_bn = a["centered_diff_bn_fp32"]["sig_r2_summary"]["mean"]
    r2_det = a["uncentered_detached_bn_fp32"]["sig_r2_summary"]["mean"]
    bf16_128 = sw["bf16_rel_err_mean"][idx_128]

    gates = {
        "d4_unbiased_in_046_056": bool(0.46 <= d4_unb <= 0.56),
        "d4_biased_and_resmlp_ge_092": bool(d4_bia >= 0.92 and d4_res >= 0.92),
        "d32_unbiased_below_ceiling": bool(d32_unb < d1a["ceil_r4_d32"]),
        "d32_xperp_delta_gt_1p5x_biased": bool(d32_leak_u > 1.5 * d32_leak_b),
        "d32_biased_and_resmlp_ge_088": bool(d32_bia >= 0.88 and d32_res >= 0.88),
        "d32_biased_beats_unbiased_5of5": bool(d1a["comparisons"]["d32_biased_vs_unbiased_acc"]["wins_count"] == 5),
        "d32_resmlp_beats_unbiased_5of5": bool(d1a["comparisons"]["d32_resmlp_vs_unbiased_acc"]["wins_count"] == 5),
        "diff_bn_gdc0_lt_1e7": bool(g_dc_bn < 1e-7),
        "diff_bn_mu_lt_3_and_0p3x_det": bool(mu_bn < 3.0 and mu_bn <= 0.3 * mu_det),
        "diff_bn_pr_ge_2x_det": bool(pr_bn >= 2.0 * pr_det),
        "diff_bn_pr_wins_5of5": bool(d1b["comparisons"]["diff_bn_vs_detached_fp32_pr"]["wins_count"] == 5),
        "diff_bn_sig_r2_gt_det_5of5": bool(
            r2_bn > r2_det and d1b["comparisons"]["diff_bn_vs_detached_fp32_sig_r2"]["wins_count"] == 5
        ),
        "bf16_cancel_at_128_ge_015": bool(bf16_128 >= 0.15),
    }

    kill_reasons: List[str] = []
    if d4_unb > 0.60:
        kill_reasons.append(f"d4_unbiased_acc={d4_unb:.4f} > 0.60")
    if not (pr_bn > pr_det):
        kill_reasons.append(f"diff_bn_pr={pr_bn:.3f} <= detached_pr={pr_det:.3f}")
    if not (mu_bn < mu_det):
        kill_reasons.append(f"diff_bn_mu={mu_bn:.3f} >= detached_mu={mu_det:.3f}")

    if kill_reasons:
        verdict = "REFUTED"
    elif all(gates.values()):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    elapsed = float(time.perf_counter() - t0)
    payload = _json_safe(
        {
            "suite": "D1",
            "title": "Corollary U1.1 (Positive-Homogeneous Cone Obstruction) & Theorem U5 (ReLU-ETF DC Gradient Treadmill)",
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
            "D1a_radial_cone": d1a,
            "D1b_dc_treadmill": d1b,
        }
    )
    smr.assert_finite_json(payload)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp_d1_u11_u5_dc_treadmill.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"=== D1 Finished: {verdict} in {elapsed:.1f}s -> results/v4_dynamical/{out_path.name} ===")
    for k, v in gates.items():
        if not v:
            print(f"  [GATE FAIL] {k}")


if __name__ == "__main__":
    main()
