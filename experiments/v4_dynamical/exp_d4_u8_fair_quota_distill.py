"""D4 (N=5, RTX 4080): Theorem U8 (Water-Filling Quotas, Zero-Leak ETF Lock, P_perp Feedback & Distillation).

Lightweight prototype verification suite for small-matrix-weight-physics v1.1.0.
Outputs results/v4_dynamical/exp_d4_u8_fair_quota_distill.json (strict allow_nan=False).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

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
        raise RuntimeError("CUDA GPU is required for D4 verification.")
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


def run_d4a_fair_quotas() -> Dict[str, Any]:
    """Thm U8(a)-(b): 4-family overlapping R_max=12 Sequential GS vs Water-Filling."""
    d_in = 32
    r_max = 12
    sv_profiles = [
        np.array([1.0, 0.70, 0.45, 0.14, 0.08]),
        np.array([1.0, 0.65, 0.40, 0.13, 0.07]),
        np.array([1.0, 0.68, 0.42, 0.12, 0.06]),
        np.array([1.0, 0.72, 0.48, 0.15, 0.09]),
    ]

    seq_caps_all: List[List[float]] = []
    wf_caps_all: List[List[float]] = []
    wf_quotas_all: List[List[int]] = []
    seq_min_all: List[float] = []
    wf_min_all: List[float] = []

    for seed in SEEDS:
        u_base = smr.sample_orthonormal_basis(20, d_in, seed=2000 + seed)
        u_fams: List[np.ndarray] = []
        w_fams: List[np.ndarray] = []
        for j in range(4):
            if j < 3:
                u_j = u_base[j * 5 : (j + 1) * 5].copy()
                if j > 0:
                    u_j[4] = 0.85 * u_j[4] + 0.52678 * u_base[0]
                    q, _ = np.linalg.qr(u_j.T, mode="reduced")
                    u_j = q.T
            else:
                u_j = u_base[15:20].copy()
            u_fams.append(u_j)
            w_fams.append(sv_profiles[j][:, None] * u_j)

        # Sequential Gram-Schmidt under R_max=12
        seq_rows: List[np.ndarray] = []
        for j in range(4):
            for row in u_fams[j]:
                if len(seq_rows) >= r_max:
                    break
                v = row.copy()
                for q in seq_rows:
                    v = v - np.dot(v, q) * q
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-10:
                    seq_rows.append(v / nrm)
        u_seq = np.asarray(seq_rows, dtype=np.float64)
        caps_seq = [float(np.linalg.norm(u_seq @ w.T, "fro") ** 2 / np.linalg.norm(w, "fro") ** 2) for w in w_fams]

        # Minimax Water-Filling via v1.1.0 APIs (allocate_family_quotas + compose_direct_sum_2r)
        alloc = smr.allocate_family_quotas(sv_profiles, max_total_rank=r_max, min_quota=1)
        comp_wf = smr.compose_direct_sum_2r(
            u_fams, d_out=32, max_total_rank=r_max, sv_list=sv_profiles, return_info=True, seed=2100 + seed
        )
        caps_wf = [float(c) for c in comp_wf["captured_energy_per_family"]]
        assert comp_wf["quotas"] == alloc["quotas"]

        seq_caps_all.append(caps_seq)
        wf_caps_all.append(caps_wf)
        wf_quotas_all.append([int(q) for q in comp_wf["quotas"]])
        seq_min_all.append(float(min(caps_seq)))
        wf_min_all.append(float(min(caps_wf)))

    print(
        f"  [D4a] Seq GS mean caps={np.round(np.mean(seq_caps_all, axis=0), 4).tolist()} (min={np.mean(seq_min_all):.4f}) | "
        f"WF quotas={wf_quotas_all[0]} mean caps={np.round(np.mean(wf_caps_all, axis=0), 4).tolist()} (min={np.mean(wf_min_all):.4f})"
    )
    return {
        "d_in": d_in,
        "R_max": r_max,
        "seq_gs_caps_per_seed": seq_caps_all,
        "seq_gs_caps_mean": np.mean(seq_caps_all, axis=0).tolist(),
        "seq_gs_caps_std": np.std(seq_caps_all, axis=0, ddof=1).tolist(),
        "seq_gs_min_cap_per_seed": seq_min_all,
        "seq_gs_min_cap_summary": _summarize(seq_min_all),
        "water_filling_quotas_per_seed": wf_quotas_all,
        "water_filling_caps_per_seed": wf_caps_all,
        "water_filling_caps_mean": np.mean(wf_caps_all, axis=0).tolist(),
        "water_filling_caps_std": np.std(wf_caps_all, axis=0, ddof=1).tolist(),
        "water_filling_min_cap_per_seed": wf_min_all,
        "water_filling_min_cap_summary": _summarize(wf_min_all),
        "wf_vs_seq_min_cap_comparison": _compare_paired(wf_min_all, seq_min_all, "gt"),
    }


def run_d4bc_etf_lock_and_feedback(device: torch.device) -> Dict[str, Any]:
    """Thm U8(c)(i)-(ii): frozen bias=False ETF lock + wd_perp sweep + P_perp feedback."""
    d_in = 32
    arm_specs = [
        ("frozen_biasF_wd0.000", True, False, 0.0),
        ("frozen_biasF_wd0.015", True, False, 0.015),
        ("frozen_biasF_wd0.050", True, False, 0.050),
        ("frozen_biasF_wd0.300", True, False, 0.300),
        ("unfrozen_biasT_wd0.015", False, True, 0.015),
    ]
    arm_raw: Dict[str, Dict[str, List[float]]] = {
        name: {
            "acc": [],
            "intrusion": [],
            "intrusion_f64_algebraic": [],
            "core_leak": [],
            "core_drift_fro": [],
            "d_cone": [],
            "perp_norm": [],
        }
        for name, _, _, _ in arm_specs
    }
    fb_ortho_list: List[float] = []
    fb_ov_list: List[float] = []
    fb_sv_all: List[List[float]] = []

    for seed in SEEDS:
        rng = np.random.default_rng(2200 + seed)
        u0 = smr.sample_orthonormal_basis(4, d_in, seed=2210 + seed)
        u_novel = smr.sample_orthonormal_basis(2, d_in, seed=2220 + seed, exclude_basis=u0)
        p_perp = np.eye(d_in, dtype=np.float64) - u0.T @ u0

        x_tr = rng.standard_normal((3000, d_in))
        x_va = rng.standard_normal((1500, d_in))
        z_tr, z_va = x_tr @ u0.T, x_va @ u0.T
        zn_tr, zn_va = x_tr @ u_novel.T, x_va @ u_novel.T
        y_tr = ((z_tr[:, 0] * z_tr[:, 1] + 0.9 * zn_tr[:, 0] * zn_tr[:, 1]) > 0.0).astype(np.float32)
        y_va = ((z_va[:, 0] * z_va[:, 1] + 0.9 * zn_va[:, 0] * zn_va[:, 1]) > 0.0).astype(np.float32)

        xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
        yt = torch.tensor(y_tr[:, None], dtype=torch.float32, device=device)
        xv = torch.tensor(x_va, dtype=torch.float32, device=device)

        for arm_name, freeze_etf, use_bias, wd_perp in arm_specs:
            torch.manual_seed(2300 + seed)
            block = smr.CenteredETFBlock(
                u0,
                d_core=16,
                d_perp=16,
                center_relu=True,
                norm_mode="none",
                freeze_etf=freeze_etf,
                use_etf_bias=use_bias,
                target_norm="kaiming",
                seed=seed,
            ).to(device)
            head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
            param_groups = block.split_optimizer_param_groups(wd_base=1e-3, wd_perp=wd_perp)
            param_groups.append({"params": list(head.parameters()), "weight_decay": 1e-3})
            opt = torch.optim.AdamW(param_groups, lr=5e-3)
            wc_init_np = block.etf_proj.weight.detach().double().cpu().numpy().copy()
            gen = torch.Generator(device=device)
            gen.manual_seed(2400 + seed)

            block.train()
            for _ in range(450):
                idx = torch.randint(0, x_tr.shape[0], (256,), generator=gen, device=device)
                loss = F.binary_cross_entropy_with_logits(head(block(xt[idx])), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

            block.eval()
            head.eval()
            with torch.no_grad():
                preds = (head(block(xv)).squeeze(-1).cpu().numpy() > 0.0).astype(np.float32)
                acc_v = float(np.mean(preds == y_va))
                w_eff_perp = block.effective_perp_weight().detach().double().cpu().numpy()
                intrusion = float(np.linalg.norm(w_eff_perp @ u0.T, "fro"))
                w_eff_perp_f64 = block.perp_linear.weight.detach().double().cpu().numpy() @ p_perp
                intrusion_f64 = float(np.linalg.norm(w_eff_perp_f64 @ u0.T, "fro"))
                wc_np = block.etf_proj.weight.detach().double().cpu().numpy()
                core_leak = float(np.linalg.norm(wc_np @ p_perp, "fro") / np.linalg.norm(wc_np, "fro"))
                core_drift = float(np.linalg.norm(wc_np - wc_init_np, "fro"))
                cone = smr.compute_cone_metrics(wc_np, u0, n_z=1024, seed=seed)
                d_cone = float(cone["delta_cone"])
                p_norm = float(np.linalg.norm(w_eff_perp, "fro"))

            arm_raw[arm_name]["acc"].append(acc_v)
            arm_raw[arm_name]["intrusion"].append(intrusion)
            arm_raw[arm_name]["intrusion_f64_algebraic"].append(intrusion_f64)
            arm_raw[arm_name]["core_leak"].append(core_leak)
            arm_raw[arm_name]["core_drift_fro"].append(core_drift)
            arm_raw[arm_name]["d_cone"].append(d_cone)
            arm_raw[arm_name]["perp_norm"].append(p_norm)

            if arm_name == "frozen_biasF_wd0.015":
                class _WrapNet(nn.Module):
                    def __init__(self, b: nn.Module, h: nn.Module) -> None:
                        super().__init__()
                        self.b = b
                        self.h = h

                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        return self.h(self.b(x))

                wrap = _WrapNet(block, head).to(device).eval()
                fb = smr.extract_orthogonal_sensitivity(
                    wrap, x_va[:512], u0, k=2, target_fn=lambda o: o.sum()
                )
                fb_ortho_list.append(float(fb["ortho_leak_fro"]))
                fb_ov_list.append(float(smr.subspace_overlap(fb["U_fb"], u_novel)))
                fb_sv_all.append([float(v) for v in fb["sv"]])

    arms_out: Dict[str, Any] = {}
    for arm_name, _, _, wd_perp in arm_specs:
        d = arm_raw[arm_name]
        arms_out[arm_name] = {
            "wd_perp": wd_perp,
            "acc_per_seed": d["acc"],
            "acc_summary": _summarize(d["acc"]),
            "intrusion_per_seed": d["intrusion"],
            "intrusion_summary": _summarize(d["intrusion"]),
            "intrusion_f64_algebraic_per_seed": d["intrusion_f64_algebraic"],
            "intrusion_f64_algebraic_summary": _summarize(d["intrusion_f64_algebraic"]),
            "core_leak_per_seed": d["core_leak"],
            "core_leak_summary": _summarize(d["core_leak"]),
            "core_drift_fro_per_seed": d["core_drift_fro"],
            "core_drift_fro_summary": _summarize(d["core_drift_fro"]),
            "d_cone_per_seed": d["d_cone"],
            "d_cone_summary": _summarize(d["d_cone"]),
            "perp_norm_per_seed": d["perp_norm"],
            "perp_norm_summary": _summarize(d["perp_norm"]),
        }
        print(
            f"  [D4b] {arm_name:24s}: acc={np.mean(d['acc']):.4f}, "
            f"intr_f32={np.mean(d['intrusion']):.2e}, intr_f64={np.mean(d['intrusion_f64_algebraic']):.2e}, "
            f"leak_f32={np.mean(d['core_leak']):.2e}, drift={np.mean(d['core_drift_fro']):.2e}, d_cone={np.mean(d['d_cone']):.4f}"
        )

    print(
        f"  [D4c] P_perp feedback: ortho_fro_max={max(fb_ortho_list):.2e}, "
        f"ov={np.mean(fb_ov_list):.4f}+/-{np.std(fb_ov_list, ddof=1):.4f}"
    )
    comparisons = {
        "frozen_vs_unfrozen_core_leak": _compare_paired(
            arm_raw["frozen_biasF_wd0.015"]["core_leak"], arm_raw["unfrozen_biasT_wd0.015"]["core_leak"], "lt"
        ),
        "frozen_vs_unfrozen_d_cone": _compare_paired(
            arm_raw["frozen_biasF_wd0.015"]["d_cone"], arm_raw["unfrozen_biasT_wd0.015"]["d_cone"], "lt"
        ),
        "frozen_vs_unfrozen_acc": _compare_paired(
            arm_raw["frozen_biasF_wd0.015"]["acc"], arm_raw["unfrozen_biasT_wd0.015"]["acc"], "gt"
        ),
    }
    return {
        "wd_sweep_and_lock": arms_out,
        "comparisons": comparisons,
        "p_perp_feedback": {
            "ortho_fro_per_seed": fb_ortho_list,
            "ortho_fro_summary": _summarize(fb_ortho_list),
            "ov_per_seed": fb_ov_list,
            "ov_summary": _summarize(fb_ov_list),
            "sv_per_seed": fb_sv_all,
        },
    }


def run_d4d_distillation(device: torch.device) -> Dict[str, Any]:
    """Thm U8(c)(iii): 3-teacher MultiModelOutlineScratchpad -> distill_to_single_trunk -> NumpyFP64MLP."""
    d_in, r_d2 = 16, 4
    r2_list: List[float] = []
    rt_keys = ("ov_u0", "delta_sub", "delta_cone", "delta_func", "composite_c025")
    rt_metrics: Dict[str, List[float]] = {k: [] for k in rt_keys}
    stream_diff_list: List[float] = []
    chunk_diff_list: List[float] = []
    passed_list: List[bool] = []

    for seed in SEEDS:
        rng = np.random.default_rng(2600 + seed)
        u_d2 = smr.sample_orthonormal_basis(r_d2, d_in, seed=2610 + seed)
        x_tr = rng.standard_normal((5000, d_in))

        def _moat_y(x_np: np.ndarray) -> np.ndarray:
            z = x_np @ u_d2.T
            m1 = np.abs(np.abs(z[:, 0]) + np.abs(z[:, 1]) - 1.5957) - 0.55
            m2 = np.abs(np.abs(z[:, 2]) + np.abs(z[:, 3]) - 1.5957) - 0.55
            return ((m1 + m2) > 0.0).astype(np.float32)

        y_tr = _moat_y(x_tr)
        xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
        yt = torch.tensor(y_tr[:, None], dtype=torch.float32, device=device)
        srcs: List[smr.SmallMLP] = []
        for m in range(3):
            torch.manual_seed(2700 + seed * 10 + m)
            mdl = smr.SmallMLP((d_in, 32, 32, 1), activation="relu", bias=True).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=1e-3)
            gen = torch.Generator(device=device)
            gen.manual_seed(2750 + seed * 10 + m)
            mdl.train()
            for _ in range(400):
                idx = torch.randint(0, x_tr.shape[0], (256,), generator=gen, device=device)
                loss = F.binary_cross_entropy_with_logits(mdl(xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            srcs.append(mdl.eval().cpu())

        comp = smr.compile_multimodel_outline_scratchpad(
            srcs, d_hid=32, r_res=16, w2_svd_rank=16, n_probes=2048, seed=seed, device=str(device)
        )
        teach_sp = comp["model"].eval()
        dist = smr.distill_to_single_trunk(
            teach_sp,
            d_in=d_in,
            hidden_dims=(64, 64),
            activation="relu",
            n_train=4096,
            n_eval=1500,
            steps=600,
            batch_size=256,
            lr=5e-3,
            weight_decay=1e-4,
            seed=2800 + seed,
            device=str(device),
            U0_true=u_d2,
        )
        mlp_fp64 = rt.NumpyFP64MLP.from_state_dict_numpy(dist["fp64_export_weights"], activation="relu")
        x_seq = rng.standard_normal((4, 16, d_in))
        ver = rt.verify_streaming_fp64_equivalence(mlp_fp64, x_seq, split_points=[4, 8, 12], atol=1e-12)

        r2_list.append(float(dist["distill_r2"]))
        rt_info = dist["round_trip"]
        if rt_info is None:
            raise KeyError("dist['round_trip'] is None; expected genuine round-trip defect metrics.")
        for k in rt_keys:
            rt_metrics[k].append(float(rt_info[k]))
        stream_diff_list.append(float(ver["max_abs_diff_stream"]))
        chunk_diff_list.append(float(ver["max_abs_diff_chunk"]))
        passed_list.append(bool(ver["passed"]))

    print(
        f"  [D4d] Distillation: R^2={np.mean(r2_list):.4f}+/-{np.std(r2_list, ddof=1):.4f}, "
        f"ov_u0={np.mean(rt_metrics['ov_u0']):.4f}, d_sub={np.mean(rt_metrics['delta_sub']):.4f}, "
        f"d_cone={np.mean(rt_metrics['delta_cone']):.4f}, d_func={np.mean(rt_metrics['delta_func']):.4f}, "
        f"comp={np.mean(rt_metrics['composite_c025']):.4f}, "
        f"fp64_stream_max={max(stream_diff_list):.2e}, fp64_chunk_max={max(chunk_diff_list):.2e}"
    )
    return {
        "distill_r2_per_seed": r2_list,
        "distill_r2_summary": _summarize(r2_list),
        "round_trip_ov_u0_per_seed": rt_metrics["ov_u0"],
        "round_trip_ov_u0_summary": _summarize(rt_metrics["ov_u0"]),
        "round_trip_delta_sub_per_seed": rt_metrics["delta_sub"],
        "round_trip_delta_sub_summary": _summarize(rt_metrics["delta_sub"]),
        "round_trip_delta_cone_per_seed": rt_metrics["delta_cone"],
        "round_trip_delta_cone_summary": _summarize(rt_metrics["delta_cone"]),
        "round_trip_delta_func_per_seed": rt_metrics["delta_func"],
        "round_trip_delta_func_summary": _summarize(rt_metrics["delta_func"]),
        "round_trip_composite_c025_per_seed": rt_metrics["composite_c025"],
        "round_trip_composite_c025_summary": _summarize(rt_metrics["composite_c025"]),
        "fp64_stream_max_diff_per_seed": stream_diff_list,
        "fp64_stream_max_diff_summary": _summarize(stream_diff_list),
        "fp64_chunk_max_diff_per_seed": chunk_diff_list,
        "fp64_chunk_max_diff_summary": _summarize(chunk_diff_list),
        "fp64_passed_count": int(sum(passed_list)),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = _get_device()
    print(f"=== Running D4 (N=5, RTX 4080: {torch.cuda.get_device_name(device)}) ===")
    d4a = run_d4a_fair_quotas()
    d4bc = run_d4bc_etf_lock_and_feedback(device)
    d4d = run_d4d_distillation(device)

    f_arm = d4bc["wd_sweep_and_lock"]["frozen_biasF_wd0.015"]
    u_arm = d4bc["wd_sweep_and_lock"]["unfrozen_biasT_wd0.015"]
    fb = d4bc["p_perp_feedback"]

    gates = {
        "seq_gs_starves_tail_le_005": bool(d4a["seq_gs_min_cap_summary"]["max"] <= 0.05),
        "water_filling_min_cap_ge_095_5of5": bool(d4a["water_filling_min_cap_summary"]["min"] >= 0.95),
        "frozen_intrusion_f32_lt_1e6_all": bool(f_arm["intrusion_summary"]["max"] < 1e-6),
        "frozen_intrusion_f64_algebraic_lt_1e12_all": bool(f_arm["intrusion_f64_algebraic_summary"]["max"] < 1e-12),
        "frozen_intrusion_lt_1e12_all": bool(f_arm["intrusion_summary"]["max"] < 1e-12),
        "frozen_core_drift_exact_zero_all": bool(f_arm["core_drift_fro_summary"]["max"] == 0.0),
        "frozen_core_leak_f32_lt_1e6_all": bool(f_arm["core_leak_summary"]["max"] < 1e-6),
        "frozen_core_leak_exact_zero_all": bool(f_arm["core_leak_summary"]["max"] < 1e-12),
        "frozen_d_cone_exact_zero_all": bool(f_arm["d_cone_summary"]["max"] < 1e-12),
        "unfrozen_core_leak_gt_010": bool(u_arm["core_leak_summary"]["mean"] > 0.10),
        "unfrozen_d_cone_gt_002": bool(u_arm["d_cone_summary"]["mean"] > 0.02),
        "p_perp_fb_ortho_lt_1e12_all": bool(fb["ortho_fro_summary"]["max"] < 1e-12),
        "p_perp_fb_ov_ge_090_all": bool(fb["ov_summary"]["min"] >= 0.90),
        "distill_r2_ge_092_all": bool(d4d["distill_r2_summary"]["min"] >= 0.92),
        "fp64_stream_lt_1e12_5of5": bool(d4d["fp64_passed_count"] == 5 and d4d["fp64_stream_max_diff_summary"]["max"] < 1e-12),
    }

    kill_reasons: List[str] = []
    if d4a["water_filling_min_cap_summary"]["mean"] < 0.90:
        kill_reasons.append(f"wf_min_cap={d4a['water_filling_min_cap_summary']['mean']:.4f} < 0.90")
    if f_arm["core_leak_summary"]["max"] > 1e-6:
        kill_reasons.append(f"frozen_core_leak={f_arm['core_leak_summary']['max']:.2e} > 1e-6")
    if fb["ortho_fro_summary"]["max"] >= 1e-10:
        kill_reasons.append(f"fb_ortho={fb['ortho_fro_summary']['max']:.2e} >= 1e-10")
    if d4d["fp64_stream_max_diff_summary"]["max"] >= 1e-12:
        kill_reasons.append(f"fp64_stream_diff={d4d['fp64_stream_max_diff_summary']['max']:.2e} >= 1e-12")

    if kill_reasons:
        verdict = "REFUTED"
    elif all(gates.values()):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    elapsed = float(time.perf_counter() - t0)
    payload = _json_safe(
        {
            "suite": "D4",
            "title": "Theorem U8 (Minimax Water-Filling Quotas, Zero-Leakage ETF Lock, P_perp Feedback & Single-Trunk Distillation)",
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
            "D4a_fair_quotas": d4a,
            "D4bc_etf_lock_and_feedback": d4bc,
            "D4d_distillation": d4d,
        }
    )
    smr.assert_finite_json(payload)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp_d4_u8_fair_quota_distill.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"=== D4 Finished: {verdict} in {elapsed:.1f}s -> results/v4_dynamical/{out_path.name} ===")
    for k, v in gates.items():
        if not v:
            print(f"  [GATE FAIL] {k}")


if __name__ == "__main__":
    main()
