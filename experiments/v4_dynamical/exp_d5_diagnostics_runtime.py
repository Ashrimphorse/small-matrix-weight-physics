"""D5 (N=5, RTX 4080): Diagnostics & Runtime Tooling (Per-Head VJP, HealthProbe, Chunked SP, Zero-SciPy Parity).

Lightweight prototype verification suite for small-matrix-weight-physics v1.1.0.
Outputs results/v4_dynamical/exp_d5_diagnostics_runtime.json (strict allow_nan=False).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import stats
from scipy.special import betainc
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
        raise RuntimeError("CUDA GPU is required for D5 verification.")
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


class _TwoHeadMaskingModel(nn.Module):
    """Head 0: high-variance linear (20x); Head 1: low-variance quadratic nonlinear (0.4x)."""

    def __init__(self, u_dirs: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("w0", torch.tensor(u_dirs[0], dtype=torch.float64))
        self.register_buffer("u1", torch.tensor(u_dirs[1:5], dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = 20.0 * (x @ self.w0).unsqueeze(-1)
        z = x @ self.u1.T
        y1 = 0.4 * (z[:, 0:1] * z[:, 1:2] + z[:, 2:3] * z[:, 3:4])
        return torch.cat([y0, y1], dim=-1)


def run_d5a_per_head_vjp(device: torch.device) -> Dict[str, Any]:
    pooled_fnl, pooled_dwh = [], []
    h0_fnl, h0_dwh = [], []
    h1_fnl, h1_dwh = [], []
    for seed in SEEDS:
        u_dirs = smr.sample_orthonormal_basis(5, 16, seed=3000 + seed)
        mdl = _TwoHeadMaskingModel(u_dirs).to(device).eval()
        p_res = smr.fast_vjp_m4_bending(
            mdl, d_in=16, n_probes=4096, n_vjp_dirs=2, seed=seed, device=device, dtype="float64", per_head=False
        )
        ph_res = smr.fast_vjp_m4_bending(
            mdl, d_in=16, n_probes=4096, n_vjp_dirs=1, seed=seed, device=device, dtype="float64", per_head=True
        )
        pooled_fnl.append(float(p_res["F_NL"]))
        pooled_dwh.append(float(p_res["dirichlet_wh"]))
        m0, m1 = ph_res["per_head_metrics"]
        h0_fnl.append(float(m0["F_NL"]))
        h0_dwh.append(float(m0["dirichlet_wh"]))
        h1_fnl.append(float(m1["F_NL"]))
        h1_dwh.append(float(m1["dirichlet_wh"]))

    print(
        f"  [D5a] Pooled: F_NL={np.mean(pooled_fnl):.4f}, D_WH={np.mean(pooled_dwh):.4f} | "
        f"Head0: F_NL={np.mean(h0_fnl):.4f}, D_WH={np.mean(h0_dwh):.4f} | "
        f"Head1: F_NL={np.mean(h1_fnl):.4f}, D_WH={np.mean(h1_dwh):.4f}"
    )
    return {
        "pooled_fnl_per_seed": pooled_fnl,
        "pooled_fnl_summary": _summarize(pooled_fnl),
        "pooled_dwh_per_seed": pooled_dwh,
        "pooled_dwh_summary": _summarize(pooled_dwh),
        "head0_fnl_per_seed": h0_fnl,
        "head0_fnl_summary": _summarize(h0_fnl),
        "head0_dwh_per_seed": h0_dwh,
        "head0_dwh_summary": _summarize(h0_dwh),
        "head1_fnl_per_seed": h1_fnl,
        "head1_fnl_summary": _summarize(h1_fnl),
        "head1_dwh_per_seed": h1_dwh,
        "head1_dwh_summary": _summarize(h1_dwh),
        "head1_vs_pooled_fnl": _compare_paired(h1_fnl, pooled_fnl, "gt"),
        "head1_vs_pooled_dwh": _compare_paired(h1_dwh, pooled_dwh, "gt"),
    }


def run_d5b_health_probe(device: torch.device) -> Dict[str, Any]:
    """TrainingHealthProbe TPR on unstable detached-BN arm vs FPR on centered diff_bn arm."""
    d_in, r, d_core = 32, 8, 32
    n_tr, n_va = 4096, 1024
    steps = 1200

    unstable_alerts_per_seed: List[List[str]] = []
    stable_alerts_per_seed: List[List[str]] = []
    unstable_flagged: List[bool] = []
    stable_flagged: List[bool] = []

    for seed in SEEDS:
        torch.manual_seed(3200 + seed)
        rng = np.random.default_rng(3200 + seed)
        u0 = smr.sample_orthonormal_basis(r, d_in, seed=3210 + seed)
        x_tr = rng.standard_normal((n_tr, d_in))
        x_va = rng.standard_normal((n_va, d_in))
        z_tr = x_tr @ u0.T
        f_tr = z_tr[:, 0] * z_tr[:, 1] + z_tr[:, 2] * z_tr[:, 3] + 0.8 * z_tr[:, 4] - 0.6 * z_tr[:, 5]
        y_tr = (f_tr + 2.0 + 0.5 * rng.standard_normal(n_tr)).astype(np.float32)
        xt = torch.tensor(x_tr, dtype=torch.float32, device=device)
        yt = torch.tensor(y_tr[:, None], dtype=torch.float32, device=device)
        xv = torch.tensor(x_va, dtype=torch.float32, device=device)

        for arm_label, is_centered, norm_mode in [
            ("unstable_detached_bn", False, "detached_bn"),
            ("stable_centered_diff_bn", True, "diff_bn"),
        ]:
            torch.manual_seed(3300 + seed)
            block = smr.CenteredETFBlock(
                u0, d_core=d_core, d_perp=0, center_relu=is_centered, norm_mode=norm_mode,
                freeze_etf=True, use_etf_bias=False, target_norm="kaiming", seed=seed
            ).to(device)
            mix = nn.Linear(d_core, d_core, bias=True).to(device)
            nn.init.eye_(mix.weight)
            nn.init.zeros_(mix.bias)
            head = nn.Sequential(nn.Linear(d_core, 32, bias=False), nn.GELU(), nn.Linear(32, 1, bias=False)).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": [mix.weight, head[0].weight, head[2].weight], "weight_decay": 2e-2},
                    {"params": [mix.bias], "weight_decay": 0.0},
                ],
                lr=5e-2,
            )
            probe = smr.TrainingHealthProbe(mu_warn=5.0, pr_min=3.5, pr_drop_frac=0.5, dead_relu_warn=0.5)
            gen = torch.Generator(device=device)
            gen.manual_seed(3400 + seed)
            seen_alerts = set()
            for step in range(steps + 1):
                idx = torch.randint(0, n_tr, (256,), generator=gen, device=device)
                h_n = block._apply_norm(mix(block.forward_core_pre(xt[idx])))
                loss = F.mse_loss(head(h_n), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % 200 == 0:
                    with torch.no_grad():
                        hp_v = mix(block.forward_core_pre(xv)).cpu().numpy()
                    rec = probe.update(step, hp_v, loss=float(loss.item()))
                    seen_alerts.update(rec["alerts"])

            if arm_label == "unstable_detached_bn":
                unstable_alerts_per_seed.append(sorted(seen_alerts))
                unstable_flagged.append(len(seen_alerts) > 0)
            else:
                stable_alerts_per_seed.append(sorted(seen_alerts))
                stable_flagged.append(len(seen_alerts) > 0)

    tpr = float(np.mean(unstable_flagged))
    fpr = float(np.mean(stable_flagged))
    print(f"  [D5b] TrainingHealthProbe: TPR={tpr:.2f} ({sum(unstable_flagged)}/5), FPR={fpr:.2f} ({sum(stable_flagged)}/5)")
    return {
        "tpr": tpr,
        "fpr": fpr,
        "unstable_flagged_per_seed": unstable_flagged,
        "unstable_alerts_per_seed": unstable_alerts_per_seed,
        "stable_flagged_per_seed": stable_flagged,
        "stable_alerts_per_seed": stable_alerts_per_seed,
    }


def run_d5c_chunked_scratchpad_vram(device: torch.device) -> Dict[str, Any]:
    """Chunked MultiModelOutlineScratchpad.encode(..., chunk_size=2048) with allow_tf32=False."""
    d_in_c, d_hid_c, n_big, chunk_size = 32, 64, 65536, 2048
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    full_mbs, chunk_mbs, savings_pcts, max_diffs, rel_max_diffs, y_max_abs_list = [], [], [], [], [], []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for seed in SEEDS:
            torch.manual_seed(3600 + seed)
            srcs = [smr.SmallMLP((d_in_c, d_hid_c, d_hid_c, 1), activation="relu", bias=False) for _ in range(3)]
            comp = smr.compile_multimodel_outline_scratchpad(
                srcs, d_hid=d_hid_c, r_res=32, w2_svd_rank=24, n_probes=512, r_out_fallback=8, seed=seed, device=str(device)
            )
            sp = comp["model"].eval()
            gen = torch.Generator(device=device)
            gen.manual_seed(3700 + seed)
            x_big = torch.randn((n_big, d_in_c), generator=gen, device=device, dtype=torch.float32)

            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                y_full = sp.encode(x_big)
            torch.cuda.synchronize(device)
            peak_full = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                y_chunk = sp.encode(x_big, chunk_size=chunk_size)
            torch.cuda.synchronize(device)
            peak_chunk = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

            diff = float((y_full - y_chunk).abs().max().item())
            y_max_abs = float(y_full.abs().max().item())
            rel_diff = float(diff / max(y_max_abs, 1e-12))
            sav = float(100.0 * (peak_full - peak_chunk) / max(peak_full, 1e-12))
            full_mbs.append(peak_full)
            chunk_mbs.append(peak_chunk)
            savings_pcts.append(sav)
            max_diffs.append(diff)
            rel_max_diffs.append(rel_diff)
            y_max_abs_list.append(y_max_abs)
            del y_full, y_chunk, x_big, sp, comp
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    print(
        f"  [D5c] Chunked SP (N={n_big}, chunk={chunk_size}, tf32=False): "
        f"full={np.mean(full_mbs):.1f} MB -> chunk={np.mean(chunk_mbs):.1f} MB "
        f"({np.mean(savings_pcts):.1f}% savings), abs_diff={max(max_diffs):.2e}, "
        f"rel_diff={max(rel_max_diffs):.2e} (|y|_max={np.mean(y_max_abs_list):.2f})"
    )
    return {
        "n_probes": n_big,
        "chunk_size": chunk_size,
        "allow_tf32": False,
        "peak_full_mb_per_seed": full_mbs,
        "peak_full_mb_summary": _summarize(full_mbs),
        "peak_chunk_mb_per_seed": chunk_mbs,
        "peak_chunk_mb_summary": _summarize(chunk_mbs),
        "savings_pct_per_seed": savings_pcts,
        "savings_pct_summary": _summarize(savings_pcts),
        "max_diff_per_seed": max_diffs,
        "max_diff_summary": _summarize(max_diffs),
        "y_max_abs_per_seed": y_max_abs_list,
        "rel_max_diff_per_seed": rel_max_diffs,
        "rel_max_diff_summary": _summarize(rel_max_diffs),
        "chunk_vs_full_vram_comparison": _compare_paired(chunk_mbs, full_mbs, "lt"),
    }


def run_d5d_runtime_parity_and_isolation() -> Dict[str, Any]:
    """Zero-SciPy stats parity, subprocess zero-torch/zero-scipy check, and 3L d=64 FP64 recurrent streaming."""
    beta_errs, t_one_errs, t_pair_errs, t_welch_errs, mw_exact_errs, mw_tie_errs = [], [], [], [], [], []
    gru_pt_np_diffs, gru_stream_diffs, gru_chunk_diffs = [], [], []
    rnn_pt_np_diffs, rnn_stream_diffs, rnn_chunk_diffs = [], [], []

    beta_points = [(0.5, 5.0, 0.2), (2.5, 10.0, 0.65), (15.0, 0.5, 0.92), (4.5, 4.5, 0.5)]
    for seed in SEEDS:
        rng = np.random.default_rng(3800 + seed)
        b_err = max(abs(rt.reg_incomplete_beta(a, b, x) - float(betainc(a, b, x))) for a, b, x in beta_points)
        beta_errs.append(float(b_err))

        x1 = rng.normal(0.5, 1.2, size=10)
        x2 = rng.normal(-0.1, 0.8, size=12)
        x2p = rng.normal(0.1, 0.9, size=10)
        t_one_errs.append(abs(rt.student_t_test(x1)["p_two_sided"] - float(stats.ttest_1samp(x1, 0.0).pvalue)))
        t_pair_errs.append(abs(rt.student_t_test(x1, x2p, paired=True)["p_two_sided"] - float(stats.ttest_rel(x1, x2p).pvalue)))
        t_welch_errs.append(abs(rt.student_t_test(x1, x2)["p_two_sided"] - float(stats.ttest_ind(x1, x2, equal_var=False).pvalue)))

        mw_exact_errs.append(
            abs(rt.mann_whitney_u(x1, x2, method="exact")["p_two_sided"] - float(stats.mannwhitneyu(x1, x2, method="exact").pvalue))
        )
        xt1 = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 5.0]) + 0.0 * seed
        xt2 = np.array([2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0])
        mw_tie_errs.append(
            abs(
                rt.mann_whitney_u(xt1, xt2, continuity=True, method="asymptotic")["p_two_sided"]
                - float(stats.mannwhitneyu(xt1, xt2, use_continuity=True, method="asymptotic").pvalue)
            )
        )

        # 3-layer d=64 SmallRecurrentTrunk -> NumpyFP64RecurrentTrunk streaming equivalence
        x_seq = rng.normal(size=(3, 16, 16))
        for cell in ("gru", "rnn"):
            torch.manual_seed(3900 + seed)
            trunk = smr.SmallRecurrentTrunk(16, 64, n_layers=3, d_out=8, cell=cell).double().eval()
            with torch.no_grad():
                y_pt = trunk(torch.from_numpy(x_seq)).numpy()
            sd_np = {k: v.detach().cpu().numpy() for k, v in trunk.state_dict().items()}
            np_trunk = rt.NumpyFP64RecurrentTrunk.from_state_dict_numpy(sd_np, cell=cell)
            pt_np_diff = float(np.max(np.abs(np_trunk.forward(x_seq) - y_pt)))
            ver = rt.verify_streaming_fp64_equivalence(np_trunk, x_seq, split_points=[3, 8, 12], atol=1e-12)
            if cell == "gru":
                gru_pt_np_diffs.append(pt_np_diff)
                gru_stream_diffs.append(float(ver["max_abs_diff_stream"]))
                gru_chunk_diffs.append(float(ver["max_abs_diff_chunk"]))
            else:
                rnn_pt_np_diffs.append(pt_np_diff)
                rnn_stream_diffs.append(float(ver["max_abs_diff_stream"]))
                rnn_chunk_diffs.append(float(ver["max_abs_diff_chunk"]))

    # Subprocess zero-torch/zero-scipy isolation check (both blocked & clean import)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    proc_blocked = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; sys.modules['torch']=None; sys.modules['scipy']=None; "
            "import small_matrix_rmt.runtime as rt; import numpy as np; "
            "p = rt.reg_incomplete_beta(2.5, 10.0, 0.65); assert 0.0 < p < 1.0; "
            "print(f'BLOCKED_OK p={p:.12f}')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    proc_clean = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import small_matrix_rmt.runtime as rt; "
            "assert 'torch' not in sys.modules and 'scipy' not in sys.modules; "
            "print('CLEAN_OK torch=False scipy=False')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    max_stat_err = float(
        max(
            max(beta_errs), max(t_one_errs), max(t_pair_errs), max(t_welch_errs), max(mw_exact_errs), max(mw_tie_errs)
        )
    )
    max_fp64_stream = float(max(max(gru_stream_diffs), max(rnn_stream_diffs)))
    max_fp64_chunk = float(max(max(gru_chunk_diffs), max(rnn_chunk_diffs)))
    print(
        f"  [D5d] Runtime parity max_err={max_stat_err:.2e}, "
        f"FP64 3L d=64 stream_max={max_fp64_stream:.2e}, "
        f"subproc_rc=({proc_blocked.returncode},{proc_clean.returncode})"
    )
    return {
        "scipy_parity": {
            "betainc_max_err_per_seed": beta_errs,
            "t_one_sample_max_err_per_seed": t_one_errs,
            "t_paired_max_err_per_seed": t_pair_errs,
            "t_welch_max_err_per_seed": t_welch_errs,
            "mw_exact_max_err_per_seed": mw_exact_errs,
            "mw_tie_asymp_max_err_per_seed": mw_tie_errs,
            "overall_max_err": max_stat_err,
        },
        "subprocess_isolation": {
            "blocked_returncode": int(proc_blocked.returncode),
            "blocked_stdout": proc_blocked.stdout.strip(),
            "clean_returncode": int(proc_clean.returncode),
            "clean_stdout": proc_clean.stdout.strip(),
            "torch_loaded": False if proc_clean.returncode == 0 else True,
            "scipy_loaded": False if proc_clean.returncode == 0 else True,
        },
        "fp64_recurrent_3l_d64": {
            "gru_pt_vs_np_max_diff_per_seed": gru_pt_np_diffs,
            "gru_stream_max_diff_per_seed": gru_stream_diffs,
            "gru_chunk_max_diff_per_seed": gru_chunk_diffs,
            "rnn_pt_vs_np_max_diff_per_seed": rnn_pt_np_diffs,
            "rnn_stream_max_diff_per_seed": rnn_stream_diffs,
            "rnn_chunk_max_diff_per_seed": rnn_chunk_diffs,
            "overall_max_stream_diff": max_fp64_stream,
            "overall_max_chunk_diff": max_fp64_chunk,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    device = _get_device()
    print(f"=== Running D5 (N=5, RTX 4080: {torch.cuda.get_device_name(device)}) ===")
    d5a = run_d5a_per_head_vjp(device)
    d5b = run_d5b_health_probe(device)
    d5c = run_d5c_chunked_scratchpad_vram(device)
    d5d = run_d5d_runtime_parity_and_isolation()

    gates = {
        "pooled_vjp_fnl_lt_005_all": bool(d5a["pooled_fnl_summary"]["max"] < 0.05),
        "per_head_h1_fnl_ge_090_all": bool(d5a["head1_fnl_summary"]["min"] >= 0.90),
        "per_head_h1_dwh_ge_200_all": bool(d5a["head1_dwh_summary"]["min"] >= 2.0),
        "health_probe_tpr_100pct": bool(d5b["tpr"] == 1.0),
        "health_probe_fpr_0pct": bool(d5b["fpr"] == 0.0),
        "chunked_vram_savings_ge_30pct": bool(d5c["savings_pct_summary"]["mean"] >= 30.0),
        "chunked_max_diff_lt_1e6_all": bool(d5c["max_diff_summary"]["max"] < 1e-6),
        "chunked_rel_max_diff_lt_1e6_all": bool(d5c["rel_max_diff_summary"]["max"] < 1e-6),
        "runtime_scipy_parity_lt_1e10": bool(d5d["scipy_parity"]["overall_max_err"] < 1e-10),
        "runtime_fp64_recurrent_stream_lt_1e12": bool(d5d["fp64_recurrent_3l_d64"]["overall_max_stream_diff"] < 1e-12),
        "runtime_subprocess_zero_torch_scipy_ok": bool(
            d5d["subprocess_isolation"]["blocked_returncode"] == 0
            and d5d["subprocess_isolation"]["clean_returncode"] == 0
        ),
    }

    kill_reasons: List[str] = []
    if d5a["head1_fnl_summary"]["min"] < 0.90:
        kill_reasons.append(f"head1_fnl_min={d5a['head1_fnl_summary']['min']:.4f} < 0.90")
    if d5c["savings_pct_summary"]["mean"] <= 0.0:
        kill_reasons.append("chunked_vram_no_reduction")
    if d5c["max_diff_summary"]["max"] >= 1e-5:
        kill_reasons.append(f"chunked_max_diff={d5c['max_diff_summary']['max']:.2e} >= 1e-5")
    if d5d["scipy_parity"]["overall_max_err"] >= 1e-9:
        kill_reasons.append(f"runtime_parity_err={d5d['scipy_parity']['overall_max_err']:.2e} >= 1e-9")

    if kill_reasons:
        verdict = "REFUTED"
    elif all(gates.values()):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    elapsed = float(time.perf_counter() - t0)
    payload = _json_safe(
        {
            "suite": "D5",
            "title": "Diagnostics & Runtime Tooling (Per-Head VJP, TrainingHealthProbe, Chunked Scratchpad & Zero-SciPy Parity)",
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
            "D5a_per_head_vjp": d5a,
            "D5b_health_probe": d5b,
            "D5c_chunked_scratchpad": d5c,
            "D5d_runtime_parity": d5d,
        }
    )
    smr.assert_finite_json(payload)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp_d5_diagnostics_runtime.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"=== D5 Finished: {verdict} in {elapsed:.1f}s -> results/v4_dynamical/{out_path.name} ===")
    for k, v in gates.items():
        if not v:
            print(f"  [GATE FAIL] {k}")


if __name__ == "__main__":
    main()
