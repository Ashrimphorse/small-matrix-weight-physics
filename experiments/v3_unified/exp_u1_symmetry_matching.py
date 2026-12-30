"""Pre-registered Experiment U1: Symmetry-Center Matching Law (Theorem U1).

Direction A unified verification on NVIDIA CUDA GPU (N = 10 seeds per cell):
  - Primary architecture: 5L ReLU MLP ([32, 32, 32, 32, 32, 1], bias=False)
    7 noise-symmetry rows (R2H_Mult, R2H_Skew, Shift_c1.5, AsymBias_0.5,
    AddShift_Mono, PhaseRot_SO2, Cyclic_Wrap2pi) x 7 quotient/continuous arms
    (sign_zero, median_sign, pairwise_rank, angular_sector_1bit [chirality],
     cyclic_parity_1bit, mse, huber_adapt_mad) + R3_Radial_Mult impossibility.
  - Cross-architecture replication: Pre-RMSNorm ResMLP (3 blocks, d_model=32,
    use_final_norm=True) on the canonical 5x5 core matrix + continuous rivals
    + R3_Radial_Mult control.

Guardrails:
  - Strict 3-way disjoint X_tr / X_few / X_va (verified via exact byte-key sets)
  - Train-only medians, MAD scales, and radial thresholds
  - Empirical Joint Bayes JB <= 0.55 verified on every seed
  - Strict two-sided Wilcoxon p_2 < 0.05 (no threshold edits, no sign flipping)
  - Strict JSON output (allow_nan=False) with zero personal paths
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
EXP_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
OUT_PATH = REPO_ROOT / "results" / "v3_unified" / "exp_u1_symmetry_matching.json"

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
TRAIN_STEPS = 1000
BATCH_SIZE = 256
LR = 3e-3
WD = 2e-2

MLP_REGIMES: Tuple[str, ...] = (
    "R2H_Mult",
    "R2H_Skew",
    "Shift_c1.5",
    "AsymBias_0.5",
    "AddShift_Mono",
    "PhaseRot_SO2",
    "Cyclic_Wrap2pi",
)
EXTENDED_MLP_REGIMES: Tuple[str, ...] = (
    "PerSampleShift",
    "NoisyFace_10pct",
)
RESMLP_REGIMES: Tuple[str, ...] = (
    "R2H_Mult",
    "Shift_c1.5",
    "AddShift_Mono",
    "PhaseRot_SO2",
    "Cyclic_Wrap2pi",
)
LOSS_ARMS: Tuple[str, ...] = (
    "sign_zero",
    "median_sign",
    "pairwise_rank",
    "angular_sector_1bit",
    "cyclic_parity_1bit",
    "mse",
    "huber_adapt_mad",
)
PHASEROT_4D_ARMS: Tuple[str, ...] = (
    "mse_4d",
    "huber_4d",
)
REGIME_TO_GEOM: Dict[str, str] = {
    "R2H_Mult": "multiplicative",
    "R2H_Skew": "multiplicative",
    "Shift_c1.5": "additive_shift_mult",
    "AsymBias_0.5": "additive_shift_mult",
    "AddShift_Mono": "additive_shift",
    "PhaseRot_SO2": "planar_phase",
    "Cyclic_Wrap2pi": "cyclic_phase",
    "NoisyFace_10pct": "multiplicative",
}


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


def _energy_frac(w: np.ndarray, basis: np.ndarray) -> float:
    denom = float(np.sum(w * w))
    if denom <= 1e-30:
        return 0.0
    p = w @ basis.T
    return float(np.sum(p * p) / denom)


def _rmsnorm_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def _make_model(arch: str, seed: int, d_out: int = 1) -> nn.Module:
    _set_seed(seed)
    if arch == "5L_ReLU_MLP":
        return smr.SmallMLP(
            dims=[D_IN, D_HID, D_HID, D_HID, D_HID, int(d_out)],
            activation="relu",
            bias=False,
        ).to(DEVICE)
    if arch == "PreRMSNorm_ResMLP":
        return smr.SmallResMLP(
            d_in=D_IN,
            d_model=D_HID,
            d_out=int(d_out),
            n_blocks=3,
            d_hidden=D_HID,
            activation="relu",
            bias=False,
            norm_affine=False,
            use_final_norm=True,
        ).to(DEVICE)
    raise ValueError(f"Unsupported architecture: {arch}")


def _get_w1(model: nn.Module, arch: str) -> np.ndarray:
    if arch == "5L_ReLU_MLP":
        return model.linears[0].weight.detach().double().cpu().numpy().copy()
    return model.in_proj.weight.detach().double().cpu().numpy().copy()


def _eval_fr_bnew(
    feat_few: np.ndarray,
    y_few: np.ndarray,
    feat_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    steps: int = 300,
) -> float:
    hf = torch.tensor(feat_few, dtype=torch.float32, device=DEVICE)
    hv = torch.tensor(feat_va, dtype=torch.float32, device=DEVICE)
    mu = hf.mean(dim=0, keepdim=True)
    sd = hf.std(dim=0, keepdim=True).clamp(min=1e-6)
    hf, hv = (hf - mu) / sd, (hv - mu) / sd
    yf = torch.tensor(y_few[:, None], dtype=torch.float32, device=DEVICE)
    _set_seed(seed + 8080)
    head = smr.SmallMLP(dims=[int(hf.shape[1]), 32, 1], activation="relu", bias=True).to(DEVICE)
    opt = torch.optim.AdamW(
        head.parameters(), lr=1e-2, weight_decay=1e-2, fused=(DEVICE.type == "cuda")
    )
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(head(hf), yf).backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        pred = (head(hv).squeeze(-1) > 0.0).cpu().numpy().astype(np.float64)
    return float(np.mean(pred == y_va))


def _make_noise_obs(
    x: np.ndarray,
    u0: np.ndarray,
    v_nuis: np.ndarray,
    regime: str,
    seed: int,
) -> np.ndarray:
    """Return 4-column observation matrix (y_a0, y_a1, y_b0, y_b1) per noise group."""
    rng = np.random.default_rng(seed)
    z = x @ u0.T
    nv = x @ v_nuis.T
    n = x.shape[0]
    f1 = z[:, 0] * z[:, 1] + z[:, 2] * z[:, 3]
    a_nuis = np.exp(1.2 * (nv[:, 0] + 0.7 * nv[:, 1]))
    xi_h = 1.0 + rng.pareto(1.25, size=n)

    if regime == "R2H_Mult":
        a1 = a_nuis * xi_h
        a2 = np.exp(1.2 * (-0.8 * nv[:, 0] + 1.1 * nv[:, 1])) * (1.0 + rng.pareto(1.25, size=n))
        a3 = np.exp(1.2 * (0.5 * nv[:, 0] - 1.0 * nv[:, 1])) * (1.0 + rng.pareto(1.25, size=n))
        a4 = np.exp(1.2 * (-1.1 * nv[:, 0] - 0.6 * nv[:, 1])) * (1.0 + rng.pareto(1.25, size=n))
        return np.column_stack([a1 * f1, a2 * z[:, 1], a3 * z[:, 2], a4 * z[:, 3]])
    if regime == "R2H_Skew":
        # Non-zero median concept under heavy multiplicative nuisance separates sign_zero from median_sign
        a1 = a_nuis * xi_h
        y0 = a1 * (f1 + 0.6)
        return np.column_stack([y0, z[:, 1], z[:, 2], z[:, 3]])
    if regime == "Shift_c1.5":
        y0 = a_nuis * f1 - 1.5
        return np.column_stack([y0, z[:, 1] - 1.5, z[:, 2] - 1.5, z[:, 3] - 1.5])
    if regime == "AsymBias_0.5":
        y0 = a_nuis * f1 + 0.5
        return np.column_stack([y0, z[:, 1] + 0.5, z[:, 2] + 0.5, z[:, 3] + 0.5])
    if regime == "AddShift_Mono":
        y0 = np.exp(0.8 * np.clip(f1, -4.0, 4.0)) + 1.5
        return np.column_stack([y0, z[:, 1] + 2.0, z[:, 2] + 2.0, z[:, 3] + 2.0])
    if regime == "PhaseRot_SO2":
        phi = math.pi * (nv[:, 0] + 0.7 * nv[:, 1])
        c, s = np.cos(phi), np.sin(phi)
        r_a = a_nuis * xi_h
        r_b = np.exp(1.2 * (-0.7 * nv[:, 0] + 1.0 * nv[:, 1])) * (1.0 + rng.pareto(1.25, size=n))
        ya0 = r_a * (c * z[:, 0] - s * z[:, 1])
        ya1 = r_a * (s * z[:, 0] + c * z[:, 1])
        yb0 = r_b * (c * z[:, 2] - s * z[:, 3])
        yb1 = r_b * (s * z[:, 2] + c * z[:, 3])
        return np.column_stack([ya0, ya1, yb0, yb1])
    if regime == "Cyclic_Wrap2pi":
        m_wrap = np.round(2.5 * nv[:, 0] + 1.5 * nv[:, 1])
        y0 = 1.2 * np.tanh(f1) + 2.0 * math.pi * m_wrap
        return np.column_stack([
            y0,
            z[:, 1] + 2.0 * math.pi * m_wrap,
            z[:, 2] + 2.0 * math.pi * m_wrap,
            z[:, 3] + 2.0 * math.pi * m_wrap,
        ])
    if regime == "PerSampleShift":
        # Genuine per-sample nuisance shift c(x_perp) nearly orthogonal to scale exponent
        # (0.8*1 - 1.1*0.7 = 0.03); breaks global-shift invariance of median_sign & pairwise_rank.
        c_perp = 2.5 * (0.8 * nv[:, 0] - 1.1 * nv[:, 1])
        y0 = a_nuis * f1 + c_perp
        return np.column_stack([y0, z[:, 1] + c_perp, z[:, 2] + c_perp, z[:, 3] + c_perp])
    if regime == "NoisyFace_10pct":
        # Heavy-tail R2H_Mult corruption PLUS ~10% random sign flips near the 0-face
        # (20% smallest |f1| samples flipped with p=0.5), so the matched quotient is noisy.
        a1 = a_nuis * xi_h
        y0 = a1 * f1
        thr_face = float(np.quantile(np.abs(f1), 0.20))
        near_face = np.abs(f1) <= thr_face
        flip = near_face & (rng.random(n) < 0.5)
        y0 = np.where(flip, -y0, y0)
        return np.column_stack([y0, z[:, 1], z[:, 2], z[:, 3]])
    raise ValueError(f"Unknown noise regime: {regime}")


def _train_arm(
    arch: str,
    x_tr_np: np.ndarray,
    y_obs: np.ndarray,
    arm: str,
    u0: np.ndarray,
    v_nuis: np.ndarray,
    x_few: np.ndarray,
    b_new_few: np.ndarray,
    x_va: np.ndarray,
    b_new_va: np.ndarray,
    seed: int,
    steps: int = TRAIN_STEPS,
) -> Dict[str, float]:
    is_4d = arm in PHASEROT_4D_ARMS
    model = _make_model(arch, seed, d_out=(4 if is_4d else 1))
    xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WD, fused=(DEVICE.type == "cuda")
    )
    rng = np.random.default_rng(seed + 3141)
    n_tr = int(xt.shape[0])
    y_scalar = y_obs[:, 0]
    mad_delta = None
    mad_deltas_4d = None

    if arm == "sign_zero":
        tgt = torch.tensor((y_scalar > 0.0).astype(np.float32)[:, None], device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(xt[idx]), tgt[idx]).backward()
            opt.step()
    elif arm == "median_sign":
        tgt_np = smr.median_sign_1bit_target(y_scalar)
        tgt = torch.tensor(np.asarray(tgt_np, dtype=np.float32)[:, None], device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(xt[idx]), tgt[idx]).backward()
            opt.step()
    elif arm == "pairwise_rank":
        ys_t = torch.tensor(y_scalar, dtype=torch.float32, device=DEVICE)
        for _ in range(steps):
            i1 = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            i2 = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            lbl = (ys_t[i1] > ys_t[i2]).float().unsqueeze(-1)
            opt.zero_grad(set_to_none=True)
            diff_logit = model(xt[i1]) - model(xt[i2])
            F.binary_cross_entropy_with_logits(diff_logit, lbl).backward()
            opt.step()
    elif arm == "angular_sector_1bit":
        tgt_np = smr.angular_sector_1bit_target(y_obs, mode="chirality")
        tgt = torch.tensor(np.asarray(tgt_np, dtype=np.float32)[:, None], device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(xt[idx]), tgt[idx]).backward()
            opt.step()
    elif arm == "cyclic_parity_1bit":
        # Continuous 2*pi*Z wrap-around: sin(2*pi*(y/pi)/2) == sin(y)
        tgt_np = smr.cyclic_parity_1bit_target(y_scalar / math.pi, modulus=2, harmonic=1, mode="sin_sign")
        tgt = torch.tensor(np.asarray(tgt_np, dtype=np.float32)[:, None], device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(xt[idx]), tgt[idx]).backward()
            opt.step()
    elif arm == "mse":
        tgt = torch.tensor(y_scalar.astype(np.float32)[:, None], device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xt[idx]), tgt[idx])
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
    elif arm == "huber_adapt_mad":
        mad_delta = float(smr.adaptive_mad_delta(y_scalar, c=1.345))
        tgt = torch.tensor(y_scalar.astype(np.float32)[:, None], device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            F.huber_loss(model(xt[idx]), tgt[idx], delta=mad_delta).backward()
            opt.step()
    elif arm == "mse_4d":
        tgt = torch.tensor(y_obs.astype(np.float32), device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xt[idx]), tgt[idx])
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
    elif arm == "huber_4d":
        mad_deltas_4d = [float(smr.adaptive_mad_delta(y_obs[:, j], c=1.345)) for j in range(4)]
        tgt = torch.tensor(y_obs.astype(np.float32), device=DEVICE)
        for _ in range(steps):
            idx = torch.tensor(rng.integers(0, n_tr, size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            out = model(xt[idx])
            loss = sum(F.huber_loss(out[:, j], tgt[idx, j], delta=mad_deltas_4d[j]) for j in range(4)) / 4.0
            loss.backward()
            opt.step()
    else:
        raise ValueError(f"Unknown arm: {arm}")

    w1 = _get_w1(model, arch)
    ov = float(smr.subspace_overlap_u0(w1, u0, r=R_CONCEPT))
    nl = _energy_frac(w1, v_nuis)
    if arch == "5L_ReLU_MLP":
        fr = _eval_fr_bnew(np.maximum(x_few @ w1.T, 0.0), b_new_few, np.maximum(x_va @ w1.T, 0.0), b_new_va, seed=seed)
    else:
        fr = _eval_fr_bnew(_rmsnorm_rows(x_few @ w1.T), b_new_few, _rmsnorm_rows(x_va @ w1.T), b_new_va, seed=seed)
    out = {"ov_U0": ov, "nuisLeak": nl, "FR_Bnew": fr}
    if mad_delta is not None:
        out["mad_delta_tr"] = mad_delta
    if mad_deltas_4d is not None:
        out["mad_deltas_4d_tr"] = mad_deltas_4d
    return out


def _run_radial_control(
    arch: str,
    ds_rad: Dict[str, Any],
    seed: int,
) -> Dict[str, float]:
    """R3_Radial_Mult impossibility control: sign_zero, pure_core_RMSNorm, clean radial_threshold_1bit."""
    x_tr_np = ds_rad["X_tr"]
    x_few_np = ds_rad["X_few"]
    x_va_np = ds_rad["X_va"]
    u0 = ds_rad["U0"]
    v_nuis = ds_rad["V_nuis"]
    z_tr = x_tr_np @ u0.T
    z_few = x_few_np @ u0.T
    z_va = x_va_np @ u0.T
    nv_tr = x_tr_np @ v_nuis.T
    rng = np.random.default_rng(seed + 1900)
    a_nuis = np.exp(1.2 * (nv_tr[:, 0] + 0.7 * nv_tr[:, 1])) * (1.0 + rng.pareto(1.25, size=x_tr_np.shape[0]))
    y_rad_mult = a_nuis * np.sum(z_tr * z_tr, axis=1)  # strictly > 0 everywhere!
    # Clean radial threshold defined strictly on training split median
    r2_tr = np.sum(z_tr * z_tr, axis=1)
    tau_med = float(np.median(r2_tr))
    b_rad_tr = (r2_tr > tau_med).astype(np.float32)
    b_rad_few = (np.sum(z_few * z_few, axis=1) > tau_med).astype(np.float32)
    b_rad_va = (np.sum(z_va * z_va, axis=1) > tau_med).astype(np.float32)

    xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(x_va_np, dtype=torch.float32, device=DEVICE)

    def _fit_bin(tgt_np: np.ndarray, offset: int) -> float:
        mod = _make_model(arch, seed + offset)
        yt = torch.tensor(tgt_np[:, None], dtype=torch.float32, device=DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=LR, weight_decay=WD, fused=(DEVICE.type == "cuda"))
        rng_b = np.random.default_rng(seed + offset + 55)
        for _ in range(TRAIN_STEPS):
            idx = torch.tensor(rng_b.integers(0, xt.shape[0], size=BATCH_SIZE), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(mod(xt[idx]), yt[idx]).backward()
            opt.step()
        mod.eval()
        with torch.no_grad():
            pred = (mod(xv).squeeze(-1) > 0.0).cpu().numpy().astype(np.float32)
        return float(np.mean(pred == b_rad_va))

    # 1. sign_zero on strictly positive multiplicative radial target (expected ~0.500 collapse)
    acc_sign_zero_mult = _fit_bin((y_rad_mult > 0.0).astype(np.float32), 201)
    # 2. Clean radial_threshold_1bit (expected >= 0.85)
    acc_radial_clean = _fit_bin(b_rad_tr, 301)
    # 3. Pure ETF core: RMSNorm (expected ~0.500) vs unnorm ReLU (degree-1 leak)
    w_etf = smr.compile_etf_core(u0, d_out=D_HID, seed=seed, target_norm="kaiming")
    pre_few = x_few_np @ w_etf.T
    pre_va = x_va_np @ w_etf.T
    acc_pure_rmsnorm = _eval_fr_bnew(_rmsnorm_rows(pre_few), b_rad_few, _rmsnorm_rows(pre_va), b_rad_va, seed=seed)
    acc_pure_unnorm = _eval_fr_bnew(np.maximum(pre_few, 0.0), b_rad_few, np.maximum(pre_va, 0.0), b_rad_va, seed=seed)
    # 4. Also check median_sign on multiplicative radial target (expected degraded vs clean)
    acc_med_mult = _fit_bin(np.asarray(smr.median_sign_1bit_target(y_rad_mult), dtype=np.float32), 401)
    return {
        "seed": int(seed),
        "tau_med_tr": tau_med,
        "sign_zero_mult_acc": acc_sign_zero_mult,
        "median_sign_mult_acc": acc_med_mult,
        "pure_core_rmsnorm_acc": acc_pure_rmsnorm,
        "pure_core_unnorm_acc": acc_pure_unnorm,
        "radial_threshold_clean_acc": acc_radial_clean,
    }


def _summarize_matrix(raw: Dict[str, Dict[str, List[Dict[str, float]]]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for reg, arm_map in raw.items():
        out[reg] = {}
        for arm, recs in arm_map.items():
            out[reg][arm] = {
                "ov_U0": common.summarize_array([r["ov_U0"] for r in recs]),
                "nuisLeak": common.summarize_array([r["nuisLeak"] for r in recs]),
                "FR_Bnew": common.summarize_array([r["FR_Bnew"] for r in recs]),
            }
    return out


def _evaluate_arch_tests(raw: Dict[str, Dict[str, List[Dict[str, float]]]], regimes: Sequence[str]) -> Dict[str, Any]:
    tests: Dict[str, Any] = {}

    def _vals(reg: str, arm: str, key: str) -> List[float]:
        return [float(r[key]) for r in raw[reg][arm]]

    def _pw(reg: str, a: str, b: str, key: str) -> Dict[str, Any]:
        return common.paired_wilcoxon_stats(_vals(reg, a, key), _vals(reg, b, key), direction=0)

    if "R2H_Mult" in regimes:
        tests["R2H_Mult"] = {
            "sign_vs_pairwise_nuis": _pw("R2H_Mult", "sign_zero", "pairwise_rank", "nuisLeak"),
            "sign_vs_mse_nuis": _pw("R2H_Mult", "sign_zero", "mse", "nuisLeak"),
            "sign_vs_huber_nuis": _pw("R2H_Mult", "sign_zero", "huber_adapt_mad", "nuisLeak"),
            "sign_vs_mse_ov": _pw("R2H_Mult", "sign_zero", "mse", "ov_U0"),
            "sign_vs_huber_ov": _pw("R2H_Mult", "sign_zero", "huber_adapt_mad", "ov_U0"),
        }
    if "R2H_Skew" in regimes:
        tests["R2H_Skew"] = {
            "sign_vs_median_ov": _pw("R2H_Skew", "sign_zero", "median_sign", "ov_U0"),
            "sign_vs_median_nuis": _pw("R2H_Skew", "sign_zero", "median_sign", "nuisLeak"),
            "sign_vs_mse_ov": _pw("R2H_Skew", "sign_zero", "mse", "ov_U0"),
            "sign_vs_huber_ov": _pw("R2H_Skew", "sign_zero", "huber_adapt_mad", "ov_U0"),
        }
    for sh_reg in ("Shift_c1.5", "AsymBias_0.5"):
        if sh_reg in regimes:
            tests[sh_reg] = {
                "median_vs_sign_ov": _pw(sh_reg, "median_sign", "sign_zero", "ov_U0"),
                "median_vs_mse_ov": _pw(sh_reg, "median_sign", "mse", "ov_U0"),
                "median_vs_huber_ov": _pw(sh_reg, "median_sign", "huber_adapt_mad", "ov_U0"),
                "median_vs_sign_nuis": _pw(sh_reg, "median_sign", "sign_zero", "nuisLeak"),
                "median_vs_pairwise_nuis": _pw(sh_reg, "median_sign", "pairwise_rank", "nuisLeak"),
                "pairwise_vs_sign_ov": _pw(sh_reg, "pairwise_rank", "sign_zero", "ov_U0"),
            }
    if "AddShift_Mono" in regimes:
        tests["AddShift_Mono"] = {
            "pairwise_vs_sign_ov": _pw("AddShift_Mono", "pairwise_rank", "sign_zero", "ov_U0"),
            "pairwise_vs_mse_ov": _pw("AddShift_Mono", "pairwise_rank", "mse", "ov_U0"),
            "pairwise_vs_huber_ov": _pw("AddShift_Mono", "pairwise_rank", "huber_adapt_mad", "ov_U0"),
        }
    if "PhaseRot_SO2" in regimes:
        ph_tests = {
            f"angular_vs_{r}_ov": _pw("PhaseRot_SO2", "angular_sector_1bit", r, "ov_U0")
            for r in LOSS_ARMS if r != "angular_sector_1bit"
        }
        for r4 in PHASEROT_4D_ARMS:
            if r4 in raw["PhaseRot_SO2"]:
                ph_tests[f"angular_vs_{r4}_ov"] = _pw("PhaseRot_SO2", "angular_sector_1bit", r4, "ov_U0")
                ph_tests[f"angular_vs_{r4}_nuis"] = _pw("PhaseRot_SO2", "angular_sector_1bit", r4, "nuisLeak")
        tests["PhaseRot_SO2"] = ph_tests
    if "Cyclic_Wrap2pi" in regimes:
        tests["Cyclic_Wrap2pi"] = {
            f"cyclic_vs_{r}_ov": _pw("Cyclic_Wrap2pi", "cyclic_parity_1bit", r, "ov_U0")
            for r in LOSS_ARMS if r != "cyclic_parity_1bit"
        }
    if "PerSampleShift" in regimes and "PerSampleShift" in raw:
        ps_tests: Dict[str, Any] = {
            "median_vs_sign_ov": _pw("PerSampleShift", "median_sign", "sign_zero", "ov_U0"),
            "median_vs_mse_ov": _pw("PerSampleShift", "median_sign", "mse", "ov_U0"),
            "median_vs_huber_ov": _pw("PerSampleShift", "median_sign", "huber_adapt_mad", "ov_U0"),
            "pairwise_vs_mse_ov": _pw("PerSampleShift", "pairwise_rank", "mse", "ov_U0"),
            "pairwise_vs_huber_ov": _pw("PerSampleShift", "pairwise_rank", "huber_adapt_mad", "ov_U0"),
        }
        if "Shift_c1.5" in raw:
            ps_tests["median_persample_vs_global_nuis"] = common.paired_wilcoxon_stats(
                _vals("PerSampleShift", "median_sign", "nuisLeak"),
                _vals("Shift_c1.5", "median_sign", "nuisLeak"),
                direction=0,
            )
            ps_tests["median_persample_vs_global_ov"] = common.paired_wilcoxon_stats(
                _vals("PerSampleShift", "median_sign", "ov_U0"),
                _vals("Shift_c1.5", "median_sign", "ov_U0"),
                direction=0,
            )
        if "AddShift_Mono" in raw:
            ps_tests["pairwise_persample_vs_global_nuis"] = common.paired_wilcoxon_stats(
                _vals("PerSampleShift", "pairwise_rank", "nuisLeak"),
                _vals("AddShift_Mono", "pairwise_rank", "nuisLeak"),
                direction=0,
            )
        tests["PerSampleShift"] = ps_tests
    if "NoisyFace_10pct" in regimes and "NoisyFace_10pct" in raw:
        tests["NoisyFace_10pct"] = {
            "sign_vs_median_ov": _pw("NoisyFace_10pct", "sign_zero", "median_sign", "ov_U0"),
            "sign_vs_median_nuis": _pw("NoisyFace_10pct", "sign_zero", "median_sign", "nuisLeak"),
            "sign_vs_pairwise_ov": _pw("NoisyFace_10pct", "sign_zero", "pairwise_rank", "ov_U0"),
            "sign_vs_pairwise_nuis": _pw("NoisyFace_10pct", "sign_zero", "pairwise_rank", "nuisLeak"),
            "sign_vs_mse_ov": _pw("NoisyFace_10pct", "sign_zero", "mse", "ov_U0"),
            "sign_vs_mse_nuis": _pw("NoisyFace_10pct", "sign_zero", "mse", "nuisLeak"),
            "sign_vs_huber_ov": _pw("NoisyFace_10pct", "sign_zero", "huber_adapt_mad", "ov_U0"),
            "sign_vs_huber_nuis": _pw("NoisyFace_10pct", "sign_zero", "huber_adapt_mad", "nuisLeak"),
        }
    return tests


def _apply_holm_u1(mlp_tests: Dict[str, Any], res_tests: Dict[str, Any]) -> Dict[str, Any]:
    """Apply step-down Holm-Bonferroni correction across all paired Wilcoxon tests in U1."""
    p_map: Dict[str, float] = {}
    for arch_label, tdict in (("mlp_5l", mlp_tests), ("resmlp", res_tests)):
        for reg, sub in tdict.items():
            for tname, rec in sub.items():
                p_map[f"{arch_label}.{reg}.{tname}"] = rec["p_paired"]
    adj = common.holm_bonferroni(p_map)
    for arch_label, tdict in (("mlp_5l", mlp_tests), ("resmlp", res_tests)):
        for reg, sub in tdict.items():
            for tname, rec in sub.items():
                rec["p_holm"] = adj[f"{arch_label}.{reg}.{tname}"]
    n_tot = len(adj)
    n_lt05 = sum(1 for v in adj.values() if v is not None and v < 0.05)
    n_lt01 = sum(1 for v in adj.values() if v is not None and v < 0.01)
    return {
        "n_tests_total": n_tot,
        "n_p_holm_lt_0.05": n_lt05,
        "n_p_holm_lt_0.01": n_lt01,
        "adjusted_p_values": adj,
    }


def _check_u1_gates(
    mlp_sum: Dict[str, Any],
    mlp_tests: Dict[str, Any],
    rad_sum: Dict[str, Any],
) -> Dict[str, Any]:
    def _ov(reg: str, arm: str) -> float:
        return float(mlp_sum[reg][arm]["ov_U0"]["mean"])

    def _nl(reg: str, arm: str) -> float:
        return float(mlp_sum[reg][arm]["nuisLeak"]["mean"])

    # Exact §4.3 pre-registered checks on 5L ReLU MLP
    c_r2h = (
        _ov("R2H_Mult", "sign_zero") >= 0.95
        and _nl("R2H_Mult", "sign_zero") <= 0.05
        and _nl("R2H_Mult", "sign_zero") <= _nl("R2H_Mult", "pairwise_rank") / 3.0
        and _nl("R2H_Mult", "sign_zero") <= _nl("R2H_Mult", "mse") / 3.0
        and _nl("R2H_Mult", "sign_zero") <= _nl("R2H_Mult", "huber_adapt_mad") / 3.0
        and mlp_tests["R2H_Mult"]["sign_vs_pairwise_nuis"]["p_paired"] < 0.005
        and mlp_tests["R2H_Mult"]["sign_vs_mse_nuis"]["p_paired"] < 0.005
        and mlp_tests["R2H_Mult"]["sign_vs_huber_nuis"]["p_paired"] < 0.005
        and _ov("R2H_Skew", "sign_zero") > _ov("R2H_Skew", "median_sign")
        and _nl("R2H_Skew", "sign_zero") < _nl("R2H_Skew", "median_sign")
        and mlp_tests["R2H_Skew"]["sign_vs_median_ov"]["p_paired"] < 0.01
        and mlp_tests["R2H_Skew"]["sign_vs_median_nuis"]["p_paired"] < 0.01
    )

    c_shift = True
    for sh_reg in ("Shift_c1.5", "AsymBias_0.5"):
        ok_r = (
            _ov(sh_reg, "median_sign") >= 0.95
            and _nl(sh_reg, "median_sign") <= 0.05
            and (_ov(sh_reg, "median_sign") - _ov(sh_reg, "sign_zero")) >= 0.15
            and (_ov(sh_reg, "median_sign") - _ov(sh_reg, "mse")) >= 0.15
            and (_ov(sh_reg, "median_sign") - _ov(sh_reg, "huber_adapt_mad")) >= 0.15
            and _nl(sh_reg, "median_sign") <= _nl(sh_reg, "sign_zero") / 3.0
            and _nl(sh_reg, "median_sign") <= _nl(sh_reg, "pairwise_rank") / 3.0
            and (_ov(sh_reg, "pairwise_rank") - _ov(sh_reg, "sign_zero")) >= 0.12
            and mlp_tests[sh_reg]["median_vs_sign_ov"]["p_paired"] < 0.005
            and mlp_tests[sh_reg]["median_vs_mse_ov"]["p_paired"] < 0.005
            and mlp_tests[sh_reg]["median_vs_huber_ov"]["p_paired"] < 0.005
            and mlp_tests[sh_reg]["median_vs_sign_nuis"]["p_paired"] < 0.005
            and mlp_tests[sh_reg]["median_vs_pairwise_nuis"]["p_paired"] < 0.005
            and mlp_tests[sh_reg]["pairwise_vs_sign_ov"]["p_paired"] < 0.005
        )
        c_shift = c_shift and ok_r

    c_mono = (
        _ov("AddShift_Mono", "pairwise_rank") >= 0.98
        and _nl("AddShift_Mono", "pairwise_rank") <= 0.05
        and _ov("AddShift_Mono", "sign_zero") <= 0.25
        and mlp_tests["AddShift_Mono"]["pairwise_vs_sign_ov"]["p_paired"] < 0.005
        and mlp_tests["AddShift_Mono"]["pairwise_vs_mse_ov"]["p_paired"] < 0.005
        and mlp_tests["AddShift_Mono"]["pairwise_vs_huber_ov"]["p_paired"] < 0.005
    )

    c_so2 = (
        _ov("PhaseRot_SO2", "angular_sector_1bit") >= 0.95
        and _nl("PhaseRot_SO2", "angular_sector_1bit") <= 0.05
        and all(
            (_ov("PhaseRot_SO2", "angular_sector_1bit") - _ov("PhaseRot_SO2", r)) >= 0.60
            and mlp_tests["PhaseRot_SO2"][f"angular_vs_{r}_ov"]["p_paired"] < 0.005
            for r in LOSS_ARMS if r != "angular_sector_1bit"
        )
    )

    c_cyc = (
        _ov("Cyclic_Wrap2pi", "cyclic_parity_1bit") >= 0.95
        and _nl("Cyclic_Wrap2pi", "cyclic_parity_1bit") <= 0.05
        and all(
            (_ov("Cyclic_Wrap2pi", "cyclic_parity_1bit") - _ov("Cyclic_Wrap2pi", r)) >= 0.20
            and mlp_tests["Cyclic_Wrap2pi"][f"cyclic_vs_{r}_ov"]["p_paired"] < 0.005
            for r in LOSS_ARMS if r != "cyclic_parity_1bit"
        )
    )

    sz_rad = float(rad_sum["sign_zero_mult_acc"]["mean"])
    rm_rad = float(rad_sum["pure_core_rmsnorm_acc"]["mean"])
    cl_rad = float(rad_sum["radial_threshold_clean_acc"]["mean"])
    c_radial = (0.47 <= sz_rad <= 0.53) and (0.47 <= rm_rad <= 0.53) and (cl_rad >= 0.85)

    # Exact §4.3 KILL (REFUTE) gate
    canon_pairs = [
        ("R2H_Mult", "sign_zero"),
        ("AddShift_Mono", "pairwise_rank"),
        ("PhaseRot_SO2", "angular_sector_1bit"),
        ("Cyclic_Wrap2pi", "cyclic_parity_1bit"),
    ]
    kill_reasons: List[str] = []
    for reg, m_arm in canon_pairs:
        if _ov(reg, m_arm) < 0.85:
            kill_reasons.append(f"{reg}:{m_arm}_ov_lt_0.85")
        t_key = {
            "R2H_Mult": ("sign_vs_mse_ov", "sign_vs_huber_ov"),
            "AddShift_Mono": ("pairwise_vs_mse_ov", "pairwise_vs_huber_ov"),
            "PhaseRot_SO2": ("angular_vs_mse_ov", "angular_vs_huber_adapt_mad_ov"),
            "Cyclic_Wrap2pi": ("cyclic_vs_mse_ov", "cyclic_vs_huber_adapt_mad_ov"),
        }[reg]
        for tk in t_key:
            if mlp_tests[reg][tk]["p_paired"] >= 0.05 or mlp_tests[reg][tk]["diff_mean"] <= 0.0:
                kill_reasons.append(f"{reg}:{tk}_not_sig")
    if sz_rad > 0.56:
        kill_reasons.append("radial:sign_zero_gt_0.56")
    if rm_rad > 0.56:
        kill_reasons.append("radial:pure_core_rmsnorm_gt_0.56")

    kill_triggered = len(kill_reasons) > 0
    if kill_triggered:
        verdict = "REFUTED"
    elif all((c_r2h, c_shift, c_mono, c_so2, c_cyc, c_radial)):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    return {
        "verdict": verdict,
        "kill_triggered": kill_triggered,
        "kill_reasons": kill_reasons,
        "checks": {
            "r2h_and_skew": bool(c_r2h),
            "shift_and_asymbias_median_sign": bool(c_shift),
            "addshift_mono_pairwise_rank": bool(c_mono),
            "phaserot_so2_chirality": bool(c_so2),
            "cyclic_wrap2pi_parity": bool(c_cyc),
            "radial_impossibility_control": bool(c_radial),
        },
    }


def _measure_noisy_face_flip_rate(x_tr: np.ndarray, u0: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    z = x_tr @ u0.T
    f1 = z[:, 0] * z[:, 1] + z[:, 2] * z[:, 3]
    thr_face = float(np.quantile(np.abs(f1), 0.20))
    near_face = np.abs(f1) <= thr_face
    flip = near_face & (rng.random(x_tr.shape[0]) < 0.5)
    return float(np.mean(flip))


def _check_audit_closures(mlp_sum: Dict[str, Any], res_sum: Dict[str, Any], mlp_tests: Dict[str, Any], res_tests: Dict[str, Any]) -> Dict[str, Any]:
    pr_mlp_4d_ok = all(
        mlp_tests["PhaseRot_SO2"][f"angular_vs_{r4}_ov"]["p_holm"] < 0.01
        and mlp_tests["PhaseRot_SO2"][f"angular_vs_{r4}_ov"]["diff_mean"] > 0.0
        for r4 in PHASEROT_4D_ARMS
    )
    pr_res_4d_ok = all(
        res_tests["PhaseRot_SO2"][f"angular_vs_{r4}_ov"]["p_holm"] < 0.01
        and res_tests["PhaseRot_SO2"][f"angular_vs_{r4}_ov"]["diff_mean"] > 0.0
        for r4 in PHASEROT_4D_ARMS
    )
    ps_med_leaks = (
        mlp_sum["PerSampleShift"]["median_sign"]["nuisLeak"]["mean"] > 0.05
        and mlp_tests["PerSampleShift"]["median_persample_vs_global_nuis"]["p_holm"] < 0.01
        and mlp_tests["PerSampleShift"]["median_persample_vs_global_nuis"]["diff_mean"] > 0.0
    )
    ps_pw_leaks = (
        mlp_sum["PerSampleShift"]["pairwise_rank"]["nuisLeak"]["mean"] > 0.05
        and mlp_tests["PerSampleShift"]["pairwise_persample_vs_global_nuis"]["p_holm"] < 0.01
        and mlp_tests["PerSampleShift"]["pairwise_persample_vs_global_nuis"]["diff_mean"] > 0.0
    )
    nf_beats_cont = all(
        mlp_tests["NoisyFace_10pct"][k]["p_holm"] < 0.01
        and mlp_tests["NoisyFace_10pct"][k]["diff_mean"] > 0.0
        for k in ("sign_vs_mse_ov", "sign_vs_huber_ov")
    ) and all(
        mlp_tests["NoisyFace_10pct"][k]["p_holm"] < 0.01
        and mlp_tests["NoisyFace_10pct"][k]["diff_mean"] < 0.0
        for k in ("sign_vs_mse_nuis", "sign_vs_huber_nuis")
    )
    return {
        "phaserot_4d_rivals_beaten_mlp": bool(pr_mlp_4d_ok),
        "phaserot_4d_rivals_beaten_resmlp": bool(pr_res_4d_ok),
        "persampleshift_median_leaks_as_predicted": bool(ps_med_leaks),
        "persampleshift_pairwise_leaks_as_predicted": bool(ps_pw_leaks),
        "noisyface_10pct_sign_zero_beats_continuous": bool(nf_beats_cont),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment U1: Symmetry-Center Matching Law")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Preserve existing 7x7 MLP + 5x7 ResMLP + Radial raw arrays and run only PhaseRot_SO2 4D rivals, PerSampleShift, and NoisyFace_10pct.",
    )
    args = parser.parse_args()

    t0 = time.time()
    mode_str = "INCREMENTAL" if args.incremental else "FULL"
    print(f"=== Experiment U1 ({mode_str}): Symmetry-Center Matching Law on {DEVICE} (N={N_SEEDS}) | smr v{smr.__version__} ===")

    selector_map = {reg: smr.select_onebit_quotient(geom) for reg, geom in REGIME_TO_GEOM.items()}
    selector_map["PerSampleShift"] = {
        "noise_geometry": "per_sample_shift",
        "quotient": None,
        "feasible": False,
        "note": "Per-sample orthogonal nuisance shift c(x_perp) lies outside Theorem U1(3)(ii)-(iii) global-shift scope.",
    }
    print("  select_onebit_quotient mapping:", {k: v["quotient"] for k, v in selector_map.items()})

    prev_elapsed = 0.0
    noisy_face_flip_rates: List[float] = []

    if args.incremental and OUT_PATH.exists():
        with OUT_PATH.open("r", encoding="utf-8") as f:
            prev = json.load(f)
        for k, v in (
            ("n_seeds", N_SEEDS), ("d_in", D_IN), ("d_hid", D_HID),
            ("r_concept", R_CONCEPT), ("n_tr", N_TR), ("n_few", N_FEW),
            ("n_va", N_VA), ("train_steps", TRAIN_STEPS),
        ):
            assert prev["meta"][k] == v, f"Incremental mismatch on meta[{k}]: {prev['meta'][k]} != {v}"
        raw_mlp = prev["mlp_5l"]["raw_records"]
        raw_res = prev["resmlp_replication"]["raw_records"]
        rad_mlp_recs = prev["mlp_5l"]["radial_control_records"]
        rad_res_recs = prev["resmlp_replication"]["radial_control_records"]
        jb_logs = prev["jb_logs"]
        prev_elapsed = float(prev.get("elapsed_sec", 0.0))

        for reg in EXTENDED_MLP_REGIMES:
            raw_mlp[reg] = {a: [] for a in LOSS_ARMS}
        for a4 in PHASEROT_4D_ARMS:
            raw_mlp["PhaseRot_SO2"][a4] = []
            raw_res["PhaseRot_SO2"][a4] = []

        for sd in range(N_SEEDS):
            ts = time.time()
            ds = smr.generate_primitive1_dataset(
                n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
                regime="R0_Clean", seed=sd, verify_jb=True, jb_max=0.55,
            )
            _assert_three_way_disjoint(ds["X_tr"], ds["X_few"], ds["X_va"])

            # 1) PhaseRot_SO2 4D continuous baselines (both 5L MLP & ResMLP)
            y_ph = _make_noise_obs(ds["X_tr"], ds["U0"], ds["V_nuis"], "PhaseRot_SO2", seed=500 + sd)
            for a4 in PHASEROT_4D_ARMS:
                raw_mlp["PhaseRot_SO2"][a4].append(
                    _train_arm(
                        "5L_ReLU_MLP", ds["X_tr"], y_ph, a4, ds["U0"], ds["V_nuis"],
                        ds["X_few"], ds["splits"]["few"]["b_new"],
                        ds["X_va"], ds["splits"]["va"]["b_new"],
                        seed=100 * sd + 1,
                    )
                )
                raw_res["PhaseRot_SO2"][a4].append(
                    _train_arm(
                        "PreRMSNorm_ResMLP", ds["X_tr"], y_ph, a4, ds["U0"], ds["V_nuis"],
                        ds["X_few"], ds["splits"]["few"]["b_new"],
                        ds["X_va"], ds["splits"]["va"]["b_new"],
                        seed=100 * sd + 2,
                    )
                )

            # 2) Extended 5L MLP regimes: PerSampleShift & NoisyFace_10pct
            for reg in EXTENDED_MLP_REGIMES:
                y_obs = _make_noise_obs(ds["X_tr"], ds["U0"], ds["V_nuis"], reg, seed=500 + sd)
                if reg == "NoisyFace_10pct":
                    # Mirror exact RNG draw order used in _make_noise_obs to log flip rate
                    rng_f = np.random.default_rng(500 + sd)
                    _ = rng_f.pareto(1.25, size=ds["X_tr"].shape[0])
                    z_tr = ds["X_tr"] @ ds["U0"].T
                    f1_tr = z_tr[:, 0] * z_tr[:, 1] + z_tr[:, 2] * z_tr[:, 3]
                    thr_f = float(np.quantile(np.abs(f1_tr), 0.20))
                    fl_rate = float(np.mean((np.abs(f1_tr) <= thr_f) & (rng_f.random(ds["X_tr"].shape[0]) < 0.5)))
                    noisy_face_flip_rates.append(fl_rate)
                for arm in LOSS_ARMS:
                    raw_mlp[reg][arm].append(
                        _train_arm(
                            "5L_ReLU_MLP", ds["X_tr"], y_obs, arm, ds["U0"], ds["V_nuis"],
                            ds["X_few"], ds["splits"]["few"]["b_new"],
                            ds["X_va"], ds["splits"]["va"]["b_new"],
                            seed=100 * sd + 1,
                        )
                    )
            print(f"  [U1-inc] seed={sd}/{N_SEEDS - 1} done in {time.time() - ts:.1f}s")
    else:
        raw_mlp = {r: {a: [] for a in LOSS_ARMS} for r in MLP_REGIMES + EXTENDED_MLP_REGIMES}
        for a4 in PHASEROT_4D_ARMS:
            raw_mlp["PhaseRot_SO2"][a4] = []
        raw_res = {r: {a: [] for a in LOSS_ARMS} for r in RESMLP_REGIMES}
        for a4 in PHASEROT_4D_ARMS:
            raw_res["PhaseRot_SO2"][a4] = []
        rad_mlp_recs = []
        rad_res_recs = []
        jb_logs = []

        for sd in range(N_SEEDS):
            ts = time.time()
            ds = smr.generate_primitive1_dataset(
                n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
                regime="R0_Clean", seed=sd, verify_jb=True, jb_max=0.55,
            )
            _assert_three_way_disjoint(ds["X_tr"], ds["X_few"], ds["X_va"])
            jb_logs.append({
                "seed": int(sd),
                "jb_tr": float(ds["jb_bnew_given_bsrc_tr"]),
                "jb_va": float(ds["jb_bnew_given_bsrc_va"]),
            })

            for reg in MLP_REGIMES + EXTENDED_MLP_REGIMES:
                y_obs = _make_noise_obs(ds["X_tr"], ds["U0"], ds["V_nuis"], reg, seed=500 + sd)
                if reg == "NoisyFace_10pct":
                    rng_f = np.random.default_rng(500 + sd)
                    _ = rng_f.pareto(1.25, size=ds["X_tr"].shape[0])
                    z_tr = ds["X_tr"] @ ds["U0"].T
                    f1_tr = z_tr[:, 0] * z_tr[:, 1] + z_tr[:, 2] * z_tr[:, 3]
                    thr_f = float(np.quantile(np.abs(f1_tr), 0.20))
                    fl_rate = float(np.mean((np.abs(f1_tr) <= thr_f) & (rng_f.random(ds["X_tr"].shape[0]) < 0.5)))
                    noisy_face_flip_rates.append(fl_rate)
                arms_here = LOSS_ARMS + PHASEROT_4D_ARMS if reg == "PhaseRot_SO2" else LOSS_ARMS
                for arm in arms_here:
                    raw_mlp[reg][arm].append(
                        _train_arm(
                            "5L_ReLU_MLP", ds["X_tr"], y_obs, arm, ds["U0"], ds["V_nuis"],
                            ds["X_few"], ds["splits"]["few"]["b_new"],
                            ds["X_va"], ds["splits"]["va"]["b_new"],
                            seed=100 * sd + 1,
                        )
                    )

            rad_mlp_recs.append(_run_radial_control("5L_ReLU_MLP", ds, seed=sd))

            for reg in RESMLP_REGIMES:
                y_obs = _make_noise_obs(ds["X_tr"], ds["U0"], ds["V_nuis"], reg, seed=500 + sd)
                arms_here = LOSS_ARMS + PHASEROT_4D_ARMS if reg == "PhaseRot_SO2" else LOSS_ARMS
                for arm in arms_here:
                    raw_res[reg][arm].append(
                        _train_arm(
                            "PreRMSNorm_ResMLP", ds["X_tr"], y_obs, arm, ds["U0"], ds["V_nuis"],
                            ds["X_few"], ds["splits"]["few"]["b_new"],
                            ds["X_va"], ds["splits"]["va"]["b_new"],
                            seed=100 * sd + 2,
                        )
                    )

            rad_res_recs.append(_run_radial_control("PreRMSNorm_ResMLP", ds, seed=sd))
            print(f"  [U1] seed={sd}/{N_SEEDS - 1} done in {time.time() - ts:.1f}s (JB_tr={jb_logs[-1]['jb_tr']:.3f}, JB_va={jb_logs[-1]['jb_va']:.3f})")

    mlp_sum = _summarize_matrix(raw_mlp)
    res_sum = _summarize_matrix(raw_res)
    mlp_tests = _evaluate_arch_tests(raw_mlp, MLP_REGIMES + EXTENDED_MLP_REGIMES)
    res_tests = _evaluate_arch_tests(raw_res, RESMLP_REGIMES)
    holm_info = _apply_holm_u1(mlp_tests, res_tests)

    rad_keys = ("sign_zero_mult_acc", "median_sign_mult_acc", "pure_core_rmsnorm_acc", "pure_core_unnorm_acc", "radial_threshold_clean_acc")
    rad_mlp_sum = {k: common.summarize_array([r[k] for r in rad_mlp_recs]) for k in rad_keys}
    rad_res_sum = {k: common.summarize_array([r[k] for r in rad_res_recs]) for k in rad_keys}

    gate = _check_u1_gates(mlp_sum, mlp_tests, rad_mlp_sum)
    audit_closures = _check_audit_closures(mlp_sum, res_sum, mlp_tests, res_tests)

    print("\n--- U1 Primary 5L ReLU MLP (ov_U0 / nuisLeak) ---")
    for reg in MLP_REGIMES + EXTENDED_MLP_REGIMES:
        arms_p = LOSS_ARMS + PHASEROT_4D_ARMS if reg == "PhaseRot_SO2" else LOSS_ARMS
        row_str = " | ".join(
            f"{a[:7]}={mlp_sum[reg][a]['ov_U0']['mean']:.3f}/{mlp_sum[reg][a]['nuisLeak']['mean']:.3f}"
            for a in arms_p
        )
        print(f"  {reg:<16s}: {row_str}")
    print(f"  NoisyFace emp flip rate mean={np.mean(noisy_face_flip_rates):.4f}")
    print("\n--- U1 PhaseRot_SO2 ResMLP 4D Check ---")
    print(
        "  "
        + " | ".join(
            f"{a}={res_sum['PhaseRot_SO2'][a]['ov_U0']['mean']:.3f}/{res_sum['PhaseRot_SO2'][a]['nuisLeak']['mean']:.3f}"
            for a in ("angular_sector_1bit", "mse", "huber_adapt_mad", "mse_4d", "huber_4d")
        )
    )
    print(f"  Holm-Bonferroni: {holm_info['n_p_holm_lt_0.05']}/{holm_info['n_tests_total']} < 0.05, {holm_info['n_p_holm_lt_0.01']}/{holm_info['n_tests_total']} < 0.01")
    print(f"  Audit closures: {audit_closures}")
    run_elapsed = float(time.time() - t0)
    print(f"\n[U1] Verdict={gate['verdict']} | checks={gate['checks']} | kills={gate['kill_reasons']} | run_elapsed={run_elapsed:.1f}s")

    payload = {
        "criterion": "U1",
        "title": "Symmetry-Center Matching Law (Theorem U1: Noise Geometry x 1-Bit Quotient Matrix + 4D PhaseRot + PerSampleShift + NoisyFace + Radial)",
        "verdict": gate["verdict"],
        "kill_triggered": gate["kill_triggered"],
        "kill_reasons": gate["kill_reasons"],
        "checks": gate["checks"],
        "audit_closure_checks": audit_closures,
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "small_matrix_rmt_version": smr.__version__,
        "elapsed_sec": float(prev_elapsed + run_elapsed if args.incremental else run_elapsed),
        "incremental_update_elapsed_sec": run_elapsed if args.incremental else None,
        "meta": {
            "n_seeds": N_SEEDS,
            "d_in": D_IN,
            "d_hid": D_HID,
            "r_concept": R_CONCEPT,
            "n_tr": N_TR,
            "n_few": N_FEW,
            "n_va": N_VA,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "wd": WD,
            "three_way_disjoint_verified": True,
            "max_jb_tr": float(max(r["jb_tr"] for r in jb_logs)),
            "max_jb_va": float(max(r["jb_va"] for r in jb_logs)),
            "selector_map": selector_map,
            "noisy_face_10pct_empirical_flip_rate": common.summarize_array(noisy_face_flip_rates),
            "exact_quotient_identities_note": (
                "By exact algebra on matched seeds, Shift_c1.5 & AsymBias_0.5 differ only by a global constant shift "
                "(-1.5 vs +0.5), giving identical median_sign & pairwise_rank targets; R2H_Mult (sign_zero) and "
                "Cyclic_Wrap2pi (cyclic_parity_1bit) reduce to the identical binary target 1[f1>0]. "
                "These clean diagonal cells illustrate exact invariance algebra; NoisyFace_10pct tests noisy boundary labels."
            ),
            "radial_construction_note": (
                "sign_zero_mult trains on constant all-ones labels (y>0 everywhere) and pure_core_rmsnorm is a "
                "deterministic ETF+RMSNorm radial-invariant map; both are construction sanity checks rather than learning effects."
            ),
            "phaserot_4d_note": (
                "Original 6 rivals observed only y_obs[:,0] (2 of 4 coordinates). Added mse_4d and huber_4d observe "
                "all 4 columns [ya0, ya1, yb0, yb1], matching angular_sector_1bit(chirality)'s 4D observation vector."
            ),
        },
        "jb_logs": jb_logs,
        "holm_bonferroni_all_u1": holm_info,
        "mlp_5l": {
            "regimes": list(MLP_REGIMES),
            "extended_regimes": list(EXTENDED_MLP_REGIMES),
            "arms": list(LOSS_ARMS),
            "phaserot_4d_arms": list(PHASEROT_4D_ARMS),
            "summary": mlp_sum,
            "tests_two_sided": mlp_tests,
            "radial_control_summary": rad_mlp_sum,
            "radial_control_records": rad_mlp_recs,
            "raw_records": raw_mlp,
        },
        "resmlp_replication": {
            "regimes": list(RESMLP_REGIMES),
            "arms": list(LOSS_ARMS),
            "phaserot_4d_arms": list(PHASEROT_4D_ARMS),
            "summary": res_sum,
            "tests_two_sided": res_tests,
            "radial_control_summary": rad_res_sum,
            "radial_control_records": rad_res_recs,
            "raw_records": raw_res,
        },
    }
    common.save_json_strict(str(OUT_PATH), payload)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
