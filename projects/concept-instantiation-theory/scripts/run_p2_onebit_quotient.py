# Archival provenance script: exact Stage 2 experiment script referencing original sprint module names
# (ci_operators / concept_extraction; packaged standalone as concept_instantiation v0.1.0 in ../src/).
"""Stage 2 Experiment P2: 1-Bit Scale-Quotient Denoiser & Impossibility Boundaries.

Implements pre-registered P2 from stage1_theory.md §7.2 and stage1_critique.md §4:
  - 5L ReLU MLP & Pre-RMSNorm ResMLP (d_hid=32, N=10 seeds).
  - Regimes: R0_Clean, R1_IID_HeavyTail (Pareto mu=1.25), R2_NuisMod,
             R2H_NuisMod_Heavy, Shift_c1.5, AsymBias_0.5, and R3_Radial.
  - Compares 1bit_bce against ALL baselines: mse, huber_fixed, huber_adapt_mad,
    l1, trimmed_mse, rank_norm, log_sign, and tanh_5 (fitting rank_norm quantiles
    and huber_adapt_mad MAD scale STRICTLY on X_tr — zero evaluation leakage!).
  - Logs ov_U0, nuisLeak, perpLeak, sigE, signVal, FR_Bnew, and JB <= 0.55.
  - R3_Radial logs sign(||z||^2), pure-core RMSNorm(W_etf x), unnorm W_etf x,
    impure trained RMSNorm(W1_1bit x), ResMLP skip-stream leak, k=1 halfspace,
    and continuous Huber on centered ||z||^2 - tau_med_tr.

Domain scope: 100% domain-neutral mathematical deep learning physics.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import concept_extraction as ce
import ci_operators as ci

assert "small_matrix_rmt" not in sys.modules, "Forbidden dependency small_matrix_rmt loaded!"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = _THIS_DIR / "results"
OUT_PATH = RESULTS_DIR / "p2_onebit_quotient.json"

N_SEEDS = 10
D_IN = 32
R_CONCEPT = 4
D_HID = 32
N_TR = 4000
N_FEW = 500
N_VA = 2000

MAIN_REGIMES = (
    "R0_Clean",
    "R1_IID_HeavyTail",
    "R2_NuisMod",
    "R2H_NuisMod_Heavy",
    "Shift_c1.5",
    "AsymBias_0.5",
)
LOSS_ARMS = (
    "1bit_bce",
    "mse",
    "huber_fixed",
    "huber_adapt_mad",
    "l1",
    "trimmed_mse",
    "rank_norm",
    "log_sign",
    "tanh_5",
)
LINEAR_AMP_BASELINES = ("mse", "huber_fixed", "huber_adapt_mad", "l1", "trimmed_mse")
COMPRESSED_BASELINES = ("rank_norm", "log_sign")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_model(arch: str, seed: int) -> nn.Module:
    _set_seed(seed)
    if arch == "5L_ReLU_MLP":
        return ce.SmallMLP(dims=[D_IN, D_HID, D_HID, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
    if arch == "PreRMSNorm_ResMLP":
        return ce.SmallResMLP(
            d_in=D_IN, d_model=D_HID, d_out=1, n_blocks=3, d_hidden=D_HID,
            activation="relu", bias=False, norm_affine=False, use_final_norm=False,
        ).to(DEVICE)
    raise ValueError(f"Unknown arch {arch!r}")


def _get_w1(model: nn.Module) -> np.ndarray:
    if isinstance(model, ce.SmallResMLP):
        return model.in_proj.weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return model.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()


def _energy_frac(w: np.ndarray, basis: np.ndarray) -> float:
    denom = float(np.sum(w * w))
    if denom <= 1e-30:
        return 0.0
    p = w @ basis.T
    return float(np.sum(p * p) / denom)


def _adamw(params, lr: float, wd: float, betas=(0.9, 0.999)) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas, fused=(DEVICE.type == "cuda"))


def _eval_frozen_readout(
    feat_few_np: np.ndarray,
    y_few_np: np.ndarray,
    feat_va_np: np.ndarray,
    y_va_np: np.ndarray,
    seed: int,
    steps: int = 350,
    lr: float = 1e-2,
) -> float:
    d_feat = feat_few_np.shape[1]
    hf = torch.tensor(feat_few_np, dtype=torch.float32, device=DEVICE)
    hv = torch.tensor(feat_va_np, dtype=torch.float32, device=DEVICE)
    mu = hf.mean(dim=0, keepdim=True)
    sd = hf.std(dim=0, keepdim=True).clamp(min=1e-6)
    hf = (hf - mu) / sd
    hv = (hv - mu) / sd
    yf = torch.tensor(y_few_np[:, None], dtype=torch.float32, device=DEVICE)

    _set_seed(seed + 8080)
    head = ce.SmallMLP(dims=[d_feat, 32, 1], activation="relu", bias=True).to(DEVICE)
    opt = _adamw(head.parameters(), lr=lr, wd=1e-2)
    head.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(hf), yf)
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        pred = (head(hv).squeeze(-1) > 0.0).cpu().numpy().astype(np.float64)
    return float(np.mean(pred == y_va_np))


def _rmsnorm_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    ms = np.mean(x * x, axis=1, keepdims=True)
    return x / np.sqrt(ms + eps)


def _train_loss_arm(
    arch: str,
    loss_arm: str,
    ds: Dict[str, Any],
    seed: int,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 3e-3,
    wd: float = 2e-2,
) -> Dict[str, Any]:
    model = _make_model(arch, seed)
    x_tr_np = ds["splits"]["tr"]["X"]
    y_tr_np = ds["splits"]["tr"]["y"]
    b_obs_tr = ds["splits"]["tr"]["b_obs"]
    x_few_np = ds["splits"]["few"]["X"]
    x_va_np = ds["splits"]["va"]["X"]
    b_src_va = ds["splits"]["va"]["b_src"]

    # Zero-leakage train-only target transforms / scales
    mad_delta = None
    if loss_arm == "1bit_bce":
        tgt_tr_np = b_obs_tr
    elif loss_arm == "rank_norm":
        tgt_tr_np = ci.rank_norm_transform(y_tr_np, mode="gaussian")
    elif loss_arm == "log_sign":
        tgt_tr_np = ci.log_sign_transform(y_tr_np, eps=0.1)
    elif loss_arm == "tanh_5":
        tgt_tr_np = np.tanh(5.0 * y_tr_np)
    elif loss_arm == "huber_adapt_mad":
        mad_delta = ci.adaptive_mad_delta(y_tr_np, c=1.345)
        tgt_tr_np = y_tr_np
    else:
        tgt_tr_np = y_tr_np

    x_tr = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
    tgt_tr = torch.tensor(tgt_tr_np[:, None], dtype=torch.float32, device=DEVICE)
    x_va = torch.tensor(x_va_np, dtype=torch.float32, device=DEVICE)

    opt = _adamw(model.parameters(), lr=lr, wd=wd)
    rng_b = np.random.default_rng(seed + 3141)
    n_tr = x_tr.shape[0]
    batch_idx_all = torch.tensor(rng_b.integers(0, n_tr, size=(steps, batch_size)), dtype=torch.long, device=DEVICE)
    needs_clip = loss_arm in ("mse", "trimmed_mse")
    model.train()
    for st in range(steps):
        idx = batch_idx_all[st]
        opt.zero_grad(set_to_none=True)
        out = model(x_tr[idx])
        yt = tgt_tr[idx]
        if loss_arm == "1bit_bce":
            loss = F.binary_cross_entropy_with_logits(out, yt)
        elif loss_arm in ("mse", "rank_norm", "log_sign", "tanh_5"):
            loss = F.mse_loss(out, yt)
        elif loss_arm == "huber_fixed":
            loss = ci.huber_loss(out, yt, delta=1.0)
        elif loss_arm == "huber_adapt_mad":
            loss = ci.huber_loss(out, yt, delta=float(mad_delta))
        elif loss_arm == "l1":
            loss = F.l1_loss(out, yt)
        elif loss_arm == "trimmed_mse":
            loss = ci.trimmed_mse_loss(out, yt, trim_frac=0.05)
        else:
            raise ValueError(loss_arm)
        if st % 200 == 199 and not torch.isfinite(loss):
            break
        loss.backward()
        if needs_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        pred_va = model(x_va).squeeze(-1).cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(pred_va)):
        sign_val = 0.5
    else:
        sign_val = float(np.mean((pred_va > 0.0).astype(np.float64) == b_src_va))

    w1 = _get_w1(model)
    ov = ci.subspace_overlap_u0(w1, ds["U0"], r=R_CONCEPT)
    nuis_leak = _energy_frac(w1, ds["V_nuis"])
    sig_e = _energy_frac(w1, ds["U0"])
    perp_leak = float(max(0.0, 1.0 - sig_e))

    feat_few = np.maximum(x_few_np @ w1.T, 0.0)
    feat_va = np.maximum(x_va_np @ w1.T, 0.0)
    fr_bnew = _eval_frozen_readout(
        feat_few, ds["splits"]["few"]["b_new"],
        feat_va, ds["splits"]["va"]["b_new"], seed=seed,
    )

    out_rec = {
        "seed": int(seed),
        "ov_U0": float(ov),
        "nuisLeak": float(nuis_leak),
        "perpLeak": float(perp_leak),
        "sigE": float(sig_e),
        "signVal": float(sign_val),
        "FR_Bnew": float(fr_bnew),
        "w1_norm": float(np.linalg.norm(w1, "fro")),
    }
    if mad_delta is not None:
        out_rec["mad_delta_tr"] = float(mad_delta)
    return out_rec, w1


def _run_radial_impossibility(seed: int, ds_rad: Dict[str, Any], ds_clean: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate R3_Radial exact impossibility boundaries + Honest Surprise #3 checks."""
    x_tr_np = ds_rad["splits"]["tr"]["X"]
    x_few_np = ds_rad["splits"]["few"]["X"]
    x_va_np = ds_rad["splits"]["va"]["X"]
    b_rad_few = ds_rad["splits"]["few"]["b_rad"]
    b_rad_va = ds_rad["splits"]["va"]["b_rad"]
    y_rad_cent_tr = ds_rad["splits"]["tr"]["y_rad_centered"]
    b_rad_pos_tr = ds_rad["splits"]["tr"]["b_rad_pos_sign"]
    b_rad_tr = ds_rad["splits"]["tr"]["b_rad"]
    u0 = ds_rad["U0"]

    def _train_direct(arch: str, tgt_np: np.ndarray, mode: str, steps: int = 1200) -> Tuple[float, np.ndarray]:
        model = _make_model(arch, seed + 200)
        xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
        yt = torch.tensor(tgt_np[:, None], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(x_va_np, dtype=torch.float32, device=DEVICE)
        opt = _adamw(model.parameters(), lr=3e-3, wd=2e-2)
        rng_b = np.random.default_rng(seed + 909)
        idx_all = torch.tensor(rng_b.integers(0, xt.shape[0], size=(steps, 256)), dtype=torch.long, device=DEVICE)
        for st in range(steps):
            idx = idx_all[st]
            opt.zero_grad(set_to_none=True)
            out = model(xt[idx])
            if mode == "bce":
                loss = F.binary_cross_entropy_with_logits(out, yt[idx])
            elif mode == "huber":
                loss = ci.huber_loss(out, yt[idx], delta=1.0)
            else:
                raise ValueError(mode)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = (model(xv).squeeze(-1) > 0.0).cpu().numpy().astype(np.float64)
        return float(np.mean(pv == b_rad_va)), _get_w1(model)

    # 1. Strictly positive radial sign(||z||^2) -> exact 0.500 collapse
    acc_pos_sign, _ = _train_direct("5L_ReLU_MLP", b_rad_pos_tr, "bce")
    # 2. Continuous Huber on centered ||z||^2 - tau_med_tr (strong radial ceiling)
    acc_huber_cent, w1_hub = _train_direct("5L_ReLU_MLP", y_rad_cent_tr, "huber")
    # 3. Centered 1-bit sign(||z||^2 - tau_med_tr) (informational control)
    acc_bce_cent, _ = _train_direct("5L_ReLU_MLP", b_rad_tr, "bce")
    # 4. Pure ETF core: RMSNorm(W_etf x) (exact 50% wall!) vs unnorm ReLU(W_etf x) (degree-1 leak!)
    w_etf = ce.compile_etf_core(u0, d_out=D_HID, seed=seed, target_norm="kaiming")
    pre_few = x_few_np @ w_etf.T
    pre_va = x_va_np @ w_etf.T
    acc_etf_rmsnorm = _eval_frozen_readout(
        _rmsnorm_rows(pre_few), b_rad_few, _rmsnorm_rows(pre_va), b_rad_va, seed=seed
    )
    acc_etf_unnorm = _eval_frozen_readout(
        np.maximum(pre_few, 0.0), b_rad_few, np.maximum(pre_va, 0.0), b_rad_va, seed=seed
    )
    # 5. Impure trained 1-bit W1 under RMSNorm (Honest Surprise #3 ratio leak!)
    _, w1_1bit = _train_loss_arm("5L_ReLU_MLP", "1bit_bce", ds_clean, seed=seed, steps=1200)
    imp_few = x_few_np @ w1_1bit.T
    imp_va = x_va_np @ w1_1bit.T
    acc_impure_rmsnorm = _eval_frozen_readout(
        _rmsnorm_rows(imp_few), b_rad_few, _rmsnorm_rows(imp_va), b_rad_va, seed=seed
    )
    # 6. Pre-RMSNorm ResMLP trained on 1-bit directional halfspaces (skip-stream leak!)
    m_res = _make_model("PreRMSNorm_ResMLP", seed + 300)
    xt = torch.tensor(ds_clean["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    bt = torch.tensor(ds_clean["splits"]["tr"]["b_src"][:, None], dtype=torch.float32, device=DEVICE)
    opt_r = _adamw(m_res.parameters(), lr=3e-3, wd=2e-2)
    rng_r = np.random.default_rng(seed + 444)
    idx_r = torch.tensor(rng_r.integers(0, xt.shape[0], size=(1200, 256)), dtype=torch.long, device=DEVICE)
    for st in range(1200):
        idx = idx_r[st]
        opt_r.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(m_res(xt[idx]), bt[idx])
        loss.backward()
        opt_r.step()
    m_res.eval()
    with torch.no_grad():
        hf = m_res.in_proj(torch.tensor(x_few_np, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        hv = m_res.in_proj(torch.tensor(x_va_np, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    acc_resmlp_skip = _eval_frozen_readout(hf, b_rad_few, hv, b_rad_va, seed=seed)

    # 7. Rank-deficient single 1-bit half-space sign(u_0^T x) (k=1 < r)
    b_k1_tr = ds_clean["splits"]["tr"]["b_seed_halfspaces"][:, 0:1]
    m_k1 = _make_model("5L_ReLU_MLP", seed + 400)
    opt_k = _adamw(m_k1.parameters(), lr=3e-3, wd=2e-2)
    bk = torch.tensor(b_k1_tr, dtype=torch.float32, device=DEVICE)
    rng_k = np.random.default_rng(seed + 555)
    idx_k = torch.tensor(rng_k.integers(0, xt.shape[0], size=(1000, 256)), dtype=torch.long, device=DEVICE)
    for st in range(1000):
        idx = idx_k[st]
        opt_k.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(m_k1(xt[idx]), bk[idx])
        loss.backward()
        opt_k.step()
    w1_k1 = _get_w1(m_k1)
    acc_k1 = _eval_frozen_readout(
        np.maximum(x_few_np @ w1_k1.T, 0.0), b_rad_few,
        np.maximum(x_va_np @ w1_k1.T, 0.0), b_rad_va, seed=seed,
    )

    fr_hub = _eval_frozen_readout(
        np.maximum(x_few_np @ w1_hub.T, 0.0), b_rad_few,
        np.maximum(x_va_np @ w1_hub.T, 0.0), b_rad_va, seed=seed,
    )
    return {
        "seed": int(seed),
        "sign_pos_rad_acc": float(acc_pos_sign),
        "pure_core_rmsnorm_acc": float(acc_etf_rmsnorm),
        "pure_core_unnorm_acc": float(acc_etf_unnorm),
        "impure_trained_rmsnorm_acc": float(acc_impure_rmsnorm),
        "resmlp_skip_acc": float(acc_resmlp_skip),
        "single_halfspace_k1_acc": float(acc_k1),
        "huber_centered_rad_acc": float(acc_huber_cent),
        "huber_centered_rad_FR": float(fr_hub),
        "bce_centered_rad_acc": float(acc_bce_cent),
    }


def _summarize(records: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(records)}
    for k in keys:
        vals = np.array([float(r[k]) for r in records], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return out


def main() -> None:
    t0 = time.time()
    print(f"[P2] Running on {DEVICE}, N_SEEDS={N_SEEDS}")
    assert "small_matrix_rmt" not in sys.modules

    data: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}
    jb_logs: List[Dict[str, Any]] = []
    radial_recs: List[Dict[str, Any]] = []

    for arch in ("5L_ReLU_MLP", "PreRMSNorm_ResMLP"):
        data[arch] = {}
        for reg in MAIN_REGIMES:
            data[arch][reg] = {arm: [] for arm in LOSS_ARMS}

    for seed in range(N_SEEDS):
        ds_by_reg: Dict[str, Dict[str, Any]] = {}
        for reg in MAIN_REGIMES + ("R3_Radial",):
            ds_r = ci.generate_primitive1_dataset(
                n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
                regime=reg, seed=seed, nuis_gain=1.2, pareto_mu=1.25,
                shift_c=1.5, asym_bias=0.5, verify_jb=True, jb_max=0.55,
            )
            ds_by_reg[reg] = ds_r
            jb_logs.append({
                "seed": int(seed), "regime": reg,
                "jb_tr": float(ds_r["jb_bnew_given_bsrc_tr"]),
                "jb_va": float(ds_r["jb_bnew_given_bsrc_va"]),
            })

        for arch in ("5L_ReLU_MLP", "PreRMSNorm_ResMLP"):
            for reg in MAIN_REGIMES:
                ds_r = ds_by_reg[reg]
                for arm in LOSS_ARMS:
                    rec, _ = _train_loss_arm(arch, arm, ds_r, seed=seed)
                    data[arch][reg][arm].append(rec)

        radial_recs.append(_run_radial_impossibility(seed, ds_by_reg["R3_Radial"], ds_by_reg["R0_Clean"]))

        if (seed + 1) % 2 == 0 or seed == 0:
            r2h_1b = data["5L_ReLU_MLP"]["R2H_NuisMod_Heavy"]["1bit_bce"][-1]
            r2h_rn = data["5L_ReLU_MLP"]["R2H_NuisMod_Heavy"]["rank_norm"][-1]
            r2h_hb = data["5L_ReLU_MLP"]["R2H_NuisMod_Heavy"]["huber_adapt_mad"][-1]
            ab_1b = data["5L_ReLU_MLP"]["AsymBias_0.5"]["1bit_bce"][-1]
            ab_rn = data["5L_ReLU_MLP"]["AsymBias_0.5"]["rank_norm"][-1]
            rad = radial_recs[-1]
            print(
                f"  seed={seed} | R2H 1bit={r2h_1b['ov_U0']:.3f}/{r2h_1b['nuisLeak']:.3f} "
                f"rn={r2h_rn['ov_U0']:.3f}/{r2h_rn['nuisLeak']:.3f} hbM={r2h_hb['ov_U0']:.3f}/{r2h_hb['nuisLeak']:.3f} "
                f"| Asym 1b={ab_1b['ov_U0']:.3f} rn={ab_rn['ov_U0']:.3f} "
                f"| RadRMS={rad['pure_core_rmsnorm_acc']:.3f} ({time.time()-t0:.1f}s)"
            )

    summaries: Dict[str, Any] = {}
    tests: Dict[str, Any] = {}
    for arch in ("5L_ReLU_MLP", "PreRMSNorm_ResMLP"):
        summaries[arch] = {}
        tests[arch] = {}
        for reg in MAIN_REGIMES:
            summaries[arch][reg] = {
                arm: _summarize(data[arch][reg][arm], ["ov_U0", "nuisLeak", "perpLeak", "sigE", "signVal", "FR_Bnew"])
                for arm in LOSS_ARMS
            }
            tests[arch][reg] = {}
            a_ov = np.array([r["ov_U0"] for r in data[arch][reg]["1bit_bce"]], dtype=np.float64)
            a_nl = np.array([r["nuisLeak"] for r in data[arch][reg]["1bit_bce"]], dtype=np.float64)
            a_fr = np.array([r["FR_Bnew"] for r in data[arch][reg]["1bit_bce"]], dtype=np.float64)
            for b_arm in LOSS_ARMS:
                if b_arm == "1bit_bce":
                    continue
                b_ov = np.array([r["ov_U0"] for r in data[arch][reg][b_arm]], dtype=np.float64)
                b_nl = np.array([r["nuisLeak"] for r in data[arch][reg][b_arm]], dtype=np.float64)
                b_fr = np.array([r["FR_Bnew"] for r in data[arch][reg][b_arm]], dtype=np.float64)
                tests[arch][reg][f"1bit_vs_{b_arm}_ov"] = ci.paired_wilcoxon_two_sided(a_ov, b_ov)
                tests[arch][reg][f"1bit_vs_{b_arm}_nuisLeak"] = ci.paired_wilcoxon_two_sided(a_nl, b_nl)
                tests[arch][reg][f"1bit_vs_{b_arm}_FR"] = ci.paired_wilcoxon_two_sided(a_fr, b_fr)
                tests[arch][reg][f"ratio_nuisLeak_{b_arm}_over_1bit"] = float(
                    np.mean(b_nl) / max(np.mean(a_nl), 1e-12)
                )

    rad_summary = _summarize(
        radial_recs,
        [
            "sign_pos_rad_acc", "pure_core_rmsnorm_acc", "pure_core_unnorm_acc",
            "impure_trained_rmsnorm_acc", "resmlp_skip_acc", "single_halfspace_k1_acc",
            "huber_centered_rad_acc", "huber_centered_rad_FR", "bce_centered_rad_acc",
        ],
    )
    rad_tests = {
        "unnorm_vs_rmsnorm": ci.paired_wilcoxon_two_sided(
            [r["pure_core_unnorm_acc"] for r in radial_recs],
            [r["pure_core_rmsnorm_acc"] for r in radial_recs],
        ),
        "huber_vs_rmsnorm": ci.paired_wilcoxon_two_sided(
            [r["huber_centered_rad_acc"] for r in radial_recs],
            [r["pure_core_rmsnorm_acc"] for r in radial_recs],
        ),
        "huber_vs_sign_pos": ci.paired_wilcoxon_two_sided(
            [r["huber_centered_rad_acc"] for r in radial_recs],
            [r["sign_pos_rad_acc"] for r in radial_recs],
        ),
    }

    # Exact P2 CORROBORATE / KILL checks on primary 5L_ReLU_MLP (also disclose ResMLP!)
    sm = summaries["5L_ReLU_MLP"]
    ts = tests["5L_ReLU_MLP"]
    c_2a = (
        ts["R1_IID_HeavyTail"]["1bit_vs_mse_ov"]["mean_diff"] >= 0.20
        and ts["R1_IID_HeavyTail"]["1bit_vs_mse_ov"]["p_two_sided"] < 0.005
        and ts["R1_IID_HeavyTail"]["1bit_vs_mse_FR"]["mean_diff"] >= 0.10
        and ts["R1_IID_HeavyTail"]["1bit_vs_mse_FR"]["p_two_sided"] < 0.005
    )
    c_2b_lin = True
    c_2b_comp = True
    kill_2b = False
    for reg in ("R2_NuisMod", "R2H_NuisMod_Heavy"):
        if sm[reg]["1bit_bce"]["ov_U0_mean"] < 0.95:
            c_2b_lin = False
        for b_arm in LINEAR_AMP_BASELINES:
            ov_t = ts[reg][f"1bit_vs_{b_arm}_ov"]
            nl_t = ts[reg][f"1bit_vs_{b_arm}_nuisLeak"]
            fr_t = ts[reg][f"1bit_vs_{b_arm}_FR"]
            nl_ratio = ts[reg][f"ratio_nuisLeak_{b_arm}_over_1bit"]
            if not (ov_t["mean_diff"] >= 0.15 and ov_t["p_two_sided"] < 0.005 and nl_ratio >= 3.0 and nl_t["p_two_sided"] < 0.005 and fr_t["mean_diff"] > 0 and fr_t["p_two_sided"] < 0.005):
                c_2b_lin = False
            if ov_t["mean_diff"] <= 0 or ov_t["p_two_sided"] >= 0.05 or nl_t["mean_diff"] >= 0 or nl_t["p_two_sided"] >= 0.05:
                kill_2b = True
        for b_arm in COMPRESSED_BASELINES:
            nl_t = ts[reg][f"1bit_vs_{b_arm}_nuisLeak"]
            nl_ratio = ts[reg][f"ratio_nuisLeak_{b_arm}_over_1bit"]
            if not (nl_ratio >= 2.5 and nl_t["p_two_sided"] < 0.005):
                c_2b_comp = False
            if nl_t["mean_diff"] >= 0 or nl_t["p_two_sided"] >= 0.05:
                kill_2b = True
    c_2c_rad = (
        0.47 <= rad_summary["sign_pos_rad_acc_mean"] <= 0.53
        and 0.47 <= rad_summary["pure_core_rmsnorm_acc_mean"] <= 0.53
        and rad_summary["pure_core_unnorm_acc_mean"] >= 0.88
        and rad_summary["huber_centered_rad_acc_mean"] >= 0.88
        and rad_tests["unnorm_vs_rmsnorm"]["p_two_sided"] < 0.005
        and rad_tests["huber_vs_rmsnorm"]["p_two_sided"] < 0.005
    )
    c_2c_shift = (
        ts["AsymBias_0.5"]["1bit_vs_rank_norm_ov"]["mean_diff"] <= -0.10
        and ts["AsymBias_0.5"]["1bit_vs_rank_norm_ov"]["p_two_sided"] < 0.005
        and ts["Shift_c1.5"]["1bit_vs_rank_norm_ov"]["mean_diff"] <= -0.10
        and ts["Shift_c1.5"]["1bit_vs_rank_norm_ov"]["p_two_sided"] < 0.005
    )
    kill_triggered = bool(kill_2b or (rad_summary["pure_core_rmsnorm_acc_mean"] > 0.56))
    if kill_triggered:
        verdict = "REFUTED"
    elif all((c_2a, c_2b_lin, c_2b_comp, c_2c_rad, c_2c_shift)):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    payload = {
        "experiment": "P2_OneBit_Scale_Quotient",
        "verdict": verdict,
        "kill_triggered": kill_triggered,
        "checks": {
            "c_2a_r1_vs_mse": bool(c_2a),
            "c_2b_linear_amp": bool(c_2b_lin),
            "c_2b_compressed_nuisLeak": bool(c_2b_comp),
            "c_2c_radial_impossibility": bool(c_2c_rad),
            "c_2c_shift_asym_collapse": bool(c_2c_shift),
        },
        "meta": {
            "n_seeds": N_SEEDS,
            "device": str(DEVICE),
            "elapsed_sec": float(time.time() - t0),
            "small_matrix_rmt_loaded": "small_matrix_rmt" in sys.modules,
            "tanh_5_def": "tanh(5.0 * y_tr)",
            "log_sign_def": "sign(y_tr) * log(1 + |y_tr| / 0.1)",
            "zero_leakage_note": "rank_norm empirical quantiles and huber_adapt_mad MAD scale (1.345 * MAD) fitted strictly on X_tr.",
        },
        "jb_logs": jb_logs,
        "records": data,
        "summaries": summaries,
        "tests_two_sided": tests,
        "radial_impossibility": {"records": radial_recs, "summary": rad_summary, "tests_two_sided": rad_tests},
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = ci.assert_finite_json(payload)
    OUT_PATH.write_text(json.dumps(safe, indent=2, allow_nan=False), encoding="utf-8")
    digest = ci.sha256_file(OUT_PATH)
    print(f"[P2] Verdict={verdict} | checks={payload['checks']} | elapsed={time.time()-t0:.1f}s | sha256={digest}")


if __name__ == "__main__":
    main()
