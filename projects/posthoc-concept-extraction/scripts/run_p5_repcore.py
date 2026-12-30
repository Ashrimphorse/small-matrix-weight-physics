"""Stage 2 Experiment P5: Zero-Real-Data Engine B Self-Compilation (RepCore).

Archival Stage 2 provenance script (originally executed under ce_operators /
small_matrix_rmt; packaged standalone as concept_extraction v0.1.0 in ../src/).

100% domain-neutral pure mathematical benchmark (N=10 independent seeds per cell):
  - Cell 1: Clean DiamondMoat-D2 (r=16, 8 moats, H8[1],H8[2],H8[3] -> H8[4], JB<=0.52)
  - Cell 2: Active-Nuisance DiamondMoat-D2-Nuis (r=16 shared + 3x4D disjoint Depth-2
            diamond-moat nuisances in S_0^perp, calibrated so src_sh >= 0.85, JB<=0.52,
            and PC_k2 - B1_k2 >= 5%)
  - Zero-real-data RepCore-Distill & RepCore-Proj vs:
      PurifyCore_k2 (upper bound), PurifyCore_k1 (Layer-1 ceiling!),
      B1_only_k2, AlignCore_k2, SVD(NaiveAvg), Scratch.
    All evaluated under G10(1) full-tensor norm matching (FR & FT)!
  - Negative-Bias Stress Test (b_1 in {0, -2, -4}) with fixed sigma_probe=1.0 vs
    Weight-Anchored Adaptive sigma_probe (active fraction <2% -> >20% & transfer recovery!).

Outputs: results/stage2a/p5_repcore.json
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import ce_operators as ce
import small_matrix_rmt as smr

RESULTS_DIR = THIS_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "p5_repcore.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SEEDS = 10


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _haar_ortho(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]


def _hadamard(n: int) -> np.ndarray:
    if n == 1:
        return np.array([[1.0]])
    h = _hadamard(n // 2)
    return np.block([[h, h], [h, -h]])


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x, axis=0, keepdims=True)) / np.maximum(np.std(x, axis=0, keepdims=True), 1e-8)


def _paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    da = np.asarray(a, dtype=np.float64)
    db = np.asarray(b, dtype=np.float64)
    diff = da - db
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "median_diff": 0.0, "p_two_sided": 1.0, "p_greater": 1.0}
    return {
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "p_two_sided": float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue),
        "p_greater": float(stats.wilcoxon(diff, alternative="greater", zero_method="wilcox").pvalue),
    }


def _train_mlp(
    dims: Sequence[int],
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    steps: int = 2000,
    batch_size: int = 256,
    lr: float = 3e-3,
    wd: float = 1e-3,
    seed: int = 0,
    weights: Optional[Sequence[float]] = None,
    loss_type: str = "mse",
    freeze_prefix_linears: int = 0,
    model_init: Optional[nn.Module] = None,
) -> Tuple[nn.Module, List[float]]:
    _set_seed(seed)
    mdl = (copy.deepcopy(model_init) if model_init is not None else smr.SmallMLP(dims, activation="relu", bias=True)).to(DEVICE)
    linears = [m for m in mdl.modules() if isinstance(m, nn.Linear)]
    for i, lin in enumerate(linears):
        req = i >= freeze_prefix_linears
        for p in lin.parameters():
            p.requires_grad = req
    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    n = X_tr.shape[0]
    bs = min(batch_size, n)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 17)
    w_t = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    is_multi = Y_tr.ndim == 2 and Y_tr.shape[1] > 1

    mdl.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen, device=DEVICE) if bs < n else torch.arange(n, device=DEVICE)
        out = mdl(X_tr[idx])
        if not is_multi:
            out = out.squeeze(-1)
            loss = F.mse_loss(out, Y_tr[idx]) if loss_type == "mse" else F.binary_cross_entropy_with_logits(out, Y_tr[idx])
        else:
            if loss_type == "mse":
                losses = (out - Y_tr[idx]) ** 2
                loss = (losses * w_t[None, :]).mean() if w_t is not None else losses.mean()
            else:
                losses = F.binary_cross_entropy_with_logits(out, Y_tr[idx], reduction="none")
                loss = (losses * w_t[None, :]).mean() if w_t is not None else losses.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    mdl.eval()
    with torch.no_grad():
        lv = mdl(X_va)
        if not is_multi:
            lv = lv.squeeze(-1)
            if loss_type == "mse":
                accs = [float(((lv > 0.0).float() == (Y_va > 0.0).float()).float().mean().item())]
            else:
                accs = [float(((lv > 0.0).float() == Y_va).float().mean().item())]
        else:
            if loss_type == "mse":
                accs = [float(((lv[:, h] > 0.0).float() == (Y_va[:, h] > 0.0).float()).float().mean().item()) for h in range(Y_va.shape[1])]
            else:
                accs = [float(((lv[:, h] > 0.0).float() == Y_va[:, h]).float().mean().item()) for h in range(Y_va.shape[1])]
    return mdl.cpu(), accs


def _make_d2_dataset(seed: int, with_nuis: bool, n_tr: int = 20000, n_va: int = 4000, n_few: int = 400) -> Dict[str, Any]:
    rng = np.random.default_rng((5100 if with_nuis else 5000) + seed)
    basis = _haar_ortho(32, rng)
    U0 = basis[:16, :]
    X = rng.standard_normal((n_tr + n_va, 32))
    s = X @ U0.T
    v = _zscore(np.column_stack([np.abs(np.abs(s[:, 2 * j]) + np.abs(s[:, 2 * j + 1]) - 1.25) - 0.55 for j in range(8)]))
    H8 = _hadamard(8)
    y_sh_c = [_zscore((v @ H8[r])[:, None]).ravel().astype(np.float32) for r in (1, 2, 3)]
    y_sh_b = [((v @ H8[r]) > 0.0).astype(np.float32) for r in (1, 2, 3)]
    yb3 = ((v @ H8[4]) > 0.0).astype(np.float32)  # JB = 0.509 <= 0.55!

    if with_nuis:
        y_m_tr, y_m_va = [], []
        for m in range(3):
            Nm = basis[16 + m * 4 : 16 + (m + 1) * 4, :]
            sm = X @ Nm.T
            vn = _zscore(np.column_stack([
                np.abs(np.abs(sm[:, 0]) + np.abs(sm[:, 1]) - 1.25) - 0.55,
                np.abs(np.abs(sm[:, 2]) + np.abs(sm[:, 3]) - 1.25) - 0.55,
            ])).astype(np.float32)
            ym = np.column_stack([y_sh_c[m], vn]).astype(np.float32)
            y_m_tr.append(ym[:n_tr])
            y_m_va.append(ym[n_tr:])
    else:
        y_m_tr = [yc[:n_tr] for yc in y_sh_c]
        y_m_va = [yc[n_tr:] for yc in y_sh_c]

    return {
        "X_tr": X[:n_tr], "X_va": X[n_tr:], "X_few": X[:n_few],
        "y_m_tr": y_m_tr, "y_m_va": y_m_va,
        "y_sh_b_va": [yb[n_tr:] for yb in y_sh_b],
        "y_pc_tr": np.column_stack([yc[:n_tr] for yc in y_sh_c]).astype(np.float32),
        "y_pc_va": np.column_stack([yc[n_tr:] for yc in y_sh_c]).astype(np.float32),
        "yb3_few": yb3[:n_few], "yb3_va": yb3[n_tr:],
    }


def _build_svd_naive_avg_k2(src_models: Sequence[nn.Module], dims: Sequence[int], r_svd: int = 16) -> nn.Module:
    """Layer-1 & Layer-2 truncated SVD of NaiveAvg baseline (2-layer trunk)."""
    chains = [smr.extract_sequential_linear_chain(m)[0] for m in src_models]
    out_m = copy.deepcopy(src_models[0])
    out_m.linears[-1] = nn.Linear(dims[-2], 1, bias=True)
    with torch.no_grad():
        for l_idx in range(2):
            w_bar = sum(
                np.asarray(c[l_idx], dtype=np.float64) / max(float(np.linalg.norm(np.asarray(c[l_idx], dtype=np.float64), "fro")), 1e-12)
                for c in chains
            ) / float(len(chains))
            u, s, vt = np.linalg.svd(w_bar, full_matrices=False)
            rr = min(r_svd, s.size)
            w_r = (u[:, :rr] * s[:rr][None, :]) @ vt[:rr, :]
            out_m.linears[l_idx].weight.copy_(torch.tensor(w_r, dtype=torch.float32))
            if out_m.linears[l_idx].bias is not None:
                out_m.linears[l_idx].bias.zero_()
    return out_m


def _eval_arm(
    base_m: nn.Module,
    k_keep: int,
    dims: Sequence[int],
    X_few: torch.Tensor,
    y_few: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    ref_norms: Dict[str, float],
    seed: int,
) -> Tuple[float, float, float]:
    max_err = 0.0
    accs = {}
    for mode, freeze, steps, lr in [("FR", True, 550, 4e-3), ("FT", False, 500, 1.5e-3)]:
        if k_keep == 0 and mode == "FT":
            accs["FT"] = accs["FR"]
            continue
        _set_seed(seed + 700)
        m = copy.deepcopy(base_m)
        if m.linears[-1].out_features != 1:
            m.linears[-1] = nn.Linear(dims[-2], 1, bias=True)
        for i in range(k_keep, len(m.linears)):
            m.linears[i].reset_parameters()
        # Preserve zero biases on SVD/RepCore layers if present without failing strict match
        t_norms = {}
        for nm_p, p in m.named_parameters():
            if nm_p in ref_norms:
                if float(torch.linalg.norm(p.detach().double()).item()) > 1e-12:
                    t_norms[nm_p] = ref_norms[nm_p]
        nm_res = ce.full_tensor_norm_match(m, t_norms, inplace=True, tol=1e-6, strict=True)
        max_err = max(max_err, nm_res["max_rel_err"])
        _, acc = _train_mlp(
            dims, X_few, y_few, X_va, y_va, steps=steps, batch_size=128, lr=lr, wd=1e-3,
            seed=seed + 800, loss_type="bce", freeze_prefix_linears=(k_keep if freeze else 0), model_init=m,
        )
        accs[mode] = acc[0]
    return accs["FR"], accs["FT"], max_err


def _run_cell(cell_name: str, with_nuis: bool, seeds: Sequence[int]) -> Dict[str, Any]:
    d_hid = 64
    dims = [32, d_hid, d_hid, d_hid, d_hid, 1]
    methods = [
        "RepCore-Distill_k2",
        "RepCore-Proj_k2",
        "PurifyCore_k2",
        "PurifyCore_k1",
        "B1_only_k2",
        "AlignCore_k2",
        "SVD(NaiveAvg)_k2",
        "Scratch",
    ]
    recs: Dict[str, Dict[str, List[float]]] = {mt: {"FR": [], "FT": []} for mt in methods}
    src_accs, pc_accs, jbs, r2s, r_hats = [], [], [], [], []
    max_norm_err = 0.0

    for sd in seeds:
        ds = _make_d2_dataset(sd, with_nuis=with_nuis)
        xt = torch.tensor(ds["X_tr"], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(ds["X_va"], dtype=torch.float32, device=DEVICE)
        xf = torch.tensor(ds["X_few"], dtype=torch.float32, device=DEVICE)
        ybf = torch.tensor(ds["yb3_few"], dtype=torch.float32, device=DEVICE)
        ybv = torch.tensor(ds["yb3_va"], dtype=torch.float32, device=DEVICE)
        jbs.append(ce.empirical_joint_bayes(ds["y_sh_b_va"], ds["yb3_va"]))

        src_models = []
        for m in range(3):
            ym_tr = torch.tensor(ds["y_m_tr"][m], dtype=torch.float32, device=DEVICE)
            ym_va = torch.tensor(ds["y_m_va"][m], dtype=torch.float32, device=DEVICE)
            out_d = 3 if with_nuis else 1
            wts = [2.0, 0.35, 0.35] if with_nuis else None
            mdl, acc = _train_mlp(
                [32, d_hid, d_hid, d_hid, d_hid, out_d], xt, ym_tr, xv, ym_va,
                steps=2200, batch_size=256, lr=3e-3, wd=1e-3, seed=sd * 20 + m + 1,
                weights=wts, loss_type="mse",
            )
            src_models.append(mdl)
            src_accs.append(acc[0])

        ypct = torch.tensor(ds["y_pc_tr"], dtype=torch.float32, device=DEVICE)
        ypcv = torch.tensor(ds["y_pc_va"], dtype=torch.float32, device=DEVICE)
        mpc, apc = _train_mlp(
            [32, d_hid, d_hid, d_hid, d_hid, 3], xt, ypct, xv, ypcv,
            steps=2200, batch_size=256, lr=3e-3, wd=1e-3, seed=sd * 20 + 9, loss_type="mse",
        )
        pc_accs.append(float(np.mean(apc)))

        ref = smr.SmallMLP(dims, activation="relu", bias=True)
        _set_seed(sd + 555)
        for mod in ref.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
        ref_norms = {k: float(torch.linalg.norm(p.detach().double()).item()) for k, p in ref.named_parameters() if p.requires_grad}

        # Zero-real-data Engine B (RepCore-Distill & RepCore-Proj!)
        rd = ce.repcore_distill(src_models, layer_k=2, template_model=ref, steps=450, n_probes=6000, reg=2e-3, lr=3e-3, n_null=16, z_stop=2.5, seed=sd, device=DEVICE)
        rp = ce.repcore_proj(src_models, layer_k=2, n_probes=4096, reg=2e-3, n_null=16, z_stop=2.5, seed=sd)
        r2s.append(rd["distill_r2"])
        r_hats.append(rd["r_hat"])

        # AlignCore_k2
        al = ce.align_core_baseline(src_models, n_restarts=10, seed=sd, trunk_only=True)
        m_al = copy.deepcopy(ref)
        with torch.no_grad():
            for l_idx in range(2):
                m_al.linears[l_idx].weight.copy_(torch.tensor(al["weights_avg"][l_idx], dtype=torch.float32))
                if al["biases_avg"] is not None and al["biases_avg"][l_idx] is not None:
                    m_al.linears[l_idx].bias.copy_(torch.tensor(al["biases_avg"][l_idx], dtype=torch.float32))

        m_svd = _build_svd_naive_avg_k2(src_models, dims, r_svd=16)

        arms = {
            "RepCore-Distill_k2": (rd["model"], 2 if rd["r_used"] > 0 else 0),
            "RepCore-Proj_k2": (rp["model"], 2 if rp["r_used"] > 0 else 0),
            "PurifyCore_k2": (mpc, 2),
            "PurifyCore_k1": (mpc, 1),
            "B1_only_k2": (src_models[0], 2),
            "AlignCore_k2": (m_al, 2),
            "SVD(NaiveAvg)_k2": (m_svd, 2),
            "Scratch": (ref, 0),
        }
        for mt, (bm, kk) in arms.items():
            fr, ft, err = _eval_arm(bm, kk, dims, xf, ybf, xv, ybv, ref_norms, seed=sd * 100)
            max_norm_err = max(max_norm_err, err)
            recs[mt]["FR"].append(fr)
            recs[mt]["FT"].append(ft)

    summary: Dict[str, Any] = {
        "cell": cell_name,
        "with_nuis": bool(with_nuis),
        "n_seeds": len(seeds),
        "mean_src_shared": float(np.mean(src_accs)),
        "min_src_shared": float(np.min(src_accs)),
        "mean_PC_acc": float(np.mean(pc_accs)),
        "max_jb": float(np.max(jbs)),
        "mean_distill_r2": float(np.mean(r2s)),
        "r_hats": r_hats,
        "max_norm_rel_err": float(max_norm_err),
        "methods": {},
        "wilcoxon_distill_vs": {},
        "wilcoxon_proj_vs": {},
    }
    for mt in methods:
        summary["methods"][mt] = {
            mode: {"mean": float(np.mean(recs[mt][mode])), "std": float(np.std(recs[mt][mode], ddof=1)), "per_seed": recs[mt][mode]}
            for mode in ("FR", "FT")
        }
    for oth in methods:
        if oth != "RepCore-Distill_k2":
            summary["wilcoxon_distill_vs"][oth] = {
                mode: _paired_wilcoxon(recs["RepCore-Distill_k2"][mode], recs[oth][mode]) for mode in ("FR", "FT")
            }
        if oth != "RepCore-Proj_k2":
            summary["wilcoxon_proj_vs"][oth] = {
                mode: _paired_wilcoxon(recs["RepCore-Proj_k2"][mode], recs[oth][mode]) for mode in ("FR", "FT")
            }
    return summary


def _run_negative_bias_stress(seeds: Sequence[int]) -> Dict[str, Any]:
    """Negative-bias stress test (b_1 in {0, -2, -4}) fixed vs adaptive sigma_probe."""
    b_shifts = [0.0, -2.0, -4.0]
    out: Dict[str, Any] = {}
    for b_val in b_shifts:
        act_fixed, act_adapt = [], []
        sigmas_adapt = []
        r2_fixed, r2_adapt = [], []
        fr_fixed, fr_adapt = [], []
        for sd in seeds:
            rng = np.random.default_rng(5500 + sd)
            d_in, d_h = 32, 32
            # Construct 2 models sharing exact diamond moat concept with shifted bias b_1 = b_val!
            basis = _haar_ortho(d_in, rng)
            U0 = basis[:8, :]
            # Use clean synthetic 2-layer DiamondMoat models so b_1 is EXACTLY b_val!
            m_list = []
            for m_idx in range(2):
                mdl = smr.SmallMLP([d_in, d_h, d_h, 1], activation="relu", bias=True)
                with torch.no_grad():
                    # Layer 1 rows: random rotations inside U0 (so both share exact U0!)
                    r_sub = _haar_ortho(8, np.random.default_rng(sd * 100 + m_idx + 1))
                    q_l1 = np.vstack([r_sub, -r_sub, r_sub, -r_sub])  # (32, 8)
                    w1 = (q_l1 @ U0)
                    w1 = w1 * (1.0 / np.maximum(np.linalg.norm(w1, axis=1, keepdims=True), 1e-8))
                    mdl.linears[0].weight.copy_(torch.tensor(w1, dtype=torch.float32))
                    mdl.linears[0].bias.fill_(float(b_val))
                    # Layer 2 deterministic orthogonal readout preserving shared manifold
                    q_l2 = _haar_ortho(d_h, np.random.default_rng(sd * 100 + m_idx + 50))
                    mdl.linears[1].weight.copy_(torch.tensor(q_l2 / math.sqrt(d_h), dtype=torch.float32))
                    mdl.linears[1].bias.zero_()
                m_list.append(mdl)

            w1_0 = m_list[0].linears[0].weight.detach().numpy()
            b1_0 = m_list[0].linears[0].bias.detach().numpy()
            sig_ad = ce.adaptive_probe_sigma(w1_0, b1_0)
            sigmas_adapt.append(sig_ad)

            Z_fix = rng.normal(0.0, 1.0, size=(2000, d_in))
            Z_ad = rng.normal(0.0, sig_ad, size=(2000, d_in))
            act_fixed.append(float(np.mean((Z_fix @ w1_0.T + b1_0) > 0.0)))
            act_adapt.append(float(np.mean((Z_ad @ w1_0.T + b1_0) > 0.0)))

            # Downstream RepCore-Distill R2 on pure probes (fixed vs adaptive)
            ref = smr.SmallMLP([d_in, d_h, d_h, 1], activation="relu", bias=True)
            rd_fix = ce.repcore_distill(m_list, layer_k=1, template_model=ref, steps=250, n_probes=3000, sigma_probe=1.0, n_null=8, z_stop=2.0, seed=sd, device=DEVICE)
            rd_ad = ce.repcore_distill(m_list, layer_k=1, template_model=ref, steps=250, n_probes=3000, sigma_probe=sig_ad, n_null=8, z_stop=2.0, seed=sd, device=DEVICE)
            r2_fixed.append(rd_fix["distill_r2"])
            r2_adapt.append(rd_ad["distill_r2"])

            # Transfer recovery on shifted Gaussian probe distribution matching bias scale
            X_ev = rng.normal(0.0, max(1.0, abs(b_val) * 1.5), size=(1200, d_in)).astype(np.float32)
            s_ev = X_ev @ U0.T
            y_ev = ((s_ev[:, 0] * s_ev[:, 1] + s_ev[:, 2] * s_ev[:, 3]) > 0.0).astype(np.float32)
            xt_s = torch.tensor(X_ev[:300], device=DEVICE)
            yt_s = torch.tensor(y_ev[:300], device=DEVICE)
            xv_s = torch.tensor(X_ev[300:], device=DEVICE)
            yv_s = torch.tensor(y_ev[300:], device=DEVICE)
            _, af = _train_mlp([d_in, d_h, d_h, 1], xt_s, yt_s, xv_s, yv_s, steps=350, batch_size=128, lr=4e-3, seed=sd, loss_type="bce", freeze_prefix_linears=1, model_init=rd_fix["model"])
            _, aa = _train_mlp([d_in, d_h, d_h, 1], xt_s, yt_s, xv_s, yv_s, steps=350, batch_size=128, lr=4e-3, seed=sd, loss_type="bce", freeze_prefix_linears=1, model_init=rd_ad["model"])
            fr_fixed.append(af[0])
            fr_adapt.append(aa[0])

        out[f"b1_{b_val:.0f}"] = {
            "b1_value": float(b_val),
            "mean_sigma_adaptive": float(np.mean(sigmas_adapt)),
            "active_frac_fixed": float(np.mean(act_fixed)),
            "active_frac_adaptive": float(np.mean(act_adapt)),
            "distill_r2_fixed": float(np.mean(r2_fixed)),
            "distill_r2_adaptive": float(np.mean(r2_adapt)),
            "transfer_FR_fixed": float(np.mean(fr_fixed)),
            "transfer_FR_adaptive": float(np.mean(fr_adapt)),
        }
    return out


def _evaluate_p5_verdict(clean: Dict[str, Any], nuis: Dict[str, Any], stress: Dict[str, Any]) -> Dict[str, Any]:
    def _cell_ok(c: Dict[str, Any]) -> Tuple[bool, bool]:
        d_fr = c["methods"]["RepCore-Distill_k2"]["FR"]["mean"]
        sc = c["methods"]["Scratch"]["FR"]["mean"]
        pc1 = c["methods"]["PurifyCore_k1"]["FR"]["mean"]
        beats_sc = (d_fr - sc) >= 0.06
        beats_3 = all(c["wilcoxon_distill_vs"][b]["FR"]["p_greater"] < 0.01 for b in ["PurifyCore_k1", "AlignCore_k2", "SVD(NaiveAvg)_k2"])
        kill_pc1 = (d_fr <= pc1) or (c["wilcoxon_distill_vs"]["PurifyCore_k1"]["FR"]["p_greater"] >= 0.05)
        return (beats_sc and beats_3), kill_pc1

    cl_ok, cl_k = _cell_ok(clean)
    nu_ok, nu_k = _cell_ok(nuis)
    gap_b1 = nuis["methods"]["RepCore-Distill_k2"]["FR"]["mean"] - nuis["methods"]["B1_only_k2"]["FR"]["mean"]
    p_b1 = nuis["wilcoxon_distill_vs"]["B1_only_k2"]["FR"]["p_greater"]
    pc2 = nuis["methods"]["PurifyCore_k2"]["FR"]["mean"]
    sc_n = nuis["methods"]["Scratch"]["FR"]["mean"]
    cap_n = (nuis["methods"]["RepCore-Distill_k2"]["FR"]["mean"] - sc_n) / max(pc2 - sc_n, 1e-6)
    nu_extra_ok = (gap_b1 >= 0.03) and (p_b1 < 0.01) and (cap_n >= 0.75)
    nu_extra_kill = (gap_b1 <= 0.0) or (p_b1 >= 0.05)

    b4 = stress["b1_-4"]
    adapt_ok = (b4["active_frac_fixed"] < 0.02) and (b4["active_frac_adaptive"] > 0.20)

    if cl_k or nu_k or nu_extra_kill:
        verdict = "REFUTED"
    elif cl_ok and nu_ok and nu_extra_ok and adapt_ok:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    return {
        "verdict": verdict,
        "clean_ok": bool(cl_ok), "nuis_ok": bool(nu_ok),
        "nuis_gap_vs_b1_k2": float(gap_b1), "nuis_p_vs_b1_k2": float(p_b1),
        "nuis_pc2_capture": float(cap_n),
        "nuis_extra_ok": bool(nu_extra_ok),
        "adaptive_b4_ok": bool(adapt_ok),
    }


def main() -> None:
    t0 = time.time()
    print(f"[P5] device={DEVICE}, N_SEEDS={N_SEEDS}", flush=True)

    print("[P5] Cell 1: Clean DiamondMoat-D2 ...", flush=True)
    clean = _run_cell("Clean_DiamondMoat_D2", with_nuis=False, seeds=range(N_SEEDS))
    print(
        f"  src={clean['mean_src_shared']:.3f} R2={clean['mean_distill_r2']:.3f} r_hat={clean['r_hats']} | "
        f"RD={clean['methods']['RepCore-Distill_k2']['FR']['mean']:.3f} RP={clean['methods']['RepCore-Proj_k2']['FR']['mean']:.3f} "
        f"PC2={clean['methods']['PurifyCore_k2']['FR']['mean']:.3f} PC1={clean['methods']['PurifyCore_k1']['FR']['mean']:.3f} "
        f"B1={clean['methods']['B1_only_k2']['FR']['mean']:.3f} Al={clean['methods']['AlignCore_k2']['FR']['mean']:.3f} Sc={clean['methods']['Scratch']['FR']['mean']:.3f}",
        flush=True,
    )

    print("[P5] Cell 2: Active-Nuisance DiamondMoat-D2-Nuis ...", flush=True)
    nuis = _run_cell("Nuis_DiamondMoat_D2_Nuis", with_nuis=True, seeds=range(N_SEEDS))
    print(
        f"  src={nuis['mean_src_shared']:.3f} R2={nuis['mean_distill_r2']:.3f} r_hat={nuis['r_hats']} | "
        f"RD={nuis['methods']['RepCore-Distill_k2']['FR']['mean']:.3f} RP={nuis['methods']['RepCore-Proj_k2']['FR']['mean']:.3f} "
        f"PC2={nuis['methods']['PurifyCore_k2']['FR']['mean']:.3f} PC1={nuis['methods']['PurifyCore_k1']['FR']['mean']:.3f} "
        f"B1={nuis['methods']['B1_only_k2']['FR']['mean']:.3f} Al={nuis['methods']['AlignCore_k2']['FR']['mean']:.3f} Sc={nuis['methods']['Scratch']['FR']['mean']:.3f}",
        flush=True,
    )

    print("[P5] Cell 3: Negative-Bias Stress Test (b1 in {0, -2, -4}) ...", flush=True)
    stress = _run_negative_bias_stress(range(N_SEEDS))
    for k, v in stress.items():
        print(f"  {k}: sig={v['mean_sigma_adaptive']:.2f} act {v['active_frac_fixed']:.4f}->{v['active_frac_adaptive']:.4f} R2 {v['distill_r2_fixed']:.3f}->{v['distill_r2_adaptive']:.3f} FR {v['transfer_FR_fixed']:.3f}->{v['transfer_FR_adaptive']:.3f}", flush=True)

    verdict = _evaluate_p5_verdict(clean, nuis, stress)
    print(f"[P5] Verdict: {verdict['verdict']} ({verdict}) elapsed={time.time()-t0:.1f}s", flush=True)

    payload = {
        "prediction": "P5",
        "n_seeds": N_SEEDS,
        "device": str(DEVICE),
        "elapsed_sec": float(time.time() - t0),
        "clean_diamond_moat_d2": clean,
        "nuis_diamond_moat_d2_nuis": nuis,
        "negative_bias_stress": stress,
        "verdict_summary": verdict,
    }
    OUT_PATH.write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    print(f"[P5] Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
