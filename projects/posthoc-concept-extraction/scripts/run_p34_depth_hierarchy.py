"""Stage 2 Experiment P3 & P4: Depth Hierarchy (D=1,2,3) & PR-CondRepCore Localizer.

Archival Stage 2 provenance script (originally executed under ce_operators /
small_matrix_rmt; packaged standalone as concept_extraction v0.1.0 in ../src/).

100% domain-neutral pure mathematical benchmark (N=10 independent seeds per cell):
  MLP Ladder (G10(1) full-tensor norm matched, G10(2) dual shortcut audits):
    - D=1: Family A (5L ReLU, 5L GELU) — JB <= 0.51
    - D=2: DiamondMoat-D2 (5L ReLU, 5L GELU, r=16 8-moat H8[1],H8[2]->H8[4]) — JB <= 0.51
    - D=3: HierNet-2Fold-Block (beta=0.10, 6L ReLU, H8[1],H8[4]->H8[2]) — JB <= 0.52
           AND zero-linear 3-fold D3-AbsFold (6L ReLU, 16->8->4->|v|, JB <= 0.51)
  Exploratory Cross-Architecture Cells (honest verbatim reporting):
    - Pre-RMSNorm ResMLP (4 blocks) on D=1 and D=2
    - 2L SmallTransformer on grokked T1_Z17 (k=1)

  P3 Protocol:
    - Progressive Layer-k reset reporting BOTH Frozen (FR) AND Fine-Tuned (FT),
      LOSO unbiased interior peak vs Keep All, vs Constant k=1, k=2, k=3, and Delta_spec.
    - Shortcut audits: LinAcc, 1L_few (32-unit), 1L_full (32-unit), empirical JB,
      source M1/M2/PC accuracies.

  P4 Protocol:
    - Pre-declared PR-CondRepCore (Z > 2.0 & dC > 0.03) on ALL positive pairs plus
      Ortho & Memorizer negative controls for every cell.
    - Per-seed (AND median-pred) oracle capture vs Constant k=1, k=2, k=3.
    - 10,000-draw stratified (cell, layer) permutation test of Spearman(Z_cond, marg_gain)
      compared against -layer_idx and 1[l=1].

Outputs: results/stage2a/p34_depth_hierarchy.json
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
OUT_PATH = RESULTS_DIR / "p34_depth_hierarchy.json"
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


def _train_model(
    model: nn.Module,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    steps: int = 1600,
    batch_size: int = 256,
    lr: float = 3e-3,
    wd: float = 1e-3,
    seed: int = 0,
    loss_type: str = "bce",
    freeze_prefix_linears: int = 0,
    freeze_resmlp_k: Optional[int] = None,
    cosine: bool = True,
) -> Tuple[nn.Module, float]:
    _set_seed(seed)
    mdl = model.to(DEVICE)

    if freeze_resmlp_k is not None:
        # k=0: train all; k=1: freeze in_proj; k=1+j: freeze in_proj + blocks[0..j-1]
        for p in mdl.parameters():
            p.requires_grad = True
        if freeze_resmlp_k >= 1:
            for p in mdl.in_proj.parameters():  # type: ignore[attr-defined]
                p.requires_grad = False
        for b_idx in range(min(max(0, freeze_resmlp_k - 1), len(mdl.blocks))):  # type: ignore[attr-defined]
            for p in mdl.blocks[b_idx].parameters():  # type: ignore[index,attr-defined]
                p.requires_grad = False
    else:
        linears = [m for m in mdl.modules() if isinstance(m, nn.Linear)]
        for i, lin in enumerate(linears):
            req = i >= freeze_prefix_linears
            for p in lin.parameters():
                p.requires_grad = req

    params = [p for p in mdl.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05) if cosine else None
    n = X_tr.shape[0]
    bs = min(batch_size, n)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 11)
    is_multi = Y_tr.ndim == 2 and Y_tr.shape[1] > 1

    mdl.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen, device=DEVICE) if bs < n else torch.arange(n, device=DEVICE)
        out = mdl(X_tr[idx])
        if not is_multi:
            out = out.squeeze(-1)
        if loss_type == "mse":
            loss = F.mse_loss(out, Y_tr[idx])
        else:
            loss = F.binary_cross_entropy_with_logits(out, Y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()

    mdl.eval()
    with torch.no_grad():
        lv = mdl(X_va)
        if not is_multi:
            lv = lv.squeeze(-1)
        if loss_type == "mse":
            if not is_multi:
                acc = float(((lv > 0.0).float() == (Y_va > 0.0).float()).float().mean().item())
            else:
                acc = float(np.mean([((lv[:, h] > 0.0).float() == (Y_va[:, h] > 0.0).float()).float().mean().item() for h in range(Y_va.shape[1])]))
        else:
            if not is_multi:
                acc = float(((lv > 0.0).float() == Y_va).float().mean().item())
            else:
                acc = float(np.mean([((lv[:, h] > 0.0).float() == Y_va[:, h]).float().mean().item() for h in range(Y_va.shape[1])]))
    return mdl.cpu(), acc


def _shortcut_audits(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, n_few: int, seed: int) -> Dict[str, float]:
    xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    yv = torch.tensor(y_va, dtype=torch.float32, device=DEVICE)
    _, lin_acc = _train_model(nn.Linear(X_tr.shape[1], 1), xt, yt, xv, yv, steps=500, lr=1e-2, wd=1e-4, seed=seed)
    _, few_acc = _train_model(smr.SmallMLP([X_tr.shape[1], 32, 1], activation="relu", bias=True), xt[:n_few], yt[:n_few], xv, yv, steps=450, batch_size=128, lr=3e-3, wd=1e-3, seed=seed + 1)
    _, full_acc = _train_model(smr.SmallMLP([X_tr.shape[1], 32, 1], activation="relu", bias=True), xt, yt, xv, yv, steps=900, batch_size=256, lr=3e-3, wd=1e-3, seed=seed + 2)
    return {"lin_acc": lin_acc, "one_layer_few": few_acc, "one_layer_full": full_acc}


# ---------------------------------------------------------------------------
# Zero-Shortcut Benchmark Factories (ALL Verified JB <= 0.55!)
# ---------------------------------------------------------------------------


def _make_d1_fama(seed: int, n_tr: int = 16000, n_va: int = 4000, n_few: int = 320) -> Dict[str, Any]:
    rng = np.random.default_rng(3000 + seed)
    basis = _haar_ortho(32, rng)
    U0, Up = basis[:8, :], basis[8:16, :]
    X = rng.standard_normal((n_tr + n_va, 32))
    s, sp = X @ U0.T, X @ Up.T
    q = np.column_stack([s[:, 2 * j] * s[:, 2 * j + 1] for j in range(4)])
    qp = np.column_stack([sp[:, 2 * j] * sp[:, 2 * j + 1] for j in range(4)])
    H4 = _hadamard(4)
    y1 = ((q @ H4[1]) > 0.0).astype(np.float32)
    y2 = ((q @ H4[2]) > 0.0).astype(np.float32)
    yb = ((q @ H4[3]) > 0.0).astype(np.float32)
    yp = ((qp @ H4[3]) > 0.0).astype(np.float32)
    return {
        "X_tr": X[:n_tr], "X_va": X[n_tr:], "X_few": X[:n_few],
        "y1_tr": y1[:n_tr], "y1_va": y1[n_tr:], "y2_tr": y2[:n_tr], "y2_va": y2[n_tr:],
        "y1_bin_va": y1[n_tr:], "y2_bin_va": y2[n_tr:],
        "ypc_tr": np.column_stack([y1[:n_tr], y2[:n_tr]]), "ypc_va": np.column_stack([y1[n_tr:], y2[n_tr:]]),
        "yb3_tr": yb[:n_tr], "yb3_few": yb[:n_few], "yb3_va": yb[n_tr:],
        "ypp_few": yp[:n_few], "ypp_va": yp[n_tr:],
        "loss_type": "bce",
    }


def _make_d2_diamond_moat(seed: int, n_tr: int = 40000, n_va: int = 4000, n_few: int = 400) -> Dict[str, Any]:
    """r=16, 8 diamond moats with H8[1], H8[2] -> H8[4] (EXACT JB = 0.505!)."""
    rng = np.random.default_rng(3200 + seed)
    basis = _haar_ortho(32, rng)
    U0, Up = basis[:16, :], basis[16:32, :]
    X = rng.standard_normal((n_tr + n_va, 32))
    s, sp = X @ U0.T, X @ Up.T
    v = _zscore(np.column_stack([np.abs(np.abs(s[:, 2 * j]) + np.abs(s[:, 2 * j + 1]) - 1.25) - 0.55 for j in range(8)]))
    vp = _zscore(np.column_stack([np.abs(np.abs(sp[:, 2 * j]) + np.abs(sp[:, 2 * j + 1]) - 1.25) - 0.55 for j in range(8)]))
    H8 = _hadamard(8)
    y1_c = _zscore((v @ H8[1])[:, None]).ravel().astype(np.float32)
    y2_c = _zscore((v @ H8[2])[:, None]).ravel().astype(np.float32)
    y1_b = ((v @ H8[1]) > 0.0).astype(np.float32)
    y2_b = ((v @ H8[2]) > 0.0).astype(np.float32)
    yb = ((v @ H8[4]) > 0.0).astype(np.float32)
    yp = ((vp @ H8[4]) > 0.0).astype(np.float32)
    return {
        "X_tr": X[:n_tr], "X_va": X[n_tr:], "X_few": X[:n_few],
        "y1_tr": y1_c[:n_tr], "y1_va": y1_c[n_tr:], "y2_tr": y2_c[:n_tr], "y2_va": y2_c[n_tr:],
        "y1_bin_va": y1_b[n_tr:], "y2_bin_va": y2_b[n_tr:],
        "ypc_tr": np.column_stack([y1_c[:n_tr], y2_c[:n_tr]]), "ypc_va": np.column_stack([y1_c[n_tr:], y2_c[n_tr:]]),
        "yb3_tr": yb[:n_tr], "yb3_few": yb[:n_few], "yb3_va": yb[n_tr:],
        "ypp_few": yp[:n_few], "ypp_va": yp[n_tr:],
        "loss_type": "mse",
    }


def _make_d3_hiernet(seed: int, beta: float = 0.10, n_tr: int = 20000, n_va: int = 4000, n_few: int = 400) -> Dict[str, Any]:
    """HierNet-2Fold-Block (beta=0.10) with H8[1], H8[4] -> H8[2] (EXACT JB = 0.513!)."""
    rng = np.random.default_rng(3400 + seed)
    basis = _haar_ortho(32, rng)
    U1, Up = basis[:8, :], basis[8:16, :]
    U2a, U2b = _haar_ortho(4, rng), _haar_ortho(4, rng)
    U2pa, U2pb = _haar_ortho(4, rng), _haar_ortho(4, rng)
    mu = math.sqrt(2.0 / math.pi)
    psi = lambda u: _zscore(np.abs(u) - mu + beta * u)
    X = rng.standard_normal((n_tr + n_va, 32))
    h1 = psi(X @ U1.T)
    z2 = np.hstack([psi(h1[:, :4] @ U2a.T), psi(h1[:, 4:] @ U2b.T)])
    hp = psi(X @ Up.T)
    zp = np.hstack([psi(hp[:, :4] @ U2pa.T), psi(hp[:, 4:] @ U2pb.T)])
    H8 = _hadamard(8)
    y1_c = _zscore((z2 @ H8[1])[:, None]).ravel().astype(np.float32)
    y2_c = _zscore((z2 @ H8[4])[:, None]).ravel().astype(np.float32)
    y1_b = ((z2 @ H8[1]) > 0.0).astype(np.float32)
    y2_b = ((z2 @ H8[4]) > 0.0).astype(np.float32)
    yb = ((z2 @ H8[2]) > 0.0).astype(np.float32)
    yp = ((zp @ H8[2]) > 0.0).astype(np.float32)
    return {
        "X_tr": X[:n_tr], "X_va": X[n_tr:], "X_few": X[:n_few],
        "y1_tr": y1_c[:n_tr], "y1_va": y1_c[n_tr:], "y2_tr": y2_c[:n_tr], "y2_va": y2_c[n_tr:],
        "y1_bin_va": y1_b[n_tr:], "y2_bin_va": y2_b[n_tr:],
        "ypc_tr": np.column_stack([y1_c[:n_tr], y2_c[:n_tr]]), "ypc_va": np.column_stack([y1_c[n_tr:], y2_c[n_tr:]]),
        "yb3_tr": yb[:n_tr], "yb3_few": yb[:n_few], "yb3_va": yb[n_tr:],
        "ypp_few": yp[:n_few], "ypp_va": yp[n_tr:],
        "loss_type": "mse",
    }


def _make_d3_absfold(seed: int, n_tr: int = 20000, n_va: int = 4000, n_few: int = 400) -> Dict[str, Any]:
    """Zero-linear 3-fold D3-AbsFold (16->8->4->|v|, [0+1, 2+3]->[0-1], JB=0.503)."""
    rng = np.random.default_rng(3600 + seed)
    basis = _haar_ortho(32, rng)
    U0, Up = basis[:16, :], basis[16:32, :]
    X = rng.standard_normal((n_tr + n_va, 32))

    def _fold(s: np.ndarray) -> np.ndarray:
        f1 = _zscore(np.abs(s[:, 0::2]) + np.abs(s[:, 1::2]) - 1.25)
        f2 = _zscore(np.abs(f1[:, 0::2]) + np.abs(f1[:, 1::2]) - 1.25)
        return _zscore(np.abs(f2) - np.median(np.abs(f2), axis=0, keepdims=True))

    z3 = _fold(X @ U0.T)
    zp = _fold(X @ Up.T)
    y1_c = _zscore((z3[:, 0] + z3[:, 1])[:, None]).ravel().astype(np.float32)
    y2_c = _zscore((z3[:, 2] + z3[:, 3])[:, None]).ravel().astype(np.float32)
    y1_b = ((z3[:, 0] + z3[:, 1]) > 0.0).astype(np.float32)
    y2_b = ((z3[:, 2] + z3[:, 3]) > 0.0).astype(np.float32)
    yb = ((z3[:, 0] - z3[:, 1]) > 0.0).astype(np.float32)
    yp = ((zp[:, 0] - zp[:, 1]) > 0.0).astype(np.float32)
    return {
        "X_tr": X[:n_tr], "X_va": X[n_tr:], "X_few": X[:n_few],
        "y1_tr": y1_c[:n_tr], "y1_va": y1_c[n_tr:], "y2_tr": y2_c[:n_tr], "y2_va": y2_c[n_tr:],
        "y1_bin_va": y1_b[n_tr:], "y2_bin_va": y2_b[n_tr:],
        "ypc_tr": np.column_stack([y1_c[:n_tr], y2_c[:n_tr]]), "ypc_va": np.column_stack([y1_c[n_tr:], y2_c[n_tr:]]),
        "yb3_tr": yb[:n_tr], "yb3_few": yb[:n_few], "yb3_va": yb[n_tr:],
        "ypp_few": yp[:n_few], "ypp_va": yp[n_tr:],
        "loss_type": "mse",
    }


# ---------------------------------------------------------------------------
# MLP Ladder Runner
# ---------------------------------------------------------------------------


def _run_mlp_cell(
    cell_name: str,
    depth_D: int,
    dims: Sequence[int],
    activation: str,
    make_fn,
    src_steps: int,
    n_few: int,
    seeds: Sequence[int],
    src_bs: int = 256,
    src_lr: float = 3e-3,
) -> Dict[str, Any]:
    n_hid = len(dims) - 2
    fr_mat = np.zeros((len(seeds), n_hid + 1), dtype=np.float64)
    ft_mat = np.zeros((len(seeds), n_hid + 1), dtype=np.float64)
    pp_mat = np.zeros((len(seeds), n_hid + 1), dtype=np.float64)
    m1_accs, m2_accs, pc_accs = [], [], []
    jbs, lin_accs, f1l_accs, full1l_accs = [], [], [], []
    pos_k, pos_zs, pos_dcs = [], [], []
    ort_k, ort_zs = [], []
    mem_k, mem_zs = [], []
    max_norm_err = 0.0

    for si, sd in enumerate(seeds):
        ds = make_fn(sd)
        ds_o = make_fn(sd + 5000)  # independent random U_0 -> Ortho control!
        ltype = ds["loss_type"]

        xt = torch.tensor(ds["X_tr"], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(ds["X_va"], dtype=torch.float32, device=DEVICE)
        xf = torch.tensor(ds["X_few"], dtype=torch.float32, device=DEVICE)
        y1t = torch.tensor(ds["y1_tr"], dtype=torch.float32, device=DEVICE)
        y1v = torch.tensor(ds["y1_va"], dtype=torch.float32, device=DEVICE)
        y2t = torch.tensor(ds["y2_tr"], dtype=torch.float32, device=DEVICE)
        y2v = torch.tensor(ds["y2_va"], dtype=torch.float32, device=DEVICE)
        ypct = torch.tensor(ds["ypc_tr"], dtype=torch.float32, device=DEVICE)
        ypcv = torch.tensor(ds["ypc_va"], dtype=torch.float32, device=DEVICE)
        yb3f = torch.tensor(ds["yb3_few"], dtype=torch.float32, device=DEVICE)
        yb3v = torch.tensor(ds["yb3_va"], dtype=torch.float32, device=DEVICE)
        yppf = torch.tensor(ds["ypp_few"], dtype=torch.float32, device=DEVICE)
        yppv = torch.tensor(ds["ypp_va"], dtype=torch.float32, device=DEVICE)

        jbs.append(ce.empirical_joint_bayes([ds["y1_bin_va"], ds["y2_bin_va"]], ds["yb3_va"]))
        sc = _shortcut_audits(ds["X_tr"], ds["yb3_tr"], ds["X_va"], ds["yb3_va"], n_few=n_few, seed=sd)
        lin_accs.append(sc["lin_acc"]); f1l_accs.append(sc["one_layer_few"]); full1l_accs.append(sc["one_layer_full"])

        m1, a1 = _train_model(smr.SmallMLP(dims, activation=activation, bias=True), xt, y1t, xv, y1v, steps=src_steps, batch_size=src_bs, lr=src_lr, wd=1e-3, seed=sd * 10 + 1, loss_type=ltype)
        m2, a2 = _train_model(smr.SmallMLP(dims, activation=activation, bias=True), xt, y2t, xv, y2v, steps=src_steps, batch_size=src_bs, lr=src_lr, wd=1e-3, seed=sd * 10 + 2, loss_type=ltype)
        d_pc = list(dims[:-1]) + [2]
        mpc, apc = _train_model(smr.SmallMLP(d_pc, activation=activation, bias=True), xt, ypct, xv, ypcv, steps=src_steps, batch_size=src_bs, lr=src_lr, wd=1e-3, seed=sd * 10 + 3, loss_type=ltype)
        m1_accs.append(a1); m2_accs.append(a2); pc_accs.append(apc)

        # Negative controls: Ortho & Memorizer
        xto = torch.tensor(ds_o["X_tr"], dtype=torch.float32, device=DEVICE)
        xvo = torch.tensor(ds_o["X_va"], dtype=torch.float32, device=DEVICE)
        mo, _ = _train_model(smr.SmallMLP(dims, activation=activation, bias=True), xto, torch.tensor(ds_o["y2_tr"], device=DEVICE), xvo, torch.tensor(ds_o["y2_va"], device=DEVICE), steps=src_steps, batch_size=src_bs, lr=src_lr, wd=1e-3, seed=sd * 10 + 4, loss_type=ltype)
        rng_m = np.random.default_rng(sd + 7777)
        ym = ds["y1_tr"].copy()
        rng_m.shuffle(ym)
        mm, _ = _train_model(smr.SmallMLP(dims, activation=activation, bias=True), xt, torch.tensor(ym, device=DEVICE), xv, y1v, steps=min(1000, src_steps), lr=3e-3, wd=1e-3, seed=sd * 10 + 5, loss_type=ltype)

        # PR-CondRepCore localizer (strictly data-free!)
        loc_p = ce.pr_cond_repcore_localize(m1, m2, arch="mlp", n_probes=2048, n_null=24, z_thresh=2.0, dc_thresh=0.03, seed=sd)
        loc_o = ce.pr_cond_repcore_localize(m1, mo, arch="mlp", n_probes=2048, n_null=24, z_thresh=2.0, dc_thresh=0.03, seed=sd + 100)
        loc_m = ce.pr_cond_repcore_localize(m1, mm, arch="mlp", n_probes=2048, n_null=24, z_thresh=2.0, dc_thresh=0.03, seed=sd + 200)
        pos_k.append(loc_p["k_star_pred"]); pos_zs.append(loc_p["z_cond_per_layer"]); pos_dcs.append(loc_p["delta_c_per_layer"])
        ort_k.append(loc_o["k_star_pred"]); ort_zs.append(loc_o["z_cond_per_layer"])
        mem_k.append(loc_m["k_star_pred"]); mem_zs.append(loc_m["z_cond_per_layer"])

        # Progressive Layer-k reset on PurifyCore (binary unseen B3 & B3_perp!)
        pc_b3 = copy.deepcopy(mpc)
        pc_b3.linears[-1] = nn.Linear(dims[-2], 1, bias=True)
        ref = smr.SmallMLP(dims, activation=activation, bias=True)
        _set_seed(sd + 500)
        for mod in ref.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
        ref_norms = {k: float(torch.linalg.norm(p.detach().double()).item()) for k, p in ref.named_parameters() if p.requires_grad}

        for k in range(0, n_hid + 1):
            _set_seed(sd * 100 + 700)
            m_fr = copy.deepcopy(pc_b3)
            for i in range(k, len(m_fr.linears)):
                m_fr.linears[i].reset_parameters()
            nm = ce.full_tensor_norm_match(m_fr, ref_norms, inplace=True, tol=1e-6, strict=True)
            max_norm_err = max(max_norm_err, nm["max_rel_err"])
            _, a_fr = _train_model(m_fr, xf, yb3f, xv, yb3v, steps=550, batch_size=128, lr=4e-3, wd=1e-3, seed=sd * 100 + 800, freeze_prefix_linears=k)
            fr_mat[si, k] = a_fr

            # Orthogonal specificity control B3_perp (frozen)
            _set_seed(sd * 100 + 700)
            m_pp = copy.deepcopy(pc_b3)
            for i in range(k, len(m_pp.linears)):
                m_pp.linears[i].reset_parameters()
            nm_p = ce.full_tensor_norm_match(m_pp, ref_norms, inplace=True, tol=1e-6, strict=True)
            max_norm_err = max(max_norm_err, nm_p["max_rel_err"])
            _, a_pp = _train_model(m_pp, xf, yppf, xv, yppv, steps=550, batch_size=128, lr=4e-3, wd=1e-3, seed=sd * 100 + 801, freeze_prefix_linears=k)
            pp_mat[si, k] = a_pp

            if k == 0:
                ft_mat[si, 0] = a_fr
            else:
                _set_seed(sd * 100 + 700)
                m_ft = copy.deepcopy(pc_b3)
                for i in range(k, len(m_ft.linears)):
                    m_ft.linears[i].reset_parameters()
                nm_t = ce.full_tensor_norm_match(m_ft, ref_norms, inplace=True, tol=1e-6, strict=True)
                max_norm_err = max(max_norm_err, nm_t["max_rel_err"])
                _, a_ft = _train_model(m_ft, xf, yb3f, xv, yb3v, steps=500, batch_size=128, lr=1.5e-3, wd=1e-3, seed=sd * 100 + 800, freeze_prefix_linears=0)
                ft_mat[si, k] = a_ft

    loso_fr = ce.loso_interior_peak_test(fr_mat, keep_all_col=-1)
    loso_ft = ce.loso_interior_peak_test(ft_mat, keep_all_col=-1)
    k_star_fr = int(loso_fr["k_mode"])
    spec_at_kstar = fr_mat[:, k_star_fr] - pp_mat[:, k_star_fr]

    return {
        "cell": cell_name,
        "arch": f"mlp_{activation}",
        "depth_D": int(depth_D),
        "dims": list(dims),
        "n_hid": int(n_hid),
        "n_seeds": len(seeds),
        "mean_jb": float(np.mean(jbs)), "max_jb": float(np.max(jbs)),
        "mean_lin_acc": float(np.mean(lin_accs)),
        "mean_1L_few": float(np.mean(f1l_accs)),
        "mean_1L_full": float(np.mean(full1l_accs)),
        "mean_M1": float(np.mean(m1_accs)), "min_M1": float(np.min(m1_accs)),
        "mean_M2": float(np.mean(m2_accs)), "min_M2": float(np.min(m2_accs)),
        "mean_PC": float(np.mean(pc_accs)),
        "max_norm_rel_err": float(max_norm_err),
        "FR_matrix": fr_mat.tolist(),
        "FT_matrix": ft_mat.tolist(),
        "FR_mean_per_k": np.mean(fr_mat, axis=0).tolist(),
        "FT_mean_per_k": np.mean(ft_mat, axis=0).tolist(),
        "perp_FR_mean_per_k": np.mean(pp_mat, axis=0).tolist(),
        "delta_spec_at_kstar_FR": float(np.mean(spec_at_kstar)),
        "loso_FR": {k: v for k, v in loso_fr.items() if k not in ("loso_accs", "keep_all_accs", "diffs")},
        "loso_FT": {k: v for k, v in loso_ft.items() if k not in ("loso_accs", "keep_all_accs", "diffs")},
        "wilcoxon_loso_FR_vs": {
            f"const_k{c}": _paired_wilcoxon(loso_fr["loso_accs"], fr_mat[:, c])
            for c in range(1, min(4, n_hid + 1))
        },
        "wilcoxon_loso_FT_vs": {
            f"const_k{c}": _paired_wilcoxon(loso_ft["loso_accs"], ft_mat[:, c])
            for c in range(1, min(4, n_hid + 1))
        },
        "pr_cond_pos_k": pos_k,
        "pr_cond_pos_z_mean": np.mean(pos_zs, axis=0).tolist(),
        "pr_cond_pos_z_per_seed": pos_zs,
        "pr_cond_pos_dc_per_seed": pos_dcs,
        "pr_cond_ortho_k": ort_k,
        "pr_cond_ortho_z_mean": np.mean(ort_zs, axis=0).tolist(),
        "pr_cond_mem_k": mem_k,
        "pr_cond_mem_z_mean": np.mean(mem_zs, axis=0).tolist(),
    }


# ---------------------------------------------------------------------------
# Exploratory Cross-Architecture Cells (Pre-RMSNorm ResMLP & 2L Transformer)
# ---------------------------------------------------------------------------


def _run_resmlp_cell(cell_name: str, depth_D: int, make_fn, seeds: Sequence[int]) -> Dict[str, Any]:
    n_blk = 4
    fr_mat = np.zeros((len(seeds), n_blk + 2), dtype=np.float64)  # k=0..5 (0=scratch, 1=in_proj, 2..5=blocks)
    m1_accs, m2_accs = [], []
    pos_k, pos_zs, ort_k, mem_k = [], [], [], []
    max_norm_err = 0.0

    for si, sd in enumerate(seeds):
        ds = make_fn(sd)
        ds_o = make_fn(sd + 5000)
        ltype = ds["loss_type"]
        xt = torch.tensor(ds["X_tr"], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(ds["X_va"], dtype=torch.float32, device=DEVICE)
        xf = torch.tensor(ds["X_few"], dtype=torch.float32, device=DEVICE)
        y1t = torch.tensor(ds["y1_tr"], dtype=torch.float32, device=DEVICE)
        y1v = torch.tensor(ds["y1_va"], dtype=torch.float32, device=DEVICE)
        y2t = torch.tensor(ds["y2_tr"], dtype=torch.float32, device=DEVICE)
        y2v = torch.tensor(ds["y2_va"], dtype=torch.float32, device=DEVICE)
        yb3f = torch.tensor(ds["yb3_few"], dtype=torch.float32, device=DEVICE)
        yb3v = torch.tensor(ds["yb3_va"], dtype=torch.float32, device=DEVICE)
        ypct = torch.tensor(ds["ypc_tr"], dtype=torch.float32, device=DEVICE)
        ypcv = torch.tensor(ds["ypc_va"], dtype=torch.float32, device=DEVICE)

        m1, a1 = _train_model(smr.SmallResMLP(32, 32, 1, n_blocks=n_blk, bias=True), xt, y1t, xv, y1v, steps=1200, lr=3e-3, wd=1e-3, seed=sd * 10 + 1, loss_type=ltype)
        m2, a2 = _train_model(smr.SmallResMLP(32, 32, 1, n_blocks=n_blk, bias=True), xt, y2t, xv, y2v, steps=1200, lr=3e-3, wd=1e-3, seed=sd * 10 + 2, loss_type=ltype)
        mpc, _ = _train_model(smr.SmallResMLP(32, 32, 2, n_blocks=n_blk, bias=True), xt, ypct, xv, ypcv, steps=1200, lr=3e-3, wd=1e-3, seed=sd * 10 + 3, loss_type=ltype)
        m1_accs.append(a1); m2_accs.append(a2)

        xto = torch.tensor(ds_o["X_tr"], dtype=torch.float32, device=DEVICE)
        xvo = torch.tensor(ds_o["X_va"], dtype=torch.float32, device=DEVICE)
        mo, _ = _train_model(smr.SmallResMLP(32, 32, 1, n_blocks=n_blk, bias=True), xto, torch.tensor(ds_o["y2_tr"], device=DEVICE), xvo, torch.tensor(ds_o["y2_va"], device=DEVICE), steps=1200, lr=3e-3, wd=1e-3, seed=sd * 10 + 4, loss_type=ltype)
        rng_m = np.random.default_rng(sd + 8888)
        ym = ds["y1_tr"].copy()
        rng_m.shuffle(ym)
        mm, _ = _train_model(smr.SmallResMLP(32, 32, 1, n_blocks=n_blk, bias=True), xt, torch.tensor(ym, device=DEVICE), xv, y1v, steps=900, lr=3e-3, wd=1e-3, seed=sd * 10 + 5, loss_type=ltype)

        lp = ce.pr_cond_repcore_localize(m1, m2, arch="resmlp", n_probes=2048, n_null=20, seed=sd)
        lo = ce.pr_cond_repcore_localize(m1, mo, arch="resmlp", n_probes=2048, n_null=20, seed=sd + 100)
        lm = ce.pr_cond_repcore_localize(m1, mm, arch="resmlp", n_probes=2048, n_null=20, seed=sd + 200)
        pos_k.append(lp["k_star_pred"]); pos_zs.append(lp["z_cond_per_layer"])
        ort_k.append(lo["k_star_pred"]); mem_k.append(lm["k_star_pred"])

        # Progressive block reset FR
        ref = smr.SmallResMLP(32, 32, 1, n_blocks=n_blk, bias=True)
        ref_norms = {k: float(torch.linalg.norm(p.detach().double()).item()) for k, p in ref.named_parameters() if p.requires_grad}
        pc_b3 = copy.deepcopy(mpc)
        pc_b3.out_proj = nn.Linear(32, 1, bias=True)
        for k in range(n_blk + 2):
            _set_seed(sd * 100 + 700)
            mf = copy.deepcopy(pc_b3)
            if k == 0:
                mf.in_proj.reset_parameters()
            for b_idx in range(max(0, k - 1), n_blk):
                for mod in mf.blocks[b_idx].modules():
                    if isinstance(mod, nn.Linear):
                        mod.reset_parameters()
            mf.out_proj.reset_parameters()
            nm = ce.full_tensor_norm_match(mf, ref_norms, inplace=True, tol=1e-6, strict=True)
            max_norm_err = max(max_norm_err, nm["max_rel_err"])
            _, afr = _train_model(mf, xf, yb3f, xv, yb3v, steps=500, batch_size=128, lr=4e-3, wd=1e-3, seed=sd * 100 + 800, freeze_resmlp_k=k)
            fr_mat[si, k] = afr

    loso = ce.loso_interior_peak_test(fr_mat, keep_all_col=-1)
    return {
        "cell": cell_name, "arch": "resmlp_4blk", "depth_D": depth_D, "n_seeds": len(seeds),
        "mean_M1": float(np.mean(m1_accs)), "mean_M2": float(np.mean(m2_accs)),
        "FR_mean_per_k": np.mean(fr_mat, axis=0).tolist(),
        "loso_FR": {k: v for k, v in loso.items() if k not in ("loso_accs", "keep_all_accs", "diffs")},
        "max_norm_rel_err": float(max_norm_err),
        "pr_cond_pos_k": pos_k, "pr_cond_pos_z_mean": np.mean(pos_zs, axis=0).tolist(),
        "pr_cond_ortho_k": ort_k, "pr_cond_mem_k": mem_k,
    }


def _run_transformer_z17_cell(seeds: Sequence[int]) -> Dict[str, Any]:
    p = 17
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    toks = np.stack([a, b], axis=1)
    ta = 2.0 * math.pi * a / float(p)
    tb = 2.0 * math.pi * b / float(p)
    y1 = np.cos(ta + tb).astype(np.float32)
    y2 = np.cos(ta - tb).astype(np.float32)
    yo = np.cos(4.0 * ta + 4.0 * tb).astype(np.float32)

    m1_accs, m2_accs, mo_accs = [], [], []
    pos_k, pos_zs, ort_k, mem_k = [], [], [], []
    for sd in seeds:
        rng = np.random.default_rng(4200 + sd)
        perm = rng.permutation(p * p)
        n_tr = int(0.8 * p * p)
        Ttr = torch.tensor(toks[perm[:n_tr]], dtype=torch.long, device=DEVICE)
        Tva = torch.tensor(toks[perm[n_tr:]], dtype=torch.long, device=DEVICE)

        def _tr(y_arr, wd_v, s_id, steps=2000):
            _set_seed(s_id)
            m = smr.SmallTransformer(vocab_size=p, d_model=32, n_heads=2, n_layers=2, d_out=1, max_seq_len=2, bias=True).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd_v)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            yt = torch.tensor(y_arr[perm[:n_tr]], device=DEVICE)
            yv = torch.tensor(y_arr[perm[n_tr:]], device=DEVICE)
            for _ in range(steps):
                loss = F.mse_loss(m(Ttr).squeeze(-1), yt)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            m.eval()
            with torch.no_grad():
                acc = float(((m(Tva).squeeze(-1) > 0.0).float() == (yv > 0.0).float()).float().mean().item())
            return m.cpu(), acc

        ma, aa = _tr(y1, 0.1, sd * 10 + 1)
        mb, ab = _tr(y2, 0.1, sd * 10 + 2)
        mo, ao = _tr(yo, 0.1, sd * 10 + 3)
        ym = y1.copy(); rng.shuffle(ym)
        mm, _ = _tr(ym, 0.01, sd * 10 + 4, steps=1500)
        m1_accs.append(aa); m2_accs.append(ab); mo_accs.append(ao)

        lp = ce.pr_cond_repcore_localize(ma, mb, arch="transformer", n_probes=289, n_null=20, seed=sd, seq_len=2)
        lo = ce.pr_cond_repcore_localize(ma, mo, arch="transformer", n_probes=289, n_null=20, seed=sd + 100, seq_len=2)
        lm = ce.pr_cond_repcore_localize(ma, mm, arch="transformer", n_probes=289, n_null=20, seed=sd + 200, seq_len=2)
        pos_k.append(lp["k_star_pred"]); pos_zs.append(lp["z_cond_per_layer"])
        ort_k.append(lo["k_star_pred"]); mem_k.append(lm["k_star_pred"])

    return {
        "cell": "Transformer_2L_T1_Z17_k1", "arch": "transformer_2L", "depth_D": 1, "n_seeds": len(seeds),
        "mean_M1": float(np.mean(m1_accs)), "mean_M2": float(np.mean(m2_accs)), "mean_Mo": float(np.mean(mo_accs)),
        "pr_cond_pos_k": pos_k, "pr_cond_pos_z_mean": np.mean(pos_zs, axis=0).tolist(),
        "pr_cond_ortho_k": ort_k, "pr_cond_mem_k": mem_k,
    }


def _compute_p3_p4_verdicts(mlp_cells: Dict[str, Any]) -> Dict[str, Any]:
    # Converged MLP ladder cells (check G9 M1/M2 >= 0.80 honestly!)
    primary_mlp_names = [
        "D1_FamA_5L_ReLU", "D1_FamA_5L_GELU",
        "D2_DiamondMoat_5L_ReLU", "D2_DiamondMoat_5L_GELU",
        "D3_HierNet_6L_ReLU",
    ]
    d1_r = mlp_cells["D1_FamA_5L_ReLU"]
    d2_r = mlp_cells["D2_DiamondMoat_5L_ReLU"]
    d3_r = mlp_cells["D3_HierNet_6L_ReLU"]

    k1 = d1_r["loso_FR"]["k_mode"]
    k2 = d2_r["loso_FR"]["k_mode"]
    k3 = d3_r["loso_FR"]["k_mode"]
    order_ok = (k1 == 1) and (k2 >= 2) and (k3 >= 3)

    d2_vs_k1_fr = d2_r["wilcoxon_loso_FR_vs"]["const_k1"]
    d2_vs_k1_ft = d2_r["wilcoxon_loso_FT_vs"]["const_k1"]
    d2_ok = ((d2_vs_k1_ft["mean_diff"] >= 0.02 and d2_vs_k1_ft["p_greater"] < 0.01)
             or (d2_vs_k1_fr["mean_diff"] >= 0.05 and d2_vs_k1_fr["p_greater"] < 0.01))
    d2_kill = (d2_vs_k1_fr["mean_diff"] <= 0 or d2_vs_k1_fr["p_greater"] >= 0.05) and (d2_vs_k1_ft["mean_diff"] <= 0 or d2_vs_k1_ft["p_greater"] >= 0.05)

    d3_vs_k1_fr = d3_r["wilcoxon_loso_FR_vs"]["const_k1"]
    d3_vs_k2_fr = d3_r["wilcoxon_loso_FR_vs"]["const_k2"]
    d3_vs_k1_ft = d3_r["wilcoxon_loso_FT_vs"]["const_k1"]
    d3_vs_k2_ft = d3_r["wilcoxon_loso_FT_vs"]["const_k2"]
    d3_ok = (
        (d3_vs_k1_fr["mean_diff"] >= 0.04 and d3_vs_k2_fr["mean_diff"] >= 0.015 and d3_vs_k1_fr["p_greater"] < 0.02 and d3_vs_k2_fr["p_greater"] < 0.02)
        or (d3_vs_k1_ft["mean_diff"] >= 0.04 and d3_vs_k2_ft["mean_diff"] >= 0.015 and d3_vs_k1_ft["p_greater"] < 0.02 and d3_vs_k2_ft["p_greater"] < 0.02)
    )
    d3_kill = (d3_vs_k1_fr["mean_diff"] <= 0 or d3_vs_k1_fr["p_greater"] >= 0.05) and (d3_vs_k1_ft["mean_diff"] <= 0 or d3_vs_k1_ft["p_greater"] >= 0.05)

    ka_beats = sum(1 for c in (d1_r, d2_r, d3_r) if c["loso_FR"]["p_greater"] < 0.05 and c["delta_spec_at_kstar_FR"] >= 0.10)
    shortcut_kill = any(c["mean_lin_acc"] > 0.60 or c["mean_1L_few"] > 0.62 for c in (d2_r, d3_r))
    src_g9_kill = any(min(c["mean_M1"], c["mean_M2"]) < 0.80 for c in (d1_r, d2_r, d3_r))

    if d2_kill or d3_kill or shortcut_kill or src_g9_kill:
        p3_verdict = "REFUTED"
    elif order_ok and d2_ok and d3_ok and ka_beats >= 2:
        p3_verdict = "CORROBORATED"
    else:
        p3_verdict = "PARTIAL"

    # --- P4: Per-seed oracle capture & 10k stratified permutation ---
    caps_pred, caps_k1, caps_k2, caps_k3 = [], [], [], []
    med_caps = {"pred": [], "k1": [], "k2": [], "k3": []}
    z_all, mg_all, strata_all, neg_l_all, ind_l1_all = [], [], [], [], []
    d1_exact_k1 = []
    d1_leak_kge2 = []
    ctrl_rej = []

    for nm in primary_mlp_names:
        c = mlp_cells[nm]
        mat = np.asarray(c["FR_matrix"], dtype=np.float64)
        n_s, n_cols = mat.shape
        n_hid = c["n_hid"]
        med_k = int(round(float(np.median(c["pr_cond_pos_k"]))))
        for si in range(n_s):
            k0_a = mat[si, 0]
            best_a = float(np.max(mat[si, :]))
            denom = max(best_a - k0_a, 1e-6)
            kp = int(min(max(0, c["pr_cond_pos_k"][si]), n_hid))
            caps_pred.append((mat[si, kp] - k0_a) / denom)
            caps_k1.append((mat[si, 1] - k0_a) / denom)
            caps_k2.append((mat[si, 2] - k0_a) / denom)
            caps_k3.append((mat[si, 3] - k0_a) / denom)
            med_caps["pred"].append((mat[si, min(max(0, med_k), n_hid)] - k0_a) / denom)
            med_caps["k1"].append((mat[si, 1] - k0_a) / denom)
            med_caps["k2"].append((mat[si, 2] - k0_a) / denom)
            med_caps["k3"].append((mat[si, 3] - k0_a) / denom)

            for l_idx in range(n_hid):
                z_all.append(float(c["pr_cond_pos_z_per_seed"][si][l_idx]))
                mg_all.append(float(mat[si, l_idx + 1] - mat[si, l_idx]))
                strata_all.append(f"{nm}_L{l_idx + 1}")
                neg_l_all.append(float(-(l_idx + 1)))
                ind_l1_all.append(1.0 if l_idx == 0 else 0.0)

        if c["depth_D"] == 1:
            d1_exact_k1.extend([1.0 if k == 1 else 0.0 for k in c["pr_cond_pos_k"]])
            d1_leak_kge2.extend([1.0 if k >= 2 else 0.0 for k in c["pr_cond_pos_k"]])
        ctrl_rej.extend([1.0 if k == 0 else 0.0 for k in c["pr_cond_ortho_k"]])
        ctrl_rej.extend([1.0 if k == 0 else 0.0 for k in c["pr_cond_mem_k"]])

    # Also build cell-level strata for within-cell-across-layer permutation!
    strata_cell = []
    for nm in primary_mlp_names:
        c = mlp_cells[nm]
        for _si in range(len(c["FR_matrix"])):
            for _l in range(c["n_hid"]):
                strata_cell.append(nm)

    strat_cell_layer = ce.stratified_permutation_spearman(z_all, mg_all, strata_all, n_perm=10000, seed=42)
    strat_cell = ce.stratified_permutation_spearman(z_all, mg_all, strata_cell, n_perm=10000, seed=43)
    rho_neg_l = float(stats.spearmanr(neg_l_all, mg_all).statistic)
    rho_ind_l1 = float(stats.spearmanr(ind_l1_all, mg_all).statistic)

    w_vs_k1 = _paired_wilcoxon(caps_pred, caps_k1)
    w_vs_k2 = _paired_wilcoxon(caps_pred, caps_k2)
    w_vs_k3 = _paired_wilcoxon(caps_pred, caps_k3)

    d1_ex_rate = float(np.mean(d1_exact_k1))
    d1_leak_rate = float(np.mean(d1_leak_kge2))
    ctrl_rej_rate = float(np.mean(ctrl_rej))

    p4_pass = (
        (w_vs_k1["mean_diff"] > 0 and w_vs_k1["p_greater"] < 0.05)
        and (w_vs_k2["mean_diff"] > 0 and w_vs_k2["p_greater"] < 0.05)
        and (d1_ex_rate >= 0.80)
        and (ctrl_rej_rate >= 0.90)
        and (strat_cell_layer["spearman_rho"] > 0 and strat_cell_layer["p_two_sided"] < 0.01)
        and (strat_cell_layer["spearman_rho"] > rho_neg_l)
        and (strat_cell_layer["spearman_rho"] > rho_ind_l1)
    )
    p4_kill = (
        (w_vs_k1["mean_diff"] <= 0 or w_vs_k1["p_greater"] >= 0.05)
        or (w_vs_k2["mean_diff"] <= 0 or w_vs_k2["p_greater"] >= 0.05)
        or (d1_leak_rate > 0.30)
        or (ctrl_rej_rate < 0.85)
        or (strat_cell_layer["p_two_sided"] >= 0.05)
    )
    p4_verdict = "REFUTED" if p4_kill else ("CORROBORATED" if p4_pass else "PARTIAL")

    return {
        "P3": {
            "verdict": p3_verdict,
            "k_modes_FR": {"D1_ReLU": k1, "D2_ReLU": k2, "D3_HierNet_ReLU": k3},
            "order_ok": bool(order_ok),
            "d2_ok": bool(d2_ok), "d2_kill": bool(d2_kill),
            "d3_ok": bool(d3_ok), "d3_kill": bool(d3_kill),
            "keep_all_beats_of_3": int(ka_beats),
            "shortcut_kill": bool(shortcut_kill),
            "src_g9_kill": bool(src_g9_kill),
        },
        "P4": {
            "verdict": p4_verdict,
            "per_seed_oracle_capture": {
                "PR_CondRepCore": float(np.mean(caps_pred)),
                "Const_k1": float(np.mean(caps_k1)),
                "Const_k2": float(np.mean(caps_k2)),
                "Const_k3": float(np.mean(caps_k3)),
                "wilcoxon_vs_k1": w_vs_k1,
                "wilcoxon_vs_k2": w_vs_k2,
                "wilcoxon_vs_k3": w_vs_k3,
            },
            "median_pred_oracle_capture": {k: float(np.mean(v)) for k, v in med_caps.items()},
            "d1_exact_k1_rate": d1_ex_rate,
            "d1_leak_kge2_rate": d1_leak_rate,
            "control_rejection_rate": ctrl_rej_rate,
            "stratified_perm_cell_layer": strat_cell_layer,
            "stratified_perm_cell": strat_cell,
            "pooled_spearman_neg_layer_idx": rho_neg_l,
            "pooled_spearman_ind_l1": rho_ind_l1,
        },
    }


def main() -> None:
    t0 = time.time()
    print(f"[P34] device={DEVICE}, N_SEEDS={N_SEEDS}", flush=True)
    mlp_cells: Dict[str, Any] = {}
    specs = [
        ("D1_FamA_5L_ReLU", 1, [32, 32, 32, 32, 32, 1], "relu", _make_d1_fama, 1200, 320, 256, 3e-3),
        ("D1_FamA_5L_GELU", 1, [32, 32, 32, 32, 32, 1], "gelu", _make_d1_fama, 1200, 320, 256, 3e-3),
        ("D2_DiamondMoat_5L_ReLU", 2, [32, 64, 64, 64, 64, 1], "relu", _make_d2_diamond_moat, 3000, 400, 512, 4e-3),
        ("D2_DiamondMoat_5L_GELU", 2, [32, 64, 64, 64, 64, 1], "gelu", _make_d2_diamond_moat, 3000, 400, 512, 4e-3),
        ("D3_HierNet_6L_ReLU", 3, [32, 64, 64, 64, 64, 64, 1], "relu", lambda sd: _make_d3_hiernet(sd, beta=0.10), 3000, 400, 256, 3e-3),
        ("D3_AbsFold_6L_ReLU", 3, [32, 48, 48, 48, 48, 48, 1], "relu", _make_d3_absfold, 2600, 400, 256, 3e-3),
    ]
    for nm, D, dims, act, fn, steps, nf, sbs, slr in specs:
        tc = time.time()
        print(f"[P34] MLP {nm} ...", flush=True)
        res = _run_mlp_cell(nm, D, dims, act, fn, steps, nf, range(N_SEEDS), src_bs=sbs, src_lr=slr)
        mlp_cells[nm] = res
        print(
            f"  done {time.time()-tc:.1f}s | JB={res['max_jb']:.3f} Lin={res['mean_lin_acc']:.3f} 1Lf={res['mean_1L_few']:.3f} "
            f"M1={res['mean_M1']:.3f} M2={res['mean_M2']:.3f} | "
            f"k*_FR={res['loso_FR']['k_mode']} FR={[round(x,3) for x in res['FR_mean_per_k']]} | "
            f"k*_FT={res['loso_FT']['k_mode']} FT={[round(x,3) for x in res['FT_mean_per_k']]} | "
            f"PR_k={res['pr_cond_pos_k']} ort={res['pr_cond_ortho_k']} mem={res['pr_cond_mem_k']}",
            flush=True,
        )

    print("[P34] Exploratory Cross-Arch: ResMLP_4Blk (D1, D2) & Transformer_2L (T1_Z17) ...", flush=True)
    expl = {
        "ResMLP_4Blk_D1_FamA": _run_resmlp_cell("ResMLP_4Blk_D1_FamA", 1, _make_d1_fama, range(N_SEEDS)),
        "ResMLP_4Blk_D2_DiamondMoat": _run_resmlp_cell("ResMLP_4Blk_D2_DiamondMoat", 2, _make_d2_diamond_moat, range(N_SEEDS)),
        "Transformer_2L_T1_Z17_k1": _run_transformer_z17_cell(range(N_SEEDS)),
    }
    for nm, v in expl.items():
        print(f"  {nm}: M1={v['mean_M1']:.3f} M2={v['mean_M2']:.3f} pos_k={v['pr_cond_pos_k']} ort_k={v['pr_cond_ortho_k']} mem_k={v['pr_cond_mem_k']}", flush=True)

    verdicts = _compute_p3_p4_verdicts(mlp_cells)
    print(f"[P34] P3={verdicts['P3']['verdict']} | P4={verdicts['P4']['verdict']} | elapsed={time.time()-t0:.1f}s", flush=True)

    payload = {
        "predictions": ["P3", "P4"],
        "n_seeds": N_SEEDS,
        "device": str(DEVICE),
        "elapsed_sec": float(time.time() - t0),
        "mlp_cells": mlp_cells,
        "exploratory_cross_arch": expl,
        "verdict_summary": verdicts,
    }
    OUT_PATH.write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    print(f"[P34] Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
