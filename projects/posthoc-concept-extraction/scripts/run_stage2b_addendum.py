"""Stage 2b Bug-Fix Addendum (Strictly Separated from Immutable Stage 2a Primary Runs).

Archival Stage 2b provenance script (originally executed under ce_operators /
small_matrix_rmt; packaged standalone as concept_extraction v0.1.0 in ../src/).

Targeted Stage 2b follow-up preserving full Stage 2a immutability:
  - NEVER touches run_p1..p6_*.py, results/p1..p6_*.json, or results/stage2_scorecard.json.
  - Uses patched ce_operators.py (Theorem-4 full-trunk input-rotation null in
    _select_repcore_rank_null + 'sv15' / 'energy95' rank modes in _resolve_r_list).
  - Strictly 3-way disjoint (X_tr, X_few, X_va) across all transfer cells.
  - Strict two-sided Wilcoxon (p_two_sided) primary + p_greater secondary, G10(1) < 1e-6,
    JSON allow_nan=False.

Outputs:
  - results/stage2b_p1b.json
  - results/stage2b_p2b.json
  - results/stage2b_p5b.json
  - results/stage2b_scorecard.json
"""

from __future__ import annotations

import copy
import hashlib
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _helmert_simplex(p: int, seed: int = 0) -> Tuple[np.ndarray, float]:
    raw = np.zeros((p, p - 1), dtype=np.float64)
    for k in range(1, p):
        raw[:k, k - 1] = 1.0 / math.sqrt(k * (k + 1))
        raw[k, k - 1] = -float(k) / math.sqrt(k * (k + 1))
    rng = np.random.default_rng(seed)
    E = raw @ _haar_ortho(p - 1, rng) * math.sqrt(p)
    sv = np.linalg.svd(E, compute_uv=False)
    return E, float(sv[0] / max(sv[-1], 1e-15))


def _z17_fourier_basis_in_helmert(E: np.ndarray, p: int, k: int = 1) -> np.ndarray:
    idx = np.arange(p, dtype=np.float64)
    theta = 2.0 * math.pi * k * idx / float(p)
    vc = (np.cos(theta) @ E) / float(p)
    vs = (np.sin(theta) @ E) / float(p)
    vc /= np.linalg.norm(vc)
    vs /= np.linalg.norm(vs)
    d1 = E.shape[1]
    u = np.zeros((4, 2 * d1), dtype=np.float64)
    u[0, :d1] = vc
    u[1, :d1] = vs
    u[2, d1:] = vc
    u[3, d1:] = vs
    return u


def _canon_layer1(model: nn.Module) -> np.ndarray:
    ws, bs, an, _ = smr.extract_sequential_linear_chain(model)
    cb = smr.canonical_balance_mlp(
        [np.asarray(w, dtype=np.float64) for w in ws],
        None if bs is None else [None if b is None else np.asarray(b, dtype=np.float64) for b in bs],
        activation=(an or "relu"),
    )
    return np.asarray(cb["W_hat"][0], dtype=np.float64)


def _train_mlp_phases(
    dims: Sequence[int],
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    phases: Sequence[Tuple[int, Optional[Sequence[float]]]],
    batch_size: int = 256,
    lr: float = 3e-3,
    wd: float = 1e-3,
    seed: int = 0,
    loss_type: str = "bce",
    freeze_prefix_linears: int = 0,
    model_init: Optional[nn.Module] = None,
    cosine: bool = True,
) -> Tuple[nn.Module, List[float]]:
    _set_seed(seed)
    mdl = (copy.deepcopy(model_init) if model_init is not None else smr.SmallMLP(dims, activation="relu", bias=True)).to(DEVICE)
    linears = [m for m in mdl.modules() if isinstance(m, nn.Linear)]
    for i, lin in enumerate(linears):
        req = i >= freeze_prefix_linears
        for p in lin.parameters():
            p.requires_grad = req
    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    total_steps = sum(st for st, _ in phases)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05) if cosine else None
    n = X_tr.shape[0]
    bs = min(batch_size, n)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 13)
    is_multi = Y_tr.ndim == 2 and Y_tr.shape[1] > 1

    mdl.train()
    for st, ws in phases:
        wt = None if ws is None else torch.tensor(ws, dtype=torch.float32, device=DEVICE)
        for _ in range(st):
            idx = torch.randint(0, n, (bs,), generator=gen, device=DEVICE) if bs < n else torch.arange(n, device=DEVICE)
            out = mdl(X_tr[idx])
            if not is_multi:
                out = out.squeeze(-1)
                loss = F.mse_loss(out, Y_tr[idx]) if loss_type == "mse" else F.binary_cross_entropy_with_logits(out, Y_tr[idx])
            else:
                if loss_type == "mse":
                    ls = (out - Y_tr[idx]) ** 2
                else:
                    ls = F.binary_cross_entropy_with_logits(out, Y_tr[idx], reduction="none")
                loss = (ls * wt[None, :]).mean() if wt is not None else ls.mean()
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
                accs = [float(((lv > 0.0).float() == (Y_va > 0.0).float()).float().mean().item())]
            else:
                accs = [float(((lv > 0.0).float() == Y_va).float().mean().item())]
        else:
            if loss_type == "mse":
                accs = [float(((lv[:, h] > 0.0).float() == (Y_va[:, h] > 0.0).float()).float().mean().item()) for h in range(Y_va.shape[1])]
            else:
                accs = [float(((lv[:, h] > 0.0).float() == Y_va[:, h]).float().mean().item()) for h in range(Y_va.shape[1])]
    return mdl.cpu(), accs


def _eval_l1_core(
    W1: np.ndarray,
    dims: Sequence[int],
    X_few: torch.Tensor,
    y_few: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    ref_norms: Dict[str, float],
    seed: int,
    freeze_l1: bool = True,
    wd: float = 1e-3,
    do_ft: bool = True,
) -> Dict[str, float]:
    max_err = 0.0
    out: Dict[str, float] = {}
    modes = [("FR", True, 550, 4e-3)]
    if do_ft:
        modes.append(("FT", False, 450, 2e-3))
    for mode, do_freeze, steps, lr in modes:
        if not freeze_l1 and mode == "FT":
            out["FT"] = out["FR"]
            continue
        _set_seed(seed + 700)
        mdl = smr.SmallMLP(dims, activation="relu", bias=True)
        if freeze_l1:
            with torch.no_grad():
                mdl.linears[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
                if mdl.linears[0].bias is not None:
                    mdl.linears[0].bias.zero_()
            t_norms = {k: v for k, v in ref_norms.items() if k != "linears.0.bias"}
            nm = ce.full_tensor_norm_match(mdl, t_norms, inplace=True, tol=1e-6, strict=True)
            max_err = max(max_err, nm["max_rel_err"])
        else:
            nm = ce.full_tensor_norm_match(mdl, ref_norms, inplace=True, tol=1e-6, strict=True)
            max_err = max(max_err, nm["max_rel_err"])
        _, accs = _train_mlp_phases(
            dims, X_few, y_few, X_va, y_va, phases=[(steps, None)],
            batch_size=128, lr=lr, wd=wd, seed=seed + 800, loss_type="bce",
            freeze_prefix_linears=(1 if (freeze_l1 and do_freeze) else 0), model_init=mdl, cosine=False,
        )
        out[mode] = accs[0]
    out["max_norm_rel_err"] = max_err
    return out


# ---------------------------------------------------------------------------
# 1. Stage 2b P1b Addendum: Z17 sv15/energy95 + FamA_Nuis gamma >= 2.0
# ---------------------------------------------------------------------------


def _run_p1b_cell(name: str, is_z17: bool, seeds: Sequence[int]) -> Dict[str, Any]:
    dims_eval = [32, 32, 32, 32, 32, 1]
    methods = [
        "GrassmannCore-ProjMean(sv15)-Proj",
        "GrassmannCore-ProjMean(sv15)-ETF",
        "GrassmannCore-ProjMean(energy95)-Proj",
        "GrassmannCore-ProjMean(GD)-Proj",
        "GrassmannCore-SpecGram-Proj",
        "SVD(NaiveAvg)-Proj",
        "SVD(NaiveAvg)-Raw",
        "AlignCore",
        "NaiveAvg",
        "B1_only",
        "PurifyCore_L1",
        "Scratch",
    ]
    primary = "GrassmannCore-ProjMean(sv15)-Proj"
    recs: Dict[str, Dict[str, List[float]]] = {mt: {"B3_FR": [], "B3_FT": [], "overlap": []} for mt in methods}
    src_accs, pc_accs, gammas, jb_pop, jb_val = [], [], [], [], []
    r_sv15, r_en95, r_gd, r_sg = [], [], [], []
    max_norm_err = 0.0

    for sd in seeds:
        if is_z17:
            p = 17
            E, _ = _helmert_simplex(p, seed=7000 + sd)
            U0 = _z17_fourier_basis_in_helmert(E, p, k=1)
            a = np.repeat(np.arange(p), p)
            b = np.tile(np.arange(p), p)
            X_all = np.hstack([E[a], E[b]])
            ta = 2.0 * math.pi * a / float(p)
            tb = 2.0 * math.pi * b / float(p)
            y_cont = [np.cos(ta + tb).astype(np.float32), np.cos(ta - tb).astype(np.float32), np.sin(ta + tb).astype(np.float32)]
            y_bin = [(yc > 0.0).astype(np.float32) for yc in y_cont]
            yb3 = (np.sin(ta - tb) > 0.0).astype(np.float32)
            # Exact 289-pair population JB!
            jb_pop.append(ce.empirical_joint_bayes(y_bin, yb3))

            rng = np.random.default_rng(7100 + sd)
            perm = rng.permutation(p * p)
            # Strict 3-way disjoint split: 185 train / 50 few / 54 val!
            i_tr, i_few, i_va = perm[:185], perm[185:235], perm[235:]
            jb_val.append(ce.empirical_joint_bayes([yb[i_va] for yb in y_bin], yb3[i_va]))
            X_tr, X_few, X_va = X_all[i_tr], X_all[i_few], X_all[i_va]
            y_src_tr = [yc[i_tr] for yc in y_cont]
            y_src_va = [yc[i_va] for yc in y_cont]
            y_pc_tr = np.column_stack([yc[i_tr] for yc in y_cont])
            y_pc_va = np.column_stack([yc[i_va] for yc in y_cont])
            y_b3_few, y_b3_va = yb3[i_few], yb3[i_va]
            ltype = "mse"
            src_phases = [(2500, None)]
            src_bs = len(i_tr)
            src_wd = 0.05
            eval_wd = 0.02
            src_cos = True
        else:
            # FamA_Nuis_gam2plus_M3: verified 2-phase SGD curriculum (q_bce_2ph_0.05_8, st1=1100, st2=800)
            rng = np.random.default_rng(7500 + sd)
            basis = _haar_ortho(32, rng)
            U0 = basis[:4, :]
            n_tr, n_few, n_va = 20000, 320, 3680
            X_all = rng.standard_normal((n_tr + n_few + n_va, 32))
            s = X_all @ U0.T
            y_sh = [
                ((s[:, 0] * s[:, 1] + s[:, 2] * s[:, 3]) > 0.0).astype(np.float32),
                ((s[:, 0] * s[:, 2] + s[:, 1] * s[:, 3]) > 0.0).astype(np.float32),
                ((s[:, 0] ** 2 - s[:, 1] ** 2 + s[:, 2] ** 2 - s[:, 3] ** 2) > 0.0).astype(np.float32),
            ]
            yb3 = ((s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 + s[:, 3] ** 2) > 0.0).astype(np.float32)
            # Strict 3-way disjoint split!
            X_tr = X_all[:n_tr]
            X_few = X_all[n_tr : n_tr + n_few]
            X_va = X_all[n_tr + n_few :]
            jb_val.append(ce.empirical_joint_bayes([y[n_tr + n_few :] for y in y_sh], yb3[n_tr + n_few :]))
            jb_pop.append(jb_val[-1])
            y_src_tr, y_src_va = [], []
            for m in range(3):
                Nm = basis[4 + m * 4 : 4 + (m + 1) * 4, :]
                sm = X_all @ Nm.T
                yn = np.column_stack([((sm[:, 0] * sm[:, 1]) > 0.0), ((sm[:, 2] * sm[:, 3]) > 0.0)]).astype(np.float32)
                ym = np.column_stack([y_sh[m], yn]).astype(np.float32)
                y_src_tr.append(ym[:n_tr])
                y_src_va.append(ym[n_tr + n_few :])
            y_pc_tr = np.column_stack([y[:n_tr] for y in y_sh])
            y_pc_va = np.column_stack([y[n_tr + n_few :] for y in y_sh])
            y_b3_few, y_b3_va = yb3[n_tr : n_tr + n_few], yb3[n_tr + n_few :]
            ltype = "bce"
            src_phases = [(1100, [1.0, 0.8, 0.8]), (800, [0.05, 8.0, 8.0])]
            src_bs = 256
            src_wd = 1e-3
            eval_wd = 1e-3
            src_cos = False

        xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
        xf = torch.tensor(X_few, dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
        ybf = torch.tensor(y_b3_few, dtype=torch.float32, device=DEVICE)
        ybv = torch.tensor(y_b3_va, dtype=torch.float32, device=DEVICE)

        src_models = []
        for m in range(3):
            ymt = torch.tensor(y_src_tr[m], dtype=torch.float32, device=DEVICE)
            ymv = torch.tensor(y_src_va[m], dtype=torch.float32, device=DEVICE)
            od = 1 if ymt.ndim == 1 else ymt.shape[1]
            mdl, acc = _train_mlp_phases(
                [32, 32, 32, 32, 32, od], xt, ymt, xv, ymv, phases=src_phases,
                batch_size=src_bs, lr=3e-3, wd=src_wd, seed=sd * 100 + m + 1, loss_type=ltype, cosine=src_cos,
            )
            src_models.append(mdl)
            src_accs.append(acc[0])
            if not is_z17:
                w1c = _canon_layer1(mdl)
                s_sig = np.linalg.svd(w1c @ U0.T, compute_uv=False)[0]
                s_nui = np.linalg.svd(w1c @ (np.eye(32) - U0.T @ U0), compute_uv=False)[0]
                gammas.append(float(s_nui / max(s_sig, 1e-12)))

        pc_mdl, pc_acc = _train_mlp_phases(
            [32, 32, 32, 32, 32, 3], xt, torch.tensor(y_pc_tr, dtype=torch.float32, device=DEVICE),
            xv, torch.tensor(y_pc_va, dtype=torch.float32, device=DEVICE),
            phases=[(src_phases[0][0], None)], batch_size=src_bs, lr=3e-3, wd=src_wd,
            seed=sd * 100 + 77, loss_type=ltype, cosine=True,
        )
        pc_accs.append(float(np.mean(pc_acc)))

        pm15 = ce.grassmann_proj_mean(src_models, r_list="sv15", use_deflated_null=True, n_null=64, z_stop=2.5, seed=sd)
        pm95 = ce.grassmann_proj_mean(src_models, r_list="energy95", use_deflated_null=True, n_null=64, z_stop=2.5, seed=sd)
        pmgd = ce.grassmann_proj_mean(src_models, r_list="gd", use_deflated_null=True, n_null=64, z_stop=2.5, seed=sd)
        sg = ce.grassmann_spec_gram(src_models, use_deflated_null=True, n_null=64, z_stop=2.5, seed=sd)
        r_sv15.append(pm15["r_hat"]); r_en95.append(pm95["r_hat"]); r_gd.append(pmgd["r_hat"]); r_sg.append(sg["r_hat"])

        w1_ref = pm15["W_hat_list"][0]
        w_svd_proj, v_svd = ce.svd_naive_avg_proj(src_models, r=4, W_ref=w1_ref, target_norm="kaiming")
        w_svd_raw = ce.svd_naive_avg_raw(src_models, r=4, target_norm="kaiming")
        al = ce.align_core_baseline(src_models, n_restarts=10, seed=sd, trunk_only=True)
        w_align = al["layer1_avg"]
        w_naive = ce.naive_avg_baseline(src_models, target_norm="kaiming")
        w_pc = _canon_layer1(pc_mdl)

        def _top4_ov(w_mat: np.ndarray) -> float:
            if float(np.linalg.norm(w_mat, "fro")) <= 1e-12:
                return 0.0
            _, _, vt = np.linalg.svd(w_mat, full_matrices=False)
            return ce.subspace_overlap(vt[:4, :], U0)

        arm_specs = {
            "GrassmannCore-ProjMean(sv15)-Proj": (ce.compile_proj_core(w1_ref, pm15["U0_hat"], target_norm="kaiming"), ce.subspace_overlap(pm15["U0_hat"], U0), True),
            "GrassmannCore-ProjMean(sv15)-ETF": (ce.compile_etf_core(pm15["U0_hat"], d_out=32, seed=sd, target_norm="kaiming"), ce.subspace_overlap(pm15["U0_hat"], U0), True),
            "GrassmannCore-ProjMean(energy95)-Proj": (ce.compile_proj_core(w1_ref, pm95["U0_hat"], target_norm="kaiming"), ce.subspace_overlap(pm95["U0_hat"], U0), True),
            "GrassmannCore-ProjMean(GD)-Proj": (ce.compile_proj_core(w1_ref, pmgd["U0_hat"], target_norm="kaiming"), ce.subspace_overlap(pmgd["U0_hat"], U0), True),
            "GrassmannCore-SpecGram-Proj": (ce.compile_proj_core(w1_ref, sg["U0_hat"], target_norm="kaiming"), ce.subspace_overlap(sg["U0_hat"], U0), True),
            "SVD(NaiveAvg)-Proj": (w_svd_proj, ce.subspace_overlap(v_svd, U0), True),
            "SVD(NaiveAvg)-Raw": (w_svd_raw, ce.subspace_overlap(v_svd, U0), True),
            "AlignCore": (w_align, _top4_ov(w_align), True),
            "NaiveAvg": (w_naive, _top4_ov(w_naive), True),
            "B1_only": (w1_ref, _top4_ov(w1_ref), True),
            "PurifyCore_L1": (w_pc, _top4_ov(w_pc), True),
            "Scratch": (np.zeros((32, 32), dtype=np.float64), 0.0, False),
        }

        ref = smr.SmallMLP(dims_eval, activation="relu", bias=True)
        _set_seed(sd + 500)
        for mod in ref.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
        ref_norms = {k: float(torch.linalg.norm(p.detach().double()).item()) for k, p in ref.named_parameters() if p.requires_grad}

        for mt, (wc, ov, do_fr) in arm_specs.items():
            is_empty = do_fr and (float(np.linalg.norm(wc, "fro")) <= 1e-12)
            ev = _eval_l1_core(wc, dims_eval, xf, ybf, xv, ybv, ref_norms, seed=sd * 50, freeze_l1=(do_fr and not is_empty), wd=eval_wd)
            max_norm_err = max(max_norm_err, ev["max_norm_rel_err"])
            recs[mt]["B3_FR"].append(ev["FR"])
            recs[mt]["B3_FT"].append(ev["FT"])
            recs[mt]["overlap"].append(ov)

    res: Dict[str, Any] = {
        "cell": name, "primary": primary, "n_seeds": len(seeds), "disjoint_3way_split": True,
        "mean_src_acc": float(np.mean(src_accs)), "min_src_acc": float(np.min(src_accs)),
        "mean_pc_acc": float(np.mean(pc_accs)),
        "mean_jb_population": float(np.mean(jb_pop)), "max_jb_population": float(np.max(jb_pop)),
        "mean_jb_val": float(np.mean(jb_val)), "max_jb_val": float(np.max(jb_val)),
        "mean_gamma_emp": float(np.mean(gammas)) if gammas else None,
        "min_gamma_emp": float(np.min(gammas)) if gammas else None,
        "max_gamma_emp": float(np.max(gammas)) if gammas else None,
        "r_hats_sv15": r_sv15, "r_hats_energy95": r_en95, "r_hats_gd": r_gd, "r_hats_sg": r_sg,
        "max_norm_rel_err": float(max_norm_err),
        "methods": {
            mt: {
                k: {"mean": float(np.mean(recs[mt][k])), "std": float(np.std(recs[mt][k], ddof=1)), "per_seed": recs[mt][k]}
                for k in ("B3_FR", "B3_FT", "overlap")
            }
            for mt in methods
        },
        "wilcoxon_primary_vs": {
            oth: {k: _paired_wilcoxon(recs[primary][k], recs[oth][k]) for k in ("B3_FR", "B3_FT", "overlap")}
            for oth in methods if oth != primary
        },
    }
    return res


def run_p1b(seeds: Sequence[int]) -> Dict[str, Any]:
    t0 = time.time()
    z17 = _run_p1b_cell("Clean_FamB_Z17_M3", is_z17=True, seeds=seeds)
    gam2 = _run_p1b_cell("FamA_Nuis_gam2plus_M3", is_z17=False, seeds=seeds)

    prim = "GrassmannCore-ProjMean(sv15)-Proj"
    # Strict two-sided P1b criteria
    z_pm = z17["methods"][prim]
    z_sc = z17["methods"]["Scratch"]["B3_FR"]["mean"]
    z_pc = z17["methods"]["PurifyCore_L1"]["B3_FR"]["mean"]
    z_cap = (z_pm["B3_FR"]["mean"] - z_sc) / max(z_pc - z_sc, 1e-6)
    z_ok = (
        z_pm["overlap"]["mean"] >= 0.85
        and z_pm["B3_FR"]["mean"] - z_sc >= 0.12
        and z17["wilcoxon_primary_vs"]["NaiveAvg"]["B3_FR"]["p_two_sided"] < 0.05
        and z17["wilcoxon_primary_vs"]["AlignCore"]["B3_FR"]["p_two_sided"] < 0.05
        and z_cap >= 0.85
    )

    g_pm = gam2["methods"][prim]
    g_ok = (
        gam2["mean_gamma_emp"] >= 2.0
        and gam2["mean_src_acc"] >= 0.85
        and g_pm["overlap"]["mean"] >= 0.92
        and all(
            (g_pm["B3_FR"]["mean"] - gam2["methods"][b]["B3_FR"]["mean"] >= 0.06)
            and (gam2["wilcoxon_primary_vs"][b]["B3_FR"]["p_two_sided"] < 0.01)
            for b in ["SVD(NaiveAvg)-Proj", "GrassmannCore-SpecGram-Proj", "AlignCore", "B1_only", "Scratch"]
        )
    )
    g_kill = (
        g_pm["B3_FR"]["mean"] <= gam2["methods"]["SVD(NaiveAvg)-Proj"]["B3_FR"]["mean"]
        or gam2["wilcoxon_primary_vs"]["SVD(NaiveAvg)-Proj"]["B3_FR"]["p_two_sided"] >= 0.05
    )
    z_kill = z_pm["B3_FR"]["mean"] <= z17["methods"]["NaiveAvg"]["B3_FR"]["mean"] or z_cap < 0.65
    verdict = "REFUTED" if (g_kill or z_kill) else ("CORROBORATED" if (z_ok and g_ok) else "PARTIAL")

    payload = {
        "addendum": "P1b", "n_seeds": len(seeds), "elapsed_sec": float(time.time() - t0),
        "Clean_FamB_Z17_M3": z17, "FamA_Nuis_gam2plus_M3": gam2,
        "verdict_summary": {
            "verdict_two_sided": verdict, "z17_ok": bool(z_ok), "z17_kill": bool(z_kill),
            "z17_pc_capture": float(z_cap), "gam2_ok": bool(g_ok), "gam2_kill": bool(g_kill),
        },
    }
    (RESULTS_DIR / "stage2b_p1b.json").write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 2. Stage 2b P2b Addendum: T1_Z17 (k=1) wd=1.0, 3500 steps + PR-CondRepCore
# ---------------------------------------------------------------------------


def _old_unconstrained_procrustes_perm_z(E_a: np.ndarray, E_b: np.ndarray, n_null: int = 128, seed: int = 0) -> Dict[str, float]:
    a = E_a / max(float(np.linalg.norm(E_a, "fro")), 1e-12)
    b = E_b / max(float(np.linalg.norm(E_b, "fro")), 1e-12)
    raw = float(np.sum(np.linalg.svd(a.T @ b, compute_uv=False)))
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null, dtype=np.float64)
    for t in range(n_null):
        pi = rng.permutation(a.shape[0])
        nulls[t] = float(np.sum(np.linalg.svd(a.T @ b[pi, :], compute_uv=False)))
    mu, sd = float(np.mean(nulls)), float(np.std(nulls, ddof=1))
    return {"raw": raw, "null_mean": mu, "null_std": sd, "z_score": float((raw - mu) / max(sd, 1e-6))}


def run_p2b(seeds: Sequence[int]) -> Dict[str, Any]:
    t0 = time.time()
    p = 17
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    toks = np.stack([a, b], axis=1)
    ta = 2.0 * math.pi * a / float(p)
    tb = 2.0 * math.pi * b / float(p)
    y1 = np.cos(ta + tb).astype(np.float32)
    y2 = np.cos(ta - tb).astype(np.float32)
    yo = np.cos(4.0 * ta + 4.0 * tb).astype(np.float32)

    g_same, g_orth, g_mem = [], [], []
    p_same, p_orth, p_mem = [], [], []
    g_null_m, p_null_m = [], []
    k1_shares_a, k1_shares_b = [], []
    accs: Dict[str, List[float]] = {"a": [], "b": [], "o": []}
    pos_k, pos_zs, ort_k, mem_k = [], [], [], []
    max_norm_err = 0.0

    for sd in seeds:
        rng = np.random.default_rng(8200 + sd)
        perm = rng.permutation(p * p)
        n_tr = int(0.8 * p * p)
        Ttr = torch.tensor(toks[perm[:n_tr]], dtype=torch.long, device=DEVICE)
        Tva = torch.tensor(toks[perm[n_tr:]], dtype=torch.long, device=DEVICE)

        def _tr(y_arr, wd_v, s_id, steps=3500):
            _set_seed(s_id)
            m = smr.SmallTransformer(vocab_size=p, d_model=32, n_heads=2, n_layers=2, d_out=1, max_seq_len=2, bias=True).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd_v)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            yt = torch.tensor(y_arr[perm[:n_tr]], device=DEVICE)
            yv = torch.tensor(y_arr[perm[n_tr:]], device=DEVICE)
            for _ in range(steps):
                loss = F.mse_loss(m(Ttr).squeeze(-1), yt)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            m.eval()
            with torch.no_grad():
                acc = float(((m(Tva).squeeze(-1) > 0.0).float() == (yv > 0.0).float()).float().mean().item())
            return m.cpu(), acc

        ma, aa = _tr(y1, 1.0, sd * 10 + 1, 3500)
        mb, ab = _tr(y2, 1.0, sd * 10 + 2, 3500)
        mo, ao = _tr(yo, 1.0, sd * 10 + 3, 3500)
        ym = y1[perm[:n_tr]].copy(); rng.shuffle(ym)
        y_mem_full = y1.copy(); y_mem_full[perm[:n_tr]] = ym
        mm, _ = _tr(y_mem_full, 0.01, sd * 10 + 4, 2000)
        accs["a"].append(aa); accs["b"].append(ab); accs["o"].append(ao)

        for mdl in (mb, mo, mm):
            nm = ce.full_tensor_norm_match(mdl, ma, inplace=True, tol=1e-6, strict=True)
            max_norm_err = max(max_norm_err, nm["max_rel_err"])

        ea = ma.token_embed.weight.detach().double().numpy().copy()
        eb = mb.token_embed.weight.detach().double().numpy().copy()
        eo = mo.token_embed.weight.detach().double().numpy().copy()
        em = mm.token_embed.weight.detach().double().numpy().copy()

        def _k1_share(E: np.ndarray) -> float:
            pk = np.sum(np.abs(np.fft.rfft(E - E.mean(axis=0, keepdims=True), axis=0)) ** 2, axis=1)[1:9]
            return float(pk[0] / max(float(np.sum(pk)), 1e-18))

        k1_shares_a.append(_k1_share(ea)); k1_shares_b.append(_k1_share(eb))

        gs = ce.zero_diag_off_gram_overlap(ea, eb, n_perm=128, seed=sd)
        go = ce.zero_diag_off_gram_overlap(ea, eo, n_perm=128, seed=sd + 100)
        gm = ce.zero_diag_off_gram_overlap(ea, em, n_perm=128, seed=sd + 200)
        ps = _old_unconstrained_procrustes_perm_z(ea, eb, n_null=128, seed=sd)
        po = _old_unconstrained_procrustes_perm_z(ea, eo, n_null=128, seed=sd + 100)
        pm = _old_unconstrained_procrustes_perm_z(ea, em, n_null=128, seed=sd + 200)

        g_same.append(gs["z_gram"]); g_orth.append(go["z_gram"]); g_mem.append(gm["z_gram"])
        p_same.append(ps["z_score"]); p_orth.append(po["z_score"]); p_mem.append(pm["z_score"])
        g_null_m.append(gs["exact_null_mean"]); p_null_m.append(ps["null_mean"])

        # Exploratory PR-CondRepCore on wd=1.0 grokked T1_Z17!
        lp = ce.pr_cond_repcore_localize(ma, mb, arch="transformer", n_probes=289, n_null=20, seed=sd, seq_len=2)
        lo = ce.pr_cond_repcore_localize(ma, mo, arch="transformer", n_probes=289, n_null=20, seed=sd + 100, seq_len=2)
        lm = ce.pr_cond_repcore_localize(ma, mm, arch="transformer", n_probes=289, n_null=20, seed=sd + 200, seq_len=2)
        pos_k.append(lp["k_star_pred"]); pos_zs.append(lp["z_cond_per_layer"])
        ort_k.append(lo["k_star_pred"]); mem_k.append(lm["k_star_pred"])

    g_neg = g_orth + g_mem
    p_neg = p_orth + p_mem
    au_so = ce.exact_signed_auroc(g_same, g_orth, expected_direction=+1)
    au_sm = ce.exact_signed_auroc(g_same, g_mem, expected_direction=+1)
    au_all = ce.exact_signed_auroc(g_same, g_neg, expected_direction=+1)
    p_au_all = ce.exact_signed_auroc(p_same, p_neg, expected_direction=+1)
    w_diff = _paired_wilcoxon(g_same, p_same)
    fp_all = float(np.mean([x > 2.0 for x in g_neg]))

    ok_2d = (
        au_all["auroc_signed"] >= 0.90
        and w_diff["mean_diff"] >= 2.0
        and w_diff["p_two_sided"] < 0.01
        and fp_all <= 0.15
    )
    kill_2d = (float(np.median(g_same)) <= float(np.median(p_same))) or (fp_all > 0.25)
    verdict = "REFUTED" if kill_2d else ("CORROBORATED" if ok_2d else "PARTIAL")

    payload = {
        "addendum": "P2b", "n_seeds": len(seeds), "elapsed_sec": float(time.time() - t0),
        "config": {"wd": 1.0, "steps": 3500, "lr": 3e-3, "loss": "mse"},
        "mean_src_accs": {k: float(np.mean(v)) for k, v in accs.items()},
        "min_src_accs": {k: float(np.min(v)) for k, v in accs.items()},
        "mean_k1_dft_share": {"a": float(np.mean(k1_shares_a)), "b": float(np.mean(k1_shares_b))},
        "max_norm_rel_err": float(max_norm_err),
        "gram_null_mean": float(np.mean(g_null_m)),
        "procrustes_null_mean": float(np.mean(p_null_m)),
        "gram_z_same": {"median": float(np.median(g_same)), "mean": float(np.mean(g_same)), "per_seed": g_same},
        "gram_z_orth": {"median": float(np.median(g_orth)), "mean": float(np.mean(g_orth)), "per_seed": g_orth},
        "gram_z_mem": {"median": float(np.median(g_mem)), "mean": float(np.mean(g_mem)), "per_seed": g_mem},
        "proc_z_same": {"median": float(np.median(p_same)), "mean": float(np.mean(p_same)), "per_seed": p_same},
        "proc_z_orth": {"median": float(np.median(p_orth)), "mean": float(np.mean(p_orth)), "per_seed": p_orth},
        "proc_z_mem": {"median": float(np.median(p_mem)), "mean": float(np.mean(p_mem)), "per_seed": p_mem},
        "gram_signed_auroc_same_vs_orth": au_so,
        "gram_signed_auroc_same_vs_mem": au_sm,
        "gram_signed_auroc_same_vs_all_neg": au_all,
        "proc_signed_auroc_same_vs_all_neg": p_au_all,
        "gram_fp_rate_z2_orth": float(np.mean([x > 2.0 for x in g_orth])),
        "gram_fp_rate_z2_mem": float(np.mean([x > 2.0 for x in g_mem])),
        "gram_fp_rate_z2_all_neg": fp_all,
        "wilcoxon_gram_minus_proc_same": w_diff,
        "exploratory_pr_cond_repcore": {
            "pos_k": pos_k, "pos_z_mean": np.mean(pos_zs, axis=0).tolist(),
            "ortho_k": ort_k, "mem_k": mem_k,
        },
        "verdict_summary": {"verdict_two_sided": verdict, "ok_2d": bool(ok_2d), "kill_2d": bool(kill_2d)},
    }
    (RESULTS_DIR / "stage2b_p2b.json").write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 3. Stage 2b P5b Addendum: Fixed Theorem-4 Null + n_tr=40,000 D2 / D2-Nuis
# ---------------------------------------------------------------------------


def _build_svd_naive_avg_k2(src_models: Sequence[nn.Module], dims: Sequence[int], r_svd: int = 16) -> nn.Module:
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


def _eval_k2_arm(
    base_m: nn.Module, k_keep: int, dims: Sequence[int],
    X_few: torch.Tensor, y_few: torch.Tensor, X_va: torch.Tensor, y_va: torch.Tensor,
    ref_norms: Dict[str, float], seed: int,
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
        t_norms = {nm_p: ref_norms[nm_p] for nm_p, p in m.named_parameters() if nm_p in ref_norms and float(torch.linalg.norm(p.detach().double()).item()) > 1e-12}
        nm_res = ce.full_tensor_norm_match(m, t_norms, inplace=True, tol=1e-6, strict=True)
        max_err = max(max_err, nm_res["max_rel_err"])
        _, acc = _train_mlp_phases(
            dims, X_few, y_few, X_va, y_va, phases=[(steps, None)],
            batch_size=128, lr=lr, wd=1e-3, seed=seed + 800, loss_type="bce",
            freeze_prefix_linears=(k_keep if freeze else 0), model_init=m, cosine=True,
        )
        accs[mode] = acc[0]
    return accs["FR"], accs["FT"], max_err


def _run_p5b_cell(cell_name: str, with_nuis: bool, seeds: Sequence[int]) -> Dict[str, Any]:
    d_hid = 64
    dims = [32, d_hid, d_hid, d_hid, d_hid, 1]
    n_tr, n_few, n_va = 40000, 400, 4000
    methods = ["RepCore-Distill_k2", "RepCore-Proj_k2", "PurifyCore_k2", "PurifyCore_k1", "B1_only_k2", "AlignCore_k2", "SVD(NaiveAvg)_k2", "Scratch"]
    recs: Dict[str, Dict[str, List[float]]] = {mt: {"FR": [], "FT": []} for mt in methods}
    src_accs, pc_accs, jbs, r2s, r_hats_d, r_hats_p, null_mus, null_sds = [], [], [], [], [], [], [], []
    max_norm_err = 0.0

    for sd in seeds:
        rng = np.random.default_rng((9100 if with_nuis else 9000) + sd)
        basis = _haar_ortho(32, rng)
        U0 = basis[:16, :]
        # Strict 3-way disjoint split: 40000 train / 400 few / 4000 val!
        X = rng.standard_normal((n_tr + n_few + n_va, 32))
        s = X @ U0.T
        v = _zscore(np.column_stack([np.abs(np.abs(s[:, 2 * j]) + np.abs(s[:, 2 * j + 1]) - 1.25) - 0.55 for j in range(8)]))
        H8 = _hadamard(8)
        y_sh_c = [_zscore((v @ H8[r])[:, None]).ravel().astype(np.float32) for r in (1, 2, 3)]
        y_sh_b = [((v @ H8[r]) > 0.0).astype(np.float32) for r in (1, 2, 3)]
        yb3 = ((v @ H8[4]) > 0.0).astype(np.float32)
        jbs.append(ce.empirical_joint_bayes([yb[n_tr + n_few :] for yb in y_sh_b], yb3[n_tr + n_few :]))

        xt = torch.tensor(X[:n_tr], dtype=torch.float32, device=DEVICE)
        xf = torch.tensor(X[n_tr : n_tr + n_few], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(X[n_tr + n_few :], dtype=torch.float32, device=DEVICE)
        ybf = torch.tensor(yb3[n_tr : n_tr + n_few], dtype=torch.float32, device=DEVICE)
        ybv = torch.tensor(yb3[n_tr + n_few :], dtype=torch.float32, device=DEVICE)

        src_models = []
        for m in range(3):
            if with_nuis:
                Nm = basis[16 + m * 4 : 16 + (m + 1) * 4, :]
                sm = X @ Nm.T
                vn = _zscore(np.column_stack([
                    np.abs(np.abs(sm[:, 0]) + np.abs(sm[:, 1]) - 1.25) - 0.55,
                    np.abs(np.abs(sm[:, 2]) + np.abs(sm[:, 3]) - 1.25) - 0.55,
                ])).astype(np.float32)
                ym = np.column_stack([y_sh_c[m], vn]).astype(np.float32)
                out_d, wts = 3, [2.0, 0.25, 0.25]
            else:
                ym = y_sh_c[m]
                out_d, wts = 1, None
            mdl, acc = _train_mlp_phases(
                [32, d_hid, d_hid, d_hid, d_hid, out_d], xt,
                torch.tensor(ym[:n_tr], dtype=torch.float32, device=DEVICE), xv,
                torch.tensor(ym[n_tr + n_few :], dtype=torch.float32, device=DEVICE),
                phases=[(2800, wts)], batch_size=512, lr=4e-3, wd=1e-3, seed=sd * 20 + m + 1, loss_type="mse",
            )
            src_models.append(mdl)
            src_accs.append(acc[0])

        ypc = np.column_stack(y_sh_c).astype(np.float32)
        mpc, apc = _train_mlp_phases(
            [32, d_hid, d_hid, d_hid, d_hid, 3], xt,
            torch.tensor(ypc[:n_tr], dtype=torch.float32, device=DEVICE), xv,
            torch.tensor(ypc[n_tr + n_few :], dtype=torch.float32, device=DEVICE),
            phases=[(2800, None)], batch_size=512, lr=4e-3, wd=1e-3, seed=sd * 20 + 9, loss_type="mse",
        )
        pc_accs.append(float(np.mean(apc)))

        ref = smr.SmallMLP(dims, activation="relu", bias=True)
        _set_seed(sd + 555)
        for mod in ref.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
        ref_norms = {k: float(torch.linalg.norm(p.detach().double()).item()) for k, p in ref.named_parameters() if p.requires_grad}

        rd = ce.repcore_distill(src_models, layer_k=2, template_model=ref, steps=500, n_probes=6000, reg=2e-3, lr=3e-3, n_null=16, z_stop=2.5, seed=sd, device=DEVICE)
        rp = ce.repcore_proj(src_models, layer_k=2, n_probes=4096, reg=2e-3, n_null=16, z_stop=2.5, seed=sd)
        r2s.append(rd["distill_r2"])
        r_hats_d.append(rd["r_hat"]); r_hats_p.append(rp["r_hat"])
        null_mus.append(rd["null_mean"]); null_sds.append(rd["null_std"])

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
            fr, ft, err = _eval_k2_arm(bm, kk, dims, xf, ybf, xv, ybv, ref_norms, seed=sd * 100)
            max_norm_err = max(max_norm_err, err)
            recs[mt]["FR"].append(fr)
            recs[mt]["FT"].append(ft)

    return {
        "cell": cell_name, "with_nuis": bool(with_nuis), "n_seeds": len(seeds), "disjoint_3way_split": True,
        "mean_src_shared": float(np.mean(src_accs)), "min_src_shared": float(np.min(src_accs)),
        "mean_PC_acc": float(np.mean(pc_accs)), "max_jb": float(np.max(jbs)),
        "mean_distill_r2": float(np.mean(r2s)), "r_hats_distill": r_hats_d, "r_hats_proj": r_hats_p,
        "mean_null_mu": float(np.mean(null_mus)), "mean_null_sd": float(np.mean(null_sds)),
        "max_norm_rel_err": float(max_norm_err),
        "methods": {
            mt: {mode: {"mean": float(np.mean(recs[mt][mode])), "std": float(np.std(recs[mt][mode], ddof=1)), "per_seed": recs[mt][mode]} for mode in ("FR", "FT")}
            for mt in methods
        },
        "wilcoxon_distill_vs": {oth: {mode: _paired_wilcoxon(recs["RepCore-Distill_k2"][mode], recs[oth][mode]) for mode in ("FR", "FT")} for oth in methods if oth != "RepCore-Distill_k2"},
        "wilcoxon_proj_vs": {oth: {mode: _paired_wilcoxon(recs["RepCore-Proj_k2"][mode], recs[oth][mode]) for mode in ("FR", "FT")} for oth in methods if oth != "RepCore-Proj_k2"},
    }


def run_p5b(seeds: Sequence[int]) -> Dict[str, Any]:
    t0 = time.time()
    clean = _run_p5b_cell("Clean_DiamondMoat_D2", with_nuis=False, seeds=seeds)
    nuis = _run_p5b_cell("Nuis_DiamondMoat_D2_Nuis", with_nuis=True, seeds=seeds)

    def _ok(c: Dict[str, Any]) -> Tuple[bool, bool]:
        d_fr = c["methods"]["RepCore-Distill_k2"]["FR"]["mean"]
        sc = c["methods"]["Scratch"]["FR"]["mean"]
        pc1 = c["methods"]["PurifyCore_k1"]["FR"]["mean"]
        ok = (d_fr - sc >= 0.06) and all(c["wilcoxon_distill_vs"][b]["FR"]["p_two_sided"] < 0.05 and d_fr > c["methods"][b]["FR"]["mean"] for b in ["PurifyCore_k1", "AlignCore_k2", "SVD(NaiveAvg)_k2"])
        kill = (d_fr <= pc1) or (c["wilcoxon_distill_vs"]["PurifyCore_k1"]["FR"]["p_two_sided"] >= 0.05)
        return ok, kill

    cl_ok, cl_k = _ok(clean)
    nu_ok, nu_k = _ok(nuis)
    gap_b1 = nuis["methods"]["RepCore-Distill_k2"]["FR"]["mean"] - nuis["methods"]["B1_only_k2"]["FR"]["mean"]
    p2_b1 = nuis["wilcoxon_distill_vs"]["B1_only_k2"]["FR"]["p_two_sided"]
    pc2 = nuis["methods"]["PurifyCore_k2"]["FR"]["mean"]
    sc_n = nuis["methods"]["Scratch"]["FR"]["mean"]
    cap_n = (nuis["methods"]["RepCore-Distill_k2"]["FR"]["mean"] - sc_n) / max(pc2 - sc_n, 1e-6)
    nu_ex_ok = (gap_b1 >= 0.03) and (p2_b1 < 0.05) and (cap_n >= 0.75)
    nu_ex_k = (gap_b1 <= 0.0) or (p2_b1 >= 0.05)
    verdict = "REFUTED" if (cl_k or nu_k or nu_ex_k) else ("CORROBORATED" if (cl_ok and nu_ok and nu_ex_ok) else "PARTIAL")

    payload = {
        "addendum": "P5b", "n_seeds": len(seeds), "elapsed_sec": float(time.time() - t0),
        "clean_diamond_moat_d2": clean, "nuis_diamond_moat_d2_nuis": nuis,
        "verdict_summary": {
            "verdict_two_sided": verdict, "clean_ok": bool(cl_ok), "clean_kill": bool(cl_k),
            "nuis_ok": bool(nu_ok), "nuis_kill": bool(nu_k),
            "nuis_gap_vs_b1_k2": float(gap_b1), "nuis_p2_vs_b1_k2": float(p2_b1),
            "nuis_pc2_capture": float(cap_n), "nuis_extra_ok": bool(nu_ex_ok),
        },
    }
    (RESULTS_DIR / "stage2b_p5b.json").write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    return payload


def main() -> None:
    t0 = time.time()
    print(f"[Stage2b] device={DEVICE}, N_SEEDS={N_SEEDS}", flush=True)

    # Record untouched Stage 2a SHA-256 hashes before and after
    s2a_files = ["p1_extraction.json", "p2_identifiability.json", "p34_depth_hierarchy.json", "p5_repcore.json", "p6_composition.json", "stage2_scorecard.json"]
    s2a_hashes_before = {fn: _sha256(RESULTS_DIR / fn) for fn in s2a_files}
    s2a_card = json.loads((RESULTS_DIR / "stage2_scorecard.json").read_text(encoding="utf-8"))

    print("[Stage2b 1/3] Running P1b (Z17 sv15/energy95 + FamA_Nuis gam>=2.0) ...", flush=True)
    p1b = run_p1b(range(N_SEEDS))
    for k in ("Clean_FamB_Z17_M3", "FamA_Nuis_gam2plus_M3"):
        c = p1b[k]
        pm = c["methods"][c["primary"]]
        print(
            f"  {k}: src={c['mean_src_acc']:.3f}(min {c['min_src_acc']:.3f}) gam={c['mean_gamma_emp']} JB_pop={c['max_jb_population']:.3f} r15={c['r_hats_sv15']} rsg={c['r_hats_sg']} | "
            f"PM15 ov={pm['overlap']['mean']:.3f} B3={pm['B3_FR']['mean']:.3f} | "
            f"SVD-P={c['methods']['SVD(NaiveAvg)-Proj']['B3_FR']['mean']:.3f} SG={c['methods']['GrassmannCore-SpecGram-Proj']['B3_FR']['mean']:.3f} "
            f"Al={c['methods']['AlignCore']['B3_FR']['mean']:.3f} PC={c['methods']['PurifyCore_L1']['B3_FR']['mean']:.3f} Sc={c['methods']['Scratch']['B3_FR']['mean']:.3f}",
            flush=True,
        )
    print(f"  P1b verdict (2-sided): {p1b['verdict_summary']}", flush=True)

    print("[Stage2b 2/3] Running P2b (T1_Z17 k=1 wd=1.0, 3500 steps + PR-CondRepCore) ...", flush=True)
    p2b = run_p2b(range(N_SEEDS))
    print(
        f"  T1_Z17(wd=1.0): src={p2b['mean_src_accs']} k1_share={p2b['mean_k1_dft_share']} | "
        f"null Gram={p2b['gram_null_mean']:.3e} vs Proc={p2b['procrustes_null_mean']:.3f} | "
        f"Z_same Gram={p2b['gram_z_same']['median']:.2f} vs Proc={p2b['proc_z_same']['median']:.2f} | "
        f"AUROC={p2b['gram_signed_auroc_same_vs_all_neg']['auroc_signed']:.3f} FP={p2b['gram_fp_rate_z2_all_neg']:.2f} | "
        f"PR_k pos={p2b['exploratory_pr_cond_repcore']['pos_k']} ort={p2b['exploratory_pr_cond_repcore']['ortho_k']} mem={p2b['exploratory_pr_cond_repcore']['mem_k']}",
        flush=True,
    )
    print(f"  P2b verdict (2-sided): {p2b['verdict_summary']}", flush=True)

    print("[Stage2b 3/3] Running P5b (Fixed Thm-4 null + n_tr=40k D2 Clean & D2-Nuis) ...", flush=True)
    p5b = run_p5b(range(N_SEEDS))
    for k in ("clean_diamond_moat_d2", "nuis_diamond_moat_d2_nuis"):
        c = p5b[k]
        print(
            f"  {c['cell']}: src={c['mean_src_shared']:.3f}(min {c['min_src_shared']:.3f}) JB={c['max_jb']:.3f} r_hat_d={c['r_hats_distill']} null={c['mean_null_mu']:.3f}+/-{c['mean_null_sd']:.3f} R2={c['mean_distill_r2']:.3f} | "
            f"RD={c['methods']['RepCore-Distill_k2']['FR']['mean']:.3f} RP={c['methods']['RepCore-Proj_k2']['FR']['mean']:.3f} "
            f"PC2={c['methods']['PurifyCore_k2']['FR']['mean']:.3f} PC1={c['methods']['PurifyCore_k1']['FR']['mean']:.3f} "
            f"B1={c['methods']['B1_only_k2']['FR']['mean']:.3f} Al={c['methods']['AlignCore_k2']['FR']['mean']:.3f} Sc={c['methods']['Scratch']['FR']['mean']:.3f}",
            flush=True,
        )
    print(f"  P5b verdict (2-sided): {p5b['verdict_summary']}", flush=True)

    s2a_hashes_after = {fn: _sha256(RESULTS_DIR / fn) for fn in s2a_files}
    assert s2a_hashes_before == s2a_hashes_after, "FATAL: Stage 2a file hash changed!"

    max_err_2b = max(
        p1b["Clean_FamB_Z17_M3"]["max_norm_rel_err"],
        p1b["FamA_Nuis_gam2plus_M3"]["max_norm_rel_err"],
        p2b["max_norm_rel_err"],
        p5b["clean_diamond_moat_d2"]["max_norm_rel_err"],
        p5b["nuis_diamond_moat_d2_nuis"]["max_norm_rel_err"],
    )
    scorecard = {
        "sprint": "Stage 2a Primary Ledger (Immutable) + Stage 2b Bug-Fix Addendum",
        "device": str(DEVICE),
        "n_seeds_per_cell": N_SEEDS,
        "elapsed_sec_stage2b": float(time.time() - t0),
        "stage2a_sha256_preserved": True,
        "stage2a_sha256": s2a_hashes_after,
        "stage2b_global_max_norm_rel_err": float(max_err_2b),
        "stage2b_all_below_1e_6": bool(max_err_2b < 1e-6),
        "stage2a_primary_ledger_immutable": {
            "counts": s2a_card["summary_counts_strict_prereg"],
            "verdicts": {pid: s2a_card["predictions"][pid]["verdict_strict_prereg"] for pid in ("P1", "P2", "P3", "P4", "P5", "P6")},
        },
        "stage2b_bugfix_addendum_two_sided": {
            "P1b": p1b["verdict_summary"],
            "P2b": p2b["verdict_summary"],
            "P5b": p5b["verdict_summary"],
        },
    }
    (RESULTS_DIR / "stage2b_scorecard.json").write_text(json.dumps(ce.to_json_safe(scorecard), indent=2, allow_nan=False), encoding="utf-8")
    print(f"[Stage2b] DONE in {time.time()-t0:.1f}s | max_norm_err={max_err_2b:.3e} | Stage2a SHA-256 preserved=True", flush=True)


if __name__ == "__main__":
    main()
