# Archival provenance script: exact Stage 2 experiment script referencing original sprint module names
# (ci_operators / concept_extraction; packaged standalone as concept_instantiation v0.1.0 in ../src/).
"""Stage 2 Experiment P5: Multi-Generation Closed-Loop Dynamics (G=6, M=3).

Implements pre-registered P5 from stage1_theory.md §7.2 and stage1_critique.md §4:
  - G=6 generations, M=3 children/gen, d_in=32, d_hid=32, r=4, N=10 independent seeds.
  - Uses r_list="energy95" in ce.grassmann_proj_mean (NEVER "sv15"!).
  - Enforces full_tensor_norm_match < 1e-6 on every compiled core.
  - STRICTLY FRESH independent X_tr / X_few / X_va, orthogonal nuisance bases, and
    fresh bilinear tasks at EVERY generation g=1..6 (paired identically across all
    anchored arms AND Fresh_SingleGen_M3!).
  - Locks PureSelfBreed to fresh-student replacement (init_w1=None).
  - Arms: PureSelfBreed, Fresh_SingleGen_M3, Anchored_NaiveAvg,
          Anchored_SVD_NaiveAvg_Raw, Anchored_ProjMean_Proj, Anchored_ProjMean_ETF.
  - Cells: (5a) Standard (n_tr=4000, healthy g=0 start),
           (5b) ScarceData (n_tr=600, accumulation test),
           (5c) Corrupted_g0 Self-Healing (ov_g0 ~ 0.45, n_tr=4000).

Domain scope: 100% domain-neutral mathematical deep learning physics.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
OUT_PATH = RESULTS_DIR / "p5_multigen_loop.json"

N_SEEDS = 10
G_MAX = 6
M_CHILDREN = 3
D_IN = 32
D_HID = 32
R_CONCEPT = 4
N_FEW = 500
N_VA = 1500
GAMMA_NUIS = 2.0  # > sqrt(M) = 1.732 so SVD_NaiveAvg_Raw fails while ProjMean stays invariant


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _adamw(params, lr: float, wd: float) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=(DEVICE.type == "cuda"))


def _haar_rot(r: int, rng: np.random.Generator) -> np.ndarray:
    q, rm = np.linalg.qr(rng.standard_normal((r, r)))
    signs = np.where(np.diag(rm) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _make_gen_bundle(
    u0: np.ndarray,
    n_tr: int,
    seed: int,
    g: int,
    gamma_nuis: float = GAMMA_NUIS,
) -> Dict[str, Any]:
    """Generate strictly fresh independent splits, nuisance bases & bilinear tasks for gen g."""
    base_seed = seed * 100000 + g * 1000 + n_tr
    x_tr, x_few, x_va = ci.make_disjoint_splits(n_tr, N_FEW, N_VA, D_IN, seed=base_seed, dtype=np.float64)
    rng_t = np.random.default_rng(base_seed + 17)

    # Fresh unseen B_new evaluation task strictly on U0 (different bilinear pairing each gen)
    rot_eval = _haar_rot(R_CONCEPT, rng_t)
    z_few = x_few @ (rot_eval @ u0).T
    z_va = x_va @ (rot_eval @ u0).T
    b_new_few = ((z_few[:, 0] * z_few[:, 2] - z_few[:, 1] * z_few[:, 3]) > 0.0).astype(np.float64)
    b_new_va = ((z_va[:, 0] * z_va[:, 2] - z_va[:, 1] * z_va[:, 3]) > 0.0).astype(np.float64)

    # M fresh child tasks with mutually orthogonal r_nuis=2 active nuisances in S_0^perp
    ex = u0.copy()
    child_tasks = []
    for m in range(M_CHILDREN):
        v_nm = ci.sample_orthonormal_basis(2, D_IN, seed=base_seed + 200 + m * 19, exclude_basis=ex)
        ex = np.vstack([ex, v_nm])
        rot_m = _haar_rot(R_CONCEPT, rng_t)
        zt = x_tr @ (rot_m @ u0).T
        nt = x_tr @ v_nm.T
        zv = x_va @ (rot_m @ u0).T
        nv = x_va @ v_nm.T
        s_tr = zt[:, 0] * zt[:, 1] + zt[:, 2] * zt[:, 3]
        n_tr_c = nt[:, 0] * nt[:, 1]
        s_va = zv[:, 0] * zv[:, 1] + zv[:, 2] * zv[:, 3]
        n_va_c = nv[:, 0] * nv[:, 1]
        # Strong active nuisance: s_tr / std + gamma_nuis * n_tr / std
        y_tr = ((s_tr / max(float(np.std(s_tr)), 1e-6)) + gamma_nuis * (n_tr_c / max(float(np.std(n_tr_c)), 1e-6)) > 0.0).astype(np.float64)
        y_va = ((s_va / max(float(np.std(s_va)), 1e-6)) + gamma_nuis * (n_va_c / max(float(np.std(n_va_c)), 1e-6)) > 0.0).astype(np.float64)
        b_clean_tr = (s_tr > 0.0).astype(np.float64)
        jb_val = float(ce.empirical_joint_bayes([b_clean_tr], (x_tr @ (rot_eval @ u0).T)[:, 0] * (x_tr @ (rot_eval @ u0).T)[:, 2] > 0.0)) if n_tr >= 600 else 0.5
        child_tasks.append({
            "y_tr": y_tr,
            "y_va": y_va,
            "v_nuis": v_nm,
            "perm": rng_t.permutation(D_HID),
            "jb_check": jb_val,
        })

    # Clean source task for g=0 teacher in PureSelfBreed
    z_src_tr = x_tr @ u0.T
    b_src_tr = ((z_src_tr[:, 0] * z_src_tr[:, 1] + z_src_tr[:, 2] * z_src_tr[:, 3]) > 0.0).astype(np.float64)
    return {
        "X_tr": x_tr,
        "X_few": x_few,
        "X_va": x_va,
        "b_src_tr": b_src_tr,
        "b_new_few": b_new_few,
        "b_new_va": b_new_va,
        "child_tasks": child_tasks,
    }


def _train_child_mlp(
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    x_va_np: np.ndarray,
    y_va_np: np.ndarray,
    ref_model: nn.Module,
    seed: int,
    init_w1: Optional[np.ndarray] = None,
    perm: Optional[np.ndarray] = None,
    steps: int = 800,
    lr: float = 3e-3,
    wd: float = 2e-2,
    batch_size: int = 256,
) -> Tuple[nn.Module, np.ndarray, float]:
    _set_seed(seed)
    model = ce.SmallMLP(dims=[D_IN, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
    if init_w1 is not None:
        w1_load = init_w1.copy()
        if perm is not None:
            w1_load = w1_load[perm]
        with torch.no_grad():
            model.linears[0].weight.copy_(torch.tensor(w1_load, dtype=torch.float32, device=DEVICE))
        ce.full_tensor_norm_match(model, ref_model, inplace=True, tol=1e-6, strict=True)

    xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_tr_np[:, None], dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(x_va_np, dtype=torch.float32, device=DEVICE)
    yv = torch.tensor(y_va_np[:, None], dtype=torch.float32, device=DEVICE)

    opt = _adamw(model.parameters(), lr=lr, wd=wd)
    rng = np.random.default_rng(seed + 77)
    n_tr = xt.shape[0]
    bs = min(batch_size, n_tr)
    idx_all = torch.tensor(rng.integers(0, n_tr, size=(steps, bs)), dtype=torch.long, device=DEVICE)
    model.train()
    for st in range(steps):
        idx = idx_all[st]
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        va_acc = float(((model(xv) > 0.0) == (yv > 0.5)).float().mean().item())
    w1_out = model.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return model, w1_out, va_acc


def _eval_core_metrics(
    w_core: np.ndarray,
    u0: np.ndarray,
    bundle: Dict[str, Any],
    ref_model: nn.Module,
    seed: int,
) -> Dict[str, Any]:
    # Enforce strict full_tensor_norm_match < 1e-6 before evaluation
    m_tmp = copy.deepcopy(ref_model).to(DEVICE)
    with torch.no_grad():
        m_tmp.linears[0].weight.copy_(torch.tensor(w_core, dtype=torch.float32, device=DEVICE))
    nm = ce.full_tensor_norm_match(m_tmp, ref_model, inplace=True, tol=1e-6, strict=True)
    nerr = float(nm["max_rel_err"])
    w_matched = m_tmp.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()

    ov = ci.subspace_overlap_u0(w_matched, u0, r=R_CONCEPT)
    cone = ci.compute_cone_metrics(w_matched, u0, n_z=2048, rank_tol=1e-7, seed=seed)

    # Frozen Layer-1 evaluation on fresh X_few / X_va B_new (matched 2L ReLU head)
    hf = torch.tensor(np.maximum(bundle["X_few"] @ w_matched.T, 0.0), dtype=torch.float32, device=DEVICE)
    hv = torch.tensor(np.maximum(bundle["X_va"] @ w_matched.T, 0.0), dtype=torch.float32, device=DEVICE)
    mu = hf.mean(dim=0, keepdim=True)
    sd = hf.std(dim=0, keepdim=True).clamp(min=1e-6)
    hf = (hf - mu) / sd
    hv = (hv - mu) / sd
    yf = torch.tensor(bundle["b_new_few"][:, None], dtype=torch.float32, device=DEVICE)
    _set_seed(seed + 9191)
    hd = ce.SmallMLP(dims=[D_HID, 32, 1], activation="relu", bias=True).to(DEVICE)
    oh = _adamw(hd.parameters(), lr=1e-2, wd=1e-2)
    for _ in range(350):
        oh.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(hd(hf), yf).backward()
        oh.step()
    hd.eval()
    with torch.no_grad():
        fr = float(((hd(hv).squeeze(-1) > 0.0).cpu().numpy() == (bundle["b_new_va"] > 0.5)).mean())
    return {
        "ov_U0": float(ov),
        "k2": float(cone["kappa2_sub"]),
        "mu_dead": float(cone["mu_dead"]),
        "FR_Bnew": float(fr),
        "norm_rel_err": nerr,
        "W_matched": w_matched,
    }


def _match_w_core(w_raw: np.ndarray, ref_model: nn.Module) -> Tuple[np.ndarray, float]:
    m_tmp = copy.deepcopy(ref_model).to(DEVICE)
    with torch.no_grad():
        m_tmp.linears[0].weight.copy_(torch.tensor(w_raw, dtype=torch.float32, device=DEVICE))
    nm = ce.full_tensor_norm_match(m_tmp, ref_model, inplace=True, tol=1e-6, strict=True)
    w_m = m_tmp.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return w_m, float(nm["max_rel_err"])


def _run_cell(cell_name: str, n_tr: int, corrupted_g0: bool, seed: int) -> Dict[str, Any]:
    u0 = ci.sample_orthonormal_basis(R_CONCEPT, D_IN, seed=seed + 101)
    _set_seed(seed + 500)
    ref_model = ce.SmallMLP(dims=[D_IN, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
    t_norm = float(torch.linalg.norm(ref_model.linears[0].weight.detach().double()).item())

    # Pre-generate strictly fresh independent bundles for g=0..G_MAX (paired identically across arms!)
    bundles = [_make_gen_bundle(u0, n_tr=n_tr, seed=seed, g=g) for g in range(G_MAX + 1)]

    # Build shared g=0 core
    if corrupted_g0:
        u_perp = ci.sample_orthonormal_basis(R_CONCEPT, D_IN, seed=seed + 999, exclude_basis=u0)
        th = math.radians(48.0)  # cos^2(48 deg) = 0.4477 (~0.45)
        u_init = math.cos(th) * u0 + math.sin(th) * u_perp
        w0_raw = ce.compile_etf_core(u_init, d_out=D_HID, seed=seed + 10, target_norm=t_norm)
    else:
        # Healthy g=0 core derived from exact clean U0 via ETF (or slight natural noise ~0.99)
        u_perp = ci.sample_orthonormal_basis(R_CONCEPT, D_IN, seed=seed + 999, exclude_basis=u0)
        th = math.radians(4.0)  # cos^2(4 deg) = 0.995 (realistic healthy Regime-II start)
        u_init = math.cos(th) * u0 + math.sin(th) * u_perp
        w0_raw = ce.compile_etf_core(u_init, d_out=D_HID, seed=seed + 10, target_norm=t_norm)
    w0, nerr0 = _match_w_core(w0_raw, ref_model)
    max_nerr = nerr0

    arms = (
        "PureSelfBreed",
        "Fresh_SingleGen_M3",
        "Anchored_NaiveAvg",
        "Anchored_SVD_NaiveAvg_Raw",
        "Anchored_ProjMean_Proj",
        "Anchored_ProjMean_ETF",
    )
    trajs: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    state_w: Dict[str, np.ndarray] = {a: w0.copy() for a in arms if a not in ("PureSelfBreed", "Fresh_SingleGen_M3")}

    # Evaluate g=0 for all arms (identical shared starting core)
    ev0 = _eval_core_metrics(w0, u0, bundles[0], ref_model, seed=seed * 100)
    max_nerr = max(max_nerr, ev0["norm_rel_err"])
    rec0 = {k: ev0[k] for k in ("ov_U0", "k2", "mu_dead", "FR_Bnew", "norm_rel_err")}
    rec0["gen"] = 0
    for a in arms:
        trajs[a].append(dict(rec0))

    # Initialize PureSelfBreed teacher T_0 from w0 trained on ground-truth b_src_tr at g=0
    teacher_sb, _, _ = _train_child_mlp(
        bundles[0]["X_tr"], bundles[0]["b_src_tr"], bundles[0]["X_va"], bundles[0]["b_new_va"],
        ref_model=ref_model, seed=seed * 100 + 7, init_w1=w0, steps=600,
    )

    for g in range(1, G_MAX + 1):
        b_g = bundles[g]
        # 1. PureSelfBreed: fresh-student replacement (init_w1 = None!) on teacher pseudo-labels
        with torch.no_grad():
            xt_g = torch.tensor(b_g["X_tr"], dtype=torch.float32, device=DEVICE)
            y_pseudo = (teacher_sb(xt_g).squeeze(-1) > 0.0).cpu().numpy().astype(np.float64)
        # Note: fresh Kaiming student replacement (init_w1=None)!
        teacher_sb, w_sb, _ = _train_child_mlp(
            b_g["X_tr"], y_pseudo, b_g["X_va"], b_g["b_new_va"],
            ref_model=ref_model, seed=seed * 1000 + g * 31, init_w1=None, steps=800,
        )
        ev_sb = _eval_core_metrics(w_sb, u0, b_g, ref_model, seed=seed * 100 + g)
        max_nerr = max(max_nerr, ev_sb["norm_rel_err"])
        r_sb = {k: ev_sb[k] for k in ("ov_U0", "k2", "mu_dead", "FR_Bnew", "norm_rel_err")}
        r_sb["gen"] = g
        trajs["PureSelfBreed"].append(r_sb)

        # 2. Fresh_SingleGen_M3: M=3 fresh scratch students (init_w1=None) on exact paired gen-g tasks
        w_fresh_list = []
        for m in range(M_CHILDREN):
            ct = b_g["child_tasks"][m]
            _, wm, _ = _train_child_mlp(
                b_g["X_tr"], ct["y_tr"], b_g["X_va"], ct["y_va"],
                ref_model=ref_model, seed=seed * 1000 + g * 50 + m, init_w1=None, steps=800,
            )
            w_fresh_list.append(wm)
        pm_fr = ce.grassmann_proj_mean(
            w_fresh_list, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=seed + g, canonical_balance=False
        )
        w_fr_core, ne_fr = _match_w_core(
            ce.compile_etf_core(pm_fr["U0_hat"], d_out=D_HID, seed=seed * 10 + g, target_norm=t_norm),
            ref_model,
        )
        max_nerr = max(max_nerr, ne_fr)
        ev_fr = _eval_core_metrics(w_fr_core, u0, b_g, ref_model, seed=seed * 100 + g)
        r_fr = {k: ev_fr[k] for k in ("ov_U0", "k2", "mu_dead", "FR_Bnew", "norm_rel_err")}
        r_fr["gen"] = g
        r_fr["r_hat"] = int(pm_fr["r_hat"])
        trajs["Fresh_SingleGen_M3"].append(r_fr)

        # 3-6. Anchored arms (warm-started with independent per-child hidden row perms!)
        for arm in ("Anchored_NaiveAvg", "Anchored_SVD_NaiveAvg_Raw", "Anchored_ProjMean_Proj", "Anchored_ProjMean_ETF"):
            w_prev = state_w[arm]
            w_children = []
            for m in range(M_CHILDREN):
                ct = b_g["child_tasks"][m]
                _, wm, _ = _train_child_mlp(
                    b_g["X_tr"], ct["y_tr"], b_g["X_va"], ct["y_va"],
                    ref_model=ref_model, seed=seed * 1000 + g * 50 + m,
                    init_w1=w_prev, perm=ct["perm"], steps=800,
                )
                w_children.append(wm)
            r_hat_val = R_CONCEPT
            if arm == "Anchored_NaiveAvg":
                w_next_raw = ce.naive_avg_baseline(w_children, canonical_balance=False, target_norm=t_norm)
            elif arm == "Anchored_SVD_NaiveAvg_Raw":
                w_next_raw = ce.svd_naive_avg_raw(w_children, r=R_CONCEPT, canonical_balance=False, target_norm=t_norm)
            elif arm == "Anchored_ProjMean_Proj":
                pm = ce.grassmann_proj_mean(
                    w_children, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=seed + g, canonical_balance=False
                )
                r_hat_val = int(pm["r_hat"])
                w_next_raw = ce.compile_proj_core(w_children[0], pm["U0_hat"], target_norm=t_norm)
            elif arm == "Anchored_ProjMean_ETF":
                pm = ce.grassmann_proj_mean(
                    w_children, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=seed + g, canonical_balance=False
                )
                r_hat_val = int(pm["r_hat"])
                w_next_raw = ce.compile_etf_core(pm["U0_hat"], d_out=D_HID, seed=seed * 10 + g, target_norm=t_norm)
            else:
                raise ValueError(arm)

            w_next, ne_nx = _match_w_core(w_next_raw, ref_model)
            max_nerr = max(max_nerr, ne_nx)
            state_w[arm] = w_next
            ev = _eval_core_metrics(w_next, u0, b_g, ref_model, seed=seed * 100 + g)
            max_nerr = max(max_nerr, ev["norm_rel_err"])
            rec = {k: ev[k] for k in ("ov_U0", "k2", "mu_dead", "FR_Bnew", "norm_rel_err")}
            rec["gen"] = g
            rec["r_hat"] = r_hat_val
            trajs[arm].append(rec)

    return {"seed": int(seed), "cell": cell_name, "max_norm_rel_err": float(max_nerr), "trajectories": trajs}


def _agg_cell(cell_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    arms = list(cell_runs[0]["trajectories"].keys())
    summary: Dict[str, Any] = {}
    for arm in arms:
        per_gen = []
        for g in range(G_MAX + 1):
            ovs = np.array([r["trajectories"][arm][g]["ov_U0"] for r in cell_runs], dtype=np.float64)
            frs = np.array([r["trajectories"][arm][g]["FR_Bnew"] for r in cell_runs], dtype=np.float64)
            k2s = np.array([r["trajectories"][arm][g]["k2"] for r in cell_runs], dtype=np.float64)
            per_gen.append({
                "gen": g,
                "ov_mean": float(np.mean(ovs)), "ov_std": float(np.std(ovs, ddof=1)),
                "FR_mean": float(np.mean(frs)), "FR_std": float(np.std(frs, ddof=1)),
                "k2_mean": float(np.mean(k2s)), "k2_std": float(np.std(k2s, ddof=1)),
            })
        summary[arm] = per_gen
    return summary


def main() -> None:
    t0 = time.time()
    print(f"[P5] Running on {DEVICE}, N_SEEDS={N_SEEDS}, G={G_MAX}, M={M_CHILDREN}")
    assert "small_matrix_rmt" not in sys.modules

    cells_cfg = [
        ("Standard_n4000", 4000, False),
        ("ScarceData_n600", 600, False),
        ("Corrupted_g0_SelfHeal", 4000, True),
    ]
    raw_cells: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Any] = {}
    max_norm_rel_err = 0.0

    for cell_name, n_tr, cor_g0 in cells_cfg:
        runs = []
        for seed in range(N_SEEDS):
            r = _run_cell(cell_name, n_tr=n_tr, corrupted_g0=cor_g0, seed=seed)
            runs.append(r)
            max_norm_rel_err = max(max_norm_rel_err, r["max_norm_rel_err"])
            if (seed + 1) % 2 == 0 or seed == 0:
                etf6 = r["trajectories"]["Anchored_ProjMean_ETF"][G_MAX]
                fr6 = r["trajectories"]["Fresh_SingleGen_M3"][G_MAX]
                sb6 = r["trajectories"]["PureSelfBreed"][G_MAX]
                na6 = r["trajectories"]["Anchored_NaiveAvg"][G_MAX]
                svd6 = r["trajectories"]["Anchored_SVD_NaiveAvg_Raw"][G_MAX]
                print(
                    f"  [{cell_name}] seed={seed} | g6 ETF={etf6['ov_U0']:.3f}/{etf6['FR_Bnew']:.3f} "
                    f"Fresh={fr6['ov_U0']:.3f}/{fr6['FR_Bnew']:.3f} "
                    f"SB={sb6['ov_U0']:.3f}/{sb6['FR_Bnew']:.3f} "
                    f"NA={na6['ov_U0']:.3f}/{na6['FR_Bnew']:.3f} "
                    f"SVD={svd6['ov_U0']:.3f}/{svd6['FR_Bnew']:.3f} ({time.time()-t0:.1f}s)"
                )
        raw_cells[cell_name] = runs
        summaries[cell_name] = _agg_cell(runs)

    def _vals(cell: str, arm: str, g: int, field: str) -> np.ndarray:
        return np.array([r["trajectories"][arm][g][field] for r in raw_cells[cell]], dtype=np.float64)

    tests = {
        "std_SB_g6_vs_g0_FR": ci.paired_wilcoxon_two_sided(_vals("Standard_n4000", "PureSelfBreed", 6, "FR_Bnew"), _vals("Standard_n4000", "PureSelfBreed", 0, "FR_Bnew")),
        "std_SB_g6_vs_g0_ov": ci.paired_wilcoxon_two_sided(_vals("Standard_n4000", "PureSelfBreed", 6, "ov_U0"), _vals("Standard_n4000", "PureSelfBreed", 0, "ov_U0")),
        "std_ETF_vs_SB_g6_FR": ci.paired_wilcoxon_two_sided(_vals("Standard_n4000", "Anchored_ProjMean_ETF", 6, "FR_Bnew"), _vals("Standard_n4000", "PureSelfBreed", 6, "FR_Bnew")),
        "std_ETF_vs_NaiveAvg_g6_FR": ci.paired_wilcoxon_two_sided(_vals("Standard_n4000", "Anchored_ProjMean_ETF", 6, "FR_Bnew"), _vals("Standard_n4000", "Anchored_NaiveAvg", 6, "FR_Bnew")),
        "std_ETF_vs_SVD_g6_FR": ci.paired_wilcoxon_two_sided(_vals("Standard_n4000", "Anchored_ProjMean_ETF", 6, "FR_Bnew"), _vals("Standard_n4000", "Anchored_SVD_NaiveAvg_Raw", 6, "FR_Bnew")),
        "std_ETF_vs_Fresh_g6_FR": ci.paired_wilcoxon_two_sided(_vals("Standard_n4000", "Anchored_ProjMean_ETF", 6, "FR_Bnew"), _vals("Standard_n4000", "Fresh_SingleGen_M3", 6, "FR_Bnew")),
        "scarce_ETF_vs_Fresh_g6_ov": ci.paired_wilcoxon_two_sided(_vals("ScarceData_n600", "Anchored_ProjMean_ETF", 6, "ov_U0"), _vals("ScarceData_n600", "Fresh_SingleGen_M3", 6, "ov_U0")),
        "scarce_ETF_vs_Fresh_g6_FR": ci.paired_wilcoxon_two_sided(_vals("ScarceData_n600", "Anchored_ProjMean_ETF", 6, "FR_Bnew"), _vals("ScarceData_n600", "Fresh_SingleGen_M3", 6, "FR_Bnew")),
        "heal_ETF_g3_vs_g0_ov": ci.paired_wilcoxon_two_sided(_vals("Corrupted_g0_SelfHeal", "Anchored_ProjMean_ETF", 3, "ov_U0"), _vals("Corrupted_g0_SelfHeal", "Anchored_ProjMean_ETF", 0, "ov_U0")),
        "heal_ETF_g3_vs_g0_FR": ci.paired_wilcoxon_two_sided(_vals("Corrupted_g0_SelfHeal", "Anchored_ProjMean_ETF", 3, "FR_Bnew"), _vals("Corrupted_g0_SelfHeal", "Anchored_ProjMean_ETF", 0, "FR_Bnew")),
    }

    s_std = summaries["Standard_n4000"]
    s_sca = summaries["ScarceData_n600"]
    s_hl = summaries["Corrupted_g0_SelfHeal"]

    c_5a = (
        s_std["PureSelfBreed"][6]["ov_mean"] <= 0.30
        and s_std["PureSelfBreed"][6]["FR_mean"] <= 0.60
        and tests["std_SB_g6_vs_g0_FR"]["p_two_sided"] < 0.005
        and s_std["Anchored_ProjMean_ETF"][6]["ov_mean"] >= 0.98
        and abs(s_std["Anchored_ProjMean_ETF"][6]["k2_mean"] - 1.0) <= 1e-4
        and s_std["Anchored_ProjMean_ETF"][6]["FR_mean"] >= 0.90
        and tests["std_ETF_vs_SB_g6_FR"]["mean_diff"] >= 0.30
        and tests["std_ETF_vs_SB_g6_FR"]["p_two_sided"] < 0.005
        and tests["std_ETF_vs_NaiveAvg_g6_FR"]["mean_diff"] >= 0.10
        and tests["std_ETF_vs_NaiveAvg_g6_FR"]["p_two_sided"] < 0.005
        and tests["std_ETF_vs_SVD_g6_FR"]["mean_diff"] >= 0.10
        and tests["std_ETF_vs_SVD_g6_FR"]["p_two_sided"] < 0.005
        and tests["std_ETF_vs_Fresh_g6_FR"]["mean_diff"] >= 0.08
        and tests["std_ETF_vs_Fresh_g6_FR"]["p_two_sided"] < 0.005
    )
    c_5b = (
        tests["scarce_ETF_vs_Fresh_g6_ov"]["mean_diff"] >= 0.30
        and tests["scarce_ETF_vs_Fresh_g6_ov"]["p_two_sided"] < 0.005
        and tests["scarce_ETF_vs_Fresh_g6_FR"]["mean_diff"] >= 0.15
        and tests["scarce_ETF_vs_Fresh_g6_FR"]["p_two_sided"] < 0.005
    )
    c_5c = (
        s_hl["Anchored_ProjMean_ETF"][0]["ov_mean"] <= 0.55
        and s_hl["Anchored_ProjMean_ETF"][3]["ov_mean"] >= 0.95
        and s_hl["Anchored_ProjMean_ETF"][3]["FR_mean"] >= 0.90
        and tests["heal_ETF_g3_vs_g0_ov"]["p_two_sided"] < 0.005
    )
    kill_triggered = bool(
        (s_std["PureSelfBreed"][6]["FR_mean"] >= s_std["PureSelfBreed"][0]["FR_mean"] - 0.10)
        or (s_std["Anchored_ProjMean_ETF"][6]["ov_mean"] < 0.90)
        or (tests["scarce_ETF_vs_Fresh_g6_FR"]["mean_diff"] <= 0 or tests["scarce_ETF_vs_Fresh_g6_FR"]["p_two_sided"] >= 0.05)
        or (tests["std_ETF_vs_NaiveAvg_g6_FR"]["mean_diff"] <= 0 or tests["std_ETF_vs_NaiveAvg_g6_FR"]["p_two_sided"] >= 0.05)
    )
    if kill_triggered:
        verdict = "REFUTED"
    elif all((c_5a, c_5b, c_5c)):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    payload = {
        "experiment": "P5_MultiGen_Closed_Loop",
        "verdict": verdict,
        "kill_triggered": kill_triggered,
        "checks": {
            "c_5a_standard_healthy": bool(c_5a),
            "c_5b_scarce_accumulation": bool(c_5b),
            "c_5c_corrupted_self_heal": bool(c_5c),
        },
        "meta": {
            "n_seeds": N_SEEDS,
            "G": G_MAX,
            "M": M_CHILDREN,
            "d_in": D_IN,
            "d_hid": D_HID,
            "r": R_CONCEPT,
            "r_list": "energy95",
            "gamma_nuis": GAMMA_NUIS,
            "pure_self_breed_mode": "fresh_student_replacement_init_w1_None",
            "fresh_data_per_gen": True,
            "max_norm_rel_err": float(max_norm_rel_err),
            "device": str(DEVICE),
            "elapsed_sec": float(time.time() - t0),
            "small_matrix_rmt_loaded": "small_matrix_rmt" in sys.modules,
        },
        "cells": raw_cells,
        "summaries": summaries,
        "tests_two_sided": tests,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = ci.assert_finite_json(payload)
    OUT_PATH.write_text(json.dumps(safe, indent=2, allow_nan=False), encoding="utf-8")
    digest = ci.sha256_file(OUT_PATH)
    print(f"[P5] Verdict={verdict} | max_norm_err={max_norm_rel_err:.2e} | checks={payload['checks']} | elapsed={time.time()-t0:.1f}s | sha256={digest}")


if __name__ == "__main__":
    main()
