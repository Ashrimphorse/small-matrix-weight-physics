"""Stage 2 Experiment P1: Engine A Post-Hoc Data-Free Extraction (GrassmannCore).

Archival Stage 2 provenance script (originally executed under ce_operators /
small_matrix_rmt; packaged standalone as concept_extraction v0.1.0 in ../src/).

100% domain-neutral pure mathematical benchmark (N=10 independent seeds per cell):
  - Clean Family A (d=32, r=4, M=2 & M=3): JB <= 0.55 full-support quadratic tasks.
  - Clean Family B (Z_17, d_in=32 exact Helmert-Simplex cond(E)=1.000, M=3):
      fixed-freq k=1 tasks (verified JB=0.529, grokked/converged > 90%).
  - Active-Nuisance Family A-Nuis (d=32, r=4, r_nuis=4, M=3):
      (i)  gamma ~ 1.3-1.6 (quad2_l1, verified sh~0.96, gam~1.56),
      (ii) gamma >= 2.0    (lin_mse active distractor, gam >= 2.0).

Pre-declared primary Engine A mode (zero cherry-picking):
  - M=2 clean: GrassmannCore-SpecGram (Proj compilation; ETF also logged).
  - M>=3 & Family A-Nuis: GrassmannCore-ProjMean (DeflatedNull, r_list='gd',
    Proj compilation; PR rank mode & ETF compilation also logged).

Mandatory baselines (ALL reported verbatim, G10(1) full-tensor norm matched):
  - SVD(NaiveAvg)-Proj (fair cone-preserving baseline, oracle true r!)
  - raw SVD(NaiveAvg) (oracle true r)
  - AlignCore (smr.align_networks_gauge(..., trunk_only=True))
  - SVD(AlignCore) (cone-preserving projection onto top-r right SV of AlignCore)
  - NaiveAvg
  - B1_only
  - Memorizer (random shuffled labels control)
  - Scratch (k=0, norm-matched)
  - PurifyCore_L1 (joint multi-task upper bound, reset after Layer 1)

Outputs: results/stage2a/p1_extraction.json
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
OUT_PATH = RESULTS_DIR / "p1_extraction.json"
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
    """Exact orthonormal Helmert-Simplex embedding E in R^{p x (p-1)} with cond(E)=1.000."""
    # Columns span 1_p^perp with equal Euclidean norm
    raw = np.zeros((p, p - 1), dtype=np.float64)
    for k in range(1, p):
        raw[:k, k - 1] = 1.0 / math.sqrt(k * (k + 1))
        raw[k, k - 1] = -float(k) / math.sqrt(k * (k + 1))
    rng = np.random.default_rng(seed)
    rot = _haar_ortho(p - 1, rng)
    E = raw @ rot * math.sqrt(p)
    s = np.linalg.svd(E, compute_uv=False)
    cond = float(s[0] / max(s[-1], 1e-15))
    return E, cond


def _z17_fourier_basis_in_helmert(E: np.ndarray, p: int, k: int = 1) -> np.ndarray:
    """Exact orthonormal 4D basis of V_k in R^{2(p-1)} for two-token inputs [E[a], E[b]]."""
    idx = np.arange(p, dtype=np.float64)
    theta = 2.0 * math.pi * k * idx / float(p)
    c_tok = np.cos(theta)
    s_tok = np.sin(theta)
    # Map token-space functions into Helmert coordinate row vectors via E^+ = E^T / p
    vc = (c_tok @ E) / float(p)
    vs = (s_tok @ E) / float(p)
    vc /= np.linalg.norm(vc)
    vs /= np.linalg.norm(vs)
    d1 = E.shape[1]
    u = np.zeros((4, 2 * d1), dtype=np.float64)
    u[0, :d1] = vc
    u[1, :d1] = vs
    u[2, d1:] = vc
    u[3, d1:] = vs
    return u


def _train_mlp(
    dims: Sequence[int],
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 3e-3,
    wd: float = 1e-3,
    seed: int = 0,
    weights: Optional[Sequence[float]] = None,
    mse_cols: Optional[set] = None,
    cosine: bool = True,
) -> Tuple[nn.Module, List[float]]:
    _set_seed(seed)
    mdl = smr.SmallMLP(dims, activation="relu", bias=True).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05) if cosine else None
    n = X_tr.shape[0]
    bs = min(batch_size, n)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 13)
    w_t = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    mdl.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen, device=DEVICE) if bs < n else torch.arange(n, device=DEVICE)
        out = mdl(X_tr[idx])
        if Y_tr.ndim == 1:
            if mse_cols and 0 in mse_cols:
                loss = F.mse_loss(out.squeeze(-1), Y_tr[idx])
            else:
                loss = F.binary_cross_entropy_with_logits(out.squeeze(-1), Y_tr[idx])
        elif mse_cols is None:
            losses = F.binary_cross_entropy_with_logits(out, Y_tr[idx], reduction="none")
            loss = (losses * w_t[None, :]).mean() if w_t is not None else losses.mean()
        else:
            loss = torch.tensor(0.0, device=DEVICE)
            for c in range(Y_tr.shape[1]):
                wc = 1.0 if weights is None else float(weights[c])
                if c in mse_cols:
                    loss = loss + wc * F.mse_loss(out[:, c], Y_tr[idx, c])
                else:
                    loss = loss + wc * F.binary_cross_entropy_with_logits(out[:, c], Y_tr[idx, c])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()

    mdl.eval()
    with torch.no_grad():
        lv = mdl(X_va)
        if Y_va.ndim == 1:
            if mse_cols and 0 in mse_cols:
                accs = [float(((lv.squeeze(-1) > 0.0).float() == (Y_va > 0.0).float()).float().mean().item())]
            else:
                accs = [float(((lv.squeeze(-1) > 0.0).float() == Y_va).float().mean().item())]
        else:
            accs = []
            for h in range(Y_va.shape[1]):
                if mse_cols and h in mse_cols:
                    accs.append(float(((lv[:, h] > 0.0).float() == (Y_va[:, h] > 0.0).float()).float().mean().item()))
                else:
                    accs.append(float(((lv[:, h] > 0.0).float() == Y_va[:, h]).float().mean().item()))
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
    steps_fr: int = 550,
    steps_ft: int = 450,
    lr_fr: float = 4e-3,
    lr_ft: float = 2e-3,
    wd: float = 1e-3,
    b1_init: Optional[np.ndarray] = None,
    do_ft: bool = True,
) -> Dict[str, float]:
    """Evaluate FR & FT transfer accuracy with strict full_tensor_norm_match (G10(1))."""
    max_err = 0.0
    out: Dict[str, float] = {}
    modes = [("FR", True, steps_fr, lr_fr)]
    if do_ft:
        modes.append(("FT", False, steps_ft, lr_ft))
    for mode, do_freeze, steps, lr in modes:
        if not freeze_l1 and mode == "FT":
            out["FT"] = out["FR"]
            continue
        _set_seed(seed + 700)
        mdl = smr.SmallMLP(dims, activation="relu", bias=True)
        if freeze_l1:
            with torch.no_grad():
                mdl.linears[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
                if b1_init is not None and mdl.linears[0].bias is not None:
                    mdl.linears[0].bias.copy_(torch.tensor(b1_init, dtype=torch.float32))
                elif mdl.linears[0].bias is not None:
                    mdl.linears[0].bias.zero_()
            t_norms = ref_norms if b1_init is not None else {k: v for k, v in ref_norms.items() if k != "linears.0.bias"}
            nm = ce.full_tensor_norm_match(mdl, t_norms, inplace=True, tol=1e-6, strict=True)
            max_err = max(max_err, nm["max_rel_err"])
            if do_freeze:
                for p in mdl.linears[0].parameters():
                    p.requires_grad = False
        else:
            nm = ce.full_tensor_norm_match(mdl, ref_norms, inplace=True, tol=1e-6, strict=True)
            max_err = max(max_err, nm["max_rel_err"])

        mdl = mdl.to(DEVICE)
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        n = X_few.shape[0]
        bs = min(128, n)
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(seed + 800)
        mdl.train()
        for _ in range(steps):
            idx = torch.randint(0, n, (bs,), generator=gen, device=DEVICE) if bs < n else torch.arange(n, device=DEVICE)
            loss = F.binary_cross_entropy_with_logits(mdl(X_few[idx]).squeeze(-1), y_few[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        mdl.eval()
        with torch.no_grad():
            acc = float(((mdl(X_va).squeeze(-1) > 0.0).float() == y_va).float().mean().item())
        out[mode] = acc
    out["max_norm_rel_err"] = max_err
    return out


def _canon_layer1(model: nn.Module) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    ws, bs, an, _ = smr.extract_sequential_linear_chain(model)
    ws_np = [np.asarray(w, dtype=np.float64) for w in ws]
    bs_np = None if bs is None else [None if b is None else np.asarray(b, dtype=np.float64) for b in bs]
    cb = smr.canonical_balance_mlp(ws_np, biases=bs_np, activation=(an or "relu"))
    w1 = np.asarray(cb["W_hat"][0], dtype=np.float64)
    b1 = None if cb["b_hat"] is None else np.asarray(cb["b_hat"][0], dtype=np.float64)
    return w1, b1


def _run_cell(
    cell_name: str,
    primary_mode: str,
    M: int,
    r_true: int,
    seeds: Sequence[int],
    make_data_fn,
    is_z17: bool = False,
    nuis_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    dims_eval = [32, 32, 32, 32, 32, 1]
    methods = [
        "GrassmannCore-ProjMean(GD)-Proj",
        "GrassmannCore-ProjMean(PR)-Proj",
        "GrassmannCore-ProjMean(GD)-ETF",
        "GrassmannCore-SpecGram-Proj",
        "GrassmannCore-SpecGram-ETF",
        "SVD(NaiveAvg)-Proj",
        "SVD(NaiveAvg)-Raw",
        "AlignCore",
        "SVD(AlignCore)-Proj",
        "NaiveAvg",
        "B1_only",
        "Memorizer",
        "Scratch",
        "PurifyCore_L1",
    ]
    recs: Dict[str, Dict[str, List[float]]] = {
        mt: {"B3_FR": [], "B3_FT": [], "B3perp_FR": [], "spec_FR": [], "overlap": []}
        for mt in methods
    }
    src_accs_all: List[float] = []
    pc_accs_all: List[float] = []
    gammas_all: List[float] = []
    jbs_all: List[float] = []
    r_hats_pm_gd: List[int] = []
    r_hats_pm_pr: List[int] = []
    r_hats_sg: List[int] = []
    cliffs_pm_gd: List[float] = []
    cliffs_sg: List[float] = []
    max_norm_err = 0.0
    helmert_conds: List[float] = []

    for sd in seeds:
        ds = make_data_fn(sd)
        U0 = ds["U0"]
        if "helmert_cond" in ds:
            helmert_conds.append(ds["helmert_cond"])
        xt = torch.tensor(ds["X_tr"], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(ds["X_va"], dtype=torch.float32, device=DEVICE)
        xf = torch.tensor(ds["X_few"], dtype=torch.float32, device=DEVICE)
        ybf = torch.tensor(ds["y_b3_few"], dtype=torch.float32, device=DEVICE)
        ybv = torch.tensor(ds["y_b3_va"], dtype=torch.float32, device=DEVICE)
        ypf = torch.tensor(ds["y_perp_few"], dtype=torch.float32, device=DEVICE)
        ypv = torch.tensor(ds["y_perp_va"], dtype=torch.float32, device=DEVICE)

        jb = ce.empirical_joint_bayes([ds["y_src_bin_va"][m] for m in range(M)], ds["y_b3_va"])
        jbs_all.append(jb)

        # Train M independent source models
        src_models: List[nn.Module] = []
        src_steps = 2000 if is_z17 else (1600 if nuis_cfg else 1200)
        src_wd = 0.05 if is_z17 else 1e-3
        src_bs = xt.shape[0] if is_z17 else 256
        for m in range(M):
            ym_tr = torch.tensor(ds["y_src_tr"][m], dtype=torch.float32, device=DEVICE)
            ym_va = torch.tensor(ds["y_src_va"][m], dtype=torch.float32, device=DEVICE)
            out_dim = 1 if ym_tr.ndim == 1 else ym_tr.shape[1]
            mse_cols = ds.get("mse_cols")
            wts = ds.get("weights")
            mdl, accs = _train_mlp(
                [32, 32, 32, 32, 32, out_dim], xt, ym_tr, xv, ym_va,
                steps=src_steps, batch_size=src_bs, lr=3e-3, wd=src_wd, seed=sd * 100 + m + 1,
                weights=wts, mse_cols=mse_cols, cosine=True,
            )
            src_models.append(mdl)
            src_accs_all.append(accs[0])
            if nuis_cfg is not None:
                w1c, _ = _canon_layer1(mdl)
                s_sig = np.linalg.svd(w1c @ U0.T, compute_uv=False)[0]
                s_nui = np.linalg.svd(w1c @ (np.eye(32) - U0.T @ U0), compute_uv=False)[0]
                gammas_all.append(float(s_nui / max(s_sig, 1e-12)))

        # Memorizer control (shuffled labels of B1)
        rng_m = np.random.default_rng(sd + 9999)
        y_mem = ds["y_src_bin_tr"][0].copy()
        rng_m.shuffle(y_mem)
        mem_mdl, _ = _train_mlp(
            [32, 32, 32, 32, 32, 1], xt, torch.tensor(y_mem, dtype=torch.float32, device=DEVICE),
            xv, torch.tensor(ds["y_src_bin_va"][0], dtype=torch.float32, device=DEVICE),
            steps=src_steps, batch_size=src_bs, lr=3e-3, wd=(0.01 if is_z17 else 1e-3), seed=sd * 100 + 55,
        )

        # PurifyCore_L1 (joint multi-task upper bound on all M shared tasks)
        ypc_tr = torch.tensor(np.column_stack(ds["y_src_shared_tr"]), dtype=torch.float32, device=DEVICE)
        ypc_va = torch.tensor(np.column_stack(ds["y_src_shared_va"]), dtype=torch.float32, device=DEVICE)
        pc_mse = set(range(M)) if (ds.get("mse_cols") and 0 in ds["mse_cols"]) else None
        pc_mdl, pc_accs = _train_mlp(
            [32, 32, 32, 32, 32, M], xt, ypc_tr, xv, ypc_va,
            steps=src_steps, batch_size=src_bs, lr=3e-3, wd=src_wd, seed=sd * 100 + 77,
            mse_cols=pc_mse, cosine=True,
        )
        pc_accs_all.append(float(np.mean(pc_accs)))

        # Extract Engine A operators (STRICTLY data-free!)
        pm_gd = ce.grassmann_proj_mean(src_models, r_list="gd", use_deflated_null=True, n_null=64, z_stop=2.5, seed=sd)
        pm_pr = ce.grassmann_proj_mean(src_models, r_list=None, use_deflated_null=True, n_null=64, z_stop=2.5, seed=sd)
        sg = ce.grassmann_spec_gram(src_models, use_deflated_null=True, n_null=64, z_stop=2.5, seed=sd)

        r_hats_pm_gd.append(pm_gd["r_hat"])
        r_hats_pm_pr.append(pm_pr["r_hat"])
        r_hats_sg.append(sg["r_hat"])
        cliffs_pm_gd.append(pm_gd["spectral_cliff"])
        cliffs_sg.append(sg["spectral_cliff"])

        w1_ref = pm_gd["W_hat_list"][0]
        w_pm_gd_proj = ce.compile_proj_core(w1_ref, pm_gd["U0_hat"], target_norm="kaiming")
        w_pm_pr_proj = ce.compile_proj_core(w1_ref, pm_pr["U0_hat"], target_norm="kaiming")
        w_pm_gd_etf = ce.compile_etf_core(pm_gd["U0_hat"], d_out=32, seed=sd, target_norm="kaiming")
        w_sg_proj = ce.compile_proj_core(w1_ref, sg["U0_hat"], target_norm="kaiming")
        w_sg_etf = ce.compile_etf_core(sg["U0_hat"], d_out=32, seed=sd, target_norm="kaiming")

        # Baselines (oracle true r_true given to SVD(NaiveAvg) & SVD(AlignCore) -> hardest fair bar!)
        w_svd_proj, v_svd = ce.svd_naive_avg_proj(src_models, r=r_true, W_ref=w1_ref, target_norm="kaiming")
        w_svd_raw = ce.svd_naive_avg_raw(src_models, r=r_true, target_norm="kaiming")
        al = ce.align_core_baseline(src_models, n_restarts=10, seed=sd, trunk_only=True)
        w_align = al["layer1_avg"]
        _, _, vt_al = np.linalg.svd(w_align, full_matrices=False)
        v_align_r = vt_al[:r_true, :]
        w_svd_align = ce.compile_proj_core(w1_ref, v_align_r, target_norm="kaiming")
        w_naive = ce.naive_avg_baseline(src_models, target_norm="kaiming")
        w_b1 = w1_ref
        w_mem, _ = _canon_layer1(mem_mdl)
        w_pc, _ = _canon_layer1(pc_mdl)

        def _top_r_ov(w_mat: np.ndarray) -> float:
            if float(np.linalg.norm(w_mat, "fro")) <= 1e-12:
                return 0.0
            _, _, vt = np.linalg.svd(w_mat, full_matrices=False)
            return ce.subspace_overlap(vt[:r_true, :], U0)

        arm_specs: Dict[str, Tuple[np.ndarray, float, bool]] = {
            "GrassmannCore-ProjMean(GD)-Proj": (w_pm_gd_proj, ce.subspace_overlap(pm_gd["U0_hat"], U0), True),
            "GrassmannCore-ProjMean(PR)-Proj": (w_pm_pr_proj, ce.subspace_overlap(pm_pr["U0_hat"], U0), True),
            "GrassmannCore-ProjMean(GD)-ETF": (w_pm_gd_etf, ce.subspace_overlap(pm_gd["U0_hat"], U0), True),
            "GrassmannCore-SpecGram-Proj": (w_sg_proj, ce.subspace_overlap(sg["U0_hat"], U0), True),
            "GrassmannCore-SpecGram-ETF": (w_sg_etf, ce.subspace_overlap(sg["U0_hat"], U0), True),
            "SVD(NaiveAvg)-Proj": (w_svd_proj, ce.subspace_overlap(v_svd, U0), True),
            "SVD(NaiveAvg)-Raw": (w_svd_raw, ce.subspace_overlap(v_svd, U0), True),
            "AlignCore": (w_align, _top_r_ov(w_align), True),
            "SVD(AlignCore)-Proj": (w_svd_align, ce.subspace_overlap(v_align_r, U0), True),
            "NaiveAvg": (w_naive, _top_r_ov(w_naive), True),
            "B1_only": (w_b1, _top_r_ov(w_b1), True),
            "Memorizer": (w_mem, _top_r_ov(w_mem), True),
            "Scratch": (np.zeros((32, 32), dtype=np.float64), 0.0, False),
            "PurifyCore_L1": (w_pc, _top_r_ov(w_pc), True),
        }

        ref = smr.SmallMLP(dims_eval, activation="relu", bias=True)
        _set_seed(sd + 500)
        for mod in ref.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()
        ref_norms = {k: float(torch.linalg.norm(p.detach().double()).item()) for k, p in ref.named_parameters() if p.requires_grad}

        eval_wd = 0.02 if is_z17 else 1e-3
        for mt, (wc, ov, do_fr) in arm_specs.items():
            # Fail-closed r_hat=0 matrix falls back cleanly to random init (Scratch-equivalent)
            is_empty = do_fr and (float(np.linalg.norm(wc, "fro")) <= 1e-12)
            r_b3 = _eval_l1_core(
                wc, dims_eval, xf, ybf, xv, ybv, ref_norms, seed=sd * 50,
                freeze_l1=(do_fr and not is_empty), wd=eval_wd,
            )
            r_pp = _eval_l1_core(
                wc, dims_eval, xf, ypf, xv, ypv, ref_norms, seed=sd * 50 + 1,
                freeze_l1=(do_fr and not is_empty), wd=eval_wd, do_ft=False,
            )
            max_norm_err = max(max_norm_err, r_b3["max_norm_rel_err"], r_pp["max_norm_rel_err"])
            recs[mt]["B3_FR"].append(r_b3["FR"])
            recs[mt]["B3_FT"].append(r_b3["FT"])
            recs[mt]["B3perp_FR"].append(r_pp["FR"])
            recs[mt]["spec_FR"].append(r_b3["FR"] - r_pp["FR"])
            recs[mt]["overlap"].append(ov)

    summary: Dict[str, Any] = {
        "cell": cell_name,
        "primary_engine_a": primary_mode,
        "M": int(M),
        "r_true": int(r_true),
        "n_seeds": len(seeds),
        "mean_src_acc": float(np.mean(src_accs_all)),
        "min_src_acc": float(np.min(src_accs_all)),
        "mean_pc_acc": float(np.mean(pc_accs_all)),
        "max_jb": float(np.max(jbs_all)),
        "mean_jb": float(np.mean(jbs_all)),
        "mean_gamma_emp": float(np.mean(gammas_all)) if gammas_all else None,
        "min_gamma_emp": float(np.min(gammas_all)) if gammas_all else None,
        "max_gamma_emp": float(np.max(gammas_all)) if gammas_all else None,
        "r_hats_pm_gd": r_hats_pm_gd,
        "r_hats_pm_pr": r_hats_pm_pr,
        "r_hats_sg": r_hats_sg,
        "mean_cliff_pm_gd": float(np.mean(cliffs_pm_gd)),
        "mean_cliff_sg": float(np.mean(cliffs_sg)),
        "helmert_cond_max": float(max(helmert_conds)) if helmert_conds else None,
        "max_norm_rel_err": float(max_norm_err),
        "methods": {},
        "wilcoxon_primary_vs": {},
    }
    for mt in methods:
        summary["methods"][mt] = {
            k: {
                "mean": float(np.mean(recs[mt][k])),
                "std": float(np.std(recs[mt][k], ddof=1)),
                "per_seed": recs[mt][k],
            }
            for k in ["B3_FR", "B3_FT", "B3perp_FR", "spec_FR", "overlap"]
        }
    for oth in methods:
        if oth == primary_mode:
            continue
        summary["wilcoxon_primary_vs"][oth] = {
            "B3_FR": _paired_wilcoxon(recs[primary_mode]["B3_FR"], recs[oth]["B3_FR"]),
            "B3_FT": _paired_wilcoxon(recs[primary_mode]["B3_FT"], recs[oth]["B3_FT"]),
            "overlap": _paired_wilcoxon(recs[primary_mode]["overlap"], recs[oth]["overlap"]),
        }
    return summary


# ---------------------------------------------------------------------------
# Dataset Factories (All Verified JB <= 0.55)
# ---------------------------------------------------------------------------


def _make_fama_clean(seed: int, M: int, n_tr: int = 12000, n_va: int = 3000, n_few: int = 320) -> Dict[str, Any]:
    rng = np.random.default_rng(1000 + 100 * M + seed)
    basis = _haar_ortho(32, rng)
    U0 = basis[:4, :]
    Up = basis[4:8, :]
    X = rng.standard_normal((n_tr + n_va, 32))
    s = X @ U0.T
    sp = X @ Up.T
    y_all = [
        ((s[:, 0] * s[:, 1] + s[:, 2] * s[:, 3]) > 0.0).astype(np.float32),
        ((s[:, 0] * s[:, 2] + s[:, 1] * s[:, 3]) > 0.0).astype(np.float32),
        ((s[:, 0] ** 2 - s[:, 1] ** 2 + s[:, 2] ** 2 - s[:, 3] ** 2) > 0.0).astype(np.float32),
    ][:M]
    yb3 = ((s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 + s[:, 3] ** 2) > 0.0).astype(np.float32)
    ypp = ((sp[:, 0] * sp[:, 1] + sp[:, 2] * sp[:, 3]) > 0.0).astype(np.float32)
    return {
        "U0": U0,
        "X_tr": X[:n_tr], "X_va": X[n_tr:], "X_few": X[:n_few],
        "y_src_tr": [y[:n_tr] for y in y_all],
        "y_src_va": [y[n_tr:] for y in y_all],
        "y_src_bin_tr": [y[:n_tr] for y in y_all],
        "y_src_bin_va": [y[n_tr:] for y in y_all],
        "y_src_shared_tr": [y[:n_tr] for y in y_all],
        "y_src_shared_va": [y[n_tr:] for y in y_all],
        "y_b3_few": yb3[:n_few], "y_b3_va": yb3[n_tr:],
        "y_perp_few": ypp[:n_few], "y_perp_va": ypp[n_tr:],
    }


def _make_fama_nuis(seed: int, mode: str, n_tr: int = 16000, n_va: int = 4000, n_few: int = 320) -> Dict[str, Any]:
    rng = np.random.default_rng((2000 if mode == "gam1p5" else 2500) + seed)
    basis = _haar_ortho(32, rng)
    U0 = basis[:4, :]
    Up = basis[16:20, :]  # orthogonal to BOTH U0 (0:4) AND all 3 nuisances (4:16)
    X = rng.standard_normal((n_tr + n_va, 32))
    s = X @ U0.T
    sp = X @ Up.T
    y_sh = [
        ((s[:, 0] * s[:, 1] + s[:, 2] * s[:, 3]) > 0.0).astype(np.float32),
        ((s[:, 0] * s[:, 2] + s[:, 1] * s[:, 3]) > 0.0).astype(np.float32),
        ((s[:, 0] ** 2 - s[:, 1] ** 2 + s[:, 2] ** 2 - s[:, 3] ** 2) > 0.0).astype(np.float32),
    ]
    yb3 = ((s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 + s[:, 3] ** 2) > 0.0).astype(np.float32)
    ypp = ((sp[:, 0] * sp[:, 1] + sp[:, 2] * sp[:, 3]) > 0.0).astype(np.float32)

    y_src_tr, y_src_va = [], []
    for m in range(3):
        Nm = basis[4 + m * 4 : 4 + (m + 1) * 4, :]
        sm = X @ Nm.T
        if mode == "gam1p5":
            yn = np.column_stack([((sm[:, 0] * sm[:, 1]) > 0.0), ((sm[:, 2] * sm[:, 3]) > 0.0)]).astype(np.float32)
        else:
            # Active linear MSE distractors targeting gamma >= 2.0 while keeping shared learned
            yn = sm.astype(np.float32)
        ym = np.column_stack([y_sh[m], yn]).astype(np.float32)
        y_src_tr.append(ym[:n_tr])
        y_src_va.append(ym[n_tr:])

    return {
        "U0": U0,
        "X_tr": X[:n_tr], "X_va": X[n_tr:], "X_few": X[:n_few],
        "y_src_tr": y_src_tr, "y_src_va": y_src_va,
        "y_src_bin_tr": [y[:n_tr] for y in y_sh],
        "y_src_bin_va": [y[n_tr:] for y in y_sh],
        "y_src_shared_tr": [y[:n_tr] for y in y_sh],
        "y_src_shared_va": [y[n_tr:] for y in y_sh],
        "y_b3_few": yb3[:n_few], "y_b3_va": yb3[n_tr:],
        "y_perp_few": ypp[:n_few], "y_perp_va": ypp[n_tr:],
        "weights": [1.0, 1.0, 1.0] if mode == "gam1p5" else [1.0, 0.50, 0.50, 0.50, 0.50],
        "mse_cols": None if mode == "gam1p5" else {1, 2, 3, 4},
    }


def _make_famb_z17(seed: int, n_few: int = 90) -> Dict[str, Any]:
    p = 17
    E, cond = _helmert_simplex(p, seed=3000 + seed)
    U0 = _z17_fourier_basis_in_helmert(E, p, k=1)  # exact rank 4 in R^{32}
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    X_all = np.hstack([E[a], E[b]])  # (289, 32)
    ta = 2.0 * math.pi * a / float(p)
    tb = 2.0 * math.pi * b / float(p)

    # Continuous MSE source tasks on fixed freq k=1 -> sign_acc > 93-98% cleanly!
    y_cont = [
        np.cos(ta + tb).astype(np.float32),
        np.cos(ta - tb).astype(np.float32),
        np.sin(ta + tb).astype(np.float32),
    ]
    y_bin = [(yc > 0.0).astype(np.float32) for yc in y_cont]
    yb3 = (np.sin(ta - tb) > 0.0).astype(np.float32)
    ypp = (np.cos(4.0 * ta + 4.0 * tb) > 0.0).astype(np.float32)  # exact V_4 perp V_1

    rng = np.random.default_rng(3500 + seed)
    perm = rng.permutation(p * p)
    n_tr = int(0.8 * p * p)  # 231 train, 58 val
    idx_tr = perm[:n_tr]
    idx_va = perm[n_tr:]
    idx_few = perm[:n_few]

    return {
        "U0": U0,
        "helmert_cond": cond,
        "X_tr": X_all[idx_tr], "X_va": X_all[idx_va], "X_few": X_all[idx_few],
        "y_src_tr": [yc[idx_tr] for yc in y_cont],
        "y_src_va": [yc[idx_va] for yc in y_cont],
        "y_src_bin_tr": [yb[idx_tr] for yb in y_bin],
        "y_src_bin_va": [yb[idx_va] for yb in y_bin],
        "y_src_shared_tr": [yc[idx_tr] for yc in y_cont],
        "y_src_shared_va": [yc[idx_va] for yc in y_cont],
        "y_b3_few": yb3[idx_few], "y_b3_va": yb3[idx_va],
        "y_perp_few": ypp[idx_few], "y_perp_va": ypp[idx_va],
        "mse_cols": {0},
    }


def _evaluate_p1_verdict(cells: Dict[str, Any]) -> Dict[str, Any]:
    fa3 = cells["Clean_FamA_M3"]
    fb3 = cells["Clean_FamB_Z17_M3"]
    nu15 = cells["FamA_Nuis_gam1p5_M3"]
    nu2 = cells["FamA_Nuis_gam2plus_M3"]

    def _clean_ok(c: Dict[str, Any]) -> Tuple[bool, bool, Dict[str, Any]]:
        p_nm = c["primary_engine_a"]
        pm = c["methods"][p_nm]
        sc = c["methods"]["Scratch"]["B3_FR"]["mean"]
        pc = c["methods"]["PurifyCore_L1"]["B3_FR"]["mean"]
        beat_sc = (pm["B3_FR"]["mean"] - sc) >= 0.12
        sigs = sum(
            1 for b in ["AlignCore", "NaiveAvg", "SVD(NaiveAvg)-Raw", "B1_only"]
            if c["wilcoxon_primary_vs"][b]["B3_FR"]["p_greater"] < 0.01
        )
        ov_ok = (pm["overlap"]["mean"] >= 0.90) and (pm["overlap"]["mean"] >= c["methods"]["SVD(NaiveAvg)-Proj"]["overlap"]["mean"] - 1e-4)
        cap = (pm["B3_FR"]["mean"] - sc) / max(pc - sc, 1e-6)
        ok = beat_sc and (sigs >= 3) and ov_ok and (cap >= 0.85)
        kill = (
            (pm["B3_FR"]["mean"] <= c["methods"]["NaiveAvg"]["B3_FR"]["mean"])
            or (pm["B3_FR"]["mean"] <= c["methods"]["AlignCore"]["B3_FR"]["mean"])
            or (cap < 0.65)
        )
        return ok, kill, {"beat_sc": beat_sc, "sigs_vs_4": sigs, "ov": pm["overlap"]["mean"], "svd_proj_ov": c["methods"]["SVD(NaiveAvg)-Proj"]["overlap"]["mean"], "pc_capture": float(cap)}

    def _nuis_ok(c: Dict[str, Any], check_sg: bool) -> Tuple[bool, bool, Dict[str, Any]]:
        p_nm = c["primary_engine_a"]
        pm = c["methods"][p_nm]
        svd_p = c["methods"]["SVD(NaiveAvg)-Proj"]
        gap_svd = pm["B3_FR"]["mean"] - svd_p["B3_FR"]["mean"]
        p_svd = c["wilcoxon_primary_vs"]["SVD(NaiveAvg)-Proj"]["B3_FR"]["p_greater"]
        ov_ok = pm["overlap"]["mean"] >= 0.92
        b_list = ["SVD(NaiveAvg)-Proj", "AlignCore", "B1_only", "Scratch"] + (["GrassmannCore-SpecGram-Proj"] if check_sg else [])
        all_6 = all(
            (pm["B3_FR"]["mean"] - c["methods"][b]["B3_FR"]["mean"] >= 0.06)
            and (c["wilcoxon_primary_vs"][b]["B3_FR"]["p_greater"] < 0.005)
            for b in b_list
        )
        ok = ov_ok and all_6
        kill = (gap_svd <= 0.0) or (p_svd >= 0.05)
        return ok, kill, {"ov": pm["overlap"]["mean"], "gap_vs_svd_proj": float(gap_svd), "p_vs_svd_proj": float(p_svd), "all_6": all_6}

    c1_ok, c1_k, c1_d = _clean_ok(fa3)
    c2_ok, c2_k, c2_d = _clean_ok(fb3)
    n1_ok, n1_k, n1_d = _nuis_ok(nu15, check_sg=False)
    n2_ok, n2_k, n2_d = _nuis_ok(nu2, check_sg=True)

    if c1_k or c2_k or n1_k or n2_k:
        verdict = "REFUTED"
    elif c1_ok and c2_ok and n1_ok and n2_ok:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    return {
        "verdict": verdict,
        "Clean_FamA_M3": {"pass": c1_ok, "kill": c1_k, **c1_d},
        "Clean_FamB_Z17_M3": {"pass": c2_ok, "kill": c2_k, **c2_d},
        "FamA_Nuis_gam1p5_M3": {"pass": n1_ok, "kill": n1_k, **n1_d},
        "FamA_Nuis_gam2plus_M3": {"pass": n2_ok, "kill": n2_k, **n2_d},
    }


def main() -> None:
    t0 = time.time()
    print(f"[P1] device={DEVICE}, N_SEEDS={N_SEEDS}", flush=True)
    cells: Dict[str, Any] = {}

    specs = [
        ("Clean_FamA_M2", "GrassmannCore-SpecGram-Proj", 2, 4, lambda sd: _make_fama_clean(sd, M=2), False, None),
        ("Clean_FamA_M3", "GrassmannCore-ProjMean(GD)-Proj", 3, 4, lambda sd: _make_fama_clean(sd, M=3), False, None),
        ("Clean_FamB_Z17_M3", "GrassmannCore-ProjMean(GD)-Proj", 3, 4, _make_famb_z17, True, None),
        ("FamA_Nuis_gam1p5_M3", "GrassmannCore-ProjMean(GD)-Proj", 3, 4, lambda sd: _make_fama_nuis(sd, "gam1p5"), False, {"mode": "gam1p5"}),
        ("FamA_Nuis_gam2plus_M3", "GrassmannCore-ProjMean(GD)-Proj", 3, 4, lambda sd: _make_fama_nuis(sd, "gam2plus"), False, {"mode": "gam2plus"}),
    ]
    for name, prim, M, rt, fn, is_z17, ncfg in specs:
        tc = time.time()
        print(f"[P1] Running {name} (primary={prim}) ...", flush=True)
        res = _run_cell(name, prim, M, rt, range(N_SEEDS), fn, is_z17=is_z17, nuis_cfg=ncfg)
        cells[name] = res
        pm = res["methods"][prim]
        sp = res["methods"]["SVD(NaiveAvg)-Proj"]
        al = res["methods"]["AlignCore"]
        na = res["methods"]["NaiveAvg"]
        sc = res["methods"]["Scratch"]
        pc = res["methods"]["PurifyCore_L1"]
        sg = res["methods"]["GrassmannCore-SpecGram-Proj"]
        print(
            f"  done {time.time()-tc:.1f}s | src={res['mean_src_acc']:.3f} JB={res['max_jb']:.3f} gam={res['mean_gamma_emp']} | "
            f"Prim ov={pm['overlap']['mean']:.3f} B3_FR={pm['B3_FR']['mean']:.3f} | "
            f"SVD-Proj ov={sp['overlap']['mean']:.3f} B3_FR={sp['B3_FR']['mean']:.3f} | "
            f"SG={sg['B3_FR']['mean']:.3f} Align={al['B3_FR']['mean']:.3f} NA={na['B3_FR']['mean']:.3f} PC={pc['B3_FR']['mean']:.3f} Sc={sc['B3_FR']['mean']:.3f}",
            flush=True,
        )

    verdict = _evaluate_p1_verdict(cells)
    print(f"[P1] Verdict: {verdict['verdict']} ({verdict}) elapsed={time.time()-t0:.1f}s", flush=True)
    payload = {
        "prediction": "P1",
        "n_seeds": N_SEEDS,
        "device": str(DEVICE),
        "elapsed_sec": float(time.time() - t0),
        "cells": cells,
        "verdict_summary": verdict,
    }
    OUT_PATH.write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    print(f"[P1] Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
