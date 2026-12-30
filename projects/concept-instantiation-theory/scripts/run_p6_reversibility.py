# Archival provenance script: exact Stage 2 experiment script referencing original sprint module names
# (ci_operators / concept_extraction; packaged standalone as concept_instantiation v0.1.0 in ../src/).
"""Stage 2 Experiment P6: Bidirectional Reversibility & Decoupled Defect Decomposition.

Implements pre-registered P6 from stage1_theory.md §7.2 and stage1_critique.md §4:
  - (6a) 6 end-to-end regimes (N=10 seeds, full_tensor_norm_match < 1e-6):
         Oracle_ETF, Window_ProjMean_ETF, Window_ProjMean_Proj,
         Window_SVD_NaiveAvg_Raw, Outside_Lazy_ETF, Outside_WDCollapse_ETF.
         Exact delta_cone = mu_dead + (k2 - 1)/r (exact limit 2 - 1/r at zero).
  - (6b) Strictly Decoupled seed_stratified_perm_spearman (n_perm=10000, n_z=4096,
         rank_tol=1e-7, N=10 seeds):
           (i)  fixed d_cone = 0 subspace sweep (theta_deg in [0, 90])
           (ii) fixed d_sub = 0 geometry sweep (ETF, MildSkew, HalfCone,
                HeavyTail, ZeroPad_RankR — HeavyTail skew_ratio=20.0 checked clean!)
           (iii) composite d_sub + 0.25 * d_cone
  - (6c) Z_17 overlapping vs disjoint Fourier basins filtered by G9 >= 0.85 via
         ce.zero_diag_off_gram_overlap (strict exact_signed_auroc, dir=+1).

Domain scope: 100% domain-neutral mathematical deep learning physics.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
OUT_PATH = RESULTS_DIR / "p6_reversibility.json"

N_SEEDS = 10
D_IN = 32
D_HID = 32
R_CONCEPT = 4
N_TR = 4000
N_FEW = 500
N_VA = 2000
N_Z = 4096
RANK_TOL = 1e-7
N_PERM = 10000
GAMMA_NUIS = 2.2
HEAVY_TAIL_SKEW = 20.0
HALF_CONE_SPREAD = 0.80


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _adamw(params, lr: float, wd: float, betas=(0.9, 0.999)) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas, fused=(DEVICE.type == "cuda"))


def _haar_rot(r: int, rng: np.random.Generator) -> np.ndarray:
    q, rm = np.linalg.qr(rng.standard_normal((r, r)))
    signs = np.where(np.diag(rm) >= 0.0, 1.0, -1.0)
    return q * signs[None, :]


def _eval_fr_bnew(w_core: np.ndarray, ds: Dict[str, Any], seed: int, steps: int = 400) -> float:
    if float(np.linalg.norm(w_core, "fro")) < RANK_TOL:
        return 0.5
    x_tr = torch.tensor(ds["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    y_tr = torch.tensor(ds["splits"]["tr"]["b_new"][:, None], dtype=torch.float32, device=DEVICE)
    x_va = torch.tensor(ds["splits"]["va"]["X"], dtype=torch.float32, device=DEVICE)
    y_va = ds["splits"]["va"]["b_new"]

    w_t = torch.tensor(w_core, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        h_tr = F.relu(x_tr @ w_t.T)
        h_va = F.relu(x_va @ w_t.T)
        mu = h_tr.mean(dim=0, keepdim=True)
        sd = h_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
        h_tr = (h_tr - mu) / sd
        h_va = (h_va - mu) / sd

    _set_seed(seed + 8888)
    head = ce.SmallMLP(dims=[w_core.shape[0], 32, 1], activation="relu", bias=True).to(DEVICE)
    opt = _adamw(head.parameters(), lr=1e-2, wd=1e-2)
    rng = np.random.default_rng(seed + 8889)
    n_tr = h_tr.shape[0]
    idx_all = torch.tensor(rng.integers(0, n_tr, size=(steps, 256)), dtype=torch.long, device=DEVICE)
    head.train()
    for st in range(steps):
        idx = idx_all[st]
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(h_tr[idx]), y_tr[idx])
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        pred = (head(h_va).squeeze(-1) > 0.0).cpu().numpy().astype(np.float64)
    return float(np.mean(pred == y_va))


def _match_w(w_raw: np.ndarray, ref_model: nn.Module) -> Tuple[np.ndarray, float]:
    if float(np.linalg.norm(w_raw, "fro")) < RANK_TOL:
        return np.zeros_like(w_raw, dtype=np.float64), 0.0
    m = copy.deepcopy(ref_model).to(DEVICE)
    with torch.no_grad():
        m.linears[0].weight.copy_(torch.tensor(w_raw, dtype=torch.float32, device=DEVICE))
    nm = ce.full_tensor_norm_match(m, ref_model, inplace=True, tol=1e-6, strict=True)
    w_m = m.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return w_m, float(nm["max_rel_err"])


def _train_m3_window(ds: Dict[str, Any], seed: int) -> Tuple[List[np.ndarray], List[float]]:
    """Train M=3 Regime-II children with orthogonal active nuisances & independent perms."""
    u0 = ds["U0"]
    x_tr_np = ds["splits"]["tr"]["X"]
    x_va_np = ds["splits"]["va"]["X"]
    ex = u0.copy()
    rng_t = np.random.default_rng(seed + 1234)
    ws = []
    vas = []
    for m in range(3):
        v_nm = ci.sample_orthonormal_basis(2, D_IN, seed=seed + 300 + m * 29, exclude_basis=ex)
        ex = np.vstack([ex, v_nm])
        rot = _haar_rot(R_CONCEPT, rng_t)
        zt = x_tr_np @ (rot @ u0).T
        nt = x_tr_np @ v_nm.T
        zv = x_va_np @ (rot @ u0).T
        nv = x_va_np @ v_nm.T
        st = zt[:, 0] * zt[:, 1] + zt[:, 2] * zt[:, 3]
        ntc = nt[:, 0] * nt[:, 1]
        sv = zv[:, 0] * zv[:, 1] + zv[:, 2] * zv[:, 3]
        nvc = nv[:, 0] * nv[:, 1]
        yt = ((st / max(float(np.std(st)), 1e-6)) + GAMMA_NUIS * (ntc / max(float(np.std(ntc)), 1e-6)) > 0.0).astype(np.float64)
        yv = ((sv / max(float(np.std(sv)), 1e-6)) + GAMMA_NUIS * (nvc / max(float(np.std(nvc)), 1e-6)) > 0.0).astype(np.float64)

        _set_seed(seed * 100 + m)
        mod = ce.SmallMLP(dims=[D_IN, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
        xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
        ytt = torch.tensor(yt[:, None], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(x_va_np, dtype=torch.float32, device=DEVICE)
        yvt = torch.tensor(yv[:, None], dtype=torch.float32, device=DEVICE)
        opt = _adamw(mod.parameters(), lr=3e-3, wd=2e-2)
        rng_b = np.random.default_rng(seed * 100 + m + 77)
        idx_all = torch.tensor(rng_b.integers(0, xt.shape[0], size=(1000, 256)), dtype=torch.long, device=DEVICE)
        for st in range(1000):
            idx = idx_all[st]
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(mod(xt[idx]), ytt[idx]).backward()
            opt.step()
        mod.eval()
        with torch.no_grad():
            vas.append(float(((mod(xv) > 0.0) == (yvt > 0.5)).float().mean().item()))
        w1 = mod.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
        ws.append(w1[rng_t.permutation(D_HID)])
    return ws, vas


def _train_m3_lazy_outside(ds: Dict[str, Any], seed: int) -> List[np.ndarray]:
    """Train M=3 Lazy-NTK (2L d_hid=256, vanilla SGD lr0/alpha^2, alpha=50) outside W_eff."""
    alpha = 50.0
    lr = 1.0 / (alpha ** 2)
    x_tr = torch.tensor(ds["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    ws = []
    for m, tk in enumerate(("b_src", "b_new", "b_leap4")):
        yt = torch.tensor(ds["splits"]["tr"][tk][:, None], dtype=torch.float32, device=DEVICE)
        _set_seed(seed * 100 + 50 + m)
        mod = ce.SmallMLP(dims=[D_IN, 256, 1], activation="relu", bias=False).to(DEVICE)
        with torch.no_grad():
            f0 = mod(x_tr).detach()
        opt = torch.optim.SGD(mod.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
        rng_b = np.random.default_rng(seed * 100 + 99 + m)
        for _ in range(2500):
            idx = rng_b.integers(0, x_tr.shape[0], size=256)
            opt.zero_grad()
            out = alpha * (mod(x_tr[idx]) - f0[idx])
            F.binary_cross_entropy_with_logits(out, yt[idx]).backward()
            opt.step()
        ws.append(mod.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy())
    return ws


def _train_m3_wd_collapse(ds: Dict[str, Any], seed: int) -> List[np.ndarray]:
    x_tr = torch.tensor(ds["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ds["splits"]["tr"]["b_src"][:, None], dtype=torch.float32, device=DEVICE)
    ws = []
    for m in range(3):
        _set_seed(seed * 100 + 80 + m)
        mod = ce.SmallMLP(dims=[D_IN, D_HID, D_HID, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=15.0)
        rng_b = np.random.default_rng(seed * 100 + 180 + m)
        for _ in range(1200):
            idx = rng_b.integers(0, x_tr.shape[0], size=256)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(mod(x_tr[idx]), yt[idx]).backward()
            opt.step()
        ws.append(mod.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy())
    return ws


def _train_z17_embed(perm: np.ndarray, seed: int, steps: int = 6000) -> Tuple[np.ndarray, float]:
    """Train 2L Transformer on Z_17 group (a (+) b) = pi^{-1}((pi(a) + pi(b)) mod 17)."""
    p = 17
    inv_perm = np.argsort(perm)
    idx_all = np.arange(p * p, dtype=np.int64)
    a_all = idx_all // p
    b_all = idx_all % p
    y_all = inv_perm[(perm[a_all] + perm[b_all]) % p]

    rng = np.random.default_rng(seed)
    order = rng.permutation(p * p)
    n_tr = int(round(0.80 * p * p))
    tr_idx, va_idx = order[:n_tr], order[n_tr:]

    x_tr = torch.tensor(np.stack([a_all[tr_idx], b_all[tr_idx]], axis=1), dtype=torch.long, device=DEVICE)
    y_tr = torch.tensor(y_all[tr_idx], dtype=torch.long, device=DEVICE)
    x_va = torch.tensor(np.stack([a_all[va_idx], b_all[va_idx]], axis=1), dtype=torch.long, device=DEVICE)
    y_va = torch.tensor(y_all[va_idx], dtype=torch.long, device=DEVICE)

    _set_seed(seed + 17000)
    mod = ce.SmallTransformer(
        vocab_size=p, d_model=32, n_heads=2, n_layers=2, d_ff=64, d_out=p,
        max_seq_len=2, activation="relu", bias=False, norm_affine=False,
        causal=False, pool="last", use_pos_embed=True, use_final_norm=False,
    ).to(DEVICE)
    opt = _adamw(mod.parameters(), lr=3e-3, wd=1.0, betas=(0.9, 0.98))
    mod.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(mod(x_tr), y_tr).backward()
        opt.step()
    mod.eval()
    with torch.no_grad():
        va_acc = float((mod(x_va).argmax(dim=-1) == y_va).float().mean().item())
        e_mat = mod.token_embed.weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return e_mat, va_acc


def _summarize(records: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(records)}
    for k in keys:
        vals = np.array([float(r[k]) for r in records], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return out


def main() -> None:
    t0 = time.time()
    print(f"[P6] Running on {DEVICE}, N_SEEDS={N_SEEDS}, n_perm={N_PERM}")
    assert "small_matrix_rmt" not in sys.modules

    regimes_6a = (
        "Oracle_ETF",
        "Window_ProjMean_ETF",
        "Window_ProjMean_Proj",
        "Window_SVD_NaiveAvg_Raw",
        "Outside_Lazy_ETF",
        "Outside_WDCollapse_ETF",
    )
    recs_6a: Dict[str, List[Dict[str, Any]]] = {r: [] for r in regimes_6a}
    sub_sweep_recs: List[Dict[str, Any]] = []
    cone_sweep_recs: List[Dict[str, Any]] = []
    max_norm_rel_err = 0.0
    jb_logs = []

    thetas_deg = (0, 20, 40, 60, 75, 90)
    cone_modes = [
        ("ETF", "ETF", {}),
        ("MildSkew", "MildSkew", dict(mild_skew_ratio=2.0)),
        ("HalfCone", "HalfCone", dict(half_cone_spread=HALF_CONE_SPREAD)),
        ("HeavyTail", "HeavyTail", dict(skew_ratio=HEAVY_TAIL_SKEW)),
        ("ZeroPad_RankR", "ZeroPad_RankR", {}),
    ]

    for seed in range(N_SEEDS):
        ds = ci.generate_primitive1_dataset(
            n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
            regime="R0_Clean", seed=seed, verify_jb=True, jb_max=0.55,
        )
        jb_logs.append({"seed": int(seed), "jb_tr": float(ds["jb_bnew_given_bsrc_tr"]), "jb_va": float(ds["jb_bnew_given_bsrc_va"])})
        u0 = ds["U0"]
        _set_seed(seed + 11)
        ref_model = ce.SmallMLP(dims=[D_IN, D_HID, D_HID, 1], activation="relu", bias=False).to(DEVICE)
        t_norm = float(torch.linalg.norm(ref_model.linears[0].weight.detach().double()).item())

        # --- (6a) 6 end-to-end regimes ---
        w_or, ne_or = _match_w(ce.compile_etf_core(u0, d_out=D_HID, seed=seed, target_norm=t_norm), ref_model)
        fr_or = _eval_fr_bnew(w_or, ds, seed=seed)
        max_norm_rel_err = max(max_norm_rel_err, ne_or)

        w_win, win_vas = _train_m3_window(ds, seed=seed)
        pm_win = ce.grassmann_proj_mean(w_win, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=seed, canonical_balance=False)
        w_pm_etf, ne1 = _match_w(ce.compile_etf_core(pm_win["U0_hat"], d_out=D_HID, seed=seed + 1, target_norm=t_norm), ref_model)
        w_pm_proj, ne2 = _match_w(ce.compile_proj_core(w_win[0], pm_win["U0_hat"], target_norm=t_norm), ref_model)
        w_svd_raw, ne3 = _match_w(ce.svd_naive_avg_raw(w_win, r=R_CONCEPT, canonical_balance=False, target_norm=t_norm), ref_model)

        w_lazy = _train_m3_lazy_outside(ds, seed=seed)
        pm_lazy = ce.grassmann_proj_mean(w_lazy, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=seed, canonical_balance=False)
        w_lz_etf, ne4 = _match_w(ce.compile_etf_core(pm_lazy["U0_hat"], d_out=D_HID, seed=seed + 2, target_norm=t_norm), ref_model)

        w_wd = _train_m3_wd_collapse(ds, seed=seed)
        wd_collapsed = min(float(np.linalg.norm(w, "fro")) for w in w_wd) < 1e-4
        w_wd_core = np.zeros((D_HID, D_IN), dtype=np.float64) if wd_collapsed else ce.compile_etf_core(
            ce.grassmann_proj_mean(w_wd, r_list="energy95", r_out=R_CONCEPT, use_deflated_null=False, seed=seed, canonical_balance=False)["U0_hat"],
            d_out=D_HID, seed=seed + 3, target_norm=t_norm,
        )
        max_norm_rel_err = max(max_norm_rel_err, ne1, ne2, ne3, ne4)

        items_6a = [
            ("Oracle_ETF", w_or, u0, fr_or, ne_or),
            ("Window_ProjMean_ETF", w_pm_etf, pm_win["U0_hat"], _eval_fr_bnew(w_pm_etf, ds, seed=seed), ne1),
            ("Window_ProjMean_Proj", w_pm_proj, pm_win["U0_hat"], _eval_fr_bnew(w_pm_proj, ds, seed=seed), ne2),
            ("Window_SVD_NaiveAvg_Raw", w_svd_raw, None, _eval_fr_bnew(w_svd_raw, ds, seed=seed), ne3),
            ("Outside_Lazy_ETF", w_lz_etf, pm_lazy["U0_hat"], _eval_fr_bnew(w_lz_etf, ds, seed=seed), ne4),
            ("Outside_WDCollapse_ETF", w_wd_core, np.zeros((0, D_IN)), _eval_fr_bnew(w_wd_core, ds, seed=seed), 0.0),
        ]
        for reg_name, w_c, u_hat_c, fr_c, ne_c in items_6a:
            d_res = ci.compute_round_trip_defect(w_c, u0, fr_core=fr_c, fr_oracle=fr_or, U_hat=u_hat_c, n_z=N_Z, rank_tol=RANK_TOL, seed=seed)
            d_res["seed"] = int(seed)
            d_res["regime"] = reg_name
            d_res["norm_rel_err"] = float(ne_c)
            if reg_name == "Window_ProjMean_ETF":
                d_res["source_va_min"] = float(min(win_vas))
            if reg_name == "Outside_WDCollapse_ETF":
                d_res["wd_collapsed_flag"] = bool(wd_collapsed)
            recs_6a[reg_name].append(d_res)

        # --- (6b-i) Fixed d_cone = 0 subspace sweep ---
        u_perp = ci.sample_orthonormal_basis(R_CONCEPT, D_IN, seed=seed + 606, exclude_basis=u0)
        for deg in thetas_deg:
            th = math.radians(float(deg))
            u_rot = math.cos(th) * u0 + math.sin(th) * u_perp
            w_sub, ne_s = _match_w(ce.compile_etf_core(u_rot, d_out=D_HID, seed=seed + deg, target_norm=t_norm), ref_model)
            max_norm_rel_err = max(max_norm_rel_err, ne_s)
            fr_s = _eval_fr_bnew(w_sub, ds, seed=seed)
            d_s = ci.compute_round_trip_defect(w_sub, u0, fr_core=fr_s, fr_oracle=fr_or, U_hat=u_rot, n_z=N_Z, rank_tol=RANK_TOL, seed=seed)
            d_s["seed"] = int(seed)
            d_s["theta_deg"] = int(deg)
            d_s["norm_rel_err"] = float(ne_s)
            sub_sweep_recs.append(d_s)

        # --- (6b-ii) Fixed d_sub = 0 geometry sweep ---
        for label, mode, kw in cone_modes:
            core_b = ci.build_geometry_core(u0, mode=mode, d_hid=D_HID, ref_model=ref_model, seed=seed + 70, tol=1e-6, **kw)
            ne_b = float(core_b["norm_match"]["max_rel_err"])
            max_norm_rel_err = max(max_norm_rel_err, ne_b)
            fr_b = _eval_fr_bnew(core_b["W_core"], ds, seed=seed)
            d_b = ci.compute_round_trip_defect(core_b["W_core"], u0, fr_core=fr_b, fr_oracle=fr_or, U_hat=u0, n_z=N_Z, rank_tol=RANK_TOL, seed=seed)
            d_b["seed"] = int(seed)
            d_b["geometry"] = label
            d_b["norm_rel_err"] = float(ne_b)
            cone_sweep_recs.append(d_b)

        if (seed + 1) % 2 == 0 or seed == 0:
            wpm = recs_6a["Window_ProjMean_ETF"][-1]
            wsv = recs_6a["Window_SVD_NaiveAvg_Raw"][-1]
            wcl = recs_6a["Outside_WDCollapse_ETF"][-1]
            print(
                f"  [6a/6b] seed={seed} | WinETF ds={wpm['delta_sub']:.3f} dc={wpm['delta_cone']:.3f} df={wpm['delta_func']:.3f} "
                f"| SVD ds={wsv['delta_sub']:.3f} df={wsv['delta_func']:.3f} "
                f"| WD dc={wcl['delta_cone']:.3f} max_ne={max_norm_rel_err:.2e} ({time.time()-t0:.1f}s)"
            )

    # --- (6c) Z_17 overlapping vs disjoint Fourier basins (G9 >= 0.85 filtered!) ---
    id_perm = np.arange(17, dtype=np.int64)
    ov_embeds, ov_vas = [], []
    disj_embeds, disj_vas = [], []
    for seed in range(N_SEEDS):
        e_a, va_a = _train_z17_embed(id_perm, seed=seed, steps=6000)
        ov_embeds.append(e_a)
        ov_vas.append(va_a)
        rng_p = np.random.default_rng(seed + 9090)
        rand_perm = rng_p.permutation(17)
        e_b, va_b = _train_z17_embed(rand_perm, seed=seed + 1000, steps=6000)
        disj_embeds.append(e_b)
        disj_vas.append(va_b)

    ov_g9 = [i for i in range(N_SEEDS) if ov_vas[i] >= 0.85]
    disj_g9 = [i for i in range(N_SEEDS) if disj_vas[i] >= 0.85]
    ov_pairs_z, ov_pairs_raw = [], []
    disj_pairs_z, disj_pairs_raw = [], []
    for i in range(len(ov_g9)):
        idx_a = ov_g9[i]
        idx_b = ov_g9[(i + 1) % len(ov_g9)]
        if idx_a != idx_b:
            g_ov = ce.zero_diag_off_gram_overlap(ov_embeds[idx_a], ov_embeds[idx_b], n_perm=128, seed=idx_a)
            ov_pairs_z.append(float(g_ov["z_gram"]))
            ov_pairs_raw.append(float(g_ov["raw_overlap"]))
    for idx_a in ov_g9:
        if idx_a in disj_g9:
            g_dj = ce.zero_diag_off_gram_overlap(ov_embeds[idx_a], disj_embeds[idx_a], n_perm=128, seed=idx_a + 500)
            disj_pairs_z.append(float(g_dj["z_gram"]))
            disj_pairs_raw.append(float(g_dj["raw_overlap"]))
    auroc_6c = ce.exact_signed_auroc(ov_pairs_z, disj_pairs_z, expected_direction=+1)
    print(f"  [6c] Z17 G9 pass: ov={len(ov_g9)}/{N_SEEDS}, disj={len(disj_g9)}/{N_SEEDS} | z_ov={np.mean(ov_pairs_z):.2f} vs z_dj={np.mean(disj_pairs_z):.2f} AUROC={auroc_6c['auroc_signed']:.3f}")

    # Statistical tests & decoupled seed-stratified 10k-perm Spearman tests
    sum_6a = {
        r: _summarize(recs_6a[r], ["ov_u0", "delta_sub", "delta_cone", "mu_dead", "kappa2_sub", "delta_func", "delta_func_raw", "composite_c025", "fr_core"])
        for r in regimes_6a
    }
    def _a6(reg: str, k: str) -> np.ndarray:
        return np.array([r[k] for r in recs_6a[reg]], dtype=np.float64)

    tests_6a = {
        "WinETF_vs_SVD_d_sub": ci.paired_wilcoxon_two_sided(_a6("Window_ProjMean_ETF", "delta_sub"), _a6("Window_SVD_NaiveAvg_Raw", "delta_sub")),
        "WinETF_vs_SVD_d_func": ci.paired_wilcoxon_two_sided(_a6("Window_ProjMean_ETF", "delta_func"), _a6("Window_SVD_NaiveAvg_Raw", "delta_func")),
        "WinETF_vs_Lazy_d_sub": ci.paired_wilcoxon_two_sided(_a6("Window_ProjMean_ETF", "delta_sub"), _a6("Outside_Lazy_ETF", "delta_sub")),
        "WinETF_vs_Lazy_d_func": ci.paired_wilcoxon_two_sided(_a6("Window_ProjMean_ETF", "delta_func"), _a6("Outside_Lazy_ETF", "delta_func")),
        "WinETF_vs_WD_d_sub": ci.paired_wilcoxon_two_sided(_a6("Window_ProjMean_ETF", "delta_sub"), _a6("Outside_WDCollapse_ETF", "delta_sub")),
        "WinETF_vs_WD_d_cone": ci.paired_wilcoxon_two_sided(_a6("Window_ProjMean_ETF", "delta_cone"), _a6("Outside_WDCollapse_ETF", "delta_cone")),
        "WinETF_vs_WD_d_func": ci.paired_wilcoxon_two_sided(_a6("Window_ProjMean_ETF", "delta_func"), _a6("Outside_WDCollapse_ETF", "delta_func")),
    }

    # (6b-i) Fixed d_cone=0
    sp_sub = ci.seed_stratified_perm_spearman(
        [r["delta_sub"] for r in sub_sweep_recs],
        [r["delta_func"] for r in sub_sweep_recs],
        [r["seed"] for r in sub_sweep_recs],
        n_perm=N_PERM, seed=101,
    )
    # (6b-ii) Fixed d_sub=0
    sp_cone = ci.seed_stratified_perm_spearman(
        [r["delta_cone"] for r in cone_sweep_recs],
        [r["delta_func"] for r in cone_sweep_recs],
        [r["seed"] for r in cone_sweep_recs],
        n_perm=N_PERM, seed=202,
    )
    # (6b-iii) Joint composite d_sub + 0.25 * d_cone on end-to-end 6a AND on union of sweeps
    flat_6a = [r for reg in regimes_6a for r in recs_6a[reg]]
    sp_comp_6a = ci.seed_stratified_perm_spearman(
        [r["composite_c025"] for r in flat_6a],
        [r["delta_func"] for r in flat_6a],
        [r["seed"] for r in flat_6a],
        n_perm=N_PERM, seed=303,
    )
    union_6b = sub_sweep_recs + cone_sweep_recs
    sp_comp_union = ci.seed_stratified_perm_spearman(
        [r["composite_c025"] for r in union_6b],
        [r["delta_func"] for r in union_6b],
        [r["seed"] for r in union_6b],
        n_perm=N_PERM, seed=404,
    )

    cone_sum = {
        lbl: _summarize([r for r in cone_sweep_recs if r["geometry"] == lbl], ["mu_dead", "kappa2_sub", "cone_aperture", "delta_cone", "delta_func", "fr_core"])
        for lbl, _, _ in cone_modes
    }
    sub_sum = {
        f"deg{deg}": _summarize([r for r in sub_sweep_recs if r["theta_deg"] == deg], ["delta_sub", "delta_cone", "delta_func", "fr_core"])
        for deg in thetas_deg
    }

    # Exact P6 CORROBORATE / KILL checks against stage1_theory.md §7.2
    c_6a = (
        sum_6a["Window_ProjMean_ETF"]["delta_sub_mean"] <= 0.15
        and abs(sum_6a["Window_ProjMean_ETF"]["delta_cone_mean"]) <= 1e-4
        and sum_6a["Window_ProjMean_ETF"]["delta_func_mean"] <= 0.03
        and tests_6a["WinETF_vs_SVD_d_sub"]["p_two_sided"] < 0.005
        and tests_6a["WinETF_vs_SVD_d_func"]["p_two_sided"] < 0.005
        and tests_6a["WinETF_vs_Lazy_d_func"]["p_two_sided"] < 0.005
        and tests_6a["WinETF_vs_WD_d_func"]["p_two_sided"] < 0.005
    )
    c_6b = (
        sp_sub["spearman_rho"] >= 0.85 and sp_sub["p_two_sided"] < 0.001
        and sp_cone["spearman_rho"] >= 0.80 and sp_cone["p_two_sided"] < 0.005
        and sp_comp_6a["spearman_rho"] >= 0.85 and sp_comp_6a["p_two_sided"] < 0.001
    )
    c_6c = auroc_6c["auroc_signed"] >= 0.95 and auroc_6c["p_two_sided"] < 0.005
    kill_triggered = bool(
        (sum_6a["Window_ProjMean_ETF"]["delta_func_mean"] > 0.08)
        or (tests_6a["WinETF_vs_SVD_d_func"]["mean_diff"] >= 0 or tests_6a["WinETF_vs_SVD_d_func"]["p_two_sided"] >= 0.05)
        or (sp_sub["spearman_rho"] < 0.60 or sp_sub["p_two_sided"] >= 0.05)
        or (sp_cone["spearman_rho"] < 0.60 or sp_cone["p_two_sided"] >= 0.05)
    )
    if kill_triggered:
        verdict = "REFUTED"
    elif all((c_6a, c_6b, c_6c)):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    payload = {
        "experiment": "P6_Reversibility_And_Defect_Decomposition",
        "verdict": verdict,
        "kill_triggered": kill_triggered,
        "checks": {
            "c_6a_end_to_end": bool(c_6a),
            "c_6b_decoupled_spearman": bool(c_6b),
            "c_6c_z17_fourier_basins": bool(c_6c),
        },
        "meta": {
            "n_seeds": N_SEEDS,
            "n_perm": N_PERM,
            "n_z": N_Z,
            "rank_tol": RANK_TOL,
            "composite_weight_c": 0.25,
            "heavy_tail_skew_ratio": HEAVY_TAIL_SKEW,
            "half_cone_spread": HALF_CONE_SPREAD,
            "max_norm_rel_err": float(max_norm_rel_err),
            "device": str(DEVICE),
            "elapsed_sec": float(time.time() - t0),
            "small_matrix_rmt_loaded": "small_matrix_rmt" in sys.modules,
        },
        "jb_logs": jb_logs,
        "part_6a_regimes": {"records": recs_6a, "summaries": sum_6a, "tests_two_sided": tests_6a},
        "part_6b_decoupled": {
            "sub_sweep_records": sub_sweep_recs,
            "sub_sweep_summary": sub_sum,
            "cone_sweep_records": cone_sweep_recs,
            "cone_sweep_summary": cone_sum,
            "spearman_sub_fixed_dcone0": sp_sub,
            "spearman_cone_fixed_dsub0": sp_cone,
            "spearman_composite_c025_6a": sp_comp_6a,
            "spearman_composite_c025_union": sp_comp_union,
        },
        "part_6c_z17_basins": {
            "ov_va_accs": ov_vas,
            "disj_va_accs": disj_vas,
            "ov_g9_pass_indices": ov_g9,
            "disj_g9_pass_indices": disj_g9,
            "ov_pairs_z_gram": ov_pairs_z,
            "disj_pairs_z_gram": disj_pairs_z,
            "ov_pairs_raw": ov_pairs_raw,
            "disj_pairs_raw": disj_pairs_raw,
            "auroc_signed_dir_pos": auroc_6c,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = ci.assert_finite_json(payload)
    OUT_PATH.write_text(json.dumps(safe, indent=2, allow_nan=False), encoding="utf-8")
    digest = ci.sha256_file(OUT_PATH)
    print(f"[P6] Verdict={verdict} | max_norm_err={max_norm_rel_err:.2e} | checks={payload['checks']} | elapsed={time.time()-t0:.1f}s | sha256={digest}")


if __name__ == "__main__":
    main()
