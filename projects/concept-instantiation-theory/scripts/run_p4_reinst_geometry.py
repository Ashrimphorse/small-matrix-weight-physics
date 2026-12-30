# Archival provenance script: exact Stage 2 experiment script referencing original sprint module names
# (ci_operators / concept_extraction; packaged standalone as concept_instantiation v0.1.0 in ../src/).
"""Stage 2 Experiment P4: Re-Instantiability Geometry & Tiny-Matrix Synergy vs Conflict.

Implements pre-registered P4 from stage1_theory.md §7.2 and stage1_critique.md §4:
  - (4a) Norm-matched geometry cores (full_tensor_norm_match < 1e-6 strictly verified!):
         ETF, Proj_Iso, Proj_Aniso, ZeroPad_RankR ([U_0; 0], r nonzero rows),
         SVD_NaiveAvg_Raw (ce.svd_naive_avg_raw, d_hid nonzero rows),
         HeavyTail, HalfCone, Scratch on isotropic unseen B_new (d=32, r=4, N=10 seeds).
         Logs FR_Bnew, FT_Bnew, steps75, k2, aper, mu_dead, delta_cone, max_norm_rel_err.
  - (4b) Tiny-matrix Synergy vs Conflict (d=16, r=4 AND d=32, r=4, N=10 seeds):
         Within-concept K=1..4 (shared U_0, orthogonal task nuisances) vs
         Cross-concept K in {1, 2, 3, 4, 6, 8} (orthogonal r=4 concepts in d_in=32),
         logging mean, std, and worst-case min_acc across all K concepts!

Domain scope: 100% domain-neutral mathematical deep learning physics.
"""

from __future__ import annotations

import copy
import json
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
OUT_PATH = RESULTS_DIR / "p4_reinst_geometry.json"

N_SEEDS = 10
D_IN = 32
R_CONCEPT = 4
D_HID_4A = 32
N_TR = 4000
N_FEW = 500
N_VA = 2000

GEOM_ARMS = (
    "ETF",
    "Proj_Iso",
    "Proj_Aniso",
    "ZeroPad_RankR",
    "SVD_NaiveAvg_Raw",
    "HeavyTail",
    "HalfCone",
    "Scratch",
)
CROSS_KS = (1, 2, 3, 4, 6, 8)
WITHIN_KS = (1, 2, 3, 4)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _adamw(params, lr: float, wd: float) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=(DEVICE.type == "cuda"))


def _eval_core_bnew(
    model_init: nn.Module,
    ds: Dict[str, Any],
    seed: int,
    fr_steps: int = 400,
    ft_steps_max: int = 400,
    ft_snap: int = 120,
    lr_fr: float = 1e-2,
    lr_ft: float = 3e-3,
    wd: float = 1e-2,
    batch_size: int = 256,
) -> Dict[str, Any]:
    x_tr = torch.tensor(ds["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    y_tr = torch.tensor(ds["splits"]["tr"]["b_new"][:, None], dtype=torch.float32, device=DEVICE)
    x_va = torch.tensor(ds["splits"]["va"]["X"], dtype=torch.float32, device=DEVICE)
    y_va = torch.tensor(ds["splits"]["va"]["b_new"][:, None], dtype=torch.float32, device=DEVICE)

    # 1. Frozen Layer-1 evaluation (Layers 2..end trainable on X_tr B_new — clean geometry ceiling)
    m_fr = copy.deepcopy(model_init).to(DEVICE)
    for name, p in m_fr.named_parameters():
        p.requires_grad = (name != "linears.0.weight")
    opt_fr = _adamw([p for p in m_fr.parameters() if p.requires_grad], lr=lr_fr, wd=wd)
    rng_f = np.random.default_rng(seed + 111)
    n_tr = x_tr.shape[0]
    idx_f = torch.tensor(rng_f.integers(0, n_tr, size=(fr_steps, batch_size)), dtype=torch.long, device=DEVICE)
    m_fr.train()
    for st in range(fr_steps):
        idx = idx_f[st]
        opt_fr.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(m_fr(x_tr[idx]), y_tr[idx])
        loss.backward()
        opt_fr.step()
    m_fr.eval()
    with torch.no_grad():
        fr_acc = float(((m_fr(x_va) > 0.0) == (y_va > 0.5)).float().mean().item())

    # 2. Full Fine-Tuning evaluation (all layers trainable) logging fixed-budget FT_Bnew and steps75
    m_ft = copy.deepcopy(model_init).to(DEVICE)
    for p in m_ft.parameters():
        p.requires_grad = True
    opt_ft = _adamw(m_ft.parameters(), lr=lr_ft, wd=wd)
    rng_t = np.random.default_rng(seed + 222)
    idx_t = torch.tensor(rng_t.integers(0, n_tr, size=(ft_steps_max, batch_size)), dtype=torch.long, device=DEVICE)
    steps75 = ft_steps_max + 1
    ft_snap_acc = 0.0
    ft_end_acc = 0.0
    for st in range(1, ft_steps_max + 1):
        m_ft.train()
        idx = idx_t[st - 1]
        opt_ft.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(m_ft(x_tr[idx]), y_tr[idx])
        loss.backward()
        opt_ft.step()
        if st % 5 == 0 or st == ft_snap or st == ft_steps_max:
            m_ft.eval()
            with torch.no_grad():
                acc = float(((m_ft(x_va) > 0.0) == (y_va > 0.5)).float().mean().item())
            if steps75 > ft_steps_max and acc >= 0.75:
                steps75 = st
            if st == ft_snap:
                ft_snap_acc = acc
            if st == ft_steps_max:
                ft_end_acc = acc

    # 3. Vanilla-SGD fine-tuning steps75 (captures un-preconditioned Omega(c^2) conditioning per Thm 3a Proof A.5)
    m_sgd = copy.deepcopy(model_init).to(DEVICE)
    for p in m_sgd.parameters():
        p.requires_grad = True
    opt_sgd = torch.optim.SGD(m_sgd.parameters(), lr=0.05, momentum=0.0, weight_decay=wd)
    steps75_sgd = ft_steps_max + 1
    for st in range(1, ft_steps_max + 1):
        m_sgd.train()
        idx = idx_t[st - 1]
        opt_sgd.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(m_sgd(x_tr[idx]), y_tr[idx])
        loss.backward()
        opt_sgd.step()
        if st % 5 == 0 or st == ft_steps_max:
            m_sgd.eval()
            with torch.no_grad():
                acc = float(((m_sgd(x_va) > 0.0) == (y_va > 0.5)).float().mean().item())
            if steps75_sgd > ft_steps_max and acc >= 0.75:
                steps75_sgd = st
                break
    return {
        "FR_Bnew": fr_acc,
        "FT_Bnew": ft_snap_acc,
        "FT_end": ft_end_acc,
        "steps75": int(steps75),
        "steps75_sgd": int(steps75_sgd),
    }


def _train_source_w1(ds: Dict[str, Any], seed: int) -> Tuple[np.ndarray, float]:
    _set_seed(seed + 7000)
    m = ce.SmallMLP(dims=[D_IN, D_HID_4A, D_HID_4A, 1], activation="relu", bias=False).to(DEVICE)
    xt = torch.tensor(ds["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ds["splits"]["tr"]["b_src"][:, None], dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(ds["splits"]["va"]["X"], dtype=torch.float32, device=DEVICE)
    yv = torch.tensor(ds["splits"]["va"]["b_src"][:, None], dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=2e-2)
    rng = np.random.default_rng(seed + 7001)
    for _ in range(1000):
        idx = rng.integers(0, xt.shape[0], size=256)
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(m(xt[idx]), yt[idx])
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        va = float(((m(xv) > 0.0) == (yv > 0.5)).float().mean().item())
    w1 = m.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    return w1, va


class MultiHeadTrunk(nn.Module):
    def __init__(self, d_in: int, d_hid: int, k_tasks: int, head_hid: int = 32):
        super().__init__()
        self.w1 = nn.Linear(d_in, d_hid, bias=False)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_hid, head_hid, bias=False),
                nn.ReLU(),
                nn.Linear(head_hid, 1, bias=False),
            )
            for _ in range(k_tasks)
        ])

    def forward_all(self, x: torch.Tensor) -> List[torch.Tensor]:
        h = F.relu(self.w1(x))
        return [hd(h) for hd in self.heads]


def _run_within_synergy(d_hid: int, k_tasks: int, ds: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Within-concept K=1..4 tasks sharing U_0 with orthogonal active nuisances."""
    u0 = ds["U0"]
    n_tr = ds["splits"]["tr"]["X"].shape[0]
    n_few = ds["splits"]["few"]["X"].shape[0]
    n_va = ds["splits"]["va"]["X"].shape[0]
    x_tr_np = ds["splits"]["tr"]["X"]
    x_few_np = ds["splits"]["few"]["X"]
    x_va_np = ds["splits"]["va"]["X"]

    # Mutually orthogonal r_nuis=2 nuisance bases strictly inside S_0^perp (d_in - r = 28 >= 4*2)
    ex = u0.copy()
    v_nuis_list = []
    rng_t = np.random.default_rng(seed + 4100 + k_tasks)
    ys_tr = []
    for k in range(k_tasks):
        vk = ci.sample_orthonormal_basis(2, D_IN, seed=seed + 4200 + 31 * k, exclude_basis=ex)
        ex = np.vstack([ex, vk])
        v_nuis_list.append(vk)
        z = x_tr_np @ u0.T
        n_c = x_tr_np @ vk.T
        # Random orthogonal quadratic signal on U_0 + strong task-specific nuisance distraction
        a_mat = rng_t.standard_normal((R_CONCEPT, R_CONCEPT))
        a_mat = 0.5 * (a_mat + a_mat.T)
        np.fill_diagonal(a_mat, 0.0)
        sig = np.sum((z @ a_mat) * z, axis=1)
        sig = sig / max(float(np.std(sig)), 1e-6)
        nuis = n_c[:, 0] * n_c[:, 1]
        nuis = nuis / max(float(np.std(nuis)), 1e-6)
        y_k = (sig + 1.2 * nuis > 0.0).astype(np.float64)
        ys_tr.append(y_k)

    _set_seed(seed + 4300 + k_tasks + 100 * d_hid)
    model = MultiHeadTrunk(D_IN, d_hid, k_tasks, head_hid=32).to(DEVICE)
    xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
    yt_list = [torch.tensor(yk[:, None], dtype=torch.float32, device=DEVICE) for yk in ys_tr]
    opt = _adamw(model.parameters(), lr=3e-3, wd=2e-2)
    rng_b = np.random.default_rng(seed + 4400 + k_tasks)
    idx_all = torch.tensor(rng_b.integers(0, n_tr, size=(1000, 256)), dtype=torch.long, device=DEVICE)
    for st in range(1000):
        idx = idx_all[st]
        opt.zero_grad(set_to_none=True)
        outs = model.forward_all(xt[idx])
        loss = sum(F.binary_cross_entropy_with_logits(o, yk[idx]) for o, yk in zip(outs, yt_list)) / float(k_tasks)
        loss.backward()
        opt.step()

    w1 = model.w1.weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    ov = ci.subspace_overlap_u0(w1, u0, r=R_CONCEPT)
    # Frozen unseen B_new transfer strictly trained on X_few, evaluated on X_va
    hf = torch.tensor(np.maximum(x_few_np @ w1.T, 0.0), dtype=torch.float32, device=DEVICE)
    hv = torch.tensor(np.maximum(x_va_np @ w1.T, 0.0), dtype=torch.float32, device=DEVICE)
    mu = hf.mean(dim=0, keepdim=True)
    sd = hf.std(dim=0, keepdim=True).clamp(min=1e-6)
    hf = (hf - mu) / sd
    hv = (hv - mu) / sd
    yf = torch.tensor(ds["splits"]["few"]["b_new"][:, None], dtype=torch.float32, device=DEVICE)
    _set_seed(seed + 4500)
    hd = ce.SmallMLP(dims=[d_hid, 32, 1], activation="relu", bias=True).to(DEVICE)
    oh = torch.optim.AdamW(hd.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(350):
        oh.zero_grad()
        F.binary_cross_entropy_with_logits(hd(hf), yf).backward()
        oh.step()
    hd.eval()
    with torch.no_grad():
        fr = float(((hd(hv).squeeze(-1) > 0.0).cpu().numpy() == (ds["splits"]["va"]["b_new"] > 0.5)).mean())
    return {
        "seed": int(seed),
        "d_hid": int(d_hid),
        "K": int(k_tasks),
        "ov_U0": float(ov),
        "FR_Bnew": float(fr),
    }


def _run_cross_conflict(d_hid: int, k_concepts: int, seed: int) -> Dict[str, Any]:
    """Cross-concept K orthogonal r=4 concepts in d_in=32 (Zone A -> B -> C)."""
    x_tr_np, _, x_va_np = ci.make_disjoint_splits(N_TR, 1, N_VA, D_IN, seed=seed + 5000)
    # Construct 8 mutually orthogonal r=4 subspaces via one Haar O(32) draw
    rng_u = np.random.default_rng(seed + 5100)
    q_all, _ = np.linalg.qr(rng_u.standard_normal((D_IN, D_IN)))
    u_blocks = [q_all[:, a * R_CONCEPT : (a + 1) * R_CONCEPT].T.copy() for a in range(8)]
    ys_tr = []
    ys_va = []
    for a in range(k_concepts):
        zt = x_tr_np @ u_blocks[a].T
        zv = x_va_np @ u_blocks[a].T
        ys_tr.append(((zt[:, 0] * zt[:, 1] + zt[:, 2] * zt[:, 3]) > 0.0).astype(np.float64))
        ys_va.append(((zv[:, 0] * zv[:, 1] + zv[:, 2] * zv[:, 3]) > 0.0).astype(np.float64))

    _set_seed(seed + 5200 + k_concepts + 100 * d_hid)
    model = MultiHeadTrunk(D_IN, d_hid, k_concepts, head_hid=32).to(DEVICE)
    xt = torch.tensor(x_tr_np, dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(x_va_np, dtype=torch.float32, device=DEVICE)
    yt_list = [torch.tensor(y[:, None], dtype=torch.float32, device=DEVICE) for y in ys_tr]

    opt = _adamw(model.parameters(), lr=3e-3, wd=1e-2)
    rng_b = np.random.default_rng(seed + 5300 + k_concepts)
    idx_all = torch.tensor(rng_b.integers(0, N_TR, size=(1500, 256)), dtype=torch.long, device=DEVICE)
    for st in range(1500):
        idx = idx_all[st]
        opt.zero_grad(set_to_none=True)
        outs = model.forward_all(xt[idx])
        loss = sum(F.binary_cross_entropy_with_logits(o, yk[idx]) for o, yk in zip(outs, yt_list)) / float(k_concepts)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        outs_va = model.forward_all(xv)
        accs = [
            float(((o.squeeze(-1) > 0.0).cpu().numpy() == (yv > 0.5)).mean())
            for o, yv in zip(outs_va, ys_va)
        ]
    w1 = model.w1.weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    rho_lin = float(k_concepts * R_CONCEPT) / float(d_hid)
    rho_relu = 2.0 * rho_lin
    zone = "A_ZeroConflict" if rho_relu <= 1.0 + 1e-9 else ("B_ReLU_2r_Wall" if rho_lin <= 1.0 + 1e-9 else "C_Welch_Superposition")
    return {
        "seed": int(seed),
        "d_hid": int(d_hid),
        "K": int(k_concepts),
        "rho_lin": rho_lin,
        "rho_ReLU": rho_relu,
        "zone": zone,
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "min_acc": float(np.min(accs)),
        "max_acc": float(np.max(accs)),
        "per_concept_accs": accs,
        "kappa2_W1": float(ce.spectral_kappa2(w1)),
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
    print(f"[P4] Running on {DEVICE}, N_SEEDS={N_SEEDS}")
    assert "small_matrix_rmt" not in sys.modules

    records_4a: Dict[str, List[Dict[str, Any]]] = {a: [] for a in GEOM_ARMS}
    jb_logs: List[Dict[str, float]] = []
    source_va_logs: List[float] = []
    max_norm_rel_err = 0.0

    for seed in range(N_SEEDS):
        ds = ci.generate_primitive1_dataset(
            n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
            regime="R0_Clean", seed=seed, verify_jb=True, jb_max=0.55,
        )
        jb_logs.append({"seed": int(seed), "jb_tr": float(ds["jb_bnew_given_bsrc_tr"]), "jb_va": float(ds["jb_bnew_given_bsrc_va"])})

        # Reference model & real trained source model for Proj_Iso (G9 check)
        _set_seed(seed + 100)
        ref_model = ce.SmallMLP(dims=[D_IN, D_HID_4A, D_HID_4A, 1], activation="relu", bias=False).to(DEVICE)
        w1_src, src_va = _train_source_w1(ds, seed=seed)
        source_va_logs.append(src_va)

        for arm in GEOM_ARMS:
            kw: Dict[str, Any] = dict(d_hid=D_HID_4A, ref_model=ref_model, seed=seed + 10, tol=1e-6)
            if arm == "Proj_Iso":
                kw["W_ref"] = w1_src
            elif arm == "Proj_Aniso":
                kw["aniso_ratio"] = 4.0
            elif arm == "HeavyTail":
                kw["skew_ratio"] = 20.0
            core_res = ci.build_geometry_core(ds["U0"], mode=arm, **kw)
            nerr = float(core_res["norm_match"]["max_rel_err"])
            if nerr > max_norm_rel_err:
                max_norm_rel_err = nerr
            assert nerr < 1e-6, f"full_tensor_norm_match violation: {nerr}"

            cone = ci.compute_cone_metrics(core_res["W_core"], ds["U0"], n_z=4096, rank_tol=1e-7, seed=seed)
            ev = _eval_core_bnew(core_res["model"], ds, seed=seed)
            records_4a[arm].append({
                "seed": int(seed),
                "FR_Bnew": ev["FR_Bnew"],
                "FT_Bnew": ev["FT_Bnew"],
                "FT_end": ev["FT_end"],
                "steps75": ev["steps75"],
                "steps75_sgd": ev["steps75_sgd"],
                "k2": float(cone["kappa2_sub"]),
                "aper": float(cone["cone_aperture"]),
                "mu_dead": float(cone["mu_dead"]),
                "delta_cone": float(cone["delta_cone"]),
                "n_nonzero_rows": int(core_res["n_nonzero_rows"]),
                "norm_rel_err": nerr,
            })

        if (seed + 1) % 2 == 0 or seed == 0:
            etf_r = records_4a["ETF"][-1]
            zp_r = records_4a["ZeroPad_RankR"][-1]
            ht_r = records_4a["HeavyTail"][-1]
            print(
                f"  [4a] seed={seed} src_va={src_va:.3f} | ETF FR={etf_r['FR_Bnew']:.3f} st75={etf_r['steps75']} "
                f"| ZP FR={zp_r['FR_Bnew']:.3f} st75={zp_r['steps75']} md={zp_r['mu_dead']:.3f} "
                f"| HT FR={ht_r['FR_Bnew']:.3f} st75={ht_r['steps75']} ({time.time()-t0:.1f}s)"
            )

    # (4b) Tiny-Matrix Synergy vs Conflict (d_hid=16 and d_hid=32)
    within_recs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    cross_recs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for d_hid in (16, 32):
        dk = f"d{d_hid}"
        within_recs[dk] = {f"K{k}": [] for k in WITHIN_KS}
        cross_recs[dk] = {f"K{k}": [] for k in CROSS_KS}
        for seed in range(N_SEEDS):
            ds = ci.generate_primitive1_dataset(
                n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
                regime="R0_Clean", seed=seed + 300, verify_jb=True, jb_max=0.55,
            )
            for k in WITHIN_KS:
                within_recs[dk][f"K{k}"].append(_run_within_synergy(d_hid, k, ds, seed))
            for k in CROSS_KS:
                cross_recs[dk][f"K{k}"].append(_run_cross_conflict(d_hid, k, seed))
        print(f"  [4b] finished d_hid={d_hid} ({time.time()-t0:.1f}s)")

    # Summaries & strict two-sided statistical tests
    summaries_4a = {
        a: _summarize(records_4a[a], ["FR_Bnew", "FT_Bnew", "FT_end", "steps75", "steps75_sgd", "k2", "aper", "mu_dead", "delta_cone"])
        for a in GEOM_ARMS
    }
    def _a4(arm: str, k: str) -> np.ndarray:
        return np.array([r[k] for r in records_4a[arm]], dtype=np.float64)

    tests_4a: Dict[str, Any] = {}
    for b_arm in ("Proj_Iso", "Proj_Aniso", "ZeroPad_RankR", "SVD_NaiveAvg_Raw", "HeavyTail", "HalfCone", "Scratch"):
        tests_4a[f"ETF_vs_{b_arm}_FR"] = ci.paired_wilcoxon_two_sided(_a4("ETF", "FR_Bnew"), _a4(b_arm, "FR_Bnew"))
        tests_4a[f"ETF_vs_{b_arm}_FT"] = ci.paired_wilcoxon_two_sided(_a4("ETF", "FT_Bnew"), _a4(b_arm, "FT_Bnew"))
        tests_4a[f"ETF_vs_{b_arm}_steps75"] = ci.paired_wilcoxon_two_sided(_a4("ETF", "steps75"), _a4(b_arm, "steps75"))
        tests_4a[f"ETF_vs_{b_arm}_steps75_sgd"] = ci.paired_wilcoxon_two_sided(_a4("ETF", "steps75_sgd"), _a4(b_arm, "steps75_sgd"))
        tests_4a[f"speedup_{b_arm}_over_ETF"] = float(np.mean(_a4(b_arm, "steps75")) / max(np.mean(_a4("ETF", "steps75")), 1e-12))
        tests_4a[f"speedup_sgd_{b_arm}_over_ETF"] = float(np.mean(_a4(b_arm, "steps75_sgd")) / max(np.mean(_a4("ETF", "steps75_sgd")), 1e-12))

    within_sum = {
        dk: {kk: _summarize(recs, ["ov_U0", "FR_Bnew"]) for kk, recs in d_dict.items()}
        for dk, d_dict in within_recs.items()
    }
    cross_sum = {
        dk: {kk: _summarize(recs, ["mean_acc", "std_acc", "min_acc", "max_acc", "kappa2_W1"]) for kk, recs in d_dict.items()}
        for dk, d_dict in cross_recs.items()
    }
    tests_4b = {
        "d16_within_K4_vs_K1_ov": ci.paired_wilcoxon_two_sided(
            [r["ov_U0"] for r in within_recs["d16"]["K4"]], [r["ov_U0"] for r in within_recs["d16"]["K1"]]
        ),
        "d16_within_K4_vs_K1_FR": ci.paired_wilcoxon_two_sided(
            [r["FR_Bnew"] for r in within_recs["d16"]["K4"]], [r["FR_Bnew"] for r in within_recs["d16"]["K1"]]
        ),
        "d32_within_K4_vs_K1_ov": ci.paired_wilcoxon_two_sided(
            [r["ov_U0"] for r in within_recs["d32"]["K4"]], [r["ov_U0"] for r in within_recs["d32"]["K1"]]
        ),
        "d16_cross_K1_vs_K2_mean": ci.paired_wilcoxon_two_sided(
            [r["mean_acc"] for r in cross_recs["d16"]["K1"]], [r["mean_acc"] for r in cross_recs["d16"]["K2"]]
        ),
        "d16_cross_K2_vs_K3_min": ci.paired_wilcoxon_two_sided(
            [r["min_acc"] for r in cross_recs["d16"]["K2"]], [r["min_acc"] for r in cross_recs["d16"]["K3"]]
        ),
        "d16_cross_K2_vs_K8_min": ci.paired_wilcoxon_two_sided(
            [r["min_acc"] for r in cross_recs["d16"]["K2"]], [r["min_acc"] for r in cross_recs["d16"]["K8"]]
        ),
        "d32_cross_K4_vs_K6_min": ci.paired_wilcoxon_two_sided(
            [r["min_acc"] for r in cross_recs["d32"]["K4"]], [r["min_acc"] for r in cross_recs["d32"]["K6"]]
        ),
    }

    # Exact P4 CORROBORATE / KILL checks against stage1_theory.md §7.2
    c_4a_inv = (
        abs(summaries_4a["ETF"]["k2_mean"] - 1.0) <= 1e-4
        and abs(summaries_4a["ETF"]["aper_mean"] - 0.125) <= 1e-3
        and summaries_4a["ETF"]["mu_dead_mean"] == 0.0
    )
    c_4a_beats = all(
        tests_4a[f"ETF_vs_{b}_FR"]["mean_diff"] >= 0.04
        and tests_4a[f"ETF_vs_{b}_FR"]["p_two_sided"] < 0.005
        and tests_4a[f"ETF_vs_{b}_FT"]["mean_diff"] > 0.0
        and tests_4a[f"ETF_vs_{b}_FT"]["p_two_sided"] < 0.005
        for b in ("ZeroPad_RankR", "HeavyTail", "HalfCone", "Scratch")
    )
    c_4a_speed = (
        tests_4a["speedup_ZeroPad_RankR_over_ETF"] >= 1.8
        and tests_4a["speedup_HeavyTail_over_ETF"] >= 1.8
        and tests_4a["ETF_vs_Proj_Aniso_steps75"]["mean_diff"] < 0.0
        and tests_4a["ETF_vs_Proj_Aniso_steps75"]["p_two_sided"] < 0.02
    )
    c_4b_syn = (
        tests_4b["d16_within_K4_vs_K1_ov"]["mean_diff"] > 0.0
        and tests_4b["d16_within_K4_vs_K1_ov"]["p_two_sided"] < 0.005
        and tests_4b["d16_within_K4_vs_K1_FR"]["mean_diff"] > 0.0
        and tests_4b["d16_within_K4_vs_K1_FR"]["p_two_sided"] < 0.005
    )
    c_4b_conf = (
        abs(cross_sum["d16"]["K2"]["mean_acc_mean"] - cross_sum["d16"]["K1"]["mean_acc_mean"]) <= 0.02
        and tests_4b["d16_cross_K2_vs_K3_min"]["mean_diff"] >= 0.08
        and tests_4b["d16_cross_K2_vs_K3_min"]["p_two_sided"] < 0.005
        and cross_sum["d16"]["K8"]["min_acc_mean"] <= 0.55
    )
    kill_triggered = bool(
        (tests_4a["ETF_vs_ZeroPad_RankR_FR"]["mean_diff"] <= 0 or tests_4a["ETF_vs_ZeroPad_RankR_FR"]["p_two_sided"] >= 0.05)
        or (tests_4a["ETF_vs_HeavyTail_FR"]["mean_diff"] <= 0 or tests_4a["ETF_vs_HeavyTail_FR"]["p_two_sided"] >= 0.05)
        or (tests_4a["ETF_vs_ZeroPad_RankR_steps75"]["mean_diff"] >= 0 or tests_4a["ETF_vs_ZeroPad_RankR_steps75"]["p_two_sided"] >= 0.05)
        or (tests_4a["ETF_vs_HeavyTail_steps75"]["mean_diff"] >= 0 or tests_4a["ETF_vs_HeavyTail_steps75"]["p_two_sided"] >= 0.05)
        or (cross_sum["d16"]["K1"]["mean_acc_mean"] - cross_sum["d16"]["K2"]["mean_acc_mean"] > 0.08)
        or (cross_sum["d16"]["K8"]["min_acc_mean"] > 0.65)
    )
    if kill_triggered:
        verdict = "REFUTED"
    elif all((c_4a_inv, c_4a_beats, c_4a_speed, c_4b_syn, c_4b_conf)):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    payload = {
        "experiment": "P4_ReInstantiability_Geometry_And_Synergy_Conflict",
        "verdict": verdict,
        "kill_triggered": kill_triggered,
        "checks": {
            "c_4a_etf_invariants": bool(c_4a_inv),
            "c_4a_etf_beats_pathologies": bool(c_4a_beats),
            "c_4a_etf_ft_speed": bool(c_4a_speed),
            "c_4b_within_synergy": bool(c_4b_syn),
            "c_4b_cross_conflict": bool(c_4b_conf),
        },
        "meta": {
            "n_seeds": N_SEEDS,
            "device": str(DEVICE),
            "elapsed_sec": float(time.time() - t0),
            "max_norm_rel_err": float(max_norm_rel_err),
            "source_va_mean": float(np.mean(source_va_logs)),
            "source_va_min": float(np.min(source_va_logs)),
            "small_matrix_rmt_loaded": "small_matrix_rmt" in sys.modules,
            "naming_disambiguation": "ZeroPad_RankR ([U_0; 0], 4 nonzero rows) strictly separated from SVD_NaiveAvg_Raw (ce.svd_naive_avg_raw, 32 nonzero rows).",
        },
        "jb_logs": jb_logs,
        "part_4a_geometry": {"records": records_4a, "summaries": summaries_4a, "tests_two_sided": tests_4a},
        "part_4b_synergy_conflict": {
            "within_records": within_recs,
            "within_summaries": within_sum,
            "cross_records": cross_recs,
            "cross_summaries": cross_sum,
            "tests_two_sided": tests_4b,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = ci.assert_finite_json(payload)
    OUT_PATH.write_text(json.dumps(safe, indent=2, allow_nan=False), encoding="utf-8")
    digest = ci.sha256_file(OUT_PATH)
    print(f"[P4] Verdict={verdict} | max_norm_err={max_norm_rel_err:.2e} | checks={payload['checks']} | elapsed={time.time()-t0:.1f}s | sha256={digest}")


if __name__ == "__main__":
    main()
