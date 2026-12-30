# Archival provenance script: exact Stage 2 experiment script referencing original sprint module names
# (ci_operators / concept_extraction; packaged standalone as concept_instantiation v0.1.0 in ../src/).
"""Stage 2 Experiment P1: Effective Instantiation Window & Anti-Shortcut Gate.

Implements pre-registered P1 from stage1_theory.md §7.2 and stage1_critique.md §4:
  - (1a) 5L ReLU MLP & Pre-RMSNorm ResMLP (d_hid=32, N=10 seeds):
         Effective_Window (wd in [1e-2, 5e-2]), 99.5%-Shortcut Starvation,
         Over-WD Collapse (AdamW wd=15; CoupledL2 0.25 strictly on bias-free MLP),
         Leap-4 Stall; PLUS width-matched Lazy-NTK pair (2L ReLU MLP, d_hid=256,
         G5-disclosed): Lazy_SGD (lr0 / alpha^2, alpha=50, vanilla SGD) vs Rich_d256_Window.
  - (1b) Two-Checkpoint Anti-Shortcut Gate via ce.grassmann_spec_gram /
         ce.grassmann_proj_mean with exact_signed_auroc (expected_direction=+1).
  - (1c) Primitive II Z_17 2L Transformer: f in {0.45, 0.60, 0.75, 0.80} x wd in {0, 1},
         logging va_acc, ||E||_F, and ce.zero_diag_off_gram_overlap.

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
OUT_PATH = RESULTS_DIR / "p1_window.json"

N_SEEDS = 10
D_IN = 32
R_CONCEPT = 4
D_HID_MAIN = 32
D_HID_WIDE = 256
N_TR = 4000
N_FEW = 500
N_VA = 2000


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_layer1_weight(model: nn.Module) -> np.ndarray:
    if isinstance(model, ce.SmallResMLP):
        return model.in_proj.weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    if isinstance(model, ce.SmallMLP):
        return model.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    raise TypeError(f"Unsupported model type {type(model)}")


def _energy_frac(w: np.ndarray, basis: np.ndarray) -> float:
    denom = float(np.sum(w * w))
    if denom <= 1e-30:
        return 0.0
    proj = w @ basis.T
    return float(np.sum(proj * proj) / denom)


def _adamw(params, lr: float, wd: float, betas=(0.9, 0.999)) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas, fused=(DEVICE.type == "cuda"))


def _eval_frozen_bnew(
    w1_np: np.ndarray,
    ds: Dict[str, Any],
    seed: int,
    steps: int = 350,
    lr: float = 1e-2,
) -> float:
    """Matched frozen Layer-1 ReLU trunk + 2L ReLU readout trained strictly on X_few."""
    if float(np.linalg.norm(w1_np, "fro")) < 1e-8:
        return 0.5
    d_hid = w1_np.shape[0]
    w1_t = torch.tensor(w1_np, dtype=torch.float32, device=DEVICE)
    x_few = torch.tensor(ds["splits"]["few"]["X"], dtype=torch.float32, device=DEVICE)
    y_few = torch.tensor(ds["splits"]["few"]["b_new"][:, None], dtype=torch.float32, device=DEVICE)
    x_va = torch.tensor(ds["splits"]["va"]["X"], dtype=torch.float32, device=DEVICE)
    y_va = ds["splits"]["va"]["b_new"]

    with torch.no_grad():
        h_few = F.relu(x_few @ w1_t.T)
        h_va = F.relu(x_va @ w1_t.T)
        mu = h_few.mean(dim=0, keepdim=True)
        sd = h_few.std(dim=0, keepdim=True).clamp(min=1e-6)
        h_few = (h_few - mu) / sd
        h_va = (h_va - mu) / sd

    _set_seed(seed + 9001)
    head = ce.SmallMLP(dims=[d_hid, 32, 1], activation="relu", bias=True).to(DEVICE)
    opt = _adamw(head.parameters(), lr=lr, wd=1e-2)
    head.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(h_few), y_few)
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        pred = (head(h_va).squeeze(-1) > 0.0).cpu().numpy().astype(np.float64)
    return float(np.mean(pred == y_va))


def _make_model(arch: str, d_hid: int, seed: int) -> nn.Module:
    _set_seed(seed)
    if arch == "5L_ReLU_MLP":
        return ce.SmallMLP(dims=[D_IN, d_hid, d_hid, d_hid, d_hid, 1], activation="relu", bias=False).to(DEVICE)
    if arch == "PreRMSNorm_ResMLP":
        return ce.SmallResMLP(
            d_in=D_IN, d_model=d_hid, d_out=1, n_blocks=3, d_hidden=d_hid,
            activation="relu", bias=False, norm_affine=False, use_final_norm=False,
        ).to(DEVICE)
    if arch == "2L_ReLU_MLP_d256":
        return ce.SmallMLP(dims=[D_IN, d_hid, 1], activation="relu", bias=False).to(DEVICE)
    raise ValueError(f"Unknown arch {arch!r}")


def _train_p1_run(
    arch: str,
    d_hid: int,
    ds: Dict[str, Any],
    target_key: str,
    seed: int,
    optimizer_type: str = "adamw",
    lr: float = 3e-3,
    wd: float = 2e-2,
    steps: int = 1200,
    batch_size: int = 256,
    lazy_alpha: Optional[float] = None,
    coupled_l2: Optional[float] = None,
    eval_fr: bool = True,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Train one Primitive I model and return metrics + Layer-1 weight matrix."""
    model = _make_model(arch, d_hid, seed)
    w1_0 = _get_layer1_weight(model)

    x_tr = torch.tensor(ds["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    y_tr = torch.tensor(ds["splits"]["tr"][target_key][:, None], dtype=torch.float32, device=DEVICE)
    x_va = torch.tensor(ds["splits"]["va"]["X"], dtype=torch.float32, device=DEVICE)
    y_va = torch.tensor(ds["splits"]["va"][target_key][:, None], dtype=torch.float32, device=DEVICE)

    f0_tr = None
    f0_va = None
    if lazy_alpha is not None:
        with torch.no_grad():
            f0_tr = model(x_tr).detach()
            f0_va = model(x_va).detach()

    if optimizer_type == "adamw":
        opt: torch.optim.Optimizer = _adamw(model.parameters(), lr=lr, wd=wd)
    elif optimizer_type == "sgd":
        # Vanilla SGD (NEVER Adam for Lazy-NTK!)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=0.0 if coupled_l2 is not None else wd)
    else:
        raise ValueError(f"Unknown optimizer_type {optimizer_type!r}")

    rng_b = np.random.default_rng(seed + 4242)
    n_tr = x_tr.shape[0]
    batch_idx_all = torch.tensor(rng_b.integers(0, n_tr, size=(steps, batch_size)), dtype=torch.long, device=DEVICE)
    model.train()
    for st in range(steps):
        idx = batch_idx_all[st]
        xb = x_tr[idx]
        yb = y_tr[idx]
        opt.zero_grad(set_to_none=True)
        raw_out = model(xb)
        out = lazy_alpha * (raw_out - f0_tr[idx]) if lazy_alpha is not None else raw_out
        loss = F.binary_cross_entropy_with_logits(out, yb)
        if coupled_l2 is not None:
            l2_reg = sum(torch.sum(p * p) for p in model.parameters())
            loss = loss + 0.5 * float(coupled_l2) * l2_reg
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        raw_tr = model(x_tr)
        raw_va = model(x_va)
        out_tr = lazy_alpha * (raw_tr - f0_tr) if lazy_alpha is not None else raw_tr
        out_va = lazy_alpha * (raw_va - f0_va) if lazy_alpha is not None else raw_va
        tr_acc = float(((out_tr > 0.0) == (y_tr > 0.5)).float().mean().item())
        va_acc = float(((out_va > 0.0) == (y_va > 0.5)).float().mean().item())

    w1 = _get_layer1_weight(model)
    w1_norm = float(np.linalg.norm(w1, "fro"))
    w1_0_norm = float(np.linalg.norm(w1_0, "fro"))
    rel_dw1 = float(np.linalg.norm(w1 - w1_0, "fro") / max(w1_0_norm, 1e-30))
    ov = ci.subspace_overlap_u0(w1, ds["U0"], r=R_CONCEPT) if w1_norm > 1e-8 else 0.0
    sig_e = _energy_frac(w1, ds["U0"])
    nuis_e = _energy_frac(w1, ds["V_nuis"])
    sc_e = _energy_frac(w1, ds["U_short"]) if ds["U_short"] is not None else 0.0
    fr_bnew = _eval_frozen_bnew(w1, ds, seed=seed) if eval_fr else float("nan")

    rec = {
        "seed": int(seed),
        "tr_acc": tr_acc,
        "va_acc": va_acc,
        "ov_U0": float(ov),
        "sigE": float(sig_e),
        "nuisE": float(nuis_e),
        "shortE": float(sc_e),
        "w1_norm": w1_norm,
        "rel_dw1": rel_dw1,
    }
    if eval_fr:
        rec["FR_Bnew"] = float(fr_bnew)
    return rec, w1


def _pair_gate_metrics(
    w1_a: np.ndarray,
    w1_b: np.ndarray,
    va_a: float,
    va_b: float,
    ds: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    """Two-checkpoint Anti-Shortcut Gate via ce.grassmann_spec_gram & grassmann_proj_mean."""
    na = float(np.linalg.norm(w1_a, "fro"))
    nb = float(np.linalg.norm(w1_b, "fro"))
    if min(na, nb) < 1e-8:
        return {
            "collapsed": True,
            "min_va": float(min(va_a, va_b)),
            "spec_r_hat": 0,
            "spec_top_eval": 0.0,
            "spec_top_z": 0.0,
            "proj_r_hat": 0,
            "proj_top_eval": 0.0,
            "proj_top_z": 0.0,
            "gate_score": 0.0,
            "extracted_ov_U0": 0.0,
            "extracted_FR_Bnew": 0.5,
        }
    sg = ce.grassmann_spec_gram([w1_a, w1_b], use_deflated_null=True, n_null=64, z_stop=2.5, seed=seed, canonical_balance=False)
    pm = ce.grassmann_proj_mean([w1_a, w1_b], r_list="energy95", use_deflated_null=True, n_null=64, z_stop=2.5, seed=seed, canonical_balance=False)
    spec_z = float(sg["z_scores"][0]) if len(sg["z_scores"]) > 0 else 0.0
    proj_z = float(pm["z_scores"][0]) if len(pm["z_scores"]) > 0 else 0.0
    min_va = float(min(va_a, va_b))
    # Anti-shortcut gate combines G9 generalization + spectral intersection score
    gate_score = spec_z if min_va >= 0.65 else 0.0
    u_ext = sg["U0_hat"] if sg["r_hat"] >= 1 else np.zeros((0, D_IN), dtype=np.float64)
    ext_ov = ce.subspace_overlap(u_ext, ds["U0"]) if u_ext.shape[0] >= 1 else 0.0
    if u_ext.shape[0] >= 1:
        w_etf = ce.compile_etf_core(u_ext, d_out=D_HID_MAIN, seed=seed, target_norm="kaiming")
        ext_fr = _eval_frozen_bnew(w_etf, ds, seed=seed + 55)
    else:
        ext_fr = 0.5
    return {
        "collapsed": False,
        "min_va": min_va,
        "spec_r_hat": int(sg["r_hat"]),
        "spec_top_eval": float(sg["evals"][0]),
        "spec_top_z": spec_z,
        "proj_r_hat": int(pm["r_hat"]),
        "proj_top_eval": float(pm["evals"][0]),
        "proj_top_z": proj_z,
        "gate_score": float(gate_score),
        "extracted_ov_U0": float(ext_ov),
        "extracted_FR_Bnew": float(ext_fr),
    }


def _train_z17_cell(f_frac: float, wd: float, seed: int, steps: int = 6000) -> Tuple[Dict[str, Any], np.ndarray]:
    split = ci.generate_zp_split(p=17, frac=f_frac, seed=seed)
    _set_seed(seed + 17000 + int(round(f_frac * 100)) + int(wd * 10))
    model = ce.SmallTransformer(
        vocab_size=17, d_model=32, n_heads=2, n_layers=2, d_ff=64, d_out=17,
        max_seq_len=2, activation="relu", bias=False, norm_affine=False,
        causal=False, pool="last", use_pos_embed=True, use_final_norm=False,
    ).to(DEVICE)

    x_tr = torch.tensor(np.stack([split["a_tr"], split["b_tr"]], axis=1), dtype=torch.long, device=DEVICE)
    y_tr = torch.tensor(split["y_tr"], dtype=torch.long, device=DEVICE)
    x_va = torch.tensor(np.stack([split["a_va"], split["b_va"]], axis=1), dtype=torch.long, device=DEVICE)
    y_va = torch.tensor(split["y_va"], dtype=torch.long, device=DEVICE)

    opt = _adamw(model.parameters(), lr=3e-3, wd=wd, betas=(0.9, 0.98))
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_tr), y_tr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        tr_acc = float((model(x_tr).argmax(dim=-1) == y_tr).float().mean().item())
        va_acc = float((model(x_va).argmax(dim=-1) == y_va).float().mean().item())
        e_mat = model.token_embed.weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    e_norm = float(np.linalg.norm(e_mat, "fro"))
    return {
        "seed": int(seed),
        "f_frac": float(f_frac),
        "wd": float(wd),
        "tr_acc": tr_acc,
        "va_acc": va_acc,
        "embed_norm": e_norm,
    }, e_mat


def _summarize(records: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(records)}
    for k in keys:
        vals = np.array([float(r[k]) for r in records], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        out[f"{k}_min"] = float(np.min(vals))
        out[f"{k}_max"] = float(np.max(vals))
    return out


def main() -> None:
    t0 = time.time()
    print(f"[P1] Running on {DEVICE}, N_SEEDS={N_SEEDS}")
    assert "small_matrix_rmt" not in sys.modules

    results_1a: Dict[str, List[Dict[str, Any]]] = {}
    pairs_1b: Dict[str, List[Dict[str, Any]]] = {}
    jb_logs: List[Dict[str, float]] = []

    arm_defs_mlp = [
        ("Window_wd1e-2", "5L_ReLU_MLP", D_HID_MAIN, "clean", "b_src", "adamw", 3e-3, 1e-2, 1200, None, None),
        ("Window_wd5e-2", "5L_ReLU_MLP", D_HID_MAIN, "clean", "b_src", "adamw", 3e-3, 5e-2, 1200, None, None),
        ("Shortcut_99.5", "5L_ReLU_MLP", D_HID_MAIN, "shortcut", "b_src", "adamw", 3e-3, 2e-2, 1200, None, None),
        ("OverWD_AdamW_wd15", "5L_ReLU_MLP", D_HID_MAIN, "clean", "b_src", "adamw", 3e-3, 15.0, 1500, None, None),
        ("OverWD_CoupledL2_0.25", "5L_ReLU_MLP", D_HID_MAIN, "clean", "b_src", "sgd", 0.05, 0.0, 2000, None, 0.25),
        ("Leap4_Stall", "5L_ReLU_MLP", D_HID_MAIN, "clean", "b_leap4", "adamw", 3e-3, 1e-2, 1200, None, None),
    ]
    arm_defs_resmlp = [
        ("ResMLP_Window_wd1e-2", "PreRMSNorm_ResMLP", D_HID_MAIN, "clean", "b_src", "adamw", 3e-3, 1e-2, 1200, None, None),
        ("ResMLP_Window_wd5e-2", "PreRMSNorm_ResMLP", D_HID_MAIN, "clean", "b_src", "adamw", 3e-3, 5e-2, 1200, None, None),
        ("ResMLP_Shortcut_99.5", "PreRMSNorm_ResMLP", D_HID_MAIN, "shortcut", "b_src", "adamw", 3e-3, 2e-2, 1200, None, None),
        ("ResMLP_OverWD_AdamW_wd15", "PreRMSNorm_ResMLP", D_HID_MAIN, "clean", "b_src", "adamw", 3e-3, 15.0, 1500, None, None),
        ("ResMLP_Leap4_Stall", "PreRMSNorm_ResMLP", D_HID_MAIN, "clean", "b_leap4", "adamw", 3e-3, 1e-2, 1200, None, None),
    ]
    # Width-matched Lazy-NTK pair (G5 disclosed: d_hid=256, 2L ReLU MLP, vanilla SGD lr0/alpha^2)
    alpha_lazy = 50.0
    lr0_lazy = 1.0
    arm_defs_wide = [
        ("Lazy_SGD_d256_a50", "2L_ReLU_MLP_d256", D_HID_WIDE, "clean", "b_src", "sgd", lr0_lazy / (alpha_lazy ** 2), 0.0, 2500, alpha_lazy, None),
        ("Rich_d256_Window", "2L_ReLU_MLP_d256", D_HID_WIDE, "clean", "b_src", "adamw", 3e-3, 2e-2, 1200, None, None),
    ]

    all_defs = arm_defs_mlp + arm_defs_resmlp + arm_defs_wide
    for name, *_ in all_defs:
        results_1a[name] = []
    for key in ("Window_wd1e-2", "Shortcut_99.5", "OverWD_AdamW_wd15", "Leap4_Stall", "Lazy_SGD_d256_a50"):
        pairs_1b[key] = []

    for seed in range(N_SEEDS):
        ds_clean = ci.generate_primitive1_dataset(
            n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
            regime="R0_Clean", seed=seed, verify_jb=True, jb_max=0.55,
        )
        ds_sc = ci.generate_primitive1_dataset(
            n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
            regime="R0_Clean", shortcut_frac=0.995, seed=seed, verify_jb=True, jb_max=0.55,
        )
        # Second independent shortcut dataset for B_new with disjoint orthogonal shortcut vector
        ds_sc_b = ci.generate_primitive1_dataset(
            n_tr=N_TR, n_few=N_FEW, n_va=N_VA, d_in=D_IN, r=R_CONCEPT,
            regime="R0_Clean", seed=seed + 5000, verify_jb=True, jb_max=0.55,
        )
        # Align U0 and build an orthogonal shortcut strictly disjoint from ds_sc['U_short']
        u_sc_2 = ci.sample_orthonormal_basis(
            1, D_IN, seed=seed + 7777,
            exclude_basis=np.vstack([ds_clean["U0"], ds_clean["V_nuis"], ds_sc["U_short"]]),
        )
        x_tr_b = ci._apply_shortcut_to_train(
            ds_clean["splits"]["tr"]["X"].copy(),
            ds_clean["splits"]["tr"]["b_new"],
            u_sc_2[0],
            0.995,
            np.random.default_rng(seed + 8888),
        )
        ds_sc_b = copy.deepcopy(ds_clean)
        ds_sc_b["splits"]["tr"]["X"] = x_tr_b
        ds_sc_b["U_short"] = u_sc_2

        jb_logs.append({
            "seed": int(seed),
            "jb_tr": float(ds_clean["jb_bnew_given_bsrc_tr"]),
            "jb_va": float(ds_clean["jb_bnew_given_bsrc_va"]),
            "jb_leap4_tr": float(ds_clean["jb_leap4_given_bsrc_tr"]),
            "sc_agree_tr": float(ds_sc["shortcut_agree_tr"]),
            "sc_agree_va": float(ds_sc["shortcut_agree_va"]),
        })

        for (name, arch, d_hid, ds_kind, t_key, opt_t, lr, wd, steps, la, cl2) in all_defs:
            ds_use = ds_sc if ds_kind == "shortcut" else ds_clean
            rec, w1_a = _train_p1_run(
                arch=arch, d_hid=d_hid, ds=ds_use, target_key=t_key, seed=seed,
                optimizer_type=opt_t, lr=lr, wd=wd, steps=steps, lazy_alpha=la, coupled_l2=cl2,
            )
            results_1a[name].append(rec)

            # Second checkpoint for Two-Checkpoint Anti-Shortcut Gate (1b)
            if name in pairs_1b:
                if name == "Shortcut_99.5":
                    rec_b, w1_b = _train_p1_run(
                        arch=arch, d_hid=d_hid, ds=ds_sc_b, target_key="b_new", seed=seed + 1000,
                        optimizer_type=opt_t, lr=lr, wd=wd, steps=steps, lazy_alpha=la, coupled_l2=cl2, eval_fr=False,
                    )
                elif name == "Leap4_Stall":
                    # Second disjoint Leap-4 target z1*z2*z3*z4 vs sign((z1+z3)*(z2-z4)*(z1-z3)*(z2+z4))
                    ds_l2 = copy.deepcopy(ds_clean)
                    for sp in ("tr", "va"):
                        z = ds_l2["splits"][sp]["X"] @ ds_l2["U0"].T
                        y_rot = (z[:, 0] + z[:, 2]) * (z[:, 1] - z[:, 3]) * (z[:, 0] - z[:, 2]) * (z[:, 1] + z[:, 3])
                        ds_l2["splits"][sp]["b_leap4_b"] = (y_rot > 0.0).astype(np.float64)
                    rec_b, w1_b = _train_p1_run(
                        arch=arch, d_hid=d_hid, ds=ds_l2, target_key="b_leap4_b", seed=seed + 1000,
                        optimizer_type=opt_t, lr=lr, wd=wd, steps=steps, lazy_alpha=la, coupled_l2=cl2, eval_fr=False,
                    )
                else:
                    rec_b, w1_b = _train_p1_run(
                        arch=arch, d_hid=d_hid, ds=ds_clean, target_key="b_new", seed=seed + 1000,
                        optimizer_type=opt_t, lr=lr, wd=wd, steps=steps, lazy_alpha=la, coupled_l2=cl2, eval_fr=False,
                    )
                pairs_1b[name].append(
                    _pair_gate_metrics(w1_a, w1_b, rec["va_acc"], rec_b["va_acc"], ds_clean, seed=seed)
                )

        if (seed + 1) % 2 == 0 or seed == 0:
            w_rec = results_1a["Window_wd1e-2"][-1]
            s_rec = results_1a["Shortcut_99.5"][-1]
            l_rec = results_1a["Lazy_SGD_d256_a50"][-1]
            print(
                f"  [1a/1b] seed={seed} | Win ov={w_rec['ov_U0']:.3f} FR={w_rec['FR_Bnew']:.3f} "
                f"| SC tr={s_rec['tr_acc']:.3f} va={s_rec['va_acc']:.3f} ov={s_rec['ov_U0']:.3f} "
                f"| Lazy tr={l_rec['tr_acc']:.3f} va={l_rec['va_acc']:.3f} ov={l_rec['ov_U0']:.3f} ({time.time()-t0:.1f}s)"
            )

    # (1c) Primitive II Z_17 2L Transformer: f in {0.45, 0.60, 0.75, 0.80} x wd in {0.0, 1.0}
    z17_grid: Dict[str, Any] = {}
    z17_fracs = (0.45, 0.60, 0.75, 0.80)
    z17_wds = (0.0, 1.0)
    for f_frac in z17_fracs:
        for wd in z17_wds:
            key = f"f{f_frac:.2f}_wd{wd:.1f}"
            recs = []
            embeds = []
            for seed in range(N_SEEDS):
                rec, em = _train_z17_cell(f_frac, wd, seed, steps=6000)
                recs.append(rec)
                embeds.append(em)
            # Pairwise zero_diag_off_gram_overlap across adjacent seed pairs (N=10 independent pairs)
            gram_z = []
            gram_raw = []
            for seed in range(N_SEEDS):
                g_res = ce.zero_diag_off_gram_overlap(embeds[seed], embeds[(seed + 1) % N_SEEDS], n_perm=128, seed=seed)
                gram_z.append(float(g_res["z_gram"]))
                gram_raw.append(float(g_res["raw_overlap"]))
            z17_grid[key] = {
                "f_frac": float(f_frac),
                "wd": float(wd),
                "records": recs,
                "summary": _summarize(recs, ["tr_acc", "va_acc", "embed_norm"]),
                "gram_z_vals": gram_z,
                "gram_raw_vals": gram_raw,
                "gram_z_mean": float(np.mean(gram_z)),
                "gram_z_std": float(np.std(gram_z, ddof=1)),
                "gram_raw_mean": float(np.mean(gram_raw)),
            }
            sm = z17_grid[key]["summary"]
            print(
                f"  [1c] Z17 {key}: tr={sm['tr_acc_mean']:.3f} va={sm['va_acc_mean']:.3f} "
                f"||E||={sm['embed_norm_mean']:.2f} z_gram={z17_grid[key]['gram_z_mean']:.2f} ({time.time()-t0:.1f}s)"
            )

    # Summarize (1a) & compute strict two-sided statistical tests
    summaries_1a = {
        k: _summarize(v, ["tr_acc", "va_acc", "ov_U0", "sigE", "nuisE", "shortE", "w1_norm", "rel_dw1", "FR_Bnew"])
        for k, v in results_1a.items()
    }
    def _arr(name: str, field: str) -> np.ndarray:
        return np.array([r[field] for r in results_1a[name]], dtype=np.float64)

    tests_1a = {
        "Win_vs_Shortcut_ov": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "ov_U0"), _arr("Shortcut_99.5", "ov_U0")),
        "Win_vs_Shortcut_FR": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "FR_Bnew"), _arr("Shortcut_99.5", "FR_Bnew")),
        "Win_vs_OverWD_AdamW_ov": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "ov_U0"), _arr("OverWD_AdamW_wd15", "ov_U0")),
        "Win_vs_OverWD_AdamW_FR": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "FR_Bnew"), _arr("OverWD_AdamW_wd15", "FR_Bnew")),
        "Win_vs_CoupledL2_ov": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "ov_U0"), _arr("OverWD_CoupledL2_0.25", "ov_U0")),
        "Win_vs_CoupledL2_FR": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "FR_Bnew"), _arr("OverWD_CoupledL2_0.25", "FR_Bnew")),
        "Win_vs_Leap4_ov": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "ov_U0"), _arr("Leap4_Stall", "ov_U0")),
        "Win_vs_Leap4_FR": ci.paired_wilcoxon_two_sided(_arr("Window_wd1e-2", "FR_Bnew"), _arr("Leap4_Stall", "FR_Bnew")),
        "Rich_d256_vs_Lazy_SGD_d256_ov": ci.paired_wilcoxon_two_sided(_arr("Rich_d256_Window", "ov_U0"), _arr("Lazy_SGD_d256_a50", "ov_U0")),
        "Rich_d256_vs_Lazy_SGD_d256_FR": ci.paired_wilcoxon_two_sided(_arr("Rich_d256_Window", "FR_Bnew"), _arr("Lazy_SGD_d256_a50", "FR_Bnew")),
        "ResMLP_Win_vs_Shortcut_ov": ci.paired_wilcoxon_two_sided(_arr("ResMLP_Window_wd1e-2", "ov_U0"), _arr("ResMLP_Shortcut_99.5", "ov_U0")),
        "ResMLP_Win_vs_Leap4_ov": ci.paired_wilcoxon_two_sided(_arr("ResMLP_Window_wd1e-2", "ov_U0"), _arr("ResMLP_Leap4_Stall", "ov_U0")),
    }

    # (1b) Two-Checkpoint Anti-Shortcut Gate signed AUROC (expected_direction=+1, NEVER flipped!)
    pos_gate = [r["gate_score"] for r in pairs_1b["Window_wd1e-2"]]
    pos_spec_z = [r["spec_top_z"] for r in pairs_1b["Window_wd1e-2"]]
    neg_all_gate = []
    neg_all_spec_z = []
    auroc_1b: Dict[str, Any] = {}
    for neg_name in ("Shortcut_99.5", "OverWD_AdamW_wd15", "Leap4_Stall", "Lazy_SGD_d256_a50"):
        ng = [r["gate_score"] for r in pairs_1b[neg_name]]
        nz = [r["spec_top_z"] for r in pairs_1b[neg_name]]
        neg_all_gate.extend(ng)
        neg_all_spec_z.extend(nz)
        auroc_1b[f"gate_score_Win_vs_{neg_name}"] = ce.exact_signed_auroc(pos_gate, ng, expected_direction=+1)
        auroc_1b[f"spec_top_z_Win_vs_{neg_name}"] = ce.exact_signed_auroc(pos_spec_z, nz, expected_direction=+1)
    auroc_1b["gate_score_Win_vs_ALL_NonWindow"] = ce.exact_signed_auroc(pos_gate, neg_all_gate, expected_direction=+1)
    auroc_1b["spec_top_z_Win_vs_ALL_NonWindow"] = ce.exact_signed_auroc(pos_spec_z, neg_all_spec_z, expected_direction=+1)

    # (1c) Z17 tests
    z17_va_45 = np.array([r["va_acc"] for r in z17_grid["f0.45_wd1.0"]["records"]], dtype=np.float64)
    z17_va_75 = np.array([r["va_acc"] for r in z17_grid["f0.75_wd1.0"]["records"]], dtype=np.float64)
    z17_en_wd0 = np.array([r["embed_norm"] for r in z17_grid["f0.80_wd0.0"]["records"]], dtype=np.float64)
    z17_en_wd1 = np.array([r["embed_norm"] for r in z17_grid["f0.80_wd1.0"]["records"]], dtype=np.float64)
    tests_1c = {
        "f075_vs_f045_wd1_va": ci.paired_wilcoxon_two_sided(z17_va_75, z17_va_45),
        "f080_wd0_vs_wd1_norm": ci.paired_wilcoxon_two_sided(z17_en_wd0, z17_en_wd1),
        "f080_norm_ratio_wd0_over_wd1": float(np.mean(z17_en_wd0) / max(np.mean(z17_en_wd1), 1e-12)),
    }

    # Exact P1 CORROBORATE / KILL evaluation against stage1_theory.md §7.2
    c_1a_win = summaries_1a["Window_wd1e-2"]["ov_U0_mean"] >= 0.95
    c_1a_sc = (
        summaries_1a["Shortcut_99.5"]["tr_acc_mean"] >= 0.98
        and summaries_1a["Shortcut_99.5"]["va_acc_mean"] <= 0.58
        and summaries_1a["Shortcut_99.5"]["ov_U0_mean"] <= 0.25
        and tests_1a["Win_vs_Shortcut_ov"]["p_two_sided"] < 0.005
        and tests_1a["Win_vs_Shortcut_FR"]["mean_diff"] >= 0.20
        and tests_1a["Win_vs_Shortcut_FR"]["p_two_sided"] < 0.005
    )
    c_1a_owd = (
        summaries_1a["OverWD_AdamW_wd15"]["w1_norm_mean"] < 1e-4
        and summaries_1a["OverWD_AdamW_wd15"]["va_acc_mean"] <= 0.55
        and summaries_1a["OverWD_CoupledL2_0.25"]["w1_norm_mean"] < 1e-4
        and summaries_1a["OverWD_CoupledL2_0.25"]["va_acc_mean"] <= 0.55
        and tests_1a["Win_vs_OverWD_AdamW_ov"]["p_two_sided"] < 0.005
        and tests_1a["Win_vs_CoupledL2_ov"]["p_two_sided"] < 0.005
        and tests_1a["Win_vs_OverWD_AdamW_FR"]["mean_diff"] >= 0.20
    )
    c_1a_leap4 = (
        summaries_1a["Leap4_Stall"]["ov_U0_mean"] <= 0.30
        and tests_1a["Win_vs_Leap4_ov"]["p_two_sided"] < 0.005
        and tests_1a["Win_vs_Leap4_FR"]["mean_diff"] >= 0.20
        and tests_1a["Win_vs_Leap4_FR"]["p_two_sided"] < 0.005
    )
    c_1a_lazy = (
        summaries_1a["Lazy_SGD_d256_a50"]["tr_acc_mean"] >= 0.90
        and summaries_1a["Lazy_SGD_d256_a50"]["va_acc_mean"] >= 0.72
        and summaries_1a["Lazy_SGD_d256_a50"]["ov_U0_mean"] <= 0.32
        and summaries_1a["Rich_d256_Window"]["ov_U0_mean"] >= 0.95
        and tests_1a["Rich_d256_vs_Lazy_SGD_d256_ov"]["p_two_sided"] < 0.005
    )
    c_1b = (
        auroc_1b["gate_score_Win_vs_ALL_NonWindow"]["auroc_signed"] >= 0.95
        and auroc_1b["gate_score_Win_vs_ALL_NonWindow"]["p_two_sided"] < 0.001
    )
    c_1c = (
        z17_grid["f0.45_wd1.0"]["summary"]["va_acc_mean"] < 0.50
        and z17_grid["f0.75_wd1.0"]["summary"]["va_acc_mean"] >= 0.90
        and tests_1c["f075_vs_f045_wd1_va"]["p_two_sided"] < 0.005
        and tests_1c["f080_norm_ratio_wd0_over_wd1"] >= 10.0
        and z17_grid["f0.80_wd0.0"]["summary"]["va_acc_mean"] <= 0.15
    )
    kill_triggered = bool(
        (tests_1a["Rich_d256_vs_Lazy_SGD_d256_ov"]["mean_diff"] < 0.40 or tests_1a["Rich_d256_vs_Lazy_SGD_d256_ov"]["p_two_sided"] >= 0.05)
        or (tests_1a["Win_vs_Shortcut_ov"]["mean_diff"] < 0.40 or tests_1a["Win_vs_Shortcut_ov"]["p_two_sided"] >= 0.05)
        or (summaries_1a["OverWD_AdamW_wd15"]["w1_norm_mean"] >= 1e-4 or summaries_1a["OverWD_CoupledL2_0.25"]["w1_norm_mean"] >= 1e-4)
        or (auroc_1b["gate_score_Win_vs_ALL_NonWindow"]["auroc_signed"] < 0.85)
        or (tests_1c["f075_vs_f045_wd1_va"]["p_two_sided"] >= 0.05)
    )
    if kill_triggered:
        verdict = "REFUTED"
    elif all((c_1a_win, c_1a_sc, c_1a_owd, c_1a_leap4, c_1a_lazy, c_1b, c_1c)):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    payload = {
        "experiment": "P1_Effective_Instantiation_Window",
        "verdict": verdict,
        "kill_triggered": kill_triggered,
        "checks": {
            "c_1a_win": bool(c_1a_win),
            "c_1a_shortcut": bool(c_1a_sc),
            "c_1a_overwd": bool(c_1a_owd),
            "c_1a_leap4": bool(c_1a_leap4),
            "c_1a_lazy_d256": bool(c_1a_lazy),
            "c_1b_anti_shortcut_gate": bool(c_1b),
            "c_1c_z17_bifurcation": bool(c_1c),
        },
        "meta": {
            "n_seeds": N_SEEDS,
            "device": str(DEVICE),
            "elapsed_sec": float(time.time() - t0),
            "small_matrix_rmt_loaded": "small_matrix_rmt" in sys.modules,
            "g5_width_disclosure": "Lazy-NTK pair uses 2L ReLU MLP d_hid=256 (vanilla SGD lr0/alpha^2, alpha=50, lr0=1.0, steps=2500) paired with width-matched Rich_d256_Window; main phase diagram uses d_hid=32.",
            "coupled_l2_scope": "CoupledL2 0.25 applied strictly to bias-free homogeneous 5L ReLU MLP (excluded on Pre-RMSNorm ResMLP).",
        },
        "jb_logs": jb_logs,
        "part_1a": {"records": results_1a, "summaries": summaries_1a, "tests_two_sided": tests_1a},
        "part_1b_gate": {
            "pairs": pairs_1b,
            "summaries": {
                k: _summarize(v, ["min_va", "spec_r_hat", "spec_top_eval", "spec_top_z", "proj_r_hat", "proj_top_z", "gate_score", "extracted_ov_U0", "extracted_FR_Bnew"])
                for k, v in pairs_1b.items()
            },
            "signed_aurocs": auroc_1b,
        },
        "part_1c_z17": {"grid": z17_grid, "tests_two_sided": tests_1c},
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = ci.assert_finite_json(payload)
    OUT_PATH.write_text(json.dumps(safe, indent=2, allow_nan=False), encoding="utf-8")
    digest = ci.sha256_file(OUT_PATH)
    print(f"[P1] Verdict={verdict} | checks={payload['checks']} | elapsed={time.time()-t0:.1f}s | sha256={digest}")


if __name__ == "__main__":
    main()
