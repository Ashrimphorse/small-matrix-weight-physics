# Archival provenance script: exact Stage 2 experiment script referencing original sprint module names
# (ci_operators / concept_extraction; packaged standalone as concept_instantiation v0.1.0 in ../src/).
"""Stage 2 Experiment P3: 1-Bit Concept-Anchor Curriculum Across All 3 Primitives.

Implements pre-registered P3 from stage1_theory.md §7.2 and stage1_critique.md §4:
  - (3a) Primitive I Leap-4 sign(z1 z2 z3 z4) (5L ReLU MLP, R2H_NuisMod_Heavy, N=10):
         1Bit_Aligned (pretrain & cotrain) vs Scratch, Clean_MSE_Seed,
         Corrupt_MSE_Seed, Corrupt_Huber_Seed, WrongBasin. Logs va, ov_warm, ov_U0, steps75.
  - (3b) Primitive II Z_23 f=0.45 (2L Transformer, cosine LR 2e-3 -> 1e-4, aux_w=0.5,
         6000 steps, train-only aux construction via ci.build_zp_aux_targets, N=10):
         1Bit_Cyclic_Corrupt vs Scratch_wd1.0, WD_Only, Continuous_SinCos_Clean,
         Continuous_SinCos_Corrupt_MSE, Continuous_SinCos_Corrupt_Huber,
         RandomLookup_1Bit, WrongOp_Mult_1Bit. Logs both va_end and va_best.
  - (3c) Primitive III OU Sequence (2L Causal Transformer, NO final_norm, n_few=150,
         1Bit_BothAxes 850 steps so ov_U0 >= 0.70+, strict ds_next = ds[:, burn+T]
         causality assertion, N=10):
         1Bit_Axis0 & 1Bit_BothAxes vs Oracle_Kalman, Linear_RawX, Scratch,
         MSE_Clean, MSE_Corrupt, Huber_Corrupt, WrongAxis1_1Bit, Nuisance_1Bit.
         Readout features standardized strictly on X_few.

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
OUT_PATH = RESULTS_DIR / "p3_onebit_curriculum.json"

N_SEEDS = 10

# Primitive I
D_IN_1 = 32
R_1 = 4
D_HID_1 = 32
N_TR_1 = 4000
N_FEW_1 = 500
N_VA_1 = 2000

# Primitive II (Z_23)
Z23_P = 23
Z23_FRAC = 0.45
Z23_STEPS = 6000
Z23_AUX_W = 0.5
Z23_LR_MAX = 2e-3
Z23_LR_MIN = 1e-4

# Primitive III (OU Sequence)
OU_N_TR = 2000
OU_N_FEW = 150
OU_N_VA = 1000
OU_T = 16
OU_H = 8
OU_BURN = 40
OU_D_IN = 32
OU_R = 2


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# (3a) Primitive I: Leap-4 Anchor Curriculum
# ---------------------------------------------------------------------------


def _adamw(params, lr: float, wd: float, betas=(0.9, 0.999)) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas, fused=(DEVICE.type == "cuda"))


def _run_3a_arm(ds: Dict[str, Any], arm: str, seed: int, warm_steps: int = 600, main_steps: int = 1500) -> Dict[str, Any]:
    _set_seed(seed + 100)
    xt = torch.tensor(ds["splits"]["tr"]["X"], dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(ds["splits"]["va"]["X"], dtype=torch.float32, device=DEVICE)
    yl_tr = torch.tensor(ds["splits"]["tr"]["b_leap4"][:, None], dtype=torch.float32, device=DEVICE)
    yl_va = ds["splits"]["va"]["b_leap4"]

    trunk = ce.SmallMLP(dims=[D_IN_1, D_HID_1, D_HID_1, D_HID_1, D_HID_1, 1], activation="relu", bias=False).to(DEVICE)

    def _forward_penult(x: torch.Tensor) -> torch.Tensor:
        h = x
        for lin in trunk.linears[:-1]:
            h = F.relu(lin(h))
        return h

    if arm == "1Bit_Aligned_Cotrain":
        aux_head = nn.Linear(D_HID_1, R_1, bias=False).to(DEVICE)
        yt_aux = torch.tensor(ds["splits"]["tr"]["b_seed_halfspaces"], dtype=torch.float32, device=DEVICE)
        params = list(trunk.parameters()) + list(aux_head.parameters())
        opt = _adamw(params, lr=3e-3, wd=2e-2)
        rng = np.random.default_rng(seed + 222)
        idx_all = torch.tensor(rng.integers(0, xt.shape[0], size=(main_steps, 256)), dtype=torch.long, device=DEVICE)
        st75 = main_steps + 1
        ov_warm = float("nan")
        for st in range(1, main_steps + 1):
            idx = idx_all[st - 1]
            opt.zero_grad(set_to_none=True)
            h = _forward_penult(xt[idx])
            loss_main = F.binary_cross_entropy_with_logits(trunk.linears[-1](h), yl_tr[idx])
            loss_aux = F.binary_cross_entropy_with_logits(aux_head(h), yt_aux[idx])
            w_aux = 1.0 if st <= warm_steps else 0.1
            (loss_main + w_aux * loss_aux).backward()
            opt.step()
            if st == warm_steps:
                w1_w = trunk.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy()
                ov_warm = ci.subspace_overlap_u0(w1_w, ds["U0"], r=R_1)
            if st % 25 == 0 or st == main_steps:
                with torch.no_grad():
                    acc = float(((trunk(xv).squeeze(-1) > 0.0).cpu().numpy() == (yl_va > 0.5)).mean())
                if st75 > main_steps and acc >= 0.75:
                    st75 = st
        with torch.no_grad():
            va = float(((trunk(xv).squeeze(-1) > 0.0).cpu().numpy() == (yl_va > 0.5)).mean())
        w1 = trunk.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
        ov_ft = ci.subspace_overlap_u0(w1, ds["U0"], r=R_1)
        return {"seed": int(seed), "va": va, "ov_warm": float(ov_warm), "ov_U0": float(ov_ft), "steps75": int(st75)}

    ov_warm = float("nan")
    if arm != "Scratch":
        d_aux = R_1 if arm in ("1Bit_Aligned", "WrongBasin") else 1
        aux_head = nn.Linear(D_HID_1, d_aux, bias=False).to(DEVICE)
        if arm == "1Bit_Aligned":
            yt_aux = torch.tensor(ds["splits"]["tr"]["b_seed_halfspaces"], dtype=torch.float32, device=DEVICE)
        elif arm == "WrongBasin":
            yt_aux = torch.tensor(ds["splits"]["tr"]["b_seed_wrong"], dtype=torch.float32, device=DEVICE)
        elif arm == "Clean_MSE_Seed":
            yt_aux = torch.tensor(ds["splits"]["tr"]["y_clean"][:, None], dtype=torch.float32, device=DEVICE)
        elif arm in ("Corrupt_MSE_Seed", "Corrupt_Huber_Seed"):
            yt_aux = torch.tensor(ds["splits"]["tr"]["y"][:, None], dtype=torch.float32, device=DEVICE)
        else:
            raise ValueError(arm)

        params = list(trunk.linears[:4].parameters()) + list(aux_head.parameters())
        opt_w = _adamw(params, lr=3e-3, wd=2e-2)
        rng_w = np.random.default_rng(seed + 111)
        idx_w = torch.tensor(rng_w.integers(0, xt.shape[0], size=(warm_steps, 256)), dtype=torch.long, device=DEVICE)
        needs_clip = arm == "Corrupt_MSE_Seed"
        for st_w in range(warm_steps):
            idx = idx_w[st_w]
            opt_w.zero_grad(set_to_none=True)
            h = _forward_penult(xt[idx])
            out = aux_head(h)
            if arm in ("1Bit_Aligned", "WrongBasin"):
                loss = F.binary_cross_entropy_with_logits(out, yt_aux[idx])
            elif arm == "Corrupt_Huber_Seed":
                loss = ci.huber_loss(out, yt_aux[idx], delta=1.0)
            else:
                loss = F.mse_loss(out, yt_aux[idx])
            if st_w % 200 == 199 and not torch.isfinite(loss):
                break
            loss.backward()
            if needs_clip:
                torch.nn.utils.clip_grad_norm_(params, max_norm=100.0)
            opt_w.step()
        w1_w = trunk.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
        ov_warm = ci.subspace_overlap_u0(w1_w, ds["U0"], r=R_1)
    else:
        w1_w = trunk.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
        ov_warm = ci.subspace_overlap_u0(w1_w, ds["U0"], r=R_1)

    opt_m = _adamw(trunk.parameters(), lr=3e-3, wd=1e-2)
    rng_m = np.random.default_rng(seed + 333)
    idx_m = torch.tensor(rng_m.integers(0, xt.shape[0], size=(main_steps, 256)), dtype=torch.long, device=DEVICE)
    st75 = main_steps + 1
    for st in range(1, main_steps + 1):
        idx = idx_m[st - 1]
        opt_m.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(trunk(xt[idx]), yl_tr[idx])
        loss.backward()
        opt_m.step()
        if st % 25 == 0 or st == main_steps:
            with torch.no_grad():
                acc = float(((trunk(xv).squeeze(-1) > 0.0).cpu().numpy() == (yl_va > 0.5)).mean())
            if st75 > main_steps and acc >= 0.75:
                st75 = st
    with torch.no_grad():
        va = float(((trunk(xv).squeeze(-1) > 0.0).cpu().numpy() == (yl_va > 0.5)).mean())
    w1_f = trunk.linears[0].weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    ov_ft = ci.subspace_overlap_u0(w1_f, ds["U0"], r=R_1)
    return {"seed": int(seed), "va": va, "ov_warm": float(ov_warm), "ov_U0": float(ov_ft), "steps75": int(st75)}


# ---------------------------------------------------------------------------
# (3b) Primitive II: Z_23 f=0.45 Corrupted Cyclic Aux (Cosine LR)
# ---------------------------------------------------------------------------


class ZpAuxTransformer(nn.Module):
    def __init__(self, p: int = Z23_P, d_model: int = 32, n_heads: int = 2, n_layers: int = 2, d_aux: int = 6):
        super().__init__()
        self.backbone = ce.SmallTransformer(
            vocab_size=p, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            d_ff=d_model * 2, d_out=p, max_seq_len=2, activation="relu",
            bias=False, norm_affine=False, causal=False, pool="last",
            use_pos_embed=True, use_final_norm=False,
        )
        self.aux_head = nn.Linear(d_model, d_aux, bias=False)

    def forward_both(self, x_tok: torch.Tensor):
        h = self.backbone.token_embed(x_tok)
        pos = torch.arange(h.shape[1], device=h.device)
        h = h + self.backbone.pos_embed(pos).unsqueeze(0)
        for blk in self.backbone.blocks:
            h = blk(h)
        hl = h[:, -1, :]
        return self.backbone.head(hl), self.aux_head(hl)


def _run_3b_arm(split: Dict[str, Any], arm: str, seed: int) -> Dict[str, Any]:
    _set_seed(seed + 2300)
    x_tr = torch.tensor(np.stack([split["a_tr"], split["b_tr"]], axis=1), dtype=torch.long, device=DEVICE)
    y_tr = torch.tensor(split["y_tr"], dtype=torch.long, device=DEVICE)
    x_va = torch.tensor(np.stack([split["a_va"], split["b_va"]], axis=1), dtype=torch.long, device=DEVICE)
    y_va = torch.tensor(split["y_va"], dtype=torch.long, device=DEVICE)

    wd = 2.0 if arm == "WD_Only" else 1.0
    has_aux = arm not in ("Scratch_wd1.0", "WD_Only")
    t_aux = None
    if has_aux:
        aux_mode = "Continuous_SinCos_Corrupt" if arm.startswith("Continuous_SinCos_Corrupt") else arm
        aux_info = ci.build_zp_aux_targets(
            split, mode=aux_mode, k_freqs=(1, 2, 3), nuis_gain=1.2, pareto_mu=1.25, seed=seed + 77
        )
        assert not aux_info["val_leaked"]
        t_aux = torch.tensor(aux_info["targets"], dtype=torch.float32, device=DEVICE)

    model = ZpAuxTransformer(p=Z23_P, d_model=32, n_heads=2, n_layers=2, d_aux=6).to(DEVICE)
    opt = _adamw(model.parameters(), lr=Z23_LR_MAX, wd=wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=Z23_STEPS, eta_min=Z23_LR_MIN)
    needs_clip = arm == "Continuous_SinCos_Corrupt_MSE"

    va_best = 0.0
    va_end = 0.0
    for st in range(1, Z23_STEPS + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, aux_out = model.forward_both(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        if has_aux and t_aux is not None:
            if arm in ("1Bit_Cyclic_Corrupt", "RandomLookup_1Bit", "WrongOp_Mult_1Bit"):
                al = F.binary_cross_entropy_with_logits(aux_out, t_aux)
            elif arm in ("Continuous_SinCos_Clean", "Continuous_SinCos_Corrupt_MSE"):
                al = F.mse_loss(aux_out, t_aux)
            elif arm == "Continuous_SinCos_Corrupt_Huber":
                al = ci.huber_loss(aux_out, t_aux, delta=1.0)
            else:
                raise ValueError(arm)
            loss = loss + Z23_AUX_W * al
        if st % 500 == 0 and not torch.isfinite(loss):
            break
        loss.backward()
        if needs_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        opt.step()
        sched.step()
        if st % 500 == 0 or st == Z23_STEPS:
            model.eval()
            with torch.no_grad():
                acc = float((model.forward_both(x_va)[0].argmax(dim=-1) == y_va).float().mean().item())
            if acc > va_best:
                va_best = acc
            va_end = acc

    return {"seed": int(seed), "va_end": float(va_end), "va_best": float(va_best), "wd": float(wd)}


# ---------------------------------------------------------------------------
# (3c) Primitive III: OU Sequence (2L Causal Transformer, NO final_norm)
# ---------------------------------------------------------------------------


class OUSeqTransformer(nn.Module):
    def __init__(self, d_in: int = OU_D_IN, d_model: int = 32, n_heads: int = 2, n_layers: int = 2, d_out: int = 1):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_model, bias=False)
        self.backbone = ce.SmallTransformer(
            vocab_size=2, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            d_ff=d_model * 2, d_out=d_out, max_seq_len=OU_T, activation="relu",
            bias=False, norm_affine=False, causal=True, pool="last",
            use_pos_embed=True, use_final_norm=False,
        )
        assert self.backbone.final_norm is None, "Must omit final_norm to preserve Probit-Dithered magnitude!"

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        pos = torch.arange(h.shape[1], device=h.device)
        h = h + self.backbone.pos_embed(pos).unsqueeze(0)
        for blk in self.backbone.blocks:
            h = blk(h)
        return h[:, -1, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.head(self.encode(x))


def _eval_ou_readouts(z_few_raw: np.ndarray, z_va_raw: np.ndarray, ou: Dict[str, Any], seed: int, ridge_lam: float) -> Dict[str, float]:
    """Matched downstream readouts strictly standardized on X_few (n_few=150)."""
    few, va = ou["splits"]["few"], ou["splits"]["va"]
    mu = z_few_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(z_few_raw.std(axis=0, keepdims=True), 1e-6)
    zf = (z_few_raw - mu) / sd
    zv = (z_va_raw - mu) / sd

    d_f = zf.shape[1]
    eye = np.eye(d_f, dtype=np.float64)
    res: Dict[str, float] = {}
    for ax in (0, 1):
        yf = few["vT_true"][:, ax]
        yv = va["vT_true"][:, ax]
        w = np.linalg.solve(zf.T @ zf + ridge_lam * eye, zf.T @ yf)
        pred = zv @ w
        res[f"vT{ax}_R2"] = float(1.0 - np.mean((yv - pred) ** 2) / max(np.var(yv), 1e-12))

    # Matched logistic regression for asym0 (and asym1)
    zf_t = torch.tensor(zf, dtype=torch.float32, device=DEVICE)
    zv_t = torch.tensor(zv, dtype=torch.float32, device=DEVICE)
    for ax in (0, 1):
        _set_seed(seed + 500 + ax)
        clf = nn.Linear(d_f, 1).to(DEVICE)
        opt = _adamw(clf.parameters(), lr=5e-2, wd=0.5)
        yt = torch.tensor(few["asym_target"][:, ax : ax + 1], dtype=torch.float32, device=DEVICE)
        for _ in range(300):
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(clf(zf_t), yt).backward()
            opt.step()
        with torch.no_grad():
            res[f"asym{ax}"] = float(((clf(zv_t).squeeze(-1) > 0.0).cpu().numpy() == (va["asym_target"][:, ax] > 0.5)).mean())

    # Matched convex Softplus-linear for conv0_R2
    _set_seed(seed + 600)
    lin_c = nn.Linear(d_f, 1).to(DEVICE)
    opt_c = _adamw(lin_c.parameters(), lr=5e-2, wd=0.5)
    yc = torch.tensor(few["conv_target"][:, 0:1], dtype=torch.float32, device=DEVICE)
    for _ in range(400):
        opt_c.zero_grad(set_to_none=True)
        F.mse_loss(F.softplus(lin_c(zf_t)), yc).backward()
        opt_c.step()
    with torch.no_grad():
        pv = F.softplus(lin_c(zv_t)).squeeze(-1).cpu().numpy().astype(np.float64)
        yv_c = va["conv_target"][:, 0]
        res["conv0_R2"] = float(1.0 - np.mean((yv_c - pv) ** 2) / max(np.var(yv_c), 1e-12))
    return res


def _run_3c_arm(ou: Dict[str, Any], arm: str, seed: int) -> Dict[str, Any]:
    tr, few, va = ou["splits"]["tr"], ou["splits"]["few"], ou["splits"]["va"]
    if arm == "Oracle_Kalman":
        z_f = few["vT_kalman"][:, 0:1]
        z_v = va["vT_kalman"][:, 0:1]
        r_out = _eval_ou_readouts(z_f, z_v, ou, seed=seed, ridge_lam=0.1)
        r_out["ov_U0"] = 1.0
        r_out["seed"] = int(seed)
        return r_out
    if arm == "Linear_RawX":
        z_f = few["X"].reshape(few["X"].shape[0], -1)
        z_v = va["X"].reshape(va["X"].shape[0], -1)
        r_out = _eval_ou_readouts(z_f, z_v, ou, seed=seed, ridge_lam=50.0)
        r_out["ov_U0"] = 0.0
        r_out["seed"] = int(seed)
        return r_out

    d_out = 2 if arm == "1Bit_BothAxes" else 1
    steps = 0 if arm == "Scratch" else (850 if arm == "1Bit_BothAxes" else 600)
    _set_seed(seed + 3000)
    model = OUSeqTransformer(d_in=OU_D_IN, d_model=32, n_heads=2, n_layers=2, d_out=d_out).to(DEVICE)

    if steps > 0:
        xt = torch.tensor(tr["X"], dtype=torch.float32, device=DEVICE)
        if arm == "1Bit_Axis0":
            yt = torch.tensor(tr["1Bit_Axis0_Corrupt"][:, None], dtype=torch.float32, device=DEVICE)
        elif arm == "1Bit_BothAxes":
            yt = torch.tensor(tr["1Bit_BothAxes"], dtype=torch.float32, device=DEVICE)
        elif arm == "MSE_Clean":
            yt = torch.tensor(tr["ds_next"][:, 0:1], dtype=torch.float32, device=DEVICE)
        elif arm in ("MSE_Corrupt", "Huber_Corrupt"):
            yt = torch.tensor(tr["ds_next_corrupt"][:, 0:1], dtype=torch.float32, device=DEVICE)
        elif arm == "WrongAxis1_1Bit":
            yt = torch.tensor(tr["WrongAxis1_1Bit"][:, None], dtype=torch.float32, device=DEVICE)
        elif arm == "Nuisance_1Bit":
            yt = torch.tensor(tr["Nuisance_1Bit"][:, None], dtype=torch.float32, device=DEVICE)
        else:
            raise ValueError(arm)

        opt = _adamw(model.parameters(), lr=3e-3, wd=0.05)
        rng_b = np.random.default_rng(seed + 3100)
        n_tr = xt.shape[0]
        idx_all = torch.tensor(rng_b.integers(0, n_tr, size=(steps, 256)), dtype=torch.long, device=DEVICE)
        needs_clip = arm == "MSE_Corrupt"
        model.train()
        for st in range(steps):
            idx = idx_all[st]
            opt.zero_grad(set_to_none=True)
            out = model(xt[idx])
            if arm in ("1Bit_Axis0", "1Bit_BothAxes", "WrongAxis1_1Bit", "Nuisance_1Bit"):
                loss = F.binary_cross_entropy_with_logits(out, yt[idx])
            elif arm == "Huber_Corrupt":
                loss = ci.huber_loss(out, yt[idx], delta=1.0)
            else:
                loss = F.mse_loss(out, yt[idx])
            if st % 200 == 199 and not torch.isfinite(loss):
                break
            loss.backward()
            if needs_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        zf = model.encode(torch.tensor(few["X"], dtype=torch.float32, device=DEVICE)).cpu().numpy().astype(np.float64)
        zv = model.encode(torch.tensor(va["X"], dtype=torch.float32, device=DEVICE)).cpu().numpy().astype(np.float64)
    if not (np.all(np.isfinite(zf)) and np.all(np.isfinite(zv))):
        r_out = {"vT0_R2": 0.0, "vT1_R2": 0.0, "asym0": 0.5, "asym1": 0.5, "conv0_R2": 0.0}
    else:
        r_out = _eval_ou_readouts(zf, zv, ou, seed=seed, ridge_lam=10.0)
    w_in = model.in_proj.weight.detach().to(dtype=torch.float64, device="cpu").numpy().copy()
    r_out["ov_U0"] = float(ci.subspace_overlap_u0(w_in, ou["U0"], r=OU_R))
    r_out["seed"] = int(seed)
    return r_out


def _summarize(records: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(records)}
    for k in keys:
        vals = np.array([float(r[k]) for r in records], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return out


def main() -> None:
    t0 = time.time()
    print(f"[P3] Running on {DEVICE}, N_SEEDS={N_SEEDS}")
    assert "small_matrix_rmt" not in sys.modules

    # --- (3a) Primitive I Leap-4 ---
    arms_3a = ("1Bit_Aligned", "1Bit_Aligned_Cotrain", "Scratch", "Clean_MSE_Seed", "Corrupt_MSE_Seed", "Corrupt_Huber_Seed", "WrongBasin")
    recs_3a: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms_3a}
    for seed in range(N_SEEDS):
        ds_r2h = ci.generate_primitive1_dataset(
            n_tr=N_TR_1, n_few=N_FEW_1, n_va=N_VA_1, d_in=D_IN_1, r=R_1,
            regime="R2H_NuisMod_Heavy", seed=seed, nuis_gain=1.2, pareto_mu=1.25,
            verify_jb=True, jb_max=0.55,
        )
        for arm in arms_3a:
            recs_3a[arm].append(_run_3a_arm(ds_r2h, arm, seed))
        if (seed + 1) % 5 == 0 or seed == 0:
            a1 = recs_3a["1Bit_Aligned"][-1]
            cm = recs_3a["Corrupt_MSE_Seed"][-1]
            ch = recs_3a["Corrupt_Huber_Seed"][-1]
            print(f"  [3a] seed={seed} | 1Bit va={a1['va']:.3f} ovW={a1['ov_warm']:.3f} ov={a1['ov_U0']:.3f} | cMSE={cm['va']:.3f}/{cm['ov_warm']:.3f} | cHub={ch['va']:.3f}/{ch['ov_warm']:.3f} ({time.time()-t0:.1f}s)")

    # --- (3c) Primitive III OU Sequence (run before slower Z_23 for early progress log!) ---
    arms_3c = (
        "Oracle_Kalman", "Linear_RawX", "Scratch", "1Bit_Axis0", "1Bit_BothAxes",
        "MSE_Clean", "MSE_Corrupt", "Huber_Corrupt", "WrongAxis1_1Bit", "Nuisance_1Bit",
    )
    recs_3c: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms_3c}
    for seed in range(N_SEEDS):
        ou = ci.generate_ou_sequence_dataset(
            n_tr=OU_N_TR, n_few=OU_N_FEW, n_va=OU_N_VA, T=OU_T, H=OU_H, burn=OU_BURN,
            d_in=OU_D_IN, r=OU_R, seed=seed,
        )
        assert ou["params"]["ds_next_idx"] == OU_BURN + OU_T, "Strict ds_next causality assertion failed!"
        assert ou["params"]["obs_slice"] == [OU_BURN, OU_BURN + OU_T], "Strict obs_slice assertion failed!"
        for arm in arms_3c:
            recs_3c[arm].append(_run_3c_arm(ou, arm, seed))
        if (seed + 1) % 5 == 0 or seed == 0:
            b0 = recs_3c["1Bit_Axis0"][-1]
            bb = recs_3c["1Bit_BothAxes"][-1]
            hb = recs_3c["Huber_Corrupt"][-1]
            print(f"  [3c] seed={seed} | Ax0 ov={b0['ov_U0']:.3f} vT0={b0['vT0_R2']:+.3f} conv0={b0['conv0_R2']:+.3f} | Both ov={bb['ov_U0']:.3f} | HubCor ov={hb['ov_U0']:.3f} conv0={hb['conv0_R2']:+.3f} ({time.time()-t0:.1f}s)")

    # --- (3b) Primitive II Z_23 f=0.45 ---
    arms_3b = (
        "1Bit_Cyclic_Corrupt", "Scratch_wd1.0", "WD_Only", "Continuous_SinCos_Clean",
        "Continuous_SinCos_Corrupt_MSE", "Continuous_SinCos_Corrupt_Huber",
        "RandomLookup_1Bit", "WrongOp_Mult_1Bit",
    )
    recs_3b: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms_3b}
    for seed in range(N_SEEDS):
        split23 = ci.generate_zp_split(p=Z23_P, frac=Z23_FRAC, seed=seed)
        for arm in arms_3b:
            recs_3b[arm].append(_run_3b_arm(split23, arm, seed))
        print(
            f"  [3b] seed={seed} | 1Bit={recs_3b['1Bit_Cyclic_Corrupt'][-1]['va_end']:.3f} "
            f"Scr={recs_3b['Scratch_wd1.0'][-1]['va_end']:.3f} "
            f"Clean={recs_3b['Continuous_SinCos_Clean'][-1]['va_end']:.3f} "
            f"cMSE={recs_3b['Continuous_SinCos_Corrupt_MSE'][-1]['va_end']:.3f} "
            f"cHub={recs_3b['Continuous_SinCos_Corrupt_Huber'][-1]['va_end']:.3f} "
            f"Rnd={recs_3b['RandomLookup_1Bit'][-1]['va_end']:.3f} "
            f"Mult={recs_3b['WrongOp_Mult_1Bit'][-1]['va_end']:.3f} ({time.time()-t0:.1f}s)"
        )

    # Summaries & strict two-sided Wilcoxon tests
    sum_3a = {a: _summarize(recs_3a[a], ["va", "ov_warm", "ov_U0", "steps75"]) for a in arms_3a}
    sum_3b = {a: _summarize(recs_3b[a], ["va_end", "va_best"]) for a in arms_3b}
    sum_3c = {a: _summarize(recs_3c[a], ["ov_U0", "vT0_R2", "vT1_R2", "asym0", "asym1", "conv0_R2"]) for a in arms_3c}

    def _va(recs: Dict[str, List[Dict[str, Any]]], arm: str, k: str) -> np.ndarray:
        return np.array([r[k] for r in recs[arm]], dtype=np.float64)

    tests_3a = {
        "1Bit_vs_Scratch_va": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "va"), _va(recs_3a, "Scratch", "va")),
        "1Bit_vs_CorruptMSE_va": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "va"), _va(recs_3a, "Corrupt_MSE_Seed", "va")),
        "1Bit_vs_CorruptMSE_ov_warm": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "ov_warm"), _va(recs_3a, "Corrupt_MSE_Seed", "ov_warm")),
        "1Bit_vs_CorruptMSE_ov_U0": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "ov_U0"), _va(recs_3a, "Corrupt_MSE_Seed", "ov_U0")),
        "1Bit_vs_CorruptHuber_ov_warm": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "ov_warm"), _va(recs_3a, "Corrupt_Huber_Seed", "ov_warm")),
        "1Bit_vs_CorruptHuber_ov_U0": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "ov_U0"), _va(recs_3a, "Corrupt_Huber_Seed", "ov_U0")),
        "1Bit_vs_CleanMSE_steps75": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "steps75"), _va(recs_3a, "Clean_MSE_Seed", "steps75")),
        "1Bit_vs_WrongBasin_va": ci.paired_wilcoxon_two_sided(_va(recs_3a, "1Bit_Aligned", "va"), _va(recs_3a, "WrongBasin", "va")),
    }
    tests_3b = {
        f"1Bit_vs_{b}_va_end": ci.paired_wilcoxon_two_sided(_va(recs_3b, "1Bit_Cyclic_Corrupt", "va_end"), _va(recs_3b, b, "va_end"))
        for b in arms_3b if b != "1Bit_Cyclic_Corrupt"
    }
    tests_3c = {
        "BothAxes_vs_MSECorrupt_ov": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_BothAxes", "ov_U0"), _va(recs_3c, "MSE_Corrupt", "ov_U0")),
        "BothAxes_vs_Scratch_ov": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_BothAxes", "ov_U0"), _va(recs_3c, "Scratch", "ov_U0")),
        "Axis0_vs_Scratch_vT0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "vT0_R2"), _va(recs_3c, "Scratch", "vT0_R2")),
        "Axis0_vs_Scratch_asym0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "asym0"), _va(recs_3c, "Scratch", "asym0")),
        "Axis0_vs_Scratch_conv0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "conv0_R2"), _va(recs_3c, "Scratch", "conv0_R2")),
        "Axis0_vs_LinearRawX_vT0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "vT0_R2"), _va(recs_3c, "Linear_RawX", "vT0_R2")),
        "Axis0_vs_LinearRawX_conv0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "conv0_R2"), _va(recs_3c, "Linear_RawX", "conv0_R2")),
        "Axis0_vs_MSECorrupt_vT0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "vT0_R2"), _va(recs_3c, "MSE_Corrupt", "vT0_R2")),
        "Axis0_vs_MSECorrupt_conv0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "conv0_R2"), _va(recs_3c, "MSE_Corrupt", "conv0_R2")),
        "Axis0_vs_HuberCorrupt_ov": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "ov_U0"), _va(recs_3c, "Huber_Corrupt", "ov_U0")),
        "Axis0_vs_HuberCorrupt_conv0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "conv0_R2"), _va(recs_3c, "Huber_Corrupt", "conv0_R2")),
        "Axis0_vs_Nuisance_vT0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "vT0_R2"), _va(recs_3c, "Nuisance_1Bit", "vT0_R2")),
        "Axis0_vs_Nuisance_conv0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "conv0_R2"), _va(recs_3c, "Nuisance_1Bit", "conv0_R2")),
        "Axis0_selectivity_vT0_vs_vT1": ci.paired_wilcoxon_two_sided(_va(recs_3c, "1Bit_Axis0", "vT0_R2"), _va(recs_3c, "1Bit_Axis0", "vT1_R2")),
        "Nuisance_vs_Scratch_vT0": ci.paired_wilcoxon_two_sided(_va(recs_3c, "Nuisance_1Bit", "vT0_R2"), _va(recs_3c, "Scratch", "vT0_R2")),
        "ratio_ov_Axis0_over_HuberCorrupt": float(sum_3c["1Bit_Axis0"]["ov_U0_mean"] / max(sum_3c["Huber_Corrupt"]["ov_U0_mean"], 1e-12)),
    }

    # Exact P3 CORROBORATE / KILL checks against stage1_theory.md §7.2
    c_3a = (
        sum_3a["1Bit_Aligned"]["va_mean"] >= 0.85
        and sum_3a["1Bit_Aligned"]["ov_U0_mean"] >= 0.95
        and sum_3a["Scratch"]["va_mean"] <= 0.55
        and sum_3a["WrongBasin"]["va_mean"] <= 0.55
        and tests_3a["1Bit_vs_CorruptMSE_va"]["mean_diff"] >= 0.20
        and tests_3a["1Bit_vs_CorruptMSE_va"]["p_two_sided"] < 0.005
        and tests_3a["1Bit_vs_CorruptMSE_ov_warm"]["mean_diff"] >= 0.35
        and tests_3a["1Bit_vs_CorruptHuber_ov_warm"]["mean_diff"] >= 0.15
        and tests_3a["1Bit_vs_CorruptHuber_ov_warm"]["p_two_sided"] < 0.005
    )
    c_3b = all(
        tests_3b[f"1Bit_vs_{b}_va_end"]["mean_diff"] > 0.0 and tests_3b[f"1Bit_vs_{b}_va_end"]["p_two_sided"] < 0.01
        for b in ("Continuous_SinCos_Corrupt_MSE", "Continuous_SinCos_Corrupt_Huber", "RandomLookup_1Bit", "WrongOp_Mult_1Bit", "Scratch_wd1.0")
    )
    c_3c = (
        sum_3c["1Bit_BothAxes"]["ov_U0_mean"] >= 0.70
        and tests_3c["BothAxes_vs_MSECorrupt_ov"]["p_two_sided"] < 0.005
        and tests_3c["BothAxes_vs_Scratch_ov"]["p_two_sided"] < 0.005
        and tests_3c["Axis0_vs_Scratch_vT0"]["p_two_sided"] < 0.02
        and tests_3c["Axis0_vs_Scratch_asym0"]["p_two_sided"] < 0.02
        and tests_3c["Axis0_vs_Scratch_conv0"]["p_two_sided"] < 0.02
        and tests_3c["Axis0_vs_HuberCorrupt_ov"]["p_two_sided"] < 0.02
        and tests_3c["ratio_ov_Axis0_over_HuberCorrupt"] >= 2.0
        and tests_3c["Axis0_vs_HuberCorrupt_conv0"]["mean_diff"] >= 0.06
        and tests_3c["Axis0_vs_HuberCorrupt_conv0"]["p_two_sided"] < 0.02
        and tests_3c["Axis0_selectivity_vT0_vs_vT1"]["mean_diff"] > 0.15
        and tests_3c["Axis0_selectivity_vT0_vs_vT1"]["p_two_sided"] < 0.005
        and tests_3c["Nuisance_vs_Scratch_vT0"]["mean_diff"] < 0.0
        and tests_3c["Nuisance_vs_Scratch_vT0"]["p_two_sided"] < 0.05
    )
    kill_triggered = bool(
        (sum_3a["1Bit_Aligned"]["va_mean"] <= 0.75)
        or (tests_3a["1Bit_vs_CorruptMSE_va"]["mean_diff"] <= 0 or tests_3a["1Bit_vs_CorruptMSE_va"]["p_two_sided"] >= 0.05)
        or any(tests_3b[f"1Bit_vs_{b}_va_end"]["mean_diff"] <= 0 or tests_3b[f"1Bit_vs_{b}_va_end"]["p_two_sided"] >= 0.05 for b in ("Continuous_SinCos_Corrupt_MSE", "Continuous_SinCos_Corrupt_Huber", "RandomLookup_1Bit"))
        or (tests_3c["Axis0_vs_Scratch_vT0"]["mean_diff"] <= 0 or tests_3c["Axis0_vs_Scratch_vT0"]["p_two_sided"] >= 0.05)
        or (tests_3c["Axis0_vs_HuberCorrupt_ov"]["mean_diff"] <= 0 or tests_3c["Axis0_vs_HuberCorrupt_ov"]["p_two_sided"] >= 0.05)
        or (tests_3c["Axis0_vs_HuberCorrupt_conv0"]["mean_diff"] <= 0 or tests_3c["Axis0_vs_HuberCorrupt_conv0"]["p_two_sided"] >= 0.05)
    )
    if kill_triggered:
        verdict = "REFUTED"
    elif all((c_3a, c_3b, c_3c)):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    payload = {
        "experiment": "P3_OneBit_Concept_Anchor_Curriculum",
        "verdict": verdict,
        "kill_triggered": kill_triggered,
        "checks": {
            "c_3a_leap4": bool(c_3a),
            "c_3b_z23_corrupt": bool(c_3b),
            "c_3c_ou_sequence": bool(c_3c),
        },
        "meta": {
            "n_seeds": N_SEEDS,
            "device": str(DEVICE),
            "elapsed_sec": float(time.time() - t0),
            "small_matrix_rmt_loaded": "small_matrix_rmt" in sys.modules,
            "z23_cfg": {"p": Z23_P, "frac": Z23_FRAC, "steps": Z23_STEPS, "aux_w": Z23_AUX_W, "lr_max": Z23_LR_MAX, "lr_min": Z23_LR_MIN, "train_only_aux": True},
            "ou_cfg": {"T": OU_T, "H": OU_H, "burn": OU_BURN, "n_few": OU_N_FEW, "final_norm": None, "both_axes_steps": 850, "strict_causality_asserted": True},
        },
        "part_3a_leap4": {"records": recs_3a, "summaries": sum_3a, "tests_two_sided": tests_3a},
        "part_3b_z23": {"records": recs_3b, "summaries": sum_3b, "tests_two_sided": tests_3b},
        "part_3c_ou": {"records": recs_3c, "summaries": sum_3c, "tests_two_sided": tests_3c},
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = ci.assert_finite_json(payload)
    OUT_PATH.write_text(json.dumps(safe, indent=2, allow_nan=False), encoding="utf-8")
    digest = ci.sha256_file(OUT_PATH)
    print(f"[P3] Verdict={verdict} | checks={payload['checks']} | elapsed={time.time()-t0:.1f}s | sha256={digest}")


if __name__ == "__main__":
    main()
