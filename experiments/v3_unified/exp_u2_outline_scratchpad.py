"""Pre-registered Experiment U2: ETF Outline Core (+) Coordinate-Aligned Residual Scratchpad.

Direction B unified verification on NVIDIA CUDA GPU (N = 10 seeds per cell):
  - Part U2-A: Exact Part 2 P5b 8-moat DiamondMoat-D2 (Clean & Active-Nuisance):
      d_in=32, r=16, 8 L1-diamond moats, d_hid=64, 5L ReLU MLP [32,64,64,64,64,1],
      strictly 3-way disjoint n_tr=40,000 / n_few=400 / n_va=4,000,
      G9 source sign-accuracy >= 0.80, empirical JB <= 0.55.
      Compares ETF_Outline_Plus_Scratchpad (closed-form zero-data, zero-distillation
      MultiModelOutlineScratchpad: d_outline=32 + r_res=32 == 64) against:
        - Unaligned_Scratchpad (Haar O(r1) frame rotation ablation)
        - SingleCut_RepCore_Distill (exact P5b baseline, fixed Thm-4 null)
        - PurifyCore_k1 (Layer-1 oracle ceiling)
        - B1_only_k2 (single-source unpurified Layer-2 baseline)
        - PurifyCore_k2 (jointly-trained multi-task oracle upper bound)
        - Scratch (32D raw input baseline)
        - ETF_SingleModel_Scratchpad (diagnostic single-source compiled scratchpad)
      All readouts use identical [d_f, 64, 64, 1] architecture with full-tensor
      norm matching < 1e-6 across all 64D arms.
  - Part U2-B: GENUINE G = 6 Multi-Generation Re-Extraction + Procrustes Loop (N = 10 seeds):
      Starting from g = 0 compiled MultiModelOutlineScratchpad (d_in=32, r=4, d_hid=64,
      frozen gen-0 readout head): at each generation g = 0..5, train fresh M=3 child
      models on fresh independent tasks/data (warm-started from current ETF outline),
      re-extract U_hat^{(g+1)} via grassmann_proj_mean, compute REAL orthogonal Procrustes
      alignment Q*_g = procrustes_align_frame(U_hat^{(g)}, U_hat^{(g+1)}) (ZERO ground-truth
      U_0, ZERO injected known Q!), measure empirical delta_sub, residual-branch drift vs
      Theorem U3(3)'s bound, and frozen gen-0 readout FR for Aligned_Procrustes vs
      Unaligned_NoProcrustes. Legacy injected-Q check is kept strictly labeled as
      "algebraic_rotation_unit_check" outside the U2-B gate.

Strict JSON output (allow_nan=False) with zero personal paths.
"""

from __future__ import annotations

import copy
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
EXP_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
OUT_PATH = REPO_ROOT / "results" / "v3_unified" / "exp_u2_outline_scratchpad.json"

for _p in (str(SRC_DIR), str(EXP_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import small_matrix_rmt as smr  # noqa: E402
from small_matrix_rmt.programming import operators as prog_ops  # noqa: E402
import common  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_SEEDS = 10
D_IN = 32
R_CONCEPT = 16
D_HID = 64
R_RES = 32
W2_SVD_RANK = 24
N_TR = 40000
N_FEW = 400
N_VA = 4000
SRC_STEPS = 2800
SRC_BS = 512
SRC_LR = 4e-3
SRC_WD = 1e-3
READOUT_STEPS = 550
G_DRIFT = 6

ARMS: Tuple[str, ...] = (
    "ETF_Outline_Plus_Scratchpad",
    "Unaligned_Scratchpad",
    "SingleCut_RepCore_Distill",
    "PurifyCore_k1",
    "B1_only_k2",
    "PurifyCore_k2",
    "ETF_SingleModel_M1",
    "Scratch",
)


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


def _assert_three_way_disjoint(x_tr: np.ndarray, x_few: np.ndarray, x_va: np.ndarray) -> None:
    def _keys(arr: np.ndarray) -> set:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        return {hashlib.blake2b(a[i].tobytes(), digest_size=12).digest() for i in range(a.shape[0])}

    k_tr, k_few, k_va = _keys(x_tr), _keys(x_few), _keys(x_va)
    assert len(k_tr & k_few) == 0, "Split leakage between X_tr and X_few!"
    assert len(k_tr & k_va) == 0, "Split leakage between X_tr and X_va!"
    assert len(k_few & k_va) == 0, "Split leakage between X_few and X_va!"


def _train_mlp_mse(
    dims: Sequence[int],
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    steps: int = SRC_STEPS,
    batch_size: int = SRC_BS,
    lr: float = SRC_LR,
    wd: float = SRC_WD,
    seed: int = 0,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[nn.Module, List[float]]:
    _set_seed(seed)
    mdl = smr.SmallMLP(dims, activation="relu", bias=True).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd, fused=(DEVICE.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    n = int(x_tr.shape[0])
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 13)
    wt = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    is_multi = y_tr.ndim == 2 and y_tr.shape[1] > 1
    mdl.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), generator=gen, device=DEVICE)
        out = mdl(x_tr[idx])
        if not is_multi:
            loss = F.mse_loss(out.squeeze(-1), y_tr[idx])
        else:
            ls = (out - y_tr[idx]) ** 2
            loss = (ls * wt[None, :]).mean() if wt is not None else ls.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    mdl.eval()
    with torch.no_grad():
        lv = mdl(x_va)
        if not is_multi:
            accs = [float(((lv.squeeze(-1) > 0.0) == (y_va > 0.0)).float().mean().item())]
        else:
            accs = [float(((lv[:, h] > 0.0) == (y_va[:, h] > 0.0)).float().mean().item()) for h in range(y_va.shape[1])]
    return mdl.cpu(), accs


def _fit_frozen_head(
    feat_few: torch.Tensor,
    y_few: torch.Tensor,
    ref_head: Optional[nn.Module],
    seed: int,
    steps: int = READOUT_STEPS,
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor, float]:
    mu = feat_few.mean(dim=0, keepdim=True)
    sd = feat_few.std(dim=0, keepdim=True).clamp(min=1e-6)
    hf = (feat_few - mu) / sd
    d_f = int(hf.shape[1])
    _set_seed(seed + 800)
    head = smr.SmallMLP([d_f, 64, 64, 1], activation="relu", bias=True).to(DEVICE)
    norm_err = 0.0
    if ref_head is not None and d_f == int(ref_head.dims[0]):
        nm = smr.match_all_parameter_norms(head, ref_head, include_biases=False, include_norms=False, inplace=True)
        norm_err = float(nm["max_rel_diff"])
        assert norm_err < 1e-6, f"Head norm mismatch: {norm_err}"
    else:
        with torch.no_grad():
            for lin in head.linears:
                tn = math.sqrt(2.0 * float(lin.weight.shape[0]))
                cur = float(torch.linalg.norm(lin.weight.detach().double(), ord="fro").item())
                if cur > 1e-30:
                    lin.weight.mul_(tn / cur)
                    new_n = float(torch.linalg.norm(lin.weight.detach().double(), ord="fro").item())
                    norm_err = max(norm_err, abs(new_n - tn) / tn)
        assert norm_err < 1e-6, f"Scratch head norm mismatch: {norm_err}"

    opt = torch.optim.AdamW(head.parameters(), lr=4e-3, weight_decay=1e-3, fused=(DEVICE.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 813)
    n_f = int(hf.shape[0])
    head.train()
    for _ in range(steps):
        idx = torch.randint(0, n_f, (min(128, n_f),), generator=gen, device=DEVICE)
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(head(hf[idx]).squeeze(-1), y_few[idx]).backward()
        opt.step()
        sched.step()
    head.eval()
    return head, mu, sd, norm_err


def _eval_head(head: nn.Module, mu: torch.Tensor, sd: torch.Tensor, feat_va: torch.Tensor, y_va: torch.Tensor) -> float:
    hv = (feat_va - mu) / sd
    with torch.no_grad():
        return float(((head(hv).squeeze(-1) > 0.0) == (y_va > 0.5)).float().mean().item())


def _extract_k_feat(mdl: nn.Module, x: torch.Tensor, k: int) -> torch.Tensor:
    m_dev = mdl.to(DEVICE).eval()
    with torch.no_grad():
        h = x
        for i in range(k):
            h = F.relu(m_dev.linears[i](h))
    mdl.cpu()
    return h


def _run_u2a_cell(cell_name: str, with_nuis: bool) -> Dict[str, Any]:
    print(f"\n[U2-A] Running {cell_name} (N={N_SEEDS}, 8-moat DiamondMoat-D2, 3-way disjoint)...")
    raw_fr: Dict[str, List[float]] = {k: [] for k in ARMS}
    diag_rows: List[Dict[str, Any]] = []
    max_norm_err = 0.0
    src_accs_all: List[float] = []
    jb_list: List[float] = []

    for sd in range(N_SEEDS):
        ts = time.time()
        rng = np.random.default_rng((9100 if with_nuis else 9000) + sd)
        basis = _haar_ortho(D_IN, rng)
        u0 = basis[:R_CONCEPT, :]
        x_all = rng.standard_normal((N_TR + N_FEW + N_VA, D_IN)).astype(np.float32)
        _assert_three_way_disjoint(x_all[:N_TR], x_all[N_TR : N_TR + N_FEW], x_all[N_TR + N_FEW :])

        s = x_all.astype(np.float64) @ u0.T
        v = _zscore(np.column_stack([
            np.abs(np.abs(s[:, 2 * j]) + np.abs(s[:, 2 * j + 1]) - 1.25) - 0.55
            for j in range(8)
        ]))
        h8 = _hadamard(8)
        y_sh_c = [_zscore((v @ h8[r])[:, None]).ravel().astype(np.float32) for r in (1, 2, 3)]
        yb3 = ((v @ h8[4]) > 0.0).astype(np.float32)
        jb_va = common.empirical_joint_bayes(
            [(y_sh_c[0][N_TR + N_FEW :] > 0.0), (y_sh_c[1][N_TR + N_FEW :] > 0.0), (y_sh_c[2][N_TR + N_FEW :] > 0.0)],
            yb3[N_TR + N_FEW :],
        )
        assert jb_va <= 0.55, f"JB leakage in {cell_name} seed={sd}: {jb_va:.4f}"
        jb_list.append(float(jb_va))

        xt = torch.tensor(x_all[:N_TR], dtype=torch.float32, device=DEVICE)
        xf = torch.tensor(x_all[N_TR : N_TR + N_FEW], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(x_all[N_TR + N_FEW :], dtype=torch.float32, device=DEVICE)
        ybf = torch.tensor(yb3[N_TR : N_TR + N_FEW], dtype=torch.float32, device=DEVICE)
        ybv = torch.tensor(yb3[N_TR + N_FEW :], dtype=torch.float32, device=DEVICE)

        src_models: List[nn.Module] = []
        seed_src_accs: List[float] = []
        for m in range(3):
            if with_nuis:
                nm = basis[16 + m * 4 : 16 + (m + 1) * 4, :]
                sm = x_all.astype(np.float64) @ nm.T
                vn = _zscore(np.column_stack([
                    np.abs(np.abs(sm[:, 0]) + np.abs(sm[:, 1]) - 1.25) - 0.55,
                    np.abs(np.abs(sm[:, 2]) + np.abs(sm[:, 3]) - 1.25) - 0.55,
                ])).astype(np.float32)
                ym = np.column_stack([y_sh_c[m], vn]).astype(np.float32)
                od, wts = 3, [2.0, 0.25, 0.25]
            else:
                ym = y_sh_c[m]
                od, wts = 1, None
            mdl, accs = _train_mlp_mse(
                [D_IN, D_HID, D_HID, D_HID, D_HID, od],
                xt, torch.tensor(ym[:N_TR], dtype=torch.float32, device=DEVICE),
                xv, torch.tensor(ym[N_TR + N_FEW :], dtype=torch.float32, device=DEVICE),
                seed=sd * 20 + m + 1, weights=wts,
            )
            src_models.append(mdl)
            seed_src_accs.append(float(accs[0]))
            src_accs_all.append(float(accs[0]))

        ypc = np.column_stack(y_sh_c).astype(np.float32)
        mpc, pc_accs = _train_mlp_mse(
            [D_IN, D_HID, D_HID, D_HID, D_HID, 3],
            xt, torch.tensor(ypc[:N_TR], dtype=torch.float32, device=DEVICE),
            xv, torch.tensor(ypc[N_TR + N_FEW :], dtype=torch.float32, device=DEVICE),
            seed=sd * 20 + 9,
        )

        # 1) Closed-form Multi-Model ETF Outline (+) Pooled Residual Scratchpad (ZERO real data!)
        ex = smr.compile_multimodel_outline_scratchpad(
            src_models,
            d_hid=D_HID,
            r_res=R_RES,
            w2_svd_rank=W2_SVD_RANK,
            n_probes=4096,
            ridge_lam=1e-2,
            aligned=True,
            seed=sd,
        )
        m_al = ex["model"].to(DEVICE)
        u0_hat = np.asarray(ex["u0_hat"], dtype=np.float64)
        r_used = int(ex["r_used"])
        m_un = copy.deepcopy(ex["model"])
        m_un.apply_frame_rotation(
            _haar_ortho(r_used, np.random.default_rng(sd + 9991)),
            update_alignment=False,
        )
        m_un = m_un.to(DEVICE)
        w_core_etf = np.asarray(ex["w_core"], dtype=np.float64)
        ov_u0 = float(smr.subspace_overlap_u0(w_core_etf, u0, r=R_CONCEPT))
        core_geom = smr.compute_cone_metrics(w_core_etf, U0=u0_hat, n_z=2048, seed=sd)

        # 2) Apples-to-apples M=1 ablation through exact compile_multimodel_outline_scratchpad([m0]) path
        ex_m1 = smr.compile_multimodel_outline_scratchpad(
            [src_models[0]],
            d_hid=D_HID,
            r_res=R_RES,
            w2_svd_rank=W2_SVD_RANK,
            n_probes=4096,
            ridge_lam=1e-2,
            aligned=True,
            seed=sd,
        )
        m_sm = ex_m1["model"].to(DEVICE)

        # 3) Single-Cut RepCore-Distill (exact P5b baseline, fixed Thm-4 null)
        ref_dist = smr.SmallMLP([D_IN, D_HID, D_HID, D_HID, D_HID, 1], activation="relu", bias=True)
        rd = smr.repcore_distill(
            src_models, layer_k=2, template_model=ref_dist,
            steps=500, n_probes=6000, reg=2e-3, lr=3e-3,
            n_null=12, z_stop=2.5, seed=sd, device=DEVICE,
        )

        with torch.no_grad():
            f_al_f, f_al_v = m_al.encode(xf), m_al.encode(xv)
            f_un_f, f_un_v = m_un.encode(xf), m_un.encode(xv)
            f_sm_f, f_sm_v = m_sm.encode(xf), m_sm.encode(xv)

        # Shared norm-matched 64D reference readout
        _set_seed(sd * 100 + 800)
        ref_head = smr.SmallMLP([D_HID, 64, 64, 1], activation="relu", bias=True).to(DEVICE)

        feat_map = {
            "ETF_Outline_Plus_Scratchpad": (f_al_f, f_al_v),
            "Unaligned_Scratchpad": (f_un_f, f_un_v),
            "SingleCut_RepCore_Distill": (_extract_k_feat(rd["model"], xf, 2), _extract_k_feat(rd["model"], xv, 2)),
            "PurifyCore_k1": (_extract_k_feat(mpc, xf, 1), _extract_k_feat(mpc, xv, 1)),
            "B1_only_k2": (_extract_k_feat(src_models[0], xf, 2), _extract_k_feat(src_models[0], xv, 2)),
            "PurifyCore_k2": (_extract_k_feat(mpc, xf, 2), _extract_k_feat(mpc, xv, 2)),
            "ETF_SingleModel_M1": (f_sm_f, f_sm_v),
            "Scratch": (xf, xv),
        }

        seed_scores: Dict[str, float] = {}
        for arm in ARMS:
            ff, fv = feat_map[arm]
            hd, mu, sd_t, ne = _fit_frozen_head(ff, ybf, ref_head, seed=sd * 100)
            max_norm_err = max(max_norm_err, ne)
            acc = _eval_head(hd, mu, sd_t, fv, ybv)
            raw_fr[arm].append(acc)
            seed_scores[arm] = acc

        diag_rows.append({
            "seed": int(sd),
            "jb_va": float(jb_va),
            "src_accs_shared": seed_src_accs,
            "purify_core_src_accs": [float(v) for v in pc_accs],
            "r1_hat": int(ex["r_hat_raw"]),
            "r_used": r_used,
            "ov_U0_etf_outline": ov_u0,
            "w_core_kappa2": float(core_geom["kappa2_sub"]),
            "w_core_mu_dead": float(core_geom["mu_dead"]),
            "top_evals_res": [float(v) for v in list(ex.get("cca_evals", []))[:10]],
            "fr_by_arm": seed_scores,
        })
        print(
            f"  [{cell_name}] sd={sd} src_mean={np.mean(seed_src_accs):.3f} r_hat={ex['r_hat_raw']}(used={r_used}) ov={ov_u0:.3f} | "
            f"ETF+SP={seed_scores['ETF_Outline_Plus_Scratchpad']:.4f} "
            f"Unal={seed_scores['Unaligned_Scratchpad']:.4f} "
            f"SCut={seed_scores['SingleCut_RepCore_Distill']:.4f} "
            f"PCk1={seed_scores['PurifyCore_k1']:.4f} "
            f"B1k2={seed_scores['B1_only_k2']:.4f} "
            f"PCk2={seed_scores['PurifyCore_k2']:.4f} ({time.time() - ts:.1f}s)"
        )

    summaries = {a: common.summarize_array(raw_fr[a]) for a in ARMS}
    primary = raw_fr["ETF_Outline_Plus_Scratchpad"]
    tests = {
        f"ETF_SP_vs_{a}": common.paired_wilcoxon_stats(primary, raw_fr[a], direction=0)
        for a in ARMS if a != "ETF_Outline_Plus_Scratchpad"
    }
    mean_src = float(np.mean(src_accs_all))
    return {
        "cell": cell_name,
        "with_active_nuisance": bool(with_nuis),
        "g9_mean_src_acc": mean_src,
        "g9_pass": bool(mean_src >= 0.80),
        "max_jb_va": float(max(jb_list)),
        "max_norm_rel_err": float(max_norm_err),
        "scratch_norm_convention": "kaiming_sqrt_2_fan_out (d_f=32 cannot match 64D ref_head)",
        "m1_ablation_note": "ETF_SingleModel_M1 uses the exact M=1 path of compile_multimodel_outline_scratchpad([src_models[0]], ...).",
        "summaries": summaries,
        "tests_two_sided": tests,
        "raw_fr": raw_fr,
        "diagnostics": diag_rows,
    }


def _eval_gen0_res_branch(m0: smr.MultiModelOutlineScratchpad, s_in: torch.Tensor) -> torch.Tensor:
    """Evaluate frozen generation-0 residual scratchpad pathway h_res(s) strictly on concept coords s."""
    with torch.no_grad():
        h_res_sum: Optional[torch.Tensor] = None
        for m in range(m0.n_models):
            c1 = getattr(m0, f"c1_{m}")
            b1 = getattr(m0, f"b1_{m}")
            w2u = getattr(m0, f"w2u_{m}")
            w2v = getattr(m0, f"w2v_{m}")
            b2 = getattr(m0, f"b2_{m}")
            ap = getattr(m0, f"ap_{m}")
            mu = getattr(m0, f"mu_{m}")
            h1 = F.relu(F.linear(s_in, c1, b1))
            z2 = F.linear(F.linear(h1, w2v), w2u)
            if b2 is not None:
                z2 = z2 + b2
            h2 = F.relu(z2)
            h_proj = F.linear(h2 - mu, ap)
            h_res_sum = h_proj if h_res_sum is None else (h_res_sum + h_proj)
        assert h_res_sum is not None
        return h_res_sum / float(m0.n_models)


def _train_gen_children(
    u0_true: np.ndarray,
    w_core_init: Optional[np.ndarray],
    r_sub: int,
    seed: int,
    g_idx: int,
    n_tr: int = 8000,
    steps: int = 1000,
) -> List[nn.Module]:
    """Train M=3 fresh child models on fresh independent tasks/data & fresh orthogonal nuisances."""
    rng = np.random.default_rng(70000 + seed * 1000 + g_idx * 37)
    x_np = rng.standard_normal((n_tr, D_IN)).astype(np.float32)
    xt = torch.tensor(x_np, dtype=torch.float32, device=DEVICE)
    s_true = x_np.astype(np.float64) @ u0_true.T  # (N, r_sub)
    p_u = u0_true.T @ u0_true
    children: List[nn.Module] = []
    for m in range(3):
        # Fresh orthogonal nuisance basis V_nuis^{(g,m)} disjoint from U0
        raw_n = rng.standard_normal((4, D_IN))
        raw_n = raw_n - raw_n @ p_u
        q_n, _ = np.linalg.qr(raw_n.T)
        v_n = q_n.T[:4]
        nv = x_np.astype(np.float64) @ v_n.T
        rot_c = _haar_ortho(r_sub, rng)
        sr = s_true @ rot_c.T
        sig = _zscore((sr[:, 0] * sr[:, 1] + sr[:, 2] * sr[:, 3])[:, None]).ravel()
        nuis = _zscore((nv[:, 0] * nv[:, 1] + nv[:, 2] * nv[:, 3])[:, None]).ravel()
        y_np = _zscore((sig + 1.2 * nuis)[:, None]).ravel().astype(np.float32)
        yt = torch.tensor(y_np, dtype=torch.float32, device=DEVICE)

        _set_seed(seed * 1000 + g_idx * 20 + m + 11)
        mdl = smr.SmallMLP([D_IN, 32, 64, 64, 1], activation="relu", bias=False).to(DEVICE)
        if w_core_init is not None:
            with torch.no_grad():
                mdl.linears[0].weight.copy_(torch.tensor(w_core_init, dtype=torch.float32, device=DEVICE))
        opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=1e-2, fused=(DEVICE.type == "cuda"))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(seed * 1000 + g_idx * 20 + m + 77)
        for _ in range(steps):
            idx = torch.randint(0, n_tr, (512,), generator=gen, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(mdl(xt[idx]).squeeze(-1), yt[idx])
            loss.backward()
            opt.step()
            sched.step()
        mdl.eval()
        children.append(mdl.cpu())
    return children


def _run_algebraic_rotation_unit_check() -> Dict[str, Any]:
    """Former injected-Q float32 round-off check, strictly labeled as a unit check outside the U2-B gate."""
    drifts_al_all: List[List[float]] = []
    drifts_un_all: List[List[float]] = []
    for sd in range(N_SEEDS):
        rng = np.random.default_rng(7700 + sd)
        basis = _haar_ortho(D_IN, rng)
        u0 = basis[:4, :]
        x_all = rng.standard_normal((5000, D_IN)).astype(np.float32)
        s = x_all.astype(np.float64) @ u0.T
        v_moat = _zscore(np.column_stack([
            np.abs(np.abs(s[:, 0]) + np.abs(s[:, 1]) - 1.25) - 0.55,
            np.abs(np.abs(s[:, 2]) + np.abs(s[:, 3]) - 1.25) - 0.55,
        ]))
        y0_all = (v_moat[:, 0] + v_moat[:, 1]).astype(np.float32)
        xt = torch.tensor(x_all[:3500], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(x_all[4000:], dtype=torch.float32, device=DEVICE)
        t0_m, _ = _train_mlp_mse([D_IN, 32, 32, 32, 1], xt, torch.tensor(y0_all[:3500], device=DEVICE), xv, torch.tensor(y0_all[4000:], device=DEVICE), steps=800, batch_size=256, lr=3e-3, wd=1e-2, seed=sd)
        m_al = smr.compile_outline_scratchpad(t0_m, U_hat=u0, depth_k=2, aligned=True, include_layer1_complement=False, seed=sd, device=DEVICE)
        m_un = smr.compile_outline_scratchpad(t0_m, U_hat=u0, depth_k=2, aligned=False, include_layer1_complement=False, seed=sd, device=DEVICE)
        with torch.no_grad():
            f0_va = m_al.forward_trunk(xv).clone()
            denom = max(float(torch.linalg.norm(f0_va).item()), 1e-30)
        da_l, du_l = [], []
        for g in range(G_DRIFT):
            qg = _haar_ortho(4, np.random.default_rng(sd * 100 + g + 1))
            m_al.apply_frame_rotation(qg, update_alignment=True)
            m_un.apply_frame_rotation(qg, update_alignment=False)
            with torch.no_grad():
                da_l.append(float((torch.linalg.norm(m_al.forward_trunk(xv) - f0_va) / denom).item()))
                du_l.append(float((torch.linalg.norm(m_un.forward_trunk(xv) - f0_va) / denom).item()))
        drifts_al_all.append(da_l)
        drifts_un_all.append(du_l)
    return {
        "label": "algebraic_rotation_unit_check (injected known Q in float32; NOT empirical U2-B gate)",
        "n_seeds": N_SEEDS,
        "G": G_DRIFT,
        "aligned_max_drift_all_seeds_gens": float(max(max(r) for r in drifts_al_all)),
        "unaligned_drift_g6_mean": float(np.mean([r[-1] for r in drifts_un_all])),
    }


def _run_u2b_multigen_procrustes() -> Dict[str, Any]:
    """GENUINE G=6 Multi-Generation Re-Extraction + Orthogonal Procrustes Loop (zero U_0, zero injected Q)."""
    print(f"\n[U2-B] Running GENUINE G={G_DRIFT} Multi-Gen Re-Extraction + Procrustes Loop (N={N_SEEDS})...")
    r_sub = 4
    d_outline = D_HID - R_RES  # 32 >= 2*4=8

    drifts_res_al_all: List[List[float]] = []
    drifts_res_un_all: List[List[float]] = []
    drifts_core_al_all: List[List[float]] = []
    dsub_step_all: List[List[float]] = []
    dsub_dir_all: List[List[float]] = []
    dsub_chain_all: List[List[float]] = []
    dsub_sin_all: List[List[float]] = []
    bound_ratio_all: List[List[float]] = []
    ov_u0_all: List[List[float]] = []
    raw_rhat_all: List[List[int]] = []

    fr_res_gen0_al_all: List[List[float]] = []
    fr_res_gen0_un_all: List[List[float]] = []
    fr_full_gen0_al_all: List[List[float]] = []
    fr_full_gen0_un_all: List[List[float]] = []
    fr_res_g0_baseline: List[float] = []
    fr_full_g0_baseline: List[float] = []
    jb_list: List[float] = []

    for sd in range(N_SEEDS):
        ts = time.time()
        rng = np.random.default_rng(7700 + sd)
        basis = _haar_ortho(D_IN, rng)
        u0_true = basis[:r_sub, :]  # used ONLY to synthesize tasks & log diagnostic ov_u0
        x_eval_all = rng.standard_normal((4500, D_IN)).astype(np.float32)
        xf_np, xv_np = x_eval_all[:500], x_eval_all[500:]
        _assert_three_way_disjoint(x_eval_all[:500], x_eval_all[500:1000], x_eval_all[1000:])
        s_ev = x_eval_all.astype(np.float64) @ u0_true.T
        v_moat = _zscore(np.column_stack([
            np.abs(np.abs(s_ev[:, 0]) + np.abs(s_ev[:, 1]) - 1.25) - 0.55,
            np.abs(np.abs(s_ev[:, 2]) + np.abs(s_ev[:, 3]) - 1.25) - 0.55,
        ]))
        y_b3 = ((v_moat[:, 0] - v_moat[:, 1]) > 0.0).astype(np.float32)
        jb_va = common.empirical_joint_bayes([((v_moat[500:, 0] + v_moat[500:, 1]) > 0.0)], y_b3[500:])
        assert jb_va <= 0.55, f"U2-B JB leakage: {jb_va:.4f}"
        jb_list.append(float(jb_va))

        xf = torch.tensor(xf_np, dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(xv_np, dtype=torch.float32, device=DEVICE)
        ybf = torch.tensor(y_b3[:500], dtype=torch.float32, device=DEVICE)
        ybv = torch.tensor(y_b3[500:], dtype=torch.float32, device=DEVICE)

        # Generation g=0: train M=3 children -> extract U_hat^{(0)} via grassmann_proj_mean -> compile ETF outline + residual scratchpad (NO u0_true!)
        ch0 = _train_gen_children(u0_true, w_core_init=None, r_sub=r_sub, seed=sd, g_idx=0)
        pm0 = smr.grassmann_proj_mean(ch0, r_list="energy95", r_out=r_sub, use_deflated_null=False, seed=sd * 100)
        ex0 = smr.compile_multimodel_outline_scratchpad(
            ch0, d_hid=D_HID, r_res=R_RES, w2_svd_rank=W2_SVD_RANK,
            n_probes=4096, ridge_lam=1e-2, aligned=True,
            r_out_fallback=r_sub, seed=sd * 100, device=DEVICE,
        )
        m0 = ex0["model"].to(DEVICE)
        u_hat_0 = np.asarray(ex0["u0_hat"], dtype=np.float64)
        if u_hat_0.shape[0] != r_sub:
            # Build exact r_sub=4 compiled scratchpad around pm0['U0_hat'] (still ZERO ground-truth U_0!)
            u_hat_0 = np.asarray(pm0["U0_hat"], dtype=np.float64)
            w_c0, d_e0, _ = prog_ops._build_antithetic_etf_and_decoder(
                u_hat_0, d_core=d_outline, target_norm="kaiming", seed=sd * 100 + 11
            )
            rng_p0 = np.random.default_rng(sd * 100 + 101)
            s_pr = rng_p0.standard_normal((4096, r_sub))
            h1_e = np.maximum((s_pr @ u_hat_0) @ w_c0.T, 0.0)
            h1_c = h1_e - h1_e.mean(axis=0, keepdims=True)
            u_b1, s_b1, _ = np.linalg.svd(h1_c, full_matrices=False)
            b1_b = u_b1[:, (s_b1 * s_b1) > (1e-4 * s_b1[0] * s_b1[0])]
            c1_l, b1_l, w2u_l, w2v_l, b2_l, h2r_l, h2p_l, mu_l = [], [], [], [], [], [], [], []
            for mdl in ch0:
                w1 = mdl.linears[0].weight.detach().double().cpu().numpy()
                w2 = mdl.linears[1].weight.detach().double().cpu().numpy()
                c1 = w1 @ u_hat_0.T
                uw, svw, vtw = np.linalg.svd(w2, full_matrices=False)
                rk = min(W2_SVD_RANK, len(svw))
                w2u = uw[:, :rk] * np.sqrt(svw[:rk])[None, :]
                w2v = np.sqrt(svw[:rk])[:, None] * vtw[:rk, :]
                h2 = np.maximum(np.maximum(s_pr @ c1.T, 0.0) @ (w2u @ w2v).T, 0.0)
                mu = h2.mean(axis=0)
                h2c = h2 - mu[None, :]
                c1_l.append(c1); b1_l.append(None); w2u_l.append(w2u); w2v_l.append(w2v); b2_l.append(None)
                h2r_l.append(h2c); h2p_l.append(h2c - b1_b @ (b1_b.T @ h2c)); mu_l.append(mu)
            cca = smr.repcore_maxvar_cca(h2p_l, reg=1e-3, return_functions=True)
            r_use = min(R_RES, int(cca["psi"].shape[1]))
            psi_t = cca["psi"][:, :r_use] * np.sqrt(np.clip(cca["evals"][:r_use], 0.0, 1.0))[None, :]
            if r_use < R_RES:
                psi_t = np.hstack([psi_t, np.zeros((4096, R_RES - r_use))])
            ap_l = [np.linalg.solve((h2c.T @ h2c) / 4096.0 + 1e-2 * np.eye(h2c.shape[1]), (h2c.T @ psi_t) / 4096.0).T for h2c in h2r_l]
            m0 = smr.MultiModelOutlineScratchpad(
                u0_hat=u_hat_0, w_core=w_c0, d_etf=d_e0,
                c1_list=c1_l, b1_list=b1_l, w2_u_list=w2u_l, w2_v_list=w2v_l,
                b2_list=b2_l, a_proj_list=ap_l, mu_list=mu_l,
                d_hid=D_HID, r_res=R_RES, aligned=True, device=DEVICE,
            ).to(DEVICE)
            ex0 = {"w_core": w_c0, "d_etf": d_e0, "u0_hat": u_hat_0, "r_hat_raw": int(pm0["r_hat"])}

        w_core_prev = np.asarray(ex0["w_core"], dtype=np.float64)
        u_hat_prev = u_hat_0.copy()
        q_cum = np.eye(r_sub, dtype=np.float64)

        with torch.no_grad():
            enc0_f = m0.encode(xf)
            enc0_v = m0.encode(xv)
            h_core_0_v = enc0_v[:, :d_outline].clone()
            h_res_0_f = enc0_f[:, d_outline:].clone()
            h_res_0_v = enc0_v[:, d_outline:].clone()
            s0_v = F.linear(h_core_0_v, m0.d_etf)
            denom_res = max(float(torch.linalg.norm(h_res_0_v).item()), 1e-30)
            denom_core = max(float(torch.linalg.norm(h_core_0_v).item()), 1e-30)
            norm_xv = max(float(torch.linalg.norm(xv.double()).item()), 1e-30)

        # Closed-form analytic Lipschitz upper bound L_res of frozen gen-0 h_res(s) (ReLU is 1-Lipschitz!)
        l_res_analytic = 0.0
        for m_i in range(m0.n_models):
            s_c1 = float(torch.linalg.matrix_norm(getattr(m0, f"c1_{m_i}").double(), ord=2).item())
            s_w2u = float(torch.linalg.matrix_norm(getattr(m0, f"w2u_{m_i}").double(), ord=2).item())
            s_w2v = float(torch.linalg.matrix_norm(getattr(m0, f"w2v_{m_i}").double(), ord=2).item())
            s_ap = float(torch.linalg.matrix_norm(getattr(m0, f"ap_{m_i}").double(), ord=2).item())
            l_res_analytic += s_ap * s_w2u * s_w2v * s_c1
        l_res_analytic /= float(m0.n_models)
        # Also keep empirical secant probe strictly as a diagnostic (never used inside the analytic bound!)
        with torch.no_grad():
            eps_s = torch.randn_like(s0_v) * 0.05
            ds_norm = max(float(torch.linalg.norm(eps_s).item()), 1e-30)
            dh_eps = _eval_gen0_res_branch(m0, s0_v + eps_s) - h_res_0_v
            l_res_emp = float(torch.linalg.norm(dh_eps).item()) / ds_norm

        hd_res0, mur0, sdr0, _ = _fit_frozen_head(h_res_0_f, ybf, ref_head=None, seed=sd * 50 + 1, steps=450)
        hd_full0, muf0, sdf0, _ = _fit_frozen_head(enc0_f, ybf, ref_head=None, seed=sd * 50 + 2, steps=450)
        fr_res_g0_baseline.append(_eval_head(hd_res0, mur0, sdr0, h_res_0_v, ybv))
        fr_full_g0_baseline.append(_eval_head(hd_full0, muf0, sdf0, enc0_v, ybv))

        dr_al, dr_un, dc_al = [], [], []
        ds_st, ds_di, ds_ch, ds_sn, br_l, ov_l, rh_l = [], [], [], [], [], [], []
        fr_ra, fr_ru, fr_fa, fr_fu = [], [], [], []

        for g in range(G_DRIFT):
            # Train fresh M=3 child models warm-started from current generation's compiled ETF outline
            ch_g = _train_gen_children(u0_true, w_core_init=w_core_prev, r_sub=r_sub, seed=sd, g_idx=g + 1)
            # Re-extract U_hat^{(g+1)} strictly from child weights via grassmann_proj_mean (NO ground-truth U_0!)
            pm_g = smr.grassmann_proj_mean(ch_g, r_list="energy95", r_out=r_sub, use_deflated_null=False, seed=sd * 100 + g + 1)
            u_hat_new = np.asarray(pm_g["U0_hat"], dtype=np.float64)
            rh_l.append(int(pm_g["r_hat"]))
            ov_l.append(float(smr.subspace_overlap_u0(u_hat_new, u0_true, r=r_sub)))

            # Build generation (g+1)'s exact antithetic ETF outline core (no U_0, no injected Q!)
            w_core_new, d_etf_new, _ = prog_ops._build_antithetic_etf_and_decoder(
                u_hat_new, d_core=d_outline, target_norm="kaiming", seed=sd * 100 + g + 11
            )

            # REAL orthogonal Procrustes alignment (NO ground-truth U_0, NO known Q!)
            q_step, dsub_step = smr.procrustes_align_frame(u_hat_prev, u_hat_new)
            _, dsub_dir = smr.procrustes_align_frame(u_hat_0, u_hat_new)
            q_cum = q_cum @ q_step
            dsub_chain = float(np.linalg.norm(q_cum @ u_hat_new - u_hat_0, ord="fro"))
            sv_ov = np.linalg.svd(u_hat_0 @ u_hat_new.T, compute_uv=False)
            dsub_sin = float(math.sqrt(max(0.0, 1.0 - min(1.0, float(np.min(sv_ov))) ** 2)))

            # Re-encoded coords s_new = D_etf^{(g+1)} ReLU(W_core^{(g+1)} X_va)
            wt_c = torch.tensor(w_core_new, dtype=torch.float32, device=DEVICE)
            dt_c = torch.tensor(d_etf_new, dtype=torch.float32, device=DEVICE)
            qc_t = torch.tensor(q_cum, dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                h_core_new = F.relu(F.linear(xv, wt_c))
                s_new = F.linear(h_core_new, dt_c)
                s_al = F.linear(s_new, qc_t)
                h_res_al = _eval_gen0_res_branch(m0, s_al)
                h_res_un = _eval_gen0_res_branch(m0, s_new)
                d_res_al = float((torch.linalg.norm(h_res_al - h_res_0_v) / denom_res).item())
                d_res_un = float((torch.linalg.norm(h_res_un - h_res_0_v) / denom_res).item())
                d_core_al = float((torch.linalg.norm(h_core_new - h_core_0_v) / denom_core).item())

                # Strictly non-circular closed-form Theorem U3(3) bound using analytic operator-norm L_res:
                # ||h_res(s_al) - h_res(s_0)||_F <= L_res_analytic * sqrt(2*r_1) * sin(theta_max) * ||X_va||_F
                thm_bound = l_res_analytic * math.sqrt(2.0 * float(r_sub)) * max(dsub_sin, 1e-12) * norm_xv
                b_ratio = float(torch.linalg.norm(h_res_al - h_res_0_v).item()) / max(thm_bound, 1e-12)

                enc_full_al = torch.cat([h_core_new, h_res_al], dim=-1)
                enc_full_un = torch.cat([h_core_new, h_res_un], dim=-1)

            dr_al.append(d_res_al)
            dr_un.append(d_res_un)
            dc_al.append(d_core_al)
            ds_st.append(float(dsub_step))
            ds_di.append(float(dsub_dir))
            ds_ch.append(dsub_chain)
            ds_sn.append(dsub_sin)
            br_l.append(b_ratio)

            fr_ra.append(_eval_head(hd_res0, mur0, sdr0, h_res_al, ybv))
            fr_ru.append(_eval_head(hd_res0, mur0, sdr0, h_res_un, ybv))
            fr_fa.append(_eval_head(hd_full0, muf0, sdf0, enc_full_al, ybv))
            fr_fu.append(_eval_head(hd_full0, muf0, sdf0, enc_full_un, ybv))

            u_hat_prev = u_hat_new
            w_core_prev = w_core_new

        drifts_res_al_all.append(dr_al)
        drifts_res_un_all.append(dr_un)
        drifts_core_al_all.append(dc_al)
        dsub_step_all.append(ds_st)
        dsub_dir_all.append(ds_di)
        dsub_chain_all.append(ds_ch)
        dsub_sin_all.append(ds_sn)
        bound_ratio_all.append(br_l)
        ov_u0_all.append(ov_l)
        raw_rhat_all.append(rh_l)
        fr_res_gen0_al_all.append(fr_ra)
        fr_res_gen0_un_all.append(fr_ru)
        fr_full_gen0_al_all.append(fr_fa)
        fr_full_gen0_un_all.append(fr_fu)

        print(
            f"  [U2-B] sd={sd} ov_g6={ov_l[-1]:.3f} dsub(dir={ds_di[-1]:.3f}, ch={ds_ch[-1]:.3f}) "
            f"res_drift: Al={dr_al[-1]:.3f} vs Un={dr_un[-1]:.3f} (core={dc_al[-1]:.2f}) | "
            f"FR_res(g0): {fr_res_g0_baseline[-1]:.3f} -> Al={fr_ra[-1]:.3f} vs Un={fr_ru[-1]:.3f} | "
            f"bnd_ratio_max={max(br_l):.3f} ({time.time() - ts:.1f}s)"
        )

    alg_unit = _run_algebraic_rotation_unit_check()

    dr_al_g6 = [r[-1] for r in drifts_res_al_all]
    dr_un_g6 = [r[-1] for r in drifts_res_un_all]
    fr_ra_g6 = [r[-1] for r in fr_res_gen0_al_all]
    fr_ru_g6 = [r[-1] for r in fr_res_gen0_un_all]
    fr_fa_g6 = [r[-1] for r in fr_full_gen0_al_all]
    fr_fu_g6 = [r[-1] for r in fr_full_gen0_un_all]

    t_drift = common.paired_wilcoxon_stats(dr_al_g6, dr_un_g6, direction=0)
    t_fr_res = common.paired_wilcoxon_stats(fr_ra_g6, fr_ru_g6, direction=0)
    t_fr_full = common.paired_wilcoxon_stats(fr_fa_g6, fr_fu_g6, direction=0)

    max_bound_ratio = float(max(max(r) for r in bound_ratio_all))
    mean_dsub_dir_g6 = float(np.mean([r[-1] for r in dsub_dir_all]))
    mean_dsub_chain_g6 = float(np.mean([r[-1] for r in dsub_chain_all]))

    print(
        f"  [U2-B SUMMARY] dsub_dir_g6={mean_dsub_dir_g6:.4f} dsub_chain_g6={mean_dsub_chain_g6:.4f} "
        f"| res_drift g6: Al={np.mean(dr_al_g6):.4f} vs Un={np.mean(dr_un_g6):.4f} (p2={t_drift['p_paired']:.5f}) "
        f"| FR_res(g0) g6: Al={np.mean(fr_ra_g6):.4f} vs Un={np.mean(fr_ru_g6):.4f} (p2={t_fr_res['p_paired']:.5f}) "
        f"| FR_full(g0) g6: Al={np.mean(fr_fa_g6):.4f} vs Un={np.mean(fr_fu_g6):.4f} "
        f"| max_thm_bound_ratio={max_bound_ratio:.3f} | alg_unit_max_drift={alg_unit['aligned_max_drift_all_seeds_gens']:.2e}"
    )

    return {
        "protocol": "Genuine G=6 re-extraction + orthogonal Procrustes loop (fresh M=3 children/data/nuisances each gen; ZERO ground-truth U_0, ZERO injected known Q)",
        "n_seeds": N_SEEDS,
        "G": G_DRIFT,
        "r_concept": r_sub,
        "max_jb_va": float(max(jb_list)),
        "fr_res_g0_baseline_mean": float(np.mean(fr_res_g0_baseline)),
        "fr_full_g0_baseline_mean": float(np.mean(fr_full_g0_baseline)),
        "dsub_step_per_gen_mean": [float(np.mean([r[g] for r in dsub_step_all])) for g in range(G_DRIFT)],
        "dsub_dir_per_gen_mean": [float(np.mean([r[g] for r in dsub_dir_all])) for g in range(G_DRIFT)],
        "dsub_chain_per_gen_mean": [float(np.mean([r[g] for r in dsub_chain_all])) for g in range(G_DRIFT)],
        "dsub_sin_per_gen_mean": [float(np.mean([r[g] for r in dsub_sin_all])) for g in range(G_DRIFT)],
        "sqrt_r1_dsub_sin_per_gen_mean": [float(math.sqrt(r_sub) * np.mean([r[g] for r in dsub_sin_all])) for g in range(G_DRIFT)],
        "ov_u0_true_diag_per_gen_mean": [float(np.mean([r[g] for r in ov_u0_all])) for g in range(G_DRIFT)],
        "aligned_res_drift_per_gen_mean": [float(np.mean([r[g] for r in drifts_res_al_all])) for g in range(G_DRIFT)],
        "unaligned_res_drift_per_gen_mean": [float(np.mean([r[g] for r in drifts_res_un_all])) for g in range(G_DRIFT)],
        "aligned_core_drift_per_gen_mean": [float(np.mean([r[g] for r in drifts_core_al_all])) for g in range(G_DRIFT)],
        "max_theorem_u3_3_bound_ratio": max_bound_ratio,
        "aligned_fr_res_gen0_head_per_gen_mean": [float(np.mean([r[g] for r in fr_res_gen0_al_all])) for g in range(G_DRIFT)],
        "unaligned_fr_res_gen0_head_per_gen_mean": [float(np.mean([r[g] for r in fr_res_gen0_un_all])) for g in range(G_DRIFT)],
        "aligned_fr_full_gen0_head_per_gen_mean": [float(np.mean([r[g] for r in fr_full_gen0_al_all])) for g in range(G_DRIFT)],
        "unaligned_fr_full_gen0_head_per_gen_mean": [float(np.mean([r[g] for r in fr_full_gen0_un_all])) for g in range(G_DRIFT)],
        "tests_two_sided": {
            "res_drift_g6_aligned_vs_unaligned": t_drift,
            "fr_res_gen0_head_g6_aligned_vs_unaligned": t_fr_res,
            "fr_full_gen0_head_g6_aligned_vs_unaligned": t_fr_full,
        },
        "algebraic_rotation_unit_check": alg_unit,
        "raw_dsub_step": dsub_step_all,
        "raw_dsub_dir": dsub_dir_all,
        "raw_dsub_chain": dsub_chain_all,
        "raw_dsub_sin": dsub_sin_all,
        "raw_res_drifts_aligned": drifts_res_al_all,
        "raw_res_drifts_unaligned": drifts_res_un_all,
        "raw_core_drifts_aligned": drifts_core_al_all,
        "raw_bound_ratios": bound_ratio_all,
        "raw_ov_u0_true_diag": ov_u0_all,
        "raw_rhat": raw_rhat_all,
        "raw_fr_res_gen0_aligned": fr_res_gen0_al_all,
        "raw_fr_res_gen0_unaligned": fr_res_gen0_un_all,
        "raw_fr_full_gen0_aligned": fr_full_gen0_al_all,
        "raw_fr_full_gen0_unaligned": fr_full_gen0_un_all,
    }


def _check_u2_gates(clean: Dict[str, Any], nuis: Dict[str, Any], drift: Dict[str, Any]) -> Dict[str, Any]:
    def _cell_ok(cell: Dict[str, Any], b1_thr: float) -> Tuple[bool, List[str]]:
        t = cell["tests_two_sided"]
        reqs = [
            ("SingleCut_RepCore_Distill", 0.040),
            ("Unaligned_Scratchpad", 0.060),
            ("PurifyCore_k1", 0.015),
            ("B1_only_k2", b1_thr),
            ("Scratch", 0.090),
        ]
        ok = True
        kills: List[str] = []
        for arm, thr in reqs:
            tr = t[f"ETF_SP_vs_{arm}"]
            if not (tr["diff_mean"] >= thr and tr["p_paired"] < 0.01):
                ok = False
            if arm != "Scratch" and (tr["diff_mean"] <= 0.0 or tr["p_paired"] >= 0.05):
                kills.append(f"{cell['cell']}:vs_{arm}_not_beaten")
        return ok and bool(cell["g9_pass"]), kills

    ok_clean, k_clean = _cell_ok(clean, 0.015)
    ok_nuis, k_nuis = _cell_ok(nuis, 0.030)

    td = drift["tests_two_sided"]
    al_drift_g6 = float(drift["aligned_res_drift_per_gen_mean"][-1])
    un_drift_g6 = float(drift["unaligned_res_drift_per_gen_mean"][-1])
    ok_drift = (
        al_drift_g6 < un_drift_g6
        and al_drift_g6 <= 0.50
        and un_drift_g6 >= 0.50
        and td["res_drift_g6_aligned_vs_unaligned"]["p_paired"] < 0.005
        and td["fr_res_gen0_head_g6_aligned_vs_unaligned"]["diff_mean"] >= 0.05
        and td["fr_res_gen0_head_g6_aligned_vs_unaligned"]["p_paired"] < 0.005
        and drift["max_theorem_u3_3_bound_ratio"] <= 1.0001
    )
    kills = k_clean + k_nuis
    if td["res_drift_g6_aligned_vs_unaligned"]["diff_mean"] >= 0.0 or td["res_drift_g6_aligned_vs_unaligned"]["p_paired"] >= 0.05:
        kills.append("U2B:aligned_not_lower_drift_than_unaligned")

    if len(kills) > 0:
        verdict = "REFUTED"
    elif ok_clean and ok_nuis and ok_drift:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    return {
        "verdict": verdict,
        "kill_triggered": len(kills) > 0,
        "kill_reasons": kills,
        "checks": {
            "clean_diamond_moat_d2": bool(ok_clean),
            "nuis_diamond_moat_d2": bool(ok_nuis),
            "multigen_g6_genuine_procrustes": bool(ok_drift),
        },
    }


def _apply_holm_u2(clean: Dict[str, Any], nuis: Dict[str, Any], drift: Dict[str, Any]) -> Dict[str, Any]:
    p_map: Dict[str, float] = {}
    for prefix, tdict in (("clean", clean["tests_two_sided"]), ("nuis", nuis["tests_two_sided"]), ("u2b", drift["tests_two_sided"])):
        for k, rec in tdict.items():
            p_map[f"{prefix}.{k}"] = rec["p_paired"]
    adj = common.holm_bonferroni(p_map)
    for prefix, tdict in (("clean", clean["tests_two_sided"]), ("nuis", nuis["tests_two_sided"]), ("u2b", drift["tests_two_sided"])):
        for k, rec in tdict.items():
            rec["p_holm"] = adj[f"{prefix}.{k}"]
    return {
        "n_tests_total": len(adj),
        "n_p_holm_lt_0.05": sum(1 for v in adj.values() if v is not None and v < 0.05),
        "n_p_holm_lt_0.01": sum(1 for v in adj.values() if v is not None and v < 0.01),
        "adjusted_p_values": adj,
    }


def main() -> None:
    t0 = time.time()
    print(f"=== Experiment U2: ETF Outline (+) Residual Scratchpad on {DEVICE} (N={N_SEEDS}) | smr v{smr.__version__} ===")

    clean = _run_u2a_cell("Clean_DiamondMoat_D2", with_nuis=False)
    nuis = _run_u2a_cell("Nuis_DiamondMoat_D2", with_nuis=True)
    drift = _run_u2b_multigen_procrustes()
    holm_info = _apply_holm_u2(clean, nuis, drift)
    gate = _check_u2_gates(clean, nuis, drift)

    print(f"\n[U2] Verdict={gate['verdict']} | checks={gate['checks']} | Holm={holm_info['n_p_holm_lt_0.05']}/{holm_info['n_tests_total']}<0.05 | kills={gate['kill_reasons']} | elapsed={time.time() - t0:.1f}s")
    payload = {
        "criterion": "U2",
        "title": "ETF Outline Core (+) Coordinate-Aligned Layered Residual Scratchpad (8-Moat DiamondMoat-D2 + Genuine G=6 Procrustes Loop)",
        "verdict": gate["verdict"],
        "kill_triggered": gate["kill_triggered"],
        "kill_reasons": gate["kill_reasons"],
        "checks": gate["checks"],
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "small_matrix_rmt_version": smr.__version__,
        "elapsed_sec": float(time.time() - t0),
        "meta": {
            "n_seeds": N_SEEDS,
            "d_in": D_IN,
            "r_concept": R_CONCEPT,
            "d_hid": D_HID,
            "r_res": R_RES,
            "w2_svd_rank": W2_SVD_RANK,
            "n_tr": N_TR,
            "n_few": N_FEW,
            "n_va": N_VA,
            "three_way_disjoint_verified": True,
            "max_norm_rel_err": float(max(clean["max_norm_rel_err"], nuis["max_norm_rel_err"])),
            "scratch_norm_convention": "kaiming_sqrt_2_fan_out (d_f=32 cannot match 64D ref_head)",
        },
        "holm_bonferroni_all_u2": holm_info,
        "U2A_Clean_DiamondMoat_D2": clean,
        "U2A_Nuis_DiamondMoat_D2": nuis,
        "U2B_MultiGen_G6_Procrustes": drift,
    }
    common.save_json_strict(str(OUT_PATH), payload)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
