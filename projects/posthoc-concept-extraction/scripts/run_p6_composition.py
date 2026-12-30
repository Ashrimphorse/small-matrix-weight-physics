"""Stage 2 Experiment P6: Zero-Retraining Weight-Space Composition (Pillar 4).

Archival Stage 2 provenance script (originally executed under ce_operators /
small_matrix_rmt; packaged standalone as concept_extraction v0.1.0 in ../src/).

100% domain-neutral pure mathematical benchmark (N=10 independent seeds per cell):
  - (6a) Regime I (d=32, r=4, M in {2, 4}): end-to-end GrassmannCore-extracted &
         exact orthogonal cores comparing DirectSum_2r vs DirectSum_r (half-cone
         ablation), Rotated_Ortho_Q (ReLU coordinate-mixing penalty), TaskArith,
         single-core (CoreA_Only / CoreB_Only), and Scratch on individual unseen
         tasks B_3^(a) AND zero-leakage cross-concept B^(AxB) (JB <= 0.55).
  - (6b-A) Regime II-A Linear Residual-Stream Matched-Filter (d=16, r=4,
           M in {4, 6, 8, 12} -> rho in {1.0, 1.5, 2.0, 3.0}): ETF-Comp vs
           Iso-C(clean), Iso-C(TA), RandOrtho-Comp, NaiveTA_eq, NaiveTA_het
           (scales in [0.5..1.6]) across Sparse(1), Pairwise(2), Dense(M), and
           cross-concept B^(AxB) (k=2 & dense_M), reporting mean, std, worst-case
           min accuracy across all M cores, empirical vs theoretical SNR_lin^ETF,
           and paired Wilcoxon p-values.
  - (6b-B) Regime II-B Frozen ReLU Layer-1 Trunk (rho in {1.0, 1.5, 2.0, 3.0})
           with BOTH zero-retraining matched-filter heads (incl. ReLU b=-1 trap
           check) AND lightweight trained readouts on frozen ReLU(W_comp x), plus
           small_matrix_rmt diagnostic fingerprint (kappa_2, M1, M2) closing the
           loop with v0.1.1 Law 1.

Outputs: results/stage2a/p6_composition.json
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
OUT_PATH = RESULTS_DIR / "p6_composition.json"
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


def _task_q_src(s: np.ndarray) -> np.ndarray:
    return ((s[:, 0] * s[:, 1] + s[:, 2] * s[:, 3]) > 0.0).astype(np.float32)


def _task_q_src2(s: np.ndarray) -> np.ndarray:
    return ((s[:, 0] * s[:, 2] + s[:, 1] * s[:, 3]) > 0.0).astype(np.float32)


def _task_q_b3(s: np.ndarray) -> np.ndarray:
    return ((s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 + s[:, 3] ** 2) > 0.0).astype(np.float32)


def _paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    da = np.asarray(a, dtype=np.float64)
    db = np.asarray(b, dtype=np.float64)
    diff = da - db
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "median_diff": 0.0, "p_two_sided": 1.0, "p_greater": 1.0}
    w_two = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    w_gt = stats.wilcoxon(diff, alternative="greater", zero_method="wilcox")
    return {
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "p_two_sided": float(w_two.pvalue),
        "p_greater": float(w_gt.pvalue),
    }


def _train_frozen_l1_readout(
    W1: np.ndarray,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    ref_norms: Dict[str, float],
    d_hid: int = 32,
    freeze_l1: bool = True,
    steps: int = 550,
    batch_size: int = 128,
    lr: float = 4e-3,
    wd: float = 1e-3,
    seed: int = 0,
) -> Tuple[float, float]:
    """Train lightweight 2-hidden-layer readout on top of W1 (G10(1) full-tensor norm matched)."""
    d_in = X_tr.shape[1]
    _set_seed(seed)
    mdl = smr.SmallMLP([d_in, d_hid, d_hid, 1], activation="relu", bias=True)
    if freeze_l1:
        with torch.no_grad():
            mdl.linears[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
            if mdl.linears[0].bias is not None:
                mdl.linears[0].bias.zero_()
        # Preserve exact zero bias on L1 while matching all trainable linear weight norms
        t_norms = {k: v for k, v in ref_norms.items() if k != "linears.0.bias"}
        nm = ce.full_tensor_norm_match(mdl, t_norms, inplace=True, tol=1e-6, strict=True)
        max_err = nm["max_rel_err"]
        for p in mdl.linears[0].parameters():
            p.requires_grad = False
    else:
        nm = ce.full_tensor_norm_match(mdl, ref_norms, inplace=True, tol=1e-6, strict=True)
        max_err = nm["max_rel_err"]

    mdl = mdl.to(DEVICE)
    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    n = X_tr.shape[0]
    bs = min(batch_size, n)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 17)
    mdl.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen, device=DEVICE)
        loss = F.binary_cross_entropy_with_logits(mdl(X_tr[idx]).squeeze(-1), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    mdl.eval()
    with torch.no_grad():
        acc = float(((mdl(X_va).squeeze(-1) > 0.0).float() == y_va).float().mean().item())
    return acc, max_err


def _train_source_l1_model(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    d_in: int = 32,
    d_hid: int = 32,
    steps: int = 900,
    lr: float = 3e-3,
    wd: float = 1e-3,
    seed: int = 0,
) -> Tuple[nn.Module, float]:
    _set_seed(seed)
    mdl = smr.SmallMLP([d_in, d_hid, d_hid, 1], activation="relu", bias=True).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    n = X_tr.shape[0]
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 7)
    mdl.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (256,), generator=gen, device=DEVICE)
        loss = F.binary_cross_entropy_with_logits(mdl(X_tr[idx]).squeeze(-1), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    mdl.eval()
    with torch.no_grad():
        acc = float(((mdl(X_va).squeeze(-1) > 0.0).float() == y_va).float().mean().item())
    return mdl.cpu(), acc


# ---------------------------------------------------------------------------
# (6a) Regime I: Coordinate-Disjoint Antithetic Direct-Sum (d=32, r=4, M in {2,4})
# ---------------------------------------------------------------------------


def run_regime_1(seeds: Sequence[int]) -> Dict[str, Any]:
    d = 32
    r = 4
    n_tr = 12000
    n_va = 3000
    n_few = 320
    out: Dict[str, Any] = {}

    for M in (2, 4):
        methods = ["DirectSum_2r", "DirectSum_r", "Rotated_Ortho_Q", "TaskArith", "Core0_Only", "Core1_Only", "Scratch"]
        task_names = ["b3_mean", "b3_min", "cross_AxB"] + [f"b3_core{a}" for a in range(M)]
        recs: Dict[str, Dict[str, List[float]]] = {
            mt: {tn: [] for tn in task_names} for mt in methods
        }
        src_accs_all: List[float] = []
        ext_ovs: List[float] = []
        jbs_ind: List[float] = []
        jbs_cross: List[float] = []
        max_norm_err = 0.0

        for sd in seeds:
            rng = np.random.default_rng(6000 + 100 * M + sd)
            basis = _haar_ortho(d, rng)
            U_true = [basis[a * r : (a + 1) * r, :] for a in range(M)]
            X = rng.standard_normal((n_tr + n_va, d))
            xt = torch.tensor(X[:n_tr], dtype=torch.float32, device=DEVICE)
            xv = torch.tensor(X[n_tr:], dtype=torch.float32, device=DEVICE)

            s_list = [X @ u.T for u in U_true]
            y_src1 = [_task_q_src(s) for s in s_list]
            y_src2 = [_task_q_src2(s) for s in s_list]
            y_b3 = [_task_q_b3(s) for s in s_list]
            y_cross = ((np.sum(s_list[0] * s_list[1], axis=1)) > 0.0).astype(np.float32)

            for a in range(M):
                jbs_ind.append(ce.empirical_joint_bayes([y_src1[a][n_tr:], y_src2[a][n_tr:]], y_b3[a][n_tr:]))
            jbs_cross.append(
                ce.empirical_joint_bayes(
                    [y_src1[0][n_tr:], y_src2[0][n_tr:], y_src1[1][n_tr:], y_src2[1][n_tr:]],
                    y_cross[n_tr:],
                )
            )

            # Train 2 independent source models per core (M=2: end-to-end GrassmannCore extraction!)
            raw_w1_list: List[np.ndarray] = []
            U_comp: List[np.ndarray] = []
            for a in range(M):
                m1, a1 = _train_source_l1_model(
                    xt, torch.tensor(y_src1[a][:n_tr], device=DEVICE),
                    xv, torch.tensor(y_src1[a][n_tr:], device=DEVICE),
                    d_in=d, d_hid=d, steps=900, seed=sd * 100 + a * 10 + 1,
                )
                src_accs_all.append(a1)
                w1_a = m1.linears[0].weight.detach().double().numpy().copy()
                raw_w1_list.append(w1_a / max(float(np.linalg.norm(w1_a, "fro")), 1e-12))

                if M == 2:
                    m2, a2 = _train_source_l1_model(
                        xt, torch.tensor(y_src2[a][:n_tr], device=DEVICE),
                        xv, torch.tensor(y_src2[a][n_tr:], device=DEVICE),
                        d_in=d, d_hid=d, steps=900, seed=sd * 100 + a * 10 + 2,
                    )
                    src_accs_all.append(a2)
                    sg = ce.grassmann_spec_gram([m1, m2], r_out=r, use_deflated_null=False, seed=sd * 10 + a)
                    ext_ovs.append(ce.subspace_overlap(sg["U0_hat"], U_true[a]))
                    U_comp.append(sg["U0_hat"])
                else:
                    # M=4: extract rank-r top subspace of source model (or GrassmannCore with 2nd source)
                    m2, a2 = _train_source_l1_model(
                        xt, torch.tensor(y_src2[a][:n_tr], device=DEVICE),
                        xv, torch.tensor(y_src2[a][n_tr:], device=DEVICE),
                        d_in=d, d_hid=d, steps=900, seed=sd * 100 + a * 10 + 2,
                    )
                    src_accs_all.append(a2)
                    sg = ce.grassmann_spec_gram([m1, m2], r_out=r, use_deflated_null=False, seed=sd * 10 + a)
                    ext_ovs.append(ce.subspace_overlap(sg["U0_hat"], U_true[a]))
                    U_comp.append(sg["U0_hat"])

            # Compile Regime I weights
            w_ds2r = ce.compose_direct_sum_2r(U_comp, d_out=d, seed=sd)
            w_dsr = ce.compose_direct_sum_r(U_comp, d_out=d, seed=sd)
            w_rot = ce.compose_rotated_ortho_q(w_ds2r, seed=sd + 999)
            w_ta = ce.compose_task_arith(raw_w1_list)
            w_c0 = ce.compile_etf_core(U_comp[0], d_out=d, seed=sd, target_norm=None)
            w_c1 = ce.compile_etf_core(U_comp[1], d_out=d, seed=sd + 1, target_norm=None)

            compiled = {
                "DirectSum_2r": w_ds2r,
                "DirectSum_r": w_dsr,
                "Rotated_Ortho_Q": w_rot,
                "TaskArith": w_ta,
                "Core0_Only": w_c0,
                "Core1_Only": w_c1,
                "Scratch": np.zeros((d, d), dtype=np.float64),
            }

            # Reference norms for G10(1)
            ref = smr.SmallMLP([d, d, d, 1], activation="relu", bias=True)
            _set_seed(sd + 777)
            for mod in ref.modules():
                if isinstance(mod, nn.Linear):
                    mod.reset_parameters()
            ref_norms = {k: float(torch.linalg.norm(p.detach().double()).item()) for k, p in ref.named_parameters() if p.requires_grad}

            # Evaluate individual B3^(a) and cross-concept B^(AxB)
            for mt, wc in compiled.items():
                is_scratch = (mt == "Scratch")
                b3_cores: List[float] = []
                for a in range(M):
                    yt = torch.tensor(y_b3[a][:n_few], device=DEVICE)
                    yv = torch.tensor(y_b3[a][n_tr:], device=DEVICE)
                    acc, err = _train_frozen_l1_readout(
                        wc, xt[:n_few], yt, xv, yv, ref_norms, d_hid=d,
                        freeze_l1=(not is_scratch), steps=550, seed=sd * 50 + a,
                    )
                    max_norm_err = max(max_norm_err, err)
                    recs[mt][f"b3_core{a}"].append(acc)
                    b3_cores.append(acc)
                recs[mt]["b3_mean"].append(float(np.mean(b3_cores)))
                recs[mt]["b3_min"].append(float(np.min(b3_cores)))

                yt_c = torch.tensor(y_cross[:n_few], device=DEVICE)
                yv_c = torch.tensor(y_cross[n_tr:], device=DEVICE)
                acc_c, err_c = _train_frozen_l1_readout(
                    wc, xt[:n_few], yt_c, xv, yv_c, ref_norms, d_hid=d,
                    freeze_l1=(not is_scratch), steps=600, seed=sd * 50 + 40,
                )
                max_norm_err = max(max_norm_err, err_c)
                recs[mt]["cross_AxB"].append(acc_c)

        summary_m: Dict[str, Any] = {
            "d": d,
            "r": r,
            "M": M,
            "rho_lin": float(M * r / d),
            "rho_relu": float(2 * M * r / d),
            "mean_src_acc": float(np.mean(src_accs_all)),
            "min_src_acc": float(np.min(src_accs_all)),
            "mean_extracted_overlap": float(np.mean(ext_ovs)),
            "max_jb_ind": float(np.max(jbs_ind)),
            "max_jb_cross": float(np.max(jbs_cross)),
            "max_norm_rel_err": float(max_norm_err),
            "methods": {},
            "wilcoxon_ds2r_vs": {},
        }
        for mt in methods:
            summary_m["methods"][mt] = {
                tn: {
                    "mean": float(np.mean(recs[mt][tn])),
                    "std": float(np.std(recs[mt][tn], ddof=1)),
                    "per_seed": recs[mt][tn],
                }
                for tn in ["b3_mean", "b3_min", "cross_AxB"]
            }
        for oth in ["DirectSum_r", "Rotated_Ortho_Q", "TaskArith", "Core0_Only", "Core1_Only", "Scratch"]:
            summary_m["wilcoxon_ds2r_vs"][oth] = {
                "b3_mean": _paired_wilcoxon(recs["DirectSum_2r"]["b3_mean"], recs[oth]["b3_mean"]),
                "cross_AxB": _paired_wilcoxon(recs["DirectSum_2r"]["cross_AxB"], recs[oth]["cross_AxB"]),
            }
        out[f"M{M}"] = summary_m
    return out


# ---------------------------------------------------------------------------
# (6b-A & 6b-B) Regime II-A Linear Matched-Filter & II-B Frozen ReLU Trunk
# ---------------------------------------------------------------------------


def _core_task_np(s_a: np.ndarray) -> np.ndarray:
    return ((s_a[:, 0] * s_a[:, 1] + s_a[:, 2] * s_a[:, 3]) > 0.0).astype(np.float64)


def run_regime_2(seeds: Sequence[int]) -> Dict[str, Any]:
    d = 16
    r = 4
    M_list = [4, 6, 8, 12]  # rho = 1.0, 1.5, 2.0, 3.0
    n_eval = 4000
    methods_iia = ["ETF-Comp", "Iso-C(clean)", "Iso-C(TA)", "RandOrtho", "NaiveTA_eq", "NaiveTA_het"]
    modes_iia = ["sparse_k1", "pairwise_k2", "dense_kM", "cross_AxB_k2", "cross_AxB_denseM"]

    iia_out: Dict[str, Any] = {}
    iib_out: Dict[str, Any] = {}
    diag_out: Dict[str, Any] = {}

    for M in M_list:
        rho = float(M * r) / float(d)
        d_in = M * r
        het_scales = np.linspace(0.5, 1.6, M).tolist()

        # Regime II-A collectors
        recs_a: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            md: {mt: {"mean": [], "min": [], "std": []} for mt in methods_iia} for md in modes_iia
        }
        emp_snr_etf: Dict[str, List[float]] = {md: [] for md in ["sparse_k1", "pairwise_k2", "dense_kM"]}
        emp_snr_ro: Dict[str, List[float]] = {md: [] for md in ["sparse_k1", "pairwise_k2", "dense_kM"]}
        welch_recs: List[Dict[str, float]] = []
        diag_recs: Dict[str, Dict[str, List[Any]]] = {
            mt: {"kappa2": [], "kappa2_null": [], "pr_ratio": [], "k_gram": [], "k_ent": []} for mt in methods_iia
        }

        # Regime II-B collectors (Frozen ReLU trunk: frozen-head b=0, b=-1 trap, + trained readout)
        methods_iib = ["ETF-Comp", "Iso-C(clean)", "RandOrtho", "NaiveTA_eq", "ETF-Comp_b-1"]
        modes_iib = ["sparse_k1", "pairwise_k2", "dense_kM"]
        recs_b_fh: Dict[str, Dict[str, List[float]]] = {md: {mt: [] for mt in methods_iib} for md in modes_iib}
        recs_b_tr: Dict[str, Dict[str, List[float]]] = {md: {mt: [] for mt in ["ETF-Comp", "Iso-C(clean)", "RandOrtho", "NaiveTA_eq"]} for md in modes_iib}

        for sd in seeds:
            rng = np.random.default_rng(6500 + 100 * M + sd)
            basis = _haar_ortho(d_in, rng)
            U_list = [basis[a * r : (a + 1) * r, :] for a in range(M)]

            etf = ce.compose_grassmann_etf(U_list, d_out=d, n_iters=450, seed=sd)
            ro = ce.compose_rand_ortho(U_list, d_out=d, seed=sd, return_info=True)
            Q_etf = etf["Q_list"]
            Q_ro = ro["Q_list"]

            W_clean_list = [q @ u for q, u in zip(Q_ro, U_list)]
            scale_inv = 1.0 / math.sqrt(rho)
            W_ta_eq = ce.compose_naive_ta(W_clean_list) * scale_inv
            W_ta_het = ce.compose_naive_ta(W_clean_list, scales=het_scales) * scale_inv
            W_iso_clean = ce.compose_iso_c(W_clean_list)
            W_iso_ta = ce.compose_iso_c(W_clean_list, scales=het_scales)

            compiled = {
                "ETF-Comp": (etf["W_comp"], Q_etf),
                "Iso-C(clean)": (W_iso_clean, Q_ro),
                "Iso-C(TA)": (W_iso_ta, Q_ro),
                "RandOrtho": (ro["W_comp"], Q_ro),
                "NaiveTA_eq": (W_ta_eq, Q_ro),
                "NaiveTA_het": (W_ta_het, Q_ro),
            }
            welch_recs.append({
                "welch_bound": etf["welch_bound"],
                "max_interf": etf["max_interf"],
                "min_interf": etf["min_interf"],
                "mean_interf": etf["mean_interf"],
                "tightness_err": etf["tightness_err"],
                "isometry_err": etf["isometry_err"],
                "kappa2": etf["kappa2"],
            })

            # small_matrix_rmt Law-1 diagnostic fingerprint
            for mt, (wc, _) in compiled.items():
                m1_d = smr.compute_matrix_m1(wc)
                m2_d = smr.compute_matrix_m2(wc)
                diag_recs[mt]["kappa2"].append(float(m1_d["kappa2"]))
                diag_recs[mt]["kappa2_null"].append(float(m1_d["kappa2_wishart_null"]))
                diag_recs[mt]["pr_ratio"].append(float(m1_d["PR_ratio"]))
                diag_recs[mt]["k_gram"].append(None if m2_d["K_Gram"] is None else float(m2_d["K_Gram"]))
                diag_recs[mt]["k_ent"].append(None if m2_d["K_ent"] is None else float(m2_d["K_ent"]))

            # Regime II-A: Linear Residual-Stream Zero-Retraining Matched-Filter
            for md, k_act in [("sparse_k1", 1), ("pairwise_k2", 2), ("dense_kM", M)]:
                for mt, (wc, qs) in compiled.items():
                    accs_c: List[float] = []
                    sig_p = 0.0
                    err_p = 0.0
                    for a in range(M):
                        others = [b for b in range(M) if b != a]
                        S = np.zeros((n_eval, d_in), dtype=np.float64)
                        sa_true = rng.standard_normal((n_eval, r))
                        S[:, a * r : (a + 1) * r] = sa_true
                        if k_act > 1:
                            if k_act == M:
                                for b in others:
                                    S[:, b * r : (b + 1) * r] = rng.standard_normal((n_eval, r))
                            elif k_act == 2:
                                pick_idx = rng.integers(0, len(others), size=n_eval)
                                others_arr = np.asarray(others, dtype=np.int64)
                                chosen = others_arr[pick_idx]
                                noise = rng.standard_normal((n_eval, r))
                                for b in others:
                                    msk = (chosen == b)
                                    if np.any(msk):
                                        S[msk, b * r : (b + 1) * r] = noise[msk]
                            else:
                                for i in range(n_eval):
                                    pick = rng.choice(others, size=k_act - 1, replace=False)
                                    for b in pick:
                                        S[i, b * r : (b + 1) * r] = rng.standard_normal(r)
                        X = S @ basis
                        H = X @ wc.T
                        sa_hat = math.sqrt(rho) * (H @ qs[a])
                        accs_c.append(float(np.mean(_core_task_np(sa_hat) == _core_task_np(sa_true))))
                        if mt in ("ETF-Comp", "RandOrtho"):
                            sig_p += float(np.mean(np.sum(sa_true ** 2, axis=1)))
                            err_p += float(np.mean(np.sum((sa_hat - sa_true) ** 2, axis=1)))
                    recs_a[md][mt]["mean"].append(float(np.mean(accs_c)))
                    recs_a[md][mt]["min"].append(float(np.min(accs_c)))
                    recs_a[md][mt]["std"].append(float(np.std(accs_c)))
                    if mt == "ETF-Comp":
                        emp_snr_etf[md].append(float(sig_p / err_p) if err_p > 1e-18 else float("inf"))
                    elif mt == "RandOrtho":
                        emp_snr_ro[md].append(float(sig_p / err_p) if err_p > 1e-18 else float("inf"))

            # Regime II-A Cross-Concept zero-retraining B^(AxB) = sign(s_a . s_b)
            pairs = [(a, (a + 1) % M) for a in range(M)]
            for md, k_act in [("cross_AxB_k2", 2), ("cross_AxB_denseM", M)]:
                for mt, (wc, qs) in compiled.items():
                    accs_p: List[float] = []
                    for a, b in pairs:
                        S = np.zeros((n_eval, d_in), dtype=np.float64)
                        sa = rng.standard_normal((n_eval, r))
                        sb = rng.standard_normal((n_eval, r))
                        S[:, a * r : (a + 1) * r] = sa
                        S[:, b * r : (b + 1) * r] = sb
                        if k_act > 2:
                            for c in range(M):
                                if c != a and c != b:
                                    S[:, c * r : (c + 1) * r] = rng.standard_normal((n_eval, r))
                        X = S @ basis
                        H = X @ wc.T
                        sa_h = math.sqrt(rho) * (H @ qs[a])
                        sb_h = math.sqrt(rho) * (H @ qs[b])
                        accs_p.append(float(np.mean((np.sum(sa_h * sb_h, axis=1) > 0.0) == (np.sum(sa * sb, axis=1) > 0.0))))
                    recs_a[md][mt]["mean"].append(float(np.mean(accs_p)))
                    recs_a[md][mt]["min"].append(float(np.min(accs_p)))
                    recs_a[md][mt]["std"].append(float(np.std(accs_p)))

            # Regime II-B: Frozen ReLU Layer-1 Trunk
            for md, k_act in [("sparse_k1", 1), ("pairwise_k2", 2), ("dense_kM", M)]:
                # (1) Zero-retraining frozen matched-filter heads on ReLU(W_comp x + b)
                for mt in methods_iib:
                    base_mt = "ETF-Comp" if mt == "ETF-Comp_b-1" else mt
                    b_val = -1.0 if mt == "ETF-Comp_b-1" else 0.0
                    wc, qs = compiled[base_mt]
                    accs_fh = []
                    for a in range(M):
                        others = [b for b in range(M) if b != a]
                        S = np.zeros((2000, d_in), dtype=np.float64)
                        sa_true = rng.standard_normal((2000, r))
                        S[:, a * r : (a + 1) * r] = sa_true
                        if k_act > 1:
                            if k_act == M:
                                for b in others:
                                    S[:, b * r : (b + 1) * r] = rng.standard_normal((2000, r))
                            elif k_act == 2:
                                pick_idx = rng.integers(0, len(others), size=2000)
                                others_arr = np.asarray(others, dtype=np.int64)
                                chosen = others_arr[pick_idx]
                                noise = rng.standard_normal((2000, r))
                                for b in others:
                                    msk = (chosen == b)
                                    if np.any(msk):
                                        S[msk, b * r : (b + 1) * r] = noise[msk]
                            else:
                                for i in range(2000):
                                    pick = rng.choice(others, size=k_act - 1, replace=False)
                                    for b in pick:
                                        S[i, b * r : (b + 1) * r] = rng.standard_normal(r)
                        X = S @ basis
                        H = np.maximum(X @ wc.T + b_val, 0.0)
                        sa_hat = H @ qs[a]
                        accs_fh.append(float(np.mean(_core_task_np(sa_hat) == _core_task_np(sa_true))))
                    recs_b_fh[md][mt].append(float(np.mean(accs_fh)))

                # (2) Retrained lightweight 2L readout on frozen ReLU(W_comp x) (eval cores 0 & 1 for speed)
                n_rtr, n_rva = 3000, 1500
                S_all = np.zeros((n_rtr + n_rva, d_in), dtype=np.float64)
                sa0 = rng.standard_normal((n_rtr + n_rva, r))
                S_all[:, :r] = sa0
                if k_act > 1:
                    if k_act == M:
                        for b in range(1, M):
                            S_all[:, b * r : (b + 1) * r] = rng.standard_normal((n_rtr + n_rva, r))
                    else:
                        picks = rng.integers(1, M, size=n_rtr + n_rva)
                        noise = rng.standard_normal((n_rtr + n_rva, r))
                        for b in range(1, M):
                            msk = (picks == b)
                            if np.any(msk):
                                S_all[msk, b * r : (b + 1) * r] = noise[msk]
                X_r = S_all @ basis
                y_r = _core_task_np(sa0).astype(np.float32)
                xt_r = torch.tensor(X_r[:n_rtr], dtype=torch.float32, device=DEVICE)
                xv_r = torch.tensor(X_r[n_rtr:], dtype=torch.float32, device=DEVICE)
                yt_r = torch.tensor(y_r[:n_rtr], dtype=torch.float32, device=DEVICE)
                yv_r = torch.tensor(y_r[n_rtr:], dtype=torch.float32, device=DEVICE)
                for mt in ["ETF-Comp", "Iso-C(clean)", "RandOrtho", "NaiveTA_eq"]:
                    wc, _ = compiled[mt]
                    wc_nrm = wc * (math.sqrt(d) / max(float(np.linalg.norm(wc, "fro")), 1e-12))
                    with torch.no_grad():
                        ht = F.relu(xt_r @ torch.tensor(wc_nrm.T, dtype=torch.float32, device=DEVICE))
                        hv = F.relu(xv_r @ torch.tensor(wc_nrm.T, dtype=torch.float32, device=DEVICE))
                    _set_seed(sd * 31 + M)
                    head = smr.SmallMLP([d, 32, 32, 1], activation="relu", bias=True).to(DEVICE)
                    opt = torch.optim.AdamW(head.parameters(), lr=4e-3, weight_decay=1e-3)
                    gen = torch.Generator(device=DEVICE)
                    gen.manual_seed(sd * 19 + M)
                    for _ in range(450):
                        idx = torch.randint(0, n_rtr, (128,), generator=gen, device=DEVICE)
                        loss = F.binary_cross_entropy_with_logits(head(ht[idx]).squeeze(-1), yt_r[idx])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    head.eval()
                    with torch.no_grad():
                        acc_r = float(((head(hv).squeeze(-1) > 0.0).float() == yv_r).float().mean().item())
                    recs_b_tr[md][mt].append(acc_r)

        # Summarize II-A
        key = f"M{M}_rho{rho:.1f}"
        snr_summary: Dict[str, Any] = {}
        for md, k_act in [("sparse_k1", 1), ("pairwise_k2", 2), ("dense_kM", M)]:
            th_etf = ce.theoretical_snr_etf(rho, M, k_act)
            th_ro = float("inf") if k_act <= 1 else float(d / ((k_act - 1) * r))
            snr_summary[md] = {
                "theo_etf": None if not math.isfinite(th_etf) else float(th_etf),
                "emp_etf_median": None if not all(math.isfinite(x) for x in emp_snr_etf[md]) else float(np.median(emp_snr_etf[md])),
                "theo_rand_ortho": None if not math.isfinite(th_ro) else float(th_ro),
                "emp_rand_ortho_median": None if not all(math.isfinite(x) for x in emp_snr_ro[md]) else float(np.median(emp_snr_ro[md])),
            }

        iia_cell: Dict[str, Any] = {
            "d": d, "r": r, "M": M, "rho": rho,
            "het_scales": het_scales,
            "welch_check": {
                k: float(np.mean([w[k] for w in welch_recs]))
                for k in ["welch_bound", "max_interf", "min_interf", "mean_interf", "tightness_err", "isometry_err", "kappa2"]
            },
            "snr": snr_summary,
            "metrics": {},
            "wilcoxon_etf_vs": {},
        }
        for md in modes_iia:
            iia_cell["metrics"][md] = {}
            for mt in methods_iia:
                iia_cell["metrics"][md][mt] = {
                    "mean": float(np.mean(recs_a[md][mt]["mean"])),
                    "mean_std_across_seeds": float(np.std(recs_a[md][mt]["mean"], ddof=1)),
                    "worst_min_mean": float(np.mean(recs_a[md][mt]["min"])),
                    "worst_min_std": float(np.std(recs_a[md][mt]["min"], ddof=1)),
                    "per_seed_mean": recs_a[md][mt]["mean"],
                    "per_seed_min": recs_a[md][mt]["min"],
                }
            iia_cell["wilcoxon_etf_vs"][md] = {}
            for oth in ["Iso-C(clean)", "Iso-C(TA)", "RandOrtho", "NaiveTA_eq", "NaiveTA_het"]:
                iia_cell["wilcoxon_etf_vs"][md][oth] = {
                    "mean": _paired_wilcoxon(recs_a[md]["ETF-Comp"]["mean"], recs_a[md][oth]["mean"]),
                    "worst_min": _paired_wilcoxon(recs_a[md]["ETF-Comp"]["min"], recs_a[md][oth]["min"]),
                }
        iia_out[key] = iia_cell

        # Summarize II-B
        iib_cell: Dict[str, Any] = {
            "d": d, "r": r, "M": M, "rho": rho,
            "frozen_head": {},
            "retrained_readout": {},
            "wilcoxon_retrained_etf_vs": {},
        }
        for md in modes_iib:
            iib_cell["frozen_head"][md] = {
                mt: {"mean": float(np.mean(recs_b_fh[md][mt])), "std": float(np.std(recs_b_fh[md][mt], ddof=1))}
                for mt in methods_iib
            }
            iib_cell["retrained_readout"][md] = {
                mt: {
                    "mean": float(np.mean(recs_b_tr[md][mt])),
                    "std": float(np.std(recs_b_tr[md][mt], ddof=1)),
                    "per_seed": recs_b_tr[md][mt],
                }
                for mt in ["ETF-Comp", "Iso-C(clean)", "RandOrtho", "NaiveTA_eq"]
            }
            iib_cell["wilcoxon_retrained_etf_vs"][md] = {
                oth: _paired_wilcoxon(recs_b_tr[md]["ETF-Comp"], recs_b_tr[md][oth])
                for oth in ["Iso-C(clean)", "RandOrtho", "NaiveTA_eq"]
            }
        iib_out[key] = iib_cell

        def _opt_mean(vals: List[Any]) -> Optional[float]:
            valid = [float(v) for v in vals if v is not None]
            return float(np.mean(valid)) if valid else None

        diag_out[key] = {
            mt: {
                "kappa2_mean": float(np.mean(diag_recs[mt]["kappa2"])),
                "kappa2_std": float(np.std(diag_recs[mt]["kappa2"], ddof=1)) if len(diag_recs[mt]["kappa2"]) > 1 else 0.0,
                "kappa2_wishart_null": float(np.mean(diag_recs[mt]["kappa2_null"])),
                "pr_ratio_mean": float(np.mean(diag_recs[mt]["pr_ratio"])),
                "k_gram_mean": _opt_mean(diag_recs[mt]["k_gram"]),
                "k_ent_mean": _opt_mean(diag_recs[mt]["k_ent"]),
            }
            for mt in methods_iia
        }

    return {"regime_iia_linear": iia_out, "regime_iib_relu": iib_out, "law1_diagnostics": diag_out}


def _evaluate_p6_verdict(r1: Dict[str, Any], r2: Dict[str, Any]) -> Dict[str, Any]:
    # Strict stage1_critique.md §5 P6 gates
    m2 = r1["M2"]
    ds_b3 = m2["methods"]["DirectSum_2r"]["b3_mean"]["mean"]
    ta_b3 = m2["methods"]["TaskArith"]["b3_mean"]["mean"]
    sc_b3 = m2["methods"]["Scratch"]["b3_mean"]["mean"]
    rot_b3 = m2["methods"]["Rotated_Ortho_Q"]["b3_mean"]["mean"]
    ds_cr = m2["methods"]["DirectSum_2r"]["cross_AxB"]["mean"]
    ta_cr = m2["methods"]["TaskArith"]["cross_AxB"]["mean"]
    sc_cr = m2["methods"]["Scratch"]["cross_AxB"]["mean"]
    c0_cr = m2["methods"]["Core0_Only"]["cross_AxB"]["mean"]
    c1_cr = m2["methods"]["Core1_Only"]["cross_AxB"]["mean"]

    p6a_pass = (
        (ds_b3 - ta_b3 >= 0.10) and (m2["wilcoxon_ds2r_vs"]["TaskArith"]["b3_mean"]["p_greater"] < 0.005)
        and (ds_b3 - sc_b3 >= 0.10) and (m2["wilcoxon_ds2r_vs"]["Scratch"]["b3_mean"]["p_greater"] < 0.005)
        and (ds_b3 - rot_b3 >= 0.02) and (m2["wilcoxon_ds2r_vs"]["Rotated_Ortho_Q"]["b3_mean"]["p_greater"] < 0.05)
        and (ds_cr >= 0.75) and (max(c0_cr, c1_cr) <= 0.53)
        and (ds_cr - sc_cr >= 0.15) and (ds_cr - ta_cr >= 0.03)
        and (m2["wilcoxon_ds2r_vs"]["TaskArith"]["cross_AxB"]["p_greater"] < 0.01)
    )
    p6a_kill = (ds_b3 <= ta_b3) or (ds_cr <= ta_cr)

    iia = r2["regime_iia_linear"]
    r15 = iia["M6_rho1.5"]
    r20 = iia["M8_rho2.0"]
    r30 = iia["M12_rho3.0"]

    k2_ok = all(abs(iia[k]["welch_check"]["kappa2"] - 1.0) <= 1e-4 for k in iia)
    sp_ok = all(iia[k]["metrics"]["sparse_k1"]["ETF-Comp"]["mean"] >= 0.98 for k in iia)
    pw_15_min_gap = r15["metrics"]["pairwise_k2"]["ETF-Comp"]["worst_min_mean"] - r15["metrics"]["pairwise_k2"]["Iso-C(clean)"]["worst_min_mean"]
    dn_15_min_gap = r15["metrics"]["dense_kM"]["ETF-Comp"]["worst_min_mean"] - r15["metrics"]["dense_kM"]["Iso-C(clean)"]["worst_min_mean"]
    pw_20_min_gap = r20["metrics"]["pairwise_k2"]["ETF-Comp"]["worst_min_mean"] - r20["metrics"]["pairwise_k2"]["Iso-C(clean)"]["worst_min_mean"]
    dn_20_min_gap = r20["metrics"]["dense_kM"]["ETF-Comp"]["worst_min_mean"] - r20["metrics"]["dense_kM"]["Iso-C(clean)"]["worst_min_mean"]

    p6ba_pass = (
        k2_ok and sp_ok
        and (pw_15_min_gap >= 0.025) and (r15["wilcoxon_etf_vs"]["pairwise_k2"]["Iso-C(clean)"]["worst_min"]["p_greater"] < 0.005)
        and (dn_15_min_gap >= 0.025) and (r15["wilcoxon_etf_vs"]["dense_kM"]["Iso-C(clean)"]["worst_min"]["p_greater"] < 0.005)
        and (pw_20_min_gap >= 0.025) and (r20["wilcoxon_etf_vs"]["pairwise_k2"]["Iso-C(clean)"]["worst_min"]["p_greater"] < 0.005)
        and (dn_20_min_gap >= 0.025) and (r20["wilcoxon_etf_vs"]["dense_kM"]["Iso-C(clean)"]["worst_min"]["p_greater"] < 0.005)
    )
    p6ba_kill = (
        (pw_15_min_gap <= 0.0 or r15["wilcoxon_etf_vs"]["pairwise_k2"]["Iso-C(clean)"]["worst_min"]["p_greater"] >= 0.05)
        and (dn_15_min_gap <= 0.0 or r15["wilcoxon_etf_vs"]["dense_kM"]["Iso-C(clean)"]["worst_min"]["p_greater"] >= 0.05)
    )

    iib = r2["regime_iib_relu"]
    pw_b_ok = all(
        (iib[k]["wilcoxon_retrained_etf_vs"]["pairwise_k2"]["RandOrtho"]["p_greater"] < 0.01)
        and (iib[k]["wilcoxon_retrained_etf_vs"]["pairwise_k2"]["NaiveTA_eq"]["p_greater"] < 0.01)
        for k in ["M6_rho1.5", "M8_rho2.0", "M12_rho3.0"]
    )
    dn_b_ok = all(
        (iib[k]["wilcoxon_retrained_etf_vs"]["dense_kM"]["RandOrtho"]["p_greater"] < 0.01)
        and (iib[k]["wilcoxon_retrained_etf_vs"]["dense_kM"]["NaiveTA_eq"]["p_greater"] < 0.01)
        for k in ["M4_rho1.0", "M6_rho1.5", "M8_rho2.0"]
    )
    wall_30 = iib["M12_rho3.0"]["retrained_readout"]["dense_kM"]["ETF-Comp"]["mean"] <= 0.53
    p6bb_pass = pw_b_ok and dn_b_ok and wall_30

    if p6a_kill or p6ba_kill:
        verdict = "REFUTED"
    elif p6a_pass and p6ba_pass and p6bb_pass:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    return {
        "verdict": verdict,
        "p6a_pass": bool(p6a_pass),
        "p6a_kill": bool(p6a_kill),
        "p6ba_pass": bool(p6ba_pass),
        "p6ba_kill": bool(p6ba_kill),
        "p6bb_pass": bool(p6bb_pass),
        "checks": {
            "kappa2_all_exact": bool(k2_ok),
            "sparse_k1_all_ge_098": bool(sp_ok),
            "pw_15_min_gap_vs_isoc": float(pw_15_min_gap),
            "dn_15_min_gap_vs_isoc": float(dn_15_min_gap),
            "pw_20_min_gap_vs_isoc": float(pw_20_min_gap),
            "dn_20_min_gap_vs_isoc": float(dn_20_min_gap),
            "iib_pw_ok": bool(pw_b_ok),
            "iib_dn_ok": bool(dn_b_ok),
            "iib_dense_wall_rho3": float(iib["M12_rho3.0"]["retrained_readout"]["dense_kM"]["ETF-Comp"]["mean"]),
            "iib_dense_wall_ok": bool(wall_30),
        },
    }


def main() -> None:
    t0 = time.time()
    print(f"[P6] device={DEVICE}, N_SEEDS={N_SEEDS}", flush=True)
    print("[P6] (6a) Regime I Direct-Sum (M=2, M=4) ...", flush=True)
    r1 = run_regime_1(seeds=range(N_SEEDS))
    for k, v in r1.items():
        ds = v["methods"]["DirectSum_2r"]
        dsr = v["methods"]["DirectSum_r"]
        rot = v["methods"]["Rotated_Ortho_Q"]
        ta = v["methods"]["TaskArith"]
        sc = v["methods"]["Scratch"]
        print(
            f"  {k}: src={v['mean_src_acc']:.3f} ov={v['mean_extracted_overlap']:.3f} JB={v['max_jb_ind']:.3f}/{v['max_jb_cross']:.3f} | "
            f"B3: DS2r={ds['b3_mean']['mean']:.3f} DSr={dsr['b3_mean']['mean']:.3f} Rot={rot['b3_mean']['mean']:.3f} TA={ta['b3_mean']['mean']:.3f} Sc={sc['b3_mean']['mean']:.3f} | "
            f"Cross: DS2r={ds['cross_AxB']['mean']:.3f} TA={ta['cross_AxB']['mean']:.3f} C0={v['methods']['Core0_Only']['cross_AxB']['mean']:.3f} Sc={sc['cross_AxB']['mean']:.3f}",
            flush=True,
        )

    print("[P6] (6b) Regime II-A Linear & II-B Frozen ReLU (rho=1.0,1.5,2.0,3.0) ...", flush=True)
    r2 = run_regime_2(seeds=range(N_SEEDS))
    for k, c in r2["regime_iia_linear"].items():
        pw_e = c["metrics"]["pairwise_k2"]["ETF-Comp"]
        pw_i = c["metrics"]["pairwise_k2"]["Iso-C(clean)"]
        dn_e = c["metrics"]["dense_kM"]["ETF-Comp"]
        dn_i = c["metrics"]["dense_kM"]["Iso-C(clean)"]
        print(
            f"  II-A {k}: k2={c['welch_check']['kappa2']:.6f} W={c['welch_check']['welch_bound']:.3f}/{c['welch_check']['max_interf']:.3f} | "
            f"PW ETF={pw_e['mean']:.3f}({pw_e['worst_min_mean']:.3f}) IsoC={pw_i['mean']:.3f}({pw_i['worst_min_mean']:.3f}) | "
            f"DN ETF={dn_e['mean']:.3f}({dn_e['worst_min_mean']:.3f}) IsoC={dn_i['mean']:.3f}({dn_i['worst_min_mean']:.3f})",
            flush=True,
        )
    verdict = _evaluate_p6_verdict(r1, r2)
    print(f"[P6] Verdict: {verdict['verdict']} checks={verdict['checks']} elapsed={time.time()-t0:.1f}s", flush=True)

    payload = {
        "prediction": "P6",
        "n_seeds": N_SEEDS,
        "device": str(DEVICE),
        "elapsed_sec": float(time.time() - t0),
        "regime_i": r1,
        **r2,
        "verdict_summary": verdict,
    }
    OUT_PATH.write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    print(f"[P6] Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
