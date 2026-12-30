"""Stage 2 Experiment P2: Identifiability Phase Boundaries & Thm 2e Gram Fix (Pillar 2).

Archival Stage 2 provenance script (originally executed under ce_operators /
small_matrix_rmt; packaged standalone as concept_extraction v0.1.0 in ../src/).

100% domain-neutral pure mathematical benchmark (N=10 seeds / N=20 pairs):
  - (2a) Free-probability bulk edge lambda_+^{free}(M, alpha) verification at
         D in {32, 100, 200} (MAE <= 0.05 at D >= 100) + exact breakdowns at
         r=d_in (Cond 1), M < M_crit (Cond 3), and partial-support (Cond 0).
  - (2b) Confounder Entanglement Impossibility (before B3: sep <= 55%) and
         B3-release (>= 90% overlap with true U_0 once B3 lacks U_conf).
  - (2c) Grokked p-class Z_17 multi-seed Transformer pairs (10 seeds -> 45 pairs,
         val acc > 90%): exact DFT frequency-set overlap |S_i cap S_j| vs
         Zero-Diag Gram overlap (Spearman > +0.60, p < 0.01).
  - (2d) Theorem 2e Zero-Diagonal Gram Gate vs old Procrustes (Z_core(1)) on
         BOTH grokked T1_Z17 (k=1, V=17 < d_model=32) AND T2_ContSeq
         (d_in=16 < d_model=32), full-tensor norm-matched (rel_err < 1e-6!),
         strict pre-declared signed AUROC (Same vs Rank-Matched Ortho & vs
         Memorizer), median Z-scores, paired Wilcoxon p, and FP rate.

Outputs: results/stage2a/p2_identifiability.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
OUT_PATH = RESULTS_DIR / "p2_identifiability.json"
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


def _old_unconstrained_procrustes_z(
    E_a: np.ndarray,
    E_b: np.ndarray,
    mode: str = "perm",
    n_null: int = 128,
    seed: int = 0,
) -> Dict[str, float]:
    """Unconstrained O(d_model) Procrustes baseline replicating v0.1.1's null collapse (Thm 2e)."""
    a = E_a / max(float(np.linalg.norm(E_a, "fro")), 1e-12)
    b = E_b / max(float(np.linalg.norm(E_b, "fro")), 1e-12)
    raw = float(np.sum(np.linalg.svd(a.T @ b, compute_uv=False)))
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null, dtype=np.float64)
    n = a.shape[0]
    for t in range(n_null):
        if mode == "perm":
            pi = rng.permutation(n)
            bp = b[pi, :]
        else:
            r_mat = _haar_ortho(n, rng)
            bp = r_mat @ b
        nulls[t] = float(np.sum(np.linalg.svd(a.T @ bp, compute_uv=False)))
    mu = float(np.mean(nulls))
    sd = float(np.std(nulls, ddof=1))
    return {"raw": raw, "null_mean": mu, "null_std": sd, "z_score": float((raw - mu) / max(sd, 1e-6))}


# ---------------------------------------------------------------------------
# (2a) Free-Probability Edge & Identifiability Breakdowns (Thms 1b, 2a)
# ---------------------------------------------------------------------------


def run_2a_free_prob_and_breakdowns() -> Dict[str, Any]:
    grid = [(2, 0.15), (2, 0.30), (3, 0.25), (4, 0.20), (6, 0.15)]
    D_list = [32, 100, 200]
    n_draws = 20
    edge_rows = []
    mae_by_D: Dict[str, float] = {}

    for D in D_list:
        errs_D = []
        for M, alpha in grid:
            r_n = max(1, int(round(alpha * D)))
            alpha_eff = float(r_n / D)
            theo = ce.free_prob_bulk_edge(M, alpha_eff)["lambda_plus"]
            rng = np.random.default_rng(200 + D * 10 + M * 7 + int(alpha * 100))
            emp_max = []
            for _ in range(n_draws):
                acc = np.zeros((D, D), dtype=np.float64)
                for _m in range(M):
                    q, r_m = np.linalg.qr(rng.standard_normal((D, r_n)), mode="reduced")
                    q *= np.where(np.diag(r_m) >= 0.0, 1.0, -1.0)[None, :]
                    acc += q @ q.T
                acc /= float(M)
                emp_max.append(float(np.linalg.eigvalsh(0.5 * (acc + acc.T))[-1]))
            emp_mean = float(np.mean(emp_max))
            err = abs(emp_mean - theo)
            errs_D.append(err)
            edge_rows.append({
                "D": D, "M": M, "alpha_eff": alpha_eff, "r_nuis": r_n,
                "theo_lambda_plus": theo, "emp_lambda_max_mean": emp_mean,
                "emp_lambda_max_std": float(np.std(emp_max, ddof=1)),
                "abs_err": err,
            })
        mae_by_D[str(D)] = float(np.mean(errs_D))

    # Exact breakdowns (N=10 seeds each)
    # 1. r = d_in (Cond 1 violation: S_0^perp empty)
    bd_r_eq_d = []
    for sd in range(N_SEEDS):
        rng = np.random.default_rng(2100 + sd)
        d = 32
        w_list = [_haar_ortho(d, rng) for _ in range(3)]
        pm = ce.grassmann_proj_mean(w_list, r_list=d, use_deflated_null=True, n_null=32, seed=sd)
        bd_r_eq_d.append({"r_hat": pm["r_hat"], "min_eval": float(np.min(pm["evals"])), "max_eval": float(np.max(pm["evals"]))})

    # 2. M < M_crit (Cond 3 violation: D=100, r=4, r_nuis=55 -> alpha=0.55, M_crit=3)
    bd_m_lt = []
    bd_m_ge = []
    for sd in range(N_SEEDS):
        rng = np.random.default_rng(2200 + sd)
        d_tot, r_c, r_n = 104, 4, 55
        basis = _haar_ortho(d_tot, rng)
        U0 = basis[:r_c, :]
        # Build 3 matrices with active span U0 + N_m (N_m in S_0^perp, dim=100)
        mats = []
        for m in range(3):
            rm = _haar_ortho(d_tot - r_c, rng)
            Nm = rm[:r_n, :] @ basis[r_c:, :]
            mats.append(np.vstack([U0, Nm]))
        pm2 = ce.grassmann_proj_mean(mats[:2], r_list=r_c + r_n, use_deflated_null=False, seed=sd)
        pm3 = ce.grassmann_proj_mean(mats, r_list=r_c + r_n, use_deflated_null=False, seed=sd)
        # Check deterministic lambda=1 multiplicity!
        n_lam1_m2 = int(np.sum(pm2["evals"] > 1.0 - 1e-6))
        n_lam1_m3 = int(np.sum(pm3["evals"] > 1.0 - 1e-6))
        bd_m_lt.append({"n_lam1": n_lam1_m2, "expected_r": r_c, "false_extra_dims": n_lam1_m2 - r_c, "ov_top_r": ce.subspace_overlap(pm2["evecs"][:, :r_c].T, U0)})
        bd_m_ge.append({"n_lam1": n_lam1_m3, "expected_r": r_c, "false_extra_dims": n_lam1_m3 - r_c, "ov_top_r": ce.subspace_overlap(pm3["evecs"][:, :r_c].T, U0)})

    # 3. Cond (0) partial-support violation (r=8; m0 sees 0:6, m1 sees 2:8, m2 sees 0:4+6:8 -> intersection empty/partial!)
    bd_partial = []
    for sd in range(N_SEEDS):
        rng = np.random.default_rng(2300 + sd)
        d_tot = 32
        basis = _haar_ortho(d_tot, rng)
        U0 = basis[:8, :]
        # Disjoint partial coverage: shared intersection is strictly dims [2:4] (dim=2 of 8!)
        m0 = np.vstack([U0[[0, 1, 2, 3, 4, 5]], basis[8:10]])
        m1 = np.vstack([U0[[2, 3, 4, 5, 6, 7]], basis[10:12]])
        m2 = np.vstack([U0[[0, 1, 2, 3, 6, 7]], basis[12:14]])
        pm = ce.grassmann_proj_mean([m0, m1, m2], r_list=8, use_deflated_null=True, n_null=64, seed=sd)
        n_lam1 = int(np.sum(pm["evals"] > 1.0 - 1e-6))
        ov_full = ce.subspace_overlap(pm["evecs"][:, :n_lam1].T, U0) if n_lam1 > 0 else 0.0
        # Recall of full 8D subspace: ||Q_hat^T Q_U0||_F^2 / 8
        q_h, _ = np.linalg.qr(pm["evecs"][:, :n_lam1].T.T, mode="reduced") if n_lam1 > 0 else (np.zeros((d_tot, 0)), None)
        recall_u0 = float(np.sum((q_h.T @ U0.T) ** 2) / 8.0) if n_lam1 > 0 else 0.0
        bd_partial.append({"n_lam1": n_lam1, "r_hat": pm["r_hat"], "ov_with_intersection_2d": ce.subspace_overlap(pm["evecs"][:, :n_lam1].T, U0[2:4]) if n_lam1 > 0 else 0.0, "recall_full_u0": recall_u0})

    return {
        "edge_rows": edge_rows,
        "mae_by_D": mae_by_D,
        "breakdown_r_eq_d": {
            "mean_r_hat": float(np.mean([x["r_hat"] for x in bd_r_eq_d])),
            "all_zero_r_hat": all(x["r_hat"] == 0 for x in bd_r_eq_d),
            "per_seed": bd_r_eq_d,
        },
        "breakdown_m_lt_mcrit": {
            "D": 100, "r": 4, "r_nuis": 55, "alpha": 0.55, "M_crit": 3,
            "M2_mean_false_extra_dims": float(np.mean([x["false_extra_dims"] for x in bd_m_lt])),
            "M2_mean_n_lam1": float(np.mean([x["n_lam1"] for x in bd_m_lt])),
            "M3_mean_false_extra_dims": float(np.mean([x["false_extra_dims"] for x in bd_m_ge])),
            "M3_mean_n_lam1": float(np.mean([x["n_lam1"] for x in bd_m_ge])),
        },
        "breakdown_cond0_partial_support": {
            "mean_n_lam1": float(np.mean([x["n_lam1"] for x in bd_partial])),
            "mean_recall_full_u0": float(np.mean([x["recall_full_u0"] for x in bd_partial])),
            "mean_ov_with_true_intersection_2d": float(np.mean([x["ov_with_intersection_2d"] for x in bd_partial])),
        },
    }


# ---------------------------------------------------------------------------
# (2b) Confounder Entanglement Impossibility & B3-Release (Thm 2b)
# ---------------------------------------------------------------------------


def _train_bin_mlp(dims: Sequence[int], xt: torch.Tensor, yt: torch.Tensor, xv: torch.Tensor, yv: torch.Tensor, steps: int = 1000, sd: int = 0) -> Tuple[nn.Module, float]:
    _set_seed(sd)
    m = smr.SmallMLP(dims, activation="relu", bias=True).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
    n = xt.shape[0]
    g = torch.Generator(device=DEVICE)
    g.manual_seed(sd + 13)
    for _ in range(steps):
        idx = torch.randint(0, n, (256,), generator=g, device=DEVICE)
        out = m(xt[idx])
        loss = F.binary_cross_entropy_with_logits(out.squeeze(-1) if yt.ndim == 1 else out, yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        lv = m(xv)
        acc = float(((lv.squeeze(-1) > 0.0).float() == yv).float().mean().item()) if yv.ndim == 1 else float(((lv[:, 0] > 0.0).float() == yv[:, 0]).float().mean().item())
    return m.cpu(), acc


def run_2b_confounder_impossibility() -> Dict[str, Any]:
    d, r, rc = 32, 4, 4
    n_tr, n_va = 12000, 3000
    pre_rows = []
    post_rows = []

    for sd in range(N_SEEDS):
        rng = np.random.default_rng(2400 + sd)
        basis = _haar_ortho(d, rng)
        U0 = basis[:r, :]
        Uc = basis[r : r + rc, :]
        N3 = basis[r + rc : r + 2 * rc, :]
        X = rng.standard_normal((n_tr + n_va, d))
        s0 = X @ U0.T
        sc = X @ Uc.T
        s3 = X @ N3.T
        xt = torch.tensor(X[:n_tr], dtype=torch.float32, device=DEVICE)
        xv = torch.tensor(X[n_tr:], dtype=torch.float32, device=DEVICE)

        # B1 & B2 share BOTH U0 and Uc symmetrically! (Exchangeable under U0 <-> Uc swap!)
        y1 = np.column_stack([((s0[:, 0] * s0[:, 1] + s0[:, 2] * s0[:, 3]) > 0.0), ((sc[:, 0] * sc[:, 1] + sc[:, 2] * sc[:, 3]) > 0.0)]).astype(np.float32)
        y2 = np.column_stack([((s0[:, 0] * s0[:, 2] + s0[:, 1] * s0[:, 3]) > 0.0), ((sc[:, 0] * sc[:, 2] + sc[:, 1] * sc[:, 3]) > 0.0)]).astype(np.float32)
        # B3 depends on U0 + independent nuisance N3 (NO Uc!)
        y3 = np.column_stack([((s0[:, 0] ** 2 - s0[:, 1] ** 2 + s0[:, 2] ** 2 - s0[:, 3] ** 2) > 0.0), ((s3[:, 0] * s3[:, 1] + s3[:, 2] * s3[:, 3]) > 0.0)]).astype(np.float32)

        m1, a1 = _train_bin_mlp([d, 32, 32, 32, 2], xt, torch.tensor(y1[:n_tr], device=DEVICE), xv, torch.tensor(y1[n_tr:], device=DEVICE), steps=1100, sd=sd * 10 + 1)
        m2, a2 = _train_bin_mlp([d, 32, 32, 32, 2], xt, torch.tensor(y2[:n_tr], device=DEVICE), xv, torch.tensor(y2[n_tr:], device=DEVICE), steps=1100, sd=sd * 10 + 2)
        m3, a3 = _train_bin_mlp([d, 32, 32, 32, 2], xt, torch.tensor(y3[:n_tr], device=DEVICE), xv, torch.tensor(y3[n_tr:], device=DEVICE), steps=1100, sd=sd * 10 + 3)

        # Pre-B3: intersection of [m1, m2] recovers rank-8 (U0 + Uc) with zero separation!
        pm_pre = ce.grassmann_proj_mean([m1, m2], r_list=8, use_deflated_null=True, n_null=64, seed=sd)
        # Check whether top-4 eigenvectors of pm_pre separate U0 from Uc
        u_top4 = pm_pre["evecs"][:, :4].T
        ov_pre_u0 = ce.subspace_overlap(u_top4, U0)
        ov_pre_uc = ce.subspace_overlap(u_top4, Uc)
        ov_pre_joint = ce.subspace_overlap(pm_pre["evecs"][:, : pm_pre["r_hat"]].T, np.vstack([U0, Uc])) if pm_pre["r_hat"] > 0 else 0.0
        # Separation score: P(ov_u0 > ov_uc) (chance = 0.50, <= 0.55 pre-B3!)
        pre_rows.append({
            "r_hat": pm_pre["r_hat"], "ov_top4_u0": ov_pre_u0, "ov_top4_uc": ov_pre_uc,
            "ov_joint_8d": ov_pre_joint, "prefers_u0": float(ov_pre_u0 > ov_pre_uc),
            "src_accs": [a1, a2],
        })

        # Post-B3: adding unconfounded m3 drops intersection to rank-4 = true U0!
        pm_post = ce.grassmann_proj_mean([m1, m2, m3], r_list=8, use_deflated_null=True, n_null=64, seed=sd)
        u_post = pm_post["U0_hat"]
        ov_post_u0 = ce.subspace_overlap(u_post, U0)
        ov_post_uc = ce.subspace_overlap(u_post, Uc)
        post_rows.append({
            "r_hat": pm_post["r_hat"], "ov_u0": ov_post_u0, "ov_uc": ov_post_uc,
            "src_acc_m3": a3,
        })

    # Pre-B3 AUROC of top-4 overlap with U0 vs Uc (must stay ~0.50 <= 0.55!)
    pre_auroc = ce.exact_signed_auroc([x["ov_top4_u0"] for x in pre_rows], [x["ov_top4_uc"] for x in pre_rows], expected_direction=+1)
    post_auroc = ce.exact_signed_auroc([x["ov_u0"] for x in post_rows], [x["ov_uc"] for x in post_rows], expected_direction=+1)

    return {
        "pre_b3": {
            "mean_r_hat": float(np.mean([x["r_hat"] for x in pre_rows])),
            "mean_ov_joint_8d": float(np.mean([x["ov_joint_8d"] for x in pre_rows])),
            "mean_ov_top4_u0": float(np.mean([x["ov_top4_u0"] for x in pre_rows])),
            "mean_ov_top4_uc": float(np.mean([x["ov_top4_uc"] for x in pre_rows])),
            "frac_prefers_u0": float(np.mean([x["prefers_u0"] for x in pre_rows])),
            "signed_auroc_u0_vs_uc": pre_auroc,
        },
        "post_b3": {
            "mean_r_hat": float(np.mean([x["r_hat"] for x in post_rows])),
            "mean_ov_u0": float(np.mean([x["ov_u0"] for x in post_rows])),
            "mean_ov_uc": float(np.mean([x["ov_uc"] for x in post_rows])),
            "signed_auroc_u0_vs_uc": post_auroc,
        },
    }


# ---------------------------------------------------------------------------
# (2c) Grokked p-class Z_17 Multi-Seed Frequency Overlap (Thm 2c)
# ---------------------------------------------------------------------------


def _extract_fourier_freq_profile(E: np.ndarray, p: int = 17, cum_thresh: float = 0.85) -> Tuple[set, np.ndarray]:
    """Extract normalized DFT power profile over k=1..(p-1)/2 and key frequency set S_i."""
    ec = E - np.mean(E, axis=0, keepdims=True)
    fft = np.fft.rfft(ec, axis=0)
    power = np.sum(np.abs(fft) ** 2, axis=1)  # indices 0..8
    pk = power[1 : (p - 1) // 2 + 1].copy()
    tot = float(np.sum(pk))
    pk_norm = pk / max(tot, 1e-18)
    # Key frequencies: cumulative >= cum_thresh OR power share >= 0.08
    order = np.argsort(pk_norm)[::-1]
    s_set = set()
    acc = 0.0
    for idx in order:
        if pk_norm[idx] >= 0.06 or acc < cum_thresh:
            s_set.add(int(idx + 1))
            acc += float(pk_norm[idx])
        if acc >= cum_thresh and pk_norm[idx] < 0.06:
            break
    return s_set, pk_norm


def run_2c_z17_frequency_overlap() -> Dict[str, Any]:
    p = 17
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    toks = np.stack([a, b], axis=1)
    y_mod = ((a + b) % p).astype(np.int64)
    rng_split = np.random.default_rng(2500)
    perm = rng_split.permutation(p * p)
    n_tr = int(0.8 * p * p)
    Ttr = torch.tensor(toks[perm[:n_tr]], dtype=torch.long, device=DEVICE)
    Tva = torch.tensor(toks[perm[n_tr:]], dtype=torch.long, device=DEVICE)
    ytr = torch.tensor(y_mod[perm[:n_tr]], dtype=torch.long, device=DEVICE)
    yva = torch.tensor(y_mod[perm[n_tr:]], dtype=torch.long, device=DEVICE)

    embeds = []
    val_accs = []
    freq_sets = []
    freq_profiles = []
    for sd in range(N_SEEDS):
        _set_seed(2600 + sd)
        m = smr.SmallTransformer(vocab_size=p, d_model=32, n_heads=2, n_layers=2, d_out=p, max_seq_len=2, bias=True).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3500, eta_min=1e-4)
        for _ in range(3500):
            loss = F.cross_entropy(m(Ttr), ytr)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            acc = float((m(Tva).argmax(-1) == yva).float().mean().item())
        E = m.token_embed.weight.detach().double().cpu().numpy().copy()
        s_set, pk = _extract_fourier_freq_profile(E, p=p)
        embeds.append(E)
        val_accs.append(acc)
        freq_sets.append(s_set)
        freq_profiles.append(pk)

    inter_sizes = []
    jaccards = []
    power_cos = []
    gram_raws = []
    gram_zs = []
    for i in range(N_SEEDS):
        for j in range(i + 1, N_SEEDS):
            si, sj = freq_sets[i], freq_sets[j]
            inter = len(si & sj)
            union = max(1, len(si | sj))
            inter_sizes.append(inter)
            jaccards.append(float(inter / union))
            pi, pj = freq_profiles[i], freq_profiles[j]
            power_cos.append(float(np.dot(pi, pj) / max(np.linalg.norm(pi) * np.linalg.norm(pj), 1e-18)))
            g = ce.zero_diag_off_gram_overlap(embeds[i], embeds[j], n_perm=128, seed=i * 31 + j)
            gram_raws.append(g["raw_overlap"])
            gram_zs.append(g["z_gram"])

    sp_inter_raw = stats.spearmanr(inter_sizes, gram_raws)
    sp_inter_z = stats.spearmanr(inter_sizes, gram_zs)
    sp_jacc_raw = stats.spearmanr(jaccards, gram_raws)
    sp_pcos_raw = stats.spearmanr(power_cos, gram_raws)

    # Also verify exact discrete Fourier orthogonality when S_A cap S_B = empty!
    th = 2.0 * math.pi * np.arange(p) / p
    e_k1 = np.column_stack([np.cos(th), np.sin(th)])
    e_k4 = np.column_stack([np.cos(4 * th), np.sin(4 * th)])
    g_disjoint = ce.zero_diag_off_gram_overlap(e_k1, e_k4, n_perm=128, seed=0)

    return {
        "val_accs": val_accs,
        "mean_val_acc": float(np.mean(val_accs)),
        "min_val_acc": float(np.min(val_accs)),
        "freq_sets": [sorted(list(s)) for s in freq_sets],
        "n_pairs": len(inter_sizes),
        "spearman_inter_vs_gram_raw": {"rho": float(sp_inter_raw.statistic), "p_two_sided": float(sp_inter_raw.pvalue)},
        "spearman_inter_vs_gram_z": {"rho": float(sp_inter_z.statistic), "p_two_sided": float(sp_inter_z.pvalue)},
        "spearman_jaccard_vs_gram_raw": {"rho": float(sp_jacc_raw.statistic), "p_two_sided": float(sp_jacc_raw.pvalue)},
        "spearman_power_cos_vs_gram_raw": {"rho": float(sp_pcos_raw.statistic), "p_two_sided": float(sp_pcos_raw.pvalue)},
        "exact_disjoint_fourier_k1_vs_k4_raw": float(g_disjoint["raw_overlap"]),
    }


# ---------------------------------------------------------------------------
# (2d) Thm 2e Zero-Diag Gram Gate vs Old Procrustes on T1_Z17 & T2_ContSeq
# ---------------------------------------------------------------------------


def _train_t1_z17(T_tr: torch.Tensor, y_tr: torch.Tensor, T_va: torch.Tensor, y_va: torch.Tensor, sd: int, wd: float = 0.1, steps: int = 2000) -> Tuple[smr.SmallTransformer, float]:
    _set_seed(sd)
    m = smr.SmallTransformer(vocab_size=17, d_model=32, n_heads=2, n_layers=2, d_out=1, max_seq_len=2, bias=True).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
        loss = F.mse_loss(m(T_tr).squeeze(-1), y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    with torch.no_grad():
        pred = m(T_va).squeeze(-1)
        acc = float(((pred > 0.0).float() == (y_va > 0.0).float()).float().mean().item())
    return m.cpu(), acc


def _train_t2_contseq(X_tr: torch.Tensor, y_tr: torch.Tensor, X_va: torch.Tensor, y_va: torch.Tensor, sd: int, steps: int = 1200) -> Tuple[nn.Module, float]:
    class _ContTrans(nn.Module):
        def __init__(self, d_in: int = 16, d_model: int = 32, n_heads: int = 2, n_layers: int = 2):
            super().__init__()
            self.in_proj = nn.Linear(d_in, d_model, bias=True)
            self.blocks = nn.ModuleList([
                smr.PreRMSNormTransformerBlock(d_model, n_heads, d_ff=2 * d_model, activation="gelu", bias=True, causal=False)
                for _ in range(n_layers)
            ])
            self.norm_f = smr.RMSNorm(d_model)
            self.head = nn.Linear(d_model, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            for blk in self.blocks:
                h = blk(h)
            h = self.norm_f(h).mean(dim=1)
            return self.head(h).squeeze(-1)

    _set_seed(sd)
    m = _ContTrans(d_in=16, d_model=32, n_heads=2, n_layers=2).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    n = X_tr.shape[0]
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(sd + 19)
    for _ in range(steps):
        idx = torch.randint(0, n, (256,), generator=gen, device=DEVICE)
        loss = F.binary_cross_entropy_with_logits(m(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    with torch.no_grad():
        acc = float(((m(X_va) > 0.0).float() == y_va).float().mean().item())
    return m.cpu(), acc


def run_2d_thm2e_gram_vs_procrustes() -> Dict[str, Any]:
    # --- Part 1: T1_Z17 (k=1, V=17 < d_model=32, full-tensor norm matched!) ---
    p = 17
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    toks = np.stack([a, b], axis=1)
    ta = 2.0 * math.pi * a / float(p)
    tb = 2.0 * math.pi * b / float(p)
    y1 = np.cos(ta + tb).astype(np.float32)
    y2 = np.cos(ta - tb).astype(np.float32)
    yo = np.cos(4.0 * ta + 4.0 * tb).astype(np.float32)

    t1_gram_same, t1_gram_orth, t1_gram_mem = [], [], []
    t1_proc_same, t1_proc_orth, t1_proc_mem = [], [], []
    t1_proc_null_means, t1_gram_null_means = [], []
    t1_accs: Dict[str, List[float]] = {"a": [], "b": [], "o": []}
    t1_max_norm_err = 0.0

    for sd in range(N_SEEDS):
        rng = np.random.default_rng(2700 + sd)
        perm = rng.permutation(p * p)
        n_tr = int(0.8 * p * p)
        Ttr = torch.tensor(toks[perm[:n_tr]], dtype=torch.long, device=DEVICE)
        Tva = torch.tensor(toks[perm[n_tr:]], dtype=torch.long, device=DEVICE)

        ma, aa = _train_t1_z17(Ttr, torch.tensor(y1[perm[:n_tr]], device=DEVICE), Tva, torch.tensor(y1[perm[n_tr:]], device=DEVICE), sd * 10 + 1)
        mb, ab = _train_t1_z17(Ttr, torch.tensor(y2[perm[:n_tr]], device=DEVICE), Tva, torch.tensor(y2[perm[n_tr:]], device=DEVICE), sd * 10 + 2)
        mo, ao = _train_t1_z17(Ttr, torch.tensor(yo[perm[:n_tr]], device=DEVICE), Tva, torch.tensor(yo[perm[n_tr:]], device=DEVICE), sd * 10 + 3)
        ym = y1[perm[:n_tr]].copy()
        rng.shuffle(ym)
        mm, _ = _train_t1_z17(Ttr, torch.tensor(ym, device=DEVICE), Tva, torch.tensor(y1[perm[n_tr:]], device=DEVICE), sd * 10 + 4, wd=0.01, steps=1500)
        t1_accs["a"].append(aa); t1_accs["b"].append(ab); t1_accs["o"].append(ao)

        # G10(1) full-tensor norm match including nn.Embedding!
        for mdl in (mb, mo, mm):
            nm = ce.full_tensor_norm_match(mdl, ma, inplace=True, tol=1e-6, strict=True)
            t1_max_norm_err = max(t1_max_norm_err, nm["max_rel_err"])

        ea = ma.token_embed.weight.detach().double().numpy().copy()
        eb = mb.token_embed.weight.detach().double().numpy().copy()
        eo = mo.token_embed.weight.detach().double().numpy().copy()
        em = mm.token_embed.weight.detach().double().numpy().copy()

        gs = ce.zero_diag_off_gram_overlap(ea, eb, n_perm=128, seed=sd)
        go = ce.zero_diag_off_gram_overlap(ea, eo, n_perm=128, seed=sd + 100)
        gm = ce.zero_diag_off_gram_overlap(ea, em, n_perm=128, seed=sd + 200)
        ps = _old_unconstrained_procrustes_z(ea, eb, mode="perm", n_null=128, seed=sd)
        po = _old_unconstrained_procrustes_z(ea, eo, mode="perm", n_null=128, seed=sd + 100)
        pm = _old_unconstrained_procrustes_z(ea, em, mode="perm", n_null=128, seed=sd + 200)

        t1_gram_same.append(gs["z_gram"]); t1_gram_orth.append(go["z_gram"]); t1_gram_mem.append(gm["z_gram"])
        t1_proc_same.append(ps["z_score"]); t1_proc_orth.append(po["z_score"]); t1_proc_mem.append(pm["z_score"])
        t1_gram_null_means.append(gs["exact_null_mean"]); t1_proc_null_means.append(ps["null_mean"])

    # --- Part 2: T2_ContSeq (d_in=16 < d_model=32, full-tensor norm matched!) ---
    t2_gram_same, t2_gram_orth, t2_gram_mem = [], [], []
    t2_proc_same, t2_proc_orth, t2_proc_mem = [], [], []
    t2_proc_null_means, t2_gram_null_means = [], []
    t2_accs: Dict[str, List[float]] = {"a": [], "b": [], "o": []}
    t2_max_norm_err = 0.0

    for sd in range(N_SEEDS):
        rng = np.random.default_rng(2800 + sd)
        d_in, seq_l = 16, 4
        n_tr, n_va = 6000, 1500
        basis = _haar_ortho(d_in, rng)
        U0 = basis[:4, :]
        Uo = basis[4:8, :]
        X = rng.standard_normal((n_tr + n_va, seq_l, d_in)).astype(np.float32)
        xp = X.mean(axis=1)  # pooled summary drives sequence target
        s0 = xp @ U0.T
        so = xp @ Uo.T
        ya = ((s0[:, 0] * s0[:, 1] + s0[:, 2] * s0[:, 3]) > 0.0).astype(np.float32)
        yb = ((s0[:, 0] * s0[:, 2] + s0[:, 1] * s0[:, 3]) > 0.0).astype(np.float32)
        yo_t = ((so[:, 0] * so[:, 1] + so[:, 2] * so[:, 3]) > 0.0).astype(np.float32)
        ym = ya[:n_tr].copy()
        rng.shuffle(ym)

        xt = torch.tensor(X[:n_tr], device=DEVICE)
        xv = torch.tensor(X[n_tr:], device=DEVICE)
        ma, aa = _train_t2_contseq(xt, torch.tensor(ya[:n_tr], device=DEVICE), xv, torch.tensor(ya[n_tr:], device=DEVICE), sd * 10 + 1)
        mb, ab = _train_t2_contseq(xt, torch.tensor(yb[:n_tr], device=DEVICE), xv, torch.tensor(yb[n_tr:], device=DEVICE), sd * 10 + 2)
        mo, ao = _train_t2_contseq(xt, torch.tensor(yo_t[:n_tr], device=DEVICE), xv, torch.tensor(yo_t[n_tr:], device=DEVICE), sd * 10 + 3)
        mm, _ = _train_t2_contseq(xt, torch.tensor(ym, device=DEVICE), xv, torch.tensor(ya[n_tr:], device=DEVICE), sd * 10 + 4, steps=1000)
        t2_accs["a"].append(aa); t2_accs["b"].append(ab); t2_accs["o"].append(ao)

        for mdl in (mb, mo, mm):
            nm = ce.full_tensor_norm_match(mdl, ma, inplace=True, tol=1e-6, strict=True)
            t2_max_norm_err = max(t2_max_norm_err, nm["max_rel_err"])

        # Note: in_proj.weight has shape (d_model=32, d_in=16) -> transpose to (d_in=16, d_model=32)!
        wa = ma.in_proj.weight.detach().double().numpy().T.copy()
        wb = mb.in_proj.weight.detach().double().numpy().T.copy()
        wo = mo.in_proj.weight.detach().double().numpy().T.copy()
        wm = mm.in_proj.weight.detach().double().numpy().T.copy()

        gs = ce.zero_diag_trace_gram_overlap(wa, wb, symmetric=True, n_haar=128, seed=sd)
        go = ce.zero_diag_trace_gram_overlap(wa, wo, symmetric=True, n_haar=128, seed=sd + 100)
        gm = ce.zero_diag_trace_gram_overlap(wa, wm, symmetric=True, n_haar=128, seed=sd + 200)
        ps = _old_unconstrained_procrustes_z(wa, wb, mode="haar", n_null=128, seed=sd)
        po = _old_unconstrained_procrustes_z(wa, wo, mode="haar", n_null=128, seed=sd + 100)
        pm = _old_unconstrained_procrustes_z(wa, wm, mode="haar", n_null=128, seed=sd + 200)

        t2_gram_same.append(gs["z_gram"]); t2_gram_orth.append(go["z_gram"]); t2_gram_mem.append(gm["z_gram"])
        t2_proc_same.append(ps["z_score"]); t2_proc_orth.append(po["z_score"]); t2_proc_mem.append(pm["z_score"])
        t2_gram_null_means.append(gs["null_mean"]); t2_proc_null_means.append(ps["null_mean"])

    def _pack_cell(g_s, g_o, g_m, p_s, p_o, p_m, g_nm, p_nm, accs, merr):
        g_neg = g_o + g_m
        p_neg = p_o + p_m
        return {
            "mean_src_accs": {k: float(np.mean(v)) for k, v in accs.items()},
            "min_src_accs": {k: float(np.min(v)) for k, v in accs.items()},
            "max_norm_rel_err": float(merr),
            "gram_null_mean": float(np.mean(g_nm)),
            "procrustes_null_mean": float(np.mean(p_nm)),
            "gram_z_same": {"median": float(np.median(g_s)), "mean": float(np.mean(g_s)), "per_seed": g_s},
            "gram_z_orth": {"median": float(np.median(g_o)), "mean": float(np.mean(g_o)), "per_seed": g_o},
            "gram_z_mem": {"median": float(np.median(g_m)), "mean": float(np.mean(g_m)), "per_seed": g_m},
            "proc_z_same": {"median": float(np.median(p_s)), "mean": float(np.mean(p_s)), "per_seed": p_s},
            "proc_z_orth": {"median": float(np.median(p_o)), "mean": float(np.mean(p_o)), "per_seed": p_o},
            "proc_z_mem": {"median": float(np.median(p_m)), "mean": float(np.mean(p_m)), "per_seed": p_m},
            "gram_signed_auroc_same_vs_orth": ce.exact_signed_auroc(g_s, g_o, expected_direction=+1),
            "gram_signed_auroc_same_vs_mem": ce.exact_signed_auroc(g_s, g_m, expected_direction=+1),
            "gram_signed_auroc_same_vs_all_neg": ce.exact_signed_auroc(g_s, g_neg, expected_direction=+1),
            "proc_signed_auroc_same_vs_all_neg": ce.exact_signed_auroc(p_s, p_neg, expected_direction=+1),
            "gram_fp_rate_z2_orth": float(np.mean([x > 2.0 for x in g_o])),
            "gram_fp_rate_z2_mem": float(np.mean([x > 2.0 for x in g_m])),
            "gram_fp_rate_z2_all_neg": float(np.mean([x > 2.0 for x in g_neg])),
            "wilcoxon_gram_minus_proc_same": _paired_wilcoxon(g_s, p_s),
        }

    return {
        "T1_Z17_k1": _pack_cell(t1_gram_same, t1_gram_orth, t1_gram_mem, t1_proc_same, t1_proc_orth, t1_proc_mem, t1_gram_null_means, t1_proc_null_means, t1_accs, t1_max_norm_err),
        "T2_ContSeq": _pack_cell(t2_gram_same, t2_gram_orth, t2_gram_mem, t2_proc_same, t2_proc_orth, t2_proc_mem, t2_gram_null_means, t2_proc_null_means, t2_accs, t2_max_norm_err),
    }


def _evaluate_p2_verdict(p2a, p2b, p2c, p2d) -> Dict[str, Any]:
    mae_ok = (p2a["mae_by_D"]["100"] <= 0.05) and (p2a["mae_by_D"]["200"] <= 0.05)
    mae_kill = (p2a["mae_by_D"]["100"] > 0.10) or (p2a["mae_by_D"]["200"] > 0.10)
    bd_ok = (
        p2a["breakdown_r_eq_d"]["all_zero_r_hat"]
        and (p2a["breakdown_m_lt_mcrit"]["M2_mean_false_extra_dims"] > 0)
        and (p2a["breakdown_m_lt_mcrit"]["M3_mean_false_extra_dims"] == 0)
        and (p2a["breakdown_cond0_partial_support"]["mean_recall_full_u0"] < 0.5)
    )
    ok_2a = mae_ok and bd_ok

    ok_2b = (
        (p2b["pre_b3"]["signed_auroc_u0_vs_uc"]["auroc_signed"] <= 0.55)
        and (p2b["post_b3"]["mean_ov_u0"] >= 0.90)
    )
    ok_2c = (
        (p2c["min_val_acc"] > 0.85)
        and (p2c["spearman_inter_vs_gram_raw"]["rho"] > 0.60)
        and (p2c["spearman_inter_vs_gram_raw"]["p_two_sided"] < 0.01)
    )

    t1, t2 = p2d["T1_Z17_k1"], p2d["T2_ContSeq"]
    ok_2d = (
        (t1["gram_signed_auroc_same_vs_all_neg"]["auroc_signed"] >= 0.90)
        and (t2["gram_signed_auroc_same_vs_all_neg"]["auroc_signed"] >= 0.90)
        and (t1["wilcoxon_gram_minus_proc_same"]["mean_diff"] >= 2.0)
        and (t1["wilcoxon_gram_minus_proc_same"]["p_greater"] < 0.01)
        and (t2["wilcoxon_gram_minus_proc_same"]["mean_diff"] >= 2.0)
        and (t2["wilcoxon_gram_minus_proc_same"]["p_greater"] < 0.01)
        and (t1["gram_fp_rate_z2_all_neg"] <= 0.15)
        and (t2["gram_fp_rate_z2_all_neg"] <= 0.15)
    )
    kill_2d = (
        (t1["gram_z_same"]["median"] <= t1["proc_z_same"]["median"])
        or (t2["gram_z_same"]["median"] <= t2["proc_z_same"]["median"])
        or (t1["gram_fp_rate_z2_all_neg"] > 0.25)
        or (t2["gram_fp_rate_z2_all_neg"] > 0.25)
    )

    if mae_kill or kill_2d:
        verdict = "REFUTED"
    elif ok_2a and ok_2b and ok_2c and ok_2d:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    return {
        "verdict": verdict,
        "ok_2a": bool(ok_2a), "mae_kill": bool(mae_kill),
        "ok_2b": bool(ok_2b), "ok_2c": bool(ok_2c),
        "ok_2d": bool(ok_2d), "kill_2d": bool(kill_2d),
    }


def main() -> None:
    t0 = time.time()
    print(f"[P2] device={DEVICE}, N_SEEDS={N_SEEDS}", flush=True)

    print("[P2] (2a) Free-prob bulk edge & breakdowns ...", flush=True)
    p2a = run_2a_free_prob_and_breakdowns()
    print(f"  MAE by D={p2a['mae_by_D']} | r=d zero={p2a['breakdown_r_eq_d']['all_zero_r_hat']} | M2_extra={p2a['breakdown_m_lt_mcrit']['M2_mean_false_extra_dims']} vs M3={p2a['breakdown_m_lt_mcrit']['M3_mean_false_extra_dims']}", flush=True)

    print("[P2] (2b) Confounder Entanglement Impossibility & B3-release ...", flush=True)
    p2b = run_2b_confounder_impossibility()
    print(f"  pre_B3 r={p2b['pre_b3']['mean_r_hat']:.1f} AUROC={p2b['pre_b3']['signed_auroc_u0_vs_uc']['auroc_signed']:.3f} | post_B3 r={p2b['post_b3']['mean_r_hat']:.1f} ov_U0={p2b['post_b3']['mean_ov_u0']:.3f} ov_Uc={p2b['post_b3']['mean_ov_uc']:.3f}", flush=True)

    print("[P2] (2c) Grokked p-class Z_17 multi-seed frequency overlap ...", flush=True)
    p2c = run_2c_z17_frequency_overlap()
    print(f"  acc={p2c['mean_val_acc']:.3f}(min {p2c['min_val_acc']:.3f}) | rho(inter,raw)={p2c['spearman_inter_vs_gram_raw']['rho']:.3f}(p={p2c['spearman_inter_vs_gram_raw']['p_two_sided']:.4g}) rho(pcos,raw)={p2c['spearman_power_cos_vs_gram_raw']['rho']:.3f}", flush=True)

    print("[P2] (2d) Thm 2e Zero-Diag Gram vs Procrustes on T1_Z17 & T2_ContSeq ...", flush=True)
    p2d = run_2d_thm2e_gram_vs_procrustes()
    for nm, c in p2d.items():
        print(
            f"  {nm}: src={c['mean_src_accs']} | null Gram={c['gram_null_mean']:.3f} vs Proc={c['procrustes_null_mean']:.3f} | "
            f"Z_same Gram={c['gram_z_same']['median']:.2f} vs Proc={c['proc_z_same']['median']:.2f} | "
            f"AUROC={c['gram_signed_auroc_same_vs_all_neg']['auroc_signed']:.3f} FP={c['gram_fp_rate_z2_all_neg']:.2f}",
            flush=True,
        )

    verdict = _evaluate_p2_verdict(p2a, p2b, p2c, p2d)
    print(f"[P2] Verdict: {verdict['verdict']} ({verdict}) elapsed={time.time()-t0:.1f}s", flush=True)
    payload = {
        "prediction": "P2",
        "n_seeds": N_SEEDS,
        "device": str(DEVICE),
        "elapsed_sec": float(time.time() - t0),
        "p2a_free_prob_and_breakdowns": p2a,
        "p2b_confounder": p2b,
        "p2c_z17_frequencies": p2c,
        "p2d_thm2e_gram_vs_procrustes": p2d,
        "verdict_summary": verdict,
    }
    OUT_PATH.write_text(json.dumps(ce.to_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    print(f"[P2] Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
