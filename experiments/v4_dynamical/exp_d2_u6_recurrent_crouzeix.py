"""D2 (N=5, RTX 4080): Theorem U6 (Stateful Recurrent Causal Haar Null, Free-Prob Breakdown & Crouzeix Contraction).

Lightweight prototype verification suite for small-matrix-weight-physics v1.1.0.
Outputs results/v4_dynamical/exp_d2_u6_recurrent_crouzeix.json (strict allow_nan=False).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.linalg import expm
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results" / "v4_dynamical"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import small_matrix_rmt as smr  # noqa: E402
from small_matrix_rmt import runtime as rt  # noqa: E402

SEEDS: List[int] = [0, 1, 2, 3, 4]


def _get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for D2 verification.")
    return torch.device("cuda")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float encountered in JSON payload: {v!r}")
        return v
    return obj


def _summarize(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _safe_stat_dict(d: Dict[str, float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        fv = float(v)
        if math.isfinite(fv):
            out[k] = fv
        else:
            out[k] = None
            out[f"{k}_is_inf"] = True
            out[f"{k}_sign"] = 1 if fv > 0 else -1
    return out


def _compare_paired(a: Sequence[float], b: Sequence[float], direction: str = "lt") -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    wins = int(np.sum(xa < xb)) if direction == "lt" else int(np.sum(xa > xb))
    return {
        "n": int(xa.size),
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "diff_mean": float(np.mean(diff)),
        "diff_std": float(np.std(diff, ddof=1)) if xa.size > 1 else 0.0,
        "wins_a_over_b": f"{wins}/{int(xa.size)}",
        "wins_count": wins,
        "direction": direction,
        "paired_t_test": _safe_stat_dict(rt.student_t_test(xa, xb, paired=True)),
        "mann_whitney_u": _safe_stat_dict(rt.mann_whitney_u(xa, xb)),
    }


def _make_ar1_sequences(n_seq: int, seq_len: int, d_in: int, rho: float, seed: int, anisotropic: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if anisotropic:
        scales = np.exp(-np.linspace(0.0, 2.2, d_in))
        scales = scales / np.sqrt(np.mean(scales ** 2))
    else:
        scales = np.ones(d_in, dtype=np.float64)
    x = np.empty((n_seq, seq_len, d_in), dtype=np.float64)
    x[:, 0, :] = rng.standard_normal((n_seq, d_in)) * scales
    sc = math.sqrt(1.0 - rho * rho)
    for t in range(1, seq_len):
        x[:, t, :] = rho * x[:, t - 1, :] + sc * rng.standard_normal((n_seq, d_in)) * scales
    return x


def _signed_perm_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    """Exact orthogonal signed permutation matrix (zero float64 rounding / pseudospectrum noise)."""
    perm = rng.permutation(d)
    signs = rng.choice([-1.0, 1.0], size=d)
    p = np.zeros((d, d), dtype=np.float64)
    p[np.arange(d), perm] = signs
    return p


def _haar_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]


def run_d2a_recurrent_haar(device: torch.device) -> Dict[str, Any]:
    """Thm U6(a)-(b): Three strictly apples-to-apples, honest D2a evaluation blocks.

    (a) D2a_causal_haar_temporal: pr_cond_repcore_localize(..., temporal_mode=True)
        on 36 pair-layer slots/seed (180 total) + trained nonlinear spatiotemporal GRU.
    (b) D2a_same_operator_anisotropic_free_prob: EXACT SAME operator grassmann_proj_mean
        and EXACT SAME denominator (9 (group, layer) decompositions = 144 evals/seed,
        45 matrices across 5 seeds) on M=4 independent rank-4 matrices inside a shared
        d_eff=6 subspace V_eff of R^16, comparing hard Voiculescu lambda_+^{free}(4,0.25)=0.75
        against the active-subspace finite-d empirical Haar null inside V_eff (n_null=24).
    (c) D2a_driven_cov_confound_diagnostic: separate 9-matrix diagnostic on naive driven
        cross-covariance W_eff = H_l^T X / N (NO /36 label, NO cross-denominator t-test),
        recording both Voiculescu spikes and static grassmann_proj_mean pm['r_hat'] spikes.
    """
    d_in, d_hid, seq_len = 16, 64, 10
    d_eff, r_aniso, m_aniso, n_null_aniso = 6, 4, 4, 24
    n_groups = 3
    n_layers = 3
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3)]
    n_matrices_per_seed = n_groups * n_layers

    # Block (a): Causal Haar temporal control (36 pair-layer slots/seed) + trained nonlinear GRU
    fp_haar_per_seed: List[int] = []
    lin_r2_per_seed: List[float] = []
    val_acc_a_per_seed: List[float] = []
    val_acc_b_per_seed: List[float] = []
    k_star_per_seed: List[int] = []
    z_cond_all: List[List[float]] = []
    dc_all: List[List[float]] = []
    p_emp_all: List[List[float]] = []
    r_eff_all: List[List[int]] = []

    # Block (b): Same-operator anisotropic free-prob breakdown (9 matrices/seed, 45 total)
    aniso_fp_voic_per_seed: List[int] = []
    aniso_fp_haar_per_seed: List[int] = []
    aniso_mat_fp_voic_per_seed: List[int] = []
    aniso_mat_fp_haar_per_seed: List[int] = []
    aniso_mu_haar_per_seed: List[float] = []
    aniso_sd_haar_per_seed: List[float] = []
    aniso_disc_per_seed: List[float] = []
    aniso_max_eval_per_seed: List[float] = []
    aniso_per_matrix_fp_voic: List[int] = []
    aniso_per_matrix_fp_haar: List[int] = []
    aniso_lam_free_nom: float = float(smr.free_prob_bulk_edge(m_aniso, r_aniso / d_in)["lambda_plus"])
    aniso_lam_free_eff: float = float(smr.free_prob_bulk_edge(m_aniso, r_aniso / d_eff)["lambda_plus"])

    # Block (c): Driven cross-covariance confound diagnostic (9 matrices/seed, separate)
    diag_free_spikes_per_seed: List[int] = []
    diag_static_haar_rhat_per_seed: List[int] = []
    diag_disc_per_seed: List[float] = []
    diag_lam_free_per_seed: List[float] = []

    for seed in SEEDS:
        # (a-i) Untrained 36-slot causal Haar control (3 groups x 4 pairs x 3 layers = 36 slots)
        x_probe_untr = _make_ar1_sequences(96, seq_len, d_in, rho=0.75, seed=300 + seed, anisotropic=True)
        fp_haar = 0

        # (b) Same-operator anisotropic free-prob accumulators for this seed
        aniso_fp_voic = 0
        aniso_fp_haar = 0
        aniso_mat_fp_voic = 0
        aniso_mat_fp_haar = 0
        aniso_mus: List[float] = []
        aniso_sds: List[float] = []
        aniso_discs: List[float] = []
        aniso_max_evals: List[float] = []

        # (c) Driven cross-covariance diagnostic accumulators for this seed
        diag_free_spikes = 0
        diag_static_rhat = 0
        diag_disc_vals: List[float] = []
        diag_lam_free_vals: List[float] = []

        for grp in range(n_groups):
            untrained_cpu: List[smr.SmallRecurrentTrunk] = []
            untrained_gpu: List[smr.SmallRecurrentTrunk] = []
            for m in range(4):
                torch.manual_seed(4000 + seed * 100 + grp * 10 + m)
                mdl = smr.SmallRecurrentTrunk(d_in, d_hid, n_layers=n_layers, d_out=1, cell="rnn").eval()
                untrained_cpu.append(mdl)
                mdl_g = smr.SmallRecurrentTrunk(d_in, d_hid, n_layers=n_layers, d_out=1, cell="rnn").to(device).eval()
                mdl_g.load_state_dict(mdl.state_dict())
                untrained_gpu.append(mdl_g)

            for p_idx, (ia, ib) in enumerate(pairs):
                loc = smr.pr_cond_repcore_localize(
                    untrained_cpu[ia],
                    untrained_cpu[ib],
                    temporal_mode=True,
                    probe_sequences=x_probe_untr,
                    n_null=24,
                    z_thresh=2.5,
                    dc_thresh=0.04,
                    q_cca=4,
                    ridge_frac=2e-2,
                    seed=5000 + seed * 100 + grp * 20 + p_idx,
                )
                for l_i in range(n_layers):
                    if loc["z_cond_per_layer"][l_i] > 2.5 and loc["delta_c_per_layer"][l_i] > 0.04:
                        fp_haar += 1

            # Diagnostic (c): naive driven cross-covariance W_eff = H_l^T X / N (9 matrices/seed)
            with torch.no_grad():
                xt_p = torch.tensor(x_probe_untr, dtype=torch.float32, device=device)
                xf = x_probe_untr[:, seq_len // 2 :, :].reshape(-1, d_in)
                states_list = [
                    [s[:, seq_len // 2 :, :].reshape(-1, d_hid).cpu().numpy().astype(np.float64) for s in mg.forward_states(xt_p)]
                    for mg in untrained_gpu
                ]
            for l_i in range(n_layers):
                # Same-operator anisotropic U6(b) test on exact 9 (group, layer) slots
                slot_seed = 12000 + seed * 100 + grp * 10 + l_i
                rng_aniso = np.random.default_rng(slot_seed)
                v_eff = smr.sample_orthonormal_basis(d_eff, d_in, seed=slot_seed)
                w_aniso_list = [rng_aniso.standard_normal((r_aniso, d_eff)) @ v_eff for _ in range(m_aniso)]
                pm_aniso = smr.grassmann_proj_mean(
                    w_aniso_list,
                    r_list=r_aniso,
                    use_deflated_null=False,
                    canonical_balance=False,
                )
                lam_nom = float(pm_aniso["lambda_plus_free"])
                evals_aniso = np.asarray(pm_aniso["evals"], dtype=np.float64)
                p_sub = [0.5 * ((v_eff @ p @ v_eff.T) + (v_eff @ p @ v_eff.T).T) for p in pm_aniso["P_list"]]
                null_max = np.empty(n_null_aniso, dtype=np.float64)
                for b in range(n_null_aniso):
                    acc = p_sub[0].copy()
                    for m_idx in range(1, m_aniso):
                        rm = _haar_orth(d_eff, rng_aniso)
                        acc = acc + rm @ p_sub[m_idx] @ rm.T
                    acc *= 1.0 / float(m_aniso)
                    null_max[b] = float(np.linalg.eigvalsh(0.5 * (acc + acc.T))[-1])
                mu_h = float(np.mean(null_max))
                sd_h = float(np.std(null_max, ddof=1))
                n_v = int(np.sum(evals_aniso > lam_nom + 1e-6))
                n_h = int(np.sum(evals_aniso > mu_h + 3.0 * sd_h))
                aniso_fp_voic += n_v
                aniso_fp_haar += n_h
                aniso_mat_fp_voic += int(n_v > 0)
                aniso_mat_fp_haar += int(n_h > 0)
                aniso_per_matrix_fp_voic.append(n_v)
                aniso_per_matrix_fp_haar.append(n_h)
                aniso_mus.append(mu_h)
                aniso_sds.append(sd_h)
                aniso_discs.append(mu_h - lam_nom)
                aniso_max_evals.append(float(evals_aniso[0]))

                # Diagnostic (c): naive driven cross-covariance W_eff = H_l^T X / N
                w_eff_list = [(states_list[m][l_i].T @ xf) / float(xf.shape[0]) for m in range(4)]
                pm_diag = smr.grassmann_proj_mean(
                    w_eff_list,
                    r_list=4,
                    use_deflated_null=True,
                    n_null=24,
                    z_stop=2.5,
                    seed=6000 + seed * 100 + grp * 10 + l_i,
                    canonical_balance=False,
                )
                lam_diag = float(pm_diag["lambda_plus_free"])
                diag_lam_free_vals.append(lam_diag)
                diag_free_spikes += int(np.sum(np.asarray(pm_diag["evals"], dtype=np.float64) > lam_diag + 1e-6))
                diag_static_rhat += int(pm_diag["r_hat"])
                if pm_diag["discrepancy_haar_minus_free"] is not None:
                    diag_disc_vals.append(float(pm_diag["discrepancy_haar_minus_free"]))

        fp_haar_per_seed.append(fp_haar)
        aniso_fp_voic_per_seed.append(aniso_fp_voic)
        aniso_fp_haar_per_seed.append(aniso_fp_haar)
        aniso_mat_fp_voic_per_seed.append(aniso_mat_fp_voic)
        aniso_mat_fp_haar_per_seed.append(aniso_mat_fp_haar)
        aniso_mu_haar_per_seed.append(float(np.mean(aniso_mus)))
        aniso_sd_haar_per_seed.append(float(np.mean(aniso_sds)))
        aniso_disc_per_seed.append(float(np.mean(aniso_discs)))
        aniso_max_eval_per_seed.append(float(np.mean(aniso_max_evals)))

        diag_free_spikes_per_seed.append(diag_free_spikes)
        diag_static_haar_rhat_per_seed.append(diag_static_rhat)
        diag_disc_per_seed.append(float(np.mean(diag_disc_vals)))
        diag_lam_free_per_seed.append(float(np.mean(diag_lam_free_vals)))

        # (a-ii) Trained nonlinear cross-time bilinear stateful GRU trunks (N=5 pairs)
        u0 = smr.sample_orthonormal_basis(4, d_in, seed=7000 + seed)
        x_tr = _make_ar1_sequences(6000, seq_len, d_in, rho=0.75, seed=7100 + seed)
        x_va = _make_ar1_sequences(1500, seq_len, d_in, rho=0.75, seed=7200 + seed)
        z_tr = np.einsum("bti,ri->btr", x_tr, u0)
        z_va = np.einsum("bti,ri->btr", x_va, u0)
        sig_tr = z_tr[:, seq_len - 3, 0] * z_tr[:, seq_len - 1, 1] + z_tr[:, seq_len - 2, 2] * z_tr[:, seq_len - 1, 3]
        sig_va = z_va[:, seq_len - 3, 0] * z_va[:, seq_len - 1, 1] + z_va[:, seq_len - 2, 2] * z_va[:, seq_len - 1, 3]
        y_tr = (sig_tr > 0.0).astype(np.float32)
        y_va = (sig_va > 0.0).astype(np.float32)

        coef, _, _, _ = np.linalg.lstsq(x_tr.reshape(x_tr.shape[0], -1), sig_tr, rcond=None)
        pred_lin = x_va.reshape(x_va.shape[0], -1) @ coef
        lin_r2 = float(1.0 - np.sum((sig_va - pred_lin) ** 2) / np.sum((sig_va - sig_va.mean()) ** 2))
        lin_r2_per_seed.append(lin_r2)

        trained_cpu: List[smr.SmallRecurrentTrunk] = []
        pair_accs: List[float] = []
        xt_tr = torch.tensor(x_tr, dtype=torch.float32, device=device)
        yt_tr = torch.tensor(y_tr[:, None], dtype=torch.float32, device=device)
        xt_va = torch.tensor(x_va, dtype=torch.float32, device=device)
        for m in range(2):
            torch.manual_seed(8000 + seed * 10 + m)
            rnn = smr.SmallRecurrentTrunk(d_in, d_hid, n_layers=3, d_out=1, cell="gru").to(device)
            opt = torch.optim.AdamW(rnn.parameters(), lr=4e-3, weight_decay=2e-3)
            gen = torch.Generator(device=device)
            gen.manual_seed(8500 + seed * 10 + m)
            rnn.train()
            for _ in range(700):
                idx = torch.randint(0, x_tr.shape[0], (256,), generator=gen, device=device)
                logits = rnn(xt_tr[idx])[:, -1, :]
                loss = F.binary_cross_entropy_with_logits(logits, yt_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            rnn.eval()
            with torch.no_grad():
                preds = (rnn(xt_va)[:, -1, :].squeeze(-1).cpu().numpy() > 0.0).astype(np.float32)
                pair_accs.append(float(np.mean(preds == y_va)))
            trained_cpu.append(rnn.cpu().eval())

        loc_tr = smr.pr_cond_repcore_localize(
            trained_cpu[0],
            trained_cpu[1],
            temporal_mode=True,
            probe_sequences=x_va[:160],
            n_null=24,
            z_thresh=2.5,
            dc_thresh=0.04,
            q_cca=4,
            ridge_frac=2e-2,
            seed=9000 + seed,
        )
        val_acc_a_per_seed.append(pair_accs[0])
        val_acc_b_per_seed.append(pair_accs[1])
        k_star_per_seed.append(int(loc_tr["k_star_pred"]))
        z_cond_all.append([float(v) for v in loc_tr["z_cond_per_layer"]])
        dc_all.append([float(v) for v in loc_tr["delta_c_per_layer"]])
        p_emp_all.append([float(v) for v in loc_tr["p_emp_per_layer"]])
        r_eff_all.append([int(v) for v in loc_tr["r_eff_per_layer"]])
        print(
            f"  [D2a] seed={seed}: CausalHaarFP={fp_haar}/36  "
            f"AnisoSameOp(Voic={aniso_fp_voic}[{aniso_mat_fp_voic}/9] vs Haar={aniso_fp_haar}[{aniso_mat_fp_haar}/9], "
            f"disc={np.mean(aniso_discs):+.4f})  "
            f"DiagCovX(9mat: free={diag_free_spikes}, static_r_hat={diag_static_rhat})  "
            f"lin_R2={lin_r2:.4f}  acc=({pair_accs[0]:.3f},{pair_accs[1]:.3f})  "
            f"k*={loc_tr['k_star_pred']}  z={np.round(loc_tr['z_cond_per_layer'], 2).tolist()}"
        )

    return {
        "D2a_causal_haar_temporal": {
            "operator": "pr_cond_repcore_localize(temporal_mode=True)",
            "denominator_description": "3 groups x 4 pairs x 3 layers = 36 pair-layer slots per seed (180 total)",
            "total_slots_per_seed": 36,
            "n_groups_per_seed": n_groups,
            "untrained_haar_fp_per_seed": fp_haar_per_seed,
            "untrained_haar_fp_summary": _summarize([float(x) for x in fp_haar_per_seed]),
            "total_fp_across_seeds": int(sum(fp_haar_per_seed)),
            "total_slots_across_seeds": 36 * len(SEEDS),
            "trained_nonlinear_gru": {
                "lin_r2_per_seed": lin_r2_per_seed,
                "lin_r2_summary": _summarize(lin_r2_per_seed),
                "val_acc_a_per_seed": val_acc_a_per_seed,
                "val_acc_b_per_seed": val_acc_b_per_seed,
                "val_acc_pooled_summary": _summarize(val_acc_a_per_seed + val_acc_b_per_seed),
                "k_star_pred_per_seed": k_star_per_seed,
                "k_star_pred_summary": _summarize([float(x) for x in k_star_per_seed]),
                "z_cond_per_layer_per_seed": z_cond_all,
                "z_cond_per_layer_mean": np.mean(np.asarray(z_cond_all), axis=0).tolist(),
                "z_cond_per_layer_std": np.std(np.asarray(z_cond_all), axis=0, ddof=1).tolist(),
                "delta_c_per_layer_per_seed": dc_all,
                "delta_c_per_layer_mean": np.mean(np.asarray(dc_all), axis=0).tolist(),
                "delta_c_per_layer_std": np.std(np.asarray(dc_all), axis=0, ddof=1).tolist(),
                "p_emp_per_layer_per_seed": p_emp_all,
                "r_eff_per_layer_per_seed": r_eff_all,
            },
        },
        "D2a_same_operator_anisotropic_free_prob": {
            "operator": "grassmann_proj_mean(r_list=4, canonical_balance=False)",
            "denominator_description": (
                "3 groups x 3 layers = 9 (group, layer) decompositions per seed "
                "(45 matrices across 5 seeds; 144 total / 54 active / 36 top-r eigenvalues per seed)"
            ),
            "d_in": d_in,
            "d_eff": d_eff,
            "r_rank": r_aniso,
            "M_models": m_aniso,
            "n_null": n_null_aniso,
            "n_groups_per_seed": n_groups,
            "n_layers_per_seed": n_layers,
            "n_matrices_per_seed": n_matrices_per_seed,
            "n_total_evals_per_seed": n_matrices_per_seed * d_in,
            "n_active_evals_per_seed": n_matrices_per_seed * d_eff,
            "n_top_r_slots_per_seed": n_matrices_per_seed * r_aniso,
            "alpha_nominal": float(r_aniso / d_in),
            "alpha_effective": float(r_aniso / d_eff),
            "lambda_plus_free_nominal": aniso_lam_free_nom,
            "lambda_plus_free_effective": aniso_lam_free_eff,
            "mu_haar_aniso_per_seed": aniso_mu_haar_per_seed,
            "mu_haar_aniso_summary": _summarize(aniso_mu_haar_per_seed),
            "sd_haar_aniso_per_seed": aniso_sd_haar_per_seed,
            "sd_haar_aniso_summary": _summarize(aniso_sd_haar_per_seed),
            "max_eval_per_matrix_mean_per_seed": aniso_max_eval_per_seed,
            "max_eval_per_matrix_summary": _summarize(aniso_max_eval_per_seed),
            "discrepancy_haar_minus_free_per_seed": aniso_disc_per_seed,
            "discrepancy_haar_minus_free_summary": _summarize(aniso_disc_per_seed),
            "n_fp_voiculescu_aniso_per_seed": aniso_fp_voic_per_seed,
            "n_fp_voiculescu_aniso_summary": _summarize([float(x) for x in aniso_fp_voic_per_seed]),
            "n_fp_haar_aniso_per_seed": aniso_fp_haar_per_seed,
            "n_fp_haar_aniso_summary": _summarize([float(x) for x in aniso_fp_haar_per_seed]),
            "n_matrices_fp_voiculescu_aniso_per_seed": aniso_mat_fp_voic_per_seed,
            "n_matrices_fp_voiculescu_aniso_summary": _summarize([float(x) for x in aniso_mat_fp_voic_per_seed]),
            "n_matrices_fp_haar_aniso_per_seed": aniso_mat_fp_haar_per_seed,
            "n_matrices_fp_haar_aniso_summary": _summarize([float(x) for x in aniso_mat_fp_haar_per_seed]),
            "total_fp_voiculescu_aniso_across_seeds": int(sum(aniso_fp_voic_per_seed)),
            "total_fp_haar_aniso_across_seeds": int(sum(aniso_fp_haar_per_seed)),
            "total_matrices_fp_voiculescu_aniso_across_seeds": int(sum(aniso_mat_fp_voic_per_seed)),
            "total_matrices_fp_haar_aniso_across_seeds": int(sum(aniso_mat_fp_haar_per_seed)),
            "total_matrices_across_seeds": n_matrices_per_seed * len(SEEDS),
            "per_matrix_fp_voiculescu_aniso": aniso_per_matrix_fp_voic,
            "per_matrix_fp_haar_aniso": aniso_per_matrix_fp_haar,
            "same_op_haar_vs_voiculescu_per_seed_comparison": _compare_paired(
                [float(x) for x in aniso_fp_haar_per_seed],
                [float(x) for x in aniso_fp_voic_per_seed],
                "lt",
            ),
            "same_op_haar_vs_voiculescu_per_matrix_comparison": _compare_paired(
                [float(x) for x in aniso_per_matrix_fp_haar],
                [float(x) for x in aniso_per_matrix_fp_voic],
                "lt",
            ),
        },
        "D2a_driven_cov_confound_diagnostic": {
            "role": "diagnostic_only_shared_CovX_confound_no_cross_denominator_comparison",
            "operator": "grassmann_proj_mean(W_eff = H_l^T X / N, r_list=4, use_deflated_null=True, canonical_balance=False)",
            "denominator_description": (
                "3 groups x 3 layers = 9 (group, layer) cross-covariance matrices per seed "
                "(45 matrices across 5 seeds; 144 eigenvalues per seed)"
            ),
            "n_matrices_per_seed": n_matrices_per_seed,
            "n_total_evals_per_seed": n_matrices_per_seed * d_in,
            "lambda_plus_free_per_seed": diag_lam_free_per_seed,
            "n_eig_gt_free_per_seed": diag_free_spikes_per_seed,
            "n_eig_gt_free_summary": _summarize([float(x) for x in diag_free_spikes_per_seed]),
            "static_haar_r_hat_spikes_per_seed": diag_static_haar_rhat_per_seed,
            "static_haar_r_hat_spikes_summary": _summarize([float(x) for x in diag_static_haar_rhat_per_seed]),
            "discrepancy_static_haar_minus_free_per_seed": diag_disc_per_seed,
            "discrepancy_static_haar_minus_free_summary": _summarize(diag_disc_per_seed),
            "note": (
                "Shared input covariance Cov(X) and finite-sample X realization confound static "
                "H_l^T X under both Voiculescu lambda_+^{free}=0.75 and static Haar deflated null "
                "pm['r_hat']; therefore stateful RNNs require Theorem U6(a) pre-linear causal rotation."
            ),
        },
    }


def run_d2b_crouzeix() -> Dict[str, Any]:
    """Thm U6(c): Crouzeix-Palencia non-normal vs normal controls (continuous & discrete)."""
    d_c = 16
    g_nn_base = -0.25 * np.eye(d_c) + 4.0 * np.diag(np.ones(d_c - 1), k=1)
    g_norm_base = -0.25 * np.eye(d_c) + 0.1 * (np.diag(np.ones(d_c - 1), k=1) - np.diag(np.ones(d_c - 1), k=-1))
    a_nn_base = 0.85 * np.eye(d_c) + 1.2 * np.diag(np.ones(d_c - 1), k=1)
    a_norm_base = 0.85 * np.eye(d_c)

    t_grid = np.unique(np.concatenate(([0.0], np.logspace(-2, math.log10(60.0), 48))))
    k_grid = list(range(65))

    cont_nn_recs, cont_norm_recs = [], []
    disc_nn_recs, disc_norm_recs = [], []
    cont_nn_curves, cont_norm_curves = [], []
    disc_nn_curves, disc_norm_curves = [], []
    haar_rot_pseudospec_alpha = []
    haar_rot_pseudospec_rho = []

    for seed in SEEDS:
        rng = np.random.default_rng(9500 + seed)
        # Signed permutations preserve exact eigenvalues (-0.25 / 0.85) of a d=16 Jordan block
        # without float64 Haar rounding pushing eigenvalues along the epsilon-pseudospectrum.
        p_rot = _signed_perm_orth(d_c, rng)
        g_nn = p_rot @ g_nn_base @ p_rot.T
        g_norm = p_rot @ g_norm_base @ p_rot.T
        a_nn = p_rot @ a_nn_base @ p_rot.T
        a_norm = p_rot @ a_norm_base @ p_rot.T

        # Companion textbook diagnostic: dense float64 Haar similarity perturbs d=16 Jordan eigenvalues
        q_haar = _haar_orth(d_c, rng)
        haar_rot_pseudospec_alpha.append(float(np.max(np.real(np.linalg.eigvals(q_haar @ g_nn_base @ q_haar.T)))))
        haar_rot_pseudospec_rho.append(float(np.max(np.abs(np.linalg.eigvals(q_haar @ a_nn_base @ q_haar.T)))))

        dc_nn = smr.diagnose_recurrent_stability(g_nn, mode="continuous", t_grid=t_grid.tolist())
        dc_norm = smr.diagnose_recurrent_stability(g_norm, mode="continuous", t_grid=t_grid.tolist())
        dd_nn = smr.diagnose_recurrent_stability(a_nn, mode="discrete", max_steps=64)
        dd_norm = smr.diagnose_recurrent_stability(a_norm, mode="discrete", max_steps=64)

        cont_nn_recs.append(dc_nn)
        cont_norm_recs.append(dc_norm)
        disc_nn_recs.append(dd_nn)
        disc_norm_recs.append(dd_norm)

        # Transient gain curves for fig10(B)
        cont_nn_curves.append([float(np.linalg.svd(expm(float(t) * g_nn), compute_uv=False)[0]) for t in t_grid])
        cont_norm_curves.append([float(np.linalg.svd(expm(float(t) * g_norm), compute_uv=False)[0]) for t in t_grid])

        p_nn = np.eye(d_c)
        p_norm = np.eye(d_c)
        c_nn = [1.0]
        c_norm = [1.0]
        for _ in range(1, len(k_grid)):
            p_nn = p_nn @ a_nn
            p_norm = p_norm @ a_norm
            c_nn.append(float(np.linalg.svd(p_nn, compute_uv=False)[0]))
            c_norm.append(float(np.linalg.svd(p_norm, compute_uv=False)[0]))
        disc_nn_curves.append(c_nn)
        disc_norm_curves.append(c_norm)

    print(
        f"  [D2b] Cont NN: alpha={cont_nn_recs[0]['spectral_abscissa']:+.3f}, "
        f"alpha_W={cont_nn_recs[0]['numerical_abscissa']:+.3f}, peak={cont_nn_recs[0]['peak_transient_gain']:.3e}, "
        f"risk={cont_nn_recs[0]['non_normal_transient_risk']}"
    )
    print(
        f"  [D2b] Disc NN: rho={disc_nn_recs[0]['spectral_radius']:.3f}, "
        f"||A||_2={disc_nn_recs[0]['operator_norm']:.3f}, w={disc_nn_recs[0]['numerical_radius']:.3f}, "
        f"peak={disc_nn_recs[0]['peak_transient_gain']:.3e}, risk={disc_nn_recs[0]['non_normal_transient_risk']}"
    )

    return {
        "dim": d_c,
        "continuous_non_normal": {
            "per_seed": cont_nn_recs,
            "peak_gain_summary": _summarize([r["peak_transient_gain"] for r in cont_nn_recs]),
            "numerical_abscissa_summary": _summarize([r["numerical_abscissa"] for r in cont_nn_recs]),
            "detection_rate": float(np.mean([r["non_normal_transient_risk"] for r in cont_nn_recs])),
        },
        "continuous_normal_control": {
            "per_seed": cont_norm_recs,
            "peak_gain_summary": _summarize([r["peak_transient_gain"] for r in cont_norm_recs]),
            "numerical_abscissa_summary": _summarize([r["numerical_abscissa"] for r in cont_norm_recs]),
            "fp_rate": float(np.mean([r["non_normal_transient_risk"] for r in cont_norm_recs])),
        },
        "discrete_non_normal": {
            "per_seed": disc_nn_recs,
            "peak_gain_summary": _summarize([r["peak_transient_gain"] for r in disc_nn_recs]),
            "operator_norm_summary": _summarize([r["operator_norm"] for r in disc_nn_recs]),
            "numerical_radius_summary": _summarize([r["numerical_radius"] for r in disc_nn_recs]),
            "detection_rate": float(np.mean([r["non_normal_transient_risk"] for r in disc_nn_recs])),
        },
        "discrete_normal_control": {
            "per_seed": disc_norm_recs,
            "peak_gain_summary": _summarize([r["peak_transient_gain"] for r in disc_norm_recs]),
            "operator_norm_summary": _summarize([r["operator_norm"] for r in disc_norm_recs]),
            "numerical_radius_summary": _summarize([r["numerical_radius"] for r in disc_norm_recs]),
            "fp_rate": float(np.mean([r["non_normal_transient_risk"] for r in disc_norm_recs])),
        },
        "pseudospectrum_note": {
            "basis_similarity_used": "exact_signed_permutation",
            "dense_haar_rot_cont_spectral_abscissa_per_seed": haar_rot_pseudospec_alpha,
            "dense_haar_rot_disc_spectral_radius_per_seed": haar_rot_pseudospec_rho,
        },
        "curves": {
            "t_grid": t_grid.tolist(),
            "cont_nn_gain_mean": np.mean(np.asarray(cont_nn_curves), axis=0).tolist(),
            "cont_nn_gain_std": np.std(np.asarray(cont_nn_curves), axis=0, ddof=1).tolist(),
            "cont_norm_gain_mean": np.mean(np.asarray(cont_norm_curves), axis=0).tolist(),
            "cont_norm_gain_std": np.std(np.asarray(cont_norm_curves), axis=0, ddof=1).tolist(),
            "k_grid": k_grid,
            "disc_nn_gain_mean": np.mean(np.asarray(disc_nn_curves), axis=0).tolist(),
            "disc_nn_gain_std": np.std(np.asarray(disc_nn_curves), axis=0, ddof=1).tolist(),
            "disc_norm_gain_mean": np.mean(np.asarray(disc_norm_curves), axis=0).tolist(),
            "disc_norm_gain_std": np.std(np.asarray(disc_norm_curves), axis=0, ddof=1).tolist(),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    device = _get_device()
    print(f"=== Running D2 (N=5, RTX 4080: {torch.cuda.get_device_name(device)}) ===")
    d2a = run_d2a_recurrent_haar(device)
    d2b = run_d2b_crouzeix()

    causal = d2a["D2a_causal_haar_temporal"]
    aniso = d2a["D2a_same_operator_anisotropic_free_prob"]
    haar_fp_rate = causal["untrained_haar_fp_summary"]["mean"] / 36.0
    aniso_voic_fp_mean = aniso["n_fp_voiculescu_aniso_summary"]["mean"]
    aniso_haar_fp_mean = aniso["n_fp_haar_aniso_summary"]["mean"]
    lin_r2_max = causal["trained_nonlinear_gru"]["lin_r2_summary"]["max"]
    val_acc_min = causal["trained_nonlinear_gru"]["val_acc_pooled_summary"]["min"]
    k_stars = causal["trained_nonlinear_gru"]["k_star_pred_per_seed"]
    z_all = causal["trained_nonlinear_gru"]["z_cond_per_layer_per_seed"]
    trained_z_gt3_all = all(max(zs) > 3.0 for zs in z_all)

    cont_nn_det = d2b["continuous_non_normal"]["detection_rate"]
    disc_nn_det = d2b["discrete_non_normal"]["detection_rate"]
    cont_nn_peak = d2b["continuous_non_normal"]["peak_gain_summary"]["min"]
    disc_nn_peak = d2b["discrete_non_normal"]["peak_gain_summary"]["min"]
    cont_norm_fp = d2b["continuous_normal_control"]["fp_rate"]
    disc_norm_fp = d2b["discrete_normal_control"]["fp_rate"]
    cont_norm_peak = d2b["continuous_normal_control"]["peak_gain_summary"]["max"]
    disc_norm_peak = d2b["discrete_normal_control"]["peak_gain_summary"]["max"]

    gates = {
        "causal_haar_fp_le_1_per_36": bool(causal["untrained_haar_fp_summary"]["mean"] <= 1.0),
        "causal_haar_fp_exact_zero_all_seeds": bool(all(x == 0 for x in causal["untrained_haar_fp_per_seed"])),
        "aniso_voiculescu_fp_ge_10": bool(aniso_voic_fp_mean >= 10.0),
        "aniso_haar_fp_le_1": bool(aniso_haar_fp_mean <= 1.0),
        "aniso_haar_fp_exact_zero_all_seeds": bool(all(x == 0 for x in aniso["n_fp_haar_aniso_per_seed"])),
        "aniso_discrepancy_haar_minus_free_pos_all_seeds": bool(
            all(x > 0.0 for x in aniso["discrepancy_haar_minus_free_per_seed"])
        ),
        "trained_gru_lin_r2_lt_005_all": bool(lin_r2_max < 0.05),
        "trained_gru_val_acc_ge_080_all": bool(val_acc_min >= 0.80),
        "trained_gru_k_star_ge_2_all": bool(all(k >= 2 for k in k_stars)),
        "trained_gru_z_gt_3_all": bool(trained_z_gt3_all),
        "crouzeix_non_normal_100pct_peak_gt_100": bool(
            cont_nn_det == 1.0 and disc_nn_det == 1.0 and cont_nn_peak > 100.0 and disc_nn_peak > 100.0
        ),
        "crouzeix_normal_0fp_peak_1": bool(
            cont_norm_fp == 0.0 and disc_norm_fp == 0.0
            and abs(cont_norm_peak - 1.0) < 1e-10 and abs(disc_norm_peak - 1.0) < 1e-10
        ),
    }

    kill_reasons: List[str] = []
    if haar_fp_rate > 0.10:
        kill_reasons.append(f"untrained_haar_fp_rate={haar_fp_rate:.4f} > 0.10")
    if any(k == 0 for k in k_stars):
        kill_reasons.append(f"trained_gru_missed_k_star: {k_stars}")
    if cont_nn_det < 1.0 or disc_nn_det < 1.0:
        kill_reasons.append(f"crouzeix_missed_non_normal: cont={cont_nn_det}, disc={disc_nn_det}")

    if kill_reasons:
        verdict = "REFUTED"
    elif all(gates.values()):
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    elapsed = float(time.perf_counter() - t0)
    payload = _json_safe(
        {
            "suite": "D2",
            "title": "Theorem U6 (Stateful Recurrent Causal Haar Null, Voiculescu Breakdown & Crouzeix Contraction)",
            "scope": "v1.1.0_lightweight_prototype_verification_N5",
            "n_seeds": len(SEEDS),
            "seeds": SEEDS,
            "small_matrix_rmt_version": smr.__version__,
            "torch_version": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(device),
            "elapsed_sec": elapsed,
            "verdict": verdict,
            "kill_triggered": bool(kill_reasons),
            "kill_reasons": kill_reasons,
            "gates": gates,
            "D2a_recurrent_haar": d2a,
            "D2b_crouzeix_stability": d2b,
        }
    )
    smr.assert_finite_json(payload)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp_d2_u6_recurrent_crouzeix.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"=== D2 Finished: {verdict} in {elapsed:.1f}s -> results/v4_dynamical/{out_path.name} ===")
    for k, v in gates.items():
        if not v:
            print(f"  [GATE FAIL] {k}")


if __name__ == "__main__":
    main()
