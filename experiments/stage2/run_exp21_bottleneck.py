"""Stage 2 Experiment 2.1: 1-Bit Narrow-Bottleneck Phase Bifurcation (Prediction P2).

Tests whether identical unbiased 3-layer ReLU MLPs (d_in -> d -> d -> 1, d in {16, 32},
N_SEEDS = 12) trained with BCEWithLogitsLoss exhibit a sharp phase bifurcation between:
  - Rank-1 linear collapse (deg_pm = 1: half-space)
  - Multi-dimensional nonlinear folding (deg_pm = 2: d/2-pair quad XOR)
  - Higher-order mixed quad+cubic nonlinear folding (deg_pm = 3: zero linear correlation)
  - Modular residue sign on exact cond=1.000 randomly-rotated Helmert-Simplex
    embeddings (Z_11 at d=16, Z_17 at d=32), evaluated at BOTH matched WD (2e-2)
    and grokking WD (0.5) so M4 is strictly on-manifold with zero HP hiding.

Outputs: results/stage2/exp21_results.json
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import small_matrix_rmt as smr

RESULTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "results", "stage2"))
OUT_PATH = os.path.join(RESULTS_DIR, "exp21_results.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIDTHS = [16, 32]
N_SEEDS = 12

SUMMARY_KEYS = [
    "test_acc",
    "train_acc",
    "m1_kappa2_mean",
    "m1_l1_kappa2",
    "m1_l2_kappa2",
    "m1_Z_kappa2_mean",
    "m1_PR_ratio_mean",
    "m2_K_Gram_mean",
    "m2_K_ent_max",
    "m3_Z_align_max",
    "m3_Z_align_signed_max",
    "m3_i1_Z_align",
    "m3_r_eff_prod_mean",
    "m4_F_NL",
    "m4_r_bend",
    "m4_r_bend_ratio",
    "m4_E_bend",
    "m4_d2_E_bend",
    "m4_Z_rot_energy_max",
    "m4_Z_rot_F_max",
    "htsr_alpha_hill_mean",
    "htsr_alpha_csn_mean",
    "htsr_erank_mean",
    "htsr_PR_ratio_mean",
    "table2_structural_score",
]


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def summarize_array(vals: List[Optional[float]]) -> Dict[str, Any]:
    arr = np.array([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "q25": None, "q75": None, "iqr": None, "min": None, "max": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def compare_groups(a_vals: List[Optional[float]], b_vals: List[Optional[float]], paired: bool = False) -> Dict[str, Any]:
    if paired:
        pairs = [
            (a, b) for a, b in zip(a_vals, b_vals)
            if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)
        ]
        if len(pairs) < 2:
            return {"n": len(pairs), "diff_mean": None, "wilcoxon_p": None, "mwu_p": None}
        a = np.array([p[0] for p in pairs], dtype=np.float64)
        b = np.array([p[1] for p in pairs], dtype=np.float64)
        d = a - b
        try:
            w_res = stats.wilcoxon(d)
            w_p = float(w_res.pvalue)
        except ValueError:
            w_p = 1.0
        try:
            t_res = stats.ttest_rel(a, b)
            t_p = float(t_res.pvalue)
        except ValueError:
            t_p = 1.0
        return {
            "n": int(len(pairs)),
            "diff_mean": float(np.mean(d)),
            "diff_std": float(np.std(d, ddof=1)),
            "diff_median": float(np.median(d)),
            "wilcoxon_p": w_p,
            "ttest_rel_p": t_p,
        }
    else:
        a = np.array([v for v in a_vals if v is not None and math.isfinite(v)], dtype=np.float64)
        b = np.array([v for v in b_vals if v is not None and math.isfinite(v)], dtype=np.float64)
        if a.size < 2 or b.size < 2:
            return {"n_a": int(a.size), "n_b": int(b.size), "diff_mean": None, "mwu_p": None}
        u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
        return {
            "n_a": int(a.size),
            "n_b": int(b.size),
            "diff_mean": float(np.mean(a) - np.mean(b)),
            "diff_median": float(np.median(a) - np.median(b)),
            "mwu_u": float(u_res.statistic),
            "mwu_p": float(u_res.pvalue),
        }


def make_helmert_embedding(p: int, seed: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Construct exact cond=1.000 randomly-rotated Helmert-Simplex embedding."""
    H = np.eye(p, dtype=np.float64) - np.ones((p, p), dtype=np.float64) / float(p)
    vals, vecs = np.linalg.eigh(H)
    V = vecs[:, np.argsort(vals)[1:]]  # (p, p-1)
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((p - 1, p - 1))
    Q, R = np.linalg.qr(Z)
    sgn = np.sign(np.diag(R))
    sgn[sgn == 0.0] = 1.0
    R_hide = Q * sgn[None, :]
    E = math.sqrt(p) * (V @ R_hide)
    cov = (E.T @ E) / float(p)
    stats_dict = {
        "cond": float(np.linalg.cond(E)),
        "max_abs_mean": float(np.max(np.abs(E.mean(axis=0)))),
        "max_abs_cov_err": float(np.max(np.abs(cov - np.eye(p - 1)))),
    }
    return E, stats_dict


def train_batched_relu_mlp(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    d_in: int,
    d: int,
    B: int,
    steps: int,
    lr: float,
    wd: float,
    batch_size: int,
    seed: int,
) -> List[torch.Tensor]:
    """Train B independent unbiased ReLU MLPs d_in->d->d->1 in parallel on GPU."""
    torch.manual_seed(seed)
    W1 = (torch.randn(B, d, d_in, device=DEVICE) * math.sqrt(2.0 / d_in)).requires_grad_(True)
    W2 = (torch.randn(B, d, d, device=DEVICE) * math.sqrt(2.0 / d)).requires_grad_(True)
    W3 = (torch.randn(B, 1, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
    opt = torch.optim.AdamW([W1, W2, W3], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = X_tr.shape[1]
    use_minibatch = batch_size < N
    for _ in range(steps):
        if use_minibatch:
            idx = torch.randint(0, N, (batch_size,), device=DEVICE)
            xb = X_tr[:, idx, :]
            yb = Y_tr[:, idx]
        else:
            xb = X_tr
            yb = Y_tr
        h1 = F.relu(torch.bmm(xb, W1.transpose(1, 2)))
        h2 = F.relu(torch.bmm(h1, W2.transpose(1, 2)))
        out = torch.bmm(h2, W3.transpose(1, 2)).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(out, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return [W1.detach(), W2.detach(), W3.detach()]


def eval_batched_acc(Ws: List[torch.Tensor], X: torch.Tensor, Y: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        h1 = F.relu(torch.bmm(X, Ws[0].transpose(1, 2)))
        h2 = F.relu(torch.bmm(h1, Ws[1].transpose(1, 2)))
        out = torch.bmm(h2, Ws[2].transpose(1, 2)).squeeze(-1)
        acc = ((out > 0.0).float() == Y).float().mean(dim=1).cpu().numpy()
        loss = F.binary_cross_entropy_with_logits(out, Y, reduction="none").mean(dim=1).cpu().numpy()
    return acc, loss


def mixed_deg23_signal(X: torch.Tensor) -> torch.Tensor:
    d = X.shape[-1]
    n_pairs = d // 2
    x0 = X[:, :, 0::2]
    x1 = X[:, :, 1::2]
    x2 = torch.roll(X, shifts=-2, dims=-1)[:, :, 0::2]
    quad = (x0 * x1).sum(dim=-1) / math.sqrt(n_pairs)
    cubic = (x0 * x1 * x2).sum(dim=-1) / math.sqrt(n_pairs)
    return quad + 0.8 * cubic


def max_linear_corr(X: torch.Tensor, Y: torch.Tensor) -> float:
    with torch.no_grad():
        y_pm = (2.0 * Y - 1.0)
        # (B, N, d) * (B, N, 1)
        corr = (X * y_pm.unsqueeze(-1)).mean(dim=1)
        return float(corr.abs().max().item())


def run_width(d: int) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n[Exp 2.1] Running d={d}, N_SEEDS={N_SEEDS} on {DEVICE} ...")
    p = 11 if d == 16 else 17
    N_tr_iso = 32000
    N_te_iso = 6000

    torch.manual_seed(2100 + d)
    X_tr = torch.randn(N_SEEDS, N_tr_iso, d, device=DEVICE)
    X_te = torch.randn(N_SEEDS, N_te_iso, d, device=DEVICE)

    # Targets
    w_star = F.normalize(torch.randn(N_SEEDS, d, 1, device=DEVICE), dim=1)
    y_lin_tr = (torch.bmm(X_tr, w_star).squeeze(-1) > 0.0).float()
    y_lin_te = (torch.bmm(X_te, w_star).squeeze(-1) > 0.0).float()

    q_tr = (X_tr[:, :, 0::2] * X_tr[:, :, 1::2]).sum(dim=-1)
    q_te = (X_te[:, :, 0::2] * X_te[:, :, 1::2]).sum(dim=-1)
    y_quad_tr = (q_tr > 0.0).float()
    y_quad_te = (q_te > 0.0).float()

    y_mix_tr = (mixed_deg23_signal(X_tr) > 0.0).float()
    y_mix_te = (mixed_deg23_signal(X_te) > 0.0).float()

    # Modular Z_p with exact cond=1.000 Helmert-Simplex embedding per seed
    E_list = []
    xm_tr_list, ym_tr_list, xm_te_list, ym_te_list = [], [], [], []
    helmert_checks = []
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    ta = 2.0 * math.pi * aa / p
    tb = 2.0 * math.pi * bb / p
    y_mod_all = ((np.cos(ta + tb) + np.sin(ta + tb)) > 0.0).astype(np.float32)
    n_mod_tr = int(0.70 * p * p)
    for s in range(N_SEEDS):
        E_s, h_chk = make_helmert_embedding(p, seed=21000 + 100 * d + s)
        helmert_checks.append(h_chk)
        E_list.append(E_s)
        X_mod_all = np.concatenate([E_s[aa], E_s[bb]], axis=1).astype(np.float32)
        rng = np.random.default_rng(22000 + 100 * d + s)
        perm = rng.permutation(p * p)
        xm_tr_list.append(X_mod_all[perm[:n_mod_tr]])
        ym_tr_list.append(y_mod_all[perm[:n_mod_tr]])
        xm_te_list.append(X_mod_all[perm[n_mod_tr:]])
        ym_te_list.append(y_mod_all[perm[n_mod_tr:]])
    Xm_tr = torch.tensor(np.stack(xm_tr_list), device=DEVICE)
    Ym_tr = torch.tensor(np.stack(ym_tr_list), device=DEVICE)
    Xm_te = torch.tensor(np.stack(xm_te_list), device=DEVICE)
    Ym_te = torch.tensor(np.stack(ym_te_list), device=DEVICE)

    task_specs = [
        ("linear_deg1", X_tr, y_lin_tr, X_te, y_lin_te, d, 3000, 1e-2, 2e-2, 512, 21100 + d),
        ("quad_xor_deg2", X_tr, y_quad_tr, X_te, y_quad_te, d, 4500, 5e-3, 2e-2, 512, 21200 + d),
        ("mixed_deg23", X_tr, y_mix_tr, X_te, y_mix_te, d, 4500, 5e-3, 2e-2, 512, 21300 + d),
        (f"modular_z{p}_same_wd", Xm_tr, Ym_tr, Xm_te, Ym_te, 2 * (p - 1), 4500, 5e-3, 2e-2, p * p, 21400 + d),
        (f"modular_z{p}_grok_wd", Xm_tr, Ym_tr, Xm_te, Ym_te, 2 * (p - 1), 6000, 5e-3, 0.5, p * p, 21500 + d),
    ]

    # Alias keys for summary scorecard convenience
    tasks_out: Dict[str, Any] = {}
    for name, xtr, ytr, xte, yte, d_in, steps, lr, wd, bs, seed in task_specs:
        Ws = train_batched_relu_mlp(xtr, ytr, d_in, d, N_SEEDS, steps, lr, wd, bs, seed)
        tr_acc, tr_loss = eval_batched_acc(Ws, xtr, ytr)
        te_acc, te_loss = eval_batched_acc(Ws, xte, yte)
        records = []
        for s in range(N_SEEDS):
            diag = smr.diagnose_mlp(
                [Ws[0][s], Ws[1][s], Ws[2][s]],
                activation="relu",
                n_probes=8192,
                n_rot=32,
                n_null_samples=400,
                seed=3000 + 100 * d + s,
                device=DEVICE,
                dtype="float64",
            )
            rec = {
                "seed": s,
                "train_acc": float(tr_acc[s]),
                "test_acc": float(te_acc[s]),
                "train_loss": float(tr_loss[s]),
                "test_loss": float(te_loss[s]),
                **diag,
            }
            records.append(rec)
        summary = {k: summarize_array([r.get(k) for r in records]) for k in SUMMARY_KEYS}
        lin_corr = max_linear_corr(xte, yte)
        tasks_out[name] = {
            "d_in": d_in,
            "d_hidden": d,
            "steps": steps,
            "lr": lr,
            "wd": wd,
            "batch_size": bs,
            "n_train": int(xtr.shape[1]),
            "n_test": int(xte.shape[1]),
            "max_linear_corr_test": lin_corr,
            "summary": summary,
            "records": records,
        }
        print(
            f"  {name:20s}: acc={summary['test_acc']['mean']:.4f}±{summary['test_acc']['std']:.4f} | "
            f"k2={summary['m1_kappa2_mean']['mean']:.2f} | fnl={summary['m4_F_NL']['mean']:.3f} | "
            f"rb/d={summary['m4_r_bend_ratio']['mean']:.3f} | za={summary['m3_Z_align_signed_max']['mean']:.2f} | "
            f"zrot={summary['m4_Z_rot_energy_max']['mean']:.2f} | hill={summary['htsr_alpha_hill_mean']['mean']:.2f}"
        )

    # Pairwise non-parametric tests vs linear_deg1
    mod_name = f"modular_z{p}_grok_wd"
    comparisons = {}
    for other in ["quad_xor_deg2", "mixed_deg23", f"modular_z{p}_same_wd", mod_name]:
        comparisons[f"{other}_vs_linear"] = {
            k: compare_groups(
                [r.get(k) for r in tasks_out[other]["records"]],
                [r.get(k) for r in tasks_out["linear_deg1"]["records"]],
                paired=False,
            )
            for k in [
                "test_acc", "m1_kappa2_mean", "m4_F_NL", "m4_r_bend",
                "m4_r_bend_ratio", "m3_Z_align_signed_max", "m4_Z_rot_energy_max",
                "m4_d2_E_bend",
            ]
        }

    # P2 criterion check for this width
    lin_s = tasks_out["linear_deg1"]["summary"]
    quad_s = tasks_out["quad_xor_deg2"]["summary"]
    mod_s = tasks_out[mod_name]["summary"]
    rb_ratio_mult = (
        quad_s["m4_r_bend_ratio"]["mean"] / max(lin_s["m4_r_bend_ratio"]["mean"], 1e-9)
    )
    p2_checks = {
        "lin_acc_gt_098": lin_s["test_acc"]["mean"] > 0.98,
        "lin_k2_gt_7": lin_s["m1_kappa2_mean"]["mean"] > 7.0,
        "lin_fnl_lt_025": lin_s["m4_F_NL"]["mean"] < 0.25,
        "lin_rbend_lt_2": lin_s["m4_r_bend"]["mean"] < 2.0,
        "lin_zalign_gt_5": lin_s["m3_Z_align_signed_max"]["mean"] > 5.0,
        "quad_acc_ge_085": quad_s["test_acc"]["mean"] >= 0.85,
        "quad_fnl_gt_080": quad_s["m4_F_NL"]["mean"] > 0.80,
        "quad_rb_ratio_gt_065": quad_s["m4_r_bend_ratio"]["mean"] > 0.65,
        "quad_rb_gt_5x_lin": rb_ratio_mult > 5.0,
        "quad_zalign_lt_neg35": quad_s["m3_Z_align_signed_max"]["mean"] < -3.5,
        "quad_zrot_gt_3": quad_s["m4_Z_rot_energy_max"]["mean"] > 3.0,
        "mod_fnl_gt_075": mod_s["m4_F_NL"]["mean"] > 0.75,
        "mod_zrot_gt_3": mod_s["m4_Z_rot_energy_max"]["mean"] > 3.0,
        "quad_vs_lin_rb_mult": float(rb_ratio_mult),
    }
    p2_checks["killed"] = bool(
        quad_s["test_acc"]["mean"] >= 0.85
        and (
            quad_s["m4_r_bend_ratio"]["mean"] < 0.35
            or (quad_s["m4_F_NL"]["mean"] <= 0.55 and quad_s["m4_Z_rot_energy_max"]["mean"] <= 2.0)
        )
    )
    p2_checks["all_primary_passed"] = bool(
        all(
            p2_checks[k] for k in [
                "lin_acc_gt_098", "lin_k2_gt_7", "lin_fnl_lt_025", "lin_rbend_lt_2", "lin_zalign_gt_5",
                "quad_acc_ge_085", "quad_fnl_gt_080", "quad_rb_ratio_gt_065", "quad_rb_gt_5x_lin",
                "quad_zalign_lt_neg35", "quad_zrot_gt_3",
            ]
        )
    )

    print(f"  [d={d}] P2 checks: all_primary={p2_checks['all_primary_passed']}, killed={p2_checks['killed']}, "
          f"rb_mult={rb_ratio_mult:.2f}x, elapsed={time.time()-t0:.1f}s")

    return {
        "d": d,
        "modular_prime_p": p,
        "helmert_max_cond": float(max(c["cond"] for c in helmert_checks)),
        "helmert_max_mean_err": float(max(c["max_abs_mean"] for c in helmert_checks)),
        "helmert_max_cov_err": float(max(c["max_abs_cov_err"] for c in helmert_checks)),
        "tasks": tasks_out,
        "comparisons": comparisons,
        "p2_checks": p2_checks,
        "elapsed_sec": float(time.time() - t0),
    }


def main() -> None:
    t_start = time.time()
    print("=== Stage 2 Exp 2.1: 1-Bit Narrow-Bottleneck Phase Bifurcation (P2) ===")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")
    results_by_width = {}
    for d in WIDTHS:
        results_by_width[f"d{d}"] = run_width(d)

    all_passed = all(results_by_width[f"d{d}"]["p2_checks"]["all_primary_passed"] for d in WIDTHS)
    any_killed = any(results_by_width[f"d{d}"]["p2_checks"]["killed"] for d in WIDTHS)
    if any_killed:
        verdict = "REFUTED"
    elif all_passed:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    payload = {
        "experiment": "exp21_bottleneck",
        "prediction": "P2",
        "n_seeds": N_SEEDS,
        "widths": WIDTHS,
        "device": str(DEVICE),
        "verdict": verdict,
        "widths_results": results_by_width,
        "total_elapsed_sec": float(time.time() - t_start),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)
    print(f"\n[Exp 2.1] Verdict={verdict} | Saved -> {OUT_PATH} ({time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
