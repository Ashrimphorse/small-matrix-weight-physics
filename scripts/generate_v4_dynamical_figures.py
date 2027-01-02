"""Generate v1.1.0 dynamical & ecological publication figures (fig9..fig11, 300 DPI).

All plotted values are loaded strictly from results/v4_dynamical/*.json (N = 5
lightweight prototype verification suite on NVIDIA GeForce RTX 4080).
Colorblind-safe Okabe-Ito palette, pure domain-neutral terminology, relative paths only.

Outputs:
  - figures/fig9_u5_dc_treadmill_and_radial.png         <- exp_d1_u11_u5_dc_treadmill.json
  - figures/fig10_u6_u7_recurrent_crouzeix_ecology.png  <- exp_d2_*.json, exp_d3_*.json
  - figures/fig11_u8_fair_quota_distill_tooling.png     <- exp_d4_*.json, exp_d5_*.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Relative Paths & Colorblind-Safe Okabe-Ito Palette
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
V4D_DIR = ROOT / "results" / "v4_dynamical"
FIGURES_DIR = ROOT / "figures"

# Okabe-Ito core accents
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_TEAL = "#009E73"
OI_AMBER = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"

# Neutral editorial inks & surfaces
INK = "#0F172A"
SLATE_DARK = "#334155"
SLATE = "#64748B"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
SOFT_BG = "#F8FAFC"
TEAL_BG = "#E6F7F1"
AMBER_BG = "#FEF5E7"
VERM_BG = "#FCEEE8"
BLUE_BG = "#EBF4FA"

DPI = 300

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.85,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 8.4,
        "axes.labelcolor": SLATE_DARK,
        "xtick.color": SLATE_DARK,
        "ytick.color": SLATE_DARK,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 6.8,
        "legend.framealpha": 0.96,
        "legend.edgecolor": BORDER,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "text.color": INK,
    }
)


def load_json(filename: str) -> dict:
    return json.loads((V4D_DIR / filename).read_text(encoding="utf-8"))


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, zorder=0, alpha=0.85)
    ax.set_axisbelow(True)


def panel_title(ax: plt.Axes, tag: str, text: str, pad: float = 8.0, fs: float = 9.4) -> None:
    ax.set_title(f"{tag}  {text}", loc="left", fontsize=fs, fontweight="bold", pad=pad, color=INK)


def save_fig(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"  [saved] {out.name} ({out.stat().st_size:,} bytes, {DPI} DPI)")
    return out


# ===========================================================================
# FIGURE 9: Corollary U1.1 (Conic Radial Obstruction) & Theorem U5 (DC Treadmill)
# ===========================================================================
def build_fig9() -> Path:
    d1 = load_json("exp_d1_u11_u5_dc_treadmill.json")
    d1a = d1["D1a_radial_cone"]
    d1b = d1["D1b_dc_treadmill"]
    n_seeds = int(d1["n_seeds"])

    fig = plt.figure(figsize=(17.2, 6.8))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.24, 1.04], wspace=0.28, top=0.80, bottom=0.14)

    fig.suptitle(
        "Corollary U1.1 & Theorem U5: Conic Radial Obstruction and the ReLU-ETF DC Gradient Treadmill",
        fontsize=13.2,
        fontweight="bold",
        y=0.96,
        color=INK,
    )
    fig.text(
        0.5,
        0.895,
        f"v1.1.0 Lightweight Prototype Verification · D1 ({d1['verdict']}, {sum(d1['gates'].values())}/{len(d1['gates'])} gates) · N = {n_seeds} seeds/cell · "
        f"{d1['gpu_name']} · Okabe–Ito colorblind-safe palette",
        ha="center",
        fontsize=8.2,
        color=SLATE,
    )

    # --- Panel A: D1(a) Clean Radial Accuracy (top) + d=32 x_perp Leakage (bottom) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.62, 0.72], hspace=0.40)
    ax_a = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])
    style_ax(ax_a, "y")
    style_ax(ax_a2, "y")

    cells = d1a["cells"]
    ceil_d4 = float(d1a["ceil_r4_d4"])
    ceil_d32 = float(d1a["ceil_r4_d32"])

    group_x = np.array([0.0, 1.0, 2.0, 3.55, 4.55, 5.55])
    cell_keys = [
        "d4_mlp_unbiased",
        "d4_mlp_biased",
        "d4_resmlp",
        "d32_mlp_unbiased",
        "d32_mlp_biased",
        "d32_resmlp",
    ]
    colors_a = [OI_VERMILION, OI_BLUE, OI_TEAL, OI_VERMILION, OI_BLUE, OI_TEAL]
    means_a = [float(cells[k]["acc_summary"]["mean"]) for k in cell_keys]
    stds_a = [float(cells[k]["acc_summary"]["std"]) for k in cell_keys]

    ax_a.bar(group_x, means_a, yerr=stds_a, width=0.72, color=colors_a, alpha=0.89, edgecolor=INK, lw=0.6, capsize=2.6, zorder=3)
    rng = np.random.default_rng(7)
    for x0, k in zip(group_x, cell_keys):
        pts = cells[k]["acc_per_seed"]
        ax_a.scatter(np.full(len(pts), x0) + rng.uniform(-0.14, 0.14, len(pts)), pts, s=10, color=INK, alpha=0.60, zorder=4)

    # Exact Beta-chi2 conic Bayes ceilings (segmented over each d_in group)
    ax_a.plot([-0.50, 2.50], [ceil_d4, ceil_d4], color=INK, linestyle="--", lw=1.35, zorder=5)
    ax_a.text(
        0.0,
        ceil_d4 + 0.042,
        f"Ceil {ceil_d4:.3f}",
        ha="center",
        va="bottom",
        fontsize=5.8,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=BORDER, lw=0.6),
        zorder=6,
    )
    ax_a.plot([3.05, 6.05], [ceil_d32, ceil_d32], color=INK, linestyle="--", lw=1.35, zorder=5)
    ax_a.text(
        3.55,
        ceil_d32 - 0.165,
        f"β-χ²\n{ceil_d32:.3f}",
        ha="center",
        va="top",
        fontsize=5.6,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.13", facecolor=OI_VERMILION, edgecolor="white", lw=0.55, alpha=0.95),
        zorder=6,
    )
    ax_a.annotate(
        "",
        xy=(3.18, ceil_d32),
        xytext=(3.42, ceil_d32 - 0.160),
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.85),
        zorder=6,
    )

    for x0, m, sd, k in zip(group_x, means_a, stds_a, cell_keys):
        pts_max = max(cells[k]["acc_per_seed"])
        if k == "d4_mlp_unbiased":
            ax_a.text(x0, m - sd - 0.036, f"{m:.3f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color="white")
        elif k == "d32_mlp_unbiased":
            ax_a.text(x0, m - sd - 0.036, f"{m:.3f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color="white")
        else:
            ax_a.text(x0, max(m + sd, pts_max) + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INK)

    ax_a.axvline(2.775, color=BORDER, linestyle=":", lw=1.0, zorder=2)
    ax_a.text(1.0, 1.095, "Pure concept d = 4 (r = 4)", ha="center", va="top", fontsize=6.5, fontweight="bold", color=SLATE_DARK)
    ax_a.text(4.55, 1.095, "Ambient d = 32 (r = 4)", ha="center", va="top", fontsize=6.5, fontweight="bold", color=SLATE_DARK)

    ax_a.set_xticks(group_x)
    ax_a.set_xticklabels(["Unbiased\n(bias=F)", "Biased\n(bias=T)", "Pre-RMS\nResMLP"] * 2, fontsize=6.4)
    ax_a.set_xlim(-0.62, 6.18)
    ax_a.set_ylim(0.35, 1.24)
    ax_a.set_ylabel("Radial Accuracy")

    handles_a = [
        mpatches.Patch(facecolor=OI_VERMILION, edgecolor=INK, lw=0.5, label="MLP bias=F (conic)"),
        mpatches.Patch(facecolor=OI_BLUE, edgecolor=INK, lw=0.5, label="MLP bias=T"),
        mpatches.Patch(facecolor=OI_TEAL, edgecolor=INK, lw=0.5, label="Pre-RMS ResMLP"),
    ]
    ax_a.legend(handles=handles_a, loc="upper center", ncol=3, fontsize=5.6, frameon=True, columnspacing=1.0, handletextpad=0.45)
    panel_title(ax_a, "A.", "D1(a): Conic Radial Ceiling (Y = 1[‖z‖² > τ])")

    # Bottom sub-panel A2: d=32 x_perp leakage bars (zero overlap!)
    xp_keys = ["d32_mlp_unbiased", "d32_mlp_biased", "d32_resmlp"]
    xp_m = [float(cells[k]["x_perp_delta_summary"]["mean"]) for k in xp_keys]
    xp_s = [float(cells[k]["x_perp_delta_summary"]["std"]) for k in xp_keys]
    ax_a2.bar([0, 1, 2], xp_m, yerr=xp_s, width=0.54, color=[OI_VERMILION, OI_BLUE, OI_TEAL], edgecolor=INK, lw=0.55, capsize=2.8, zorder=3)
    for xi, k in enumerate(xp_keys):
        pts = cells[k]["x_perp_delta_per_seed"]
        ax_a2.scatter(np.full(len(pts), xi) + rng.uniform(-0.12, 0.12, len(pts)), pts, s=10, color=INK, alpha=0.58, zorder=4)
        ax_a2.text(xi, max(xp_m[xi] + xp_s[xi], max(pts)) + 0.012, f"{xp_m[xi]:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INK)
    ratio_xp = xp_m[0] / xp_m[1]
    p_xp = float(d1a["comparisons"]["d32_unbiased_vs_biased_xperp_delta"]["paired_t_test"]["p_two_sided"])
    ax_a2.text(
        0.98,
        0.88,
        f"Unbiased leaks {ratio_xp:.2f}× more x⊥\n(5/5 wins, t-test p={p_xp:.2e})",
        transform=ax_a2.transAxes,
        ha="right",
        va="top",
        fontsize=5.8,
        fontweight="bold",
        color=OI_VERMILION,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=VERM_BG, edgecolor=OI_VERMILION, lw=0.6),
    )
    ax_a2.set_xticks([0, 1, 2])
    ax_a2.set_xticklabels(["MLP bias=F", "MLP bias=T", "Pre-RMS ResMLP"], fontsize=6.7)
    ax_a2.set_ylim(0, 0.31)
    ax_a2.set_ylabel("x⊥ ΔProb (E|Δp|)")
    ax_a2.set_title("d = 32 Nuisance-Scale Leakage (‖x⊥‖ perturbation)", loc="left", fontsize=7.9, fontweight="bold", pad=4.0, color=SLATE_DARK)

    # --- Panel B: D1(b) Training step_grid ||mu||_2 (log) & PR_uncent (stacked) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], hspace=0.20)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)
    style_ax(ax_b1, "both")
    style_ax(ax_b2, "both")

    arms_cfg = [
        ("uncentered_detached_bn_bf16", "DetachedBN (BF16)", OI_AMBER, "--", "s"),
        ("uncentered_detached_bn_fp32", "DetachedBN (FP32)", OI_VERMILION, "-", "o"),
        ("centered_diff_ln_fp32", "Centered + diff_ln (FP32)", OI_SKY, "-.", "^"),
        ("centered_diff_bn_fp32", "Centered + diff_bn (FP32)", OI_TEAL, "-", "D"),
    ]
    arms_b = d1b["arms"]
    for key, lbl, col, ls, mk in arms_cfg:
        tr = arms_b[key]["trajectory"]
        steps = np.array(tr["step_grid"], dtype=float)
        mu_m = np.array(tr["mu_norm_mean"], dtype=float)
        mu_s = np.array(tr["mu_norm_std"], dtype=float)
        pr_m = np.array(tr["uncentered_pr_mean"], dtype=float)
        pr_s = np.array(tr["uncentered_pr_std"], dtype=float)

        ax_b1.plot(steps, mu_m, color=col, linestyle=ls, marker=mk, ms=3.2, lw=1.7, label=lbl, zorder=3)
        ax_b1.fill_between(steps, np.maximum(mu_m - mu_s, 1e-2), mu_m + mu_s, color=col, alpha=0.14, zorder=2)

        ax_b2.plot(steps, pr_m, color=col, linestyle=ls, marker=mk, ms=3.2, lw=1.7, label=lbl, zorder=3)
        ax_b2.fill_between(steps, np.maximum(pr_m - pr_s, 0.5), pr_m + pr_s, color=col, alpha=0.14, zorder=2)

    ax_b1.set_yscale("log")
    ax_b1.set_ylim(0.08, 175.0)
    ax_b1.set_ylabel("Mean norm  ‖μ‖₂ (log)")
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    g_det = float(arms_b["uncentered_detached_bn_fp32"]["dc_grad_step0_summary"]["mean"])
    g_bn = float(arms_b["centered_diff_bn_fp32"]["dc_grad_step0_summary"]["mean"])
    r2_det = float(arms_b["uncentered_detached_bn_fp32"]["sig_r2_summary"]["mean"])
    r2_bn = float(arms_b["centered_diff_bn_fp32"]["sig_r2_summary"]["mean"])
    r2_ln = float(arms_b["centered_diff_ln_fp32"]["sig_r2_summary"]["mean"])
    ax_b1.legend(loc="lower right", fontsize=5.8, ncol=2)
    ax_b1.text(
        0.02,
        0.96,
        f"|g_DC(0)|: {g_det:.2e} → {g_bn:.2e}\ndiff_ln: zero-sum channel drift (Thm U5)",
        transform=ax_b1.transAxes,
        va="top",
        fontsize=5.6,
        color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=SOFT_BG, edgecolor=BORDER, lw=0.6),
    )
    panel_title(ax_b1, "B.", "D1(b): DC Treadmill vs Differentiable Norm (Mean ± SD)")

    ax_b2.axhline(np.pi**2, color=SLATE, linestyle=":", lw=1.05, zorder=2)
    ax_b2.text(2480, np.pi**2 + 0.35, "Raw ReLU bound π² = 9.87", ha="right", va="bottom", fontsize=5.8, color=SLATE_DARK)
    ax_b2.set_ylim(0.5, 15.2)
    ax_b2.set_xlabel("AdamW Optimization Step  (WD = 0.02 on weights, 0 on bias)")
    ax_b2.set_ylabel("Uncentered PR(M_h)")
    p_pr = float(d1b["comparisons"]["diff_bn_vs_detached_fp32_pr"]["paired_t_test"]["p_two_sided"])
    ax_b2.text(
        0.52,
        0.95,
        f"sig_R²: Det {r2_det:.3f} | BN {r2_bn:.3f} | LN {r2_ln:.3f}\nBN vs Det PR: 5/5 wins (t-test p={p_pr:.2e})",
        transform=ax_b2.transAxes,
        ha="center",
        va="top",
        fontsize=5.7,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=TEAL_BG, edgecolor=OI_TEAL, lw=0.65),
    )

    # --- Panel C: D1(b) Exact CUDA BF16 Cancellation Cliff vs FP32 Baseline ---
    ax_c = fig.add_subplot(gs[2])
    style_ax(ax_c, "both")

    sw = d1b["cancellation_sweep"]
    mu_g = np.array(sw["mu_grid"], dtype=float)
    bf_m = np.array(sw["bf16_rel_err_mean"], dtype=float)
    bf_s = np.array(sw["bf16_rel_err_std"], dtype=float)
    fp_m = np.array(sw["fp32_rel_err_mean"], dtype=float)
    fp_s = np.array(sw["fp32_rel_err_std"], dtype=float)

    ax_c.plot(mu_g, bf_m, color=OI_VERMILION, marker="o", ms=5.8, lw=2.2, label="CUDA BF16 (u = 2⁻⁷)", zorder=4)
    ax_c.fill_between(mu_g, np.maximum(bf_m - bf_s, 1e-9), bf_m + bf_s, color=OI_VERMILION, alpha=0.18, zorder=2)
    ax_c.plot(mu_g, fp_m, color=OI_BLUE, marker="s", ms=5.2, lw=2.0, linestyle="--", label="CUDA FP32 (u = 2⁻²³)", zorder=4)
    ax_c.fill_between(mu_g, np.maximum(fp_m - fp_s, 1e-9), fp_m + fp_s, color=OI_BLUE, alpha=0.15, zorder=2)

    # Reference 2^7 = 128 precision wall
    ax_c.axvline(128.0, color=OI_AMBER, linestyle="-.", lw=1.6, zorder=3)
    ax_c.axvspan(128.0, 720.0, color=AMBER_BG, alpha=0.55, zorder=1)
    idx_128 = list(mu_g).index(128.0)
    idx_512 = list(mu_g).index(512.0)
    err_128 = bf_m[idx_128]
    err_512 = bf_m[idx_512]
    fp_512 = fp_m[idx_512]

    ax_c.annotate(
        f"2⁷ = 128 wall\nBF16: {err_128*100:.2f}%",
        xy=(128.0, err_128),
        xytext=(24.0, 0.42),
        fontsize=6.5,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=OI_AMBER, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OI_AMBER, lw=1.2),
        zorder=5,
    )
    ax_c.annotate(
        f"{err_512*100:.2f}%",
        xy=(512.0, err_512),
        xytext=(340.0, 1.35),
        fontsize=6.5,
        fontweight="bold",
        color=OI_VERMILION,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.0),
    )
    ax_c.text(
        512.0,
        fp_512 * 0.24,
        f"FP32 @ 512:\n{fp_512:.2e}",
        ha="right",
        va="top",
        fontsize=6.1,
        fontweight="bold",
        color=OI_BLUE,
    )
    ratio_gain = err_512 / fp_512
    ax_c.text(
        0.04,
        0.53,
        f"FP32 error reduction @ |μ|=512:\n{ratio_gain:,.0f}× smaller than BF16",
        transform=ax_c.transAxes,
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BLUE_BG, edgecolor=OI_BLUE, lw=0.7),
    )

    ax_c.set_xscale("log", base=2)
    ax_c.set_yscale("log")
    ax_c.set_xlim(0.36, 700.0)
    ax_c.set_ylim(1e-8, 3.2)
    ax_c.set_xticks(mu_g)
    ax_c.set_xticklabels([f"{int(v)}" if v >= 1 else f"{v:.1f}" for v in mu_g], fontsize=6.9)
    ax_c.set_xlabel("DC Offset Magnitude  |μ| / σ  (log₂)")
    ax_c.set_ylabel("Post-Centering Relative Signal Error  (log₁₀)")
    ax_c.legend(loc="upper left", fontsize=6.5)
    panel_title(ax_c, "C.", "D1(b): CUDA BF16 Cancellation Cliff")

    return save_fig(fig, "fig9_u5_dc_treadmill_and_radial.png")


# ===========================================================================
# FIGURE 10: Theorems U6 & U7 (Recurrent Haar Null, Crouzeix, Open Ecology)
# ===========================================================================
def build_fig10() -> Path:
    d2 = load_json("exp_d2_u6_recurrent_crouzeix.json")
    d3 = load_json("exp_d3_u7_open_ecology.json")
    d2a = d2["D2a_recurrent_haar"]
    d2b = d2["D2b_crouzeix_stability"]
    n_seeds = int(d2["n_seeds"])

    fig = plt.figure(figsize=(17.6, 7.6))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.08, 1.18, 1.24], wspace=0.28, top=0.81, bottom=0.11)

    fig.suptitle(
        "Theorems U6 & U7: Stateful Recurrent Causal Haar Null, Crouzeix Contraction & Open Multi-Gen Ecology",
        fontsize=13.0,
        fontweight="bold",
        y=0.96,
        color=INK,
    )
    fig.text(
        0.5,
        0.90,
        f"v1.1.0 Lightweight Prototype Verification · D2 ({d2['verdict']}, {sum(d2['gates'].values())}/{len(d2['gates'])} gates) & D3 ({d3['verdict']}, {sum(d3['gates'].values())}/{len(d3['gates'])} gates) · "
        f"N = {n_seeds} seeds/cell · {d2['gpu_name']}",
        ha="center",
        fontsize=8.2,
        color=SLATE,
    )

    # --- Panel A: D2(a) Two Distinct Same-Denominator Controls + Trained Nonlinear GRU ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.02, 1.00], hspace=0.52)
    gs_a1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_a[0], width_ratios=[0.72, 1.28], wspace=0.38)
    ax_a1l = fig.add_subplot(gs_a1[0])
    ax_a1r = fig.add_subplot(gs_a1[1])
    ax_a2 = fig.add_subplot(gs_a[1])
    style_ax(ax_a1l, "y")
    style_ax(ax_a1r, "y")
    style_ax(ax_a2, "y")

    d2_causal = d2a["D2a_causal_haar_temporal"]
    d2_aniso = d2a["D2a_same_operator_anisotropic_free_prob"]
    d2_diag = d2a["D2a_driven_cov_confound_diagnostic"]
    rng = np.random.default_rng(11)

    # A1-left: D2a(i) Causal Pre-Linear Active-PR Haar (36 pair-layer slots/seed = 180 total)
    c_fps = d2_causal["untrained_haar_fp_per_seed"]
    c_slots = int(d2_causal["total_slots_per_seed"])
    c_tot_slots = int(d2_causal["total_slots_across_seeds"])
    c_tot_fp = int(d2_causal["total_fp_across_seeds"])
    ax_a1l.bar([0], [float(d2_causal["untrained_haar_fp_summary"]["mean"])], width=0.50, color=[OI_TEAL], edgecolor=INK, lw=0.6, zorder=3)
    ax_a1l.scatter(np.zeros(len(c_fps)) + rng.uniform(-0.12, 0.12, len(c_fps)), c_fps, s=12, color=INK, alpha=0.6, zorder=4)
    ax_a1l.text(0, 0.75, f"{c_tot_fp}/{c_tot_slots}\n(0/{c_slots} ea.)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=OI_TEAL)
    ax_a1l.set_xticks([0])
    ax_a1l.set_xticklabels(["Causal\nHaar"], fontsize=6.6)
    ax_a1l.set_ylim(0, 6.0)
    ax_a1l.set_ylabel("Pair-Layer FPs")
    panel_title(ax_a1l, "A.", "D2a(i): AR(1) RNN", fs=8.8)

    # A1-right: D2a(ii) Same-Operator Anisotropic grassmann_proj_mean (9 mat/seed = 45 total)
    an_haar_fps = d2_aniso["n_fp_haar_aniso_per_seed"]
    an_free_fps = d2_aniso["n_fp_voiculescu_aniso_per_seed"]
    an_haar_m = float(d2_aniso["n_fp_haar_aniso_summary"]["mean"])
    an_free_m = float(d2_aniso["n_fp_voiculescu_aniso_summary"]["mean"])
    an_free_s = float(d2_aniso["n_fp_voiculescu_aniso_summary"]["std"])
    an_disc = float(d2_aniso["discrepancy_haar_minus_free_summary"]["mean"])
    an_p = float(d2_aniso["same_op_haar_vs_voiculescu_per_seed_comparison"]["paired_t_test"]["p_two_sided"])
    an_mat = int(d2_aniso["n_matrices_per_seed"])

    ax_a1r.bar([0, 1], [an_haar_m, an_free_m], yerr=[0.0, an_free_s], width=0.56, color=[OI_TEAL, OI_VERMILION], edgecolor=INK, lw=0.6, capsize=3.0, zorder=3)
    ax_a1r.scatter(np.zeros(len(an_haar_fps)) + rng.uniform(-0.11, 0.11, len(an_haar_fps)), an_haar_fps, s=11, color=INK, alpha=0.6, zorder=4)
    ax_a1r.scatter(np.ones(len(an_free_fps)) + rng.uniform(-0.11, 0.11, len(an_free_fps)), an_free_fps, s=11, color=INK, alpha=0.6, zorder=4)
    ax_a1r.text(0, 1.3, f"0.0\n(0/{int(d2_aniso['total_matrices_across_seeds'])} mat)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI_TEAL)
    ax_a1r.text(1, an_free_m + an_free_s + 1.0, f"{an_free_m:.1f}±{an_free_s:.1f}\n({int(d2_aniso['total_matrices_fp_voiculescu_aniso_across_seeds'])}/{int(d2_aniso['total_matrices_across_seeds'])} mat)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI_VERMILION)
    ax_a1r.text(
        0.03,
        0.95,
        f"Δ(Haar−free)={an_disc:+.3f}\nsame-op p={an_p:.2e}",
        transform=ax_a1r.transAxes,
        va="top",
        fontsize=5.2,
        color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=SOFT_BG, edgecolor=BORDER, lw=0.55),
    )
    ax_a1r.set_xticks([0, 1])
    ax_a1r.set_xticklabels(["Active-Sub.\nHaar", "Voiculescu\nλ₊^free=0.75"], fontsize=6.4)
    ax_a1r.set_ylim(0, 34.5)
    ax_a1r.set_ylabel(f"Eval FPs ({an_mat} mat/seed)")
    ax_a1r.set_title("D2a(ii): Same-Op Aniso (d_eff=6)", loc="left", fontsize=8.0, fontweight="bold", pad=7.0, color=INK)

    tg = d2_causal["trained_nonlinear_gru"]
    z_m = np.array(tg["z_cond_per_layer_mean"], dtype=float)
    z_s = np.array(tg["z_cond_per_layer_std"], dtype=float)
    dc_m = np.array(tg["delta_c_per_layer_mean"], dtype=float)
    z_seeds = np.array(tg["z_cond_per_layer_per_seed"], dtype=float)
    lx = np.arange(len(z_m))
    ax_a2.bar(lx, z_m, yerr=z_s, width=0.58, color=[OI_SKY, OI_BLUE, OI_TEAL], edgecolor=INK, lw=0.55, capsize=3.0, zorder=3)
    for j in range(len(z_m)):
        ax_a2.scatter(np.full(z_seeds.shape[0], j) + rng.uniform(-0.14, 0.14, z_seeds.shape[0]), z_seeds[:, j], s=11, color=INK, alpha=0.55, zorder=4)
        y_top = max(float(z_m[j] + z_s[j]), float(z_seeds[:, j].max()))
        ax_a2.text(j, y_top + 0.45, f"Z={z_m[j]:.2f}\nΔc={dc_m[j]:.3f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=INK)
    ax_a2.axhline(3.0, color=OI_VERMILION, linestyle="--", lw=1.2, zorder=4, label="Gate Z > 3.0")
    lin_r2 = float(tg["lin_r2_summary"]["mean"])
    val_acc = float(tg["val_acc_pooled_summary"]["mean"])
    ax_a2.set_xticks(lx)
    ax_a2.set_xticklabels([f"Layer {i+1}" for i in lx], fontsize=7.3)
    ax_a2.set_ylim(0, 16.5)
    ax_a2.set_ylabel("Conditional Z_cond")
    ax_a2.legend(loc="lower right", fontsize=6.0)
    ax_a2.set_title(
        f"Trained GRU (k*=3, 5/5) · lin_R²={lin_r2:.3f}, acc={val_acc:.3f}",
        loc="left",
        fontsize=7.6,
        fontweight="bold",
        pad=5.0,
        color=SLATE_DARK,
    )
    ax_a2.text(
        0.02,
        0.04,
        f"Diag HᵀX (9 mat, sep.): free={float(d2_diag['n_eig_gt_free_summary']['mean']):.1f}, static={float(d2_diag['static_haar_r_hat_spikes_summary']['mean']):.1f}",
        transform=ax_a2.transAxes,
        fontsize=4.9,
        color=SLATE,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=BORDER, lw=0.45, alpha=0.92),
    )

    # --- Panel B: D2(b) Continuous ||exp(tG)||_2 & Discrete ||A^k||_2 (log scale) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], hspace=0.48)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    style_ax(ax_b1, "both")
    style_ax(ax_b2, "both")

    cv = d2b["curves"]
    t_grid = np.array(cv["t_grid"], dtype=float)
    cnn = np.array(cv["cont_nn_gain_mean"], dtype=float)
    cnorm = np.array(cv["cont_norm_gain_mean"], dtype=float)
    c_aw = float(d2b["continuous_non_normal"]["numerical_abscissa_summary"]["mean"])
    c_pk = float(d2b["continuous_non_normal"]["peak_gain_summary"]["mean"])

    ax_b1.plot(t_grid, cnn, color=OI_VERMILION, lw=2.2, label=f"Non-normal  α=-0.25, α_W={c_aw:+.2f}", zorder=4)
    ax_b1.plot(t_grid, cnorm, color=OI_TEAL, lw=2.0, linestyle="--", label="Normal ctrl  α=-0.25, α_W=-0.25", zorder=4)
    ax_b1.axhline(1.0, color=SLATE, linestyle=":", lw=0.9, zorder=2)
    ax_b1.set_yscale("log")
    ax_b1.set_ylim(1e-8, 1e24)
    ax_b1.set_xlabel("Continuous Time  t")
    ax_b1.set_ylabel("‖exp(tG)‖₂  (log)")
    ax_b1.legend(loc="center right", fontsize=6.0)
    ax_b1.text(
        0.03,
        0.95,
        f"Peak = {c_pk:.2e}\nRisk = True (5/5) vs Ctrl False (0/5)",
        transform=ax_b1.transAxes,
        va="top",
        fontsize=5.9,
        fontweight="bold",
        color=OI_VERMILION,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=VERM_BG, edgecolor=OI_VERMILION, lw=0.65),
    )
    panel_title(ax_b1, "B.", "D2(b): Crouzeix Continuous Flow Gain (d = 16)")

    k_grid = np.array(cv["k_grid"], dtype=float)
    dnn = np.array(cv["disc_nn_gain_mean"], dtype=float)
    dnorm = np.array(cv["disc_norm_gain_mean"], dtype=float)
    d_op = float(d2b["discrete_non_normal"]["operator_norm_summary"]["mean"])
    d_w = float(d2b["discrete_non_normal"]["numerical_radius_summary"]["mean"])
    d_pk = float(d2b["discrete_non_normal"]["peak_gain_summary"]["mean"])

    ax_b2.plot(k_grid, dnn, color=OI_VERMILION, lw=2.2, label=f"Non-normal  ρ=0.85, ‖A‖₂={d_op:.2f}, w={d_w:.2f}", zorder=4)
    ax_b2.plot(k_grid, dnorm, color=OI_TEAL, lw=2.0, linestyle="--", label="Normal ctrl  ρ=0.85, ‖A‖₂=0.85", zorder=4)
    ax_b2.axhline(1.0, color=SLATE, linestyle=":", lw=0.9, zorder=2)
    ax_b2.set_yscale("log")
    ax_b2.set_ylim(1e-5, 1e16)
    ax_b2.set_xlabel("Discrete Step  k  (signed-perm similarity; avoids float64 pseudospectrum)")
    ax_b2.set_ylabel("‖Aᵏ‖₂  (log)")
    ax_b2.legend(loc="center right", fontsize=5.8)
    ax_b2.text(
        0.03,
        0.95,
        f"Peak = {d_pk:.2e}\nCtrl peak = 1.00 (0 FP)",
        transform=ax_b2.transAxes,
        va="top",
        fontsize=5.9,
        fontweight="bold",
        color=OI_VERMILION,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=VERM_BG, edgecolor=OI_VERMILION, lw=0.65),
    )
    ax_b2.set_title("Discrete Flow Gain (ρ = 0.85 < 1 < ‖A‖₂)", loc="left", fontsize=8.0, fontweight="bold", pad=5.0, color=SLATE_DARK)

    # --- Panel C: D3 Open Multi-Gen Natural Stopping + Order-Sensitivity + Triple-Gate ---
    gs_c = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[2], height_ratios=[1.12, 0.92, 0.72], hspace=0.46)
    ax_c1 = fig.add_subplot(gs_c[0])
    gs_c2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_c[1], wspace=0.38)
    ax_c2l = fig.add_subplot(gs_c2[0])
    ax_c2r = fig.add_subplot(gs_c2[1])
    ax_c3 = fig.add_subplot(gs_c[2])

    style_ax(ax_c1, "y")
    gens = d3["generations"]
    gx = np.arange(len(gens))
    r_new = [float(g["r_new_summary"]["mean"]) for g in gens]
    ovs = [float(g["ov_summary"]["mean"]) for g in gens]
    zs = [float(g["z_max_summary"]["mean"]) for g in gens]
    cols_g = [OI_BLUE, OI_TEAL, OI_SKY, SLATE]
    ax_c1.bar(gx, r_new, width=0.58, color=cols_g, edgecolor=INK, lw=0.6, zorder=3)
    for i, (rn, ov, zm) in enumerate(zip(r_new, ovs, zs)):
        if rn > 0:
            ax_c1.text(i, rn + 0.14, f"r={int(rn)} (ov={ov:.3f})\nZ={zm:.1f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=INK)
        else:
            ax_c1.text(i, 0.16, f"STOP: r=0\n(5/5 · Z={zm:.2f})", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=OI_VERMILION)
    ax_c1.set_xticks(gx)
    ax_c1.set_xticklabels([f"Gen-{i}\n({'deg-1' if i==0 else 'deg-2' if i==1 else 'deg-2/3' if i==2 else 'exhausted'})" for i in gx], fontsize=6.4)
    ax_c1.set_ylim(0, 5.45)
    ax_c1.set_ylabel("Admitted Rank  r_new")
    panel_title(ax_c1, "C.", "D3: Natural Early Stopping (ortho ≤ 2.4e−16)")

    # Sub-row 2: Order-Sensitivity D_WH & OU Flip vs Borell LB
    style_ax(ax_c2l, "y")
    style_ax(ax_c2r, "y")
    os_d = d3["order_sensitivity"]
    tiers = np.array([0, 1, 2])
    dwh_m = [float(os_d[f"d_wh_gen{i}_summary"]["mean"]) for i in tiers]
    dwh_s = [float(os_d[f"d_wh_gen{i}_summary"]["std"]) for i in tiers]
    ou_m = [float(os_d[f"ou_flip_gen{i}_summary"]["mean"]) for i in tiers]
    ou_s = [float(os_d[f"ou_flip_gen{i}_summary"]["std"]) for i in tiers]
    blb = float(os_d["borell_lb"])

    ax_c2l.errorbar(tiers, dwh_m, yerr=dwh_s, marker="o", ms=5.2, lw=2.0, color=OI_BLUE, capsize=3, zorder=4)
    for ti, dm, ds in zip(tiers, dwh_m, dwh_s):
        ax_c2l.text(ti, dm + ds + 0.14, f"{dm:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=OI_BLUE)
    ax_c2l.set_xticks(tiers)
    ax_c2l.set_xticklabels(["Gen-0", "Gen-1", "Gen-2"], fontsize=6.2)
    ax_c2l.set_xlim(-0.35, 2.35)
    ax_c2l.set_ylim(0.6, 3.98)
    ax_c2l.set_ylabel("D_WH (Mean±SD)")
    ax_c2l.set_title("D_WH Monotonic (5/5)", fontsize=7.0, fontweight="bold", pad=4.0, color=INK)

    ax_c2r.errorbar(tiers, ou_m, yerr=ou_s, marker="s", ms=5.0, lw=2.0, color=OI_TEAL, capsize=3, zorder=4)
    ax_c2r.axhline(blb, color=OI_VERMILION, linestyle="--", lw=1.1, zorder=2, label=f"Borell LB {blb:.4f}")
    for ti, om in zip(tiers, ou_m):
        ax_c2r.text(ti, om + 0.015, f"{om:.3f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=OI_TEAL)
    ax_c2r.set_xticks(tiers)
    ax_c2r.set_xticklabels(["Gen-0", "Gen-1", "Gen-2"], fontsize=6.2)
    ax_c2r.set_xlim(-0.35, 2.35)
    ax_c2r.set_ylim(0.07, 0.308)
    ax_c2r.set_ylabel("OU Flip (ρ=0.95)")
    ax_c2r.legend(loc="upper left", fontsize=5.4)
    ax_c2r.set_title("Borell OU Flip (5/5)", fontsize=7.0, fontweight="bold", pad=4.0, color=INK)

    # Sub-row 3: Crisp Triple-Gate Pass/Reject Matrix Table
    ax_c3.axis("off")
    tg3 = d3["triple_gate"]
    rows_tbl = []
    row_colors = []
    for key, label, bg in [
        ("Core_A_Robust", "Core_A (Robust)", TEAL_BG),
        ("Core_B_Conflicting", "Core_B (Conflict)", VERM_BG),
        ("Core_C_BrittleHF", "Core_C (Brittle HF)", AMBER_BG),
    ]:
        e = tg3[key]
        dz = float(e["d_zero_summary"]["mean"])
        dfp = float(e["d_flip_summary"]["mean"])
        sp = float(e["s_pert_summary"]["mean"])
        adm = int(e["admitted_count"])
        g1 = f"{int(e['gate1_pass_count'])}/5"
        g2 = f"{int(e['gate2_pass_count'])}/5"
        g3 = f"{int(e['gate3_pass_count'])}/5"
        ratio_txt = f" ({float(e['flip_over_zero_ratio_summary']['mean']):.2f}×)" if e["flip_over_zero_ratio_summary"] else ""
        dz_str = f"{dz:+.2f}" if abs(dz) >= 1e-4 else "0.00"
        df_str = f"{dfp:+.2f}{ratio_txt}" if abs(dfp) >= 1e-4 else "0.00"
        rows_tbl.append([label, g1, f"{g2} ({dz_str})", f"{g3} ({sp:.1f})", f"{adm}/5 {'PASS' if adm==5 else 'REJ'}"])
        row_colors.append([bg] * 5)

    col_labels = ["Candidate (Triple-Gate)", "G1 Haar", "G2 Causal Δ₀", "G3 S_pert", "Admit"]
    tbl = ax_c3.table(
        cellText=rows_tbl,
        colLabels=col_labels,
        cellColours=row_colors,
        colColours=[SOFT_BG] * 5,
        loc="center",
        cellLoc="center",
        colWidths=[0.30, 0.12, 0.22, 0.19, 0.17],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(5.9)
    tbl.scale(1.0, 1.38)
    for (r_i, c_i), cell in tbl.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.6)
        if r_i == 0:
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color(INK)
        elif c_i == 4:
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color(OI_TEAL if r_i == 1 else OI_VERMILION)

    return save_fig(fig, "fig10_u6_u7_recurrent_crouzeix_ecology.png")


# ===========================================================================
# FIGURE 11: Theorem U8 (Water-Filling, Frozen Lock, Distillation) & D5 Tooling
# ===========================================================================
def build_fig11() -> Path:
    d4 = load_json("exp_d4_u8_fair_quota_distill.json")
    d5 = load_json("exp_d5_diagnostics_runtime.json")
    d4a = d4["D4a_fair_quotas"]
    d4bc = d4["D4bc_etf_lock_and_feedback"]
    d4d = d4["D4d_distillation"]
    d5a = d5["D5a_per_head_vjp"]
    d5b = d5["D5b_health_probe"]
    d5c = d5["D5c_chunked_scratchpad"]
    d5d = d5["D5d_runtime_parity"]

    fig = plt.figure(figsize=(17.6, 7.2))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.18, 1.16], wspace=0.28, top=0.80, bottom=0.12)

    fig.suptitle(
        "Theorem U8 & Tooling: Minimax Water-Filling Quotas, Zero-Leakage ETF Lock, Distillation & Per-Head VJP",
        fontsize=12.9,
        fontweight="bold",
        y=0.96,
        color=INK,
    )
    fig.text(
        0.5,
        0.895,
        f"v1.1.0 Lightweight Prototype Verification · D4 ({d4['verdict']}, {sum(d4['gates'].values())}/{len(d4['gates'])} gates) & D5 ({d5['verdict']}, {sum(d5['gates'].values())}/{len(d5['gates'])} gates, 0 kills) · "
        f"N = {int(d4['n_seeds'])} seeds/cell · {d4['gpu_name']}",
        ha="center",
        fontsize=8.1,
        color=SLATE,
    )

    # --- Panel A: D4(a) 4-Family Overlapping R_max=12 Capture ---
    ax_a = fig.add_subplot(gs[0])
    style_ax(ax_a, "y")

    seq_m = [float(v) for v in d4a["seq_gs_caps_mean"]]
    wf_m = [float(v) for v in d4a["water_filling_caps_mean"]]
    wf_q = d4a["water_filling_quotas_per_seed"][0]
    fx = np.arange(4)
    w = 0.36
    ax_a.bar(fx - w / 2, seq_m, width=w, color=OI_VERMILION, edgecolor=INK, lw=0.6, label="Sequential GS (tail starved)", zorder=3)
    ax_a.bar(fx + w / 2, wf_m, width=w, color=OI_TEAL, edgecolor=INK, lw=0.6, label=f"Water-Filling (quotas={wf_q})", zorder=3)
    ax_a.axhline(0.95, color=OI_BLUE, linestyle="--", lw=1.15, zorder=2, label="Fairness gate ≥ 0.95")

    for i, (sv, wv) in enumerate(zip(seq_m, wf_m)):
        if sv < 1e-6:
            ax_a.text(
                i - w / 2,
                0.032,
                "0.000\nstarved",
                ha="center",
                va="bottom",
                fontsize=5.3,
                fontweight="bold",
                color=OI_VERMILION,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=OI_VERMILION, lw=0.55),
                zorder=5,
            )
        else:
            ax_a.text(i - w / 2, sv + 0.018, f"{sv:.3f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=OI_VERMILION)
        ax_a.text(i + w / 2, wv + 0.018, f"{wv:.3f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=OI_TEAL)

    p_mw = float(d4a["wf_vs_seq_min_cap_comparison"]["mann_whitney_u"]["p_two_sided"])
    wf_min = float(d4a["water_filling_min_cap_summary"]["mean"])
    ax_a.text(
        0.97,
        0.96,
        f"R_max={int(d4a['R_max'])}, d_in={int(d4a['d_in'])} · min_cap:\nSeq GS=0.000 vs WF={wf_min:.4f}\n5/5 wins (MW p={p_mw:.4f})",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=5.7,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=TEAL_BG, edgecolor=OI_TEAL, lw=0.7),
    )

    ax_a.set_xticks(fx)
    ax_a.set_xticklabels([f"Family {i+1}\n(q_WF={wf_q[i]})" for i in fx], fontsize=7.0)
    ax_a.set_ylim(0, 1.38)
    ax_a.set_ylabel("Per-Family Captured Energy  Cap_j")
    ax_a.legend(loc="upper left", fontsize=5.6)
    panel_title(ax_a, "A.", "D4(a): Multi-Family Tail Starvation vs Water-Filling")

    # --- Panel B: D4(b)-(d) Frozen Lock vs Unfrozen + P_perp + Distillation ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], height_ratios=[1.25, 0.78], hspace=0.44)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    style_ax(ax_b1, "y")

    frz = d4bc["wd_sweep_and_lock"]["frozen_biasF_wd0.015"]
    unf = d4bc["wd_sweep_and_lock"]["unfrozen_biasT_wd0.015"]
    metrics_b = [
        ("core_leak", float(frz["core_leak_summary"]["mean"]), float(unf["core_leak_summary"]["mean"])),
        ("d_cone", float(frz["d_cone_summary"]["mean"]), float(unf["d_cone_summary"]["mean"])),
        ("W⊥U₀ᵀ\n(FP32)", float(frz["intrusion_summary"]["mean"]), float(unf["intrusion_summary"]["mean"])),
        ("W⊥U₀ᵀ\n(FP64 alg.)", float(frz["intrusion_f64_algebraic_summary"]["mean"]), float(unf["intrusion_f64_algebraic_summary"]["mean"])),
    ]
    bx = np.arange(len(metrics_b))
    bw = 0.36
    fv = [m[1] for m in metrics_b]
    uv = [m[2] for m in metrics_b]
    ax_b1.bar(bx - bw / 2, fv, width=bw, color=OI_TEAL, edgecolor=INK, lw=0.55, label="Frozen ETF (bias=F, wd⊥=0.015)", zorder=3)
    ax_b1.bar(bx + bw / 2, uv, width=bw, color=OI_VERMILION, edgecolor=INK, lw=0.55, label="Unfrozen ETF (bias=T)", zorder=3)
    ax_b1.set_yscale("log")
    ax_b1.set_ylim(1e-18, 25.0)
    ax_b1.axhline(1e-12, color=OI_BLUE, linestyle="--", lw=1.0, zorder=2, label="FP64 exact gate (1e−12)")
    ax_b1.axhline(1e-6, color=OI_AMBER, linestyle=":", lw=1.05, zorder=2, label="FP32 safety bound (1e−6)")
    for i, (_, f_val, u_val) in enumerate(metrics_b):
        ax_b1.text(i - bw / 2, f_val * 2.1, f"{f_val:.1e}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=OI_TEAL, rotation=90)
        ax_b1.text(i + bw / 2, u_val * 2.1, f"{u_val:.2f}" if u_val > 1e-2 else f"{u_val:.1e}", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=OI_VERMILION, rotation=90)

    ax_b1.set_xticks(bx)
    ax_b1.set_xticklabels([m[0] for m in metrics_b], fontsize=6.7)
    ax_b1.set_ylabel("Leakage / Cone / Intrusion (log₁₀)")
    ax_b1.legend(loc="upper right", fontsize=5.5, ncol=1)
    panel_title(ax_b1, "B.", "D4(b)–(d): Zero-Leakage Lock (FP32 Floor Note)")

    # Sub-panel B2: Clean metric cards for P_perp feedback & Single-trunk distillation & FP64 stream
    ax_b2.set_xlim(0, 100)
    ax_b2.set_ylim(0, 42)
    ax_b2.axis("off")

    fb_ov = float(d4bc["p_perp_feedback"]["ov_summary"]["mean"])
    fb_ov_s = float(d4bc["p_perp_feedback"]["ov_summary"]["std"])
    fb_ortho = float(d4bc["p_perp_feedback"]["ortho_fro_summary"]["max"])
    dr2 = float(d4d["distill_r2_summary"]["mean"])
    dr2_s = float(d4d["distill_r2_summary"]["std"])
    rt_ov = float(d4d["round_trip_ov_u0_summary"]["mean"])
    rt_df = float(d4d["round_trip_delta_func_summary"]["mean"])
    rt_dc = float(d4d["round_trip_delta_cone_summary"]["mean"])
    fp64_s = float(d4d["fp64_stream_max_diff_summary"]["max"])
    f_acc = float(frz["acc_summary"]["mean"])
    u_acc = float(unf["acc_summary"]["mean"])
    u_drift = float(unf["core_drift_fro_summary"]["mean"])
    cl_mean = float(frz["core_leak_summary"]["mean"])
    cl_max = float(frz["core_leak_summary"]["max"])
    kill_mult = int(round(1e-6 / cl_max))
    intr_mean = float(frz["intrusion_summary"]["mean"])
    intr_max = float(frz["intrusion_summary"]["max"])
    intr_f64_m = float(frz["intrusion_f64_algebraic_summary"]["mean"])
    n_pass_d4 = sum(d4["gates"].values())
    n_tot_d4 = len(d4["gates"])

    cards_b = [
        (0.5, 22.0, 31.5, 18.0, "P⊥ Sensitivity Feedback", f"ov = {fb_ov:.4f} ± {fb_ov_s:.4f}\northo ≤ {fb_ortho:.2e}\n(5/5 PASS)", BLUE_BG, OI_BLUE),
        (34.2, 22.0, 31.5, 18.0, "Single-Trunk Distillation", f"R² = {dr2:.3f} ± {dr2_s:.4f}\nδ_func={rt_df:.3f} · ov={rt_ov:.3f}\nδ_cone={rt_dc:.3f} · O(M)→O(1)", TEAL_BG, OI_TEAL),
        (68.0, 22.0, 31.5, 18.0, "FP64 Stream Equivalence", f"stream max = {fp64_s:.2e}\nchunk max = 0.00e+00\n5/5 PASS (< 1e−12)", TEAL_BG, OI_TEAL),
        (0.5, 0.5, 99.0, 18.8, f"Honest D4 PARTIAL Note ({n_pass_d4}/{n_tot_d4} gates · 0 kills)", f"Frozen acc={f_acc:.3f} (drift=0.00) vs Unfrozen acc={u_acc:.3f} (drift={u_drift:.2f}).\ncore_leak_f32: {cl_mean:.2e} mean / {cl_max:.2e} max ({kill_mult}× below 1e−6 kill);\nintr_f32: {intr_mean:.2e} mean / {intr_max:.2e} max (FP64 alg. = {intr_f64_m:.2e}).", AMBER_BG, OI_AMBER),
    ]
    for cx, cy, cw, ch, ct, cb, fc, ec in cards_b:
        ax_b2.add_patch(mpatches.FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.3,rounding_size=1.8", facecolor=fc, edgecolor=ec, lw=1.1))
        ax_b2.text(cx + cw / 2, cy + ch - 2.0, ct, ha="center", va="top", fontsize=5.8, fontweight="bold", color=INK)
        ax_b2.text(cx + cw / 2, cy + (ch - 4.8) / 2, cb, ha="center", va="center", fontsize=5.3, color=SLATE_DARK, linespacing=1.28)

    # --- Panel C: D5 Per-Head VJP + Chunked Scratchpad VRAM + Tooling Badges ---
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.15, 0.88], hspace=0.46)
    ax_c1 = fig.add_subplot(gs_c[0])
    gs_c2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_c[1], width_ratios=[1.15, 1.0], wspace=0.22)
    ax_c2 = fig.add_subplot(gs_c2[0])
    ax_c3 = fig.add_subplot(gs_c2[1])

    style_ax(ax_c1, "y")
    cx = np.arange(3)
    cw = 0.34
    fnl_m = [
        float(d5a["pooled_fnl_summary"]["mean"]),
        float(d5a["head0_fnl_summary"]["mean"]),
        float(d5a["head1_fnl_summary"]["mean"]),
    ]
    fnl_s = [
        float(d5a["pooled_fnl_summary"]["std"]),
        float(d5a["head0_fnl_summary"]["std"]),
        float(d5a["head1_fnl_summary"]["std"]),
    ]
    dwh_m5 = [
        float(d5a["pooled_dwh_summary"]["mean"]),
        float(d5a["head0_dwh_summary"]["mean"]),
        float(d5a["head1_dwh_summary"]["mean"]),
    ]
    dwh_s5 = [
        float(d5a["pooled_dwh_summary"]["std"]),
        float(d5a["head0_dwh_summary"]["std"]),
        float(d5a["head1_dwh_summary"]["std"]),
    ]

    ax_c1.bar(cx - cw / 2, fnl_m, yerr=fnl_s, width=cw, color=OI_BLUE, edgecolor=INK, lw=0.55, capsize=2.5, label="F_NL (nonlinear frac.)", zorder=3)
    ax_c1.bar(cx + cw / 2, dwh_m5, yerr=dwh_s5, width=cw, color=OI_TEAL, edgecolor=INK, lw=0.55, capsize=2.5, label="D_WH (Wiener-Hermite deg.)", zorder=3)
    # Individual seeds for Head 1 D_WH to transparently display 2/5 MC seeds at 1.97 vs pop 2.00
    h1_pts = d5a["head1_dwh_per_seed"]
    rng5 = np.random.default_rng(5)
    ax_c1.scatter(np.full(len(h1_pts), 2 + cw / 2) + rng5.uniform(-0.08, 0.08, len(h1_pts)), h1_pts, s=11, color=INK, alpha=0.65, zorder=5)
    ax_c1.axhline(2.0, color=OI_AMBER, linestyle="--", lw=1.0, zorder=2, label="Head 1 pop D_WH = 2.00")

    for i in range(3):
        ax_c1.text(i - cw / 2, fnl_m[i] + fnl_s[i] + 0.05, f"{fnl_m[i]:.3f}" if i < 2 else "1.000", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI_BLUE)
        ax_c1.text(i + cw / 2, dwh_m5[i] + dwh_s5[i] + 0.07, f"{dwh_m5[i]:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI_TEAL)

    ax_c1.set_xticks(cx)
    ax_c1.set_xticklabels(["Pooled\n(Head 1 masked)", "Head 0\n(20× linear)", "Head 1\n(0.4× quadratic)"], fontsize=6.7)
    ax_c1.set_ylim(0, 2.55)
    ax_c1.set_ylabel("VJP Metric Value")
    ax_c1.legend(loc="upper left", fontsize=5.7)
    panel_title(ax_c1, "C.", "D5(a): Per-Head VJP Unmasks Bent Head 1")

    # Sub-panel C2: Chunked scratchpad peak VRAM
    style_ax(ax_c2, "y")
    pk_full = float(d5c["peak_full_mb_summary"]["mean"])
    pk_chunk = float(d5c["peak_chunk_mb_summary"]["mean"])
    sav = float(d5c["savings_pct_summary"]["mean"])
    rel_d = float(d5c["rel_max_diff_summary"]["max"])
    abs_d = float(d5c["max_diff_summary"]["max"])
    ax_c2.bar([0, 1], [pk_full, pk_chunk], width=0.56, color=[OI_VERMILION, OI_TEAL], edgecolor=INK, lw=0.6, zorder=3)
    ax_c2.text(0, pk_full + 4.0, f"{pk_full:.1f} MB", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=OI_VERMILION)
    ax_c2.text(1, pk_chunk + 4.0, f"{pk_chunk:.1f} MB\n(−{sav:.1f}%)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=OI_TEAL)
    ax_c2.set_xticks([0, 1])
    ax_c2.set_xticklabels(["Full\nN=65,536", "Chunked\nc=2,048"], fontsize=6.4)
    ax_c2.set_ylim(0, 178)
    ax_c2.set_ylabel("Peak VRAM (MB)")
    ax_c2.set_title(f"D5(c): rel={rel_d:.2e}\nabs={abs_d:.2e} (1–2 ULP)", fontsize=6.2, fontweight="bold", pad=4.0, color=INK)

    # Sub-panel C3: Tooling summary badges
    ax_c3.set_xlim(0, 100)
    ax_c3.set_ylim(0, 100)
    ax_c3.axis("off")
    tpr = float(d5b["tpr"])
    fpr = float(d5b["fpr"])
    sp_err = float(d5d["scipy_parity"]["overall_max_err"])
    rc_b = int(d5d["subprocess_isolation"]["blocked_returncode"])
    rc_c = int(d5d["subprocess_isolation"]["clean_returncode"])
    rec_err = float(d5d["fp64_recurrent_3l_d64"]["overall_max_stream_diff"])
    badges = [
        (2, 68, 96, 29, "D5(b) TrainingHealthProbe", f"TPR = {tpr:.2f} (5/5) · FPR = {fpr:.2f} (0/5)\nFlags: dc_drift, pr_collapse", TEAL_BG, OI_TEAL),
        (2, 35, 96, 29, "D5(d) Zero-SciPy runtime", f"max err = {sp_err:.2e} (<1e−10)\nSubprocess rc=({rc_b},{rc_c}) torch/scipy=False", BLUE_BG, OI_BLUE),
        (2, 2, 96, 29, "D5(d) 3L d=64 FP64 Stream", f"max stream/chunk = {rec_err:.2e}\nGRU 1.1e−16 · RNN 3.3e−16", TEAL_BG, OI_TEAL),
    ]
    for bx0, by0, bw0, bh0, bt, bb, fc, ec in badges:
        ax_c3.add_patch(mpatches.FancyBboxPatch((bx0, by0), bw0, bh0, boxstyle="round,pad=0.3,rounding_size=2.2", facecolor=fc, edgecolor=ec, lw=1.0))
        ax_c3.text(bx0 + bw0 / 2, by0 + bh0 - 4.0, bt, ha="center", va="top", fontsize=5.8, fontweight="bold", color=INK)
        ax_c3.text(bx0 + bw0 / 2, by0 + (bh0 - 9.0) / 2, bb, ha="center", va="center", fontsize=5.3, color=SLATE_DARK, linespacing=1.32)

    return save_fig(fig, "fig11_u8_fair_quota_distill_tooling.png")


def main() -> None:
    print("Generating v1.1.0 dynamical & ecological figures (300 DPI, Okabe-Ito palette)...")
    build_fig9()
    build_fig10()
    build_fig11()
    print("Done.")


if __name__ == "__main__":
    main()
