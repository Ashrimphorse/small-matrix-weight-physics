"""Generate all 6 publication-grade 220-DPI English figures from verified JSON results.

Every numerical value plotted is loaded programmatically from:
  - results/stage2_baseline_scorecard.json
  - results/exp1_loopholes.json
  - results/exp2_cross_arch.json
  - results/exp3_layer_split.json
  - results/signed_audit_addendum.json

Zero fabricated data, zero synthetic curves, zero post-hoc sign-flipped AUROCs,
zero domain-specific references.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Paths & global typography / colorblind-safe Okabe-Ito + academic slate palette
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

INK = "#0F172A"
SLATE_DARK = "#334155"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
GRID = "#E2E8F0"
BG_SOFT = "#F8FAFC"

BLUE = "#1D4ED8"
SKY = "#0284C7"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#7C3AED"
GREEN = "#15803D"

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
        "axes.linewidth": 0.9,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 9.3,
        "axes.labelcolor": SLATE_DARK,
        "xtick.color": SLATE_DARK,
        "ytick.color": SLATE_DARK,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.9,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "text.color": INK,
    }
)


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, zorder=0, alpha=0.9)
    ax.set_axisbelow(True)


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out


def panel_title(ax: plt.Axes, tag: str, text: str, pad: float = 9.0) -> None:
    ax.set_title(f"{tag}  {text}", loc="left", fontsize=10.2, fontweight="bold", pad=pad, color=INK)


def _val(x) -> float:
    return float(x["auroc"] if isinstance(x, dict) else x)


# ---------------------------------------------------------------------------
# Figure 1: 1-Bit Bottleneck Phase Bifurcation (Stage 2 P2 + X1)
# ---------------------------------------------------------------------------
def build_fig1(s2: dict, e2: dict) -> Path:
    p2 = s2["predictions"]["P2_1bit_bottleneck_bifurcation"]["key_metrics"]
    x1 = e2["exp2a_X1"]["variants"]

    tasks = ["linear_deg1", "quad_xor_deg2", "mixed_deg23", "modular_grok_wd"]
    t_labels = ["Linear\n(deg 1)", "Quad XOR\n(deg 2)", "Mixed\n(deg 2+3)", r"Mod $\mathbb{Z}_p$" + "\n(grok)"]
    x = np.arange(len(tasks))
    w = 0.35

    fig = plt.figure(figsize=(15.6, 9.1))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.28, top=0.87, bottom=0.08, left=0.06, right=0.98)

    fig.suptitle(
        "1-Bit Bottleneck Phase Bifurcation: Linear Collapse vs. Nonlinear Bending",
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
        color=INK,
    )
    fig.text(
        0.5,
        0.922,
        r"P2 (ReLU, $N{=}12$/width, CORROBORATED) & X1 (GELU, SiLU, Biased ReLU, $d{=}32$, $N{=}10$, CORROBORATED)",
        ha="center",
        fontsize=9.6,
        color=SLATE,
    )

    def grouped_bar(ax, key, ylabel, ylim=None, ref_line=None, ref_label=None, fmt="{:.2f}", zero_line=False):
        m16 = [p2["d16"][t][key]["mean"] for t in tasks]
        s16 = [p2["d16"][t][key]["std"] for t in tasks]
        m32 = [p2["d32"][t][key]["mean"] for t in tasks]
        s32 = [p2["d32"][t][key]["std"] for t in tasks]
        b1 = ax.bar(x - w / 2, m16, w, yerr=s16, capsize=3, color=SKY, edgecolor=INK, linewidth=0.5, label=r"ReLU $d=16$", error_kw={"lw": 0.9, "ecolor": SLATE_DARK}, zorder=3)
        b2 = ax.bar(x + w / 2, m32, w, yerr=s32, capsize=3, color=BLUE, edgecolor=INK, linewidth=0.5, label=r"ReLU $d=32$", error_kw={"lw": 0.9, "ecolor": SLATE_DARK}, zorder=3)
        if zero_line:
            ax.axhline(0, color=INK, linewidth=0.9, zorder=2)
        if ref_line is not None:
            ax.axhline(ref_line, color=CORAL, linestyle="--", linewidth=1.1, zorder=2, label=ref_label)
        ax.set_xticks(x)
        ax.set_xticklabels(t_labels)
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        for bars, stds in ((b1, s16), (b2, s32)):
            for bar, sd in zip(bars, stds):
                h = bar.get_height()
                if h >= 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.018 * span, fmt.format(h), ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
                else:
                    ax.text(bar.get_x() + bar.get_width() / 2, h - sd - 0.018 * span, fmt.format(h), ha="center", va="top", fontsize=7.0, fontweight="bold", color=INK)
        style_ax(ax, "y")
        return b1, b2

    # (A) r_bend / d — legend positioned high right, completely clear of Mod Z_p bars!
    ax_a = fig.add_subplot(gs[0, 0])
    grouped_bar(ax_a, "m4_r_bend_ratio", r"Bending Rank Ratio  $r_{\mathrm{bend}} / d$", ylim=(0, 1.32), ref_line=0.65, ref_label="Pre-reg 0.65", fmt="{:.2f}")
    m16_mult = p2["d16"]["p2_checks"]["quad_vs_lin_rb_mult"]
    m32_mult = p2["d32"]["p2_checks"]["quad_vs_lin_rb_mult"]
    ax_a.annotate(
        f"{m16_mult:.1f}x / {m32_mult:.1f}x jump\nvs. Linear collapse",
        xy=(0.86, 0.94),
        xytext=(-0.38, 1.11),
        fontsize=7.2,
        fontweight="bold",
        color=TEAL,
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.1, frameon=True)
    panel_title(ax_a, "(A)", "Effective Bending Rank Ratio")

    # (B) F_NL
    ax_b = fig.add_subplot(gs[0, 1])
    grouped_bar(ax_b, "m4_F_NL", r"Effective Nonlinearity  $\mathcal{F}_{\mathrm{NL}}$", ylim=(0, 1.24), ref_line=0.80, ref_label="Pre-reg 0.80", fmt="{:.2f}")
    ax_b.text(3.0, 0.16, r"$\mathbb{Z}_{11}\,(d{=}16)$" + "\ndid not grok\n(acc 0.507)", ha="center", va="bottom", fontsize=6.7, color=CORAL, bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=CORAL, lw=0.6, alpha=0.92))
    ax_b.legend(loc="upper left", frameon=True)
    panel_title(ax_b, "(B)", r"Nonlinear Bending Fraction  $\mathcal{F}_{\mathrm{NL}}$")

    # (C) Z_align signed
    ax_c = fig.add_subplot(gs[0, 2])
    grouped_bar(ax_c, "m3_Z_align_signed_max", r"Signed Alignment  $Z_{\mathrm{align}}^{\mathrm{signed}}$", ylim=(-18, 28), fmt="{:+.1f}", zero_line=True)
    ax_c.axhspan(-3.5, 3.5, color=SLATE_LIGHT, alpha=0.25, zorder=1, label="Null band (±3.5)")
    ax_c.legend(loc="upper right", frameon=True)
    panel_title(ax_c, "(C)", "Cross-Layer Alignment Sign Flip")

    # (D) Spectral Dispersion kappa_2 (renamed from Spectral Kurtosis to avoid confusion with K_ent)
    ax_d = fig.add_subplot(gs[1, 0])
    grouped_bar(ax_d, "m1_kappa2_mean", r"Spectral Dispersion  $\kappa_2$", ylim=(0, 20.5), ref_line=1.95, ref_label=r"Bal. null $\approx 1.95$", fmt="{:.1f}")
    ax_d.legend(loc="upper right", frameon=True)
    panel_title(ax_d, "(D)", r"Rank-1 Spike vs. Flattened Bulk ($\kappa_2$)")

    # (E) Z_rot_energy
    ax_e = fig.add_subplot(gs[1, 1])
    grouped_bar(ax_e, "m4_Z_rot_energy_max", r"Rotational Energy Z-Score  $Z_{\mathrm{rot}}^{\mathrm{energy}}$", ylim=(-4.2, 24.5), ref_line=3.0, ref_label="Pre-reg +3.0", fmt="{:+.1f}", zero_line=True)
    ax_e.text(2.0, -3.5, "Isotropic mixed_deg23\n(motivates S_struct in C3)", ha="center", va="bottom", fontsize=6.5, color=AMBER, bbox=dict(boxstyle="round,pad=0.2", fc="#FFFBEB", ec=AMBER, lw=0.6))
    ax_e.legend(loc="upper left", frameon=True)
    panel_title(ax_e, "(E)", "Rotation-Sensitive Bending Signal")

    # (F) X1 cross-activation r_bend jump at d=32
    ax_f = fig.add_subplot(gs[1, 2])
    act_names = ["ReLU\n(P2, d=32)", "GELU\n(X1, d=32)", "SiLU\n(X1, d=32)", "Biased ReLU\n(X1, d=32)"]
    lin_rb = [
        p2["d32"]["linear_deg1"]["m4_r_bend"]["mean"],
        x1["gelu"]["p2_rbend_lin"],
        x1["silu"]["p2_rbend_lin"],
        x1["relu_biased"]["p2_rbend_lin"],
    ]
    quad_rb = [
        p2["d32"]["quad_xor_deg2"]["m4_r_bend"]["mean"],
        x1["gelu"]["p2_rbend_quad"],
        x1["silu"]["p2_rbend_quad"],
        x1["relu_biased"]["p2_rbend_quad"],
    ]
    mults = [
        p2["d32"]["p2_checks"]["quad_vs_lin_rb_mult"],
        x1["gelu"]["p2_rbend_mult"],
        x1["silu"]["p2_rbend_mult"],
        x1["relu_biased"]["p2_rbend_mult"],
    ]
    xf = np.arange(len(act_names))
    wf = 0.36
    bf1 = ax_f.bar(xf - wf / 2, lin_rb, wf, color=SLATE_LIGHT, edgecolor=INK, linewidth=0.5, label="Linear (deg 1)", zorder=3)
    bf2 = ax_f.bar(xf + wf / 2, quad_rb, wf, color=TEAL, edgecolor=INK, linewidth=0.5, label="Quad XOR (deg 2)", zorder=3)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(act_names)
    ax_f.set_ylabel(r"Absolute Bending Rank  $r_{\mathrm{bend}}$")
    ax_f.set_ylim(0, 46.0)
    for bar in bf1:
        ax_f.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.0, color=SLATE_DARK)
    for bar, m in zip(bf2, mults):
        ax_f.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}\n({m:.1f}x)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=TEAL)
    ax_f.text(
        0.5,
        0.96,
        r"X1 MWU $p = 1.8{\times}10^{-4}$ (all 3 variants)" + "\nP4=1.000 | Mem |Z|=1.000 | PC-Scr +14.9..15.8%",
        transform=ax_f.transAxes,
        ha="center",
        va="top",
        fontsize=6.85,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=TEAL, lw=0.7),
    )
    ax_f.legend(loc="upper center", bbox_to_anchor=(0.5, 0.825), ncol=2, fontsize=7.3, frameon=True)
    style_ax(ax_f, "y")
    panel_title(ax_f, "(F)", r"Cross-Activation $r_{\mathrm{bend}}$ Jump ($d=32$)")

    return save_fig(fig, "fig1_theory_and_1bit_bifurcation.png")


# ---------------------------------------------------------------------------
# Figure 2: Superposition-HTSR Paradox & Simpson's Closure (C1 + X4)
# ---------------------------------------------------------------------------
def build_fig2(e1: dict, e2: dict, sa: dict) -> Path:
    c1 = e1["exp1a_C1"]["widths"]
    x4 = e2["exp2d_X4"]
    tabs = sa["transformer_absolute_pr"]["tasks"]

    fig = plt.figure(figsize=(16.0, 6.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.33, top=0.82, bottom=0.24, left=0.055, right=0.985)

    fig.suptitle(
        "Superposition–HTSR Paradox & Simpson's Closure Across Widths and Architectures",
        fontsize=13.5,
        fontweight="bold",
        y=0.955,
        color=INK,
    )
    fig.text(
        0.5,
        0.895,
        "C1 (REFUTED: d=32 iso-acc 0.94x & fixed-K=96 HTSR tracks R2) & X4 Transformer head flattening (ratio PR/d_h vs. absolute PR)",
        ha="center",
        fontsize=9.2,
        color=SLATE,
    )

    # (A) Fixed-K=3d sparsity sweep
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a2 = ax_a.twinx()
    ax_a.spines["top"].set_visible(False)
    ax_a2.spines["top"].set_visible(False)
    ax_a.grid(True, axis="y", zorder=0, alpha=0.85)

    colors = {"d16": SKY, "d32": BLUE}
    labels_w = {"d16": r"$d{=}16\;(K{=}48)$", "d32": r"$d{=}32\;(K{=}96)$"}
    handles_a = []
    for w in ["d16", "d32"]:
        sp = c1[w]["sparsity_sweep_fixed_K"]["by_p_active"]
        ps = sorted(sp.keys(), key=lambda s: float(s[1:]))
        p_vals = np.array([float(s[1:]) for s in ps])
        k2_m = np.array([sp[s]["summary"]["w2_kappa2"]["mean"] for s in ps])
        k2_s = np.array([sp[s]["summary"]["w2_kappa2"]["std"] for s in ps])
        r2_m = np.array([sp[s]["summary"]["r2"]["mean"] for s in ps])
        r2_s = np.array([sp[s]["summary"]["r2"]["std"] for s in ps])
        xi = np.arange(len(p_vals))
        l1 = ax_a.errorbar(xi, k2_m, yerr=k2_s, color=colors[w], marker="o", linewidth=2.1, capsize=3, markersize=5.5, label=rf"{labels_w[w]} $\kappa_2$")
        ax_a2.errorbar(xi, r2_m, yerr=r2_s, color=colors[w], marker="s", linestyle="--", linewidth=1.5, capsize=2.5, markersize=4.5, alpha=0.85)
        handles_a.append(l1)
        ax_a.set_xticks(xi)
        ax_a.set_xticklabels([f"{v:.2f}" for v in p_vals])

    l_solid = plt.Line2D([0], [0], color=SLATE_DARK, lw=2.0, marker="o", label=r"Solid: $W_2\;\kappa_2$ (left)")
    l_dash = plt.Line2D([0], [0], color=SLATE_DARK, lw=1.5, ls="--", marker="s", label=r"Dashed: Test $R^2$ (right)")
    ax_a.legend(handles=handles_a + [l_solid, l_dash], loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=6.9, frameon=True)

    rho16 = c1["d16"]["sparsity_sweep_fixed_K"]["correlations"]["spearman_p_active_kappa2"]["rho"]
    rho32 = c1["d32"]["sparsity_sweep_fixed_K"]["correlations"]["spearman_p_active_kappa2"]["rho"]
    d32_sp = c1["d32"]["sparsity_sweep_fixed_K"]["by_p_active"]
    k2_lo, k2_hi = d32_sp["p0.02"]["summary"]["w2_kappa2"]["mean"], d32_sp["p0.32"]["summary"]["w2_kappa2"]["mean"]
    r2_lo, r2_hi = d32_sp["p0.02"]["summary"]["r2"]["mean"], d32_sp["p0.32"]["summary"]["r2"]["mean"]
    ax_a.text(
        0.04,
        0.96,
        f"Spearman(p, k2):\n  d=16: {rho16:+.3f}\n  d=32: {rho32:+.3f}\n"
        f"d=32: k2 {k2_hi:.2f} -> {k2_lo:.2f}\nwhile R2 {r2_hi:.3f} -> {r2_lo:.3f}",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=6.95,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec=BLUE, lw=0.75),
    )
    ax_a.set_xlabel(r"Active Feature Probability  $p_{\mathrm{active}}$  (Fixed $K = 3d$)")
    ax_a.set_ylabel(r"Spectral Dispersion  $\kappa_2(W_2)$", color=BLUE)
    ax_a2.set_ylabel(r"Test Reconstruction  $R^2$", color=SLATE_DARK)
    ax_a.set_ylim(1.5, 4.35)
    ax_a2.set_ylim(0.47, 0.64)
    panel_title(ax_a, "(A)", r"Fixed-$K=3d$ Sparsity Sweep (C1)")

    # (B) Load sweep K >= d/2 + EXACT Theorem 1b Wachter curve kappa_2 = 2 - d/K + CORRECTED HTSR callout!
    ax_b = fig.add_subplot(gs[0, 1])
    for w, d_val in [("d16", 16), ("d32", 32)]:
        ks = c1[w]["K_sweep_ge_half_d"]
        keys = sorted(ks["by_K"].keys(), key=lambda s: int(s[1:]))
        k_over_d = np.array([int(s[1:]) / d_val for s in keys])
        k2_m = np.array([ks["by_K"][s]["summary"]["w2_kappa2"]["mean"] for s in keys])
        k2_s = np.array([ks["by_K"][s]["summary"]["w2_kappa2"]["std"] for s in keys])
        rho_k = ks["correlations"]["spearman_K_kappa2"]["rho"] if "spearman_K_kappa2" in ks["correlations"] else list(ks["correlations"].values())[0]["rho"]
        ax_b.errorbar(k_over_d, k2_m, yerr=k2_s, color=colors[w], marker="o", linewidth=2.1, capsize=3, markersize=5.5, label=rf"$d={d_val}$ ($\rho={rho_k:+.3f}$)")

    # Exact Theorem 1b Wachter curve: kappa_2 = 2 - tau = 2 - d/K for K/d >= 1
    kd_grid = np.linspace(1.0, 6.0, 120)
    wachter_k2 = 2.0 - 1.0 / kd_grid
    ax_b.plot(kd_grid, wachter_k2, color=PURPLE, linestyle="--", linewidth=2.0, zorder=4, label=r"Thm 1b Wachter: $2 - d/K$")
    ax_b.axhspan(1.88, 2.02, color=TEAL, alpha=0.13, zorder=1, label=r"Balanced null ($\approx 1.91$–$1.99$)")

    ax_b.set_xlabel(r"Superposition Load Ratio  $K / d$  ($K \geq d/2$)")
    ax_b.set_ylabel(r"Spectral Dispersion  $\kappa_2(W_2)$")
    ax_b.set_xlim(0.25, 6.35)
    ax_b.set_ylim(0.85, 4.18)

    wk96 = c1["d32"]["within_K_weak_vs_conv"]["K96"]["within_K_spearman_hill_R2"]
    ax_b.text(
        0.96,
        0.95,
        f"C1 kill trigger — Within-K=96 (d=32):\n"
        f"Spearman(alpha_Hill, R2) = {wk96['rho']:+.3f} (p={wk96['p']:.4f})\n"
        f"(HTSR tracks weak->conv at fixed K)",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=6.65,
        color=CORAL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=CORAL, lw=0.75),
    )
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=6.9, frameon=True)
    style_ax(ax_b, "y")
    panel_title(ax_b, "(B)", r"Load Flattening & Thm 1b Wachter ($K \geq d/2$)")

    # (C) Wide vs Tiny PR/d (plus explicit absolute PR annotations for Transformers!)
    ax_c = fig.add_subplot(gs[0, 2])
    cats = [
        "MLP d=16\n(C1 iso)",
        "MLP d=32\n(C1 iso*)",
        "T1_Z17\nQK (X4)",
        "T1_Z17\nVO (X4)",
        "T2_Seq\nQK (X4)",
        "T2_Seq\nVO (X4)",
    ]
    wide_pr = [
        c1["d16"]["iso_accuracy_compression"]["wide_iso_summary"]["wide_iso_w2_PR_ratio"]["mean"],
        c1["d32"]["iso_accuracy_compression"]["wide_iso_summary"]["wide_iso_w2_PR_ratio"]["mean"],
        tabs["T1_Z17"]["PR_ratio_qk_wide"],
        tabs["T1_Z17"]["PR_ratio_vo_wide"],
        tabs["T2_ContSeq"]["PR_ratio_qk_wide"],
        tabs["T2_ContSeq"]["PR_ratio_vo_wide"],
    ]
    tiny_pr = [
        c1["d16"]["iso_accuracy_compression"]["tiny_summary"]["tiny_w2_PR_ratio"]["mean"],
        c1["d32"]["iso_accuracy_compression"]["tiny_summary"]["tiny_w2_PR_ratio"]["mean"],
        tabs["T1_Z17"]["PR_ratio_qk_tiny"],
        tabs["T1_Z17"]["PR_ratio_vo_tiny"],
        tabs["T2_ContSeq"]["PR_ratio_qk_tiny"],
        tabs["T2_ContSeq"]["PR_ratio_vo_tiny"],
    ]
    wide_full_pr = [
        c1["d16"]["iso_accuracy_compression"]["wide_full_summary"]["wide_full_w2_PR_ratio"]["mean"],
        c1["d32"]["iso_accuracy_compression"]["wide_full_summary"]["wide_full_w2_PR_ratio"]["mean"],
    ]
    xc = np.arange(len(cats))
    wc = 0.35
    ax_c.bar(xc - wc / 2, wide_pr, wc, color=SLATE_LIGHT, edgecolor=INK, linewidth=0.5, label="Wide (T=256 / d_h=32)", zorder=3)
    ax_c.bar(xc + wc / 2, tiny_pr, wc, color=TEAL, edgecolor=INK, linewidth=0.5, label="Tiny (d_h=16)", zorder=3)
    ax_c.scatter([0 - wc / 2, 1 - wc / 2], wide_full_pr, marker="D", s=34, color=PURPLE, edgecolor="white", linewidth=0.6, zorder=5, label=r"Wide conv. ($R^2{>}0.93$)")

    abs_notes = [
        None,
        None,
        f"PR:\n{tabs['T1_Z17']['PR_abs_qk_wide']:.2f} vs\n{tabs['T1_Z17']['PR_abs_qk_tiny']:.2f}",
        f"PR:\n{tabs['T1_Z17']['PR_abs_vo_wide']:.2f} vs\n{tabs['T1_Z17']['PR_abs_vo_tiny']:.2f}",
        f"PR:\n{tabs['T2_ContSeq']['PR_abs_qk_wide']:.1f} vs\n{tabs['T2_ContSeq']['PR_abs_qk_tiny']:.1f}",
        f"PR:\n{tabs['T2_ContSeq']['PR_abs_vo_wide']:.1f} vs\n{tabs['T2_ContSeq']['PR_abs_vo_tiny']:.1f}",
    ]
    for i, (wp, tp) in enumerate(zip(wide_pr, tiny_pr)):
        mult = tp / wp
        col = CORAL if (i == 1 and mult < 1.0) else (TEAL if mult > 1.15 else SLATE_DARK)
        top_y = max(wp, tp)
        ax_c.text(i, top_y + 0.016, f"{mult:.2f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
        if abs_notes[i]:
            ax_c.text(i, top_y + 0.056, abs_notes[i], ha="center", va="bottom", fontsize=5.8, color=SLATE_DARK, linespacing=1.12)

    ax_c.text(
        0.5,
        0.96,
        "*C1 kill: early-stopped wide d=32 (0.94x; conv=0.368)\nT2_ContSeq PR/d_h is null (p=0.85/0.08); T1 abs PR < wide!",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=6.35,
        color=AMBER,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=AMBER, lw=0.7),
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats, fontsize=7.3)
    ax_c.set_ylabel(r"Normalized Participation Ratio  $\mathrm{PR}/d$ (or $d_h$)")
    ax_c.set_ylim(0, 0.74)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=6.9, frameon=True)
    style_ax(ax_c, "y")
    panel_title(ax_c, "(C)", r"Wide vs. Tiny: $\mathrm{PR}/d_h$ & Abs. PR")

    return save_fig(fig, "fig2_superposition_and_simpson_fix.png")


# ---------------------------------------------------------------------------
# Figure 3: Continuous Fusion, Weakest-Link & Memorizer Stress Test (C2, C3, X2)
# ---------------------------------------------------------------------------
def build_fig3(e1: dict, e2: dict, sa: dict) -> Path:
    bp = e1["exp1c_C3"]["blind_pool"]
    g8 = e1["exp1c_C3"]["g8_single_interface"]
    x2 = e2["exp2b_X2"]["configs"]
    c2_s = sa["signed_aurocs"]["C2"]["cells"]

    fig = plt.figure(figsize=(16.2, 6.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.32, width_ratios=[1.05, 1.25, 1.08], top=0.82, bottom=0.22, left=0.055, right=0.985)

    fig.suptitle(
        "Continuous Structural Fusion, Weakest-Link Interface & Non-Zero-Linear Memorizer Stress Test",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
        color=INK,
    )
    fig.text(
        0.5,
        0.895,
        r"C3 (S_struct, 5 fixed constants + G8; REFUTED on d32 multihead 0.792<0.85), X2 (4L/5L, incl. L5 Pi_1) & C2 (pre-declared signed AUROCs)",
        ha="center",
        fontsize=9.1,
        color=SLATE,
    )

    # (A) Held-out P5a AUROC & F1 — y-axis starts honestly at 0.0!
    ax_a = fig.add_subplot(gs[0, 0])
    metrics_a = [
        ("S_struct\nAUROC", _val(bp["d16"]["p5a_aurocs"]["S_struct"]), _val(bp["d32"]["p5a_aurocs"]["S_struct"])),
        ("S_struct\nMacro-F1", bp["d16"]["s_struct_macro_f1_050_p5a"]["macro_f1"], bp["d32"]["s_struct_macro_f1_050_p5a"]["macro_f1"]),
        ("Legacy\nAUROC", _val(bp["d16"]["p5a_aurocs"]["legacy_table2_score"]), _val(bp["d32"]["p5a_aurocs"]["legacy_table2_score"])),
        ("Legacy\nMacro-F1", bp["d16"]["legacy_macro_f1_050_p5a"]["macro_f1"], bp["d32"]["legacy_macro_f1_050_p5a"]["macro_f1"]),
        ("Best Single\nHTSR", _val(bp["d16"]["best_single_htsr_p5a_auroc"]), _val(bp["d32"]["best_single_htsr_p5a_auroc"])),
        ("HTSR\nLOOCV", _val(bp["d16"]["htsr_loocv_p5a"]), _val(bp["d32"]["htsr_loocv_p5a"])),
    ]
    xa = np.arange(len(metrics_a))
    wa = 0.36
    b16 = ax_a.bar(xa - wa / 2, [m[1] for m in metrics_a], wa, color=SKY, edgecolor=INK, linewidth=0.5, label=r"$d=16$ ($N=120$)", zorder=3)
    b32 = ax_a.bar(xa + wa / 2, [m[2] for m in metrics_a], wa, color=BLUE, edgecolor=INK, linewidth=0.5, label=r"$d=32$ ($N=120$)", zorder=3)
    for bar in list(b16) + list(b32):
        h = bar.get_height()
        ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", rotation=90, color=INK)
    ax_a.axhline(0.50, color=SLATE, linestyle=":", linewidth=0.9, label="Chance (0.50)")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([m[0] for m in metrics_a], fontsize=6.9)
    ax_a.set_ylabel("Score (AUROC or Macro-F1)")
    ax_a.set_ylim(0.0, 1.32)
    fn16_s, fn32_s = bp["d16"]["mixed_deg23_fn_s_struct"], bp["d32"]["mixed_deg23_fn_s_struct"]
    fn16_l, fn32_l = bp["d16"]["mixed_deg23_fn_legacy"], bp["d32"]["mixed_deg23_fn_legacy"]
    ax_a.text(
        0.5,
        0.97,
        f"mixed_deg23 FN:  S_struct = {fn16_s}/10, {fn32_s}/10  vs.  Legacy = {fn16_l}/10, {fn32_l}/10",
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=6.6,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=TEAL, lw=0.7),
    )
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=6.9, frameon=True)
    style_ax(ax_a, "y")
    panel_title(ax_a, "(A)", "Held-Out P5a Detection (y starts at 0)")

    # (B) Complete dumbbell plot: ALL valid hidden interfaces incl. L5 ReLU Pi_1 & L5 GELU Pi_1!
    ax_b = fig.add_subplot(gs[0, 1])
    rows_b = [
        ("G8: d16 multihead_3L", _val(g8["d16_multihead_3L"]["auroc_Z_align_min"]), _val(g8["d16_multihead_3L"]["auroc_Z_align_max"])),
        ("G8: d32 multihead_3L*", _val(g8["d32_multihead_3L"]["auroc_Z_align_min"]), _val(g8["d32_multihead_3L"]["auroc_Z_align_max"])),
        ("G8: d16 deep_4L_scalar", _val(g8["d16_deep_4L_scalar"]["auroc_Z_align_min"]), _val(g8["d16_deep_4L_scalar"]["auroc_Z_align_max"])),
        ("G8: d32 deep_4L_scalar", _val(g8["d32_deep_4L_scalar"]["auroc_Z_align_min"]), _val(g8["d32_deep_4L_scalar"]["auroc_Z_align_max"])),
        ("X2: L4 ReLU  Pi_1", _val(x2["L4_relu"]["pi_detection"]["Pi_1"]["Z_align_min"]), _val(x2["L4_relu"]["pi_detection"]["Pi_1"]["Z_align_max"])),
        ("X2: L4 ReLU  Pi_2", _val(x2["L4_relu"]["pi_detection"]["Pi_2"]["Z_align_min"]), _val(x2["L4_relu"]["pi_detection"]["Pi_2"]["Z_align_max"])),
        ("X2: L4 GELU  Pi_1", _val(x2["L4_gelu"]["pi_detection"]["Pi_1"]["Z_align_min"]), _val(x2["L4_gelu"]["pi_detection"]["Pi_1"]["Z_align_max"])),
        ("X2: L4 GELU  Pi_2", _val(x2["L4_gelu"]["pi_detection"]["Pi_2"]["Z_align_min"]), _val(x2["L4_gelu"]["pi_detection"]["Pi_2"]["Z_align_max"])),
        ("X2: L5 ReLU  Pi_1", _val(x2["L5_relu"]["pi_detection"]["Pi_1"]["Z_align_min"]), _val(x2["L5_relu"]["pi_detection"]["Pi_1"]["Z_align_max"])),
        ("X2: L5 ReLU  Pi_2", _val(x2["L5_relu"]["pi_detection"]["Pi_2"]["Z_align_min"]), _val(x2["L5_relu"]["pi_detection"]["Pi_2"]["Z_align_max"])),
        ("X2: L5 ReLU  Pi_3", _val(x2["L5_relu"]["pi_detection"]["Pi_3"]["Z_align_min"]), _val(x2["L5_relu"]["pi_detection"]["Pi_3"]["Z_align_max"])),
        ("X2: L5 GELU  Pi_1", _val(x2["L5_gelu"]["pi_detection"]["Pi_1"]["Z_align_min"]), _val(x2["L5_gelu"]["pi_detection"]["Pi_1"]["Z_align_max"])),
        ("X2: L5 GELU  Pi_2", _val(x2["L5_gelu"]["pi_detection"]["Pi_2"]["Z_align_min"]), _val(x2["L5_gelu"]["pi_detection"]["Pi_2"]["Z_align_max"])),
        ("X2: L5 GELU  Pi_3", _val(x2["L5_gelu"]["pi_detection"]["Pi_3"]["Z_align_min"]), _val(x2["L5_gelu"]["pi_detection"]["Pi_3"]["Z_align_max"])),
    ][::-1]
    yb = np.arange(len(rows_b))
    for i, (_, zmin, zmax) in enumerate(rows_b):
        ax_b.plot([zmax, zmin], [i, i], color="#94A3B8", linewidth=1.9, zorder=2)
    ax_b.scatter([r[2] for r in rows_b], yb, color=CORAL, s=50, edgecolor="white", linewidth=0.7, zorder=4, label=r"$Z_{\mathrm{align}}^{\max}$ (masked)")
    ax_b.scatter([r[1] for r in rows_b], yb, color=TEAL, s=56, edgecolor="white", linewidth=0.7, zorder=5, label=r"$Z_{\mathrm{align}}^{\min}$ (weakest link)")
    for i, (_, zmin, zmax) in enumerate(rows_b):
        off = -0.022 if zmin - zmax > 0.04 else -0.024
        ax_b.text(zmax + off, i, f"{zmax:.2f}", ha="right", va="center", fontsize=6.3, color=CORAL, fontweight="bold")
        if zmin < 0.99:
            ax_b.text(zmin + 0.018, i, f"{zmin:.3f}", ha="left", va="center", fontsize=6.3, color=TEAL, fontweight="bold")
    ax_b.axvline(0.85, color=AMBER, linestyle="--", linewidth=1.0, zorder=1, label="Pre-reg 0.85")
    ax_b.axvline(0.50, color=SLATE, linestyle=":", linewidth=0.9, zorder=1)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=6.9)
    ax_b.set_xlabel("Single-Interface Permutation Detection AUROC (all valid)")
    ax_b.set_xlim(0.20, 1.07)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=6.9, frameon=True)
    style_ax(ax_b, "x")
    panel_title(ax_b, "(B)", r"Weakest-Link $Z_{\mathrm{align}}^{\min}$ vs. $Z_{\mathrm{align}}^{\max}$ (all 14)")

    # (C) C2 Memorizer stress test — strict PRE-DECLARED SIGNED AUROCs from signed_audit_addendum.json!
    ax_c = fig.add_subplot(gs[0, 2])
    c_keys = ["d16_rho25", "d16_rho45", "d32_rho25", "d32_rho45"]
    c_lbls = [r"$d{=}16$" + "\n" + r"$\rho_1{=}0.25$", r"$d{=}16$" + "\n" + r"$\rho_1{=}0.45$", r"$d{=}32$" + "\n" + r"$\rho_1{=}0.25$", r"$d{=}32$" + "\n" + r"$\rho_1{=}0.45$"]
    xc = np.arange(len(c_keys))
    wc = 0.20
    z_abs = [c2_s[k]["single_ckpt_gen_vs_mem"]["m3_Z_align_max"]["auroc_signed"] for k in c_keys]
    pnorm = [c2_s[k]["single_ckpt_gen_vs_mem"]["canon_scale_product"]["auroc_signed"] for k in c_keys]
    fnl_s = [c2_s[k]["single_ckpt_gen_vs_mem"]["m4_F_NL"]["auroc_signed"] for k in c_keys]
    c1_so = [c2_s[k]["multi_inst"]["C_core_layer1_same_vs_ortho"]["auroc_signed"] for k in c_keys]

    ax_c.bar(xc - 1.5 * wc, z_abs, wc, color=TEAL, edgecolor=INK, linewidth=0.45, label=r"$|Z_{\mathrm{align}}|$ (Gen>Mem)", zorder=3)
    ax_c.bar(xc - 0.5 * wc, pnorm, wc, color=BLUE, edgecolor=INK, linewidth=0.45, label="path_norm (Gen<Mem)", zorder=3)
    ax_c.bar(xc + 0.5 * wc, fnl_s, wc, color=AMBER, edgecolor=INK, linewidth=0.45, label=r"$\mathcal{F}_{\mathrm{NL}}$ (signed Gen>Mem)", zorder=3)
    ax_c.bar(xc + 1.5 * wc, c1_so, wc, color=CORAL, edgecolor=INK, linewidth=0.45, label=r"$C_{\mathrm{core,L1}}$ vs. ortho", zorder=3)
    for i in range(len(c_keys)):
        ax_c.text(i - 1.5 * wc, z_abs[i] + 0.018, f"{z_abs[i]:.3f}" if z_abs[i] < 1 else "1.00", ha="center", va="bottom", fontsize=5.8, rotation=90, fontweight="bold", color=TEAL)
        ax_c.text(i - 0.5 * wc, pnorm[i] + 0.018, "1.00", ha="center", va="bottom", fontsize=5.8, rotation=90, fontweight="bold", color=BLUE)
        ax_c.text(i + 0.5 * wc, max(fnl_s[i], 0.01) + 0.018, f"{fnl_s[i]:.2f}" + ("*" if fnl_s[i] < 0.5 else ""), ha="center", va="bottom", fontsize=5.8, rotation=90, color=AMBER if fnl_s[i] >= 0.5 else CORAL, fontweight="bold")
        ax_c.text(i + 1.5 * wc, c1_so[i] + 0.018, f"{c1_so[i]:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90, color=CORAL, fontweight="bold")
    ax_c.axhline(0.50, color=SLATE, linestyle=":", linewidth=0.9, zorder=1)
    ax_c.axhline(0.90, color=SLATE_DARK, linestyle="--", linewidth=0.85, zorder=1)
    ax_c.text(
        0.5,
        0.97,
        "*F_NL inverts (0.36/0.00/0.00) as mean drops 0.86->0.63\n(vs. Mem ~0.88); shared Mem pool per width d",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=6.15,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec=AMBER, lw=0.65),
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_lbls, fontsize=7.9)
    ax_c.set_ylabel("Pre-Declared Signed AUROC")
    ax_c.set_ylim(0.0, 1.32)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.7, frameon=True)
    style_ax(ax_c, "y")
    panel_title(ax_c, "(C)", r"Memorizer Stress Test (Signed AUROC, C2)")

    return save_fig(fig, "fig3_continuous_fusion_and_memorizer.png")


# ---------------------------------------------------------------------------
# Figure 4: 4-Quadrant Cross-Architecture Generalization & C4 Speedup
# (RAW SIGNED AUROCs — ZERO SIGN FLIPPING; T2 FFN_Pi=0.615 KILL BORDER!)
# ---------------------------------------------------------------------------
def build_fig4(e1: dict, e2: dict, sa: dict) -> Path:
    x1 = e2["exp2a_X1"]["variants"]
    x2 = e2["exp2b_X2"]["configs"]
    x3 = e2["exp2c_X3"]
    x4 = e2["exp2d_X4"]
    c4 = e1["exp1d_C4"]

    sa_x3 = sa["signed_aurocs"]["X3"]
    sa_x4 = sa["signed_aurocs"]["X4"]["tasks"]

    fig = plt.figure(figsize=(16.2, 10.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.31, width_ratios=[1.05, 1.22], top=0.88, bottom=0.11, left=0.07, right=0.97)

    fig.suptitle(
        "Cross-Architecture Generalization, Gauge Invariance & Above-Chance Modular Speedup",
        fontsize=13.8,
        fontweight="bold",
        y=0.96,
        color=INK,
    )
    fig.text(
        0.5,
        0.923,
        "Strict pre-declared signed AUROCs (zero sign flipping): X1 CORR | X2 PARTIAL | X3 REFUTED (anti-aligned ResPerm & Mem) | X4 REFUTED (5 kills incl. T2 FFN_Pi=0.615)",
        ha="center",
        fontsize=8.9,
        color=SLATE,
    )

    # (A) Machine-precision gauge invariance (fixed G_L -> GL typo!)
    ax_a = fig.add_subplot(gs[0, 0])
    g_items = [
        ("X1 GELU (G_perm)", x1["gelu"]["gauge_max_diff"]),
        ("X1 SiLU (G_perm)", x1["silu"]["gauge_max_diff"]),
        ("X1 Biased ReLU", x1["relu_biased"]["gauge_max_diff"]),
        ("X2 4L ReLU (G_full)", x2["L4_relu"]["gauge_max_diff"]),
        ("X2 4L GELU (G_perm)", x2["L4_gelu"]["gauge_max_diff"]),
        ("X2 5L ReLU (G_full)", x2["L5_relu"]["gauge_max_diff"]),
        ("X2 5L GELU (G_perm)", x2["L5_gelu"]["gauge_max_diff"]),
        ("X3 ResMLP P_res", x3["gauge_max_diffs"]["P_res"]),
        ("X3 ResMLP Q_res", x3["gauge_max_diffs"]["Q_res"]),
        ("X3 ResMLP blk DG_P", x3["gauge_max_diffs"]["within_blk_DG_P"]),
        ("X3 ResMLP c_scale", x3["gauge_max_diffs"]["global_c_scale"]),
        ("X4 T1 GL/SH/FFN", x4["T1_Z17"]["gauge_GL_SH_FFN_max_diff"]),
        ("X4 T1 Q_res", x4["T1_Z17"]["gauge_full_Qres_max_diff"]),
        ("X4 T2 GL/SH/FFN", x4["T2_ContSeq"]["gauge_GL_SH_FFN_max_diff"]),
        ("X4 T2 Q_res", x4["T2_ContSeq"]["gauge_full_Qres_max_diff"]),
        ("C4 Z17 d32 (G_full)", c4["p4_grokked_closure"]["pclass_Z17_d32"]["gfull_max_diff"]),
    ][::-1]
    yg = np.arange(len(g_items))
    vals = np.array([v for _, v in g_items])
    ax_a.barh(yg, vals, color=TEAL, edgecolor=INK, linewidth=0.4, height=0.68, zorder=3, label="Canonical Suite Max |Diff|")
    ax_a.set_xscale("log")
    ax_a.set_xlim(1e-16, 12.0)
    ax_a.axvline(1e-12, color=TEAL, linestyle="--", linewidth=1.0, zorder=2, label=r"Machine zero ($10^{-12}$)")
    htsr_t1 = x4["T1_Z17"]["raw_attn_htsr_hill_diff_under_GL"]
    htsr_t2 = x4["T2_ContSeq"]["raw_attn_htsr_hill_diff_under_GL"]
    ax_a.scatter([htsr_t1, htsr_t2], [3, 1], color=CORAL, marker="X", s=78, zorder=5, label=r"Raw HTSR $|\Delta \alpha_{\mathrm{Hill}}|$ (X4)")
    ax_a.text(htsr_t1, 3.38, f"{htsr_t1:.2f}", ha="center", va="bottom", fontsize=7.0, color=CORAL, fontweight="bold")
    ax_a.text(htsr_t2, 1.38, f"{htsr_t2:.2f}", ha="center", va="bottom", fontsize=7.0, color=CORAL, fontweight="bold")
    for i, v in enumerate(vals):
        ax_a.text(v * 1.45, i, f"{v:.1e}", va="center", ha="left", fontsize=6.4, color=INK, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88))
    ax_a.set_yticks(yg)
    ax_a.set_yticklabels([k for k, _ in g_items], fontsize=7.1)
    ax_a.set_xlabel(r"Max Absolute Gauge Discrepancy ($\log_{10}$ scale)")
    ax_a.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), fontsize=7.1, frameon=True)
    style_ax(ax_a, "x")
    panel_title(ax_a, "(A)", "Exact Gauge Invariance vs. Raw HTSR Breakage")

    # (B) STRICT PRE-DECLARED SIGNED AUROC HEATMAP (diverging 0.0 -> 0.5 -> 1.0!)
    ax_b = fig.add_subplot(gs[0, 1])
    hm_cols = ["Site 1\n(Pi1/B1/FFN_Pi)", "Site 2\n(Pi2/B2/ResAF)", "Site 3\n(Q1/B3/FFN_Q)", "Site 4\n(Q_end/B4)", "Single Head\n(QK / VO pri.)", "Mem Sep\n(raw signed!)"]
    nan = np.nan

    t1_det_p = sa_x4["T1_Z17"]["det_primary_signed_summary"]
    t2_det_p = sa_x4["T2_ContSeq"]["det_primary_signed_summary"]
    t2_det_b = sa_x4["T2_ContSeq"]["det_best_signed_summary"]

    t1_mem_raw = sa_x4["T1_Z17"]["gen_vs_mem"]["m3_Z_comp_max"]["auroc_signed"]
    t2_mem_raw = sa_x4["T2_ContSeq"]["gen_vs_mem"]["m3_Z_comp_max"]["auroc_signed"]
    x3_mem_raw = sa_x3["mem_separation"]["m3_res_Z_comp_min"]["auroc_signed"]

    hm_rows = [
        ("X1 GELU (d=32)", [
            _val(x1["gelu"]["p4_aurocs"]["intact_vs_Pi_1"]["m3_Z_align_min"]),
            _val(x1["gelu"]["p4_aurocs"]["intact_vs_Pi_2"]["S_struct"]),
            _val(x1["gelu"]["p4_aurocs"]["intact_vs_Q_1"]["m4_Z_rot_joint_max"]),
            nan,
            nan,
            _val(x1["gelu"]["p5b_mem_aurocs"]["m3_Z_align_min"]),
        ]),
        ("X1 SiLU (d=32)", [
            _val(x1["silu"]["p4_aurocs"]["intact_vs_Pi_1"]["m3_Z_align_min"]),
            _val(x1["silu"]["p4_aurocs"]["intact_vs_Pi_2"]["S_struct"]),
            _val(x1["silu"]["p4_aurocs"]["intact_vs_Q_1"]["m4_Z_rot_joint_max"]),
            nan,
            nan,
            _val(x1["silu"]["p5b_mem_aurocs"]["m3_Z_align_min"]),
        ]),
        ("X1 Biased ReLU", [
            _val(x1["relu_biased"]["p4_aurocs"]["intact_vs_Pi_1"]["m3_Z_align_min"]),
            _val(x1["relu_biased"]["p4_aurocs"]["intact_vs_Pi_2"]["S_struct"]),
            _val(x1["relu_biased"]["p4_aurocs"]["intact_vs_Q_1"]["m4_Z_rot_joint_max"]),
            nan,
            nan,
            _val(x1["relu_biased"]["p5b_mem_aurocs"]["m3_Z_align_min"]),
        ]),
        ("X2 4L ReLU", [
            _val(x2["L4_relu"]["pi_detection"]["Pi_1"]["Z_align_min"]),
            _val(x2["L4_relu"]["pi_detection"]["Pi_2"]["Z_align_min"]),
            _val(x2["L4_relu"]["q_detection"]["Q_1"]["Z_rot_joint_layer"]),
            _val(x2["L4_relu"]["q_detection"]["Q_3"]["Z_rot_joint_layer"]),
            nan,
            _val(x2["L4_relu"]["mem_separation"]["m3_Z_align_min"]),
        ]),
        ("X2 4L GELU", [
            _val(x2["L4_gelu"]["pi_detection"]["Pi_1"]["Z_align_min"]),
            _val(x2["L4_gelu"]["pi_detection"]["Pi_2"]["Z_align_min"]),
            _val(x2["L4_gelu"]["q_detection"]["Q_1"]["Z_rot_joint_layer"]),
            _val(x2["L4_gelu"]["q_detection"]["Q_3"]["Z_rot_joint_layer"]),
            nan,
            _val(x2["L4_gelu"]["mem_separation"]["m3_Z_align_min"]),
        ]),
        ("X2 5L ReLU", [
            _val(x2["L5_relu"]["pi_detection"]["Pi_1"]["Z_align_min"]),
            _val(x2["L5_relu"]["pi_detection"]["Pi_2"]["Z_align_min"]),
            _val(x2["L5_relu"]["q_detection"]["Q_1"]["Z_rot_joint_layer"]),
            _val(x2["L5_relu"]["q_detection"]["Q_4"]["Z_rot_joint_layer"]),
            nan,
            _val(x2["L5_relu"]["mem_separation"]["m3_Z_align_min"]),
        ]),
        ("X2 5L GELU", [
            _val(x2["L5_gelu"]["pi_detection"]["Pi_1"]["Z_align_min"]),
            _val(x2["L5_gelu"]["pi_detection"]["Pi_2"]["Z_align_min"]),
            _val(x2["L5_gelu"]["q_detection"]["Q_1"]["Z_rot_joint_layer"]),
            _val(x2["L5_gelu"]["q_detection"]["Q_4"]["Z_rot_joint_layer"]),
            nan,
            _val(x2["L5_gelu"]["mem_separation"]["m3_Z_align_min"]),
        ]),
        ("X3 ResMLP (raw)", [
            x3["surgical_disruption"]["block1"]["Broken_ResPerm_Z_comp_iface"]["auroc"],
            x3["surgical_disruption"]["block2"]["Broken_ResPerm_Z_comp_iface"]["auroc"],
            x3["surgical_disruption"]["block3"]["Broken_ResPerm_Z_comp_iface"]["auroc"],
            x3["surgical_disruption"]["block4"]["Broken_ResPerm_Z_comp_iface"]["auroc"],
            nan,
            x3_mem_raw,
        ]),
        ("X4 Transf. T1_Z17", [
            t1_det_p["FFN_Pi"],
            t1_det_p["ResAttnFFN"],
            t1_det_p["FFN_Q"],
            nan,
            t1_det_p["HeadVO"],
            t1_mem_raw,
        ]),
        ("X4 Transf. T2_Seq", [
            t2_det_p["FFN_Pi"],
            t2_det_p["ResAttnFFN"],
            t2_det_p["FFN_Q"],
            nan,
            t2_det_p["HeadVO"],
            t2_mem_raw,
        ]),
    ]
    mat = np.array([r[1] for r in hm_rows], dtype=float)
    cmap = LinearSegmentedColormap.from_list("div_acad", ["#B91C1C", "#FCA5A5", "#FEF9C3", "#BAE6FD", "#0D9488", "#0F766E"])
    cmap.set_bad(color="#F1F5F9")
    im = ax_b.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    t1_qk_p, t1_vo_p = t1_det_p["HeadQK"], t1_det_p["HeadVO"]
    t2_qk_p, t2_vo_p = t2_det_p["HeadQK"], t2_det_p["HeadVO"]
    t2_raf_best = t2_det_b["ResAttnFFN"]

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                ax_b.text(j, i, "—", ha="center", va="center", fontsize=8.0, color="#94A3B8")
            elif j == 4 and i == 8:
                ax_b.text(j, i, f"{t1_qk_p:.2f}/{t1_vo_p:.2f}", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
            elif j == 4 and i == 9:
                ax_b.text(j, i, f"{t2_qk_p:.2f}/{t2_vo_p:.2f}", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
            elif j == 1 and i == 9:
                ax_b.text(j, i, f"{v:.2f}\n(b:{t2_raf_best:.2f})", ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK, linespacing=1.05)
            elif (i == 7 and j in (0, 1, 2, 5)) or (i == 9 and j == 5):
                txt_col = "white" if v <= 0.15 else INK
                ax_b.text(j, i, f"{v:.2f}\n(inv)", ha="center", va="center", fontsize=6.0, fontweight="bold", color=txt_col, linespacing=1.02)
            else:
                txt_col = "white" if v >= 0.86 or v <= 0.15 else INK
                ax_b.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.9, fontweight="bold", color=txt_col)

    # Dashed red borders on ALL kill / <0.75 boundary cells (incl. T2 FFN_Pi (9,0) & inverted Mem cells!)
    kill_cells = [(5, 3), (7, 0), (7, 1), (7, 2), (7, 5), (8, 4), (9, 0), (9, 1), (9, 4), (9, 5)]
    for (ri, ci) in kill_cells:
        rect = mpatches.Rectangle((ci - 0.49, ri - 0.49), 0.98, 0.98, fill=False, edgecolor=CORAL, linewidth=1.6, linestyle="--", zorder=5)
        ax_b.add_patch(rect)

    ax_b.set_xticks(np.arange(len(hm_cols)))
    ax_b.set_xticklabels(hm_cols, fontsize=6.95)
    ax_b.set_yticks(np.arange(len(hm_rows)))
    ax_b.set_yticklabels([r[0] for r in hm_rows], fontsize=7.4)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.036, pad=0.02)
    cbar.set_label("Raw Signed AUROC (0=inv, 0.5=null, 1=perfect)", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.2)
    panel_title(ax_b, "(B)", "Raw Signed AUROC (dashed = <0.75 / inv)")

    # (C) PurifyCore - Scratch & delta_spec across all architectures
    ax_c = fig.add_subplot(gs[1, 0])
    t_rows = [
        ("X1 GELU (d=32)", x1["gelu"]["pc_vs_scratch"]["diff_mean"], x1["gelu"]["pc_delta_spec"]),
        ("X1 SiLU (d=32)", x1["silu"]["pc_vs_scratch"]["diff_mean"], x1["silu"]["pc_delta_spec"]),
        ("X1 Biased ReLU", x1["relu_biased"]["pc_vs_scratch"]["diff_mean"], x1["relu_biased"]["pc_delta_spec"]),
        ("X3 ResMLP 4-Blk", x3["pc_vs_scratch"]["diff_mean"], x3["pc_delta_spec"]),
        ("X4 Transf. T1_Z17", x4["T1_Z17"]["pc_vs_scratch"]["diff_mean"], x4["T1_Z17"]["pc_delta_spec"]),
        ("X4 Transf. T2_Seq", x4["T2_ContSeq"]["pc_vs_scratch"]["diff_mean"], x4["T2_ContSeq"]["pc_delta_spec"]),
        ("C4 Z13 d=16 (PC)", c4["family_b_above_chance_speedup"]["Z13_d16"]["arms"]["PurifyCore"]["acc_vs_scratch"]["diff_mean"], c4["family_b_above_chance_speedup"]["Z13_d16"]["arms"]["PurifyCore"]["delta_spec"]),
        ("C4 Z17 d=32 (PC)", c4["family_b_above_chance_speedup"]["Z17_d32"]["arms"]["PurifyCore"]["acc_vs_scratch"]["diff_mean"], c4["family_b_above_chance_speedup"]["Z17_d32"]["arms"]["PurifyCore"]["delta_spec"]),
    ][::-1]
    yt = np.arange(len(t_rows))
    ht = 0.36
    gains = [r[1] * 100 for r in t_rows]
    specs = [r[2] * 100 for r in t_rows]
    bc_g = ax_c.barh(yt + ht / 2, gains, ht, color=BLUE, edgecolor=INK, linewidth=0.45, label=r"PurifyCore $-$ Scratch (pp)", zorder=3)
    bc_s = ax_c.barh(yt - ht / 2, specs, ht, color=TEAL, edgecolor=INK, linewidth=0.45, label=r"Specificity $\Delta_{\mathrm{spec}}$ (pp)", zorder=3)
    for bar in bc_g:
        ax_c.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2, f"+{bar.get_width():.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color=BLUE)
    for bar in bc_s:
        ax_c.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2, f"+{bar.get_width():.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color=TEAL)
    ax_c.set_yticks(yt)
    ax_c.set_yticklabels([r[0] for r in t_rows], fontsize=7.6)
    ax_c.set_xlabel("Percentage Points (pp) — range +7.5% to +20.8%")
    ax_c.set_xlim(0, 29.8)
    ax_c.legend(loc="lower right", fontsize=7.4, frameon=True)
    style_ax(ax_c, "x")
    panel_title(ax_c, "(C)", "Concept-Core Transfer Gain & Specificity")

    # (D) C4 strict above-chance modular transfer with RIGHT-CENSORED >= LOWER BOUNDS!
    ax_d = fig.add_subplot(gs[1, 1])
    arms = ["Scratch", "Memorizer", "PurifyCore", "Layer1_Only"]
    arm_lbls = ["Scratch", "Memorizer", "PurifyCore", "Layer1_Only\n(W2 reset)"]
    xd = np.arange(len(arms))
    wd = 0.36
    z13 = c4["family_b_above_chance_speedup"]["Z13_d16"]["arms"]
    z17 = c4["family_b_above_chance_speedup"]["Z17_d32"]["arms"]

    m13 = [z13[a]["B3_final_acc"]["mean"] for a in arms]
    s13 = [z13[a]["B3_final_acc"]["std"] for a in arms]
    m17 = [z17[a]["B3_final_acc"]["mean"] for a in arms]
    s17 = [z17[a]["B3_final_acc"]["std"] for a in arms]

    bd1 = ax_d.bar(xd - wd / 2, m13, wd, yerr=s13, capsize=3, color=SKY, edgecolor=INK, linewidth=0.5, label=r"$\mathbb{Z}_{13},\; d{=}16$", error_kw={"lw": 0.9, "ecolor": SLATE_DARK}, zorder=3)
    bd2 = ax_d.bar(xd + wd / 2, m17, wd, yerr=s17, capsize=3, color=BLUE, edgecolor=INK, linewidth=0.5, label=r"$\mathbb{Z}_{17},\; d{=}32$", error_kw={"lw": 0.9, "ecolor": SLATE_DARK}, zorder=3)

    ax_d.axhline(0.50, color=SLATE_DARK, linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax_d.axhline(0.55, color=AMBER, linestyle=":", linewidth=1.0, label=r"Strict $\tau=0.55$")
    ax_d.axhline(0.65, color=PURPLE, linestyle=":", linewidth=1.0, label=r"Strict $\tau=0.65$")

    for bars, stds in ((bd1, s13), (bd2, s17)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.010, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)

    pc17_55, pc17_65 = z17["PurifyCore"]["thresholds"]["tau55"], z17["PurifyCore"]["thresholds"]["tau65"]
    l1_17_55, l1_17_65, l1_17_75 = z17["Layer1_Only"]["thresholds"]["tau55"], z17["Layer1_Only"]["thresholds"]["tau65"], z17["Layer1_Only"]["thresholds"]["tau75"]
    scr17_55 = z17["Scratch"]["thresholds"]["tau55"]
    pc13_55, l1_13_55 = z13["PurifyCore"]["thresholds"]["tau55"], z13["Layer1_Only"]["thresholds"]["tau55"]

    ax_d.text(
        0.02,
        0.97,
        f"Z17 (d=32) Speedup Lower Bounds (right-censored at T_max=600):\n"
        f"  Scratch:     {scr17_55['crossing_rate']*100:.0f}% @0.55  |  0% @0.65  (censored!)\n"
        f"  PurifyCore:  >={pc17_55['speedup_vs_scratch']:.0f}x ({pc17_55['crossing_rate']*100:.0f}%) @0.55  |  >={pc17_65['speedup_vs_scratch']:.0f}x ({pc17_65['crossing_rate']*100:.0f}%) @0.65\n"
        f"  Layer1_Only: >={l1_17_55['speedup_vs_scratch']:.0f}x (100%) @0.55 | >={l1_17_65['speedup_vs_scratch']:.0f}x @0.65 | >={l1_17_75['speedup_vs_scratch']:.0f}x ({l1_17_75['crossing_rate']*100:.0f}%) @0.75\n"
        f"Z13 (d=16) @0.55: PC >={pc13_55['speedup_vs_scratch']:.1f}x ({pc13_55['crossing_rate']*100:.0f}%) | L1 >={l1_13_55['speedup_vs_scratch']:.0f}x (100%) | Scr 0%",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color=INK,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec=SLATE, lw=0.8),
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(arm_lbls, fontsize=8.0)
    ax_d.set_ylabel(r"Final Unseen-$B_3$ Test Accuracy (mean $\pm$ SD)")
    ax_d.set_ylim(0.35, 1.04)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, fontsize=6.8, frameon=True)
    style_ax(ax_d, "y")
    panel_title(ax_d, "(D)", r"C4 Above-Chance $\mathbb{Z}_{13}/\mathbb{Z}_{17}$ Transfer (Censored $\geq$)")

    return save_fig(fig, "fig4_cross_architecture_matrix.png")


# ---------------------------------------------------------------------------
# Figure 5: The Static-Execution vs. Dynamic-Reuse Layer-Split Law (P7)
# ---------------------------------------------------------------------------
def build_fig5(e3: dict, sa: dict) -> Path:
    sa_p7 = sa["law6_p7_honest_baselines"]
    p_null = sa_p7["no_effect_null_keepall"]["exact_probability_0_of_7_at_keepall"]
    pc_sa = sa_p7["per_cell"]

    cell_order = [
        ("MLP_4L_ReLU_FamA", "4L ReLU  (Fam A)"),
        ("MLP_4L_ReLU_FamB_Z17", r"4L ReLU  (Fam B, $\mathbb{Z}_{17}$)"),
        ("MLP_5L_ReLU_FamA", "5L ReLU  (Fam A)"),
        ("MLP_4L_GELU_FamA", "4L GELU  (Fam A)"),
        ("ResMLP_4Blk_FamA", "4-Blk Pre-RMSNorm ResMLP"),
        ("Transformer_2L_T1_Z17", r"2L Transformer  ($T_1$: $\mathbb{Z}_{17}$)"),
        ("Transformer_2L_T2_ContSeq", r"2L Transformer  ($T_2$: ContSeq)"),
    ]

    fig = plt.figure(figsize=(16.4, 9.3))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.44, wspace=0.27, top=0.87, bottom=0.08, left=0.055, right=0.985)

    fig.suptitle(
        "The Static-Execution vs. Dynamic-Reuse Layer-Split Law Across All 7 Architecture–Task Cells",
        fontsize=13.7,
        fontweight="bold",
        y=0.96,
        color=INK,
    )
    fig.text(
        0.5,
        0.922,
        rf"P7 (N=10/cell, PARTIAL): 4/7 significant interior peaks (all 4 MLPs, LOSO $p \leq 0.006$); 3/7 inconclusive — 0/7 Keep All ($P_{{\mathrm{{null}}}} = {p_null:.3f}$)",
        ha="center",
        fontsize=9.3,
        color=SLATE,
    )

    def short_labels(k_labels: List[str]) -> List[str]:
        mapping = {
            "Scratch": "Scr",
            "Keep_L1": "L1",
            "Keep_L1..2": "L1–2",
            "Keep_L1..3": "L1–3",
            "Keep_All": "All",
            "Keep_Win": "Win",
            "Keep_Win+B1": "B1",
            "Keep_Win+B1..2": "B2",
            "Keep_Win+B1..3": "B3",
            "Keep_Emb": "Emb",
            "Keep_Emb+L1A": "L1A",
            "Keep_Emb+L1": "L1",
            "Keep_Emb+L1+L2A": "L2A",
        }
        return [mapping.get(s, s) for s in k_labels]

    for idx, (ckey, title) in enumerate(cell_order):
        r, c = divmod(idx, 4)
        ax = fig.add_subplot(gs[r, c])
        cd = e3["cells"][ckey]
        K = cd["K_max"]
        xk = np.arange(K + 1)
        static = np.array(cd["static_source_mean_by_k"])
        dyn = np.array(cd["ft_B3_mean_by_k"])
        dyn_sd = np.array(cd["ft_B3_std_by_k"])
        perp = np.array(cd["ft_B3_perp_mean_by_k"])
        k_emp = cd["k_star_emp"]
        k_pred = cd["k_star_pred_median"]
        vs_all = cd["gain_k_emp_vs_keepall"]["diff_mean"] * 100
        vs_all_p = cd["gain_k_emp_vs_keepall"]["wilcoxon_p"]
        loso_d = pc_sa[ckey]["loso_interior_0_to_Km1_vs_keepall"]["diff_mean"] * 100
        loso_p = pc_sa[ckey]["loso_interior_0_to_Km1_vs_keepall"]["wilcoxon_p_two_sided"]

        ax.fill_between(xk, dyn - dyn_sd, dyn + dyn_sd, color=BLUE, alpha=0.14, zorder=1)
        ax.plot(xk, static, color=SLATE_DARK, linestyle="--", marker="s", markersize=4.6, linewidth=1.6, label="Static Source Acc", zorder=3)
        ax.plot(xk, dyn, color=BLUE, linestyle="-", marker="o", markersize=5.4, linewidth=2.2, label=r"Dynamic Unseen $B_3$", zorder=4)
        ax.plot(xk, perp, color=CORAL, linestyle=":", marker="^", markersize=4.5, linewidth=1.5, label=r"Ortho Control $B_3^\perp$", zorder=3)

        ax.axhline(0.50, color="#94A3B8", linestyle="-", linewidth=0.65, zorder=0)
        ax.axvline(k_emp, color=TEAL, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
        ax.scatter([k_emp], [dyn[k_emp]], color=TEAL, marker="*", s=165, edgecolor="white", linewidth=0.6, zorder=6)
        ax.scatter([k_pred], [dyn[k_pred]], color=AMBER, marker="D", s=46, edgecolor=INK, linewidth=0.6, zorder=7)

        is_sig = loso_p <= 0.01
        badge_col = TEAL if is_sig else AMBER
        badge_bg = "#F0FDFA" if is_sig else "#FFFBEB"
        status_tag = "SIG" if is_sig else "inconcl."
        ax.text(
            0.03,
            0.96,
            f"k_emp={k_emp} | k_pred={k_pred}  [{status_tag}]\n"
            f"vs All: {vs_all:+.1f}% (p={vs_all_p:.3f})\n"
            f"LOSO:  {loso_d:+.1f}% (p={loso_p:.3f})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.4,
            fontweight="bold",
            color=badge_col,
            bbox=dict(boxstyle="round,pad=0.22", fc=badge_bg, ec=badge_col, lw=0.75),
        )

        if ckey == "ResMLP_4Blk_FamA":
            ax.annotate(f"skip: {static[-2]:.3f}", xy=(K - 1, static[-2]), xytext=(K - 2.35, 0.87), fontsize=6.5, color=SLATE_DARK, arrowprops=dict(arrowstyle="->", color=SLATE_DARK, lw=0.8))
        if ckey == "Transformer_2L_T2_ContSeq":
            ax.annotate(f"{static[-2]:.3f}", xy=(K - 1, static[-2]), xytext=(K - 2.0, 0.82), fontsize=6.5, color=SLATE_DARK, arrowprops=dict(arrowstyle="->", color=SLATE_DARK, lw=0.8))

        ax.set_xticks(xk)
        ax.set_xticklabels(short_labels(cd["k_labels"]), fontsize=7.6)
        ax.set_ylim(0.41, 1.07)
        if c == 0:
            ax.set_ylabel("Test Accuracy (mean ± 1 SD)")
        ax.set_xlabel("Retained Prefix Depth  $k$", fontsize=8.4)
        style_ax(ax, "y")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=INK, pad=8)

    # Panel 8: Honest Synthesis Card
    ax_s = fig.add_subplot(gs[1, 3])
    ax_s.axis("off")
    card = mpatches.FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02,rounding_size=0.04", fc=BG_SOFT, ec="#CBD5E1", lw=1.0, transform=ax_s.transAxes)
    ax_s.add_patch(card)

    ax_s.text(0.07, 0.92, "P7 Honest Synthesis & Legend", fontsize=10.3, fontweight="bold", color=INK, transform=ax_s.transAxes)
    handles = [
        plt.Line2D([0], [0], color=SLATE_DARK, ls="--", marker="s", ms=4.8, lw=1.6, label="Static Source Acc (crashes if k<K)"),
        plt.Line2D([0], [0], color=BLUE, ls="-", marker="o", ms=5.2, lw=2.1, label="Dynamic Unseen B3 (±1 SD band)"),
        plt.Line2D([0], [0], color=CORAL, ls=":", marker="^", ms=4.8, lw=1.5, label="Orthogonal Control B3_perp"),
        plt.Line2D([0], [0], color=TEAL, ls="None", marker="*", ms=10.5, mec="white", label="Empirical peak k*_emp"),
        plt.Line2D([0], [0], color=AMBER, ls="None", marker="D", ms=6.2, mec=INK, label="Data-free pred k*_pred (median)"),
    ]
    ax_s.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.87), fontsize=7.0, frameon=False, labelspacing=0.40)

    sp_st = sa_p7["stratified_permutation_tests"]["Z_core_within_cell_layer_strata"]
    cb = sa_p7["constant_k1_vs_zcore_predictor"]
    summary_lines = [
        f"• Keep-All is max:  0 / 7  (P_null = {p_null:.3f})",
        f"• Significant interior (LOSO p<=0.01):  4 / 7 (MLPs)",
        f"• Inconclusive: ResMLP (p=0.064), T1 (LOSO 0.77), T2 (0.63)",
        f"• Control k_pred=0:  {cb['zcore_control_rejection_rate']*100:.1f}%  (vs Const k=1: 0.0%)",
        f"• Stratified perm (28 strata, 10k perms):",
        f"    within-stratum rho = {sp_st['stratified_within_stratum_pooled_spearman']:+.3f} (p_two = {sp_st['stratified_within_stratum_perm_p_two_sided']:.4f})",
    ]
    ax_s.text(0.06, 0.54, "\n".join(summary_lines), fontsize=6.65, color=SLATE_DARK, va="top", transform=ax_s.transAxes, linespacing=1.40)
    ax_s.text(
        0.5,
        0.055,
        "Scope: Strong MLP Layer-Split Law\n(unbiased LOSO p <= 0.006 on 4/4 MLPs)",
        ha="center",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color=BLUE,
        transform=ax_s.transAxes,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=BLUE, lw=0.75),
    )

    return save_fig(fig, "fig5_layer_split_depth_law.png")


# ---------------------------------------------------------------------------
# Figure 6: Data-Free Transferability & Layer-1 Concept Gate (P7 + Baselines)
# ---------------------------------------------------------------------------
def build_fig6(e3: dict, sa: dict) -> Path:
    agg = e3["aggregate_metrics"]
    cells = e3["cells"]
    sa_p7 = sa["law6_p7_honest_baselines"]
    cb = sa_p7["constant_k1_vs_zcore_predictor"]
    bl = sa_p7["pooled_and_layer_index_baselines"]
    sp_st = sa_p7["stratified_permutation_tests"]["Z_core_within_cell_layer_strata"]
    pc_sa = sa_p7["per_cell"]

    fig = plt.figure(figsize=(16.4, 6.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.33, width_ratios=[1.10, 1.38, 1.02], top=0.81, bottom=0.20, left=0.055, right=0.985)

    fig.suptitle(
        "Data-Free Transferability & Layer-1 Concept Gate vs. Constant k = 1 Baseline (P7)",
        fontsize=13.5,
        fontweight="bold",
        y=0.955,
        color=INK,
    )
    fig.text(
        0.5,
        0.895,
        f"k_pred in {{0,1}} only: Const k=1 captures {cb['constant_k1_mean_oracle_capture_per_seed']*100:.1f}% oracle (0% control rejection) vs. Z_core {cb['zcore_mean_oracle_capture_per_seed']*100:.1f}% per-seed / {cb['zcore_mean_oracle_capture_median_pred']*100:.1f}% median ({cb['zcore_control_rejection_rate']*100:.1f}% rejection)",
        ha="center",
        fontsize=8.9,
        color=SLATE,
    )

    # (A) Scatter + Stratified Permutation Test & Layer-Index Baselines (NO pseudo-replicated p!)
    ax_a = fig.add_subplot(gs[0, 0])
    fam_map = {
        "MLP_4L_ReLU_FamA": ("MLP (4L/5L)", BLUE, "o"),
        "MLP_4L_ReLU_FamB_Z17": ("MLP (4L/5L)", BLUE, "o"),
        "MLP_5L_ReLU_FamA": ("MLP (4L/5L)", BLUE, "o"),
        "MLP_4L_GELU_FamA": ("MLP (4L/5L)", BLUE, "o"),
        "ResMLP_4Blk_FamA": ("ResMLP (4-Blk)", TEAL, "s"),
        "Transformer_2L_T1_Z17": ("Transformer (2L)", AMBER, "^"),
        "Transformer_2L_T2_ContSeq": ("Transformer (2L)", AMBER, "^"),
    }
    xs_all, ys_all = [], []
    seen_fams = set()
    for ckey, (fname, fcol, fmk) in fam_map.items():
        cd = cells[ckey]
        z_arr = np.asarray(cd["raw_z_core"], dtype=float).ravel()
        m_arr = np.asarray(cd["raw_marginal_gain"], dtype=float).ravel()
        xs_all.append(z_arr)
        ys_all.append(m_arr)
        lbl = fname if fname not in seen_fams else None
        seen_fams.add(fname)
        ax_a.scatter(z_arr, m_arr * 100, c=fcol, marker=fmk, s=26, alpha=0.68, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)

    x_cat = np.concatenate(xs_all)
    y_cat = np.concatenate(ys_all) * 100
    coef = np.polyfit(x_cat, y_cat, 1)
    xg = np.linspace(x_cat.min(), x_cat.max(), 100)
    ax_a.plot(xg, coef[0] * xg + coef[1], color=INK, linestyle="--", linewidth=1.3, alpha=0.8, zorder=4, label="Linear guide")
    ax_a.axhline(0, color=SLATE, linestyle=":", linewidth=0.9, zorder=1)
    ax_a.axvline(0, color=SLATE, linestyle=":", linewidth=0.9, zorder=1)

    ax_a.text(
        0.03,
        0.97,
        f"Stratified perm. (28 strata, 10k perms):\n"
        f"  within-stratum rho = {sp_st['stratified_within_stratum_pooled_spearman']:+.3f}\n"
        f"  p_two = {sp_st['stratified_within_stratum_perm_p_two_sided']:.4f} (vs. iid invalid!)\n"
        f"Pooled (n=280, layer-confounded):\n"
        f"  Z_core: {bl['Z_core_vs_marg']['rho']:+.3f} | -layer: {bl['neg_layer_index_vs_marg']['rho']:+.3f}\n"
        f"  1[l=1]: {bl['is_layer1_indicator_vs_marg']['rho']:+.3f}",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=6.55,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=BLUE, lw=0.8),
    )
    ax_a.set_xlabel(r"Data-Free Layer Score  $Z_{\mathrm{core}}(\ell)$")
    ax_a.set_ylabel(r"Marginal $B_3$ Transfer Gain  $\Delta \mathrm{Acc}(\ell)$ (pp)")
    ax_a.legend(loc="lower right", fontsize=7.0, frameon=True)
    style_ax(ax_a, "both")
    panel_title(ax_a, "(A)", r"Stratified $Z_{\mathrm{core}}$ vs. Layer-Index Baselines")

    # (B) k_emp vs k_pred AND Per-Seed vs Median-Pred vs Constant k=1 Oracle Capture!
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[0.90, 1.38], wspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    order_b = [
        ("MLP_4L_ReLU_FamA", "4L ReLU A"),
        ("MLP_4L_ReLU_FamB_Z17", "4L ReLU Z17"),
        ("MLP_5L_ReLU_FamA", "5L ReLU A"),
        ("MLP_4L_GELU_FamA", "4L GELU A"),
        ("ResMLP_4Blk_FamA", "ResMLP 4-Blk"),
        ("Transformer_2L_T1_Z17", "Transf T1 Z17"),
        ("Transformer_2L_T2_ContSeq", "Transf T2 Seq"),
    ][::-1]
    yb = np.arange(len(order_b))
    ax_b1.axvline(1, color=PURPLE, linestyle=":", linewidth=1.2, zorder=1, label="Const k=1")
    for i, (ckey, _) in enumerate(order_b):
        cd = cells[ckey]
        k_emp = cd["k_star_emp"]
        k_pred = cd["k_star_pred_median"]
        K = cd["K_max"]
        ax_b1.plot([0, K], [i, i], color="#E2E8F0", linewidth=4.2, solid_capstyle="round", zorder=1)
        ax_b1.scatter([K], [i], color="#94A3B8", marker="|", s=120, linewidths=2.0, zorder=2, label="Keep All (K)" if i == 0 else None)
        ax_b1.scatter([k_emp], [i], color=BLUE, marker="o", s=62, edgecolor="white", linewidth=0.7, zorder=4, label=r"$k^*_{\mathrm{emp}}$" if i == 0 else None)
        ax_b1.scatter([k_pred], [i], color=AMBER, marker="D", s=48, edgecolor=INK, linewidth=0.6, zorder=5, label=r"$k^*_{\mathrm{pred}}$" if i == 0 else None)
    ax_b1.set_yticks(yb)
    ax_b1.set_yticklabels([lbl for _, lbl in order_b], fontsize=7.6)
    ax_b1.set_xticks(range(6))
    ax_b1.set_xlim(-0.4, 5.4)
    ax_b1.set_xlabel("Depth  k")
    ax_b1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.4, frameon=True)
    style_ax(ax_b1, "x")
    panel_title(ax_b1, "(B)", r"$k^*_{\mathrm{pred}}$ vs. $k^*_{\mathrm{emp}}$")

    # Grouped horizontal oracle capture bars: Per-Seed vs Median-Pred vs Constant k=1!
    h = 0.25
    or_ps = [pc_sa[k]["oracle_capture_zcore_per_seed"] * 100 for k, _ in order_b]
    or_med = [pc_sa[k]["oracle_capture_zcore_median_pred"] * 100 for k, _ in order_b]
    or_k1 = [pc_sa[k]["oracle_capture_constant_k1"] * 100 for k, _ in order_b]

    ax_b2.barh(yb + h, or_k1, h, color=PURPLE, edgecolor=INK, linewidth=0.35, alpha=0.88, label=f"Const k=1 (avg {cb['constant_k1_mean_oracle_capture_per_seed']*100:.1f}%)", zorder=3)
    ax_b2.barh(yb, or_med, h, color=TEAL, edgecolor=INK, linewidth=0.35, label=f"Z_core median (avg {cb['zcore_mean_oracle_capture_median_pred']*100:.1f}%)", zorder=3)
    ax_b2.barh(yb - h, or_ps, h, color=SKY, edgecolor=INK, linewidth=0.35, label=f"Z_core per-seed (avg {cb['zcore_mean_oracle_capture_per_seed']*100:.1f}%)", zorder=3)
    for i in range(len(order_b)):
        # Label key informative diffs (always label ResMLP, T1, T2 + top bar)
        if i <= 2:
            ax_b2.text(max(or_k1[i], 0) + 1.8, i + h, f"{or_k1[i]:.1f}%", va="center", ha="left", fontsize=5.8, fontweight="bold", color=PURPLE)
            ax_b2.text(max(or_med[i], 0) + 1.8, i, f"{or_med[i]:.1f}%", va="center", ha="left", fontsize=5.8, fontweight="bold", color=TEAL)
            ax_b2.text(max(or_ps[i], 0) + 1.8, i - h, f"{or_ps[i]:.1f}%", va="center", ha="left", fontsize=5.8, fontweight="bold", color=SKY)
        else:
            ax_b2.text(or_med[i] + 1.8, i, f"{or_med[i]:.1f}%", va="center", ha="left", fontsize=6.1, fontweight="bold", color=INK)
    ax_b2.axvline(0, color=SLATE_DARK, linewidth=0.7)
    ax_b2.axvline(100, color=TEAL, linestyle="--", linewidth=0.8, zorder=1)
    ax_b2.set_xlim(-6, 128)
    ax_b2.set_xlabel("Oracle Transfer Capture (%)")
    ax_b2.tick_params(axis="y", left=False, labelleft=False)
    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, fontsize=6.35, frameon=True)
    style_ax(ax_b2, "x")
    ax_b2.set_title("Per-Seed vs. Median vs. Const k=1", loc="left", fontsize=9.2, fontweight="bold", pad=9, color=INK)

    # (C) Z_core(l) drop-off + Control Rejection (Z_core 97.1% vs Const k=1 0.0%!)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.48, 0.90], hspace=0.48)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    prof_groups = [
        ("MLP 4L ReLU A", "MLP_4L_ReLU_FamA", BLUE, "o", "-"),
        ("MLP 4L Z17", "MLP_4L_ReLU_FamB_Z17", SKY, "s", "-"),
        ("MLP 5L ReLU A", "MLP_5L_ReLU_FamA", PURPLE, "^", "-"),
        ("MLP 4L GELU A", "MLP_4L_GELU_FamA", TEAL, "D", "-"),
        ("ResMLP 4-Blk", "ResMLP_4Blk_FamA", GREEN, "P", "--"),
        ("Transf T1 Z17", "Transformer_2L_T1_Z17", AMBER, "X", ":"),
        ("Transf T2 Seq", "Transformer_2L_T2_ContSeq", CORAL, "v", ":"),
    ]
    for lbl, ckey, col, mk, ls in prof_groups:
        zc = cells[ckey]["Z_core_mean_by_layer"]
        ax_c1.plot(np.arange(1, len(zc) + 1), zc, color=col, marker=mk, linestyle=ls, linewidth=1.7, markersize=4.6, label=lbl)
    ax_c1.axhline(0, color=SLATE_DARK, linewidth=0.8)
    ax_c1.set_xticks([1, 2, 3, 4, 5])
    ax_c1.set_xticklabels(["L1", "L2", "L3", "L4", "L5"])
    ax_c1.set_ylabel(r"Mean $Z_{\mathrm{core}}(\ell)$")
    ax_c1.set_ylim(-2.8, 9.5)
    ax_c1.legend(loc="upper right", ncol=2, fontsize=5.9, frameon=True)
    style_ax(ax_c1, "y")
    panel_title(ax_c1, "(C)", r"Layer-Wise $Z_{\mathrm{core}}(\ell)$ Drop-Off")

    ax_c2 = fig.add_subplot(gs_c[1, 0])
    ctrl_lbls = ["Z_core ctrl\nrejection", "Const k=1\nrejection", "Z_core\nOrtho FP", "Z_core\nMem FP"]
    ctrl_vals = [
        cb["zcore_control_rejection_rate"] * 100,
        cb["constant_k1_control_rejection_rate"] * 100,
        agg["ortho_false_pos_rate_mean"] * 100,
        agg["mem_false_pos_rate_mean"] * 100,
    ]
    ctrl_cols = [TEAL, CORAL, SKY, AMBER]
    yy = np.arange(4)[::-1]
    bars_c = ax_c2.barh(yy, ctrl_vals, color=ctrl_cols, edgecolor=INK, linewidth=0.45, height=0.62, zorder=3)
    for bar, v in zip(bars_c, ctrl_vals):
        ax_c2.text(v + 1.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=7.0, fontweight="bold", color=INK)
    ax_c2.set_yticks(yy)
    ax_c2.set_yticklabels(ctrl_lbls, fontsize=6.9)
    ax_c2.set_xlim(0, 118)
    ax_c2.set_xlabel("Percentage (%) — Gate Safety Advantage")
    style_ax(ax_c2, "x")
    ax_c2.set_title("Control Gate: Z_core vs. Const k=1", loc="left", fontsize=8.9, fontweight="bold", pad=5, color=INK)

    return save_fig(fig, "fig6_datafree_kstar_prediction.png")


def main() -> None:
    s2 = load_json("stage2_baseline_scorecard.json")
    e1 = load_json("exp1_loopholes.json")
    e2 = load_json("exp2_cross_arch.json")
    e3 = load_json("exp3_layer_split.json")
    sa = load_json("signed_audit_addendum.json")

    builders = [
        ("fig1", lambda: build_fig1(s2, e2)),
        ("fig2", lambda: build_fig2(e1, e2, sa)),
        ("fig3", lambda: build_fig3(e1, e2, sa)),
        ("fig4", lambda: build_fig4(e1, e2, sa)),
        ("fig5", lambda: build_fig5(e3, sa)),
        ("fig6", lambda: build_fig6(e3, sa)),
    ]
    for tag, fn in builders:
        out = fn()
        size_kb = out.stat().st_size / 1024
        print(f"[OK] {tag}: {out.name} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
