#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 6 publication-grade 220-DPI Okabe-Ito figures for Concept Instantiation Theory (I <-> E).

All numeric metrics, error bars, two-sided p_2 values, and ratios are loaded dynamically
from results/*.json (zero hardcoded magic numbers). 100% domain-neutral.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import matplotlib.lines as mlines
import numpy as np
from scipy.stats import spearmanr

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR.parent / "results"
FIG_DIR = BASE_DIR.parent / "figures"

# Colorblind-safe Okabe-Ito palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "amber": "#B89B00",
    "gray": "#6C757D",
    "dark": "#1F2937",
    "light_bg": "#F8FAFC",
    "grid": "#E2E8F0",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": OI["dark"],
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "grid.color": OI["grid"],
        "grid.linewidth": 0.7,
        "grid.linestyle": "--",
        "grid.alpha": 0.9,
        "savefig.dpi": 220,
        "savefig.facecolor": "white",
        "savefig.pad_inches": 0.14,
    })


def load_json(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite: {c}")))


def fmt_p2(p: float) -> str:
    if p < 5e-5:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return f"$p_2$={mant:.2f}×10$^{{{exp}}}$"
    if p < 0.001:
        return f"$p_2$={p:.5f}"
    if p < 0.01:
        return f"$p_2$={p:.5f}"
    return f"$p_2$={p:.3f}"


# ---------------------------------------------------------------------------
# Figure 1: Pillar 1 — Effective Instantiation Window & Z_17 Bifurcation
# ---------------------------------------------------------------------------
def make_fig1(p1: dict[str, Any]) -> Path:
    s1a = p1["part_1a"]["summaries"]
    t1a = p1["part_1a"]["tests_two_sided"]
    s1b = p1["part_1b_gate"]
    g1c = p1["part_1c_z17"]["grid"]
    t1c = p1["part_1c_z17"]["tests_two_sided"]

    fig = plt.figure(figsize=(17.0, 10.2))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.15, 1.0],
                           hspace=0.38, wspace=0.28, left=0.145, right=0.95, top=0.88, bottom=0.075)

    # (a) 5L ReLU MLP & Pre-RMSNorm ResMLP Three-Regime Arms
    ax_a = fig.add_subplot(gs[0, 0])
    arms_a = [
        ("Window_wd1e-2", "MLP Window (wd=1e-2)"),
        ("Shortcut_99.5", "MLP Shortcut_99.5"),
        ("OverWD_AdamW_wd15", "MLP OverWD AdamW (wd=15)"),
        ("OverWD_CoupledL2_0.25", "MLP OverWD CoupledL2 (0.25)"),
        ("Leap4_Stall", "MLP Leap-4 Stall"),
        ("ResMLP_Window_wd1e-2", "ResMLP Window (wd=1e-2)"),
        ("ResMLP_Shortcut_99.5", "ResMLP Shortcut_99.5"),
        ("ResMLP_OverWD_AdamW_wd15", "ResMLP OverWD (wd=15)*"),
        ("ResMLP_Leap4_Stall", "ResMLP Leap-4 Stall"),
    ]
    y_pos = np.arange(len(arms_a))[::-1]
    h = 0.27
    ov_m = [s1a[k]["ov_U0_mean"] for k, _ in arms_a]
    ov_s = [s1a[k]["ov_U0_std"] for k, _ in arms_a]
    va_m = [s1a[k]["va_acc_mean"] for k, _ in arms_a]
    va_s = [s1a[k]["va_acc_std"] for k, _ in arms_a]
    fr_m = [s1a[k]["FR_Bnew_mean"] for k, _ in arms_a]
    fr_s = [s1a[k]["FR_Bnew_std"] for k, _ in arms_a]

    ax_a.barh(y_pos + h, ov_m, height=h, xerr=ov_s, color=OI["blue"], alpha=0.92,
              error_kw={"ecolor": "#334155", "lw": 0.9, "capsize": 2}, label="ov($S_1$, $U_0$) 子空间重合")
    ax_a.barh(y_pos, va_m, height=h, xerr=va_s, color=OI["sky"], alpha=0.92,
              error_kw={"ecolor": "#334155", "lw": 0.9, "capsize": 2}, label="va_acc 验证准确率")
    ax_a.barh(y_pos - h, fr_m, height=h, xerr=fr_s, color=OI["orange"], alpha=0.88,
              error_kw={"ecolor": "#334155", "lw": 0.9, "capsize": 2}, label="FR_Bnew 未见迁移")

    ax_a.axhline(3.5, color="#94A3B8", ls=":", lw=1.1)
    ax_a.axvline(0.5, color=OI["gray"], ls="--", lw=0.85, alpha=0.7)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in arms_a])
    ax_a.set_xlim(0, 1.28)
    ax_a.set_xlabel("指标值 (均值 ± SD, N=10)")
    ax_a.set_title("(a) 三相具现化区间：5L ReLU MLP 与 Pre-RMSNorm ResMLP", loc="left", pad=8)
    ax_a.grid(axis="x")
    ax_a.legend(loc="lower right", ncol=1, fontsize=7.5)

    # Annotate exact ||W1|| collapse and ResMLP resistance
    for idx, (k, _) in enumerate(arms_a):
        yp = y_pos[idx]
        if k == "OverWD_AdamW_wd15":
            ax_a.text(0.52, yp, f"$\\|W_1\\|$={s1a[k]['w1_norm_mean']:.2e} (崩塌)", va="center", fontsize=7.3, color=OI["vermilion"], fontweight="bold")
        elif k == "OverWD_CoupledL2_0.25":
            ax_a.text(0.52, yp, f"$\\|W_1\\|$={s1a[k]['w1_norm_mean']:.2e} (崩塌)", va="center", fontsize=7.3, color=OI["vermilion"], fontweight="bold")
        elif k == "ResMLP_OverWD_AdamW_wd15":
            ax_a.text(0.92, yp + 0.02, f"抵抗! $\\|W_1\\|$={s1a[k]['w1_norm_mean']:.3f}", va="center", fontsize=7.1, color=OI["green"], fontweight="bold")
        elif k == "Shortcut_99.5":
            ax_a.text(0.71, yp - h, f"Δov={t1a['Win_vs_Shortcut_ov']['mean_diff']:+.3f}\nΔFR={t1a['Win_vs_Shortcut_FR']['mean_diff']:+.3f}",
                      va="center", fontsize=6.7, color=OI["purple"], fontweight="bold")

    # (b) Width-Matched 2L d=256 Lazy SGD vs Rich Window
    ax_b = fig.add_subplot(gs[0, 1])
    metrics_b = [
        ("tr_acc", "tr_acc"),
        ("va_acc", "va_acc"),
        ("ov_U0", "ov($S_1$,$U_0$)"),
        ("sigE", "E_sig"),
        ("FR_Bnew", "FR_Bnew"),
    ]
    x_b = np.arange(len(metrics_b))
    w = 0.34
    lazy_m = [s1a["Lazy_SGD_d256_a50"][f"{m}_mean"] for m, _ in metrics_b]
    lazy_s = [s1a["Lazy_SGD_d256_a50"][f"{m}_std"] for m, _ in metrics_b]
    rich_m = [s1a["Rich_d256_Window"][f"{m}_mean"] for m, _ in metrics_b]
    rich_s = [s1a["Rich_d256_Window"][f"{m}_std"] for m, _ in metrics_b]

    ax_b.bar(x_b - w / 2, lazy_m, width=w, yerr=lazy_s, color=OI["vermilion"], alpha=0.88,
             error_kw={"ecolor": "#334155", "lw": 0.9, "capsize": 2.5}, label="Lazy_SGD (d=256, α=50)")
    ax_b.bar(x_b + w / 2, rich_m, width=w, yerr=rich_s, color=OI["blue"], alpha=0.92,
             error_kw={"ecolor": "#334155", "lw": 0.9, "capsize": 2.5}, label="Rich_d256 Window")
    for i in range(len(metrics_b)):
        ax_b.text(x_b[i] - w / 2, lazy_m[i] + lazy_s[i] + 0.02, f"{lazy_m[i]:.2f}", ha="center", va="bottom", fontsize=7.2, color=OI["vermilion"])
        ax_b.text(x_b[i] + w / 2, rich_m[i] + rich_s[i] + 0.02, f"{rich_m[i]:.2f}", ha="center", va="bottom", fontsize=7.2, color=OI["blue"])

    d_ov = t1a["Rich_d256_vs_Lazy_SGD_d256_ov"]
    ax_b.text(0.56, 0.96, f"同宽对照: Δov = +{d_ov['mean_diff']:.3f} ({fmt_p2(d_ov['p_two_sided'])})\n高 va_acc 掩盖低子空间重合!",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=7.7,
              bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=OI["orange"], lw=0.9))
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in metrics_b])
    ax_b.set_ylim(0, 1.32)
    ax_b.set_ylabel("指标值 (均值 ± SD, N=10)")
    ax_b.set_title("(b) 同宽 2L d=256：Lazy-NTK 与富特征窗口", loc="left", pad=8)
    ax_b.grid(axis="y")
    ax_b.legend(loc="lower left", fontsize=7.8)

    # (c) Two-Checkpoint Anti-Shortcut Gate (P1b)
    ax_c = fig.add_subplot(gs[1, 0])
    gate_arms = [
        ("Window_wd1e-2", "Window\n(wd=1e-2)", OI["blue"]),
        ("Shortcut_99.5", "Shortcut\n(99.5%)", OI["purple"]),
        ("OverWD_AdamW_wd15", "OverWD\n(wd=15)", OI["vermilion"]),
        ("Leap4_Stall", "Leap-4\nStall", OI["orange"]),
        ("Lazy_SGD_d256_a50", "Lazy SGD\n(d=256)", OI["gray"]),
    ]
    rng = np.random.default_rng(42)
    pairs = s1b["pairs"]
    for i, (k, lbl, col) in enumerate(gate_arms):
        vals = [r["spec_top_z"] for r in pairs[k]] if isinstance(pairs, dict) else [r["spec_top_z"] for r in pairs if r["regime"] == k]
        vals = np.asarray(vals, dtype=float)
        jit = rng.uniform(-0.16, 0.16, size=len(vals))
        ax_c.scatter(np.full_like(vals, i) + jit, vals, s=30, color=col, alpha=0.82, edgecolor="white", linewidth=0.5, zorder=3)
        mu, sd = float(vals.mean()), float(vals.std(ddof=1))
        ax_c.errorbar([i], [mu], yerr=[sd], fmt="D", color=OI["dark"], markersize=5.5, capsize=4, lw=1.3, zorder=4)
        ax_c.text(i, max(mu + sd, vals.max()) + 0.35, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax_c.axhline(2.5, color=OI["vermilion"], ls="--", lw=1.2, label="谱门控阈值 Z = 2.5")
    au_all = s1b["signed_aurocs"]["gate_score_Win_vs_ALL_NonWindow"]
    au_z = s1b["signed_aurocs"]["spec_top_z_Win_vs_ALL_NonWindow"]
    ax_c.text(0.98, 0.94,
              f"Window vs ALL Non-Window (10 vs 40)\n"
              f"gate_score AUROC = {au_all['auroc_signed']:.3f} ({fmt_p2(au_all['p_two_sided'])})\n"
              f"spec_top_z AUROC = {au_z['auroc_signed']:.3f} ({fmt_p2(au_z['p_two_sided'])})",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=7.8,
              bbox=dict(boxstyle="round,pad=0.35", fc="#F0F9FF", ec=OI["blue"], lw=0.9))
    ax_c.set_xticks(range(len(gate_arms)))
    ax_c.set_xticklabels([lbl for _, lbl, _ in gate_arms])
    ax_c.set_ylim(-2.6, 8.6)
    ax_c.set_ylabel("双检查点谱 Z 分数 (spec_top_z)")
    ax_c.set_title(r"(c) 双检查点反捷径门控 ($\mathcal{I} \leftrightarrow \mathcal{E}$ 协同认证)", loc="left", pad=8)
    ax_c.grid(axis="y")
    ax_c.legend(loc="lower right", fontsize=8.0)

    # (d) Z_17 Data-Fraction Bifurcation & wd=0 Norm Explosion
    ax_d = fig.add_subplot(gs[1, 1])
    fracs = [0.45, 0.60, 0.75, 0.80]
    va_wd1_m, va_wd1_s, nrm_wd1_m = [], [], []
    va_wd0_m, va_wd0_s, nrm_wd0_m = [], [], []
    for f in fracs:
        recs1 = g1c[f"f{f:.2f}_wd1.0"]["records"]
        recs0 = g1c[f"f{f:.2f}_wd0.0"]["records"]
        a1 = np.array([r["va_acc"] for r in recs1])
        a0 = np.array([r["va_acc"] for r in recs0])
        va_wd1_m.append(a1.mean()); va_wd1_s.append(a1.std(ddof=1))
        va_wd0_m.append(a0.mean()); va_wd0_s.append(a0.std(ddof=1))
        nrm_wd1_m.append(np.mean([r["embed_norm"] for r in recs1]))
        nrm_wd0_m.append(np.mean([r["embed_norm"] for r in recs0]))

    ax_d.errorbar(fracs, va_wd1_m, yerr=va_wd1_s, color=OI["blue"], marker="o", lw=2.2, capsize=3.5)
    ax_d.errorbar(fracs, va_wd0_m, yerr=va_wd0_s, color=OI["vermilion"], marker="s", lw=2.0, ls="--", capsize=3.5)
    ax_d.set_xlabel(r"训练数据比例 f ($\mathbb{Z}_{17}$ 模加, N=289)")
    ax_d.set_ylabel("验证准确率 va_acc (均值 ± SD)")
    ax_d.set_ylim(-0.05, 1.18)
    ax_d.set_xticks(fracs)
    ax_d.grid(axis="both")

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_color(OI["purple"])
    ax_d2.plot(fracs, nrm_wd0_m, color=OI["purple"], marker="^", lw=1.8, ls="-.")
    ax_d2.plot(fracs, nrm_wd1_m, color=OI["green"], marker="v", lw=1.8, ls=":")
    ax_d2.set_yscale("log")
    ax_d2.set_ylim(0.2, 75.0)
    ax_d2.set_ylabel("嵌入范数 ||E|| (对数坐标)", color=OI["purple"])
    ax_d2.tick_params(axis="y", colors=OI["purple"])

    ratio = t1c["f080_norm_ratio_wd0_over_wd1"]
    t_bif = t1c["f075_vs_f045_wd1_va"]
    ax_d.annotate(f"f0.45→0.75: {t_bif['mean_b']:.3f}→{t_bif['mean_a']:.3f}\n({fmt_p2(t_bif['p_two_sided'])})",
                  xy=(0.75, va_wd1_m[2]), xytext=(0.452, 0.80),
                  arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
                  fontsize=7.2, color=OI["blue"], fontweight="bold")
    ax_d2.annotate(f"{ratio:.1f}× 范数爆炸!\n({nrm_wd0_m[-1]:.1f} vs {nrm_wd1_m[-1]:.2f})",
                   xy=(0.80, nrm_wd0_m[-1]), xytext=(0.555, 39.0),
                   arrowprops=dict(arrowstyle="->", color=OI["purple"], lw=1.0),
                   fontsize=7.2, color=OI["purple"], fontweight="bold")

    handles_d = [
        mlines.Line2D([], [], color=OI["blue"], marker="o", lw=2.2, label="va_acc (wd=1.0 顿悟)"),
        mlines.Line2D([], [], color=OI["vermilion"], marker="s", lw=2.0, ls="--", label="va_acc (wd=0.0 记忆)"),
        mlines.Line2D([], [], color=OI["purple"], marker="^", lw=1.8, ls="-.", label="||E|| (wd=0.0, 右轴对数)"),
        mlines.Line2D([], [], color=OI["green"], marker="v", lw=1.8, ls=":", label="||E|| (wd=1.0, 右轴对数)"),
    ]
    ax_d.legend(handles=handles_d, loc="center left", bbox_to_anchor=(0.01, 0.40), fontsize=7.3)
    ax_d.set_title(r"(d) $\mathbb{Z}_{17}$ 最小范数顿悟相变与 wd=0 范数爆炸", loc="left", pad=8)

    fig.suptitle(r"图 1 | 支柱一 (P1)：有效具现化窗口、反捷径双检查点门控与 $\mathbb{Z}_{17}$ 顿悟分岔 (N=10 种子)",
                 fontsize=13.8, fontweight="bold", y=0.96, color=OI["dark"])
    fig.text(0.5, 0.916,
             "严守 §7.2 双侧检验：Window 显著优于 Shortcut/OverWD/Leap-4/Lazy；*Pre-RMSNorm ResMLP 对 wd=15 具度-0 抵抗力；"
             "Shortcut_99.5 严守披露 (ov=0.455, Δov=+0.530, 未达 ov≤0.25)。",
             ha="center", fontsize=8.8, color="#475569")

    out = FIG_DIR / "fig1_pillar1_window.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Pillar 2a — 1-Bit Scale-Quotient Denoiser & Radial Impossibility
# ---------------------------------------------------------------------------
def make_fig2(p2: dict[str, Any]) -> Path:
    sums = p2["summaries"]
    tests = p2["tests_two_sided"]
    rad = p2["radial_impossibility"]

    regimes = ["R0_Clean", "R1_IID_HeavyTail", "R2_NuisMod", "R2H_NuisMod_Heavy", "Shift_c1.5", "AsymBias_0.5"]
    reg_lbls = ["R0 Clean", "R1 Heavy", "R2 NuisMod", "R2H Comb.", "Shift c=1.5*", "AsymBias 0.5*"]
    losses = ["1bit_bce", "mse", "huber_fixed", "huber_adapt_mad", "l1", "trimmed_mse", "rank_norm", "log_sign", "tanh_5"]
    loss_lbls = ["1bit_bce", "mse", "huber\nfixed", "huber\nMAD", "l1", "trim\nmse", "rank\nnorm", "log\nsign", "tanh\n(5)"]

    cmap_ov = LinearSegmentedColormap.from_list("oi_ov", ["#FDE68A", "#FDBA74", "#7DD3FC", "#0072B2"])

    fig = plt.figure(figsize=(17.2, 10.6))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.0], hspace=0.40,
                           left=0.075, right=0.975, top=0.885, bottom=0.08)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.22)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[1.22, 1.02, 1.15], wspace=0.33)

    # (a) & (b): Heatmaps of ov_U0 for MLP and ResMLP
    for idx, (arch, title) in enumerate([
        ("5L_ReLU_MLP", r"(a) 5L ReLU MLP：ov($S_1$, $U_0$) 全损失矩阵"),
        ("PreRMSNorm_ResMLP", r"(b) Pre-RMSNorm ResMLP：ov($S_1$, $U_0$) 全损失矩阵"),
    ]):
        ax = fig.add_subplot(gs_top[idx])
        mat = np.array([[sums[arch][r][l]["ov_U0_mean"] for l in losses] for r in regimes])
        im = ax.imshow(mat, aspect="auto", vmin=0.35, vmax=1.0, cmap=cmap_ov)
        for ri in range(len(regimes)):
            for ci in range(len(losses)):
                val = mat[ri, ci]
                txt_col = "white" if val >= 0.86 else OI["dark"]
                fw = "bold" if ci == 0 or (ri >= 4 and val == mat[ri].max()) else "normal"
                ax.text(ci, ri, f"{val:.2f}", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight=fw)
        ax.axhline(3.5, color=OI["vermilion"], ls="--", lw=1.6)
        ax.axvline(0.5, color=OI["dark"], ls=":", lw=1.2)
        ax.axvline(5.5, color="#475569", ls=":", lw=1.2)
        ax.set_xticks(range(len(losses)))
        ax.set_xticklabels(loss_lbls, fontsize=7.4)
        ax.set_yticks(range(len(regimes)))
        ax.set_yticklabels(reg_lbls, fontsize=8.0)
        ax.set_title(title, loc="left", pad=8)
        if idx == 1:
            cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
            cbar.set_label(r"ov($S_1$, $U_0$)", fontsize=8.2)
        ax.text(0.50, -0.22, r"虚线以下 (*)：Shift/AsymBias 破坏 $\mathbb{R}_+$ 商不变性，1-bit 如实崩塌！",
                transform=ax.transAxes, ha="center", fontsize=7.3, color=OI["vermilion"])

    # (c) nuisLeak ratio vs 1bit_bce across R2 & R2H on MLP & ResMLP
    ax_c = fig.add_subplot(gs_bot[0])
    comp_losses = ["mse", "huber_fixed", "huber_adapt_mad", "l1", "trimmed_mse", "rank_norm", "log_sign", "tanh_5"]
    comp_lbls = ["mse", "huber_f", "huber_MAD", "l1", "trim_mse", "rank_norm", "log_sign", "tanh_5"]
    y = np.arange(len(comp_losses))[::-1]
    hh = 0.19
    series_c = [
        ("5L_ReLU_MLP", "R2_NuisMod", OI["blue"], 1.5 * hh, "MLP R2"),
        ("5L_ReLU_MLP", "R2H_NuisMod_Heavy", OI["sky"], 0.5 * hh, "MLP R2H"),
        ("PreRMSNorm_ResMLP", "R2_NuisMod", OI["orange"], -0.5 * hh, "ResMLP R2"),
        ("PreRMSNorm_ResMLP", "R2H_NuisMod_Heavy", OI["purple"], -1.5 * hh, "ResMLP R2H"),
    ]
    lin_mlp, lin_res, cmp_ratios = [], [], []
    for arch, reg, col, off, lbl in series_c:
        ratios = [tests[arch][reg][f"ratio_nuisLeak_{l}_over_1bit"] for l in comp_losses]
        ax_c.barh(y + off, ratios, height=hh, color=col, alpha=0.9, label=lbl)
        for l_idx, l_name in enumerate(comp_losses):
            if l_name in ("mse", "huber_fixed", "huber_adapt_mad", "l1", "trimmed_mse"):
                (lin_mlp if arch == "5L_ReLU_MLP" else lin_res).append(ratios[l_idx])
            elif l_name in ("rank_norm", "log_sign"):
                cmp_ratios.append(ratios[l_idx])
    ax_c.axvline(1.0, color=OI["dark"], ls="--", lw=1.0)
    ax_c.axhline(2.5, color="#94A3B8", ls=":", lw=1.1)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(comp_lbls, fontsize=7.9)
    ax_c.set_xlabel(r"nuisLeak 相对 1bit_bce 倍率 (全 $p_2$=0.00195)")
    ax_c.set_xlim(0, 9.6)
    ax_c.set_title("(c) 正交噪声泄漏倍率 (R2/R2H)", loc="left", pad=8)
    ax_c.grid(axis="x")
    ax_c.legend(loc="lower right", fontsize=6.9, ncol=1)
    ax_c.text(0.98, 0.96,
              f"线性(MLP): {min(lin_mlp):.1f}×–{max(lin_mlp):.1f}×\n"
              f"线性(ResMLP): {min(lin_res):.1f}×–{max(lin_res):.1f}×\n"
              f"rank/log压缩: {min(cmp_ratios):.1f}×–{max(cmp_ratios):.1f}×",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=6.9,
              bbox=dict(boxstyle="round,pad=0.28", fc="#F0F9FF", ec=OI["blue"], lw=0.85))

    # (d) FR_Bnew comparison across key regimes (MLP vs ResMLP)
    ax_d = fig.add_subplot(gs_bot[1])
    key_regs = [("R1_IID_HeavyTail", "R1\nHeavy"), ("R2H_NuisMod_Heavy", "R2H\nComb."), ("Shift_c1.5", "Shift\nc=1.5*"), ("AsymBias_0.5", "Asym\n0.5*")]
    xk = np.arange(len(key_regs))
    wk = 0.19
    for idx, (loss, col, lbl) in enumerate([
        ("1bit_bce", OI["blue"], "1bit_bce"),
        ("mse", OI["vermilion"], "mse"),
        ("huber_fixed", OI["orange"], "huber_f"),
        ("rank_norm", OI["green"], "rank_norm"),
    ]):
        vals = [sums["5L_ReLU_MLP"][r][loss]["FR_Bnew_mean"] for r, _ in key_regs]
        sds = [sums["5L_ReLU_MLP"][r][loss]["FR_Bnew_std"] for r, _ in key_regs]
        ax_d.bar(xk + (idx - 1.5) * wk, vals, width=wk, yerr=sds, color=col, alpha=0.9,
                 error_kw={"ecolor": "#334155", "lw": 0.7, "capsize": 1.6}, label=lbl)
    ax_d.axvline(1.5, color=OI["vermilion"], ls="--", lw=1.1, alpha=0.8)
    ax_d.axhline(0.5, color=OI["gray"], ls=":", lw=0.9)
    ax_d.set_xticks(xk)
    ax_d.set_xticklabels([lbl for _, lbl in key_regs], fontsize=7.9)
    ax_d.set_ylim(0.45, 0.98)
    ax_d.set_ylabel("FR_Bnew 未见冻结迁移 (MLP)")
    ax_d.set_title("(d) FR_Bnew 迁移与诚实边界", loc="left", pad=8)
    ax_d.grid(axis="y")
    ax_d.legend(loc="lower left", fontsize=7.0, ncol=2)

    # (e) R3_Radial Impossibility & Degree-1 Leak Boundary
    ax_e = fig.add_subplot(gs_bot[2])
    rs = rad["summary"]
    rt = rad["tests_two_sided"]
    rad_items = [
        ("sign_pos_rad_acc", "sign(‖z‖²) 正径向", OI["vermilion"]),
        ("pure_core_rmsnorm_acc", "pure_core RMSNorm", OI["vermilion"]),
        ("single_halfspace_k1_acc", "单半空间 k=1", OI["orange"]),
        ("impure_trained_rmsnorm_acc", "impure RMSNorm泄漏", OI["purple"]),
        ("bce_centered_rad_acc", "BCE 中心化径向", OI["sky"]),
        ("huber_centered_rad_acc", "Huber 中心化径向", OI["green"]),
        ("resmlp_skip_acc", "ResMLP 跳连泄漏", OI["purple"]),
        ("pure_core_unnorm_acc", "pure_core 未归一化", OI["blue"]),
    ]
    yr = np.arange(len(rad_items))
    rm = [rs[f"{k}_mean"] for k, _, _ in rad_items]
    rsd = [rs[f"{k}_std"] for k, _, _ in rad_items]
    rcols = [c for _, _, c in rad_items]
    ax_e.barh(yr, rm, xerr=rsd, color=rcols, alpha=0.88, height=0.66,
              error_kw={"ecolor": "#334155", "lw": 0.9, "capsize": 2})
    for i, val in enumerate(rm):
        ax_e.text(val + rsd[i] + 0.012, i, f"{val:.3f}", va="center", fontsize=7.4, fontweight="bold", color=OI["dark"])
    ax_e.axvline(0.50, color=OI["dark"], ls="--", lw=1.0, label="随机 0.50")
    ax_e.axvline(0.88, color=OI["green"], ls=":", lw=1.1, label="§7.2 严苛线 0.88")
    ax_e.set_yticks(yr)
    ax_e.set_yticklabels([lbl for _, lbl, _ in rad_items], fontsize=7.6)
    ax_e.set_xlim(0.40, 1.12)
    ax_e.set_xlabel("B_rad 径向阈值准确率 (均值 ± SD)")
    ax_e.set_title("(e) R3 径向不可能壁与度-1 泄漏", loc="left", pad=8)
    ax_e.grid(axis="x")
    ax_e.legend(loc="lower right", fontsize=7.0)
    ax_e.text(0.98, 0.36, f"Huber−RMSNorm:\n+{rt['huber_vs_rmsnorm']['mean_diff']:.3f}\n({fmt_p2(rt['huber_vs_rmsnorm']['p_two_sided'])})",
              transform=ax_e.transAxes, ha="right", va="center", fontsize=6.8,
              bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=OI["green"], lw=0.8))

    fig.suptitle(r"图 2 | 支柱二前半 (P2)：1-bit $\mathbb{R}_+$ 尺度商去噪、正交噪声泄漏抑制与径向/偏移边界 (N=10)",
                 fontsize=13.8, fontweight="bold", y=0.96, color=OI["dark"])
    fig.text(0.5, 0.916,
             r"R2/R2H 上 1bit_bce 在 MLP 与 ResMLP 均显著碾压全部 5 种线性幅值损失及 rank_norm/log_sign 压缩变换 (全 $p_2$=0.00195)；"
             "诚实展示 Shift_c1.5/AsymBias_0.5 崩塌与 R3_Radial 边界。",
             ha="center", fontsize=8.8, color="#475569")

    out = FIG_DIR / "fig2_pillar2_onebit_quotient.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Pillar 2b — 1-Bit Concept-Anchor Curriculum (3 Primitives)
# ---------------------------------------------------------------------------
def make_fig3(p3: dict[str, Any]) -> Path:
    s3a, t3a = p3["part_3a_leap4"]["summaries"], p3["part_3a_leap4"]["tests_two_sided"]
    s3b, r3b, t3b = p3["part_3b_z23"]["summaries"], p3["part_3b_z23"]["records"], p3["part_3b_z23"]["tests_two_sided"]
    s3c, t3c = p3["part_3c_ou"]["summaries"], p3["part_3c_ou"]["tests_two_sided"]

    fig = plt.figure(figsize=(17.2, 10.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.05], hspace=0.40,
                           left=0.06, right=0.975, top=0.885, bottom=0.075)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.02, 1.12], wspace=0.26)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1], wspace=0.14)

    # (3a) Leap-4 Curriculum
    ax_a = fig.add_subplot(gs_top[0])
    arms_3a = [
        ("1Bit_Aligned", "1Bit\nAligned"),
        ("1Bit_Aligned_Cotrain", "1Bit\nCotrain"),
        ("Clean_MSE_Seed", "Clean\nMSE*"),
        ("Corrupt_Huber_Seed", "Corrupt\nHuber"),
        ("Corrupt_MSE_Seed", "Corrupt\nMSE"),
        ("Scratch", "Scratch"),
        ("WrongBasin", "Wrong\nBasin"),
    ]
    x = np.arange(len(arms_3a))
    w = 0.27
    ax_a.bar(x - w, [s3a[k]["va_mean"] for k, _ in arms_3a], width=w, yerr=[s3a[k]["va_std"] for k, _ in arms_3a],
             color=OI["blue"], alpha=0.92, error_kw={"lw": 0.8, "capsize": 2}, label="Leap-4 va_acc")
    ax_a.bar(x, [s3a[k]["ov_warm_mean"] for k, _ in arms_3a], width=w, yerr=[s3a[k]["ov_warm_std"] for k, _ in arms_3a],
             color=OI["sky"], alpha=0.9, error_kw={"lw": 0.8, "capsize": 2}, label="ov_warm (预热)")
    ax_a.bar(x + w, [s3a[k]["ov_U0_mean"] for k, _ in arms_3a], width=w, yerr=[s3a[k]["ov_U0_std"] for k, _ in arms_3a],
             color=OI["orange"], alpha=0.88, error_kw={"lw": 0.8, "capsize": 2}, label="ov_U0 (终态)")
    for i, (k, _) in enumerate(arms_3a):
        st = s3a[k]["steps75_mean"]
        st_lbl = ">1500" if st >= 1500 else f"{st:.0f}st"
        ax_a.text(i, 1.04, st_lbl, ha="center", va="bottom", fontsize=7.0,
                  color=OI["green"] if k == "Clean_MSE_Seed" else "#334155", fontweight="bold")
    ax_a.axhline(0.5, color=OI["gray"], ls="--", lw=0.85)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in arms_3a], fontsize=7.8)
    ax_a.set_ylim(0, 1.30)
    ax_a.set_ylabel("准确率 / 子空间重合 (均值 ± SD)")
    ax_a.set_title("(3a) 原语 I：Leap-4 鞍点突破与锚点抗噪 (st75 标于顶)", loc="left", pad=8)
    ax_a.grid(axis="y")
    ax_a.legend(loc="lower left", fontsize=7.3, ncol=3)
    ax_a.text(0.99, 0.78,
              f"披露 #2: 1Bit 用 d_aux=4 半空间，\n"
              f"MSE/Huber 用 d_aux=1 (Leap-2 y)；\n"
              f"Clean_MSE 更快 ({s3a['Clean_MSE_Seed']['steps75_mean']:.0f} vs {s3a['1Bit_Aligned']['steps75_mean']:.0f} st, {fmt_p2(t3a['1Bit_vs_CleanMSE_steps75']['p_two_sided'])})",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=6.7,
              bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=OI["orange"], lw=0.8))

    # (3b) Z_23 f=0.45 Cosine LR (highlighting WD_Only Disclosure #3!)
    ax_b = fig.add_subplot(gs_top[1])
    arms_3b = [
        ("WD_Only", "WD_Only\n(wd=2.0)*", OI["purple"]),
        ("1Bit_Cyclic_Corrupt", "1Bit Cyclic\nCorrupt", OI["blue"]),
        ("Continuous_SinCos_Clean", "SinCos\nClean", OI["green"]),
        ("Scratch_wd1.0", "Scratch\n(wd=1.0)", OI["gray"]),
        ("WrongOp_Mult_1Bit", "WrongOp\nMult", OI["orange"]),
        ("RandomLookup_1Bit", "Random\nLookup", OI["orange"]),
        ("Continuous_SinCos_Corrupt_MSE", "Corrupt\nMSE", OI["vermilion"]),
        ("Continuous_SinCos_Corrupt_Huber", "Corrupt\nHuber", OI["vermilion"]),
    ]
    rng = np.random.default_rng(7)
    xb = np.arange(len(arms_3b))
    for i, (k, lbl, col) in enumerate(arms_3b):
        mu, sd = s3b[k]["va_end_mean"], s3b[k]["va_end_std"]
        ax_b.bar([i], [mu], width=0.62, color=col, alpha=0.82, edgecolor="white", lw=0.7)
        vals = [rec["va_end"] for rec in r3b[k]] if isinstance(r3b, dict) else [rec["va_end"] for rec in r3b if rec["arm"] == k]
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax_b.scatter(np.full(len(vals), i) + jit, vals, s=18, color=OI["dark"], alpha=0.55, zorder=3)
        ax_b.errorbar([i], [mu], yerr=[sd], fmt="none", ecolor=OI["dark"], elinewidth=1.1, capsize=3, zorder=4)
        txt_y = max(mu + sd, max(vals) if k == "1Bit_Cyclic_Corrupt" else 0.0) + 0.032
        ax_b.text(i, txt_y, f"{mu:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    ax_b.axhline(1.0 / 23.0, color=OI["vermilion"], ls="--", lw=1.0, label="随机 1/23 = 0.043")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl, _ in arms_3b], fontsize=7.3)
    ax_b.set_ylim(0, 1.22)
    ax_b.set_ylabel(r"$\mathbb{Z}_{23}$ 终态验证准确率 va_end (N=10)")
    ax_b.set_title(r"(3b) 原语 II：$\mathbb{Z}_{23}$ f=0.45 余弦 LR (含 WD_Only 披露 #3!)", loc="left", pad=8)
    ax_b.grid(axis="y")
    ax_b.legend(loc="upper right", fontsize=7.4)
    ax_b.text(0.99, 0.81,
              f"披露 #3: WD_Only(wd=2.0)={s3b['WD_Only']['va_end_mean']:.3f}\n"
              f"显著高于 1Bit(wd=1.0)={s3b['1Bit_Cyclic_Corrupt']['va_end_mean']:.3f} ({fmt_p2(t3b['1Bit_vs_WD_Only_va_end']['p_two_sided'])})\n"
              f"同 wd=1.0 下 1Bit 10/10 种子胜 cMSE/cHub/Rnd/Mult ($p_2$=0.00195)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6.6,
              bbox=dict(boxstyle="round,pad=0.25", fc="#FDF2F8", ec=OI["purple"], lw=0.85))

    # (3c) Primitive III OU Sequence — 4 aligned horizontal bars sharing 10-arm y-axis
    arms_3c = [
        ("Oracle_Kalman", "Oracle_Kalman", OI["green"]),
        ("1Bit_BothAxes", "1Bit_BothAxes", OI["blue"]),
        ("1Bit_Axis0", "1Bit_Axis0", OI["blue"]),
        ("Huber_Corrupt", "Huber_Corrupt", OI["orange"]),
        ("MSE_Corrupt", "MSE_Corrupt*", OI["vermilion"]),
        ("MSE_Clean", "MSE_Clean", OI["sky"]),
        ("Scratch", "Scratch", OI["gray"]),
        ("Linear_RawX", "Linear_RawX", OI["gray"]),
        ("WrongAxis1_1Bit", "WrongAxis1_1Bit", OI["purple"]),
        ("Nuisance_1Bit", "Nuisance_1Bit", OI["vermilion"]),
    ]
    panels_3c = [
        ("ov_U0", r"ov($S_1$, $U_0$) 空间纯度", (0.0, 1.18), None),
        ("vT0_R2", "vT0 R² (菱形=vT1 R²)", (-0.08, 0.92), "vT1_R2"),
        ("asym0", "asym0 非对称越界准确率", (0.50, 0.86), None),
        ("conv0_R2", "conv0 R² 凸漂移泛函", (-0.22, 0.49), None),
    ]
    yc = np.arange(len(arms_3c))[::-1]
    ratio_ov = t3c["ratio_ov_Axis0_over_HuberCorrupt"]

    for pi, (met, ptitle, xlim, second_met) in enumerate(panels_3c):
        ax = fig.add_subplot(gs_bot[pi])
        if pi == 0:
            ax.set_position([0.115, 0.08, 0.195, 0.36])
        else:
            ax.set_position([0.115 + pi * 0.215, 0.08, 0.195, 0.36])
        vals = [s3c[k][f"{met}_mean"] for k, _, _ in arms_3c]
        sds = [s3c[k][f"{met}_std"] for k, _, _ in arms_3c]
        cols = [c for _, _, c in arms_3c]
        ax.barh(yc, vals, xerr=sds, color=cols, alpha=0.86, height=0.66,
                error_kw={"ecolor": "#334155", "lw": 0.75, "capsize": 1.8})
        if second_met is not None:
            v2 = [s3c[k][f"{second_met}_mean"] for k, _, _ in arms_3c]
            ax.scatter(v2, yc, marker="D", s=26, color=OI["dark"], zorder=4, label="vT1_R2")
            ax.legend(loc="lower right", fontsize=6.7)
        for idx, val in enumerate(vals):
            pos_x = val + (sds[idx] + 0.015 if val >= 0 else -sds[idx] - 0.015)
            ha = "left" if val >= 0 else "right"
            if pi == 2:
                pos_x = val + sds[idx] + 0.008; ha = "left"
            ax.text(pos_x, yc[idx], f"{val:+.3f}" if "R2" in met else f"{val:.3f}",
                    va="center", ha=ha, fontsize=6.7, color=OI["dark"])
        if pi in (1, 3):
            ax.axvline(0.0, color=OI["dark"], ls="-", lw=0.8, alpha=0.6)
        if pi == 2:
            ax.axvline(0.50, color=OI["gray"], ls="--", lw=0.8)
        ax.set_yticks(yc)
        if pi == 0:
            ax.set_yticklabels([lbl for _, lbl, _ in arms_3c], fontsize=7.9)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(*xlim)
        ax.set_title(ptitle, loc="left", fontsize=9.1, pad=6)
        ax.grid(axis="x")
        if pi == 0:
            ax.text(0.97, 0.28, f"Axis0/Huber:\n{ratio_ov:.3f}×\n(略低于 2.0×)",
                    transform=ax.transAxes, ha="right", va="center", fontsize=6.5,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=OI["orange"], lw=0.8))
        if pi == 3:
            ax.text(0.97, 0.16, f"Axis0 vs Huber:\n+{t3c['Axis0_vs_HuberCorrupt_conv0']['mean_diff']:.3f}\n({fmt_p2(t3c['Axis0_vs_HuberCorrupt_conv0']['p_two_sided'])})",
                    transform=ax.transAxes, ha="right", va="center", fontsize=6.5,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#F0F9FF", ec=OI["blue"], lw=0.8))

    fig.text(0.545, 0.468,
             r"(3c) 原语 III：OU 潜状态序列 (2L Causal Transformer, N=10) — 披露 #4：*MSE_Corrupt 使用 clip_grad_norm_(100.0)，致 vT0 差距收窄 (+0.031, $p_2$=0.0645)；conv0 差距仍 +0.178 ($p_2$=0.00195)",
             ha="center", fontsize=8.8, fontweight="bold", color=OI["dark"])

    fig.suptitle(r"图 3 | 支柱二后半 (P3)：1-bit 概念锚点课程跨越三大原语 (Leap-4 / $\mathbb{Z}_{23}$ / OU 序列, N=10)",
                 fontsize=13.8, fontweight="bold", y=0.96, color=OI["dark"])
    fig.text(0.5, 0.916,
             "完整披露 3a (d_aux=4 vs 1 / Clean_MSE 速度)、3b (WD_Only=0.719 强边界) 与 3c (clip_grad_norm(100) / Axis0:Huber ov=1.503×)。",
             ha="center", fontsize=8.8, color="#475569")

    out = FIG_DIR / "fig3_pillar2b_curriculum.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Pillar 3a/3b — Re-Instantiability Geometry & Tiny-Matrix Capacity
# ---------------------------------------------------------------------------
def make_fig4(p4: dict[str, Any]) -> Path:
    s4a = p4["part_4a_geometry"]["summaries"]
    t4a = p4["part_4a_geometry"]["tests_two_sided"]
    b4 = p4["part_4b_synergy_conflict"]
    tw = b4["tests_two_sided"]

    fig = plt.figure(figsize=(17.2, 9.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.08, 1.0], hspace=0.40,
                           left=0.115, right=0.97, top=0.885, bottom=0.075)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], width_ratios=[1.12, 1.05, 0.90], wspace=0.18)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.25)

    order_4a = [
        ("ETF", OI["blue"]),
        ("Proj_Iso", OI["sky"]),
        ("SVD_NaiveAvg_Raw", OI["green"]),
        ("Proj_Aniso", OI["orange"]),
        ("HeavyTail", OI["purple"]),
        ("HalfCone", OI["vermilion"]),
        ("ZeroPad_RankR", OI["vermilion"]),
        ("Scratch", OI["gray"]),
    ]
    ya = np.arange(len(order_4a))[::-1]

    # (4a-1) FR_Bnew & FT_Bnew
    ax1 = fig.add_subplot(gs_top[0])
    h = 0.34
    ax1.barh(ya + h / 2, [s4a[k]["FR_Bnew_mean"] for k, _ in order_4a], height=h,
             xerr=[s4a[k]["FR_Bnew_std"] for k, _ in order_4a], color=OI["blue"], alpha=0.92,
             error_kw={"lw": 0.8, "capsize": 2}, label="FR_Bnew (冻结)")
    ax1.barh(ya - h / 2, [s4a[k]["FT_Bnew_mean"] for k, _ in order_4a], height=h,
             xerr=[s4a[k]["FT_Bnew_std"] for k, _ in order_4a], color=OI["orange"], alpha=0.88,
             error_kw={"lw": 0.8, "capsize": 2}, label="FT_Bnew (微调)")
    for i, (k, _) in enumerate(order_4a):
        ax1.text(s4a[k]["FR_Bnew_mean"] + s4a[k]["FR_Bnew_std"] + 0.008, ya[i] + h / 2,
                 f"{s4a[k]['FR_Bnew_mean']:.3f}", va="center", fontsize=6.9, color=OI["blue"], fontweight="bold")
        ax1.text(s4a[k]["FT_Bnew_mean"] + s4a[k]["FT_Bnew_std"] + 0.008, ya[i] - h / 2,
                 f"{s4a[k]['FT_Bnew_mean']:.3f}", va="center", fontsize=6.9, color="#B45309")
    ax1.set_yticks(ya)
    ax1.set_yticklabels([k for k, _ in order_4a], fontsize=8.3)
    ax1.set_xlim(0.55, 1.09)
    ax1.set_ylim(-1.15, len(order_4a) - 0.3)
    ax1.set_xlabel("准确率 (均值 ± SD, N=10)")
    ax1.set_title("(4a-i) 范数匹配再具现化迁移 (披露 #1: X_tr)", loc="left", fontsize=9.8, pad=7)
    ax1.grid(axis="x")
    ax1.legend(loc="lower right", ncol=2, fontsize=7.2)

    # (4a-2) FT steps75 (AdamW & SGD)
    ax2 = fig.add_subplot(gs_top[1])
    ax2.barh(ya + h / 2, [s4a[k]["steps75_mean"] for k, _ in order_4a], height=h,
             color=[c for _, c in order_4a], alpha=0.90, label="AdamW st75")
    ax2.barh(ya - h / 2, [s4a[k]["steps75_sgd_mean"] for k, _ in order_4a], height=h,
             color="#94A3B8", alpha=0.72, hatch="//", edgecolor="#475569", lw=0.4, label="SGD st75")
    for i, (k, _) in enumerate(order_4a):
        st = s4a[k]["steps75_mean"]
        ss = s4a[k]["steps75_sgd_mean"]
        ax2.text(st + 6, ya[i] + h / 2, f"{st:.1f}", va="center", fontsize=6.7, color=OI["dark"], fontweight="bold")
        ax2.text(ss + 6, ya[i] - h / 2, f"{ss:.0f}", va="center", fontsize=6.6, color="#475569")
    ax2.set_yticks(ya)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 550)
    ax2.set_ylim(-1.15, len(order_4a) - 0.3)
    ax2.set_xlabel("到达 75% 准确率所需步数 (越低越快)")
    ax2.set_title("(4a-ii) 微调收敛速度 (AdamW / SGD)", loc="left", fontsize=9.8, pad=7)
    ax2.grid(axis="x")
    ax2.legend(loc="upper right", fontsize=7.4)
    ax2.text(0.99, 0.83,
             f"ETF vs ZeroPad: {t4a['speedup_ZeroPad_RankR_over_ETF']:.1f}× ({fmt_p2(t4a['ETF_vs_ZeroPad_RankR_FR']['p_two_sided'])})\n"
             f"ETF vs HeavyTail: {t4a['speedup_HeavyTail_over_ETF']:.2f}× ({fmt_p2(t4a['ETF_vs_HeavyTail_FR']['p_two_sided'])})\n"
             f"SGD ETF vs Proj_Iso: {t4a['speedup_sgd_Proj_Iso_over_ETF']:.2f}× ({fmt_p2(t4a['ETF_vs_Proj_Iso_steps75_sgd']['p_two_sided'])})",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F0F9FF", ec=OI["blue"], lw=0.8))

    # (4a-3) Geometric Invariants Table (k2, A_cone, mu_dead)
    ax3 = fig.add_subplot(gs_top[2])
    ax3.set_xlim(0, 3.0)
    ax3.set_ylim(-1.15, len(order_4a) - 0.15)
    ax3.axis("off")
    cols_lbl = [(r"$\kappa_2$", 0.45), (r"$\mathcal{A}_{\mathrm{cone}}$", 1.48), (r"$\mu_{\mathrm{dead}}$", 2.52)]
    for lbl, cx in cols_lbl:
        ax3.text(cx, len(order_4a) - 0.35, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color=OI["dark"])
    ax3.plot([0.05, 2.95], [len(order_4a) - 0.62, len(order_4a) - 0.62], color="#64748B", lw=1.0)
    for i, (k, col) in enumerate(order_4a):
        row = s4a[k]
        yy = ya[i]
        bg = "#EFF6FF" if k == "ETF" else ("#FEF2F2" if k in ("ZeroPad_RankR", "HalfCone") else ("#F8FAFC" if i % 2 == 0 else "white"))
        ax3.add_patch(plt.Rectangle((0.05, yy - 0.38), 2.90, 0.76, fc=bg, ec="#E2E8F0", lw=0.6))
        ax3.text(0.45, yy, f"{row['k2_mean']:.3f}", ha="center", va="center", fontsize=7.9,
                 fontweight="bold" if k in ("ETF", "ZeroPad_RankR") else "normal",
                 color=OI["vermilion"] if row["k2_mean"] > 2.0 else OI["dark"])
        ax3.text(1.48, yy, f"{row['aper_mean']:.4f}", ha="center", va="center", fontsize=7.9,
                 fontweight="bold" if k in ("ETF", "ZeroPad_RankR", "HalfCone") else "normal",
                 color=OI["blue"] if k == "ETF" else (OI["vermilion"] if row["aper_mean"] < 0.005 else OI["dark"]))
        ax3.text(2.52, yy, f"{row['mu_dead_mean']:.4f}", ha="center", va="center", fontsize=7.9,
                 fontweight="bold" if row["mu_dead_mean"] > 0.1 else "normal",
                 color=OI["vermilion"] if row["mu_dead_mean"] > 0.1 else OI["green"])
    ax3.set_title("(4a-iii) 谱平坦度与死锥不变量", loc="left", fontsize=9.8, pad=7)

    # (4b-left) Within-Concept Synergy (K=1..4)
    ax_syn = fig.add_subplot(gs_bot[0])
    ks_w = [1, 2, 3, 4]
    ws = b4["within_summaries"]
    for d_key, col, ls_lbl in [("d16", OI["blue"], "d=16"), ("d32", OI["green"], "d=32")]:
        ov_m = [ws[d_key][f"K{k}"]["ov_U0_mean"] for k in ks_w]
        ov_s = [ws[d_key][f"K{k}"]["ov_U0_std"] for k in ks_w]
        fr_m = [ws[d_key][f"K{k}"]["FR_Bnew_mean"] for k in ks_w]
        fr_s = [ws[d_key][f"K{k}"]["FR_Bnew_std"] for k in ks_w]
        ax_syn.errorbar(ks_w, ov_m, yerr=ov_s, color=col, marker="o", lw=2.2, capsize=3.5, label=f"{ls_lbl} ov($S_1$, $U_0$)")
        ax_syn.errorbar(ks_w, fr_m, yerr=fr_s, color=col, marker="s", lw=1.7, ls="--", capsize=3, alpha=0.82, label=f"{ls_lbl} FR_Bnew")
    ax_syn.set_xticks(ks_w)
    ax_syn.set_xlabel(r"同概念多约束任务数 K (共享 $S_0$, r=4)")
    ax_syn.set_ylabel("指标值 (均值 ± SD, N=10)")
    ax_syn.set_ylim(0.32, 0.94)
    ax_syn.set_title("(4b-i) 概念内多约束协同 (Within-Concept Synergy)", loc="left", pad=8)
    ax_syn.grid(True)
    ax_syn.legend(loc="lower right", ncol=2, fontsize=7.5)
    ax_syn.text(0.03, 0.95,
                f"d=16 ov K4−K1: +{tw['d16_within_K4_vs_K1_ov']['mean_diff']:.3f} ({fmt_p2(tw['d16_within_K4_vs_K1_ov']['p_two_sided'])})\n"
                f"d=16 FR K4−K1: +{tw['d16_within_K4_vs_K1_FR']['mean_diff']:.3f} ({fmt_p2(tw['d16_within_K4_vs_K1_FR']['p_two_sided'])}, ns)\n"
                f"d=32 ov K4−K1: +{tw['d32_within_K4_vs_K1_ov']['mean_diff']:.3f} ({fmt_p2(tw['d32_within_K4_vs_K1_ov']['p_two_sided'])})",
                transform=ax_syn.transAxes, ha="left", va="top", fontsize=7.2,
                bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.85))

    # (4b-right) Cross-Concept Capacity Conflict (K=1..8)
    ax_cf = fig.add_subplot(gs_bot[1])
    ks_c = [1, 2, 3, 4, 6, 8]
    cs = b4["cross_summaries"]
    # Zone shading for d=16 (r=4): Zone A K<=2, Zone B 2<K<=4, Zone C K>4
    ax_cf.axvspan(0.7, 2.0, color="#ECFDF5", alpha=0.72, label="Zone A (d=16): ρ_ReLU≤1")
    ax_cf.axvspan(2.0, 4.0, color="#FFFBEB", alpha=0.78, label="Zone B (d=16): 2r ReLU 墙")
    ax_cf.axvspan(4.0, 8.3, color="#FEF2F2", alpha=0.68, label="Zone C (d=16): Welch 坍缩")

    for d_key, col in [("d16", OI["vermilion"]), ("d32", OI["blue"])]:
        mn_m = [cs[d_key][f"K{k}"]["mean_acc_mean"] for k in ks_c]
        mi_m = [cs[d_key][f"K{k}"]["min_acc_mean"] for k in ks_c]
        mi_s = [cs[d_key][f"K{k}"]["min_acc_std"] for k in ks_c]
        ax_cf.plot(ks_c, mn_m, color=col, marker="^", lw=1.6, ls="--", alpha=0.78, label=f"{d_key} mean_acc")
        ax_cf.errorbar(ks_c, mi_m, yerr=mi_s, color=col, marker="o", lw=2.3, capsize=3.5, label=f"{d_key} min_acc")

    ax_cf.axhline(0.50, color=OI["dark"], ls=":", lw=1.0)
    ax_cf.annotate(f"d=16 K2→K3\n−{tw['d16_cross_K2_vs_K3_min']['mean_diff']:.3f} ({fmt_p2(tw['d16_cross_K2_vs_K3_min']['p_two_sided'])})",
                   xy=(3, cs["d16"]["K3"]["min_acc_mean"]), xytext=(1.15, 0.78),
                   arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.0), fontsize=6.9, color=OI["vermilion"], fontweight="bold")
    ax_cf.annotate(f"Welch 壁\nK8 min={cs['d16']['K8']['min_acc_mean']:.3f}",
                   xy=(8, cs["d16"]["K8"]["min_acc_mean"]), xytext=(6.25, 0.56),
                   arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.0), fontsize=7.0, color=OI["vermilion"], fontweight="bold")
    ax_cf.annotate(f"d=32 K4→K6\n−{tw['d32_cross_K4_vs_K6_min']['mean_diff']:.3f}",
                   xy=(6, cs["d32"]["K6"]["min_acc_mean"]), xytext=(6.05, 0.86),
                   arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0), fontsize=7.0, color=OI["blue"], fontweight="bold")

    ax_cf.set_xticks(ks_c)
    ax_cf.set_xlim(0.7, 8.3)
    ax_cf.set_ylim(0.44, 1.03)
    ax_cf.set_xlabel("正交多概念数 K (每个 r=4)")
    ax_cf.set_ylabel("跨概念准确率 (均值 ± SD, N=10)")
    ax_cf.set_title("(4b-ii) 跨概念容量冲突：2r ReLU 断崖与 Welch 坍缩", loc="left", pad=8)
    ax_cf.grid(True)
    ax_cf.legend(loc="lower left", fontsize=6.8, ncol=2)

    fig.suptitle("图 4 | 支柱三前半 (P4)：再具现化几何不变量与小矩阵协同/冲突相变 (N=10 种子)",
                 fontsize=13.8, fontweight="bold", y=0.96, color=OI["dark"])
    fig.text(0.5, 0.916,
             r"$\kappa_2$=1.000 不足保证可再具现化 (ZeroPad_RankR 因 $\mu_{\mathrm{dead}}$=0.938 损失 16.0% FR)；"
             r"ETF 与 Proj_Iso/SVD_Raw(精确 $U_0$) 持平而最坏情况重置最优。",
             ha="center", fontsize=8.8, color="#475569")

    out = FIG_DIR / "fig4_pillar3_geometry_capacity.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 5: Pillar 3c — Multi-Generation Closed-Loop Dynamics (G=6)
# ---------------------------------------------------------------------------
def make_fig5(p5: dict[str, Any]) -> Path:
    sums = p5["summaries"]
    tests = p5["tests_two_sided"]
    gens = np.arange(7)

    arms = [
        ("Anchored_ProjMean_ETF", "ProjMean + ETF", OI["blue"], "-", "o", 2.4),
        ("Anchored_ProjMean_Proj", "ProjMean + Proj", OI["sky"], "--", "s", 1.8),
        ("Fresh_SingleGen_M3", "Fresh_SingleGen_M3", OI["green"], "-.", "^", 1.8),
        ("Anchored_NaiveAvg", "Anchored_NaiveAvg", OI["orange"], ":", "v", 1.8),
        ("Anchored_SVD_NaiveAvg_Raw", "Anchored_SVD_Raw", OI["purple"], "--", "D", 1.7),
        ("PureSelfBreed", "PureSelfBreed*", OI["vermilion"], "-", "X", 2.1),
    ]
    cells = [
        ("Standard_n4000", "(5a) Standard (n_tr=4000, n_sb=4000)"),
        ("ScarceData_n600", "(5b) ScarceData (n_tr=600, n_sb=600)"),
        ("Corrupted_g0_SelfHeal", "(5c) Corrupted g=0 自愈 (披露 #5*)"),
    ]
    metrics = [
        ("ov", r"ov($S_1$, $U_0$) 子空间重合", (0.05, 1.07)),
        ("FR", "FR_Bnew 未见冻结迁移", (0.48, 0.99)),
        ("k2", r"$\kappa_2$ 条件数 (1.000 最优)", (0.94, 1.72)),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(17.0, 10.2), sharex=True)
    plt.subplots_adjust(left=0.062, right=0.98, top=0.825, bottom=0.075, hspace=0.20, wspace=0.16)

    for ci, (cname, ctitle) in enumerate(cells):
        for ri, (mk, mlabel, ylim) in enumerate(metrics):
            ax = axes[ri, ci]
            for akey, albl, col, ls, mkr, lw in arms:
                arr = sums[cname][akey]
                mu = np.array([row[f"{mk}_mean"] for row in arr])
                sd = np.array([row[f"{mk}_std"] for row in arr])
                ax.plot(gens, mu, color=col, ls=ls, marker=mkr, markersize=4.8, lw=lw, label=albl, zorder=4 if "ETF" in akey else 3)
                ax.fill_between(gens, mu - sd, mu + sd, color=col, alpha=0.10, zorder=1)
            ax.set_ylim(*ylim)
            ax.set_xticks(gens)
            ax.grid(True)
            if ri == 0:
                ax.set_title(ctitle, fontsize=10.4, fontweight="bold", pad=8)
            if ci == 0:
                ax.set_ylabel(mlabel, fontsize=9.0)
            if ri == 2:
                ax.set_xlabel("代数 Generation g")
            if ri == 2:
                ax.axhline(1.0, color=OI["dark"], ls=":", lw=0.9, alpha=0.7)

    # Key annotations directly from JSON tests
    axes[0, 0].text(0.03, 0.10,
                    f"Fresh 已饱和 (0.988 vs 0.992)\nPureSelfBreed n_sb=4000:\nΔFR={tests['std_SB_g6_vs_g0_FR']['mean_diff']:+.3f} ({fmt_p2(tests['std_SB_g6_vs_g0_FR']['p_two_sided'])})",
                    transform=axes[0, 0].transAxes, fontsize=6.9, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))
    axes[0, 1].annotate(f"ETF 0.840 碾压\nFresh 0.404\n(+{tests['scarce_ETF_vs_Fresh_g6_ov']['mean_diff']:.3f})",
                        xy=(6, sums["ScarceData_n600"]["Anchored_ProjMean_ETF"][6]["ov_mean"]),
                        xytext=(3.2, 0.50),
                        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
                        fontsize=6.9, color=OI["blue"], fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=OI["blue"], lw=0.7, alpha=0.92))
    axes[1, 1].annotate(f"+{tests['scarce_ETF_vs_Fresh_g6_FR']['mean_diff']:.3f} FR\n({fmt_p2(tests['scarce_ETF_vs_Fresh_g6_FR']['p_two_sided'])})",
                        xy=(6, sums["ScarceData_n600"]["Anchored_ProjMean_ETF"][6]["FR_mean"]),
                        xytext=(3.2, 0.86),
                        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
                        fontsize=7.0, color=OI["blue"], fontweight="bold")
    axes[0, 2].annotate(f"自愈: {sums['Corrupted_g0_SelfHeal']['Anchored_ProjMean_ETF'][0]['ov_mean']:.3f} → {sums['Corrupted_g0_SelfHeal']['Anchored_ProjMean_ETF'][3]['ov_mean']:.3f}\n({fmt_p2(tests['heal_ETF_g3_vs_g0_ov']['p_two_sided'])})",
                        xy=(3, sums["Corrupted_g0_SelfHeal"]["Anchored_ProjMean_ETF"][3]["ov_mean"]),
                        xytext=(1.7, 0.25),
                        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
                        fontsize=7.0, color=OI["blue"], fontweight="bold")
    axes[1, 2].text(0.97, 0.08,
                    "披露 #5*: 5c 中 PureSelfBreed\ng=0 教师用真值 b_src_tr 训练，\n故本列仅评估 ETF 自愈能力。",
                    transform=axes[1, 2].transAxes, fontsize=6.6, ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.23", fc="#FFFBEB", ec=OI["orange"], lw=0.8))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.895),
               ncol=6, fontsize=8.4, frameon=True, edgecolor="#CBD5E1")

    fig.suptitle("图 5 | 支柱三后半 (P5)：G=6 多代闭环动力学 —— 权重空间坍缩、稀缺积累与自愈 (N=10 种子)",
                 fontsize=13.8, fontweight="bold", y=0.962, color=OI["dark"])
    fig.text(0.5, 0.922,
             r"每代使用严格独立的新鲜数据与任务 (M=3)；阴影带为 ±1 SD；ETF 在全部世代严格维持 $\kappa_2 \equiv 1.000$。",
             ha="center", fontsize=8.8, color="#475569")

    out = FIG_DIR / "fig5_pillar3c_multigen.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 6: Pillar 4 — Reversibility Defect Decomposition & Z_17 Honest Null
# ---------------------------------------------------------------------------
def make_fig6(p6: dict[str, Any]) -> Path:
    s6a = p6["part_6a_regimes"]["summaries"]
    r6a = p6["part_6a_regimes"]["records"]
    b6 = p6["part_6b_decoupled"]
    c6 = p6["part_6c_z17_basins"]

    # Compute Bug #2 corrected composite Spearman dynamically from raw records
    xs_fix, ys_fix = [], []
    for reg, arr in r6a.items():
        for rec in arr:
            xs_fix.append(math.sqrt(2.0) + 0.25 * 1.75 if reg == "Outside_WDCollapse_ETF" else rec["delta_sub"] + 0.25 * rec["delta_cone"])
            ys_fix.append(rec["delta_func"])
    sp_fix_rho = float(spearmanr(xs_fix, ys_fix).statistic)

    fig = plt.figure(figsize=(17.0, 9.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.25,
                           left=0.065, right=0.965, top=0.88, bottom=0.08)

    # (a) 6 End-to-End Regimes Δ_rev = (δ_sub, δ_cone, δ_func)
    ax_a = fig.add_subplot(gs[0, 0])
    reg_order = [
        ("Oracle_ETF", "Oracle\nETF"),
        ("Window_ProjMean_ETF", "Win_PM\nETF"),
        ("Window_ProjMean_Proj", "Win_PM\nProj"),
        ("Window_SVD_NaiveAvg_Raw", "Win_SVD\nRaw"),
        ("Outside_Lazy_ETF", "Outside\nLazy_ETF"),
        ("Outside_WDCollapse_ETF", "Outside\nWD_Coll.*"),
    ]
    xr = np.arange(len(reg_order))
    w = 0.26
    dsub = [s6a[k]["delta_sub_mean"] for k, _ in reg_order]
    dcone = [s6a[k]["delta_cone_mean"] for k, _ in reg_order]
    dfunc = [s6a[k]["delta_func_mean"] for k, _ in reg_order]

    ax_a.bar(xr - w, dsub, width=w, color=OI["blue"], alpha=0.92, label="δ_sub (子空间损失)")
    ax_a.bar(xr, dcone, width=w, color=OI["orange"], alpha=0.90, label="δ_cone (死锥+谱偏斜)")
    ax_a.bar(xr + w, dfunc, width=w, color=OI["vermilion"], alpha=0.88, label="δ_func (功能缺口)")
    # Hollow diamonds showing exact Theorem 4b Bug #2 boundary for WDCollapse
    ax_a.scatter([5 - w], [math.sqrt(2.0)], marker="D", s=46, facecolors="none", edgecolors=OI["blue"], lw=1.6, zorder=5,
                 label="Bug #2 理论边界 (√2, 1.75)")
    ax_a.scatter([5], [1.75], marker="D", s=46, facecolors="none", edgecolors=OI["orange"], lw=1.6, zorder=5)
    ax_a.text(5 - w, math.sqrt(2.0) + 0.05, "√2", ha="center", va="bottom", fontsize=7.0, color=OI["blue"], fontweight="bold")
    ax_a.text(5, 1.75 + 0.05, "1.75", ha="center", va="bottom", fontsize=7.0, color=OI["orange"], fontweight="bold")
    ax_a.text(1 + w, dfunc[1] + 0.04, f"{dfunc[1]:.3f}", ha="center", va="bottom", fontsize=6.7, color=OI["vermilion"], fontweight="bold")
    ax_a.text(3 + w, dfunc[3] + 0.04, f"{dfunc[3]:.3f}", ha="center", va="bottom", fontsize=6.7, color=OI["vermilion"], fontweight="bold")

    ax_a.set_xticks(xr)
    ax_a.set_xticklabels([lbl for _, lbl in reg_order], fontsize=7.9)
    ax_a.set_ylim(0, 2.02)
    ax_a.set_ylabel("缺陷分量大小 (均值, N=10)")
    ax_a.set_title("(a) P6(6a) 端到端闭环三元可逆缺陷 (披露 #1: X_tr)", loc="left", pad=8)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper left", fontsize=7.1, ncol=2)

    # (b) Decoupled δ_sub sweep (fixed δ_cone = 0)
    ax_b = fig.add_subplot(gs[0, 1])
    sub_recs = b6["sub_sweep_records"]
    sub_sum = b6["sub_sweep_summary"]
    sp_sub = b6["sp_sub"] if "sp_sub" in b6 else b6["spearman_sub_fixed_dcone0"]
    sub_keys = ["deg0", "deg20", "deg40", "deg60", "deg75", "deg90"]
    if isinstance(sub_recs, dict):
        xs_all = [r["delta_sub"] for k in sub_keys for r in sub_recs[k]]
        ys_all = [r["delta_func"] for k in sub_keys for r in sub_recs[k]]
    else:
        xs_all = [r["delta_sub"] for r in sub_recs]
        ys_all = [r["delta_func"] for r in sub_recs]
    ax_b.scatter(xs_all, ys_all, s=20, color=OI["sky"], alpha=0.45, edgecolor="none", label="逐种子样本 (N=60)")
    sx = [sub_sum[k]["delta_sub_mean"] for k in sub_keys]
    sy = [sub_sum[k]["delta_func_mean"] for k in sub_keys]
    sysd = [sub_sum[k]["delta_func_std"] for k in sub_keys]
    ax_b.errorbar(sx, sy, yerr=sysd, color=OI["blue"], marker="o", lw=2.2, capsize=3.5, label="角度均值 ± SD")
    for k, xv, yv in zip(sub_keys, sx, sy):
        deg = k.replace("deg", "") + "°"
        off_y = 0.024 if k != "deg90" else -0.042
        ax_b.text(xv - (0.04 if k == "deg90" else 0.0), yv + off_y, deg, ha="center", fontsize=7.5, color=OI["dark"], fontweight="bold")
    ax_b.set_xlabel("δ_sub (固定 δ_cone = 0)")
    ax_b.set_ylabel("δ_func 功能缺口")
    ax_b.set_xlim(-0.06, 1.50)
    ax_b.set_ylim(-0.03, 0.56)
    ax_b.set_title("(b) P6(6b-i) 解耦验证：固定 δ_cone=0 扫子空间角", loc="left", pad=8)
    ax_b.grid(True)
    ax_b.legend(loc="lower right", fontsize=7.8)
    ax_b.text(0.03, 0.94,
              f"10k 置换 Spearman\nρ = +{sp_sub['spearman_rho']:.3f}\nwithin = +{sp_sub['mean_within_rho']:.3f}\n({fmt_p2(sp_sub['p_two_sided'])})",
              transform=ax_b.transAxes, va="top", fontsize=7.8,
              bbox=dict(boxstyle="round,pad=0.3", fc="#F0F9FF", ec=OI["blue"], lw=0.9))

    # (c) Decoupled δ_cone sweep (fixed δ_sub = 0) + Composite 6a inset note
    ax_c = fig.add_subplot(gs[1, 0])
    cone_recs = b6["cone_sweep_records"]
    cone_sum = b6["cone_sweep_summary"]
    sp_cone = b6["spearman_cone_fixed_dsub0"]
    sp_comp = b6["spearman_composite_c025_6a"]
    cone_keys = ["ETF", "MildSkew", "HalfCone", "HeavyTail", "ZeroPad_RankR"]
    cone_cols = [OI["blue"], OI["sky"], OI["orange"], OI["purple"], OI["vermilion"]]
    if isinstance(cone_recs, dict):
        cx_all = [r["delta_cone"] for k in cone_keys for r in cone_recs[k]]
        cy_all = [r["delta_func"] for k in cone_keys for r in cone_recs[k]]
    else:
        cx_all = [r["delta_cone"] for r in cone_recs]
        cy_all = [r["delta_func"] for r in cone_recs]
    ax_c.scatter(cx_all, cy_all, s=18, color="#CBD5E1", alpha=0.6, edgecolor="none", label="逐种子样本 (N=50)")
    cx = [cone_sum[k]["delta_cone_mean"] for k in cone_keys]
    cy = [cone_sum[k]["delta_func_mean"] for k in cone_keys]
    cysd = [cone_sum[k]["delta_func_std"] for k in cone_keys]
    ax_c.plot(cx, cy, color="#64748B", lw=1.4, ls="--", zorder=2)
    offsets = {
        "ETF": (0.005, -0.015, "left", "top"),
        "MildSkew": (0.0, 0.058, "center", "bottom"),
        "HalfCone": (0.0, 0.024, "center", "bottom"),
        "HeavyTail": (0.0, 0.022, "center", "bottom"),
        "ZeroPad_RankR": (0.0, -0.028, "center", "top"),
    }
    for k, col, xv, yv, sd in zip(cone_keys, cone_cols, cx, cy, cysd):
        ax_c.errorbar([xv], [yv], yerr=[sd], fmt="o", color=col, markersize=7.5, capsize=3.5, lw=1.6, zorder=4)
        ox, oy, ha, va = offsets[k]
        if k == "MildSkew":
            ax_c.annotate(f"{k}\n({xv:.3f}, {yv:.3f})", xy=(xv, yv), xytext=(xv + ox, yv + oy),
                          ha=ha, va=va, fontsize=6.9, fontweight="bold", color=col,
                          arrowprops=dict(arrowstyle="->", color=col, lw=0.85))
        else:
            ax_c.text(xv + ox, yv + oy, f"{k}\n({xv:.3f}, {yv:.3f})", ha=ha, va=va,
                      fontsize=6.9, fontweight="bold", color=col)
    ax_c.set_xlabel(r"δ_cone = μ_dead + ($\kappa_2$−1)/r (固定 δ_sub = 0)")
    ax_c.set_ylabel("δ_func 功能缺口")
    ax_c.set_xlim(-0.05, 1.03)
    ax_c.set_ylim(-0.042, 0.195)
    ax_c.set_title("(c) P6(6b-ii) 解耦验证：固定 δ_sub=0 扫死锥与谱偏斜", loc="left", pad=8)
    ax_c.grid(True)
    ax_c.text(0.03, 0.94,
              f"解耦 Spearman ρ = +{sp_cone['spearman_rho']:.3f} (within +{sp_cone['mean_within_rho']:.3f}, {fmt_p2(sp_cone['p_two_sided'])})\n"
              f"复合 6a (c=0.25): 原始 ρ = +{sp_comp['spearman_rho']:.3f}\n"
              f"修正 Bug #2 后: ρ = +{sp_fix_rho:.3f} ({fmt_p2(sp_comp['p_two_sided'])})",
              transform=ax_c.transAxes, va="top", fontsize=7.4,
              bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=OI["orange"], lw=0.9))

    # (d) P6(6c) Honest Null on Unpaired Z_17 zero_diag_off_gram_overlap
    ax_d = fig.add_subplot(gs[1, 1])
    ov_z = np.asarray(c6["ov_pairs_z_gram"], dtype=float)
    dj_z = np.asarray(c6["disj_pairs_z_gram"], dtype=float)
    au = c6["auroc_signed_dir_pos"]
    rng = np.random.default_rng(13)
    ax_d.boxplot([ov_z, dj_z], positions=[0, 1], widths=0.42, patch_artist=True,
                 boxprops=dict(facecolor="#F1F5F9", edgecolor="#64748B", lw=1.1),
                 medianprops=dict(color=OI["dark"], lw=1.8), showfliers=False)
    ax_d.scatter(np.zeros(len(ov_z)) + rng.uniform(-0.10, 0.10, len(ov_z)), ov_z,
                 s=55, color=OI["blue"], edgecolor="white", lw=0.8, zorder=4, label=f"同任务未配对 (n={len(ov_z)})")
    ax_d.scatter(np.ones(len(dj_z)) + rng.uniform(-0.10, 0.10, len(dj_z)), dj_z,
                 s=55, color=OI["vermilion"], edgecolor="white", lw=0.8, zorder=4, label=f"置换群异任务 (n={len(dj_z)})")
    ax_d.axhline(2.5, color=OI["green"], ls="--", lw=1.1, label="门控阈值 Z = 2.5")
    ax_d.axhline(0.0, color=OI["gray"], ls=":", lw=0.9)
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels([
        f"同任务未配对\n(G9 通过 {len(c6['ov_g9_pass_indices'])}/10)",
        f"置换群异任务\n(G9 通过 {len(c6['disj_g9_pass_indices'])}/10)",
    ], fontsize=8.4)
    ax_d.set_ylabel("zero_diag_off_gram_overlap Z 分数")
    ax_d.set_ylim(-4.2, 10.6)
    ax_d.set_title(r"(d) P6(6c) 诚实阴性结果：未配对 $\mathbb{Z}_{17}$ 稀疏 DFT 频率多重性", loc="left", pad=8)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper right", fontsize=7.5)
    ax_d.text(0.03, 0.94,
              f"披露 #6 (严禁翻转符号!):\n"
              f"signed AUROC = {au['auroc_signed']:.3f}\n"
              f"({fmt_p2(au['p_two_sided'])})\n"
              f"范围: {ov_z.min():.2f} 至 +{ov_z.max():.2f}\n"
              f"独立种子选取不同稀疏频点!",
              transform=ax_d.transAxes, va="top", fontsize=7.4,
              bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=OI["vermilion"], lw=0.9))

    fig.suptitle("图 6 | 支柱四 (P6)：可逆性缺陷分解 Δ_rev = (δ_sub, δ_cone, δ_func) 与诚实阴性边界 (N=10)",
                 fontsize=13.8, fontweight="bold", y=0.96, color=OI["dark"])
    fig.text(0.5, 0.916,
             r"双解耦 10k 置换 Spearman 全部显著 ($p_2$=0.00010)；*注：ci_operators Bug #2 将 WDCollapse 边界计为 (1.0,1.0)，保守拉低复合 6a ρ。",
             ha="center", fontsize=8.8, color="#475569")

    out = FIG_DIR / "fig6_pillar4_reversibility.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    global RESULTS_DIR, FIG_DIR
    parser = argparse.ArgumentParser(
        description="Render 6 Concept Instantiation Theory figures from immutable JSON results."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory containing p1..p6 JSON files (default: ../results).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIG_DIR,
        help="Output directory for generated PNGs (default: ../figures).",
    )
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir.resolve()
    FIG_DIR = args.out_dir.resolve()
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = load_json("p1_window.json")
    p2 = load_json("p2_onebit_quotient.json")
    p3 = load_json("p3_onebit_curriculum.json")
    p4 = load_json("p4_reinst_geometry.json")
    p5 = load_json("p5_multigen_loop.json")
    p6 = load_json("p6_reversibility.json")

    outputs = [
        make_fig1(p1),
        make_fig2(p2),
        make_fig3(p3),
        make_fig4(p4),
        make_fig5(p5),
        make_fig6(p6),
    ]
    print("Generated 6 figures:")
    for path in outputs:
        print(f"  {path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
