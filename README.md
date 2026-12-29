# Small-Matrix Weight Physics (`small_matrix_rmt`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER.md)

**Why do tiny neural networks look like random noise the smarter and more compressed they get — and how can you inspect or reuse their weights with zero data?**

> **Navigation:** [English Research Paper (`PAPER.md`)](PAPER.md) · [中文研究论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [中文说明 (`README_ZH.md`)](README_ZH.md) · [Transparent Pre-Registered Audit & Falsification Ledger (`AUDIT_LOG.md`)](AUDIT_LOG.md)

> [!NOTE]
> **Attribution / Scope:** The core conjecture and structural design were proposed by the human author. Proofs, experiments, and audit-log entries were generated with AI assistance and are included for reproducibility. The author cannot independently explain every proof step; readers are encouraged to verify via the provided scripts and [`AUDIT_LOG.md`](AUDIT_LOG.md). This repository is a public record of an AI-assisted conjecture → proof → experiment workflow, not a claim of peer-reviewed correctness.

---

## The Paradox in 15 Seconds

Classic single-layer weight-health metrics (like HTSR / WeightWatcher) expect heavy-tailed singular-value spikes, assuming wide layers and one feature per direction. In tiny layers (`16×16`, `32×32`), packing more features into fewer dimensions forces singular values **flatter** toward random white noise — while scrambling cross-layer wiring destroys accuracy to chance without changing any single layer's spectrum.

**What this repo gives you:**

| Who is this for / Use case | What you get |
| :--- | :--- |
| **Data-free checkpoint health check (`small_matrix_rmt`)** | Inspect tiny or compressed PyTorch MLPs, ResMLPs, and small Transformers in ~50 ms with zero data; catch broken cross-layer permutations, rotated nonlinear coordinate frames, and (on plain feedforward MLPs) random-label memorizers even when single-layer spectra look flat. |
| **Pre-transfer gate & layer-reset guidance** | Compare two independently trained source checkpoints with zero target data (`Z_core`) to reject unrelated or memorized models `97.1%` of the time (vs. `0%` for blindly keeping layer 1), and reset late over-specialized layers cleanly. |
| **Unspun, pre-registered deep-learning physics** | 6 laws tested across 4 modern small-architecture families (ReLU/Biased ReLU/GELU/SiLU, deep 4L–5L MLPs, Pre-RMSNorm ResMLPs, 2-layer Transformers), with all 19 pre-registered criteria openly scored (`2` corroborated, `1` outcome A, `7` partial, `9` refuted — every failure & sign inversion reported). |

![Data-free small-matrix diagnostics vs. classic HTSR](figures/fig3_continuous_fusion_and_memorizer.png)

*On held-out `16×16` and `32×32` pools, the null-calibrated `S_struct` score separates intact folded circuits from noise, weak models, broken wiring, and spoofs far better than single-layer HTSR; weakest-link `Z_align_min` catches single broken hidden interfaces across deep nets; and signed cross-layer alignment separates feedforward generalizers from random-label memorizers even under non-zero linear correlation.*

---

## Install & Try in 30 Seconds

Requires Python `3.9+` and `setuptools>=77.0.3` (PEP 639 license metadata). Install the core package (or include `.[figures]` to regenerate plots):

```bash
pip install -e .
# Optional: include matplotlib for scripts/generate_figures.py
pip install -e ".[figures]"
```

```python
import small_matrix_rmt as smr

mlp = smr.SmallMLP([32, 32, 32, 1], activation="relu", bias=False)
diag = smr.diagnose_model(mlp, n_probes=2048, n_rot=16)
print({k: round(diag[k], 4) for k in ["S_struct", "m3_Z_align_min", "m4_F_NL", "m4_r_bend", "m4_Z_rot_joint_max"]})

# Note: n_rot applies only to MLPs; SmallTransformer fails closed on S_struct (missing p_rot, p_fold pillars).
trf = smr.SmallTransformer(vocab_size=17, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=1)
tdiag = smr.diagnose_model(trf, n_probes=512)
print({
    "attn_qk_kappa2": round(tdiag["attn_qk_kappa2_mean"], 4),
    "m3_Z_comp_max": round(tdiag["m3_Z_comp_max"], 4),
    "ffn_Z_min": round(tdiag["ffn_m3_Z_align_min"], 4),
    "m4_F_NL": round(tdiag["m4_F_NL"], 4),
    "S_struct_status": tdiag["S_struct_status"],
})
```

For **data-free transferability gating & Layer-$k$ reset** from two independently trained source checkpoints (`model_b1`, `model_b2`) with zero target data:

```python
import small_matrix_rmt as smr

# Replace with your trained (B1, B2) and PurifyCore checkpoints:
model_b1 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
model_b2 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
purified_model = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)

ov = smr.compute_concept_core_overlap(model_b1, model_b2)
null = smr.compute_self_contained_overlap_null(model_b1, model_b2, n_null=16)
pred = smr.predict_optimal_reset_layer(ov["C_core_per_layer"], null["null_mean_per_layer"], null["null_std_per_layer"])
reset_model = smr.apply_layer_k_reset(purified_model, k=pred["k_star_pred"], match_kaiming_norm=True)
print({"k_star_pred": pred["k_star_pred"], "z_core": [round(z, 2) for z in pred["z_core_per_layer"]]})
```

---

## Technical Details & Full Evidence (Expand to Read)

<details>
<summary><strong>The Six Laws — Full Theorems, Empirical Laws &amp; Refuted Boundaries (Click to expand)</strong></summary>

### Why Small-Matrix Weight Physics?

Classic single-layer spectral weight diagnostics (**HTSR** / **SETOL**) evaluate power-law tails $\rho(\lambda) \sim \lambda^{-\alpha}$ assuming wide matrices ($d \gg 100$) and orthogonal monosemantic features. At small matrix widths ($d \in \{16, 32\}$), single-layer HTSR suffers three fundamental failures:
1. **Superposition Flattening Inversion:** Packing $K > d$ superposed features into $d \times d$ weights drives frames toward the Welch bound and **flattens** single-layer singular spectra toward (or below) the white Wishart bulk.
2. **Gauge Vulnerability:** Single-layer singular values $\sigma_i(W_\ell)$ are broken by functional neuron rescaling $D_\ell \in \mathbb{R}_{>0}^{d_\ell}$ (ReLU) and head-wise invertible transforms $GL(d_h)$ (Transformers).
3. **Cross-Layer Blindness:** One-sided hidden permutations $\Pi_\ell$ and nonlinearity-breaking hidden orthogonal rotations $Q_\ell \in O(d_\ell)$ collapse test accuracy to chance while leaving every single-layer spectrum `100%` unchanged by construction.

`small_matrix_rmt` replaces brittle single-layer power-law fits with **exact architecture-matched symmetry quotients**, **exact finite-$N$ analytical nulls** (Wishart, $S_d$-QAP, Schur-Lemma Haar-$O(d)$ composition, Cho–Saul), a **null-calibrated continuous structural score `S_struct`** (with no parameters fitted to the evaluation pool and fail-closed missing-pillar handling), and a **data-free weight-space transferability & Layer-1 concept gate (`Z_core`)**.

### TL;DR — The Six Laws (Strictly Separating Theorems, Empirical Laws & Refuted Boundaries)

All AUROCs below use **strict pre-declared directional signs** (zero post-hoc sign flipping). Across 19 pre-registered criteria (10 Stage 2 + 9 Stage 3), exact verdicts are **`2 CORROBORATED`, `1 OUTCOME A`, `7 PARTIAL`, `9 REFUTED`** ([`AUDIT_LOG.md`](AUDIT_LOG.md)).

1. **Law 1 — Superposition–HTSR Spectral Flattening Paradox (Thms 1a–1b):** Exact ETF dispersion attenuation $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$ (vanishes iff $\operatorname{CV}^2(a) = o(K/d)$) and Wachter compression $\kappa_2(\tau) = 2 - \tau < 2$ ($\tau = d/K \in (0, 1)$, gap growing monotonically as $K/d \to 1^+$ and vanishing toward MP as $K/d \to \infty$). At fixed load $K = 3d$, increasing superposition pressure (lowering feature density $p_{\text{active}}$) flattens $\kappa_2(W_2)$ monotonically (`3.66 → 1.90` at $d=32$, $\rho = +0.970, p = 3.3\times 10^{-31}$) while *raising* $R^2$. *Boundaries:* Early-stopped wide routers and within-$K=96$ training trajectories ($\rho(\hat{\alpha}_{\text{Hill}}, R^2) = -0.570$) refute `C1`; on Transformers, `T2_ContSeq` is a `PR/d_h` null (`1.005× / 1.060×`) and `T1_Z17`'s `1.48× / 1.75×` normalized ratio has *smaller* absolute `PR` (`1.78 vs 2.40`).
2. **Law 2 — Decision-Boundary Folding Bifurcation & Dark-Knowledge Bandwidth (Props 2a–2b):** Identical 1-bit scalar-readout networks jump **$11.4\times\text{--}22.0\times$** in Jacobian bending rank $r_{\text{bend}}$ from linear ($\deg_\pm = 1$) to nonlinear ($\deg_\pm \ge 2$) tasks across ReLU, Biased ReLU, GELU, and SiLU (`P2`, `X1` `CORROBORATED`, $p \le 1.8\times 10^{-4}$). Consistent with the Data Processing Inequality, same-data 1-bit teacher distillation adds only `+0.3–1.1%` over fairly tuned scratch (`P3` `REFUTED`), while continuous dark knowledge adds `+1.7–3.9%`.
3. **Law 3 — Architecture-Matched Functional Symmetry Quotients (Thms 3a–3e):** Machine-precision (`< 4.5e-13`) canonical quotients and invariants across 4 modern families: Grounded Graph-Laplacian $\mathcal{B}$ (with zero-row active-bias folding) for ReLU/Biased ReLU ($\mathcal{G}_{\text{full}}$), un-balanced functional $\mathcal{M}_4$ for GELU/SiLU/Tanh ($\mathcal{G}_{\text{perm}}$), global $O(d)$ / $O(d-1)$ + 1-step block balancing for Pre-RMSNorm/Pre-LN ResMLPs, and bilinear head invariants $M_{QK}^{(h)} = W_Q^{(h)\top}W_K^{(h)}$, $M_{VO}^{(h)} = W_O^{(h)}W_V^{(h)}$ under $(GL(d_h)\times GL(d_h))^H$ + exact finite-$d$ Schur-Lemma Haar-$O(d)$ composition null $Z_{\text{comp}}$ for Transformers.
4. **Law 4 — Null-Calibrated Continuous Fusion `S_struct`, Weakest-Link `Z_align_min` & Feedforward Memorizer Separation (Prop 4):** Using 5 fixed analytical/Stage-2 constants (no evaluation-pool fitting, fail-closed when pillars are absent), `S_struct` achieves **AUROC `0.9985` ($d=16$, `F1=0.932`) and `1.0000` ($d=32$, `F1=0.985`, `0/10` `mixed_deg23` FN)** on held-out P5a seeds vs. best single-layer HTSR `0.701`. `Z_align_min` catches every valid interior $\Pi_\ell$ in 4L/5L MLPs at **`AUROC = 1.000`** (where `Z_align_max` drops to `0.330`). On **plain feedforward MLPs**, signed `|Z_align|` (`0.996–1.000`) and canonical path-norm (`1.000`, pre-declared $\text{Gen} < \text{Mem}$) separate generalizers from matched-WD memorizers even under non-zero linear correlation ($\rho_1 \in \{0.25, 0.45\}$) where `F_NL` fails. *Boundary:* Memorizer direction **inverts** on Pre-RMSNorm ResMLPs (raw `Z_comp = 0.000`) and `T2_ContSeq` Transformers (raw `Z_comp = 0.000`).
5. **Law 5 — Multi-Constraint Concept Instantiation $\leftrightarrow$ Extraction (Empirical Law 5):** Under strict label-level Joint-Bayes anti-leakage ($\le 0.55$), joint multi-constraint purification (`PurifyCore`) beats `nn.Linear`-norm-matched `Scratch`/`Memorizer` by **`+7.5%` to `+20.8%`** across MLPs, ResMLPs, and Transformers ($\Delta_{\text{spec}} = +7.0\text{--}27.6\%$), with **`≥ 12×` to `≥ 60×`** right-censored strictly above-chance speedup on $\mathbb{Z}_{17}$.
6. **Law 6 — Layer-Split Reset Dynamics & Data-Free Transferability Gating (Empirical Law 6a–6b / P7):** Extending classic early-general / late-specific transfer (Yosinski et al., 2014) to zero-correlated algorithmic constraints, **4 of 7 cells (all 4 deep MLPs) show statistically significant interior optima** (`+3.3%` to `+9.8%` over `Keep All`, surviving zero-leakage LOSO testing, $p \le 5.9\times 10^{-3}$), while **3 of 7** (ResMLP $p=0.064$, `T1_Z17` LOSO $p=0.77$, `T2_ContSeq` $p=0.625$) are inconclusive (`0/7` peaked at `Keep All`, exact no-effect null $P = 25/128 = 0.195$). Standardizing multi-instantiation overlap against a self-contained Proposition-4 input-rotation null acts as a **data-free transferability & Layer-1 concept gate** (`k_pred ∈ {0, 1}`): on positive tasks it trails constant `k = 1` (`66.5%` per-seed / `68.5%` median vs. `82.7%` oracle capture), but provides **`97.1%` rejection of orthogonal/memorizer negative controls** (vs. `0.0%` for constant `k = 1`) and a genuine stratified within-`(cell, layer)` permutation signal (`within-stratum ρ = +0.165, p_two = 0.0079`, 10,000 permutations).

</details>

<details>
<summary><strong>Headline Empirical Tables — Strict Pre-Declared Signed AUROCs &amp; Law 6 Benchmarks (Click to expand)</strong></summary>

### Cross-Architecture Invariance, Strict Signed Detection & Concept Transfer (`signed_audit_addendum.json`, `exp1..2_*.json`)

| Architecture ($d = 32$) | Symmetry Error | Surgical Detection: Strict Signed AUROC | Memorizer Sep: Strict Signed AUROC | `PurifyCore - Scratch` ($\Delta_{\text{spec}}$) |
| :--- | :---: | :--- | :--- | :---: |
| **Smooth GELU / SiLU (3L, `X1`)** | `2.5e-14` ($\mathcal{G}_{\text{perm}}$) | $\Pi_1, \Pi_2, Q_1$: **all `1.000`** | `|Za|`, `path`, `S`: **all `1.000`** | **`+15.8% / +15.8%`** (`+21.9% / +21.3%`) |
| **Biased ReLU (3L, `X1`)** | `2.5e-14` ($\mathcal{G}_{\text{full}}$) | $\Pi_1, \Pi_2, Q_1$: **all `1.000`** | `|Za|`, `path`, `S`: **all `1.000`** | **`+14.9%`** (`+20.5%`) |
| **Deep 4L & 5L ReLU/GELU (`X2`)** | `1.4–3.9e-14` | All 10 valid $\Pi_\ell$: **`1.000`** (`Z_min` vs `Z_max 0.33`); $Q_{1..3}$ `0.90–1.00`, `L5_relu Q4` `0.71` | `Z_min`: **`0.990–1.000`** *(L5 `path` inv: `0.03/0.00`)* | *(Layer-$k$ sweep below)* |
| **4-Blk Pre-RMSNorm ResMLP (`X3`)** | `2.9–5.8e-15` ($O(32)$) | `ResPerm` raw $Z_{\text{comp}}$: **`0.00 / 0.13 / 0.21` (inv)**, blk4 **`0.95`**; `BlkQ` `0.76–0.92` | **ALL INV:** `Z_comp` **`0.000`** *(v0.1.0 partial `S_struct` `0.210`; `None` in v0.1.1)* | **`+16.9%`** (`+24.0%`) |
| **2L Transformer `T1_Z17` (`X4`)** | `4.5e-13` / `7.1e-15` | `ResAttnFFN = FFN_Pi = 1.000`, `FFN_Q = 0.970`; **`HeadQK 0.500`**, **`HeadVO 0.645`** *(KILL)* | `Z_comp_max` **`1.000`**, `Z_min` `0.990` (`F_NL` `0.00`) | **`+20.8%`** (`+14.9%`) |
| **2L Transformer `T2_ContSeq` (`X4`)** | `4.1e-15` ($\mathcal{G}_{\text{Trans}}$) | `FFN_Q` `0.910`; `ResAttnFFN` `0.660` (best-of-9 `0.780`); **`FFN_Pi 0.615`**, **`HeadQK 0.500`**, **`HeadVO 0.555`** *(KILLs)* | **ALL INV:** `Z_comp_max` **`0.000`**, `Z_min` `0.160` | **`+7.5%`** (`+7.0%`) |
| **Held-Out P5a Pool (`C3`, `N=120`)** | `< 1e-14` | `S_struct`: **`0.9985` ($d=16$)** / **`1.0000` ($d=32$, `0/10` mixFN)** vs. HTSR `0.701` | Plain MLP ($\rho_1 \le 0.45$): `|Za|`, `path` **`0.996–1.000`** | `Z17_d32` **`≥ 30× / ≥ 60×`** censored speedup |

### Layer-Split Dynamics, LOSO Unbiased Tests & `Z_core` vs. Constant `k = 1` (`exp3_layer_split.json` & `signed_audit_addendum.json`, `P7`)

| Architecture–Task Cell | $k^*_{\text{emp}} / K$ | Per-Seed $k^*_{\text{pred}}$ | **LOSO Unbiased** vs. Keep All ($p$) | Oracle Capture (`Per-Seed` / `Med` / `Const k=1`) | Ctrl FP (Ortho / Mem) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4L ReLU MLP — Family A** | `2 / 3` *(tie `1`)* | `{1:10}` | **`+3.45%`** (`5.9e-3`) | `99.8% / 99.8% / 99.8%` | `0% / 0%` |
| **4L ReLU MLP — $\mathbb{Z}_{17}$** | **`1 / 3`** | `{1:10}` | **`+9.77%`** (`2.0e-3`) | `100.0% / 100.0% / 100.0%` | `10% / 0%` |
| **5L ReLU MLP — Family A** | **`1 / 4`** | `{1:10}` | **`+5.93%`** (`2.0e-3`) | `100.0% / 100.0% / 100.0%` | `0% / 0%` |
| **4L GELU MLP — Family A** | **`1 / 3`** | `{1:10}` | **`+3.34%`** (`2.0e-3`) | `100.0% / 100.0% / 100.0%` | `0% / 10%` |
| **4-Blk Pre-RMSNorm ResMLP** | `3 / 5` *(skip `.826`)* | `{0:4, 1:6}` | `+1.30%` (`6.4e-2`) | **`48.8%`** `/ 79.4% / 79.4%` | `0% / 0%` |
| **2L Transformer — `T1_Z17` / `T2`** | `1 / 5` · `4 / 5` | `{0:8,1:2}` · `{0:9,1:1}` | `-1.12%` (`.77`) · `+0.34%` (`.63`) | `16.5% / 0% / 100%` · `0.6% / 0% / -0.6%` | `0%/10%` · `0%/10%` |
| **Aggregate (7 Cells)** | `0/7` Keep All ($P=.195$) | `k ∈ {0,1}` only | **`4/7` pass LOSO** | **`66.5% / 68.5%`** vs **`82.7%`** | **`97.1%` rej** *(vs `0%`)* |

> **Scientific Honesty First:** Across all 19 pre-registered criteria (10 Stage 2 + 9 Stage 3), **`2` are `CORROBORATED`, `1` is `OUTCOME A`, `7` are `PARTIAL`, and `9` are strictly `REFUTED`** (Stage 3 alone: `1 CORROBORATED [X1]`, `4 PARTIAL [C2, C4, X2, P7]`, `4 REFUTED [C1, C3, X3, X4]`). Every single failure trigger, sign inversion, baseline comparison (`Const k=1`, `-layer_index`, stratified permutation `within-stratum ρ = +0.165, p_two = 0.0079`), and AI-assisted adversarial audit closure is documented transparently in [`AUDIT_LOG.md`](AUDIT_LOG.md).

</details>

<details>
<summary><strong>All 6 Publication Figures Gallery (Click to expand)</strong></summary>

| Figure | Description |
| :--- | :--- |
| ![Fig 1](figures/fig1_theory_and_1bit_bifurcation.png) | **Fig 1:** 1-Bit Bottleneck Phase Bifurcation across ReLU, Biased ReLU, GELU, and SiLU (`11.4×–22.0×` $r_{\text{bend}}$ jump). |
| ![Fig 2](figures/fig2_superposition_and_simpson_fix.png) | **Fig 2:** Superposition–HTSR Paradox: Fixed-$K=3d$ sparsity flattening ($\rho = +0.970$), Wachter curve + `C1` kill trigger, and Transformer `PR/d_h` vs. absolute `PR`. |
| ![Fig 3](figures/fig3_continuous_fusion_and_memorizer.png) | **Fig 3:** Null-calibrated `S_struct` (`0.9985 / 1.0000`), complete 14-interface `Z_align_min` (`1.000`), and strict signed $\rho_1 \in \{0.25, 0.45\}$ memorizer stress test. |
| ![Fig 4](figures/fig4_cross_architecture_matrix.png) | **Fig 4:** Cross-architecture symmetry invariance (`10^-15..10^-13`), strict signed detection/memorizer matrix (zero sign-flipping), `PurifyCore` transfer, and right-censored `≥` $\mathbb{Z}_{17}$ speedups. |
| ![Fig 5](figures/fig5_layer_split_depth_law.png) | **Fig 5:** Layer-Split Reset Dynamics (`4/7` LOSO-significant deep MLPs, `3/7` inconclusive, `0/7` Keep All, $P_{\text{null}} = 0.195$). |
| ![Fig 6](figures/fig6_datafree_kstar_prediction.png) | **Fig 6:** Data-free `Z_core` transferability gate vs. Constant `k = 1` & layer-index baselines (`97.1%` vs. `0.0%` control rejection; 10k stratified permutation `within-stratum ρ = +0.165, p_two = 0.0079`). |

</details>

---

## Reproducing Everything

Training scripts (`experiments/stage2/run_stage2.py`, `experiments/run_all.py`) require a CUDA GPU (tested on RTX 4080); optional strict determinism is available via `common.set_deterministic` / `--deterministic`.

```bash
# 1. Install editable package (with optional matplotlib for figures) and run all 19 unit tests (~1.34s)
pip install -e ".[figures]"
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Check ported Stage 2 scripts (compile/import verified; archival baseline in results/stage2_baseline_scorecard.json)
python experiments/stage2/run_stage2.py --check
#    (Optional: run full Stage 2 GPU suite via `python experiments/stage2/run_stage2.py`)

# 3. Reproduce all 3 Stage 3 GPU experiments end-to-end (C1-C4, X1-X4, P7) -> results/*.json
python experiments/run_all.py

# 4. Run strict signed-AUROC, LOSO, Constant k=1 & 10,000-draw stratified permutation re-analysis
python experiments/reanalyze_signed_and_baselines.py

# 5. Regenerate all 6 publication figures from results/*.json
python scripts/generate_figures.py
```

---

## Citation & License

Released under the [MIT License](LICENSE).

```bibtex
@misc{small_matrix_weight_physics_2026,
  title        = {Small-Matrix Weight Physics: Gauge-Invariant Data-Free Diagnostics, Superposition Flattening, and the Static--Dynamic Layer-Split Law},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source software and technical whitepaper (v0.1.1)},
  note         = {MIT License; includes small\_matrix\_rmt PyTorch package and pre-registered audit ledger}
}
```
