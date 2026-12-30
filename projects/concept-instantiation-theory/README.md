# Concept Instantiation & Reversible Closed-Loop Theory (`concept_instantiation`)

[![Version: 0.1.0](https://img.shields.io/badge/version-0.1.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral-purple.svg)](PAPER.md)

**When does training actually *instantiate* a latent concept inside small-matrix weights instead of memorizing or latching onto shortcuts — can 1-bit sign seeds protect and guide that process under extreme amplitude corruption, and can extracted cores be re-instantiated across generations without collapsing into weight-space drift?**

> **Navigation:** [English Paper (`PAPER.md`)](PAPER.md) · [中文论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [中文说明 (`README_ZH.md`)](README_ZH.md) · [Pre-Registered Audit & Falsification Log (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [Parent Monorepo (`small-matrix-weight-physics`)](../../README.md) · [Part 2 Companion (`posthoc-concept-extraction`)](../posthoc-concept-extraction/README.md)

> [!NOTE]
> **Attribution / Scope:** The core conjecture and structural design were proposed by the human author. Proofs, experiments, and audit-log entries were generated with AI assistance and are included for reproducibility. The author cannot independently explain every proof step; readers are encouraged to verify via the provided scripts and [`AUDIT_LOG.md`](AUDIT_LOG.md). This repository is a public record of an AI-assisted conjecture → proof → experiment workflow, not a claim of peer-reviewed correctness.

---

## The Four Pillars in 15 Seconds

Part 2 (`concept_extraction` v0.1.0) solved the **Reverse Path** $\mathcal{E}: (\theta^{(1)}, \dots, \theta^{(M)}) \mapsto (\widehat{\Pi}_{\mathcal{S}_0}, W_{\text{core}})$ post-hoc with zero real data. `concept_instantiation v0.1.0` formalizes the **Forward Path** $\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto \theta$ and closes the **Bidirectional Loop** $\mathcal{I} \leftrightarrow \mathcal{E}$ across four coupled pillars — evaluated on three domain-neutral pure-math primitives (`r=4, d=32` subspace, $\mathbb{Z}_{17}/\mathbb{Z}_{23}$ algebraic groups, and persistent-drift Ornstein–Uhlenbeck sequences):

| Pillar | What It Solves | Core Theorems / Operators | Key Audited Stage 2 Result (`N=10`, Unspun) |
| :--- | :--- | :--- | :--- |
| **1. Effective Instantiation Window** ($\mathcal{I}$) | Separate genuine weight-space concept instantiation from lazy NTK lock-in, gradient-starvation shortcuts, over-WD collapse, and Leap-$\ge 4$ stalls. | Thms 1a–1b; `generate_primitive1_dataset`, `generate_zp_split` | **`P1` (`6/7`):** Two-checkpoint Anti-Shortcut Gate **`AUROC = 1.0000` (`p₂ = 4.65e-08`)**; width-matched Lazy-NTK `ov = 0.172` vs Rich `0.996` (`p₂ = 0.00195`); `ResMLP` resists AdamW `wd=15` (`ov = 0.870`) while homogeneous MLP collapses (`‖W₁‖ = 5.55e-26`). |
| **2. 1-Bit Seed Directed Training** | Use $\operatorname{sign}(y)$ as an exact $\mathbb{R}_{>0}$ scale-quotient denoiser and low-Leap / latent-state curriculum anchor — with exact impossibility boundaries. | Thms 2a–2b; `rank_norm_transform`, `adaptive_mad_delta`, `log_sign_transform`, `exact_kalman_filter_ou`, `build_zp_aux_targets` | **`P2` (`3/5`) & `P3` (`2/3`):** On `R2/R2H`, `1bit_bce` cuts `nuisLeak` **`5.99×–8.06×`** (MLP) / **`3.36×–7.85×`** (ResMLP) vs all 5 linear-amplitude losses and **`4.61×–7.57×`** (MLP) / **`3.64×–4.73×`** (ResMLP) vs `rank_norm`/`log_sign` (`p₂ = 0.00195`); pure-core `RMSNorm = 0.5043`. Leap-4 `1Bit_Aligned = 0.850` vs Scratch `0.499`; OU `1Bit_Axis0` hits `conv0 = +0.285` vs `Huber_Corrupt +0.158` (`p₂ = 0.00195`). |
| **3. Re-Instantiability, Capacity & Multi-Gen Loops** | Determine which core geometry maximizes downstream transfer, map tiny-matrix synergy vs. conflict, and separate anchored contraction from self-breeding collapse. | Thms 3a–3c; `build_geometry_core`, `compute_cone_metrics` | **`P4` (`2/5`) & `P5` (`2/3`):** `ETF` (`κ₂=1.000, μ_dead=0.000, aper=0.125`) crushes `ZeroPad_RankR` (`+16.0% FR, 13.3× faster`); `d=16` drops sharply at `K=3` (`ρ_ReLU=1.5, -19.8%`) and collapses at `K=8` (`min=0.499`). Scarce-data `G=6` `ETF` beats `Fresh_SingleGen_M3` by **`+0.436 ov / +19.0% FR`** (`p₂ = 0.00195`) & self-heals `g0=0.448 → g3=0.992`. |
| **4. Reversibility & Defect Decomposition** ($\mathcal{I} \leftrightarrow \mathcal{E}$) | Quantify gauge-quotiented closure and decompose round-trip failure into subspace loss $\delta_{\text{sub}}$, cone/spectral skew $\delta_{\text{cone}}$, and hysteresis $\delta_{\text{func}}$. | Thms 4a–4b; `compute_round_trip_defect`, `seed_stratified_perm_spearman` | **`P6` (`1/3`):** All decoupled 10k-perm Spearmans pass: fixed `δ_cone=0` **`ρ = +0.9654` (`p₂ = 0.00010`)**, fixed `δ_sub=0` **`ρ = +0.8047` (`p₂ = 0.00010`)**, `6a` composite `+0.9338` pre-fix (**`+0.9848`** with `v0.1.0` Bugfix #2). `6c` unpaired $\mathbb{Z}_{17}$ reports honest null `AUROC = 0.3333 (p₂ = 0.429)`. |

![Pillar 1: Three-regime instantiation window, Anti-Shortcut Gate, and Z_17 grokking bifurcation](figures/fig1_pillar1_window.png)

*Pillar 1 (`P1`, `N=10` seeds/cell): three-regime phase diagram across `5L ReLU MLP` and `Pre-RMSNorm ResMLP`, width-matched `d_hid=256` Lazy-NTK vs. Rich pair, two-checkpoint Anti-Shortcut Gate (`AUROC = 1.0000`), and $\mathbb{Z}_{17}$ data-fraction bifurcation.*

![Pillar 2b: 1-bit concept-anchor curriculum across Leap-4, corrupted Z_23, and latent OU sequences](figures/fig3_pillar2b_curriculum.png)

*Pillar 2b (`P3`, `N=10` seeds/cell): corruption-immune Leap-4 anchoring (`3a`), train-only amplitude-corrupted $\mathbb{Z}_{23}$ `f=0.45` grokking with cosine LR and `WD_Only (wd=2.0)` disclosed (`3b`), and causal OU latent-state probing against `Oracle_Kalman`, `Linear_RawX`, `MSE_Corrupt`, and `Huber_Corrupt` (`3c`).*

![Pillar 3c: G=6 multi-generation closed loop across Standard, ScarceData, and Corrupted-g0 Self-Healing](figures/fig5_pillar3c_multigen.png)

*Pillar 3c (`P5`, `G=6`, `M=3`, strictly fresh independent data and tasks per generation): `Anchored_ProjMean_ETF` contraction & accumulation vs. `Fresh_SingleGen_M3`, `Anchored_NaiveAvg`, `Anchored_SVD_NaiveAvg_Raw`, and fresh-student `PureSelfBreed` (`init_w1=None`).*

---

## Install & Try in 30 Seconds

**100% standalone:** requires Python `3.9+`, `numpy`, `scipy`, and `torch` (optional `[figures]` extra: `matplotlib`); **zero `small_matrix_rmt` and zero `concept_extraction` runtime dependency**.

```bash
pip install -e .
```

```python
import numpy as np
import concept_instantiation as ci

# 1. Primitive I continuous subspace (3-way disjoint, JB <= 0.55 verified)
ds = ci.generate_primitive1_dataset(
    n_tr=1000, n_few=250, n_va=500, d_in=32, r=4,
    regime="R2H_NuisMod_Heavy", seed=0,
)
sign_invar = bool(np.array_equal((ds["splits"]["tr"]["y"] > 0), (ds["splits"]["tr"]["y_clean"] > 0)))
print("Prim I:", {"jb_tr": round(ds["jb_bnew_given_bsrc_tr"], 4), "sign_invar": sign_invar})
# -> Prim I: {'jb_tr': 0.532, 'sign_invar': True}

# 2. Dual geometry invariants: ETF vs ZeroPad_RankR ([U_0; 0]) at matched norm (Thm 3a)
for mode in ("ETF", "ZeroPad_RankR"):
    core = ci.build_geometry_core(ds["U0"], mode=mode, d_hid=32, seed=0)
    cm = ci.compute_cone_metrics(core["W_core"], ds["U0"], n_z=4096, seed=0)
    print(mode, {k: round(cm[k], 4) for k in ("kappa2_sub", "cone_aperture", "mu_dead", "delta_cone")})
# -> ETF {'kappa2_sub': 1.0, 'cone_aperture': 0.125, 'mu_dead': 0.0, 'delta_cone': 0.0}
# -> ZeroPad_RankR {'kappa2_sub': 1.0, 'cone_aperture': 0.0, 'mu_dead': 0.9365, 'delta_cone': 0.9365}

# 3. Exact Theorem 4b zero-row boundary in v0.1.0 (Bugfix #2: returns sqrt(2), 2 - 1/r)
etf_core = ci.build_geometry_core(ds["U0"], mode="ETF", d_hid=32, seed=0)["W_core"]
defect = ci.compute_round_trip_defect(
    etf_core, ds["U0"], fr_core=0.50, fr_oracle=0.98, U_hat=np.zeros((0, 32))
)
print("0-row defect:", {k: round(defect[k], 4) for k in ("delta_sub", "delta_cone")})
# -> 0-row defect: {'delta_sub': 1.4142, 'delta_cone': 1.75}

# 4. Primitive III exact analytical Kalman filter ceiling (Lemma A.11)
ou = ci.generate_ou_sequence_dataset(n_tr=200, n_few=50, n_va=100, seed=0)
kf = ci.exact_kalman_filter_ou(ou["splits"]["va"]["ds_obs"])
print("Kalman OU:", {k: round(kf[k], 4) for k in ("P_T", "P_inf", "sigma_eff", "r2_kalman_theory")})
# -> Kalman OU: {'P_T': 0.1564, 'P_inf': 0.1564, 'sigma_eff': 0.5991, 'r2_kalman_theory': 0.7678}
```

---

## Unspun Stage 2 Ledger (`results/`)

**Stage 2 Overall Verdict:** **`0 KILL TRIGGERS | 6/6 HONEST PARTIAL (STRONG CORE CORROBORATION)`** — all `7` immutable JSON artifacts pass strict finiteness (`allow_nan=False`), `0` `small_matrix_rmt` imports, `max_norm_rel_err = 8.37e-09 << 1e-6`, `JB <= 0.5335 <= 0.55`, and bit-for-bit SHA-256 checks (`AUDIT_LOG.md`).

| ID | Verdict (`checks`) | Kill? | Core Corroboration (Strict Two-Sided `p₂`, `N=10`) | Exact Misses vs. Strict Pre-Registered Bar |
| :-: | :---: | :-: | :--- | :--- |
| **P1** | **`PARTIAL`** (`6/7`) | No | Anti-Shortcut Gate **`AUROC=1.0000` (`p₂=4.65e-08`)**; Lazy-NTK `d=256` `ov=0.172` vs Rich `0.996` (`p₂=0.00195`); Over-WD MLP `5.55e-26 / 3.88e-11` (`ResMLP` resists: `ov=0.870`); Leap-4 `va=0.501`; $\mathbb{Z}_{17}$ `0.367→0.931` (`wd=0` `56.1×` norm). | `Shortcut_99.5` (matched `wd=2e-2`) reached `ov=0.455, FR=0.682` (`Win - SC = +0.530 ov / +17.3% FR, p₂=0.00195`, clearing non-kill `+0.40 ov` but missing strict `ov≤0.25` & `+20% FR`). |
| **P2** | **`PARTIAL`** (`3/5`) | No | `R1` `1bit - mse = +0.422 ov / +13.4% FR` (`p₂=0.00195`). `R2/R2H`: beats **all 5** linear-amplitude losses on both MLP & ResMLP + beats `rank_norm`/`log_sign` `nuisLeak` **`4.61×–7.57×`** (MLP) / **`3.64×–4.73×`** (ResMLP, `p₂=0.00195`). Radial `pure_core_rmsnorm=0.5043`, `sign_pos_rad=0.5037`. | `Shift_c1.5`: `1bit - rn = -0.1274 ov` (MLP, `p₂=0.00195`); `AsymBias_0.5`: `-0.0918 ov` (`p₂=0.00391`, `0.0082` shy of `-0.10`; ResMLP `-0.0589, p₂=0.084`). `huber_centered` radial `=0.8271` (`+0.323` vs RMSNorm, shy of `≥0.88`). |
| **P3** | **`PARTIAL`** (`2/3`) | No | `(3a)` Leap-4 `1Bit_Aligned=0.850 / ov_w=0.997` vs `Scratch 0.499`, `cMSE 0.553`, `cHub 0.788`, `WrongBasin 0.497` (`p₂=0.00195`). `(3b)` $\mathbb{Z}_{23}$ `1Bit_Cyclic_Corrupt=0.437` beats `Scratch 0.265`, `cMSE 0.045`, `cHub 0.043`, `RandomLookup 0.070`, `WrongOp_Mult 0.175` (`10/10`, `p₂=0.00195`). `(3c)` `BothAxes ov=0.733`; `Axis0` `vT0=+0.562` (`74.3%` Oracle), `conv0=+0.285` vs `Huber_Corrupt +0.158` (`p₂=0.00195`); `Nuisance < Scratch` (`-0.213, p₂=0.00195`). | `(3c)` `Axis0/Huber_Corrupt ov = 1.503×` (`p₂=0.00195`, shy of `2.0×`); clip-stabilized `MSE_Corrupt vT0` gap `+0.031 (p₂=0.0645)` (`conv0` `+0.178, p₂=0.00195`). See Disclosures #2–#4 below (`WD_Only=0.719`, `3a` anchor asymmetry). |
| **P4** | **`PARTIAL`** (`2/5`) | No | `(4a)` Exact `ETF` (`κ₂=1.000, aper=0.125, μ_dead=0.000`) beats `ZeroPad_RankR` (`+16.0% FR, 13.3×`), `HalfCone` (`+11.4%, 4.67×`), `HeavyTail` (`+3.3%, 1.96×`), `Scratch` (`+34.4%, 6.08×`, `p₂=0.00195`). `(4b)` `d=16`: flat `K=1..2` (`0.952/0.950`), drop at `K=3` (`min=0.749, p₂=0.00195`), Welch collapse `K=8` (`min=0.499`). | `ETF - HeavyTail(κ₂=3.046)` = `+3.30% FR` (shy of `+4%`); `ETF vs Proj_Aniso` AdamW `st75` `p₂=0.156` (SGD75 vs `Proj_Iso`: `1.76×, p₂=0.0039`); `d=16` within `FR K4-K1=+0.034 (p₂=0.131; ov +0.128 p₂=0.0039; d=32 ov +0.223 p₂=0.0020)`. |
| **P5** | **`PARTIAL`** (`2/3`) | No | `(5b)` **ScarceData (`n=600`)**: `ETF (0.840/0.739)` beats `Fresh_SingleGen_M3 (0.404/0.549)` by **`+0.436 ov / +19.0% FR`** (`p₂=0.00195`) & `PureSelfBreed (0.137/0.562)`. `(5c)` Self-healing: `g0=0.448/0.544 → g3=0.992/0.927` (`p₂=0.00195`). `(5a)` Beats `NaiveAvg (+16.9%)`, `SVD_Raw (+27.0%)`, `PureSelfBreed (+9.9%)` (`p₂=0.00195`); honest `Proj` parity (`0.930 vs 0.927, p₂=0.676`). | `(5a)` At `n=4000`, `Fresh_SingleGen_M3` saturated (`0.988/0.919`; `ETF - Fresh = +0.87% FR, p₂=0.0195`, shy of `+8%`), and `PureSelfBreed (n_sb=4000)` decayed `-11.5% FR` (`ov=0.961`), matching $\sigma_{\text{drift}}^2=\Theta((d-r)/n_{\text{sb}})$. |
| **P6** | **`PARTIAL`** (`1/3`) | No | `(6b)` Fixed `δ_cone=0` **`ρ=+0.9654` (`within=+0.9829, p₂=0.00010`)**; Fixed `δ_sub=0` **`ρ=+0.8047` (`within=+0.8516, p₂=0.00010`)**; `6a` composite `+0.9338` pre-fix (**`+0.9848`** post-Bugfix #2, `p₂=0.00010`). `(6a)` `WinETF` (`d_func=0.0435`) beats `SVD_Raw (+0.355)`, `Lazy (+0.453)`, `WD (+0.480)` (`p₂=0.00195`). | `(6a)` `WinETF` `d_sub=0.163` (bar `≤0.15`), `d_func=0.0435` (bar `≤0.03`, kill `>0.08`). `(6c)` Unpaired $\mathbb{Z}_{17}$ pairs (`G9≥0.85`: `6/10` vs `8/10`) yielded honest null **`AUROC=0.3333 (p₂=0.429)`** (sparse DFT multiplicity). |

> [!WARNING]
> **Summary of 6 Mandatory Disclosures & 2 `v0.1.0` Bugfixes (full verbatim record in [`AUDIT_LOG.md`](AUDIT_LOG.md) & [`PAPER.md`](PAPER.md) §7):**
> - **D1 (`G2` Split Scope):** `P4(4a)` (`Proj_Iso`) and `P6(6a)` (`Window_*`) fit frozen `B_new` readouts on `X_tr (n=4000)` rather than `X_few (n=500)`; `X_va` remained strictly disjoint with `JB <= 0.534`.
> - **D2 (`P3(3a)` Anchor Asymmetry):** `1Bit_Aligned` used 4D Leap-1 halfspaces (`d_aux=4`) vs `Clean/Corrupt_MSE/Huber` 1D Leap-2 `y` (`d_aux=1`); `Clean_MSE` converged faster (`235` vs `355` steps, `p₂=0.0156`).
> - **D3 (`P3(3b)` WD Dominance):** On $\mathbb{Z}_{23}$ `f=0.45`, **`WD_Only (wd=2.0) = 0.719`** beat `1Bit_Cyclic_Corrupt (wd=1.0) = 0.437` (`p₂=0.00391`); at matched `wd=1.0`, `1Bit_Cyclic_Corrupt` beat all 5 controls (`10/10`, `p₂=0.00195`).
> - **D4 (`P3(3c)` Clip & `Huber_Corrupt`):** `MSE_Corrupt` used `clip_grad_norm_(100.0)` (`vT0 +0.031, p₂=0.0645; conv0 +0.178, p₂=0.00195`); `Axis0/Huber_Corrupt` `ov=1.503×` (`p₂=0.00195`, shy of `2.0×`) alongside `conv0 +0.285 vs +0.158`.
> - **D5 (`P5` `n_sb=4000` & `5c`):** `Standard PureSelfBreed` used `n_sb=4000` (`-11.5% FR`) vs `ScarceData n_sb=600` (`0.137/0.562`); `5c` `PureSelfBreed g=0` used ground-truth labels (`5c` evaluates `Anchored_ProjMean_ETF` self-healing only).
> - **D6 (`P6(6c)` Null Result):** Arbitrary unpaired $\mathbb{Z}_{17}$ seeds yield `AUROC=0.3333 (p₂=0.429)` due to sparse DFT frequency selection.
> - **Bugfixes in `concept_instantiation v0.1.0`:** (a) `make_disjoint_splits(n_few=0)` empty-split guard (test #17); (b) `compute_round_trip_defect` exact Theorem 4b `(√2, 2-1/r)` boundary on 0-row `U_hat` / zero core (test #18; immutable Stage 2 JSONs pre-fix conservatively yielded `sp_comp_6a = +0.9338` vs post-fix `+0.9848`).

---

## Verified Frontier Positioning (arXiv / GitHub / Hugging Face)

| Prior Work / Repo (Verified) | Focus | Key Contrast vs. `concept_instantiation v0.1.0` |
| :--- | :--- | :--- |
| Jacot et al. ([`1806.07572`](https://arxiv.org/abs/1806.07572)), Chizat et al. ([`1812.07956`](https://arxiv.org/abs/1812.07956)), Yang & Hu $\mu\text{P}$ ([`2011.14522`](https://arxiv.org/abs/2011.14522)) | Lazy/NTK vs. rich feature-learning scaling | Pillar 1 unifies lazy, starvation, WD, and Leap-$\ge 4$ walls into one extraction-gated window $\mathcal{W}_{\text{eff}}$. |
| Abbe et al. ([`2202.08658`](https://arxiv.org/abs/2202.08658), [`2302.11055`](https://arxiv.org/abs/2302.11055), [`2306.16921`](https://arxiv.org/abs/2306.16921)), Lyu et al. ([`2311.18817`](https://arxiv.org/abs/2311.18817)), Tian ([`2509.21519`](https://arxiv.org/abs/2509.21519)) | Leap complexity, sparse-first data curricula, grokking dichotomy | Adds exact RKHS parameter-norm bifurcation (Thm 1b) & 1-bit sign-anchor Leap collapse (`d_in → r`). |
| Plan & Vershynin ([`1109.4299`](https://arxiv.org/abs/1109.4299), [`1202.1212`](https://arxiv.org/abs/1202.1212), [`1502.04071`](https://arxiv.org/abs/1502.04071)), Sun–Zhou–Fan ([`1706.06991`](https://arxiv.org/abs/1706.06991)), Hodgkinson–Mahoney ([`2006.06293`](https://arxiv.org/abs/2006.06293)) | 1-bit CS, Adaptive Huber, optimizer multiplicative noise | Targets nuisance-modulated *observation* scaling; proves `4.61×–7.57×` (MLP) / `3.64×–4.73×` (ResMLP) `nuisLeak` edge vs `rank_norm`/`log_sign` (`5.99×–8.06×` / `3.36×–7.85×` vs linear-amplitude losses) & shift/radial boundaries. |
| *GrokTransfer* ([`2504.13292`](https://arxiv.org/abs/2504.13292)), Panigrahi et al. ([`2410.05464`](https://arxiv.org/abs/2410.05464)), [`Sea-Snell/grokking`](https://github.com/Sea-Snell/grokking), [`shuai-huang/1Bit-CS`](https://github.com/shuai-huang/1Bit-CS), [`microsoft/bitnet-b1.58-2B-4T`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) | Continuous embedding transfer, intermediate distillation, 1-bit CS/weights | 1-bit *concept-seed supervision* (not weight compression or human-labeled CBMs [`2007.04612`](https://arxiv.org/abs/2007.04612)). |
| Papyan et al. ([`2008.08186`](https://arxiv.org/abs/2008.08186)), Galanti et al. ([`2112.15121`](https://arxiv.org/abs/2112.15121)), Adler & Shavit ([`2409.15318`](https://arxiv.org/abs/2409.15318)) | Neural Collapse ETF & superposed-computation lower bounds | Dual $(\kappa_2, \mu_{\text{dead}})$ re-instantiability law + tiny-matrix `ρ_ReLU=1 → ρ_lin=2` crossover. |
| Shumailov et al. ([`2305.17493`](https://arxiv.org/abs/2305.17493)), MAD ([`2307.01850`](https://arxiv.org/abs/2307.01850)), Dohmatob et al. ([`2402.07712`](https://arxiv.org/abs/2402.07712)), Gerstgrasser et al. ([`2404.01413`](https://arxiv.org/abs/2404.01413)), Mobahi et al. ([`2002.05715`](https://arxiv.org/abs/2002.05715)) | *Data-space* Model Collapse & *Hilbert-space* self-distillation | Analyzes *weight-space* `E ∘ I` loops with strictly fresh data/tasks per gen (contraction vs. self-breeding). |
| Cruttwell et al. ([`2103.01931`](https://arxiv.org/abs/2103.01931)), [`ACE`](https://github.com/joshseth/cores) ([`2602.22600`](https://arxiv.org/abs/2602.22600)), [`unisub`](https://github.com/toshi2k2/unisub) ([`2512.05117`](https://arxiv.org/abs/2512.05117)), [`SPD`](https://github.com/goodfire-ai/spd) ([`2506.20790`](https://arxiv.org/abs/2506.20790)), `SWD` ([`2608.03913`](https://arxiv.org/abs/2608.03913)), [`Weight-sparse`](https://arxiv.org/abs/2511.13653) | Gradient lenses & one-way (`E`-side) circuit/subspace extraction | Bidirectional $\mathcal{I} \leftrightarrow \mathcal{E}$ retraction & decoupled $(\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$ on dense small matrices. |

---

<details>
<summary><strong>All 6 Publication Figures (`fig1`–`fig6`) (Click to expand)</strong></summary>

| Figure | Description |
| :--- | :--- |
| ![Fig 1](figures/fig1_pillar1_window.png) | **Fig 1:** Pillar 1 — Three-regime phase diagram, width-matched Lazy-NTK `d=256`, Anti-Shortcut Gate (`AUROC=1.0000`), and $\mathbb{Z}_{17}$ bifurcation (`P1`). |
| ![Fig 2](figures/fig2_pillar2_onebit_quotient.png) | **Fig 2:** Pillar 2a — `1bit_bce` vs. linear-amplitude & compressed continuous losses on `MLP` & `ResMLP`, shift/asymmetric bias collapse, and radial impossibility (`P2`). |
| ![Fig 3](figures/fig3_pillar2b_curriculum.png) | **Fig 3:** Pillar 2b — Leap-4 anchoring (`3a`), amplitude-corrupted $\mathbb{Z}_{23}$ `f=0.45` grokking (`3b`), and causal OU sequence latent-state probing (`3c`, `P3`). |
| ![Fig 4](figures/fig4_pillar3_geometry_capacity.png) | **Fig 4:** Pillar 3a/3b — Re-instantiability geometry (`ETF` vs. `ZeroPad_RankR`, `HalfCone`, `HeavyTail`, `Proj`, `SVD_NaiveAvg_Raw`) and `d=16/32` synergy-vs-conflict crossover (`P4`). |
| ![Fig 5](figures/fig5_pillar3c_multigen.png) | **Fig 5:** Pillar 3c — `G=6` multi-generation trajectories across `Standard_n4000`, `ScarceData_n600`, and `Corrupted_g0_SelfHeal` (`P5`). |
| ![Fig 6](figures/fig6_pillar4_reversibility.png) | **Fig 6:** Pillar 4 — End-to-end defect regimes (`6a`), decoupled `δ_sub` & `δ_cone` 10k-perm Spearmans (`6b`), and unpaired $\mathbb{Z}_{17}$ honest null (`6c`, `P6`). |

</details>

## Reproducing & Testing

```bash
# Install standalone subproject & run unit tests (includes Bugfix #1 test #17 & Bugfix #2 test #18)
pip install -e .
python -m unittest discover -s tests -p "test_*.py" -v

# Regenerate all 6 publication figures directly from archived results/*.json
python scripts/plot_ci_figures.py
```

All 7 immutable Stage 2 JSON outputs live under [`results/`](results/) with full 64-hex SHA-256 digests in [`AUDIT_LOG.md`](AUDIT_LOG.md). The `scripts/run_*.py` files are archived Stage 2 provenance scripts capturing the original research-sprint layout (which imported read-only `concept_extraction v0.1.0` via `PYTHONPATH`); the packaged `src/concept_instantiation/` library in `v0.1.0` is 100% standalone with zero `small_matrix_rmt` and zero `concept_extraction` runtime dependency.

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@misc{concept_instantiation_theory_2026,
  title        = {Concept Instantiation Windows, 1-Bit Scale-Quotient Seeds, Multi-Generation Contraction, and Reversible Closed-Loop Theory},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source subproject (concept\_instantiation v0.1.0), small-matrix-weight-physics},
  note         = {MIT License; includes immutable Stage 2 audit ledger (0 kill triggers, 6/6 honest partial)}
}
```
