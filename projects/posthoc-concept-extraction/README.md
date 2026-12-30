# Post-Hoc Concept Extraction & Weight-Space Superposition Composition (`concept_extraction`)

[![Version: 0.1.0](https://img.shields.io/badge/version-0.1.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral-purple.svg)](PAPER.md)

**Can you pull a shared hidden concept out of independently trained neural networks — tell when it is provably impossible, find which layer it lives at, and pack multiple extracted cores into a single tiny matrix with zero real data and zero retraining?**

> **Navigation:** [English Paper (`PAPER.md`)](PAPER.md) · [中文论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [中文说明 (`README_ZH.md`)](README_ZH.md) · [Pre-Registered Audit & Falsification Log (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [Parent Monorepo (`small-matrix-weight-physics`)](../../README.md)

> [!NOTE]
> **Attribution / Scope:** The core conjecture and structural design were proposed by the human author. Proofs, experiments, and audit-log entries were generated with AI assistance and are included for reproducibility. The author cannot independently explain every proof step; readers are encouraged to verify via the provided scripts and [`AUDIT_LOG.md`](AUDIT_LOG.md). This repository is a public record of an AI-assisted conjecture → proof → experiment workflow, not a claim of peer-reviewed correctness.

---

## The Four Pillars in 15 Seconds

Most merging and interpretability tools assume either a **shared pretrained anchor** ($\theta_{\text{pre}}$) or **real activation data** plus auxiliary dictionaries. `concept_extraction v0.1.0` develops a **four-pillar, zero-real-data, shared-anchor-free** mathematical toolkit starting strictly from independently trained checkpoints $(\theta^{(1)}, \dots, \theta^{(M)})$:

| Pillar | What It Solves | Core Operator / Theorem | Key Audited Finding (Unspun) |
| :--- | :--- | :--- | :--- |
| **1. Post-Hoc Data-Free Extraction** | Extract a shared concept core while annihilating strong task-specific distractors ($\gamma > \sqrt{M}$) — without data or retraining. | `grassmann_proj_mean`, `grassmann_spec_gram`, `free_prob_bulk_edge`, `repcore_distill` (Prop 1, Thms 1a–1c) | **`FamA-Nuis (γ=1.86)`:** `30/30` exact `r̂=4`, **`+37.6%` vs fair `SVD(NaiveAvg)-Proj` (`p₂=0.00195`)**, `SpecGram` collapsed `0/10`. Deep 8-moat D2 hits a genuine spectral compression wall (`P5b`). |
| **2. Exact Identifiability & Transformer Fix** | Know *when* extraction is provably possible vs. impossible (confounders, partial support, $\mathbb{Z}_p$ Fourier splits) and cure rank-deficient Procrustes null collapse. | `zero_diag_off_gram_overlap`, `zero_diag_trace_gram_overlap` (Thms 2a–2e) | **`T2_ContSeq`:** `AUROC=1.000, null=0.000`. Grokked **`T1_Z17 (wd=1.0)`:** `null=3.27e-35`, `AUROC=1.000`, `Z=+9.42 vs +7.53` (`ΔZ=+1.94σ, p₂=0.00195`; `0.06σ` shy of `+2.0σ`). |
| **3. Deep Hierarchy & Adaptive Depth Localization** | Distinguish genuinely multi-layer compositional concepts ($D=1\to 2\to 3$) from Layer-1 shortcuts and locate depth $k^*$ data-free. | `pr_cond_repcore_localize` (Thms 3a–3b, `PR-CondRepCore`) | **`P3 CORROBORATED`:** `10/10` LOSO `k*=1→2→3` (`p₂≤0.0137`). **`P4`:** `95%` D=1 exact `k=1`, `10/10` D2_ReLU `k=2`, **`100%` (`160/160`) control rej**; primary stays `REFUTED` on literal `(cell, layer)` gate (`p₂=0.635`). |
| **4. Zero-Retraining Composition & Superposition** | Compile multiple extracted cores into one tiny trunk — zero ReLU mixing when $\rho_{\text{ReLU}} \le 1$, chordal Welch optimal packing when $\rho_{\text{lin}} \in (1, 3]$. | `compose_direct_sum_2r`, `compose_grassmann_etf`, `chordal_welch_bound`, `spectral_kappa2` (Thms 4a–4d) | **`P6 PARTIAL (0 kills)`:** Regime I unlocks `Cross=0.847/0.720` (single-core `0.497/0.498`); Regime II-A hits exact `κ₂=1.000` & Welch eq., beating **`Iso-C`** on `10/10` seeds at `ρ=1.0–2.0` (`p₂=0.00195`; `ρ=3.0` Dense `p₂=0.0371`). |

![Pillar 1: Post-hoc data-free concept extraction under active nuisance](figures/fig1_pillar1_extraction.png)

*Left-to-right: clean vs. active-nuisance `GrassmannCore-ProjMean` vs. fair `SVD(NaiveAvg)-Proj`, `SpecGram`, `AlignCore`, and `PurifyCore_L1` across Stage 2a and Stage 2b.*

![Pillar 3: Zero-shortcut depth ladder D=1, 2, 3](figures/fig3_pillar3_depth_ladder.png)

*LOSO-unbiased Frozen-Core (`FR`) and Fine-Tuned (`FT`) depth-transfer curves across `D=1` (`k*=1`), `D=2` (`k*=2`), `D=3` (`HierNet`, `k*=3`), and the unconverged Leap-4 `D3_AbsFold` wall (`P3 CORROBORATED`).*

![Pillar 4: Regime I direct-sum and Regime II chordal Welch superposition](figures/fig6_pillar4_composition.png)

*Zero-retraining composition across Regime I (`DirectSum_2r` vs. `DirectSum_r`, `Rotated_Ortho_Q`, `TaskArith`) and Regime II-A/II-B (`ETF-Comp` vs. `Iso-C`, `RandOrtho`, `NaiveTA_het`, exact `κ₂=1.000` closure, and signed-bottleneck `b=-1` collapse).*

---

## Install & Try in 30 Seconds

**100% standalone:** requires Python `3.9+`, `numpy`, `scipy`, and `torch` (optional `[figures]` extra: `matplotlib`); **zero `small_matrix_rmt` runtime dependency**.

```bash
pip install -e .
```

```python
import numpy as np
import torch
import torch.nn as nn
import concept_extraction as ce

torch.manual_seed(0)
np.random.seed(0)

# 1. Engine A: Data-free GrassmannCore-ProjMean + exact Free-Probability edge (Thms 1a-1c)
U0 = np.linalg.qr(np.random.randn(32, 4))[0].T
W_list = []
for _ in range(3):
    nuis = np.linalg.qr(np.random.randn(32, 4))[0].T
    nuis = nuis - (nuis @ U0.T) @ U0
    nuis = np.linalg.qr(nuis.T)[0].T
    W_list.append(np.random.randn(32, 4) @ U0 + 2.0 * np.random.randn(32, 4) @ nuis)

res = ce.grassmann_proj_mean(W_list, r_list="sv15", n_null=32, seed=0)
edge = ce.free_prob_bulk_edge(M=3, alpha=4 / (32 - 4))
print("Engine A:", {"r_hat": res["r_hat"], "lambda_plus_free": round(edge["lambda_plus"], 4),
                    "delta_gap": round(edge["delta_gap"], 4)})
# -> Engine A: {'r_hat': 4, 'lambda_plus_free': 0.7109, 'delta_gap': 0.2891}

# 2. Pillar 2 (Thm 2e): Off-diagonal-centered zero-diagonal Gram overlap (exact E_Pi = 0)
E_a = np.random.randn(17, 32)
E_b = E_a @ np.linalg.qr(np.random.randn(32, 32))[0]
gram = ce.zero_diag_off_gram_overlap(E_a, E_b, n_perm=128, seed=0)
print("Thm 2e Gram:", {k: round(gram[k], 4) for k in ("raw_overlap", "exact_null_mean", "z_gram")})
# -> Thm 2e Gram: {'raw_overlap': 1.0, 'exact_null_mean': 0.0, 'z_gram': 10.9783}

# 3. Pillar 3 (Thm 3b): PR-CondRepCore depth-adaptive data-free localizer
m_a = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
m_b = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
loc = ce.pr_cond_repcore_localize(m_a, m_b, arch="mlp", n_probes=512, n_null=16, seed=0)
print("PR-CondRepCore:", {"k_star_pred": loc["k_star_pred"], "z_cond": [round(z, 2) for z in loc["z_cond_per_layer"]]})
# -> PR-CondRepCore: {'k_star_pred': 0, 'z_cond': [0.96, 0.16]}

# 4. Pillar 4 (Thms 4b-4d): Chordal Welch tight-fusion-frame superposition (M=6, r=4, d=16 -> rho=1.5)
U_orth = np.linalg.qr(np.random.randn(32, 24))[0].T
cores = [U_orth[i * 4 : (i + 1) * 4] for i in range(6)]
etf = ce.compose_grassmann_etf(cores, d_out=16, n_iters=200, seed=0)
print("ETF-Comp:", {"kappa2": round(ce.spectral_kappa2(etf["W_comp"]), 6),
                    "welch_bound": round(ce.chordal_welch_bound(16, 4, 6), 4),
                    "max_interf": round(etf["max_interf"], 4)})
# -> ETF-Comp: {'kappa2': 1.0, 'welch_bound': 0.4, 'max_interf': 0.4192}
```

---

## Unspun Dual Ledger & Mandatory Forensic Disclosures

All Stage 2a primary JSONs live immutably under [`results/stage2a/`](results/stage2a/) (`6/6` SHA-256 verified); Stage 2b bug-fix addendum JSONs live separately under [`results/stage2b/`](results/stage2b/) (`4/4` SHA-256 verified).

| ID | Stage 2a Immutable Primary | Stage 2b Bug-Fix Addendum (Strict Two-Sided) | Key Audited Evidence & Boundaries |
| :-: | :---: | :---: | :--- |
| **P1** | **`REFUTED`** | **`REFUTED`** *(split)* | `Clean_FamA M2/M3` PASS (`105%` PC, `ov=0.999`); **`FamA-Nuis (γ=1.86)`** `30/30 r̂=4`, **`+37.6%` vs `SVD-Proj` (`p₂=0.00195`)**, collapses `SpecGram` (`0/10`); $\mathbb{Z}_{17}$ works grokked (`n_tr=80%`: `SpecGram 0.852`), ungrokked at `64%` (`src=0.699`). |
| **P2** | **`REFUTED`** | **`PARTIAL`** *(0 kills)* | `(2a)` `MAE=0.010–0.016`; `(2b)` `0.48→1.00`; `(2c)` `ρ=+0.712 (p=4.19e-8)`; `(2d)` `T2` `AUROC=1.000, Z=+8.78` & grokked **`T1_Z17 (wd=1.0)`** `null=3.27e-35, AUROC=1.000, +9.42 vs +7.53, ΔZ=+1.94σ (p₂=0.00195)`, `0.06σ` shy of `+2.0σ`. |
| **P3** | **`CORROBORATED`** | *(settled)* | `10/10` LOSO `k*=1→2→3` (`p₂≤0.0137` all 5 MLP cells, `JB≤0.524`, `Lin≤0.534`, `1L_few≤0.574`); pure zero-linear `D3_AbsFold` confirms Leap-4 wall (`0.626/0.618`). |
| **P4** | **`REFUTED`** *(literal)* | *(explor. `T1`: `10/10` det, `95%` rej)* | Primary stays `REFUTED` on literal `(cell, layer)` double-stratification (`p₂=0.6352`; `stage2_audit` `0.629` reflects 10k-draw MC permutation seed variation). `FR vs Const_k2`: `p_gt=0.0327` one-sided, `p₂=0.0655` two-sided (`FT`: `p₂=0.0031` base-sub / `0.0022` raw). All-5-layer `LAYER`-stratified `within-ρ=+0.336 (p₂=0.0005)` (`L1/L2/L3 ρ=+0.629/+0.802/+0.616`), `CELL`-stratified `within-ρ=+0.767 (p₂=0.0001)`, `95%` D=1 exact `k=1`, `10/10` D2_ReLU `k=2`, `100%` (`160/160`) control rej. |
| **P5** | **`REFUTED`** | **`REFUTED`** *(genuine limit)* | Adaptive `σ_probe` PASS (`b₁=-4`: `0.004%→25.1%`, `+23.6%` FR); fixed Thm-4 null cured `r̂=8–13/2–6, R²=0.948–0.960`, exposing a genuine high-rank 8-moat D2 wall (`0.630/0.591 < PC_k1 0.673/0.675`). |
| **P6** | **`PARTIAL`** *(0 kills)* | *(settled)* | Regime I `DS2r` FULL PASS (`ov=0.999`, beats `DSr/Rot/TA/Sc`, `Cross=0.847/0.720`); Regime II-A exact `κ₂=1.000` & Welch eq., beats `Iso-C`/`RandOrtho`/`NaiveTA_het` on `10/10` seeds across `PW` & `ρ=1.0–2.0` Dense (`p₂=0.00195`; `ρ=2.0` dense `+2.34%` vs `+2.50%` gate; `ρ=3.0` Dense `+0.49%, p₂=0.0371`); Regime II-B confirms `b=-1` collapse & dense wall. |

> [!WARNING]
> **Mandatory Forensic Disclosures (full details in [`AUDIT_LOG.md`](AUDIT_LOG.md) & [`PAPER.md`](PAPER.md) §7):**
> - **`RepCore-Proj_k2` Reset Caveat:** In Stage 2a/2b evaluation, `repcore_proj(..., layer_k=2)` folded `Pi_A1` into `linears[2]`, which `_eval_arm(..., k_keep=2)` immediately reset — making `RepCore-Proj_k2` bit-for-bit identical to `B1_only_k2` (NOT cited as an independent win). Public `concept_extraction v0.1.0` fixes this via a frozen post-activation buffer (`ProjectedTrunkMLP`, unit test **#20**).
> - **`run_p34` Width Disclosure:** `D=1` used `d_hid=32`, whereas `D=2, 3` used `d_hid=64` (`D3_AbsFold` used `d_hid=48`).

---

## Open-Source Frontier Positioning

| Neighbor / Repo (Verified) | Paradigm & Requirement | Shared $\theta_{\text{pre}}$? | Key Contrast vs. `concept_extraction v0.1.0` |
| :--- | :--- | :---: | :--- |
| [`joshseth/cores`](https://github.com/joshseth/cores) (`ACE`, [`2602.22600`](https://arxiv.org/abs/2602.22600)) | Activation-based same-task algorithmic cores across seeds | No | Requires real activations + causal ablations; no free-prob edge or cross-task `γ`-invariant weight compilation. |
| [`toshi2k2/unisub`](https://github.com/toshi2k2/unisub) ([`2512.05117`](https://arxiv.org/abs/2512.05117)) | Universal weight subspaces across independent inits | No | Closest empirical neighbor; lacks Thm 1b/2a–2c identifiability bounds, `ProjMean` `γ`-invariance, `PR-CondRepCore`, and `ETF-Comp`. |
| [`danielm1405/iso-merging`](https://github.com/danielm1405/iso-merging) (`Iso-C`, [`2502.04959`](https://arxiv.org/abs/2502.04959)) | SVD spectrum flattening (`κ₂=1`) | Yes | Tightness *without* equichordality; `ETF-Comp` beats `Iso-C` on worst-case min (`p₂=0.00195` for `ρ=1.0–2.0` & all `PW`; `ρ=3.0` Dense `p₂=0.0371`). |
| [`lyymuwu/SVC`](https://github.com/lyymuwu/SVC) ([`2602.05536`](https://arxiv.org/abs/2602.05536)) | Singular Value Calibration against over-accumulation | Yes | Complementary spectral closure on shared-direction inflation (Thm 4d). |
| [`ronskoro/Subspace-Boosting`](https://github.com/ronskoro/Subspace-Boosting) ([`2506.16506`](https://arxiv.org/abs/2506.16506)) | HO-GSVD rank-collapse recovery for many experts | Yes | Boosts small task-specific singular values instead of intersecting shared concepts. |
| [`ewsn1593/GS3R`](https://github.com/ewsn1593/GS3R) ([`2611.10881`](https://arxiv.org/abs/2611.10881)) | Continual singular subspace separation & restoration | Yes | Sequential task *separation* on shared base, not independent-init intersection or Welch packing. |
| [`ApolloResearch/apd`](https://github.com/ApolloResearch/apd) & [`goodfire-ai/spd`](https://github.com/goodfire-ai/spd) ([`2506.20790`](https://arxiv.org/abs/2506.20790)) | Single-model parameter decomposition (SGD + data) | Single model | Gradient-learned on mediation data vs. closed-form multi-model intersection. |
| [`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition) ([`2410.08417`](https://arxiv.org/abs/2410.08417)) | Data-free eigendecomposition of Bilinear MLPs | Single model | Requires replacing activations with bilinear layers; targets single-model reading. |
| [Anthropic Crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html) | Multi-layer / model-diffing sparse dictionaries | Usually | Requires prompt corpus + auxiliary dictionary training vs. closed-form zero-data extraction. |
| Adler & Shavit ([`2409.15318`](https://arxiv.org/abs/2409.15318)) | Complexity bounds for computation in superposition | Theory | Directly explains our dense activation phase wall (`ρ ∈ [2, 3]`, Thm 4c). |
| [`seinari-ai/mais-lean`](https://github.com/seinari-ai/mais-lean) | Lean 4 formalizations of superposition/circuits | Formal math | Prime mechanization target for Thms 1a–1b, 2e, 4b, 4d. |
| [`KindXiaoming/pykan`](https://github.com/KindXiaoming/pykan) & [`hulx2002/LieSD`](https://github.com/hulx2002/LieSD) | Symbolic spline extraction / Lie-symmetry discovery | Single model | Custom KAN + data (`pykan`) or single-net input Lie groups (`LieSD`) vs. multi-checkpoint intersection. |

---

<details>
<summary><strong>All 6 Publication Figures (`fig1`–`fig6`) (Click to expand)</strong></summary>

| Figure | Description |
| :--- | :--- |
| ![Fig 1](figures/fig1_pillar1_extraction.png) | **Fig 1:** Pillar 1 — `GrassmannCore-ProjMean` vs. `SpecGram`, fair `SVD(NaiveAvg)-Proj`, `AlignCore`, and `PurifyCore_L1` across Clean and Active-Nuisance cells. |
| ![Fig 2](figures/fig2_pillar2_identifiability.png) | **Fig 2:** Pillar 2 — Free-probability edge $\lambda_+^{\text{free}}$, confounder release, $\mathbb{Z}_{17}$ frequency correlation, and Theorem 2e zero-diagonal Gram fix (`T2` & grokked `T1_Z17`). |
| ![Fig 3](figures/fig3_pillar3_depth_ladder.png) | **Fig 3:** Pillar 3 — Zero-shortcut `D=1, 2, 3` LOSO depth ladder (`FR` & `FT`) and Leap-4 `D3_AbsFold` wall (`P3 CORROBORATED`). |
| ![Fig 4](figures/fig4_pillar3_localizer.png) | **Fig 4:** Pillar 3 — `PR-CondRepCore` oracle capture, `LAYER`/`CELL` deconfounded correlations, `100%` control rejection, and grokked `T1_Z17` check (`P4`). |
| ![Fig 5](figures/fig5_pillar1b_repcore.png) | **Fig 5:** Pillar 1B — Adaptive `σ_probe` rescue (`b₁=-4`) and fixed-null high-rank 8-moat D2 spectral compression wall (`P5`/`P5b`). |
| ![Fig 6](figures/fig6_pillar4_composition.png) | **Fig 6:** Pillar 4 — Regime I `DirectSum_2r` vs. `DirectSum_r`/`Rotated_Ortho_Q`/`TaskArith`, Regime II-A `ETF-Comp` vs. `Iso-C`/`RandOrtho`/`NaiveTA_het`, and Regime II-B `b=-1` collapse (`P6`). |

</details>

## Reproducing & Testing

```bash
# Install editable subproject & run unit tests (includes test #20 ProjectedTrunkMLP)
pip install -e .
python -m unittest discover -s tests -p "test_*.py" -v

# Regenerate all 6 publication figures directly from results/stage2a/ & results/stage2b/
python scripts/plot_ce_figures.py
```

Raw Stage 2a and Stage 2b outputs are archived under [`results/stage2a/`](results/stage2a/) and [`results/stage2b/`](results/stage2b/) with full SHA-256 digests recorded in [`AUDIT_LOG.md`](AUDIT_LOG.md). The `scripts/run_*.py` files are archived Stage 2 provenance scripts capturing the exact original research-sprint layout (since packaged standalone as `concept_extraction` v0.1.0 in `src/`).

## License & Citation

Released under the [MIT License](LICENSE).

```bibtex
@misc{posthoc_concept_extraction_2026,
  title        = {Post-Hoc Data-Free Concept Extraction, Identifiability Boundaries, Multi-Depth Localization, and Tight-Frame Weight-Space Composition},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source subproject (concept\_extraction v0.1.0), small-matrix-weight-physics},
  note         = {MIT License; includes Stage 2a/2b pre-registered dual audit ledger}
}
```
