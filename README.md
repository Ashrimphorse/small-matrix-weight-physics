# Small-Matrix Weight Physics (`small-matrix-weight-physics v1.1.0`)

[![Version: 1.1.0](https://img.shields.io/badge/version-1.1.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Tests: 105/105 CPU](https://img.shields.io/badge/tests-105%2F105%20PASS%20(CPU)-brightgreen.svg)](tests/)
[![Runtime: Zero torch/scipy](https://img.shields.io/badge/runtime-zero%20torch%2Fscipy-0ea5e9.svg)](src/small_matrix_rmt/runtime/)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER.md)

**A unified, gauge-invariant calculus for diagnosing, instantiating, extracting, composing, stabilizing, and programming latent concepts directly in small neural weight matrices — from static geometry (`v1.0.0`) to dynamical contraction & subspace ecology (`v1.1.0`), with zero external data and an unspun 50-criterion falsification ledger (`45` immutable `v1.0.0` criteria + `5` `N = 5` lightweight prototype criteria; gates specified in code prior to final execution, not externally timestamped).**

> **Navigation:** [English Monograph (`PAPER.md`)](PAPER.md) · [中文统一专著 (`PAPER_ZH.md`)](PAPER_ZH.md) · [中文说明 (`README_ZH.md`)](README_ZH.md) · [Unified Audit Ledger (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [`v1.1.0` Scripts (`experiments/v4_dynamical/`)](experiments/v4_dynamical/) · [`v1.1.0` JSONs (`results/v4_dynamical/`)](results/v4_dynamical/) · [Immutable Legacy Archive (`archive/README.md`)](archive/README.md)

> [!NOTE]
> **Attribution / Scope:** The core conjecture and structural design were proposed by the human author. Proofs, experiments, and audit-log entries were generated with AI assistance and are included for reproducibility. The author cannot independently explain every proof step; readers are encouraged to verify via the provided scripts and [`AUDIT_LOG.md`](AUDIT_LOG.md). This repository is a public record of an AI-assisted conjecture → proof → experiment workflow, not a claim of peer-reviewed correctness.

---

## Why This Matters in 15 Seconds

Classic wide-matrix spectral metrics (such as HTSR / WeightWatcher) expect heavy-tailed singular-value spikes, assuming wide layers and one feature per direction. In tiny neural layers (`d ∈ [8, 128]`) and low-rank LoRA adapters (`r ∈ {8, 16, 32}`), packing more concepts into fewer dimensions drives singular spectra **flatter** toward white noise, while continuous/discrete functional gauge symmetries ($\mathcal{G}_{\text{arch}}$) scramble raw weights without altering the computed function.

Release **`v1.0.0`** unified three prior releases (**Part 1** `small_matrix_rmt v0.2.0`, **Part 2** `concept_extraction v0.1.0`, **Part 3** `concept_instantiation v0.1.0`) into one static closed-loop calculus over $\Theta/\mathcal{G}_{\text{arch}}$. Release **`v1.1.0`** completes that picture with **Dynamical & Ecological Concept Weight Physics**:

- **Two Unifying Principles** governing evolution across scale $\alpha$, training time $t$, sequence time $\tau$, precision $u$, generations $g$, and concurrent families $j$:
  1. **Principle I — Dynamical Gauge & Operator Contraction:** Monotonic contraction and zero-drift stability are guaranteed when the dynamical operator is constrained to its zero-mean, active-PR causal, or numerical-range contraction cone (exact equivalence for monotonic $L_2$ contraction: $\alpha_W(G) \le 0$ continuous, $\|A\|_2 \le 1$ discrete).
  2. **Principle II — Subspace Ecology & Conservation-of-Capacity:** Inside any finite-$d$ trunk ($d_{\text{eff}} < \infty$), orthogonal subspace capacity is strictly conserved across discovery generations $g$ and concurrent families $j$, guaranteeing finite natural early stopping ($G^* \le \lfloor d_{\text{eff}}/r_{\min}\rfloor$), strict Order–Sensitivity monotonicity ($\mathcal{D}_{\text{WH}} \ge k$), and globally optimal minimax fairness via water-filling quotas.
- **Five New Mathematical Results (`Cor. U1.1`, `Thms U5–U8`):**
  - **`Cor. U1.1` (Positive-Homogeneous Cone Obstruction):** Closed-form Beta-$\chi^2$ conic ceiling (`0.5000` at $d=r=4$, `0.8916` at $r=4, d=32$) explaining `U1`'s clean radial ReLU gap (`0.7976` vs `ResMLP 0.9269`), cured by `bias=True` or Pre-RMSNorm residual skips.
  - **`Thm U5` (ReLU-ETF DC Gradient Treadmill):** Exact $\mu_{\text{ReLU}, i} = \sigma_i/\sqrt{2\pi}$ offset ($\operatorname{PR} \le \pi^2 \approx 9.87$), linear-in-$t$ DC runaway & BF16 cancellation cliff ($u = 2^{-7}$ at $|\mu|/\sigma \ge 128$) under detached normalization, cured by analytic centering + differentiable `diff_bn`/`diff_ln` + FP32 readout + 2-pass recalibration.
  - **`Thm U6` (Recurrent/SSM Causal Haar Null & Crouzeix Contraction):** Time-constant pre-linear Active-PR Haar null (`0/36` [`0/180`] untrained FP on AR(1) sequences) + finite-$d$ active-subspace Haar gating against anisotropic Voiculescu $\lambda_+^{\text{free}}$ breakdown + Crouzeix–Palencia numerical-range contraction ($\alpha_W(G) < 0$ / $\|A\|_2 \le 1$) catching eigenvalue-stable transient blow-ups.
  - **`Thm U7` (Open Multi-Gen Concept Ecology & Triple-Gate Law):** Upgrades `v1.0.0` Conjecture U4 — exact finite natural stopping, infinitesimal bridge $\left.\frac{d}{d\delta}\operatorname{NS}_\delta(f)\right|_{0^+} \equiv \mathcal{D}_{\text{WH}}(f)$, Borell OU flip extremality, and Triple-Gate admission (Haar $\wedge$ zero + $4\times$ sign-flip ablation $\wedge$ sensitivity ceiling).
  - **`Thm U8` (Multi-Family Fair Quotas, Frozen ETF & Distillation):** Cures sequential Gram–Schmidt tail-family starvation (`0.0000` capture) via exact minimax water-filling, guarantees zero-leakage frozen `bias=False` ETF + $W_\perp P_\perp$ (`wd_perp`) + $P_\perp$ sensitivity feedback, and bounds single-trunk distillation readout discrepancy via $R_{\text{dist}}^2$.

```text
  [Noise Symmetry G_noise] ──(Thm U1 + Cor. U1.1: 0-Face & Cone)──┐
                                                                  v
  Concept Space C0 = (Gr(r, d_in), k*) ── I (Forward / CenteredETFBlock) ──> [theta] in Theta / G_arch
           ^                                                                          |
           |  Delta_rev = (delta_sub, delta_cone, delta_func)             Diagnose: M1-M4, D_WH,
           |  Thm U5 (diff_bn/ln) | Thm U6 (Crouzeix)                     LoRA GL(r), Probe-CKA,
   Water-Filling Quotas | Frozen ETF (+) W_perp P_perp -> Distill         Per-Head Hutch++ VJP,
   Triple-Gate Ecology (Thm U7, G* finite)                                TrainingHealthProbe
           ^                                                                          v
           └──────────────── E (Extraction & Causal Temporal Haar Null) <─────────────┘
                 ProjMean (gd_sv15) | Zero-Diag Gram | PR-CondRepCore
```

### Clean 5-Subpackage Architecture (`small_matrix_rmt v1.1.0`, Zero Duplication, PEP 562 Lazy Load)

All legacy `_compat.py` and `_ce_compat.py` duplication is removed (`105/105` CPU unit tests PASS: `36` Part 1 + `20` Part 2 + `18` Part 3 + `14` `v1.0.0` + `8` `v1.1.0` dynamical + `9` `v1.1.0` runtime). Root `small_matrix_rmt/__init__.py` uses **PEP 562 lazy loading** so importing `small_matrix_rmt.runtime` pulls in **only Python stdlib + `numpy`** (zero `torch`, zero `scipy`). Backward-compatible thin shims `concept_extraction` and `concept_instantiation` (`__version__ = "1.1.0"`) re-export directly from `small_matrix_rmt.{extraction,instantiation}` with identity semantics.

| Submodule | Role in Unified Calculus | Key Public APIs (`v1.0.0` + `v1.1.0`) |
| :--- | :--- | :--- |
| **`small_matrix_rmt.diagnostics`** *(+ top-level Part 1 modules)* | Gauge-quotiented data-free diagnostics ($\Theta/\mathcal{G}_{\text{arch}}$), LoRA $GL(r)$, non-normal stability, per-head VJP & training observer | `diagnose_model`, `diagnose_resmlp`, `diagnose_transformer`, `diagnose_lora_adapter`, `SmallRecurrentTrunk`, `diagnose_recurrent_stability`, `TrainingHealthProbe`, `fast_vjp_m4_bending(..., per_head=True, independent_sketch=True)` |
| **`small_matrix_rmt.instantiation`** *(shim: `concept_instantiation`)* | Forward instantiation ($\mathcal{I}$), **Thm U1** 1-bit quotients, **Thm U5/U8** `CenteredETFBlock` & round-trip defect | `select_onebit_quotient`, `median_sign_1bit_target`, `pairwise_rank_1bit_targets`, `angular_sector_1bit_target`, `cyclic_parity_1bit_target`, `CenteredETFBlock` (`recalibrate_two_pass`, `split_optimizer_param_groups`), `extract_orthogonal_sensitivity`, `compute_round_trip_defect` |
| **`small_matrix_rmt.extraction`** *(shim: `concept_extraction`)* | Post-hoc extraction ($\mathcal{E}$), temporal causal Haar null, Zero-Diag Gram, `gd_sv15` rank check & water-filling fair quotas | `grassmann_proj_mean(..., r_list="gd_sv15")`, `grassmann_spec_gram`, `zero_diag_off_gram_overlap`, `pr_cond_repcore_localize(..., temporal_mode=True)`, `allocate_family_quotas`, `compose_direct_sum_2r(..., max_total_rank=R)`, `compose_grassmann_etf`, `ProjectedTrunkMLP` |
| **`small_matrix_rmt.programming`** | Closed-loop weight programming (`ETF Outline ⊕ Aligned ResidualScratchpad`), **Thm U7** Triple-Gate, **Thm U8** distillation & chunked `encode` | `ConceptCore`, `ResidualScratchpad`, `MultiModelOutlineScratchpad.encode(..., chunk_size=...)`, `ConceptProgram`, `compile_program`, `procrustes_align_frame`, `triple_gate_admit`, `distill_to_single_trunk`, `compose_lora_tsv_polar`, `verify_round_trip` |
| **`small_matrix_rmt.runtime`** *(zero `torch`, zero `scipy`)* | Standalone pure-NumPy statistical inference & FP64 batch/streaming/chunk equivalence verification | `reg_incomplete_beta`, `student_t_test`, `mann_whitney_u`, `exact_signed_auroc`, `NumpyFP64MLP`, `NumpyFP64RecurrentTrunk`, `verify_streaming_fp64_equivalence` |

---

## 10-Rule Operational Playbook (`v1.1.0`)

| # | Operational Rule | Grounding | Exact `small_matrix_rmt v1.1.0` API |
| :-: | :--- | :--- | :--- |
| **1** | Match 1-bit 0-face $\mathcal{H}_0$ to $G_{\text{noise}}$; enable `bias=True` or residual skips for radial targets | Thm U1 + **Cor. U1.1** | `select_onebit_quotient(...)`; `SmallMLP(..., bias=True)` / `SmallResMLP` |
| **2** | Center ReLU-ETF by $\sigma_i/\sqrt{2\pi}$ and keep normalization stats differentiable (`diff_bn`/`diff_ln`) | **Thm U5** | `CenteredETFBlock(..., center_relu=True, norm_mode="diff_bn")` |
| **3** | Keep low-rank readouts & norms in FP32; run 2-pass recalibration after depth/weight locks | **Thm U5(2)–(3)** | `CenteredETFBlock.recalibrate_two_pass(batches)` + FP32 head |
| **4** | Gate recurrent/SSM discovery with time-constant pre-linear Active-PR Haar null (`n_null >= 24`) + `0 FP` untrained control (never $\lambda_+^{\text{free}}$ alone) | **Thm U6(a)–(b)** | `pr_cond_repcore_localize(..., temporal_mode=True, n_null=24)` + `discrepancy_haar_minus_free` |
| **5** | Audit recurrent/SSM couplings with Crouzeix numerical-range contraction ($\alpha_W(G) < 0$ / $\|A\|_2 < 1$), never eigenvalues alone | **Thm U6(c)** | `diagnose_recurrent_stability(mat, mode="continuous"\|"discrete")` |
| **6** | Enforce Triple-Gate Admission (Haar $\wedge$ Zero + Sign-Flip Ablation $\wedge$ Sensitivity Ceiling) and let finite-capacity ecology stop naturally | **Thm U7(a)–(c)** | `triple_gate_admit(...)` / `ConceptProgram.admit_candidate(...)` |
| **7** | Allocate multi-family rank budgets via minimax water-filling fair quotas before cross-family orthogonalization | **Thm U8(a)–(b)** | `allocate_family_quotas(...)` / `compose_direct_sum_2r(..., max_total_rank=R)` |
| **8** | Lock frozen ETF (`bias=False, requires_grad=False`), route novelty through $W_\perp P_\perp$ with dedicated `wd_perp`, and harvest missing concepts via $P_\perp$ sensitivity feedback | **Thm U8(c)(i)–(ii)** | `CenteredETFBlock(..., freeze_etf=True, use_etf_bias=False)` + `split_optimizer_param_groups(wd_base, wd_perp)` |
| **9** | Distill multi-teacher `OutlineScratchpad` to a single inference trunk with micro-batch chunking and verify FP64 streaming equivalence (`< 1e-12`) | **Thm U8(c)(iii)** | `distill_to_single_trunk(...)` + `MultiModelOutlineScratchpad.encode(..., chunk_size=...)` + `runtime.verify_streaming_fp64_equivalence(...)` |
| **10** | Monitor per-head scalar VJPs and early `TrainingHealthProbe` alerts; cross-check rank with `"gd_sv15"` and positive-diagonal Procrustes | Cor. U3.1 + **Thm U5/U8** | `fast_vjp_m4_bending(..., per_head=True)`, `TrainingHealthProbe`, `grassmann_proj_mean(..., r_list="gd_sv15")`, `procrustes_align_frame(...)` |

---

## Epistemic Ledger Summary (50 Criteria = Immutable `45` `v1.0.0` + `5` `v1.1.0` `N = 5`)

**Grand Combined Total (`50` Criteria):** **`11 CORROBORATED`, `1 OUTCOME_A`, `21 PARTIAL`, `17 REFUTED`** — keeping `v1.0.0`'s immutable `45`-criterion 3-tier stratification (**`8` Tier 1, `34` Tier 2, `3` Tier 3**) **100% untouched** (`34/34` pinned JSON SHA-256 digests verified), plus **`5`** dedicated `v1.1.0` Lightweight Prototype (`N = 5`) criteria (**`3 CORROBORATED`, `2 PARTIAL`, `0 REFUTED`**, `0` kill triggers, `6/6` pinned JSON SHA-256 digests in [`AUDIT_LOG.md`](AUDIT_LOG.md) §5; never inflating `v1.0.0`'s `N = 10` Tier-1 count!).

### `v1.1.0` Lightweight Prototype Verification Scorecard (`D1–D5`, `N = 5`, RTX 4080, `443.12s`)

| ID | Focus & Theorem(s) | Gates | Verdict | Verified `N = 5` Highlights & Candid Notes |
| :-: | :--- | :---: | :---: | :--- |
| **`D1`** | Radial Cone (`Cor. U1.1`) & DC Treadmill (`Thm U5`) | `13/13` | **`CORROBORATED`** | Ceilings `(d=4)=0.5000`, `(d=32)=0.8916`; `d=4` unbiased `0.5096` vs biased `0.9791` / ResMLP `0.9673`; `d=32` unbiased `0.8309` (`x_perp ΔProb=0.2187`) vs biased `0.9216` (`0.0992`); `diff_bn` `\|g_DC(0)\|=1.08e-10`, `\|\|mu\|\|_2=1.44` vs detached `17.55` (`t p=2.44e-4`), `PR_uncent=8.47` vs `2.23` (`t p=1.07e-4`), `diff_ln PR=5.79`, `sig_R2=0.9199/0.9525` vs `0.8198`; CUDA BF16 cancel `0.0019 → 0.2279 (128) → 0.7376 (512)`. |
| **`D2`** | Recurrent Causal Haar & Crouzeix (`Thm U6`) | `12/12` | **`CORROBORATED`** | **Causal temporal Haar (`36` slots/seed):** untrained **`0/36` (`0/180`)** FP; nonlinear GRU (`lin_R2=-0.0260`, `val_acc=0.8907`) **`k*=3` (`5/5`)**, `z=[8.94, 10.49, 8.99]`. **Same-op anisotropic `grassmann_proj_mean` (`9` matrices/seed, `d_eff=6 < d=16`):** Voiculescu `λ_+^free=0.7500` **`23.40±1.14` eval FPs (`117` total, `45/45` mats)** vs active-subspace Haar **`0.00` (`0/45`)**, `disc=+0.2108` (`n=5 p_t=1.35e-6`, `n=45 p_t=7.20e-34`). **Separate `9`-matrix `H^T X` confound diagnostic (no `/36`):** `34.80` / `43.40` spikes (`disc=-0.0670`). Cont NN `α=-0.250 → α_W=+3.682, peak=1.186e+17`; Disc NN `ρ=0.850 → \|\|A\|\|_2=2.041, peak=8.951e+11`; normal controls `peak=1.00, risk=False`. *(Signed permutation basis avoids float64 Jordan pseudospectrum drift.)* |
| **`D3`** | Open Ecology Stopping & Triple-Gate (`Thm U7`) | `10/10` | **`CORROBORATED`** | Natural stopping **`r_new=[4, 2, 2, 0]` (`5/5` seeds)**, `z=[11.61, 11.90, 12.61, 0.27]`, `ov=[0.9992, 0.9963, 0.9948]`, `ortho_max<=2.42e-16`; `D_WH=[0.9967, 2.0496, 3.0684]` (`5/5` mono); OU flip (`Borell LB=0.1011`): `[0.1019, 0.1826, 0.2462]` (`5/5` mono & `>=LB`); Triple-Gate: `Core_A` **`5/5`** (`d_flip=4.0000× d_zero`, `S_pert=1.97`), `Core_B` **`0/5`**, `Core_C` **`0/5`** (`S_pert=24.94`). |
| **`D4`** | Fair Quotas, ETF Lock & Distillation (`Thm U8`) | `13/15` | **`PARTIAL`** *(0 kills)* | Seq GS `min_cap=6.39e-32` vs Water-Filling `quotas=[3,3,3,3], min_cap=0.9828` (`5/5`); frozen `bias=False` `drift=0.00, d_cone<=5.55e-17, intr_f64=4.27e-16` vs unfrozen `bias=True` (`leak=0.3630, d_cone=0.0674`); `P_perp` feedback `ortho_max=1.97e-16, ov=0.9951`; distill `R^2=0.9697±0.0011`, `delta_func=0.0303±0.0011`, `ov_u0=0.8807±0.1170`, `delta_sub=0.4479±0.2178`, `delta_cone=0.0049±0.0030`, `composite_c025=0.4491±0.2176`, FP64 stream/chunk `0.00`. *2/15 strict misses: FP32 buffer floor — `core_leak_f32` mean `2.33e-8` / max `2.44e-8` (`41×` below `1e-6` kill bound); `intr_f32` mean `9.70e-8` / max `1.11e-7`.* |
| **`D5`** | Per-Head VJP, HealthProbe & `runtime` | `9/11` | **`PARTIAL`** *(0 kills)* | Head 1 `F_NL=1.0000` (`5/5`), `D_WH` mean `2.0140` (vs pooled `0.0101 / 1.0087`); `TrainingHealthProbe` `TPR=1.00, FPR=0.00`; chunked `encode` VRAM `134.82 → 74.82 MB` (**`44.50%` saved**), `rel_max_diff<=2.72e-7`; `runtime` vs `scipy` `<=5.33e-15`, subprocess zero-`torch`/zero-`scipy` `rc=(0,0)`, 3L `d=64` FP64 recurrent stream `<=3.33e-16`. *2/11 strict misses: 2/5 MC `D_WH` draws `1.9706/1.9721` vs hard `>=2.00`; 1–2 ULP FP32 tiling `abs=2.38e-6` (at `\|y\|_max=8.94`, mean `8.19`) vs hard `<1e-6`.* |

### Immutable `v1.0.0` 3-Tier Foundation (`45` Criteria: `8` Tier 1, `34` Tier 2, `3` Tier 3)

| Epistemic Tier | What Belongs Here | Headline Status & Verified Evidence |
| :--- | :--- | :--- |
| **Tier 1 — Strict Conclusions** (`8`) | Proven `v1.0.0`/legacy theorems (`Thm 1a–1b, 3a–3f, 4b`, Part 2 `Thm 1–4`, Part 3 `Thm 1, 4b`, `Thm U1–U3`, `Cor. U3.1`) + strict `CORROBORATED` suites (`6` historical + **`U2`**, **`U3`**). | **`P1_S2_P2`** (1-bit $r_{\text{bend}}$ `11.41×/15.69×`), **`P1_S3_X1`** (`18.8–22.0×`, signed `1.000`), **`P1_V2_V3`** (LoRA $GL(r) \le 9.41\times 10^{-14}$, `|Z_base|=1.000`, `C_LoRA=1.000`), **`P1_V2_V6`** (FMNIST `D_WH` sep `step 40`; detrended Char-GPT `attn_qk_E_min` `-0.887`), **`P1_V2_V10`** (`≤ 5.19e-9`, safe CLI), **`P2_P3`** (`10/10` LOSO `k*=1→2→3`), **`U2`** (Holm `17/17 < 0.05`: 8-moat `ETF+SP = 0.7127/0.7041` beats all 6 rivals incl. `M=1`; genuine `G=6` Procrustes loop `0.1733` vs `1.4367`, `FR_res +28.33%`), **`U3`** (`U3a` `K=32` `PCA32` `7.04×/1.87×`, `d=1024 73.71 ms`; `U3b` `X_few` `ETF=0.9596`, `rho_4pt=+0.9036`, Leap-4 `1Bit_4D=0.8525`). |
| **Tier 2 — Empirical Regularities & Boundaries** (`34`) | `32` historical + **`U1` (`PARTIAL`)** + **`U4` (`REFUTED`)** establishing reproducible empirical laws and genuine impossibility walls. | Superposition flattening (`C1`, `V7`), Rank Ceiling (`P1_S3_C2`), `HeadQK=0.665` & global `S_struct_trf` limits (`V2`, `V4`), single-layer grokking tie (`V5`), near-linear `p_fold` & `HTSR Pi_1==0.5000` (`V7`), `FR` vs `FT` dichotomy (`V9`), `RMSNorm 0.504` / ReLU `b=-1` collapse (`sparse_k1` `0.8024→0.5389`) / $\rho>2$ walls, **`U1`** (`5/5` diagonal `ov=0.983–0.996`; `PerSampleShift 0.4514`; clean radial `0.7976` → explained by `Cor. U1.1`), **`U4`** (FMNIST `Loc 0.8427` ties wrong-threshold 1-bit `0.8459/0.8467`; Shakespeare LoRA `TSV_ETF_Polar 34.92` ties tuned `TaskArith 35.66` & `NaiveAvg 35.67`). |
| **Tier 3 — Immutable Archive** (`3`) | `3` superseded Stage-2 criteria (`P1_S2_P1`, `P1_S2_P4`, `P1_S2_P5a`) & verbatim predecessor releases. | Preserved bit-for-bit in [`archive/README.md`](archive/README.md): **`6`** legacy EN+ZH papers, **`3`** legacy audit ledgers, **`17`** archived JSONs + **`12`** in-place Part 1 JSONs (`29/29` exact SHA-256). |

---

## Install & Live-Verified CPU Quickstarts

Requires Python `3.9+` (`torch>=2.0`, `numpy>=1.22`, `scipy>=1.9` for full package; **only `numpy>=1.22` for `small_matrix_rmt.runtime`**).

```bash
pip install -e .                  # Full 5-subpackage calculus
pip install -e ".[runtime]"       # Lightweight stats + FP64 verification (zero torch/scipy)
pip install -e ".[figures]"       # Optional matplotlib for regenerating figures
```

### (a) 6-Line Zero-`torch` / Zero-`scipy` `small_matrix_rmt.runtime` Quickstart (Live-Verified)

```python
import sys, numpy as np
import small_matrix_rmt.runtime as rt  # PEP 562 lazy load: zero torch, zero scipy
assert "torch" not in sys.modules and "scipy" not in sys.modules
print("t-test:", {k: round(float(v), 6) for k, v in rt.student_t_test([1.0, 2.0, 3.0], [2.5, 3.5, 4.8]).items() if k in ("t_stat", "p_two_sided")})
print("MWU:", {k: round(float(v), 6) for k, v in rt.mann_whitney_u([1.0, 2.0, 3.0], [2.5, 3.5, 4.8]).items() if k in ("u_stat", "p_two_sided")})
print("FP64:", rt.NumpyFP64MLP.from_state_dict_numpy({"fc1.weight": np.random.default_rng(0).normal(size=(4, 3)), "fc1.bias": np.zeros(4)}, activation="relu").forward(np.ones((2, 3))).shape, "auroc=", round(rt.exact_signed_auroc([2.5, 3.5, 4.8], [1.0, 2.0, 3.0])["auroc"], 4), "torch_or_scipy=", ("torch" in sys.modules or "scipy" in sys.modules))
# -> t-test: {'t_stat': -1.815527, 'p_two_sided': 0.145057}
# -> MWU: {'u_stat': 1.0, 'p_two_sided': 0.2}
# -> FP64: (2, 4) auroc= 0.8889 torch_or_scipy= False
```

### (b) Core Python API (All Unified Submodules — Live-Verified CPU Outputs)

```python
import numpy as np
import torch
import torch.nn as nn
import small_matrix_rmt as smr
import concept_extraction as ce      # thin zero-duplication shim -> smr.extraction (v1.1.0)
import concept_instantiation as ci   # thin zero-duplication shim -> smr.instantiation (v1.1.0)

print("Versions:", smr.__version__, ce.__version__, ci.__version__)
# -> Versions: 1.1.0 1.1.0 1.1.0
torch.manual_seed(0)

# 1. diagnostics: O(d)-invariant ResMLP/CharGPT, GL(r) LoRA, and Cor. U3.1 Output-PCA Hutch++ VJP
resmlp = smr.SmallResMLP(d_in=32, d_model=32, d_out=10, n_blocks=3, use_final_norm=True)
rdiag = smr.diagnostics.diagnose_model(resmlp, n_probes=256)
print("ResMLP:", {k: round(rdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "res_rho_sum", "m3_dag_Z_comp_rms"]})
# -> ResMLP: {'S_struct': 0.0, 'm4_dirichlet_wh': 1.3019, 'res_rho_sum': 0.3982, 'm3_dag_Z_comp_rms': 1.3691}

gpt = smr.SmallCharGPT(vocab_size=65, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_seq_len=64)
gdiag = smr.diagnostics.diagnose_transformer(gpt, seq_len=8, n_probes=128, n_rot=6, compute_m4=True)
print("CharGPT:", {k: round(gdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "attn_qk_E_min", "attn_vo_E_min"]})
# -> CharGPT: {'S_struct': 0.0002, 'm4_dirichlet_wh': 1.0797, 'attn_qk_E_min': 2.2145, 'attn_vo_E_min': 2.3362}

lora_layer = smr.LoRALinear(nn.Linear(64, 64, bias=False), rank=8, alpha=16.0)
nn.init.normal_(lora_layer.lora_B, std=0.05)  # B is zero at init; simulate a trained adapter
ldiag = smr.diagnostics.diagnose_lora_adapter(
    lora_layer.lora_B, lora_layer.lora_A, W_base=lora_layer.weight, scaling=lora_layer.scaling
)
print("LoRA:", {k: round(ldiag[k], 4) for k in ["kappa2", "kappa2_wishart_null", "norm_ratio", "Z_base_mean"]})
# -> LoRA: {'kappa2': 1.2358, 'kappa2_wishart_null': 1.2733, 'norm_ratio': 0.2851, 'Z_base_mean': 0.5869}

mlp_out = smr.SmallMLP([32, 32, 32, 64], activation="gelu", bias=False)
vjp_res = smr.diagnostics.fast_vjp_m4_bending(
    mlp_out, d_in=32, n_probes=256, n_vjp_dirs=32, independent_sketch=True, n_sketch=64, seed=0, device="cpu"
)
print("VJP_H++:", {k: round(float(vjp_res[k]), 4) for k in ["F_NL", "dirichlet_wh", "E_bend", "r_bend"]})
# -> VJP_H++: {'F_NL': 0.1955, 'dirichlet_wh': 1.2997, 'E_bend': 0.0, 'r_bend': 17.6259}

# 2. instantiation: Theorem U1 Symmetry-Center Matching Law (select_onebit_quotient)
for g in ["R2H_Mult", "Shift_c1.5", "AddShift_Mono", "PhaseRot_SO2", "Cyclic_Wrap2pi", "R3_Radial_Mult"]:
    q = smr.instantiation.select_onebit_quotient(g)
    print(f"Quotient[{g}]:", q["quotient"], "|", q["symmetry_group"], "| feasible=", q["feasible"])
# -> Quotient[R2H_Mult]: sign_zero | R_plus_mult | feasible= True
# -> Quotient[Shift_c1.5]: median_sign | R_pos_affine_sym | feasible= True
# -> Quotient[AddShift_Mono]: pairwise_rank | Diff_plus_R | feasible= True
# -> Quotient[PhaseRot_SO2]: angular_sector_1bit | SO2_radial_scale | feasible= True
# -> Quotient[Cyclic_Wrap2pi]: cyclic_parity_1bit | Z_p_cyclic | feasible= True
# -> Quotient[R3_Radial_Mult]: radial_threshold_1bit | O_r_radial_positive | feasible= False

# 3. extraction: Post-hoc GrassmannCore-ProjMean across 3 models sharing rank-4 U0
u0 = smr.sample_orthonormal_basis(r=4, d_in=32, seed=0)
rng = np.random.default_rng(0)
models = []
for _ in range(3):
    net = smr.SmallMLP([32, 32, 32, 1], activation="relu", bias=False)
    w_nuis = rng.normal(size=(32, 32))
    w_nuis = w_nuis - (w_nuis @ u0.T) @ u0
    w1 = 2.5 * (rng.normal(size=(32, 4)) @ u0) + 0.5 * w_nuis
    with torch.no_grad():
        net.linears[0].weight.copy_(torch.tensor(w1, dtype=torch.float32))
    models.append(net)

ext = smr.extraction.grassmann_proj_mean(models, r_out=4, n_null=32, seed=0)
print("Extract:", {"r_hat": ext["r_hat"], "r_used": ext["r_used"],
                   "spectral_cliff": round(float(ext["spectral_cliff"]), 4),
                   "ov_U0": round(float(smr.subspace_overlap_u0(ext["U0_hat"], u0)), 4)})
# -> Extract: {'r_hat': 4, 'r_used': 4, 'spectral_cliff': 0.4673, 'ov_U0': 0.9853}

# 4. programming: ConceptProgram (ETF Outline (+) Aligned ResidualScratchpad) & round-trip verification
assert ce.grassmann_proj_mean is smr.extraction.grassmann_proj_mean
assert ci.select_onebit_quotient is smr.instantiation.select_onebit_quotient

prog = smr.programming.compile_program(
    models, compile_mode="outline_scratchpad", noise_geometry="Shift_c1.5",
    r_concept=4, depth_k=2, residual_rank=8, aligned=True, n_probes=128, n_null=8, n_z=512, seed=0,
)
rt = smr.programming.verify_round_trip(prog, U0_true=u0, n_z=512, seed=0)
print("RoundTrip:", {k: round(float(rt[k]), 4) for k in ["ov_u0", "delta_sub", "delta_cone", "kappa2_sub", "mu_dead"]})
# -> RoundTrip: {'ov_u0': 0.9853, 'delta_sub': 0.1717, 'delta_cone': 0.0, 'kappa2_sub': 1.0, 'mu_dead': 0.0}
```

### Safe `weights_only=True` CLI (All 7 Subcommands — Live-Verified on CPU)

After `pip install -e .`, invoke `small-matrix-rmt` (or `python -m small_matrix_rmt.cli` with `PYTHONPATH=src`). First save the `state_dict` checkpoints from the Python snippet above:

```python
torch.save(resmlp.state_dict(), "resmlp.pt")
for i, mod in enumerate(models):
    torch.save(mod.state_dict(), f"m{i}.pt")
```

Every checkpoint-loading command defaults to **`torch.load(..., weights_only=True)`** (pass `--unsafe-pickle` **only** for trusted pickled `nn.Module` files):

```bash
# 1. instantiate — symmetry-matched 1-bit quotient + canonical ETF core
small-matrix-rmt instantiate --noise-geometry Shift_c1.5 --d-in 32 --r 4 --d-hid 32 --mode ETF --json
# -> onebit_spec.quotient: 'median_sign', core.kappa2_sub: 1.0, core.mu_dead: 0.0, core.delta_cone: 0.0

# 2. diagnose — gauge-invariant ResMLP / MLP / Transformer / LoRA diagnostics
small-matrix-rmt diagnose --ckpt resmlp.pt --arch resmlp \
  --config '{"d_in":32,"d_model":32,"d_out":10,"n_blocks":3,"use_final_norm":true}' \
  --device cpu --n-probes 256 --json
# -> S_struct: 0.0, m4_dirichlet_wh: 1.3019, res_rho_sum: 0.3982, m3_dag_Z_comp_rms: 1.3691

# 3. compare — data-free Probe-CKA / Z_core / C_LoRA transferability gate
small-matrix-rmt compare --ckpt-a m0.pt --ckpt-b m1.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --device cpu --method probe-cka --n-null 8 --json
# -> k_star_pred: 1, z_core_per_layer: [16.08, 6.19]

# 4. extract — post-hoc GrassmannCore-ProjMean / SpecGram extraction (+ optional --localize)
small-matrix-rmt extract --ckpts m0.pt m1.pt m2.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --method proj-mean --r-out 4 --n-null 16 --device cpu --json
# -> method: 'grassmann_proj_mean', r_hat: 4, r_used: 4, spectral_cliff: 0.4673

# 5. compose — zero-retraining multi-concept Layer-1 composition (etf / direct_sum_2r / iso_c / rand_ortho)
# Note: exact kappa2 = 1.000 in ETF-Comp holds for mutually orthogonal input subspaces; overlapping subspaces yield kappa2 >= 1.
small-matrix-rmt compose --ckpts m0.pt m1.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --mode etf --r 4 --d-out 4 --n-iters 100 --device cpu --json
# -> mode: 'etf', w_comp_shape: [4, 32], kappa2: 1.8453, rho_lin: 2.0, welch_bound: 4.0

# 6. program — compile a full ConceptProgram (ETF Outline (+) Aligned ResidualScratchpad)
small-matrix-rmt program --ckpts m0.pt m1.pt m2.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --mode outline_scratchpad --noise-geometry Shift_c1.5 \
  --r-concept 4 --depth-k 2 --residual-rank 8 --n-probes 128 --n-null 8 --device cpu --json
# -> compile_mode: 'outline_scratchpad', onebit_spec.quotient: 'median_sign', core.kappa2: 1.0, core.mu_dead: 0.0, core.depth_k: 2, has_scratchpad: True

# 7. benchmark — O(M d^2) Hutch++ & Cor. U3.1 Output-PCA Stiefel VJP scaling (timings vary by CPU load)
small-matrix-rmt benchmark --widths 32 64 128 --d-out 64 --device cpu --n-probes 64 --n-vjp-dirs 32
# Scalability Benchmark | device=cpu | dtype=torch.float32
#  width |  k2_method |    k2_ms |   k2_err |    m4_ms |    r_pr |      MB
# ----------------------------------------------------------------------
#     32 |      exact |     0.29 |   0.0015 |    30.82 |   14.31 |       -
#     64 |      exact |     0.05 |   0.0192 |     9.18 |   30.54 |       -
#    128 |    hutchpp |     1.45 |   0.0044 |    19.43 |   57.22 |       -
```

*(Note: `compose --mode direct_sum_2r --r 4 --d-out 16` returned `mode: 'direct_sum_2r', w_comp_shape: [16, 32], kappa2: 3.8092, rho_lin: 0.5, rho_relu: 1.0` on the paired checkpoints.)*

---

## Publication Figures (`fig1`–`fig11`)

### `v1.1.0` Dynamical & Ecological Completion (`fig9`–`fig11`, `results/v4_dynamical/`)

| Figure | File | Core Scientific Story |
| :--- | :--- | :--- |
| **Fig 9** | [`figures/fig9_u5_dc_treadmill_and_radial.png`](figures/fig9_u5_dc_treadmill_and_radial.png) | **Corollary U1.1 & Theorem U5 (`D1` `CORROBORATED`):** Conic radial ceilings (`0.500 / 0.892`) & $x_\perp$ leakage, `2500`-step `\|\|mu\|\|_2` / `PR_uncent` curves (Detached vs `diff_bn`/`diff_ln`), and CUDA BF16 cancellation cliff (`0.0019 → 0.2279 → 0.7376`). |
| **Fig 10** | [`figures/fig10_u6_u7_recurrent_crouzeix_ecology.png`](figures/fig10_u6_u7_recurrent_crouzeix_ecology.png) | **Theorems U6 & U7 (`D2`–`D3` `CORROBORATED`):** Causal Haar **`0/36`** (`0/180`) + trained GRU `k*=3`, same-op anisotropic `grassmann_proj_mean` (**`23.40` Voiculescu vs `0.00` active Haar**, `disc=+0.2108`), Crouzeix transient blow-up vs normal control (`peak=1.00`), & `Gen-0..3` natural stopping (`[4, 2, 2, 0]`) + Borell OU flip & Triple-Gate (`5/5, 0/5, 0/5`). |
| **Fig 11** | [`figures/fig11_u8_fair_quota_distill_tooling.png`](figures/fig11_u8_fair_quota_distill_tooling.png) | **Theorem U8 & Tooling (`D4`–`D5` `PARTIAL`):** Seq GS tail starvation (`0.000`) vs Water-Filling (`>=0.983`), frozen ETF lock (`d_cone<=5.55e-17, intr_f64=4.27e-16, core_leak_f32<=2.44e-8 [41×]`), $P_\perp$ feedback (`ov=0.9951`), distill `R^2=0.9697, delta_func=0.0303, ov_u0=0.8807, delta_cone=0.0049` + FP64 stream `0.00`, Per-Head VJP (`F_NL 0.01→1.00`), & `44.50%` chunked VRAM savings. |

### `v1.0.0` Static Unified Calculus (`fig1`–`fig8`, `results/v3_unified/` & Legacy)

| Figure | File | Core Scientific Story |
| :--- | :--- | :--- |
| **Fig 1** | [`figures/fig1_unified_closed_loop_and_gauge.png`](figures/fig1_unified_closed_loop_and_gauge.png) | Unified $\Theta/\mathcal{G} \leftrightarrow \mathcal{I} \leftrightarrow \mathcal{E} \leftrightarrow \oplus_{\text{ETF}}$ schematic, invariance (`≤ 5.1e-12`) across 5 architectures, & `D_WH (Gen < Mem) = 1.000`. |
| **Fig 2** | [`figures/fig2_u1_symmetry_center_matching.png`](figures/fig2_u1_symmetry_center_matching.png) | **Theorem U1 (`U1` `PARTIAL`):** `9×7` symmetry-center heatmap, 4D `PhaseRot` rivals, `PerSampleShift` scope limit (`0.4514`), `NoisyFace_10pct` (`0.9642`), & radial ceiling (`0.5027` vs `0.7976/0.9269`). |
| **Fig 3** | [`figures/fig3_extraction_identifiability_and_depth.png`](figures/fig3_extraction_identifiability_and_depth.png) | Reverse extraction $\mathcal{E}$ (`ProjMean` `+37.6%` vs `SVD-Proj`, `SpecGram` `0/10`), Voiculescu $\lambda_+^{\text{free}}$ & `Zero-Diag Gram`, & LOSO depth ladder (`k*=1→2→3`). |
| **Fig 4** | [`figures/fig4_u2_outline_scratchpad_wall_breaker.png`](figures/fig4_u2_outline_scratchpad_wall_breaker.png) | **Theorem U3 (`U2` `CORROBORATED`):** Breaking 8-moat `DiamondMoat-D2` (incl. `M=1`) + genuine `G=6` Procrustes re-extraction (`0.1733` vs `1.4367`, `FR_res +28.33%`). |
| **Fig 5** | [`figures/fig5_capacity_dichotomy_and_welch_etf.png`](figures/fig5_capacity_dichotomy_and_welch_etf.png) | **Theorem U2:** Three-zone crossover (`Zone A → B → C`), `ETF-Comp` Welch bound attainment, & ReLU `b=-1` / `1-1/ρ` MMSE bounds. |
| **Fig 6** | [`figures/fig6_u3_vjp_scalability_and_closures.png`](figures/fig6_u3_vjp_scalability_and_closures.png) | **Corollary U3.1 (`U3a`)** `Haar16 → Haar32 → PCA32` (`7.04×/1.87×`, `d=1024 73.71 ms`) + **`U3b`** `X_few` `ETF`, `rho_4pt=+0.9036`, & Leap-4 closures. |
| **Fig 7** | [`figures/fig7_u4_real_data_concept_programs.png`](figures/fig7_u4_real_data_concept_programs.png) | **Real Data (`U4` `REFUTED`):** FMNIST (`Loc 0.8427` vs wrong-threshold 1-bit `0.8459/0.8467` tie, `fw/mem=100%`) & Shakespeare LoRA `r=16` (`TSV_ETF_Polar 34.92` vs tuned `TaskArith 35.66`). |
| **Fig 8** | [`figures/fig8_dynamics_multigen_and_ecology_roadmap.png`](figures/fig8_dynamics_multigen_and_ecology_roadmap.png) | Causal grokking lead-time (`V5`), detrended Char-GPT dynamics (`V6`), scarce-data `G=6` contraction (`P3_P5`), & Conjecture U4 roadmap (upgraded by `Thm U7` in `v1.1.0`). |

---

## Reproducing Everything

- **Run all `105` CPU unit tests (zero GPU required):**
  ```bash
  CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p "test_*.py" -v
  ```
  Covers `36` Part 1 (`test_suite.py`) + `20` Part 2 (`test_extraction.py`) + `18` Part 3 (`test_instantiation.py`) + `14` `v1.0.0` (`test_programming_v1.py`) + `8` `v1.1.0` dynamical (`test_dynamical_v11.py`) + `9` `v1.1.0` zero-`torch`/zero-`scipy` runtime (`test_runtime_v11.py`).
- **Verify all `40/40` pinned JSON SHA-256 digests:** `29/29` legacy ([`AUDIT_LOG.md`](AUDIT_LOG.md) §3), `5/5` `v1.0.0` `results/v3_unified/` ([`AUDIT_LOG.md`](AUDIT_LOG.md) §4.1), and `6/6` `v1.1.0` `results/v4_dynamical/` ([`AUDIT_LOG.md`](AUDIT_LOG.md) §5.1).
- **`v1.1.0` Lightweight Prototype GPU Suite (`D1`–`D5`, `N = 5`):** `python experiments/v4_dynamical/run_d_all.py --run` (`443.12s` / `7.4 min` on NVIDIA GeForce RTX 4080; omit `--run` to re-aggregate existing `6/6` strictly finite JSONs under [`results/v4_dynamical/`](results/v4_dynamical/)).
- **`v1.0.0` Unified GPU Suite (`U1`–`U4`, `N = 10`):** `python experiments/v3_unified/run_u_all.py --run` (`3,431.96s` / `57.2 min` on RTX 4080; omit `--run` to re-aggregate existing `5/5` strictly finite JSONs under `results/v3_unified/`).
- **Legacy `v0.2.0` GPU Suite (`V1`–`V10`):** `python experiments/v2/run_v2_all.py --run` (`4,183.0s` on RTX 4080; omit `--run` to re-aggregate immutable `results/v2/*.json`).

---

## Citation & License

Released under the [MIT License](LICENSE).

```bibtex
@misc{small_matrix_weight_physics_v110_2026,
  title        = {Small-Matrix Weight Physics: A Unified Closed-Loop Calculus for Dynamical Contraction, Concept Ecology, Gauge-Invariant Diagnostics, and Weight-Space Programming},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source software and unified monograph (v1.1.0)},
  note         = {MIT License; includes small\_matrix\_rmt v1.1.0 (5 subpackages with zero-torch/zero-scipy runtime), immutable legacy archive, and 50-criterion falsification ledger}
}
```
