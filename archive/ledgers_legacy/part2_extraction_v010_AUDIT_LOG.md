# Pre-Registered Falsification, Provenance & Forensic Audit Log (`AUDIT_LOG.md`)

> **Subproject:** `concept_extraction` v0.1.0 (MIT) — *Post-Hoc Concept Extraction & Weight-Space Superposition Composition* (`projects/posthoc-concept-extraction/`)
> **Parent Repository:** [`../../README.md`](../../README.md) (`Ashrimphorse/small-matrix-weight-physics`, `small_matrix_rmt`)
> **Domain Scope:** 100% domain-neutral mathematical deep-learning physics & weight-space theory.
> **Epistemic Policy:** Every pre-registered prediction (`P1`–`P6`), kill gate, statistical test, code bug, and forensic catch is recorded **verbatim** directly from raw per-seed arrays with **zero retroactive threshold editing, zero sign-flipping, and zero spin**. Stage 2a primary JSON outputs are cryptographically preserved and immutable; the Stage 2b Bug-Fix Addendum is strictly separated under `results/stage2b/`.

> [!NOTE]
> **Attribution / Scope:** The core conjectures and experimental architecture were proposed by the human author. Proofs, code, experiments, and audit-log entries were generated with AI assistance and are included here for full transparency and reproducibility. This ledger is a public record of an AI-assisted conjecture → adversarial critique → proof → pre-registered experiment → independent audit workflow, not a claim of peer-reviewed correctness.

---

## Executive Dual-Ledger Summary

| Audit Phase | Scope & Artifacts | Strict Pre-Registered Tally | Verification Status |
| :--- | :--- | :--- | :--- |
| **Stage 1 Adversarial Critique** | Round-1 drafts of Theory, Literature & Proofs A.1–A.15; 6 independent GPU stress-test probes (`Probes 1, 1D, 2, 3, 3B, 3C, 4, 4C, 5`) | **`5` Round-1 traps caught & closed** (`0 [FATAL]`, `0 [MAJOR]` remaining at Stage 2 entry) | **CONVERGED** |
| **Stage 2a Immutable Primary Run** | `results/stage2a/` (6 JSONs, `N = 10` seeds/cell, `6,362.3s` on NVIDIA RTX 4080, `0` NaN/Inf) | **`1 CORROBORATED` (`P3`) · `1 PARTIAL` (`P6`, 0 kills) · `4 REFUTED` (`P1`, `P2`, `P4` literal gate, `P5`)** | **IMMUTABLE** (`6/6` SHA-256 verified) |
| **Stage 2b Bug-Fix Addendum** | `results/stage2b/` (4 JSONs, `N = 10` seeds/cell, `1,527.6s` on RTX 4080, 3-way disjoint splits, strict two-sided Wilcoxon `p_two_sided`) | **`P1b REFUTED` (split) · `P2b PARTIAL` (0 kills) · `P5b REFUTED` (genuine limit)** | **AUDITED** (`4/4` SHA-256 verified, `19/19` unit tests PASS) |

---

## 1. Stage 1 Independent Adversarial Critique (5 Round-1 Traps Caught & Closed)

Before locking Stage 2, independent algebraic checks and live RTX 4080 adversarial probes caught **five genuine mathematical or empirical traps** in the initial theoretical draft, all resolved and GPU-verified prior to Stage 2 execution:

| # | Pillar | Round-1 Trap Exposed by Independent Probes | Quantitative GPU Probe Evidence | Resolution Locked Before Stage 2 |
| :-: | :---: | :--- | :--- | :--- |
| **1** | **P1** | **Proposition 1 `SVD(NaiveAvg)` SNR Claim & Unfair Raw-Rank Baseline:** Initial draft claimed `SVD(NaiveAvg)` had constant `Θ(1)` SNR ("none" suppression) and compared projected `GrassmannCore-Proj` against raw truncated `SVD(NaiveAvg)` (`0.669`), confounding subspace recovery with ReLU-cone destruction. | For disjoint nuisance spans, per-direction spectral SNR of $\bar{W}_{\text{naive}}$ scales as $O(M)$. Fair cone-preserving **`SVD(NaiveAvg)-Proj`** ($W_1^{(1)} V_{:r} V_{:r}^\top$) reached **`0.7510`** on clean Family B $\mathbb{Z}_{17}$ (matching/exceeding `GrassmannCore-Proj 0.7471`) and `0.7444` on clean Family A (`r_nuis=0`). True collapse occurs under **strong active nuisance ($\gamma \ge 2$)**: `SVD(NaiveAvg)` (`0.02–0.26`) and `SpecGram` (`0.01–0.36`) collapse while `ProjMean` holds **`0.999`** (Probe 2B). | **CLOSED:** Rewrote Prop 1 & Proof A.1 with exact $O(M)$ weak-$\gamma$ behavior, finite-$d$ Wishart variance of $\bar{A}$, and $\gamma > \sqrt{M}$ / $\gamma^2 \ge M$ collapse laws. Added **`Family A-Nuis`**, pre-declared one primary mode per regime, and mandated BOTH raw and fair `SVD(NaiveAvg)-Proj`. |
| **2** | **P1–2** | **Four Theorem Precision Gaps (Thms 1a, 1b/1c, 2a, 2e):** (i) Thm 1a stated $\bar{G}_{\text{spec}}$ is $O(r)$-invariant for arbitrary $A_m$ (contradicting Proof A.2); (ii) Thm 1b/1c treated asymptotic $\lambda_+^{\text{free}}$ as an exact finite-$D$ bound; (iii) Thm 2a omitted Full-Concept Support ($\mathcal{S}_m \supseteq \mathcal{S}_0$); (iv) Thm 2e(1) omitted $L\operatorname{im}(U_B)=\operatorname{im}(U_A)$ and 2e(2)(iii) applied symmetric Schur variance to non-symmetric pullbacks $\mathcal{K}_{QK}/\mathcal{K}_{VO}$. | Probe 2A verified finite-$D=28$ 95th percentile (`0.963`) exceeds asymptotic $\lambda_+^{\text{free}} = 0.952$ (`M=2, r_n=8`), and deterministic $\lambda=1$ false intersections crash `GrassmannCore` (`0.999 → 0.489`) when $r_{\text{nuis}} > D/2$. Probe 1D-B confirmed partial-support tasks yield partial/empty intersections (`0.537`). | **CLOSED:** Patched Thms 1a, 1c, 2a, 2e and Proofs A.2, A.4, A.5, A.9 with exact hypotheses: $O(r)$ scoped to $\bar{P}$ (isotropic for $\bar{G}_{\text{spec}}$), finite-$D$ $\Delta_{\text{emp}}$ in Thm 1c, Condition (0) Full-Concept Support in Thm 2a, and exact subspace & symmetry hypotheses in Thm 2e. |
| **3** | **P3** | **Raw `CondRepCore` Leaked `k=2` on 75% of $D=1$ Seeds & Stalled Below `k=3` on $D=3$:** Unconstrained Haar $Q_b \in O(d_1)$ rotated $W_2^{(2)}$ out of $h_1^{(2)}$'s anisotropic active subspace, creating a `+2σ` bias; `HierNet-2Fold` `M2` under-converged (`0.668`). | Audit Probe 5 caught `D1_FamA`: `Z_mean(2) = 2.07`, `k_preds = [2, 1, 2, 2]` (75% false `k=2` leak). Full-spectrum whitening blew up tail noise (`k=[3,3,3,3]`). Probe 3C verified 3-folding `D3-AbsFold` reaches `FR k*=3: 0.773 vs k=2: 0.660`. | **CLOSED:** Replaced unconstrained Haar with **`PR-CondRepCore`** (block-restricted $Q_{\text{full}}^{(b)} = V_{\text{eff}} Q_b V_{\text{eff}}^\top + \Pi_{\text{eff}}^\perp$ + linear residualization + gate `Z > 2.0 & dC > 0.03`). 4-seed GPU check: `D1_FamA` `4/4` exact `k=1` (`Z(2)=0.99`), `12/12` zero ortho FP, `HierNet-2Fold-Block` `Z(3)=+5.85σ`. Added dual `LinAcc` + `1L-MLP` shortcut logging (G10(2)). |
| **4** | **P4** | **False $b_i < 0$ Dense-Bottleneck Claim, Linear-vs-ReLU Conflation & Missing `Iso-C` Baseline:** Initial §4.2 claimed dense signed `W_comp^{ETF} x` benefits from negative ReLU bias $b_i < 0$ while testing a frozen ReLU trunk and omitting `Iso-C` (ICML 2025). | Probe 4C (`d=16, r=4, M=6, ρ=1.5`, zero-retraining frozen heads) disproved $b_i < 0$ inside signed bottlenecks: `sparse_1of6` collapsed **`0.9939 (linear) → 0.7684 (ReLU b=0) → 0.5488 (ReLU b=-1)`**. In linear residual streams, `ETF` beat **`Iso-C`** (`+3.7..+4.6%` mean / `+5.4..+6.3%` min), `RandOrtho`, and `NaiveTA`. Probe 4B verified Regime I `2r` vs `r` (`+11.1%` on $B^{(A\otimes B)}$). | **CLOSED:** Removed false $b_i < 0$ claim (noting negative gating bias acts *after* decoding in non-negative feature space); split §4.2 & P6b into **Regime II-A (Linear Residual-Stream)** vs. **Regime II-B (Frozen ReLU Layer-1 Trunk)**; added mandatory **`Iso-C`** worst-case min KILL gate. |
| **5** | **P1/P5** | **Fragile Zero-Nuisance Margin in P5 (`RepCore-Distill` vs `B1_only_k2`):** On clean `DiamondMoat-D2`, `RepCore-Distill` (`0.6320`) led `B1_only_k2` (`0.6243`) by only `+0.77%`, omitting `RepCore-Proj` and `AlignCore_k2`. | Mirrors Probe 1B zero-nuisance effect (`B1_only` already achieved `0.9826` overlap on clean Family A because `r_nuis=0`). | **CLOSED:** Added **`DiamondMoat-D2-Nuis`** (active Depth-2 nuisance, `≥ +3%` margin over `B1_only_k2`), plus mandatory `RepCore-Proj` and `AlignCore_k2` baselines. |

### Theorem-by-Theorem Pre-Stage-2 Verification Ledger

| Formal Statement | Verification | Epistemic Category | Exact Scope / Residual Caveat |
| :--- | :---: | :--- | :--- |
| **Proposition 1** (`NaiveAvg`, `SVD(NaiveAvg)`, `AlignCore`) | Verified | Analytical Proposition | Separates $O(M)$ weak-$\gamma$ `SVD(NaiveAvg)` from $\gamma > \sqrt{M}$ collapse and `SpecGram` $\gamma^2 \ge M$ collapse. |
| **Theorem 1a** (`GrassmannCore` Gauge & Intersection) | Proven | Proven Theorem | Exact $O(d) \times O(r)$ for $\bar{P}$; $O(r)$ for $\bar{G}_{\text{spec}}$ strictly when $A_m^\top A_m \propto I_r$. |
| **Theorem 1b** (Free-Probability Bulk Edge $\lambda_\pm^{\text{free}}$) | Proven (Voiculescu $R$-transform) | Proven Asymptotic Theorem | Exact as $D \to \infty$; finite-$D$ tails exceed $\lambda_+^{\text{free}}$ by $O(D^{-2/3})$, handled via `DeflatedNull`. |
| **Theorem 1c** (Finite-$D$ Davis–Kahan & $\gamma$-Invariance) | Proven | Proven Theorem | Requires $r + r_{\text{nuis}} \le r_m$ and $\epsilon < \frac{1}{2}\Delta_{\text{emp}}$. |
| **Theorems 2a–2d** (Identifiability & Impossibility Suite) | Proven | Proven Theorems | Full-Support Cond. (0), Confounder TV bound $1/2$, $\mathbb{Z}_p$ Fourier orthogonality, $O(r)$ vs. $S_r$ cone kink criteria. |
| **Theorem 2e** (Procrustes Absorption & Zero-Diag Gram) | Proven | Proven Theorem | Exact $\mathbb{E}_\Pi = 0$ for discrete $\widetilde{G}^{\text{off}}$; exact Schur variance $\frac{2}{(d_{\text{in}}-1)(d_{\text{in}}+2)}$ for symmetric $\widetilde{G}^{\text{tr}}$ (Haar MC for non-symmetric $\mathcal{K}_{QK}/\mathcal{K}_{VO}$). |
| **Theorem 3a** (Infinite-Line Hessian Depth-2 Obstruction) | Proven | Proven Theorem | Rules out exact zero-error 1L representation; finite-width 32-unit 1L MLPs still achieve coarse full-data approximation (tracked via G10(2)). |
| **Theorem 3b** (`PR-CondRepCore` Restricted Haar & Residualization) | Proven (algebraic invariance) + 4-seed prototype | Proven Null-Invariance + Empirical Law | Norm-preservation identity A.11 exact; ResMLP/Transformer generalization treated as exploratory Stage 2 stress test. |
| **Theorems 4a–4d** (Direct-Sum, Chordal Welch, Linear SNR, $\kappa_2=1$) | Proven | Proven Theorems | Thm 4c exact strictly for linear matched-filter Regime II-A; Regime II-B frozen ReLU tested separately in P6b-B. |

---

## 2. Non-Negotiable Guardrails (`G1`–`G10`) & Pre-Registered Falsification Matrix (`P1`–`P6`)

### 2.1 Guardrails `G1`–`G10`
- **`G1`:** $N \ge 10$ independent seeds/cell, exact non-parametric Wilcoxon / Mann–Whitney U / Spearman, 10,000-draw stratified permutation tests (zero pooled i.i.d. $p$-values).
- **`G2`:** Fair scratch hyperparameter tuning.
- **`G3`:** Paired initialization / reset / readout seeds across arms.
- **`G4`:** Exact $\operatorname{cond}(E) = 1.000$ Helmert-Simplex embeddings & label-level Joint Bayes $\mathbb{P}_{\text{Bayes}}(B_3 \mid B_{\text{src}}) \le 0.55$.
- **`G5`:** Uniform architecture / weight decay within every cell (disclose any cross-cell width difference verbatim).
- **`G6`:** Strictly pre-declared directional signed AUROCs (`exact_signed_auroc`, zero `max(A, 1-A)` sign-flipping) + Bonferroni disclosure on multi-metric tables.
- **`G7`:** Above-chance speedup thresholds.
- **`G8`:** Weakest-link multi-layer scoring.
- **`G9`:** Converged source verification (`M1, M2 >= 0.80` / grokked `> 0.85`) before auditing extractors.
- **`G10` (Stage 1 Additions):** (1) Full-tensor Frobenius norm matching across EVERY trainable tensor including `nn.Embedding` and `W_in` (`rel_err < 1e-6`); (2) Dual shortcut logging on $D \ge 2$ (`LinAcc <= 0.56`, `1L_few <= 0.58`, full-data `1L_full` logged verbatim) + both Frozen (`FR`) and Fine-Tuned (`FT`) curves + per-seed oracle capture (never median-only); (3) Mandatory brutal baselines with zero post-hoc mode cherry-picking.

### 2.2 Pre-Registered Stage 2 Killer Falsification Matrix (`P1`–`P6`)

| ID | Pre-Declared Primary Metric & Brutal Baselines | Strict **CORROBORATE** Gate | Strict **KILL (REFUTE)** Gate *(Any Trigger Kills)* |
| :-: | :--- | :--- | :--- |
| **P1** | Engine A (`GrassmannCore`): primary `ProjMean` ($M \ge 3$ & `FamA-Nuis`), `SpecGram` (Clean $M=2$); compilation `Proj`. Baselines: fair **`SVD(NaiveAvg)-Proj`**, raw `SVD(NaiveAvg)`, `AlignCore`, `NaiveAvg`, `B1_only`, `Memorizer`, `Scratch`, `PurifyCore_L1`. | **(1a)** Clean Fam A & B ($M=3$): beats `Scratch` $\ge +12\%$, beats `AlignCore`/`NaiveAvg`/raw `SVD(NaiveAvg)`/`B1_only` ($p<0.01$ on $\ge 3/4$), overlap $\ge 0.90$ & $\ge$ `SVD-Proj`, $\ge 85\%$ of `PC_L1 - Scratch`. **(1b)** `FamA-Nuis` ($\gamma \in [1.3, 2.5]$): overlap $\ge 0.92$, beats `SVD-Proj`, `SpecGram` ($\gamma \ge 2$), `AlignCore`, `B1_only`, `Scratch` by $\ge +6\%$ ($p < 0.005$). | On `FamA-Nuis`, fails to beat `SVD-Proj` ($\Delta \le 0$ or $p \ge 0.05$); OR on Clean Fam A/B fails to beat `NaiveAvg`/`AlignCore` or captures $< 65\%$ of `PC_L1 - Scratch`. |
| **P2** | Thms 2a–2e: (2a) $\lambda_+^{\text{free}}$ ($D \ge 100$) + $M_{\text{crit}}$ / $r=d$ / Cond-(0); (2b) Confounder swap & $B_3$-release; (2c) $\mathbb{Z}_{17}$ $|S_i \cap S_j|$ correlation; (2d) Thm 2e signed Gram AUROC on `T1_Z17(k=1)` & `T2_ContSeq`. | (2a) `MAE <= 0.05` & exact breakdowns; (2b) sep $\le 55\%$ pre-$B_3$, $\ge 90\%$ overlap post-$B_3$; (2c) $\rho > +0.60, p < 0.01$; (2d) signed AUROC $\ge 0.90$ on both, beating Procrustes $Z(1)$ by $\ge +2.0\sigma$ ($p<0.01$), `FP <= 15%`. | Old Procrustes matches/beats Zero-Diag Gram on `T1_Z17(k=1)` or `T2_ContSeq`; OR Gram `FP > 25%`; OR `MAE > 0.10` at $D \ge 100$. |
| **P3** | Zero-shortcut $D=1,2,3$ hierarchy (5–6L ReLU/GELU MLPs + exploratory ResMLP) with LOSO peak selection (`FR` & `FT`). | Ordering `k*(D=1)=1, k*(D=2)>=2, k*(D=3)>=3`; `D=2` beats `k=1` $\ge +2\%$ FT / $\ge +5\%$ FR ($p<0.01$); `D=3` beats `k=1` $\ge +4\%$ & `k=2` $\ge +1.5\%$ ($p<0.02$); beats `Keep All` on $\ge 2/3$ depths ($\Delta_{\text{spec}} \ge +10\%$). | `Const k=1` matches/beats LOSO on $D=2$ or $D=3$ on both FT & FR; OR `LinAcc > 0.60`; OR `1L_few > 0.62`; OR source `< 0.80`. |
| **P4** | `PR-CondRepCore` (`Z > 2.0 & dC > 0.03`) across $D \in \{1,2,3\}$ + Ortho/Mem controls vs `Const k=1/2/3`, `-layer_idx`, `1[l=1]`. | Per-seed oracle capture beats both `Const k=1` & `Const k=2` ($p<0.05$), $\ge 80\%$ exact `k=1` on $D=1$, $\ge 90\%$ control rej, **stratified `(cell, layer)` 10k perm** `rho > 0, p_two < 0.01`, pooled $\rho$ beats `-layer_idx` & `1[l=1]`. | `Const k=1` OR `Const k=2` matches/beats `PR-CondRepCore`; OR $D=1$ leak $> 30\%$; OR control rej $< 85\%$; OR stratified `(cell, layer)` perm `p_two >= 0.05`. |
| **P5** | Engine B (`RepCore-Distill` & `RepCore-Proj`) on Clean `DiamondMoat-D2` & `DiamondMoat-D2-Nuis` + negative-bias stress ($b_1 \in \{0, -2, -4\}$). | Beats `Scratch` $\ge +6\%$ and beats `PurifyCore_k1`, `AlignCore_k2`, `SVD(NaiveAvg)` ($p<0.01$) on both cells; on `D2-Nuis` beats `B1_only_k2` $\ge +3\%$ ($p<0.01$) and captures $\ge 75\%$ of `PC_k2 - Scratch`; adaptive $\sigma_{\text{probe}}$ rescues $b_1=-4$ active frac $<2\% \to >20\%$. | Fails to beat `PurifyCore_k1` on either cell; OR fails to beat `B1_only_k2` on `D2-Nuis` ($p \ge 0.05$). |
| **P6** | (6a) Regime I `DirectSum_2r` vs `DirectSum_r`, `Rotated_Ortho_Q`, `TaskArith`, single-core, `Scratch`. (6b-A) Regime II-A linear `ETF-Comp` vs **`Iso-C`**, `RandOrtho`, `NaiveTA` (eq & het; mean & **worst-case min**). (6b-B) Regime II-B frozen ReLU + $\kappa_2$. | (6a) `DS2r` beats `TA`/`Scratch` $\ge +10\%$, `Rot` $\ge +2\%$, `Cross >= 0.75` (single-core $\le 0.53$). (6b-A) $\kappa_2 = 1.000 \pm 10^{-4}$, `Sparse >= 0.98`, beats `Iso-C` $\ge +2.5\%$ worst-case min at $\rho=1.5\text{--}2.0$ ($p<0.005$). (6b-B) beats `RO`/`TA` on `PW` ($\rho \in [1.5,3]$) & `Dense` ($\rho \in [1,2]$), dense wall $\le 0.53$ at $\rho=3$. | In (6a), `TA` matches/beats `DS2r`; OR in (6b-A), `Iso-C` or `RandOrtho` matches/beats `ETF-Comp` on worst-case min across `PW` & `Dense` at $\rho=1.5$ ($p \ge 0.05$). |

---

## 3. Stage 2a Independent Audit (`results/stage2a/` — Immutable Primary Record)

**Runtime & Environment:** `6,362.34s` on NVIDIA GeForce RTX 4080, $N = 10$ independent seeds/cell, float64 spectral/gauge/CCA ops. All summary Wilcoxon, Mann–Whitney U, signed AUROC, LOSO, and stratified permutation values were independently re-computed from raw `per_seed` arrays with exact agreement (`< 1e-12`).

### 3.1 Immutable SHA-256 Provenance (`results/stage2a/`)

| File (`results/stage2a/`) | Full SHA-256 Digest | Non-Finite Entries | Re-Calc Match |
| :--- | :--- | :---: | :---: |
| `p1_extraction.json` | `78e280d25b861333caccd4de6af4deab9976380d537a6042f7705ff7c659b8db` | `0` | **EXACT** |
| `p2_identifiability.json` | `f808cc89dba110017316c79437eae27862d66acd143ff53a840c9bfb6487d3d6` | `0` | **EXACT** |
| `p34_depth_hierarchy.json` | `89cd7aacaa18a2a50e47988be4531592b4d05b85ccb430d45328ffdf1d1b2474` | `0` | **EXACT** |
| `p5_repcore.json` | `77d047f31a0a0be2c86aca843b3ddd1e5f73758fe33bd047916add6ddb10d6c8` | `0` | **EXACT** |
| `p6_composition.json` | `cd6b7038a2a723c3f9d8882dca9f2c20e3d37c930ad6a29006de3dc0491375d7` | `0` | **EXACT** |
| `stage2_scorecard.json` | `6712b1bc70c1d54b6a5da797fe35ddd6077a7ef46a8e5401e850d984a6820043` | `0` | **EXACT** |

### 3.2 Guardrail Compliance Audit (`G1`–`G10`)

| Guardrail | Audit Finding | Status |
| :--- | :--- | :---: |
| **G1 (Non-Parametric, Two-Sided)** | `N = 10` seeds/cell, `0` filtered. Verdict scripts used one-sided `p_greater` in several conditionals; independent two-sided re-audit confirms `P3` (`p2 <= 0.0137`) and `P6 II-A` (`p2 = 0.00195`, 10/10 wins) stay solid, while flagging `P4` FR `vs Const_k2` as borderline (`p_gt = 0.0327`, **`p_two = 0.0655`**; FT base-sub `p_two = 0.0031`, FT raw `p_two = 0.0022`). | **PASS** *(caveat noted)* |
| **G2–G3 (Fairness & Paired Seeds)** | Paired init/reset/readout seeds verified. Minor hygiene note: `run_p1_extraction.py` and `run_p5_repcore.py` sliced `X_few = X[:n_few]` (source-training inputs with unseen $B_3$ labels; disjoint `X_va` test set across all arms including `Scratch`). Stage 2b switched to strictly 3-way disjoint `X_tr / X_few / X_va`. | **PASS** *(hygiene note)* |
| **G4 (Helmert-Simplex & JB ≤ 0.55)** | Exact `cond(E) = 1.000000000000001`. Every continuous cell passes `max_jb <= 0.540 <= 0.55`. On `P1 Clean_FamB_Z17_M3`, logged `max_jb = 0.6724` reflected the 58-pair validation subset (`7.25` pairs/bin finite-sample bias); exact population `JB` across all $17^2 = 289$ pairs is **`0.5294 <= 0.55`**. | **PASS** *(finite-val note)* |
| **G5 (Architecture Width Disclosure)** | Uniform within each cell. **Mandatory Disclosure:** `run_p34` used **`d_hid = 32` for `D=1`** (`[32,32,32,32,32,1]`), **`d_hid = 64` for `D=2, 3`** (`[32,64,64,64,64,1]` and `[32,64,64,64,64,64,1]`), and **`d_hid = 48` for `D3_AbsFold`** (`[32,48,48,48,48,48,1]`). | **PASS** *(disclosed)* |
| **G6 (Signed AUROCs)** | `exact_signed_auroc` verified verbatim (`pre_B3 = 0.480`, `T1_Z17 = 0.690` reported un-flipped). | **PASS** |
| **G9 (Source Convergence)** | Transparently logged violations: `P3/P4 D3_AbsFold` (`M1/M2 = 0.626/0.618`, Leap-4 wall); `P5 Clean/Nuis D2` (`src = 0.777/0.773 < 0.80`, `n_tr = 20k`); `P1 FamA_Nuis` (`min_src = 0.570/0.595`, mean `0.938/0.923`); `P2c Z17` (1/10 seeds `0.828 < 0.85`, mean `0.943`). | **AUDITED** |
| **G10(1) (Full-Tensor Norm Match)** | Global max relative error across all 5 scripts = **`2.4557e-8 << 1e-6`** (`p1: 1.77e-8`, `p2_t1: 1.46e-8`, `p2_t2: 2.28e-8`, `p34_mlp: 2.46e-8`, `p34_resmlp: 2.03e-8`, `p5: 1.63e-8`, `p6_i: 1.67e-8`). | **PASS** |
| **G10(2)–(3) (Dual Shortcuts & Baselines)** | All `LinAcc`, `1L_few`, `1L_full`, `FR`, `FT`, `SVD(NaiveAvg)-Proj/Raw`, `Const k=1/2/3`, `-layer_idx`, `1[l=1]`, `DirectSum_r`, `Rotated_Ortho_Q`, `Iso-C(clean/TA)`, `RandOrtho`, `NaiveTA_eq/het` logged verbatim. | **PASS** |

### 3.3 Stage 2a Prediction-by-Prediction Verdicts & Root Causes

- **`P1` — `REFUTED`:**
  - *Passed:* `Clean_FamA_M2` (`SpecGram-Proj`: `10/10 r=4`, `ov=0.9980`, `FR=0.9408` vs `PC_L1 0.8991`, `SVD-Proj 0.8918`, `AlignCore 0.8867`, `Scratch 0.5991`, all `p2=0.00195`); `Clean_FamA_M3` (`ProjMean(GD)-Proj`: `10/10 r=4`, `ov=0.9987`, `FR=0.9379`, **`105.1%` of `PC_L1 - Scratch`**, beats all 4 baselines `p2=0.00195`); `FamA_Nuis_gam1p5_M3` (`gamma_emp=1.46`: `ProjMean(GD)-Proj` `ov=0.9918`, `FR=0.8320` [ETF `0.8438`] crushes `SVD-Proj 0.5773` [`+25.5%, p2=0.00586`], collapses `SpecGram` `0/10` [`0.6100, p2=0.00977`]).
  - *KILL Trigger:* On `Clean_FamB_Z17_M3`, Gavish–Donoho (`2.858 * median(s)`) broke on strongly weight-decayed $\mathbb{Z}_{17}$ spectra (`r_gd=[3,3,0,3,0,3,3,2,1,3]`, `FR=0.6414 < SVD-Proj 0.7000`), whereas `SpecGram-Proj` on the exact same checkpoints hit **`10/10 r=4`, `FR=0.8517`**! Also `FamA_Nuis_gam2plus_M3` MSE distractor weight `0.50` yielded `gamma_emp = 0.97 < 2.0` (`ProjMean 0.8621 > SVD-Proj 0.6917, p2=0.00586`).
- **`P2` — `REFUTED`:**
  - *Passed:* `(2a)` `MAE = 0.0421 (D=32), 0.0162 (D=100), 0.0097 (D=200)`; `r=d` gives `10/10 r_hat=0`; `M=2 < M_crit=3` gives `10.0` false dims vs `0.0` at `M=3`; Cond (0) partial support `recall_full=0.250, ov_true_2d=1.000`. `(2b)` Confounder pre-$B_3$ `r_hat=8.0, AUROC=0.480`, post-$B_3$ `r_hat=4.0, ov_U0=0.9986, ov_Uc=0.0004, AUROC=1.000 (p2=1.83e-4)`. `(2c)` `Z17` p-class (`mean=0.943`, 1 seed `0.828`): `Spearman(|S_i ∩ S_j|, gram_raw) = +0.7119 (p=4.19e-8)`, `power_cos rho=+0.7920 (p=9.23e-11)`. `(2d) T2_ContSeq`: null `0.8815 → 0.0000`, `Z_same 7.566 → 8.776 (p2=0.00195)`, signed **`AUROC=1.000, FP=0.00`**.
  - *KILL Trigger:* `(2d) T1_Z17(k=1)` was trained with **`wd = 0.1` MSE** (`run_p2_identifiability.py:456`) instead of **`wd = 1.0`**, leaving un-decayed init noise in `token_embed`: null vanished (`-5.94e-34` vs Procrustes `0.8656`, `FP=0.00`), yet `Z_same = -0.066` (vs Proc `+0.335`, signed `AUROC = 0.690`).
- **`P3` — `CORROBORATED`:** Exact `10/10` LOSO progression across all 5 converged MLP cells (`JB<=0.524`, `Lin<=0.534`, `1L_few<=0.574`, `M1/M2>=0.812`): `D1_ReLU k*=1 (0.825 vs KA 0.504, p2=0.00195)`, `D1_GELU k*=1 (0.858 vs KA 0.504)`, `D2_ReLU k*=2 (0.785 vs k=1 0.674, +11.1%, p2=0.00195)`, `D2_GELU k*=2 (0.717 vs k=1 0.678, +3.9%, p2=0.0137)`, `D3_HierNet (β=0.10) k*=3 (0.796 vs k=1 0.649 [+14.7%], vs k=2 0.740 [+5.6%], vs KA 0.546 [+25.1%], all p2=0.00195)`. Pure zero-linear `D3_AbsFold` hit the Leap-4 optimization wall (`M1/M2=0.626/0.618`, flat `FR ~0.50`).
- **`P4` — `REFUTED` (Literal Double-Stratification Gate — Independent Adjudication):**
  - *Why primary stays `REFUTED`:* Literal `(cell, layer)` 10,000-draw double-stratified permutation removes 100% of layer and task-depth variation, permuting only 10 i.i.d. replicate seeds per fixed `(cell, layer)` stratum (`mean_within_rho = +0.0474, pooled_perm p_two = 0.6352` [`p_two_within = 0.5172`]; note `stage2_audit.md` §2's `0.629` vs. JSON `0.6352` reflects 10k-draw Monte Carlo permutation seed variation, not rounding — both strictly `>> 0.05` KILL!). Also note strict two-sided `FR` base-subtracted per-seed oracle capture `vs Const_k2`: `0.9191 vs 0.8455 (+7.36%)`, **one-sided `p_gt = 0.0327`, two-sided `p_two = 0.0655`** (driven by `D2_GELU` under-predicting `k=1` on 5/10 seeds: `[1,3,2,3,1,1,1,1,2,2]`).
  - *Exact Deconfounded Results (reported verbatim alongside `REFUTED`):*
    - `FR` raw (un-subtracted): `0.9794 vs k1 0.9232 (p2=3.67e-5), k2 0.9549 (p2=0.00684)`.
    - `FT` base-subtracted: **`0.9593 vs k1 0.8829 (p2=0.00022), k2 0.9118 (p2=0.00309 [0.0031])`**; `FT` raw: **`0.9939 vs k1 0.9833 (p2=0.00036), k2 0.9833 (p2=0.00224 [0.0022])`**.
    - **`LAYER`-stratified (controls `layer_idx` exactly):** `mean_within_rho = +0.3362, p_two = 0.0005`; fixed-layer `n=50` Spearman: **`L1 +0.6294 (p=9.80e-7)`, `L2 +0.8015 (p=2.71e-12)`, `L3 +0.6158 (p=1.93e-6)`**, `L4 -0.3477 (p=0.0134)`, `L5 (n=10) -0.0182 (p=0.960)`.
    - **`CELL`-stratified:** `pooled rho = +0.7979` (beats `-layer_idx +0.7638`, `1[l=1] +0.6841`), `mean_within_rho = +0.7665, p_two = 9.999e-5`.
    - Exact predictions: `D1_ReLU 10/10 k=1`, `D1_GELU 9/10 k=1` (`95%` exact, `5%` leak), `D2_ReLU 10/10 k=2`, `D3_HierNet 5/10 k=2, 5/10 k=3`, `D3_AbsFold 10/10 k=0` fail-closed, **`100%` (`160/160`) control rejection** across MLP, ResMLP (`4Blk_D1`: `[3×9,4]`; `4Blk_D2`: `[1×8,4,5]`), and `T1_Z17 (wd=0.1)` (`[0×9,1]`).
- **`P5` — `REFUTED` (Critical Null Bug Caught + G9 Miss):**
  - *Passed:* Adaptive `sigma_probe` stress test at $b_1 = -4.0$: active neuron fraction `0.00004 → 0.2513`, $R^2$ `0.030 → 0.845`, unseen-$B_3$ `FR` `0.5387 → 0.7744 (+23.6%)`.
  - *Code Bug (`ce_operators.py:1152–1188`):* `_select_repcore_rank_null()` held Layer 1 fixed when calibrating **un-residualized** Layer-2 MAXVAR eigenvalues, driving `null_max ≈ 0.99` and forcing `r_hat = 0` on `10/10` Clean seeds (`r_hat = 1` on `9/10` Nuis seeds). Secondary G9 issue: `n_tr = 20,000` yielded `src = 0.777/0.773 < 0.80`.
- **`P6` — `PARTIAL` (0 Kill Triggers):**
  - `(6a)` Regime I **FULL PASS** (`ov=0.999`): `M=2` `DS2r = 0.9017 / Cross 0.8472` (`> Rot 0.8479, TA 0.7825/0.7725, Core0 Cross 0.4966, Sc 0.6376/0.6262`, all `p2=0.00195`); `M=4` `DS2r = 0.8026 / Cross 0.7196` (`> DSr 0.7348/0.6768 [+6.8%/+4.3%], Rot 0.6906, TA 0.6300/0.6262, Core0 Cross 0.4980`, all `p2=0.00195`).
  - `(6b-A)` Regime II-A **Near-Sweep** (`10/10` seeds won, `p2=0.00195` on every `PW` cell & `Dense` `ρ=1.0–2.0`; `Dense ρ=3.0 diff=+0.0049, p2=0.0371`): exact `kappa2=1.000000`, `tightness_err <= 1.50e-14`, `sparse_k1 = 1.0000` through `ρ=3.0`, chordal Welch attainment (`0.4028 vs 0.4000`, `0.5715 vs 0.5714`, `0.7274 vs 0.7273`); `ρ=1.5` worst-case min gap vs `Iso-C(clean)` **`+3.79%` (PW) / `+5.07%` (Dense)** (`+14.36%/+13.71%` vs `Iso-C(TA)`, `+19.55%/+17.08%` vs `NaiveTA_het`); `ρ=2.0` **`+2.92%` (PW) / `+2.34%` (Dense)** (`0.16%` shy of `+2.50%` CORROBORATE gate!).
  - `(6b-B)` Regime II-B confirms `b=-1` signed-bottleneck collapse (`0.802 → 0.539` at `ρ=1.5`, `0.799 → 0.506` at `ρ=3.0`); hairline retrained-readout dense ReLU misses at `ρ=2.0` (`0.566 vs RO 0.569`) and `ρ=3.0` (`0.538` vs `<= 0.53`).

---

## 4. Stage 2b Bug-Fix Addendum Independent Audit (`results/stage2b/`)

Strictly separated from Stage 2a (`6/6` Stage 2a SHA-256 digests unchanged). Runtime: `1,527.56s` on RTX 4080, $N = 10$ seeds/cell, strictly 3-way disjoint `X_tr / X_few / X_va`, strict two-sided Wilcoxon `p_two_sided`.

### 4.1 Code Patch, Unit Tests & SHA-256 Provenance (`results/stage2b/`)

- **Patch Verified:** Added `"sv15"` and `"energy95"` rank selectors (clamped to `[1, min(m,n)-1]`) and switched `_select_repcore_rank_null()` to Theorem-4 full-trunk input-rotation null (`ws_rot = [ws[0] @ rm] + ws[1:]` for all `layer_k >= 1`; `pr_cond_repcore_localize()` untouched).
- **Pre-Package Unit Tests:** `19/19 PASS` (`2.620s`), including `test_repcore_rank_null_recovers_depth2` and `test_proj_mean_sv15_and_energy95_anisotropic_and_gamma`. (Public `concept_extraction v0.1.0` adds test #20 for `ProjectedTrunkMLP`.)
- **Finiteness & Norm Match:** `0` NaN/Inf across all 4 files; global `max_norm_rel_err = 2.1100e-8 << 1e-6`.

| File (`results/stage2b/`) | Full SHA-256 Digest | Non-Finite Entries | Re-Calc Match |
| :--- | :--- | :---: | :---: |
| `stage2b_p1b.json` | `9ef369cfdc365b25f2c6d64dbbc42bdc9dc927ff4d48e2c4ed09f1272aa62e8e` | `0` | **EXACT** |
| `stage2b_p2b.json` | `01d1dc7270d1eb3197444a862fec833c8bc575700e4ba9c39fd0df8932a564a3` | `0` | **EXACT** |
| `stage2b_p5b.json` | `c14c6ece57d1a5766d6ba3d6aa6be6bc50e94d30520229a7a0bb804babab5c56` | `0` | **EXACT** |
| `stage2b_scorecard.json` | `596163dddda220ff63314d498c25ba0ab8e7d4347233decde812cf8b7e8abd0b` | `0` | **EXACT** |

### 4.2 Stage 2b Verdicts (Strict Two-Sided Tests)

- **`P1b` — `REFUTED` (Split Result):**
  - `FamA_Nuis_gam2plus_M3` (`src = 0.8588`, `gamma_emp = 1.861` [range `1.52–2.22`], `JB_pop = 0.5226`): **`30/30` exact `r_hat = 4`** across `sv15`, `energy95`, and `GD`, while **`SpecGram` collapsed `0/10`** ($1.86^2 = 3.46 > M = 3$). Primary `ProjMean(sv15)-Proj` (`ov = 0.9837`, `FR = 0.8918`, `ETF = 0.9020`, `energy95 = 0.8967`, `GD = 0.9005`) beat ALL 6 baselines at **`p_two = 0.00195`**: `+37.59%` vs fair `SVD(NaiveAvg)-Proj` (`0.5159`), `+29.75%` vs `SpecGram` / `Scratch` (`0.5943`), `+24.04%` vs `NaiveAvg` (`0.6514`), `+15.33%` vs `B1_only` (`0.7385`), `+13.72%` vs `AlignCore` (`0.7546`), capturing `89.3%` (`ETF: 92.1%`) of `PurifyCore_L1` (`0.9283`). (`gam2_ok = False` strictly because mean `γ = 1.86 < 2.00`.)
  - `Clean_FamB_Z17_M3` (3-way split: `185 / 50 / 54` of `289` pairs, `JB_pop = 0.5294`): **64% training fraction fell below $\mathbb{Z}_{17}$'s grokking threshold** (`mean_src = 0.6988, min = 0.537 < 0.80` G9 failure). Un-grokked diffuse spectra forced `sv15`/`energy95` to fail-close `[0]*10` (`FR = 0.4426 = Scratch`), while `SpecGram` still reached `0.6944 > SVD-Proj 0.6296 > PC_L1 0.6074`.
- **`P2b` — `PARTIAL` (0 Kill Triggers):**
  - Retrained `T1_Z17(k=1)` at **`wd = 1.0, steps = 3500`**: grokked cleanly (`mean_src = 0.993/0.997/0.995`, `min >= 0.948`, `k=1` DFT power `67.7%/67.1%`).
  - `gram_null_mean = 3.27e-35` (vs Procrustes `0.4549`); strict signed **`AUROC = 1.000`** (`u=200/200, p_two = 1.20e-5`); `FP@Z>2 = 0.05` (`0/10` Ortho, `1/10` Mem).
  - `Z_gram` beat `Z_proc` on **`10/10` seeds**: median **`+9.420 vs +7.533`** (mean **`+9.401 vs +7.462`**, **`mean_diff = +1.939σ`**, paired `median_diff = +1.870σ`, `p_two = 0.00195`) — **`0.061σ` shy of `+2.0σ`**.
  - Bonus exploratory `PR-CondRepCore` on grokked `T1_Z17`: **`10/10` detected** (`pos_k = [2,1,3,1,2,1,1,3,1,1]`, `pos_z_mean = [+9.40, +1.88, +1.41]`), **`95.0%` (`19/20`) control rejection** (`ortho_k = [0]*10`, `mem_k = [0×9, 1]`).
- **`P5b` — `REFUTED` (Genuine High-Rank Depth-2 Spectral Compression Wall):**
  - Fixed Theorem-4 null cured `r_hat` (`Clean: 8–13`, `null = 0.847 ± 0.011`, `R^2 = 0.948`; `Nuis: 2–6`, `null = 0.862 ± 0.010`, `R^2 = 0.960`) and `n_tr = 40,000` cleared G9 (`src = 0.815/0.804`, `JB <= 0.525`).
  - `RepCore-Distill_k2` (`FR = 0.6303` Clean / `0.5907` Nuis) beat `Scratch` (`0.5637/0.5731`, `p2 <= 0.0488`) and `SVD(NaiveAvg)_k2` (`0.5582/0.5528`, `p2 = 0.00195`), **but strictly trailed `PurifyCore_k1` (`0.6734/0.6752`, `p2 = 0.00195`) and `B1_only_k2` (`0.6817/0.6245`, `p2 <= 0.00391`)**. Single-cut un-residualized MAXVAR thresholding on high-rank (`r=16`, 8-moat, `d_hid=64`) Depth-2 circuits retains only the top `2–13` Layer-1-dominated modes, discarding lower-variance Layer-2 diamond moats.

### 4.3 Independent Forensic Catch: `RepCore-Proj_k2` Reset Bug & `v0.1.0` Fix

> [!WARNING]
> **Forensic Disclosure (`RepCore-Proj_k2`):** Independent recalculation in Stage 2b discovered that `RepCore-Proj_k2` yielded **bit-for-bit identical per-seed accuracies to `B1_only_k2`** on BOTH cells (`0.6817 == 0.6817` Clean, `0.6245 == 0.6245` Nuis; `diff = +0.0000, p_two = 1.000`). **Exact cause:** `ce_operators.repcore_proj(..., layer_k=2)` folded the projection matrix `Pi_A1` into **`linears[2]` (Layer 3)**, which `_eval_arm(..., k_keep=2)` immediately reset (`for i in range(k_keep, len(m.linears)): reset_parameters()`), erasing `Pi_A1` prior to downstream evaluation. Accordingly, **P5a/P5b `RepCore-Proj_k2` numbers are NOT cited anywhere as independent `RepCore-Proj` wins**.
>
> **Public `concept_extraction v0.1.0` Resolution:** The packaged library wraps `Pi_A1` as an explicit **frozen post-activation projection buffer** (`ProjectedTrunkMLP`, verified by unit test **#20**) so downstream layer resets can no longer wipe out the projection.

---

## 5. Final Combined Scientific Ledger (Stage 2a Immutable + Stage 2b Addendum)

| ID | Pillar | Stage 2a Primary (Immutable) | Stage 2b Addendum (Two-Sided) | Final Honest Paper Summary |
| :-: | :-: | :---: | :---: | :--- |
| **P1** | P1-A | `REFUTED` | `REFUTED` *(split)* | Continuous `Clean_FamA M2/M3` PASS (`105%` PC, `ov=0.999`); `FamA-Nuis (γ=1.86)` `30/30 r=4`, **`+37.6%` vs `SVD-Proj` (`p2=0.00195`)**, collapses `SpecGram` (`0/10`); $\mathbb{Z}_{17}$ strong at `80%` train (`SpecGram 0.852`), ungrokked at `64%`. |
| **P2** | P2 | `REFUTED` | **`PARTIAL`** *(0 kills)* | `(2a)` PASS (`MAE 0.010–0.016`), `(2b)` PASS (`0.48→1.00`), `(2c)` `ρ=+0.712 (p=4.19e-8)`, `(2d)` `T2` PASS (`AUROC=1.000, Z=+8.78`) & grokked `T1_Z17` (`null=3.27e-35, AUROC=1.000, +9.42 vs +7.53, ΔZ=+1.94σ, p2=0.00195`, `0.06σ` shy of `+2.0σ`). |
| **P3** | P3 | **`CORROBORATED`** | *(settled)* | Exact `10/10` LOSO `k*=1→2→3` (`p2 <= 0.0137` all 5 MLP cells, `JB<=0.524`, `Lin<=0.534`, `1L_few<=0.574`); pure zero-linear `D3_AbsFold` hits Leap-4 wall (`0.626/0.618`). |
| **P4** | P3 | `REFUTED` *(literal)* | *(explor. `T1`: `10/10` det, `95%` rej)* | Primary stays `REFUTED` (`(cell, layer)` `p2=0.6352`; `FR vs k2 p_gt=0.0327, p2=0.0655`); `FT` beats `k2` (`p2=0.0031` base-sub / `0.0022` raw); `LAYER`-stratified `within-ρ=+0.336 (p2=0.0005)`, `CELL`-stratified `within-ρ=+0.767 (p2=0.0001)`, `95%` D1 exact `k=1`, `10/10` D2_ReLU `k=2`, `100%` (`160/160`) control rejection. |
| **P5** | P1-B | `REFUTED` | **`REFUTED`** *(genuine limit)* | Adaptive `σ_probe` PASS (`b=-4`: `0.004%→25.1%`, `+23.6%` FR); fixed Thm-4 null cured `r_hat` (`8–13/2–6`, `R^2=0.948–0.960`), exposing high-rank 8-moat D2 spectral compression wall (`0.630/0.591 < PC_k1 0.673/0.675`) + `RepCore-Proj_k2` reset caveat. |
| **P6** | P4 | **`PARTIAL`** *(0 kills)* | *(settled)* | Regime I `DS2r` FULL PASS (`ov=0.999`, beats `DSr/Rot/TA/Sc`, `Cross=0.847/0.720`); Regime II-A exact `κ_2=1.000` & Welch eq., beats `Iso-C`/`RandOrtho`/`NaiveTA_het` on `10/10` seeds across `PW` & `ρ=1.0–2.0` Dense (`p2=0.00195`; `ρ=3.0` Dense `p2=0.0371`); Regime II-B confirms `b=-1` collapse & dense wall. |
