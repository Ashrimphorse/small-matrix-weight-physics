# Post-Hoc Data-Free Concept Extraction, Exact Identifiability Boundaries, Multi-Depth Localization, and Tight-Frame Weight-Space Superposition Composition

**Package:** `concept_extraction` v0.1.0 (MIT License) · **Parent Monorepo:** [`small-matrix-weight-physics`](../../README.md) (`small_matrix_rmt`)
**Companion Docs:** [README (`README.md`)](README.md) · [中文论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [Pre-Registered Audit & Falsification Log (`AUDIT_LOG.md`)](AUDIT_LOG.md)
**Domain Scope:** 100% domain-neutral mathematical deep-learning physics and weight-space theory.

> **Attribution & Epistemic Notice:** Core conjectures and structural architecture were proposed by the human author; proofs, code, experiments, and audit-log entries were generated with AI assistance and archived verbatim for reproducibility. Every empirical claim follows a strictly pre-registered **dual ledger**: Stage 2a primary outputs (`results/stage2a/`, `6/6` SHA-256 preserved) are immutable (`1 CORROBORATED | 1 PARTIAL | 4 REFUTED`), and Stage 2b bug-fix addendum results (`results/stage2b/`, `4/4` SHA-256 preserved) are strictly separated and evaluated with exact two-sided non-parametric tests.

---

## Abstract

Can a shared latent concept be extracted strictly **post-hoc, with zero real data, zero shared pretrained anchor ($\theta_{\text{pre}}$), and zero joint retraining**, given only $M \ge 2$ independently initialized neural checkpoints $(\theta^{(1)}, \dots, \theta^{(M)})$ trained on distinct tasks? We develop a four-pillar mathematical theory and open-source operator suite (`concept_extraction v0.1.0`) answering four coupled questions: **(1) Extraction (Pillar 1):** We introduce **Engine A (`GrassmannCore-ProjMean` / `SpecGram`)**, calibrated against an exact Voiculescu free-probability nuisance bulk edge $\lambda_\pm^{\text{free}}(M, \alpha)$, and **Engine B (`RepCore`)**, using pure Gaussian-probe Kettenring–MAXVAR multi-view CCA with weight-anchored adaptive probe scaling. **(2) Identifiability (Pillar 2):** We prove necessary and sufficient weight-space subspace-intersection conditions modulo $\mathcal{G}_{\text{arch}}$ (Theorem 2a), three sharp impossibility theorems—Confounder Entanglement (Theorem 2b), Cyclic-Group $\mathbb{Z}_p$ Fourier Disjoint-Basin Impossibility (Theorem 2c), and $O(r)$ vs. ReLU-cone $S_r$ equivalence (Theorem 2d)—and cure rank-deficient Transformer Procrustes null absorption via Off-Diagonal-Centered Zero-Diagonal Gram Pullbacks (Theorem 2e). **(3) Multi-Depth Localization (Pillar 3):** Grounded in an exact Infinite-Line Hessian Depth-2 Obstruction (Theorem 3a), we build a zero-shortcut pure-math hierarchy ($D = 1, 2, 3$) and derive **`PR-CondRepCore`** (Theorem 3b), an active-PR-subspace restricted Haar continuation null with linear residualization. **(4) Composition (Pillar 4):** We derive closed-form zero-retraining compilation spanning Regime I coordinate-disjoint antithetic direct sums (Theorem 4a) and Regime II Conway–Hardin–Sloane chordal Welch block-ETF tight fusion frames (Theorems 4b–4d), proving an exact linear matched-filter SNR phase law and unifying `small_matrix_rmt` Law 1 ($\kappa_2 = 1.000$), `Iso-C`, and `SVC`.

Across $N = 10$ independent seeds/cell on NVIDIA RTX 4080 (`results/stage2a/` `6,362.3s` + `results/stage2b/` `1,527.6s`, `0` NaN/Inf, full-tensor norm matching `<= 2.46e-8`), our unspun pre-registered evaluation yields: **Stage 2a immutable primary:** `1 CORROBORATED (P3) | 1 PARTIAL (P6, 0 kills) | 4 REFUTED (P1, P2, P4 literal gate, P5)`; **Stage 2b strict two-sided addendum:** `P1b REFUTED (split)`, `P2b PARTIAL (0 kills)`, `P5b REFUTED (genuine high-rank limit)`. Highlights include `FamA-Nuis (γ=1.86)` achieving `30/30` exact `r̂=4` and **`+37.6%`** over fair `SVD(NaiveAvg)-Proj` (`p₂=0.00195`, collapsing `SpecGram` `0/10`), grokked `T1_Z17 (wd=1.0)` achieving `null=3.27e-35`, signed `AUROC=1.000`, and `Z=+9.42 vs +7.53` (`ΔZ=+1.94σ, p₂=0.00195`, `0.06σ` shy of `+2.0σ`), `10/10` exact LOSO depth ordering `k*=1→2→3` (`P3`, `p₂≤0.0137`), `95%` D=1 exact `k=1` / `10/10` D2_ReLU `k=2` / `100%` (`160/160`) control rejection (`P4`, while keeping literal `(cell, layer)` `p₂=0.6352` as `REFUTED`), and exact `κ₂=1.000` Welch-optimal superposition beating **`Iso-C`** on `10/10` seeds across `PW` and `ρ=1.0–2.0` Dense (`p₂=0.00195`; `ρ=3.0` Dense `p₂=0.0371`). Equally important, we expose and transparently disclose genuine limits: ungrokked $\mathbb{Z}_{17}$ at `64%` data fraction, a high-rank 8-moat D2 `RepCore-Distill` spectral compression wall (`0.630/0.591 < PurifyCore_k1 0.673/0.675`), the `D3_AbsFold` Leap-4 stall, signed-bottleneck `b_i < 0` collapse, and a Stage 2 `RepCore-Proj_k2` reset bug fixed in `concept_extraction v0.1.0` (`ProjectedTrunkMLP`).

---

## 0. Introduction & Epistemic Architecture

In the parent baseline [`small-matrix-weight-physics`](../../README.md) (`small_matrix_rmt`), functional symmetry quotients across modern architectures, superposition–HTSR spectral flattening ($\kappa_2 \downarrow$), and joint multi-constraint training (`PurifyCore`) left **four fundamental theoretical problems open**:
1. **Post-Hoc Data-Free Reverse-Path Extraction:** `PurifyCore` required joint retraining from scratch, while post-hoc permutation alignment (`AlignCore`) failed to outperform `NaiveAvg` on modular arithmetic $\mathbb{Z}_p$.
2. **Exact Identifiability Boundaries:** Existing multi-task identifiability theorems (Khemakhem et al., 2020; Roeder et al., 2021; von Kügelgen et al., 2021; Lachapelle et al., 2023; Fumero et al., 2023) live in *activation/generative space*, not *weight-matrix space modulo $\mathcal{G}_{\text{arch}}$*; moreover, unconstrained $O(d_{\text{model}})$ Procrustes suffered null collapse when $V, d_{\text{in}} \le d_{\text{model}}$.
3. **Multi-Depth Compositional Hierarchy ($D = 1, 2, 3$):** Earlier benchmarks contained Depth-1 concepts ($k^* = 1$), allowing a trivial `Constant k = 1` heuristic to rival `Z_core`.
4. **Zero-Retraining Superposition Composition:** Given $M_{\text{core}}$ extracted cores, how do we compile them into a single $d$-neuron trunk with provably minimal cross-concept interference?

Every formal statement below is separated strictly into: **(A) Proven Mathematical Theorems** (Proposition 1, Theorems 1a–1c, 2a–2e, 3a–3b, 4a–4d; full self-contained proofs in **Appendix A.1–A.15**), **(B) Analytical Design Laws**, **(C) Exploratory Stage 1 Prototypes** (used solely to stress-test hypotheses prior to locking Stage 2), and **(D) Audited Stage 2a / Stage 2b Pre-Registered Experiments** (§6–§7).

---

## 1. Pillar 1 — Post-Hoc Data-Free Reverse-Path Operators

### 1.1 Structural Failure Modes of `NaiveAvg`, `SVD(NaiveAvg)`, and `AlignCore`

Suppose $M \ge 2$ models $\theta^{(1)}, \dots, \theta^{(M)}$ are trained **completely independently** from distinct random initializations on distinct source tasks $B_1, \dots, B_M$ sharing latent concept subspace $\mathcal{S}_0 = \operatorname{row}(U_0)$ ($U_0 \in \mathbb{R}^{r \times d_{\text{in}}}$, $U_0 U_0^\top = I_r$, label-level $\mathbb{P}_{\text{Bayes}}(B_j \mid B_{-j}) \le 0.55$). Decompose each Theorem-3 gauge-canonicalized unit-Frobenius Layer-1 weight matrix $\widehat{W}_1^{(m)} \in \mathbb{R}^{d \times d_{\text{in}}}$ as
$$
\widehat{W}_1^{(m)} = A_m U_0 + E_m, \qquad E_m U_0^\top = 0, \qquad \|A_m\|_F^2 = \eta_s, \quad \|E_m\|_F^2 = \eta_n = 1 - \eta_s,
$$
where $\operatorname{row}(E_m) = \mathcal{N}_m \subseteq \mathcal{S}_0^\perp$ is an $r_{\text{nuis}}$-dimensional task-specific nuisance subspace and $\gamma := \|E_m\|_{\text{op}} / \|A_m\|_{\text{op}}$ denotes the nuisance-to-signal operator-norm ratio.

**Proposition 1 (Baseline Failure Modes — Proof in App. A.1).**
1. **`NaiveAvg` ($\bar{W}_{\text{naive}} = \frac{1}{M}\sum_{m=1}^M \widehat{W}_1^{(m)}$):** For independent centered $(A_m, E_m)$, both signal and nuisance total Frobenius energies scale as $1/M$: $\mathbb{E}\|\bar{W}_{\text{naive}}\Pi_{\mathcal{S}_0}\|_F^2 = \eta_s/M$ and $\mathbb{E}\|\bar{W}_{\text{naive}}\Pi_{\mathcal{S}_0}^\perp\|_F^2 = \eta_n/M$, giving constant Frobenius SNR $\eta_s / \eta_n$ in $M$.
2. **`SVD(NaiveAvg)` and Fair Cone-Preserving `SVD(NaiveAvg)-Proj` ($\widehat{W}_1^{(1)} V_{:r} V_{:r}^\top$):** Under disjoint nuisance subspaces in the **weak-nuisance regime ($\gamma < 1$)**, spectral SNR of $\bar{W}_{\text{naive}}$ *does* scale as $O(M)$ (making `SVD(NaiveAvg)-Proj` a formidable weak-nuisance baseline!). However, it fails via two mechanisms: **(a)** *finite-$d$ Wishart cancellation variance* in $\bar{A}^\top \bar{A} = \frac{1}{M^2}\sum_m A_m^\top A_m + \frac{1}{M^2}\sum_{m \neq m'} A_m^\top A_{m'}$ ($O(r/d)$ non-vanishing fluctuation); and **(b)** *strong active-nuisance collapse ($\gamma > \sqrt{M}$)*, where nuisance squared singular values $\Theta(\gamma^2 / M^2)$ overtake signal $\Theta(1/M)$. Likewise, `SpecGram` collapses whenever $\gamma^2 \ge M$. By contrast, **`GrassmannCore-ProjMean` is 100% invariant to $\gamma$**.
3. **`AlignCore` (Hungarian Permutation Matching; Ainsworth et al., 2023):** Suffers **(a)** intra-concept $O(r)$ rotation breakdown (discrete $P \in S_d$ cannot invert continuous $R \in O(r)$, e.g., inside $\mathbb{Z}_p$ Fourier subspaces) and **(b)** slow $O(1/M)$ nuisance variance decay (non-annihilation).

### 1.2 Engine A — Closed-Form Grassmannian Intersection (`GrassmannCore`)

**Definition 1 (`GrassmannCore` Dual Operators).** From unit-Frobenius canonicalized Layer-1 weights $\widehat{W}_1^{(1)}, \dots, \widehat{W}_1^{(M)} \in \mathbb{R}^{d \times d_{\text{in}}}$ with thin SVDs $\widehat{W}_1^{(m)} = U_m \Sigma_m V_m^\top$:
1. **`GrassmannCore-ProjMean`:** Choose active rank $r_m$ (via participation ratio $\lceil\operatorname{PR}\rceil$, Gavish–Donoho `GD`, spectral threshold `sv15` $[\sigma_i > 0.15\sigma_1]$, or `energy95` $[\text{cum } \sigma^2 \ge 0.95]$; Stage 2b added `sv15`/`energy95`), form $P_m := V_{m,:r_m} V_{m,:r_m}^\top$, and average $\bar{P} := \frac{1}{M}\sum_{m=1}^M P_m \in \operatorname{Sym}^+_{d_{\text{in}}}(\mathbb{R})$.
2. **`GrassmannCore-SpecGram`:** Form $G_m^{\text{spec}} := (\widehat{W}_1^{(m)})^\top \widehat{W}_1^{(m)} / \|\widehat{W}_1^{(m)}\|_{\text{op}}^2$ and average $\bar{G}_{\text{spec}} := \frac{1}{M}\sum_{m=1}^M G_m^{\text{spec}}$.

**Theorem 1a (Exact Left-Gauge Invariance & Intersection — Proof in App. A.2).**
*Both $\bar{P}$ and $\bar{G}_{\text{spec}}$ are identically invariant under arbitrary left orthogonal maps $\widehat{W}_1^{(m)} \mapsto Q_m \widehat{W}_1^{(m)}$ ($Q_m \in O(d) \supset S_d$) and positive rescalings $\gamma_m > 0$. Under arbitrary intra-concept rotations $A_m \mapsto A_m R_m$ ($R_m \in O(r)$), $\bar{P}$ is identically invariant for arbitrary (even anisotropic) $A_m$, whereas $\bar{G}_{\text{spec}}$ is $O(r)$-invariant when $A_m^\top A_m \propto I_r$. Moreover:*
1. *For unit $v \in \mathbb{S}^{d_{\text{in}}-1}$, $v^\top \bar{P} v = 1 - \frac{1}{M}\sum_{m=1}^M \sin^2\theta(v, \mathcal{S}_m) \in [0, 1]$, so $\bar{P}v = v \iff v \in \bigcap_{m=1}^M \mathcal{S}_m$.*
2. *For $M = 2$, eigenvalues of $\bar{P}$ on $\mathcal{S}_1 + \mathcal{S}_2$ are identically $\cos^2(\theta_j / 2)$ and $\sin^2(\theta_j / 2)$, where $\theta_j$ are the exact Björck–Golub (1973) principal angles.*

**Theorem 1b (Exact Asymptotic Free-Probability Nuisance Bulk Edge — Proof in App. A.3).**
*Let $\mathcal{S}_m = \mathcal{S}_0 \oplus \mathcal{N}_m$ with $\dim(\mathcal{S}_0) = r < d_{\text{in}}$, $D := d_{\text{in}} - r$, $\dim(\mathcal{N}_m) = r_{\text{nuis}}$, and $\alpha := r_{\text{nuis}} / D \in (0, 1)$. As $D \to \infty$ with freely independent Bernoulli($\alpha$) projections $P_{\mathcal{N}_m}$, the limiting non-atomic spectral support of $\bar{P}|_{\mathcal{S}_0^\perp}$ has exact edges*
$$
\lambda_\pm^{\text{free}}(M, \alpha) = \frac{1 + (M - 2)\alpha \pm 2\sqrt{(M - 1)\alpha(1 - \alpha)}}{M},
$$
*with atoms of mass $\max(0, 1 - M\alpha)$ at $0$ and $\max(0, M\alpha - (M - 1))$ at $1$. A strict asymptotic gap separating $\lambda = 1$ from the nuisance bulk exists iff $\alpha < 1 - \frac{1}{M}$ (i.e., $M > (1-\alpha)^{-1}$), with exact closed-form gap:*
$$
\Delta_{\text{gap}}(M, \alpha) := 1 - \lambda_+^{\text{free}}(M, \alpha) = \frac{\left(\sqrt{(M - 1)(1 - \alpha)} - \sqrt{\alpha}\right)^2}{M} > 0.
$$
*Special cases:* $M = 2$ recovers the Wachter/Jacobi edge $\frac{1}{2} + \sqrt{\alpha(1-\alpha)}$ (Wachter, 1980); $\alpha \to 0^+$ yields $1/M$; $M \to \infty$ gives $\Delta_{\text{gap}} \to 1 - \alpha$. At small finite $D$, upper tails slightly exceed $\lambda_+^{\text{free}}$, handled via sequential **`DeflatedNull`** (iteratively restricting Haar rotations $R_b \in O(d_{\text{in}} - k + 1)$ to $\Pi_{<k}^\perp = I - U_{<k}^\top U_{<k}$ and stopping when $\lambda_k \le \mu_k^{\text{null}} + 2.5\max(\sigma_k^{\text{null}}, 0.01)$).

**Theorem 1c (Finite-$D$ Davis–Kahan Recovery & Amplitude-Invariant Nuisance Annihilation — Proof in App. A.4).**
*At finite $D$ with $\Delta_{\text{emp}} := 1 - \lambda_{\max}(\bar{P}|_{\mathcal{S}_0^\perp}) > 0$, if $\|\widehat{P}_m - P_m\|_{\text{op}} \le \epsilon < \frac{1}{2}\Delta_{\text{emp}}$ and $\tau_{\text{null}} \in (1 - \Delta_{\text{emp}} + \epsilon, 1 - \epsilon)$, then: (1) $\hat{r} = r$ identically; (2) $\|\sin\Theta(\widehat{\mathcal{S}}_0, \mathcal{S}_0)\|_{\text{op}} \le \epsilon / (\Delta_{\text{emp}} - 2\epsilon)$; and (3) compiling $W_{1,\text{core}}^{\text{proj}} := \widehat{W}_1^{(1)} (\widehat{U}_0^\top \widehat{U}_0)$ bounds orthogonal nuisance energy by $\epsilon^2 / (\Delta_{\text{emp}} - 2\epsilon)^2$ independently of $\gamma = \|E_m\|_{\text{op}}/\|A_m\|_{\text{op}}$ (provided $r + r_{\text{nuis}} \le r_m$).*

Two closed-form Layer-1 compilation modes map orthonormal $\widehat{U}_0 \in \mathbb{R}^{\hat{r} \times d_{\text{in}}}$ to $W_{1,\text{core}} \in \mathbb{R}^{d \times d_{\text{in}}}$: **Mode A1 (`Proj`)** $W_{1,\text{core}}^{\text{proj}} = \widehat{W}_1^{(1)} \widehat{U}_0^\top \widehat{U}_0$ (preserving source cone geometry), and **Mode A2 (`ETF`)** $W_{1,\text{core}}^{\text{ETF}} = F_{\text{anti}} \widehat{U}_0$ with $F_{\text{anti}} = [Q_f; -Q_f]/\sqrt{2}$ (exact $\kappa_2 = 1.000$ on $\widehat{\mathcal{S}}_0$).

### 1.3 Engine B — Pure-Gaussian-Probe Multi-View Intersection (`RepCore`)

**Definition 2 (`RepCore` Dual Kettenring–MAXVAR CCA & Self-Compilation).** For layers $\ell \ge 2$ where weight matrices no longer share a common coordinate basis, draw $N$ i.i.d. synthetic Gaussian probes $Z \sim \mathcal{N}(0, \sigma_{\text{probe}}^2 I_{d_{\text{in}}})$ (zero real data!). Let $Q_\ell^{(m)} \in \mathbb{R}^{N \times r_\ell^{(m)}}$ contain left singular vectors of centered activations $\bar{\Phi}_\ell^{(m)}(Z)$ satisfying $\sigma_i^2 > \rho_{\text{reg}} \sigma_1^2$ ($\rho_{\text{reg}} = 2 \times 10^{-3}$). Concatenating $\mathbf{Q}_\ell = [Q_\ell^{(1)}, \dots, Q_\ell^{(M)}]$, diagonalize $\mathbf{C}_\ell := \frac{1}{M}\mathbf{Q}_\ell^\top \mathbf{Q}_\ell$ (exact $GL(d_\ell)$ invariance), obtaining canonical functions $\psi_{\ell,j}(Z) := \sqrt{N/(M\mu_j)}\,\mathbf{Q}_\ell v_j$.
- **Rank Null Calibration (Stage 2b Fix):** For *un-residualized* total Layer-$k$ manifolds $\Psi_k$, calibrate eigenvalues against a **Theorem-4 full-trunk input-rotation null** ($W_1^{(m)} R_b$, $R_b \sim \operatorname{Haar}(O(d_{\text{in}}))$); holding Layer 1 fixed falsely suppresses $\hat{r} \to 0$ (§6.5).
- **Mode B1 (`RepCore-Proj`):** Ridge-fit $H_{k^*}^{(1)} A_1 \approx \Psi_{k^*}$, orthonormalize $Q_{A_1}$, and apply $\Pi_{A_1} = Q_{A_1} Q_{A_1}^\top$ as an **explicit frozen post-activation buffer** (`ProjectedTrunkMLP` in `concept_extraction v0.1.0`; see §7.1 for the Stage 2 reset caveat!).
- **Mode B2 (`RepCore-Distill`):** Train a clean $k^*$-layer student trunk minimizing $\mathbb{E}_{z\sim\mathcal{N}(0,\sigma_{\text{probe}}^2 I)}\|W_{\text{read}} h_{k^*}^{\text{core}}(z) - \Psi_{k^*}(z)\|_2^2$.
- **Weight-Anchored Adaptive Probe Scale:** To mitigate dead ReLU collapse under negative biases $b_{1,i} \ll 0$, set $\sigma_{\text{probe}} := \max(1.0, 1.5\operatorname{median}_i(|b_{1,i}|/\|(W_1)_{i,:}\|_2))$ strictly from weights. *(Bounded limitation: does not resolve arbitrary off-origin data mean shifts $\mu \neq 0$.)*

| Operator / Baseline | Real Data | Joint Train | Gauge Invariance | Strong Nuisance ($\gamma > \sqrt{M}$) | Intra-$O(r)$ | Deep $D \ge 2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PurifyCore` (Upper Bound)** | Yes | Yes | N/A | Implicit (WD + multi-head) | Yes | Yes |
| **`GrassmannCore-ProjMean`** | **0** | **0** | Exact $O(d)\times O(r)$ | **Invariant ($\forall \gamma$)** | **Exact** | Layer 1 |
| **`GrassmannCore-SpecGram`** | **0** | **0** | Exact $O(d)$ ($O(r)$ iso.) | Fails ($\gamma^2 \ge M$) | Isotropic | Layer 1 |
| **`RepCore-Distill / Proj`** | **0** *(probes)* | **0** | Exact $GL(d_\ell)$ | Spectral-thresholded | **Exact** | Low-rank $D\ge 2$ *(wall at $r=16$)* |
| **`SVD(NaiveAvg)-Proj`** *(fair baseline)* | 0 | 0 | None | Collapses ($\gamma > \sqrt{M}$) | Weak $\gamma$ only | Layer 1 |
| **`AlignCore` / `NaiveAvg`** | 0 | 0 | $S_d \times \mathbb{R}_{>0}$ / None | $O(1/M)$ / None | **No** | Weak / No |

---

## 2. Pillar 2 — Exact Weight-Space Identifiability & Impossibility Theorems

**Theorem 2a (Necessary & Sufficient Weight-Subspace Identifiability — Proof in App. A.5).**
*Let $\mathcal{S}_m \subset \mathbb{R}^{d_{\text{in}}}$ ($m=1\dots M$) be active Layer-1 subspaces associated with $\mathcal{S}_0$ ($\dim=r$) and nuisance $\mathcal{N}_m = \mathcal{S}_m \cap \mathcal{S}_0^\perp$ ($\dim=r_{\text{nuis}}$, $D=d_{\text{in}}-r$, $\alpha=r_{\text{nuis}}/D$). Then $\bigcap_{m=1}^M \mathcal{S}_m = \mathcal{S}_0$ iff:*
- *(0) Full-Concept Support:* $\mathcal{S}_m \supseteq \mathcal{S}_0$ for every $m$ (partial support yields $\bigcap \mathcal{S}_{0,m} \subsetneq \mathcal{S}_0$);
- *(1) Rank Ceiling:* $r < d_{\text{in}}$ and $r_{\text{nuis}} < D$ (explaining `small_matrix_rmt`'s `C2` failure where $r = d_{\text{in}}$);
- *(2) Zero Common Nuisance:* $\bigcap_{m=1}^M \mathcal{N}_m = \{0\}$;
- *(3) General-Position Task Floor:* For Haar-generic $\mathcal{N}_m$, Condition (2) holds a.s. iff $M \ge M_{\text{crit}} := \lceil (1-\alpha)^{-1} \rceil$, and a strict asymptotic spectral gap $\Delta_{\text{gap}}(M, \alpha) > 0$ holds iff $M > (1-\alpha)^{-1}$.

**Theorem 2b (Confounder Entanglement Impossibility — Proof in App. A.6).**
*If all $M$ source tasks depend on both $\mathcal{S}_0$ and a shared orthogonal confounder $\mathcal{S}_{\text{conf}} \perp \mathcal{S}_0$ such that $(\theta^{(1)}, \dots, \theta^{(M)})$ is exchangeable under $R_{\text{swap}} \in O(d_{\text{in}})$ swapping $\mathcal{S}_0 \leftrightarrow \mathcal{S}_{\text{conf}}$, then NO data-free $O(d_{\text{in}})$-equivariant operator separates $\mathcal{S}_0$ from $\mathcal{S}_{\text{conf}}$ better than chance (error lower bound $\frac{1}{2}$). Breaking entanglement requires at least one unconfounded task $B_{M+1}$ omitting $\mathcal{S}_{\text{conf}}$.*

**Theorem 2c (Cyclic-Group $\mathbb{Z}_p$ Fourier Multiplicity & Disjoint-Basin Impossibility — Proof in App. A.7).**
*For odd prime $p$ ($F=(p-1)/2$) with $\operatorname{cond}(E)=1.000$ Helmert-Simplex embeddings decomposing $\mathbb{R}^{2(p-1)} = \bigoplus_{k=1}^F V_k$ ($\dim V_k = 4$), suppose independent grokked models support sparse Fourier subsets $S_m \subseteq \{1,\dots,F\}$. Then: (1) $\bigcap_{m=1}^M \mathcal{S}_m = \bigoplus_{k \in \bigcap S_m} V_k$ of exact rank $4|\bigcap S_m|$; (2) if $\bigcap S_m = \emptyset$, no eigenvalue of $\bar{P}$ equals $1$ and Transformer embedding Grams satisfy $\langle E_A E_A^\top, E_B E_B^\top \rangle_F = 0$ identically; and (3) for uniform random size-$s$ subsets ($M=2$), $\mathbb{P}(S_1 \cap S_2 \neq \emptyset) = 1 - \binom{F-s}{s}/\binom{F}{s}$ ($2s \le F$) and $1$ whenever $s > (p-1)/4$.*

**Theorem 2d (Subspace $O(r)$ vs. ReLU-Cone $S_r$ Identifiability — Proof in App. A.8).**
*Subspace/Gram operators identify strictly modulo $O(r)$ (leaving $\Pi_{\mathcal{S}_0} = U_0^\top U_0$ invariant). Breaking $O(r)$ down to signed permutations $S_r$ requires shared non-smooth polyhedral ReLU kink hyperplanes $\{u_j^\top x + c_j = 0\}_{j=1}^r$ across all $M$ tasks.*

**Theorem 2e (Rank-Deficient Procrustes Null Absorption & Exact Zero-Diagonal Gram Fix — Proof in App. A.9).**
*Let $E_A, E_B \in \mathbb{R}^{n \times d_{\text{model}}}$ be unit-Frobenius embedding/input matrices with $n \le d_{\text{model}}$.*
1. ***Procrustes Absorption:*** *When $\Sigma_A = \Sigma_B = r_E^{-1/2} I_{r_E}$ and $L \in O(n)$ satisfies $L\operatorname{im}(U_B) = \operatorname{im}(U_A)$, unconstrained $O(d_{\text{model}})$ Procrustes absorbs 100% of $L$: $\max_{Q \in O(d_{\text{model}})} \langle E_A, (L E_B) Q^\top \rangle_F = \|E_A^\top L E_B\|_* = 1.000$.*
2. ***Exact Fix:*** *Let $G(E) := E E^\top$. For discrete tokens ($n=V$), double-center $\widetilde{G} = H G H$, zero the diagonal, and center off-diagonals ($\widetilde{G}_{ij}^{\text{off}} = \widetilde{G}_{ij} - \bar{g}_{\text{off}}$ for $i\neq j$, where $\bar{g}_{\text{off}} = -\operatorname{Tr}(\widetilde{G})/(V(V-1))$). For continuous inputs ($n=d_{\text{in}}$), use traceless $\widetilde{G}^{\text{tr}} = G - \frac{\operatorname{Tr}G}{d_{\text{in}}}I_{d_{\text{in}}}$. Define $C_{\text{Emb}}^{\text{Gram}}(E_A, E_B)$ as the Frobenius cosine of $\widetilde{G}^{\text{off}}$ (or $\widetilde{G}^{\text{tr}}$), plus pullbacks $\mathcal{K}_{QK} = E M_{QK} E^\top$, $\mathcal{K}_{VO} = E M_{VO} E^\top$. Then: **(i)** exact $\mathcal{G}_{\text{res}} \times (GL(d_h)^2)^H$ invariance with zero Procrustes fitting; **(ii)** exact discrete null mean $\mathbb{E}_\Pi[C_{\text{Emb}}^{\text{Gram}}(E_A, \Pi E_B)] = 0$; and **(iii)** exact continuous null mean $0$ and Schur variance $\frac{2}{(d_{\text{in}}-1)(d_{\text{in}}+2)}$ for symmetric $\widetilde{G}^{\text{tr}} \in \mathcal{V}_0$ (Haar-$O(d_{\text{in}})$ MC for non-symmetric $\mathcal{K}_{QK}, \mathcal{K}_{VO}$).*

---

## 3. Pillar 3 — Deep Compositional Hierarchy ($D = 1, 2, 3$) & `PR-CondRepCore`

**Theorem 3a (Infinite-Line Hessian Obstruction for 2D Diamond Moats — Proof in App. A.10).**
*For any finite-width 1-hidden-layer ReLU network on $s \in \mathbb{R}^2$, its distributional Laplacian is supported on entire unbounded straight lines. Hence NO finite-width 1-hidden-layer ReLU network represents the compact-contour 2D $L_1$-Diamond Moat $\phi_{\text{moat}}(s_1, s_2) = \big||s_1| + |s_2| - c_1\big| - \mu_2$ ($c_1 > 0$) identically, whereas a 2-hidden-layer ReLU network represents it exactly with 6 neurons (4 computing $|s_1|, |s_2|$; 2 computing $(r-c_1)_+$ and $(c_1-r)_+$).*

*Benchmark Suite ($x \sim \mathcal{N}(0, I_{32})$, Walsh–Hadamard tasks ensuring `JB ≤ 0.55`):*
- **`D=1` (`Family A`):** $z^{(1)} = s = U_0 x \in \mathbb{R}^8$, tasks are Hadamard sign sums of $q_j = s_{2j} s_{2j+1}$.
- **`D=2` (`DiamondMoat-D2`):** $v_j = \operatorname{zscore}(||s_{2j}|+|s_{2j+1}| - 1.25| - 0.55)$ ($j=0..3$); $B_m = \mathbf{1}[h_m^\top v > 0]$. *(Finite-width 32-unit 1L MLPs can coarsely approximate moats on full data — `1L_full=0.776` — so `G10(2)` logs `LinAcc`, `1L_few`, and `1L_full` verbatim!)*
- **`D=3` (`HierNet-2Fold-Block`, $\beta=0.10$):** Two disjoint 4D orthogonal block foldings $\psi_\beta(u)=\operatorname{zscore}(|u|-\sqrt{2/\pi}+\beta u)$, retaining a Leap-$\le 2$ staircase (Abbe et al., 2023). Pure zero-linear 3-fold **`D3-AbsFold`** (`16→8→4→|v|`) tests the Leap-4 optimization limit.

**Theorem 3b (`PR-CondRepCore`: Active-PR-Subspace Restricted Haar Null & Linear Residualization — Proof in App. A.11).**
*Given synthetic probes $Z \sim \mathcal{N}(0, \sigma_{\text{probe}}^2 I_{d_{\text{in}}})$ and hidden trajectories $h_\ell^{(1)}, h_\ell^{(2)}$:*
1. *Linear Residualization ($\ell \ge 2$):* Project $\widetilde{H}_\ell^{(m)} := (I - B_{<\ell} B_{<\ell}^\top)\bar{H}_\ell^{(m)}$ where $B_{<\ell}$ spans $\operatorname{span}(H_{\ell-1}^{(1)}, H_{\ell-1}^{(2)})$ ($\sigma_i^2 > 10^{-3}\sigma_1^2$), stripping linear Layer-$(\ell-1)$ echoes.
2. *Metric:* Mean ridge-regularized top-$q$ squared canonical correlation $T_{\text{CCA}}(\ell) = \frac{1}{q}\sum_{j=1}^q \rho_j^2(\widetilde{H}_\ell^{(1)}, \widetilde{H}_\ell^{(2)})$ ($q=4, \lambda=2\times 10^{-2}\sigma_1^2$).
3. *Active-PR Restricted Haar Null:* At $\ell=1$, use exact input Haar $W_1^{(2)} R_b$. At $\ell \ge 2$, hold $h_{\ell-1}^{(2)}(Z)$ fixed, let $V_{\text{eff}} \in \operatorname{St}(r_{\text{eff}}, d_{\ell-1})$ with $r_{\text{eff}} = \lceil\operatorname{PR}(\bar{H}_{\ell-1}^{(2)})\rceil$, and apply $Q_{\text{full}}^{(b)} := V_{\text{eff}} Q_b V_{\text{eff}}^\top + (I - V_{\text{eff}} V_{\text{eff}}^\top)$ ($Q_b \sim \operatorname{Haar}(O(r_{\text{eff}}))$). This preserves exact active-subspace Frobenius norm $\|W_\ell^{(2)} Q_{\text{full}}^{(b)} V_{\text{eff}}\|_F^2 = \|W_\ell^{(2)} V_{\text{eff}}\|_F^2$, eliminating both input-rotation $L^2$ contamination AND dead-neuron anisotropy bias without inflating tail-PC noise! (ResMLP applies right-restricted $Q_{\text{full}}^{(b)}$ to block input $\operatorname{RMSNorm}(h_{\ell-1}^{(2)})$ on branch deltas $\Delta h_\ell$; Transformers use Theorem 2e `zero_diag_off_gram_overlap` at Layer 1 and token-probe residualization thereafter.)
4. *Prefix Gate:* $k^*_{\text{pred}} := \max\{k : \forall \ell \le k,\; Z_{\text{cond}}(\ell) > 2.0 \land \Delta C(\ell) > 0.03\}$.

---

## 4. Pillar 4 — Zero-Retraining Composition & Tight-Frame Superposition Closure

Given $M_{\text{core}}$ mutually orthogonal extracted concept bases $U_a \in \mathbb{R}^{r \times d_{\text{in}}}$ ($U_a U_b^\top = \delta_{ab} I_r$), define $\rho_{\text{lin}} := M_{\text{core}} r / d$ and $\rho_{\text{ReLU}} := 2 \rho_{\text{lin}}$.

**Theorem 4a (Regime I: Antithetic Disjoint Direct-Sum vs. ReLU Mixing — Proof in App. A.12).**
*For $\rho_{\text{ReLU}} \le 1$, compiling $W_{\text{comp}}^{\text{DirectSum}} := \bigoplus_{a=1}^{M_{\text{core}}} [Q_a U_a; -Q_a U_a]/\sqrt{2}$ ($Q_a \in \operatorname{St}(r_a, d_a/2)$) guarantees: (1) **exact zero cross-concept ReLU interference** under simultaneous dense activation, with exact linear reconstruction $s_a = \sqrt{2}\,Q_a^\top(h_{\mathcal{I}_a^+} - h_{\mathcal{I}_a^-})$; (2) strictly positive ReLU coordinate-mixing penalty under any generic $Q_{\text{mix}} \in O(d)$ preserving $Q_a^\top Q_b = 0$; and (3) zero-retraining unlocking of unseen cross-concept bilinear tasks $B^{(a\otimes b)} = \mathbf{1}[s_a^\top s_b > 0]$ (where single-core models sit at `50.0%` chance).*

In **Regime II ($\rho := \rho_{\text{lin}} = Mr/d > 1$)**, compile $W_{\text{comp}}^{\text{ETF}} := \rho^{-1/2}\sum_{a=1}^M Q_a U_a$ ($Q_a \in \operatorname{St}(r, d)$) via alternating minimax chordal repulsion and exact tight-frame polar projection $[Q_1, \dots, Q_M] \leftarrow \sqrt{\rho}\,U_{\text{cat}} V_{\text{cat}}^\top$ (generalizing Dhillon et al., 2008).

**Theorem 4b (Chordal Welch Tight Fusion Frame Bound — Proof in App. A.13; Conway, Hardin & Sloane, 1996).**
*For $Q_1, \dots, Q_M \in \operatorname{St}(r, d)$ with $Mr \ge d$,*
$$
\max_{a \neq b} \|Q_a^\top Q_b\|_F^2 \;\ge\; \frac{1}{M(M-1)}\sum_{a\neq b}\|Q_a^\top Q_b\|_F^2 \;\ge\; \mathcal{I}_{\text{Welch}}(d, r, M) := \frac{r(Mr - d)}{d(M-1)} = \frac{r(\rho - 1)}{M-1},
$$
*with equality iff $\{Q_a\}$ is an **Equi-Chordal Tight Fusion Frame** ($\sum_{a=1}^M Q_a Q_a^\top = \rho I_d$ and constant $\|Q_a^\top Q_b\|_F^2$).*

**Theorem 4c (Exact Linear Matched-Filter SNR Phase Law — Proof in App. A.14).**
*For $x = \sum_{c \in A(x)} U_c^\top s_c$ ($|A(x)| = k_{\text{act}}$, $s_c \sim \mathcal{N}(0, I_r)$) decoded linearly via $\hat{s}_a = \sqrt{\rho}\,Q_a^\top(W_{\text{comp}} x)$ (**Regime II-A**):*
$$
\operatorname{SNR}_{\text{lin}}^{\text{ETF}}(\rho, M, k_{\text{act}}) = \begin{cases} +\infty, & k_{\text{act}} = 1, \\ \dfrac{M - 1}{(k_{\text{act}} - 1)(\rho - 1)}, & 2 \le k_{\text{act}} < M, \\ \dfrac{1}{\rho - 1}, & k_{\text{act}} = M, \end{cases}
\qquad
\frac{\operatorname{SNR}_{\text{lin}}^{\text{ETF}}}{\operatorname{SNR}_{\text{lin}}^{\text{Haar}}} = \frac{1 - 1/M}{1 - 1/\rho} > 1.
$$
*Under dense $k_{\text{act}} = M$, the 0 dB transition hits exactly $\rho = 2.0$, falling to `0.5` at $\rho = 3.0$. Negative ReLU gating bias $b_i < 0$ works only after decoding in non-negative feature space (Elhage et al., 2022) — **NOT** inside dense signed bottlenecks $W_{\text{comp}} x$ (**Regime II-B**).*

**Theorem 4d (Superposition–Flattening Law-1 Closure — Proof in App. A.15).**
*For orthogonal $U_a$ and any Tight Fusion Frame ($\sum Q_a Q_a^\top = \rho I_d$), $W_{\text{comp}}^{\text{ETF}}(W_{\text{comp}}^{\text{ETF}})^\top = I_d$, yielding $\operatorname{PR}(W_{\text{comp}}^{\text{ETF}}) = d$ and **$\kappa_2(W_{\text{comp}}^{\text{ETF}}) = 1.000000$** — unifying `small_matrix_rmt` Law 1, `Iso-C` (tightness without equichordality), `SVC` (shared-direction inflation calibration), and Conway–Hardin–Sloane equichordal Grassmannian packing.*

---

## 5. Related Work & Open-Science Frontier Positioning

Our four pillars sit at an unclaimed seam connecting four literatures and active open-source ecosystems (all URLs and IDs verified directly):

- **Model Merging & Spectral Subspaces:** Vector/mask methods — Task Arithmetic ([arXiv:2212.04089](https://arxiv.org/abs/2212.04089)), TIES ([2306.01708](https://arxiv.org/abs/2306.01708)), DARE ([2311.03099](https://arxiv.org/abs/2311.03099)), TALL-masks ([2405.07813](https://arxiv.org/abs/2405.07813); [`nik-dim/tall_masks`](https://github.com/nik-dim/tall_masks), [`wang-kee/LiNeS`](https://github.com/wang-kee/LiNeS)), and [`arcee-ai/mergekit`](https://github.com/arcee-ai/mergekit) / [`tanganke/fusion_bench`](https://github.com/tanganke/fusion_bench) — assume a shared anchor $\theta_{\text{pre}}$. Spectral mergers — TSV-M ([2412.00081](https://arxiv.org/abs/2412.00081), [`AntoAndGar/task_singular_vectors`](https://github.com/AntoAndGar/task_singular_vectors)), KnOTS ([2410.19735](https://arxiv.org/abs/2410.19735), [`gstoica27/KnOTS`](https://github.com/gstoica27/KnOTS)), Iso-C/Iso-CTS ([2502.04959](https://arxiv.org/abs/2502.04959), [`danielm1405/iso-merging`](https://github.com/danielm1405/iso-merging)), Core Space ([2509.17786](https://arxiv.org/abs/2509.17786), [`apanariello4/core-space-merging`](https://github.com/apanariello4/core-space-merging)), **`Subspace-Boosting`** ([2506.16506](https://arxiv.org/abs/2506.16506), [`ronskoro/Subspace-Boosting`](https://github.com/ronskoro/Subspace-Boosting)), **`SVC`** ([2602.05536](https://arxiv.org/abs/2602.05536), [`lyymuwu/SVC`](https://github.com/lyymuwu/SVC)), `ESM` ([2602.20208](https://arxiv.org/abs/2602.20208), [`kiddo127/ESM`](https://github.com/kiddo127/ESM); requires proxy data), and **`GS3R`** (NeurIPS 2026, [2611.10881](https://arxiv.org/abs/2611.10881), [`ewsn1593/GS3R`](https://github.com/ewsn1593/GS3R)) — likewise target shared-base multi-task retention rather than independent-init nuisance annihilation. Symmetry-aligned mergers — Git Re-Basin ([2209.04836](https://arxiv.org/abs/2209.04836), [`samuela/git-re-basin`](https://github.com/samuela/git-re-basin)) and OTFusion ([1910.05653](https://arxiv.org/abs/1910.05653), [`sidak/otfusion`](https://github.com/sidak/otfusion)) — lack $O(r)$ rotation invariance and nuisance annihilation. Our closest empirical track-1 neighbor is **`unisub`** ([2512.05117](https://arxiv.org/abs/2512.05117), [`toshi2k2/unisub`](https://github.com/toshi2k2/unisub)), which documents universal weight subspaces across independent inits without free-probability gap theorems, active-nuisance $\gamma$-invariance, residualized depth localization, or Welch packing.
- **Invariant Cores, Parameter Decomposition & Crosscoders:** Our closest conceptual rival is **`ACE`** (Schiffman, 2026, [2602.22600](https://arxiv.org/abs/2602.22600), [`joshseth/cores`](https://github.com/joshseth/cores)), which recovers recurring low-dimensional algorithmic cores across independent seeds — *using real activation data and causal ablations on same-task models*, unlike our zero-data cross-task weight intersection. Single-model parameter decomposition — **`APD`** ([`ApolloResearch/apd`](https://github.com/ApolloResearch/apd)), **`SPD`** ([2506.20790](https://arxiv.org/abs/2506.20790), [`goodfire-ai/spd`](https://github.com/goodfire-ai/spd)), and **Bilinear MLPs** ([2410.08417](https://arxiv.org/abs/2410.08417), [`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition)) — require either SGD + mediation data or architectural replacement. [Anthropic Sparse Crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html) (and [`google/gemma-scope-2`](https://huggingface.co/google/gemma-scope-2), [`safety-research/circuit-tracer`](https://github.com/safety-research/circuit-tracer)) require large prompt corpora and trained dictionaries.
- **Identifiability, Hierarchy, Superposition & AI4Science:** Classical multi-task identifiability (Locatello et al., [1811.12359](https://arxiv.org/abs/1811.12359); Hyvärinen et al., [1805.08651](https://arxiv.org/abs/1805.08651); Khemakhem et al., [1907.04809](https://arxiv.org/abs/1907.04809); Roeder et al., [2007.00810](https://arxiv.org/abs/2007.00810); von Kügelgen et al., [2106.04619](https://arxiv.org/abs/2106.04619); Lachapelle et al., [2211.14666](https://arxiv.org/abs/2211.14666); Ahuja et al., [2209.11924](https://arxiv.org/abs/2209.11924); Fumero et al., [2304.07939](https://arxiv.org/abs/2304.07939)) operates in activation space. Hierarchical learning builds on Leap complexity (Abbe et al., [2302.11055](https://arxiv.org/abs/2302.11055)), Random Hierarchy Model (Cagnetta et al., [2307.02129](https://arxiv.org/abs/2307.02129)), and grokking multiplicity (Nanda et al., [2301.05217](https://arxiv.org/abs/2301.05217); Zhong et al., [2306.17844](https://arxiv.org/abs/2306.17844); Tian, [2509.21519](https://arxiv.org/abs/2509.21519)). Superposition builds on Elhage et al. ([2209.10652](https://arxiv.org/abs/2209.10652)), Hänni et al. ([2408.05451](https://arxiv.org/abs/2408.05451)), Liu et al. ([2505.10465](https://arxiv.org/abs/2505.10465)), and **Adler & Shavit ([2409.15318](https://arxiv.org/abs/2409.15318))** (whose $\Omega(\sqrt{m'\log m'})$ computation-in-superposition bound reinforces our dense phase wall!). Adjacent AI4Science/formal repos include [`KindXiaoming/pykan`](https://github.com/KindXiaoming/pykan), [`hulx2002/LieSD`](https://github.com/hulx2002/LieSD), [`lucky-verma/grokking-diagnostics`](https://github.com/lucky-verma/grokking-diagnostics), and [`seinari-ai/mais-lean`](https://github.com/seinari-ai/mais-lean).

---

## 6. Audited Empirical Validation (Stage 2a Immutable + Stage 2b Addendum)

All experiments ran on NVIDIA GeForce RTX 4080 with $N = 10$ independent seeds/cell, float64 spectral/gauge/CCA ops, `0` NaN/Inf, exact `cond(E)=1.000`, `JB <= 0.540` on all continuous cells (`Z17` population `JB = 0.5294`), and full-tensor Frobenius norm matching `<= 2.46e-8` (Stage 2a) / `<= 2.11e-8` (Stage 2b). Full SHA-256 digests and per-criterion audit details reside in [`AUDIT_LOG.md`](AUDIT_LOG.md).

### 6.1 Pillar 1 — Engine A (`P1` Stage 2a `REFUTED`, `P1b` Stage 2b `REFUTED` [Split])

![Pillar 1: Post-hoc data-free concept extraction](figures/fig1_pillar1_extraction.png)

| Cell (`M`, Stage) | Primary Operator | `r̂` Exact | Subspace `ov` | `B3_FR` Primary | Fair `SVD-Proj` | `SpecGram` | `AlignCore` | `NaiveAvg` | `B1_only` | `PurifyCore_L1` | `Scratch` | `p₂` vs `SVD-Proj` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Clean_FamA_M2`** (2a) | `SpecGram-Proj` | `10/10` | `0.9980` | **`0.9408`** | `0.8918` | `0.9408` | `0.8867` | `0.8581` | `0.8768` | `0.8991` | `0.5991` | `0.00195` |
| **`Clean_FamA_M3`** (2a) | `ProjMean(GD)-Proj` | `10/10` | `0.9987` | **`0.9379`** | `0.8691` | `0.9392` | `0.8956` | `0.8405` | `0.8735` | `0.9218` | `0.6040` | `0.00195` |
| **`Clean_FamB_Z17_M3`** (2a, `n_tr=80%`) | `ProjMean(GD)-Proj` *(KILL)* | `0/10` *(GD)* | `0.6521` | `0.6414` | `0.7000` | **`0.8517`** (`10/10`) | `0.7052` | `0.6552` | `0.6810` | `0.7672` | `0.4431` | *(GD fail)* |
| **`FamA_Nuis (γ=1.46)`** (2a) | `ProjMean(GD)-Proj` | `8/10` | `0.9918` | **`0.8320`** *(ETF `0.8438`)* | `0.5773` | `0.6100` (`0/10`) | `0.7712` | `0.6971` | `0.7330` | `0.9309` | `0.6100` | `0.00586` |
| **`FamA_Nuis (γ=1.86)`** (2b) | `ProjMean(sv15)-Proj` | **`10/10`** (`30/30`*) | `0.9837` | **`0.8918`** *(ETF `0.9020`)* | **`0.5159`** | **`0.5943`** (`0/10`) | `0.7546` | `0.6514` | `0.7385` | `0.9283` | `0.5943` | **`0.00195`** (`+37.6%`!) |
| **`Clean_FamB_Z17_M3`** (2b, `n_tr=64%`) | `ProjMean(sv15)-Proj` *(G9)* | `0/10` | `0.0000` | `0.4426` | `0.6296` | **`0.6944`** | `0.5796` | `0.5444` | `0.5333` | `0.6074` | `0.4426` | *(ungrokked `src=0.699`)* |

*\*In Stage 2b `FamA_Nuis (γ=1.86, range 1.52–2.22)`, all three selectors (`sv15`, `energy95`, `GD`) recovered `10/10` exact `r̂=4` (`30/30` total!), beating ALL 6 baselines at `p₂=0.00195` (`89.3%` PC capture; ETF `92.1%`), while `SpecGram` collapsed `0/10` ($1.86^2 = 3.46 > M = 3$). Stage 2a `P1` killed strictly on Gavish–Donoho failure on WD-decayed $\mathbb{Z}_{17}$ (`SpecGram` hit `0.8517` on the exact same checkpoints); Stage 2b `P1b` stayed `REFUTED` (split) strictly because the 3-way split (`185/50/54` of `289` pairs, `64%` train) pushed $\mathbb{Z}_{17}$ below its grokking threshold (`mean_src=0.699`) and mean `γ=1.86 < 2.00`.*

### 6.2 Pillar 2 — Identifiability & Theorem 2e Gram Fix (`P2` Stage 2a `REFUTED`, `P2b` Stage 2b `PARTIAL` [0 Kills])

![Pillar 2: Identifiability phase boundaries and Theorem 2e Gram fix](figures/fig2_pillar2_identifiability.png)

- **`(2a)` Free-Probability Edge & Breakdowns — PASS:** `MAE` vs. Theorem 1b $\lambda_+^{\text{free}}$ shrinks monotonically: **`0.0421` ($D=32$), `0.0162` ($D=100$), `0.0097` ($D=200$)**. Exact breakdowns verified: `r=d` $\implies$ `10/10 r̂=0`; `M=2 < M_crit=3` $\implies$ `10.0` false dims vs `0.0` at `M=3`; Cond (0) partial support $\implies$ `recall_full=0.250, ov_true_2d=1.000`.
- **`(2b)` Confounder Entanglement — PASS:** Pre-$B_3$: `r̂=8.0`, signed `AUROC=0.480` (chance); post-$B_3$: `r̂=4.0`, `ov_U0=0.9986, ov_Uc=0.0004`, signed **`AUROC=1.000, p₂=1.83e-4`**.
- **`(2c)` Grokked $p$-Class $\mathbb{Z}_{17}$ Frequency Split:** `mean_val_acc=0.943` (1/10 seed `0.828`), **`Spearman(|S_i ∩ S_j|, gram_raw) = +0.7119 (p=4.19e-8)`**, `power_cos ρ=+0.7920 (p=9.23e-11)`.
- **`(2d)` Theorem 2e Zero-Diag Gram Fix:**
  - `T2_ContSeq` (Stage 2a): null `0.8815 → 0.0000`, `Z_same` median `7.566 → 8.776 (p₂=0.00195)`, signed **`AUROC=1.000, FP=0.00`**.
  - `T1_Z17 (k=1)` (Stage 2a `wd=0.1` KILL): null `-5.94e-34` vs `0.8656`, `FP=0.00`, but un-decayed init noise gave `Z_same=-0.066` (`AUROC=0.690`).
  - **`T1_Z17 (k=1)` (Stage 2b `wd=1.0, steps=3500`, `mean_src=0.993–0.997`, `k=1` DFT power `67.7%/67.1%`):** **`gram_null_mean = 3.27e-35`** (vs Procrustes `0.4549`), signed **`AUROC = 1.000 (u=200/200, p₂=1.20e-5)`**, `FP@Z>2 = 0.05` (`0/10` Ortho, `1/10` Mem), and **`Z_gram` beat `Z_proc` on `10/10` seeds**: median **`+9.420 vs +7.533`** (mean `+9.401 vs +7.462`, `mean_diff = +1.939σ`, paired `median_diff = +1.870σ`, `p₂=0.00195`) — **`0.061σ` shy of `+2.0σ` (`PARTIAL`, 0 kills)**.

### 6.3 Pillar 3 — Depth Ladder (`P3 CORROBORATED`) & `PR-CondRepCore` (`P4 REFUTED` Literal Gate)

![Pillar 3: Depth ladder D=1, 2, 3](figures/fig3_pillar3_depth_ladder.png)

| Cell (`N=10`, `dims` disclosed) | `M1/M2` | `Lin` | `1L_few` | `1L_full` | `LOSO k*` (`FR`) | `FR` Curve `[k=0..L-1]` | `Δ vs k=1` (`p₂`) | `Δ vs k=2` (`p₂`) | `Δ vs KA` (`p₂`) | `PR-CondRepCore pos_k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`D1_FamA_5L_ReLU`** (`d_hid=32`) | `0.952/0.950` | `0.499` | `0.614` | `0.955` | **`1`** (`10/10`) | `[0.591, 0.825, 0.774, 0.563, 0.504]` | — | — | `+32.1%` (`0.00195`) | `[1×10]` (**`10/10`**) |
| **`D1_FamA_5L_GELU`** (`d_hid=32`) | `0.972/0.969` | `0.499` | `0.614` | `0.955` | **`1`** (`10/10`) | `[0.609, 0.858, 0.785, 0.521, 0.504]` | — | — | `+35.4%` (`0.00195`) | `[1×9, 2]` (**`9/10`**) |
| **`D2_DiamondMoat_5L_ReLU`** (`d_hid=64`) | `0.812/0.820` | `0.501` | `0.574` | `0.776` | **`2`** (`10/10`) | `[0.572, 0.674, 0.785, 0.782, 0.547]` | **`+11.1%`** (`0.00195`) | — | `+23.8%` (`0.00195`) | `[2×10]` (**`10/10`**) |
| **`D2_DiamondMoat_5L_GELU`** (`d_hid=64`) | `0.818/0.814` | `0.501` | `0.574` | `0.776` | **`2`** (`10/10`) | `[0.583, 0.678, 0.717, 0.679, 0.525]` | **`+3.9%`** (`0.0137`) | — | `+19.2%` (`0.00195`) | `[1×5, 2×3, 3×2]` |
| **`D3_HierNet_6L_ReLU`** (`d_hid=64, β=0.10`) | `0.885/0.885` | `0.534` | `0.531` | `0.619` | **`3`** (`10/10`) | `[0.534, 0.649, 0.740, 0.796, 0.710, 0.546]` | **`+14.7%`** (`0.00195`) | **`+5.6%`** (`0.00195`) | `+25.1%` (`0.00195`) | `[2×5, 3×5]` |
| **`D3_AbsFold_6L_ReLU`** (`d_hid=48`, Leap-4) | `0.626/0.618` | `0.504` | `0.515` | — | `0` *(G9)* | `[0.513, 0.508, 0.504, 0.498, 0.498, 0.501]` | — | — | — | `[0×10]` (fail-closed) |

![Pillar 3: PR-CondRepCore depth-adaptive localization](figures/fig4_pillar3_localizer.png)

**`P4` Exact Adjudication:** Primary verdict stays **`REFUTED`** on the literal `(cell, layer)` double-stratified permutation test (`within-ρ = +0.0474, pooled_perm p₂ = 0.6352`; `0.629` in `stage2_audit.md` reflects 10k-draw MC permutation seed variation), because fixing *both* cell and layer removes 100% of depth and task variation, permuting only 10 i.i.d. replicate seeds. Under **strictly two-sided** paired tests across the 50 converged MLP seeds:
- `FR` base-subtracted oracle capture: `PR-CondRepCore = 0.9191` vs `Const_k1 = 0.7303 (p₂=5.10e-5)`, `Const_k3 = 0.4273 (p₂=6.76e-5)`, and **`Const_k2 = 0.8455 (p_gt=0.0327 one-sided, p₂=0.0655 two-sided)`**; `FR` raw: `0.9794 vs 0.9549 (p₂=0.00684)`.
- `FT` base-subtracted oracle capture: **`0.9593 vs k1 0.8829 (p₂=0.00022), k2 0.9118 (p₂=0.0031)`**; `FT` raw: **`0.9939 vs k1/k2 0.9833 (p₂=0.00036 / 0.0022)`**.
- Exact deconfounded all-5-layer **`LAYER`-stratified** 10k perm: **`within-ρ = +0.3362 (p₂=0.0005)`** — fixed-layer cross-cell Spearman (`n=50`): **`L1 ρ=+0.629 (p=9.80e-7)`, `L2 ρ=+0.802 (p=2.71e-12)`, `L3 ρ=+0.616 (p=1.93e-6)`**, `L4 ρ=-0.348 (p=0.0134)`, `L5 (n=10) ρ=-0.018`. **`CELL`-stratified**: **`within-ρ = +0.7665 (p₂=0.0001)`**, pooled `ρ=+0.7979` beating `-layer_idx (+0.7638)` and `1[l=1] (+0.6841)`.
- **`100%` (`160/160`) negative-control rejection** (100/100 MLPs + 60/60 exploratory ResMLP/Transformer), `95%` D=1 exact `k=1` (`5%` leak), `10/10` D2_ReLU exact `k=2`, and in Stage 2b grokked **`T1_Z17 (wd=1.0)`**: **`10/10` positive detections (`[2,1,3,1,2,1,1,3,1,1]`), `95%` (`19/20`) control rejection**.

### 6.4 Pillar 1B — Engine B (`P5` Stage 2a `REFUTED`, `P5b` Stage 2b `REFUTED` [Genuine Limit])

![Pillar 1B: Adaptive probe scaling and high-rank D2 RepCore wall](figures/fig5_pillar1b_repcore.png)

- **Negative-Bias Stress Test (Adaptive `σ_probe`) — PASS:** At `b₁ = -4.0`, adaptive `σ_probe = 6.0` rescued active Layer-1 neurons **`0.00004 → 0.2513`**, distillation $R^2$ **`0.030 → 0.845`**, and unseen-$B_3$ `FR` **`0.5387 → 0.7744 (+23.6%)`**.
- **Stage 2b `P5b` (`n_tr=40,000`, `Clean src=0.815`, `Nuis src=0.804`, fixed Theorem-4 null):** Cured Stage 2a's `r̂=0` bug (`Clean r̂=8–13, null=0.847, R²=0.948`; `Nuis r̂=2–6, null=0.862, R²=0.960`). `RepCore-Distill_k2` (`FR = 0.6303` Clean / `0.5907` Nuis) beat `Scratch` (`0.5637/0.5731`, `p₂≤0.0488`) and `SVD(NaiveAvg)_k2` (`0.5582/0.5528`, `p₂=0.00195`), yet **strictly trailed `PurifyCore_k1` (`0.6734/0.6752`, `p₂=0.00195`) and `B1_only_k2` (`0.6817/0.6245`, `p₂≤0.00391`)** — exposing a genuine high-rank (`r=16`, 8-moat, `d_hid=64`) spectral compression bottleneck under single-cut un-residualized MAXVAR thresholding. *(Note: `RepCore-Proj_k2` is excluded from claims per §7.1.)*

### 6.5 Pillar 4 — Zero-Retraining Composition (`P6 PARTIAL`, 0 Kills)

![Pillar 4: Regime I direct-sum and Regime II chordal Welch superposition](figures/fig6_pillar4_composition.png)

**Regime I (`DirectSum_2r`, `d=32, r=4`, extracted cores `ov=0.999`) — FULL PASS:**
- `M=2`: `DS2r = 0.9017 / Cross 0.8472` vs `DSr 0.8981/0.8222`, `Rot_Q 0.8479`, `TA 0.7825/0.7725`, `Core0 Cross 0.4966`, `Scratch 0.6376/0.6262` (`p₂=0.00195`).
- `M=4`: `DS2r = 0.8026 / Cross 0.7196` vs half-cone **`DSr 0.7348/0.6768 (+6.8%/+4.3%)`**, `Rot_Q 0.6906 (+11.2%)`, `TA 0.6300/0.6262`, `Core0 Cross 0.4980`, `Scratch 0.6341/0.6195` (`p₂=0.00195`).

**Regime II-A Linear Matched-Filter (`d=16, r=4`) & Law-1 Closure:**

| Config (`ρ`) | `κ₂(ETF)` (`RO` / `TA_het`) | Welch Bound vs `max_I` | `Sparse(1)` `ETF` | `PW(2)` min: `ETF` vs `Iso-C(c)` (`p₂=0.00195`) | `Dense(M)` min: `ETF` vs `Iso-C(c)` | `Dense` mean: `ETF` / `Iso-C(c)` / `RO` / `TA_het` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M=4 (ρ=1.0)`** | **`1.0000`** (`1.729 / 2.068`) | `0.0000` / `3.0e-31` | **`1.0000`** | **`1.0000`** vs `0.8366` | **`1.0000`** vs `0.7371` (`p₂=0.00195`) | `1.000 / 0.758 / 0.680 / 0.670` |
| **`M=6 (ρ=1.5)`** | **`1.0000`** (`1.505 / 1.702`) | `0.4000` / `0.4028` | **`1.0000`** | **`0.8452`** vs `0.8074` (**`+3.79%`**) | **`0.7020`** vs `0.6513` (**`+5.07%`, `p₂=0.00195`**) | `0.712 / 0.674 / 0.630 / 0.623` |
| **`M=8 (ρ=2.0)`** | **`1.0000`** (`1.369 / 1.510`) | `0.5714` / `0.5715` | **`1.0000`** | **`0.8242`** vs `0.7950` (**`+2.92%`**) | **`0.6335`** vs `0.6101` (**`+2.34%`, `p₂=0.00195`**) | `0.645 / 0.631 / 0.603 / 0.599` |
| **`M=12 (ρ=3.0)`** | **`1.0000`** (`1.245 / 1.341`) | `0.7273` / `0.7274` | **`1.0000`** | **`0.8034`** vs `0.7861` (`+1.74%`) | **`0.5763`** vs `0.5714` (`+0.49%, p₂=0.0371`) | `0.591 / 0.586 / 0.573 / 0.571` |

*Empirical dense SNR tracked Theorem 4c identically: `2.001` vs `2.000` (`ρ=1.5`), `0.999` vs `1.000` (`ρ=2.0`), `0.500` vs `0.500` (`ρ=3.0`). Against `Iso-C(TA)` and `NaiveTA_het` at `ρ=1.5`, `ETF-Comp` led worst-case min by **`+14.36%/+13.71%`** and **`+19.55%/+17.08%`**. Why `PARTIAL` (0 kills): `ρ=2.0` dense `+2.34%` landed `0.16%` shy of `+2.50%`, and Regime II-B retrained-readout dense ReLU hit `0.566 vs RO 0.569` (`ρ=2.0`) and `0.538` vs `≤0.53` (`ρ=3.0`), while confirming `b=-1` collapse (`0.802 → 0.539` at `ρ=1.5`, `0.799 → 0.506` at `ρ=3.0`).*

---

## 7. Mandatory Forensic Disclosures, Honest Limitations & Epistemic Boundaries

1. **`RepCore-Proj_k2` Evaluation Reset Caveat (`AUDIT_LOG.md` §4.3):** During Stage 2a/2b evaluation, `repcore_proj(..., layer_k=2)` folded `Pi_A1` into `linears[2]` (Layer 3), which `_eval_arm(..., k_keep=2)` immediately reset (`reset_parameters()`), producing bit-for-bit identical accuracies to `B1_only_k2` (`0.6817 == 0.6817` Clean, `0.6245 == 0.6245` Nuis; `p₂=1.000`). **No `RepCore-Proj_k2` number is cited as an independent win.** Public `concept_extraction v0.1.0` fixes this via a frozen post-activation buffer (`ProjectedTrunkMLP`, unit test **#20**).
2. **`run_p34` Hidden-Width Disclosure:** `D=1` cells used `d_hid=32` (`[32,32,32,32,32,1]`), whereas `D=2, 3` used `d_hid=64` (`D3_AbsFold` used `d_hid=48`).
3. **`P4` Adjudication Nuance:** Primary ledger keeps `REFUTED` on literal `(cell, layer)` double-stratification (`p₂=0.6352`); `FR` base-sub `vs Const_k2` is `p_gt=0.0327` one-sided / `p₂=0.0655` two-sided (`FT` `p₂=0.0031` base-sub / `0.0022` raw), reported alongside all-5-layer `LAYER`-stratified (`within-ρ=+0.336, p₂=0.0005`), `CELL`-stratified (`within-ρ=+0.767, p₂=0.0001`), and grokked `T1_Z17` (`10/10`, `95%` rej).
4. **Additional Genuine Physical Boundaries:** (a) **`ProjMean` vs. `SpecGram`:** `SpecGram` fails at $\gamma^2 \ge M$, while `ProjMean` requires rank $r_m \in [r+r_{\text{nuis}}, (1-1/M)(d_{\text{in}}-r)+r)$ and grokked inputs ($\mathbb{Z}_{17}$ failed G9 at `64%` data fraction); (b) **High-Rank `RepCore-Distill`:** Single-cut MAXVAR loses lower-variance Layer-2 moats at `r=16` (`8` moats); (c) **Off-Manifold Probes:** Adaptive $\sigma_{\text{probe}}$ rescues negative biases $b_1 \ll 0$, not shifted data means $\mu \neq 0$; (d) **ResMLP/Transformer `PR-CondRepCore`:** Residual skip streams distribute Layer-1 features across blocks (`4Blk_D1: [3×9,4]`); (e) **`D3_AbsFold`:** Pure zero-linear 3-fold stalls at the Abbe Leap-4 wall; (f) **Signed-Bottleneck `b_i < 0`:** Destroys signal in Regime II-B; (g) **Small-Matrix Scope:** Validated on synthetic pure-math small matrices (`d ≤ 64`).

## 8. Future Directions

1. **Lean 4 Mechanization:** Following [`seinari-ai/mais-lean`](https://github.com/seinari-ai/mais-lean) and [`lucky-verma/grokking-diagnostics`](https://github.com/lucky-verma/grokking-diagnostics), Theorems 1a–1b, 2a, 2e, 4a–4b, and 4d are finite-dimensional linear/free-algebra results suited for machine-checked Lean 4 proofs.
2. **Iterative Residualized `RepCore`:** Replacing single-cut Layer-2 MAXVAR with sequential stage-wise residual extraction (extracting Layer 1 first, projecting out linear echoes, then distilling Layer 2 independently) directly targets the high-rank 8-moat D2 spectral compression wall observed in `P5b`.
3. **Correlated Block-ETF Packing & Real-Scale Adapters:** Extending `ETF-Comp` beyond mutually orthogonal cores via Eldar et al. (2010) block-coherence minimization and benchmarking `GrassmannCore-ProjMean` on large-scale LoRA/adapter suites without a shared anchor.

---

## References

- **Abbe, E., Boix-Adserà, E., & Misiakiewicz, T. (2023).** *SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics.* COLT 2023. [arXiv:2302.11055](https://arxiv.org/abs/2302.11055)
- **Absil, P.-A., Mahony, R., & Sepulchre, R. (2004).** *Riemannian geometry of Grassmann manifolds with a view on algorithmic computation.* Acta Appl. Math., 80(2), 199–220.
- **Adler, J., & Shavit, N. (2024).** *On the complexity of neural computation in superposition.* [arXiv:2409.15318](https://arxiv.org/abs/2409.15318)
- **Ahuja, K., Mahajan, D., Wang, Y., & Bengio, Y. (2023).** *Interventional causal representation learning.* ICML 2023. [arXiv:2209.11924](https://arxiv.org/abs/2209.11924)
- **Ainsworth, S. K., Hayase, J., & Srinivasa, S. (2023).** *Git Re-Basin: Merging models modulo permutation symmetries.* ICLR 2023. [arXiv:2209.04836](https://arxiv.org/abs/2209.04836)
- **Björck, Å., & Golub, G. H. (1973).** *Numerical methods for computing angles between linear subspaces.* Math. Comp., 27(123), 579–594.
- **Bushnaq, L., Braun, D., & Sharkey, L. (2025).** *Stochastic parameter decomposition.* [arXiv:2506.20790](https://arxiv.org/abs/2506.20790)
- **Cagnetta, F., Petrini, L., Tomasini, U. M., Favero, A., & Wyart, M. (2024).** *How deep neural networks learn compositional data: The Random Hierarchy Model.* Phys. Rev. X, 14, 031001. [arXiv:2307.02129](https://arxiv.org/abs/2307.02129)
- **Casazza, P. G., & Kutyniok, G. (2004).** *Frames of subspaces.* Contemp. Math., 345, 87–113.
- **Conway, J. H., Hardin, R. H., & Sloane, N. J. A. (1996).** *Packing lines, planes, etc.: Packings in Grassmannian spaces.* Exp. Math., 5(2), 139–159.
- **Dhillon, I. S., Heath, R. W., Strohmer, T., & Tropp, J. A. (2008).** *Constructing packings in Grassmannian manifolds via alternating projection.* Exp. Math., 17(1), 9–35. [arXiv:0709.0535](https://arxiv.org/abs/0709.0535)
- **Ding, F., Denain, J.-S., & Steinhardt, J. (2021).** *Grounding representation similarity through statistical testing.* NeurIPS 2021. [arXiv:2108.01661](https://arxiv.org/abs/2108.01661)
- **Eldar, Y. C., Kuppinger, P., & Bölcskei, H. (2010).** *Block-sparse signals: Uncertainty relations and efficient recovery.* IEEE Trans. Signal Process., 58(6), 3042–3054.
- **Elhage, N., et al. (2022).** *Toy models of superposition.* Transformer Circuits. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)
- **Fumero, M., et al. (2023).** *Leveraging sparse and shared feature activations for disentangled representation learning.* NeurIPS 2023. [arXiv:2304.07939](https://arxiv.org/abs/2304.07939)
- **Gargiulo, A. A., et al. (2025).** *Task singular vectors.* CVPR 2025. [arXiv:2412.00081](https://arxiv.org/abs/2412.00081)
- **Hänni, K., Mendel, J., Vaintrob, D., & Chan, L. (2024).** *Mathematical models of computation in superposition.* ICML 2024 Workshop. [arXiv:2408.05451](https://arxiv.org/abs/2408.05451)
- **Hyvärinen, A., Sasaki, H., & Turner, R. E. (2019).** *Nonlinear ICA using auxiliary variables and generalized contrastive learning.* AISTATS 2019. [arXiv:1805.08651](https://arxiv.org/abs/1805.08651)
- **Ilharco, G., et al. (2023).** *Editing models with task arithmetic.* ICLR 2023. [arXiv:2212.04089](https://arxiv.org/abs/2212.04089)
- **Kaushik, P., Chaudhari, S., Vaidya, A., Chellappa, R., & Yuille, A. (2025).** *The universal weight subspace hypothesis.* [arXiv:2512.05117](https://arxiv.org/abs/2512.05117)
- **Khemakhem, I., Kingma, D. P., Monti, R. P., & Hyvärinen, A. (2020).** *Variational autoencoders and nonlinear ICA.* AISTATS 2020. [arXiv:1907.04809](https://arxiv.org/abs/1907.04809)
- **Lachapelle, S., et al. (2023).** *Synergies between disentanglement and sparsity: Multi-task learning.* ICML 2023. [arXiv:2211.14666](https://arxiv.org/abs/2211.14666)
- **Li, Y., Peng, Z., Zhang, X., Guo, H., Duan, Y., & Shi, Z. (2026).** *When shared knowledge hurts: Spectral over-accumulation in model merging (SVC).* ICML 2026. [arXiv:2602.05536](https://arxiv.org/abs/2602.05536)
- **Li, Z., Qi, Y., Tian, X., & Geng, X. (2026).** *Model merging in the essential subspace (ESM).* CVPR 2026. [arXiv:2602.20208](https://arxiv.org/abs/2602.20208)
- **Liu, Y., Liu, Z., & Gore, J. (2025).** *Superposition yields robust neural scaling.* NeurIPS 2025. [arXiv:2505.10465](https://arxiv.org/abs/2505.10465)
- **Locatello, F., et al. (2019).** *Challenging common assumptions in the unsupervised learning of disentangled representations.* ICML 2019. [arXiv:1811.12359](https://arxiv.org/abs/1811.12359)
- **Marczak, D., Magistri, S., Cygert, S., Twardowski, B., Bagdanov, A. D., & van de Weijer, J. (2025).** *No task left behind: Isotropic model merging (Iso-C & Iso-CTS).* ICML 2025. [arXiv:2502.04959](https://arxiv.org/abs/2502.04959)
- **Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023).** *Progress measures for grokking via mechanistic interpretability.* ICLR 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- **Panariello, A., et al. (2025).** *Accurate and efficient low-rank model merging in core space.* NeurIPS 2025. [arXiv:2509.17786](https://arxiv.org/abs/2509.17786)
- **Pearce, M. T., Dooms, T., Rigg, A., Oramas, J. M., & Sharkey, L. (2024).** *Bilinear MLPs enable weight-based mechanistic interpretability.* [arXiv:2410.08417](https://arxiv.org/abs/2410.08417)
- **Raghu, M., Gilmer, J., Yosinski, J., & Sohl-Dickstein, J. (2017).** *SVCCA.* NeurIPS 2017. [arXiv:1706.05806](https://arxiv.org/abs/1706.05806)
- **Roeder, G., Metz, L., & Kingma, D. P. (2021).** *On linear identifiability of learned representations.* ICML 2021. [arXiv:2007.00810](https://arxiv.org/abs/2007.00810)
- **Schiffman, J. S. (2026).** *Transformers converge to invariant algorithmic cores (ACE).* [arXiv:2602.22600](https://arxiv.org/abs/2602.22600)
- **Shin, J., Yu, S., Kim, J., & Park, J. (2026).** *GS3R: Global singular subspace separation and restoration.* NeurIPS 2026. [arXiv:2611.10881](https://arxiv.org/abs/2611.10881)
- **Singh, S. P., & Jaggi, M. (2020).** *Model fusion via optimal transport (OTFusion).* NeurIPS 2020. [arXiv:1910.05653](https://arxiv.org/abs/1910.05653)
- **Skorobogat, A., Roth, S., & Georgescu, M.-I. (2025).** *Subspace-Boosting.* [arXiv:2506.16506](https://arxiv.org/abs/2506.16506)
- **Stoica, G., et al. (2025).** *Model merging with SVD to tie the knots (KnOTS).* ICLR 2025. [arXiv:2410.19735](https://arxiv.org/abs/2410.19735)
- **Tian, Y. (2025).** *Provable scaling laws of feature emergence from learning dynamics of grokking ($\mathbf{Li}_2$).* [arXiv:2509.21519](https://arxiv.org/abs/2509.21519)
- **von Kügelgen, J., et al. (2021).** *Self-supervised learning with data augmentations provably isolates content from style.* NeurIPS 2021. [arXiv:2106.04619](https://arxiv.org/abs/2106.04619)
- **Wang, K., et al. (2024).** *Localizing task information (TALL-masks).* ICML 2024. [arXiv:2405.07813](https://arxiv.org/abs/2405.07813)
- **Welch, L. R. (1974).** *Lower bounds on the maximum cross correlation of signals.* IEEE Trans. Inf. Theory, 20(3), 397–399.
- **Yadav, P., et al. (2023).** *TIES-Merging.* NeurIPS 2023. [arXiv:2306.01708](https://arxiv.org/abs/2306.01708)
- **Yu, L., et al. (2024).** *Language models are Super Mario (DARE).* ICML 2024. [arXiv:2311.03099](https://arxiv.org/abs/2311.03099)
- **Zhong, Z., Liu, Z., Tegmark, M., & Andreas, J. (2023).** *The Clock and the Pizza.* NeurIPS 2023. [arXiv:2306.17844](https://arxiv.org/abs/2306.17844)

---

## Appendix A. Complete Self-Contained Mathematical Proofs

### A.1 Proof of Proposition 1 (`NaiveAvg`, `SVD(NaiveAvg)` Amplitude Collapse, and `AlignCore` Breakdown)
Write $\widehat{W}_1^{(m)} = A_m U_0 + E_m$ with $E_m U_0^\top = 0$, $\|A_m\|_F^2 = \eta_s$, $\|E_m\|_F^2 = \eta_n$, and mutually independent centered $(A_m, E_m)$ across $m = 1, \dots, M$. For untruncated $\bar{W}_{\text{naive}} = \frac{1}{M}\sum_{m=1}^M (A_m U_0 + E_m)$:
$$
\mathbb{E}\!\left\|\bar{W}_{\text{naive}} \Pi_{\mathcal{S}_0}\right\|_F^2 = \frac{1}{M^2}\sum_{m=1}^M \mathbb{E}\|A_m\|_F^2 = \frac{\eta_s}{M}, \qquad \mathbb{E}\!\left\|\bar{W}_{\text{naive}} \Pi_{\mathcal{S}_0}^\perp\right\|_F^2 = \frac{1}{M^2}\sum_{m=1}^M \mathbb{E}\|E_m\|_F^2 = \frac{\eta_n}{M},
$$
giving constant total Frobenius SNR $\operatorname{SNR}_{\text{Fro}}(\bar{W}_{\text{naive}}) = \eta_s / \eta_n$. For **`SVD(NaiveAvg)`**, when $\mathcal{N}_1, \dots, \mathcal{N}_M \subset \mathcal{S}_0^\perp$ are disjoint $r_{\text{nuis}}$-dimensional subspaces, the expected squared singular values of $\bar{W}_{\text{naive}}$ are $\frac{\eta_s}{M r}$ along $\mathcal{S}_0$ versus $\frac{\eta_n}{M^2 r_{\text{nuis}}}$ along each individual $\mathcal{N}_m$ — yielding $O(M)$ spectral SNR in the weak-nuisance regime. However: (a) $\bar{A}^\top \bar{A} = \frac{1}{M^2}\sum_m A_m^\top A_m + \frac{1}{M^2}\sum_{m \neq m'} A_m^\top A_{m'}$ is a single $d \times r$ Gram with non-vanishing $O(r/d)$ Wishart minimum-eigenvalue variance even as $M \to \infty$ at fixed small $d$; and (b) when nuisance amplitude satisfies $\|E_m\|_{\text{op}} = \gamma \|A_m\|_{\text{op}}$, the largest nuisance singular value squared of $\bar{W}_{\text{naive}}$ is $\frac{\gamma^2}{M^2}\|A_m\|_{\text{op}}^2$, exceeding expected signal squared $\frac{1}{M}\|A_m\|_{\text{op}}^2$ whenever $\gamma > \sqrt{M}$ (top-$r$ SVD selects nuisance directions!). Likewise, in `SpecGram`, dividing $W_m^\top W_m$ by $\|W_m\|_{\text{op}}^2 \approx \gamma^2 \|A_m\|_{\text{op}}^2$ scales $\mathcal{S}_0$ eigenvalues to $\gamma^{-2}$ while each disjoint $\mathcal{N}_m$ contributes $M^{-1}$ to $\bar{G}_{\text{spec}}$, collapsing whenever $\gamma^2 \ge M$. By contrast, $P_m = \Pi_{\mathcal{S}_0} + \Pi_{\mathcal{N}_m}$ is independent of $\gamma$. Finally, for `AlignCore`, when $A_2 = A_1 R$ for $R \in O(r)$ not induced by a row permutation, $\max_{P \in S_d} \langle P A_1 R, A_1 \rangle_F = \gamma_{\text{perm}}\|A_1\|_F^2 < \|A_1\|_F^2$, attenuating signal while retaining $\eta_n / M$ orthogonal nuisance energy. $\square$

### A.2 Proof of Theorem 1a (Left-Gauge Invariance & Subspace Intersection)
For any $Q_m \in O(d)$ and $\gamma_m > 0$, letting $\widetilde{W}_m = \gamma_m Q_m \widehat{W}_1^{(m)}$, we have $\widetilde{W}_m^\top \widetilde{W}_m = \gamma_m^2 \widehat{W}_1^{(m)\top} Q_m^\top Q_m \widehat{W}_1^{(m)} = \gamma_m^2 \widehat{W}_1^{(m)\top} \widehat{W}_1^{(m)}$. Dividing by $\|\widetilde{W}_m\|_{\text{op}}^2 = \gamma_m^2 \|\widehat{W}_1^{(m)}\|_{\text{op}}^2$ cancels $\gamma_m^2$ identically, leaving $G_m^{\text{spec}}$ and the right singular subspaces $V_{m,:r_m}$ (hence $P_m = V_{m,:r_m} V_{m,:r_m}^\top$) identically invariant. Under $A_m \mapsto A_m R_m$ ($R_m \in O(r)$), $\operatorname{row}(A_m R_m U_0) = \operatorname{row}(U_0)$ leaves $P_m$ invariant (and $G_m^{\text{spec}}$ invariant whenever $A_m^\top A_m \propto I_r$).
For unit $v \in \mathbb{S}^{d_{\text{in}}-1}$, $\|P_m v\|_2^2 = \cos^2\theta(v, \mathcal{S}_m) = 1 - \sin^2\theta(v, \mathcal{S}_m) \in [0, 1]$, so $v^\top \bar{P} v = 1 - \frac{1}{M}\sum_{m=1}^M \sin^2\theta(v, \mathcal{S}_m) \le 1$, with equality iff $v \in \bigcap_{m=1}^M \mathcal{S}_m$ (and since $\bar{P} \preceq I$, $v^\top \bar{P} v = 1 \iff \bar{P}v = v$).
For $M = 2$, in Björck–Golub (1973) principal bases with $Q_1^\top Q_2 = \operatorname{diag}(\cos\theta_j)$, on each 2D plane $\operatorname{span}(q_{1,j}, q_{2,j})$ ($\theta_j \in (0, \pi/2)$), $P_1 + P_2$ has matrix $\begin{pmatrix} 1+\cos^2\theta_j & \cos\theta_j\sin\theta_j \\ \cos\theta_j\sin\theta_j & \sin^2\theta_j \end{pmatrix}$ with trace $2$ and determinant $\sin^2\theta_j$, yielding eigenvalues $1 \pm \cos\theta_j$; dividing by $2$ gives $\cos^2(\theta_j/2)$ and $\sin^2(\theta_j/2)$. $\square$

### A.3 Proof of Theorem 1b (Exact Free-Probability Spectral Edge of $\frac{1}{M}\sum_{m=1}^M P_m$)
Let $P_1, \dots, P_M$ be freely independent projections of trace $\phi(P_m) = \alpha \in (0, 1)$ in $(\mathcal{A}, \phi)$, and let $X = \sum_{m=1}^M P_m = M \bar{P}$. The Cauchy transform of a Bernoulli($\alpha$) projection is $G_1(z) = \frac{1-\alpha}{z} + \frac{\alpha}{z-1}$. Setting $G_1(z) = w$ gives $w z^2 - (w+1) z + (1-\alpha) = 0$, whose analytic branch as $w \to 0$ is
$$
z_1(w) = \frac{1 + w + \sqrt{1 + 2\beta w + w^2}}{2w}, \qquad \beta := 2\alpha - 1 \in (-1, 1),
$$
yielding Voiculescu $R$-transform $R_1(w) = z_1(w) - \frac{1}{w} = \frac{w - 1 + \sqrt{1 + 2\beta w + w^2}}{2w}$. By freeness, $R_X(w) = M R_1(w)$ and $z_X(w) = \frac{M}{2} + \frac{2-M}{2w} + \frac{M}{2w}\sqrt{1 + 2\beta w + w^2}$. Differentiating and setting $z_X'(w) = 0$:
$$
0 = (M - 2) - M\frac{1 + \beta w}{\sqrt{1 + 2\beta w + w^2}}.
$$
For $M = 2$: $w = -1/\beta \implies x_\pm = 1 \pm \sqrt{1-\beta^2} = 1 \pm 2\sqrt{\alpha(1-\alpha)}$.
For $M \ge 3$: squaring, dividing by $4$ (using $1 - \beta^2 = 4\alpha(1-\alpha)$), and setting $u := 1/w$ yields $u^2 + 2\beta u - (\frac{M^2\alpha(1-\alpha)}{M-1} - 1) = 0$, hence $u + \beta = \pm\frac{M-2}{\sqrt{M-1}}\sqrt{\alpha(1-\alpha)}$. Substituting $\frac{1}{w}\sqrt{1+2\beta w + w^2} = \frac{M}{M-2}(u+\beta)$ into $z_X(w)$ yields
$$
x_\pm = 1 + (M-2)\alpha \pm 2\sqrt{(M-1)\alpha(1-\alpha)} \implies \lambda_\pm^{\text{free}}(M, \alpha) = \frac{1 + (M-2)\alpha \pm 2\sqrt{(M-1)\alpha(1-\alpha)}}{M}.
$$
Subtracting from $1$ yields $1 - \lambda_+^{\text{free}}(M, \alpha) = \frac{(\sqrt{(M-1)(1-\alpha)} - \sqrt{\alpha})^2}{M}$, strictly positive iff $\alpha < 1 - \frac{1}{M}$ (for $\alpha > 1 - \frac{1}{M}$, free additive convolution acquires an atom of mass $M\alpha - (M-1)$ at $1$). $\square$

### A.4 Proof of Theorem 1c (Finite-$D$ Davis–Kahan Recovery & $\gamma$-Invariance)
Let $\Delta_{\text{emp}} := 1 - \lambda_{\max}(\bar{P}|_{\mathcal{S}_0^\perp}) > 0$. Since $\|\widehat{\bar{P}} - \bar{P}\|_{\text{op}} \le \frac{1}{M}\sum_m \|\widehat{P}_m - P_m\|_{\text{op}} \le \epsilon$, Weyl's inequality gives $\lambda_r(\widehat{\bar{P}}) \ge 1 - \epsilon$ and $\lambda_{r+1}(\widehat{\bar{P}}) \le 1 - \Delta_{\text{emp}} + \epsilon$, ensuring $\hat{r} = r$ whenever $\epsilon < \frac{1}{2}\Delta_{\text{emp}}$ and $\tau_{\text{null}} \in (1 - \Delta_{\text{emp}} + \epsilon, 1 - \epsilon)$. Davis–Kahan $\sin\Theta$ yields $\|\sin\Theta(\widehat{\mathcal{S}}_0, \mathcal{S}_0)\|_{\text{op}} \le \epsilon / (\Delta_{\text{emp}} - 2\epsilon)$. Because $P_m$ is independent of $\gamma = \|E_m\|_{\text{op}}/\|A_m\|_{\text{op}}$ (given $r + r_{\text{nuis}} \le r_m$), $\|\widehat{W}_1^{(1)}\Pi_{\widehat{\mathcal{S}}_0}\Pi_{\mathcal{S}_0}^\perp\|_F^2 \le \|\widehat{W}_1^{(1)}\|_F^2 \|\sin\Theta(\widehat{\mathcal{S}}_0, \mathcal{S}_0)\|_{\text{op}}^2 \le \epsilon^2 / (\Delta_{\text{emp}} - 2\epsilon)^2$. $\square$

### A.5 Proof of Theorem 2a (Necessary & Sufficient Subspace Identifiability)
Exact intersection $\bigcap_{m=1}^M \mathcal{S}_m = \mathcal{S}_0$ requires $\mathcal{S}_m \supseteq \mathcal{S}_0$ for all $m$ (Condition 0). Under Condition 0, $\mathcal{S}_m = \mathcal{S}_0 \oplus \mathcal{N}_m$ gives $\bigcap_m \mathcal{S}_m = \mathcal{S}_0 \oplus \bigcap_m \mathcal{N}_m$, equal to $\mathcal{S}_0$ iff $\bigcap_m \mathcal{N}_m = \{0\}$. If $r = d_{\text{in}}$ then $\mathcal{S}_0^\perp = \{0\}$; if $r_{\text{nuis}} = D := d_{\text{in}} - r$ then $\mathcal{N}_m = \mathcal{S}_0^\perp$ for all $m$. Inside $D$-dimensional $\mathcal{S}_0^\perp$, $\operatorname{codim}(\mathcal{N}_m) = D - r_{\text{nuis}}$; for general-position / Haar-independent subspaces, $\operatorname{codim}(\bigcap_{m=1}^M \mathcal{N}_m) = \min(D, M(D - r_{\text{nuis}}))$ a.s., hitting $D$ iff $M \ge \lceil (1-\alpha)^{-1} \rceil$. Strict asymptotic spectral gap $\Delta_{\text{gap}}(M, \alpha) > 0$ follows from Theorem 1b iff $M > (1-\alpha)^{-1}$. $\square$

### A.6 Proof of Theorem 2b (Confounder Entanglement Impossibility)
Let $R_{\text{swap}} \in O(d_{\text{in}})$ be an involution swapping $\mathcal{S}_0$ and $\mathcal{S}_{\text{conf}}$ while fixing $(\mathcal{S}_0 \oplus \mathcal{S}_{\text{conf}})^\perp$. Exchangeability under $W_1^{(m)} \mapsto W_1^{(m)} R_{\text{swap}}$ implies $\operatorname{TV}(P_1, P_2) = 0$, so by Le Cam's two-point bound any $O(d_{\text{in}})$-equivariant test distinguishing $\mathcal{S}_0$ from $\mathcal{S}_{\text{conf}}$ incurs error probability $\ge \frac{1}{2}(1 - \operatorname{TV}) = \frac{1}{2}$. For general $r, r_c$, every $\mathcal{S}_m \supseteq \mathcal{S}_0 \oplus \mathcal{S}_{\text{conf}}$, requiring at least one additional task $\mathcal{S}_{M+1}$ intersecting $\mathcal{S}_{\text{conf}}$ trivially to reduce the intersection to $\mathcal{S}_0$. $\square$

### A.7 Proof of Theorem 2c (Cyclic-Group Fourier Multiplicity & Disjoint-Basin Impossibility)
For odd prime $p$, the $(p-1)$-dim zero-mean subspace of $\mathbb{R}^p$ decomposes orthogonally into $F = (p-1)/2$ irreducible 2D real representations $\operatorname{span}\{\cos(k\theta), \sin(k\theta)\}$. Helmert-Simplex $E \in \mathbb{R}^{p \times (p-1)}$ satisfies $E^\top E = p I_{p-1}$, preserving orthogonality $V_k \perp V_{k'}$ ($\dim V_k = 4$ for pairs $(a, b)$). Thus $\bigcap_m \mathcal{S}_m = \bigoplus_{k \in \bigcap S_m} V_k$ has rank $4|\bigcap S_m|$, and $\bar{P}$ has eigenvalue $\frac{1}{M}|\{m : k \in S_m\}|$ on $V_k$. If $S_A \cap S_B = \emptyset$, discrete Fourier orthogonality yields $\langle E_A E_A^\top, E_B E_B^\top \rangle_F = 0$ identically. For uniform size-$s$ subsets ($M=2$), $\binom{F-s}{s}$ subsets are disjoint from $S_1$ (zero when $2s > F$), giving $\mathbb{P}(S_1 \cap S_2 \neq \emptyset) = 1 - \binom{F-s}{s}/\binom{F}{s}$. $\square$

### A.8 Proof of Theorem 2d (Subspace $O(r)$ vs. ReLU-Cone $S_r$ Identifiability)
(1) For any $R \in O(r)$, $(R U_0)^\top (R U_0) = U_0^\top U_0 = \Pi_{\mathcal{S}_0}$, so every functional of $\Pi_{\mathcal{S}_0}$ is $O(r)$-invariant. (2) For ReLU neurons $h_{1,i}^{(m)}(x) = \operatorname{ReLU}(w_i^{(m)\top} x + b_i^{(m)})$, $\nabla_x^2 h_{1,i}^{(m)} = \|w_i^{(m)}\|_2 \hat{w}_i^{(m)} \hat{w}_i^{(m)\top}\delta(\hat{w}_i^{(m)\top} x + \hat{b}_i^{(m)})$ concentrates on hyperplane $H_i^{(m)}$. Intersecting finite hyperplane sets across tasks sharing $r$ non-degenerate kink hyperplanes uniquely recovers unordered normals $\{\pm u_j\}$ (signed under asymmetry), reducing $O(r)$ to $S_r$. Conversely, $O(r)$-invariant task laws preserve solutions under every $R \in O(r)$. $\square$

### A.9 Proof of Theorem 2e (Procrustes Null Absorption & Exact Zero-Diagonal Gram Null)
(1) By von Neumann's trace inequality, $\max_{Q \in O(d_{\text{model}})} \operatorname{Tr}(Q^\top E_A^\top E_B) = \|E_A^\top E_B\|_*$. With thin SVDs of rank $r_E \le n \le d_{\text{model}}$, if $\Sigma_A = \Sigma_B = r_E^{-1/2} I_{r_E}$ and $L \in O(n)$ satisfies $L\operatorname{im}(U_B) = \operatorname{im}(U_A)$, then $U_A^\top L U_B \in O(r_E)$ has all $r_E$ singular values equal to $1$, yielding $\|E_A^\top L E_B\|_* = r_E^{-1}\cdot r_E = 1.000$ identically.
(2) Under $E \mapsto E Q_{\text{res}}^\top$, $E E^\top$ and $E M_{QK/VO} E^\top$ are identically invariant to $\mathcal{G}_{\text{res}} \times (GL(d_h)^2)^H$. For $A = \widetilde{G}_A^{\text{off}}, B = \widetilde{G}_B^{\text{off}}$ ($A_{ii}=B_{ii}=0$, $\sum_{i\neq j} A_{ij} = \sum_{k\neq \ell} B_{k\ell} = 0$) and $\Pi \sim \operatorname{Unif}(S_V)$:
$$
\mathbb{E}_\Pi\langle A, \Pi B \Pi^\top \rangle_F = \sum_{i \neq j} A_{ij} \mathbb{E}_\Pi[B_{\pi(i)\pi(j)}] = \left(\frac{1}{V(V-1)}\sum_{k\neq \ell} B_{k\ell}\right)\sum_{i\neq j} A_{ij} = 0.
$$
Explicit off-diagonal centering subtracts $\bar{g}_{\text{off}} = -\operatorname{Tr}(\widetilde{G})/(V(V-1))$, removing the $O(1/V)$ positive bias of naive diagonal zeroing. For continuous symmetric traceless $\widetilde{G}^{\text{tr}} \in \mathcal{V}_0$, Schur's Lemma (`small_matrix_rmt` Thm 3e) gives exact null mean $0$ and cosine variance $\frac{2}{(d_{\text{in}}-1)(d_{\text{in}}+2)}$ (non-symmetric $\mathcal{K}_{QK}, \mathcal{K}_{VO} \in \mathcal{V}_0 \oplus \mathfrak{so}(d_{\text{in}})$ use Haar-$O(d_{\text{in}})$ MC). $\square$

### A.10 Proof of Theorem 3a (Infinite-Line Hessian Obstruction for 2D Diamond Moats)
For any 1-hidden-layer ReLU network $f(s) = \sum_{i=1}^m a_i \operatorname{ReLU}(w_i^\top s + b_i) + c$ on $\mathbb{R}^2$ (distinct lines $L_i$), its distributional Laplacian is $\Delta f = \sum_{i=1}^m a_i \|w_i\|_2 \mathcal{H}^1|_{L_i}$. Matching $\phi_{\text{moat}}(s_1, s_2) = ||s_1|+|s_2|-c_1| - \mu_2$ requires $\Delta f = 0$ on $\{|s_1|+|s_2| > c_1\}\setminus(\{s_1=0\}\cup\{s_2=0\})$. Every off-axis line intersects this open exterior region in an unbounded ray, forcing $a_i = 0$; axis-aligned neurons yield separable $g_1(s_1)+g_2(s_2)$ with zero Laplacian on the 4 diagonal diamond segments $\{|s_1|+|s_2|=c_1\}$, contradicting $\Delta \phi_{\text{moat}} = 2\sqrt{2}\,\mathcal{H}^1|_{\{|s_1|+|s_2|=c_1\}} > 0$. Conversely, 4 Layer-1 neurons compute $r = \operatorname{ReLU}(\pm s_1) + \operatorname{ReLU}(\pm s_2)$ and 2 Layer-2 neurons compute $\operatorname{ReLU}(r - c_1) + \operatorname{ReLU}(c_1 - r) - \mu_2$ identically. $\square$

### A.11 Proof of Theorem 3b (Active-PR-Subspace Restricted Haar Null & Linear Residualization)
(1) Two generic maps of the same low-dim $s = U_0 x \in \mathbb{R}^r$ share degree-$\le 2$ Hermite overlap $\Theta(\min(1, d/p_r))$ ($p_r = r + r(r+1)/2$), vastly exceeding input-rotated null overlap $O(d/d_{\text{in}}^2)$. (2) Let $\bar{H}_{\ell-1}^{(2)} = U_h \Sigma_h V_h^\top$ have active-PR subspace $V_{\text{eff}} = V_{h,:r_{\text{eff}}}$ and $\Pi_{\text{eff}}^\perp = I - V_{\text{eff}} V_{\text{eff}}^\top$. Unconstrained $Q_b \sim \operatorname{Haar}(O(d_{\ell-1}))$ dilutes $\|W_\ell^{(2)} Q_b V_{\text{eff}}\|_F^2$ down to $\frac{r_{\text{eff}}}{d_{\ell-1}}\|W_\ell^{(2)}\|_F^2$ in expectation, biasing $\mu_{\text{cond}}$ downward. Under $Q_{\text{full}}^{(b)} = V_{\text{eff}} Q_b V_{\text{eff}}^\top + \Pi_{\text{eff}}^\perp$ ($Q_b \in O(r_{\text{eff}})$), both $\|W_\ell^{(2)} Q_{\text{full}}^{(b)} V_{\text{eff}}\|_F^2 = \|W_\ell^{(2)} V_{\text{eff}}\|_F^2$ and $\|W_\ell^{(2)} Q_{\text{full}}^{(b)} \Pi_{\text{eff}}^\perp\|_F^2 = \|W_\ell^{(2)} \Pi_{\text{eff}}^\perp\|_F^2$ are preserved identically without whitening tail PCs. Projecting onto $(I - B_{<\ell} B_{<\ell}^\top)$ strips 100% of Layer-$(\ell-1)$ linear echoes. $\square$

### A.12 Proof of Theorem 4a (Direct-Sum Zero ReLU Mixing vs. Rotated Orthogonal Mixing)
(1) On disjoint row blocks $\mathcal{I}_a$, $(W_{\text{comp}}^{\text{DirectSum}} x)_{\mathcal{I}_a} = [Q_a s_a; -Q_a s_a]/\sqrt{2}$ depends solely on $s_a$. Since $\operatorname{ReLU}(t) - \operatorname{ReLU}(-t) = t$ for all $t \in \mathbb{R}$, $\sqrt{2}\,Q_a^\top(h_{\mathcal{I}_a^+} - h_{\mathcal{I}_a^-}) = s_a$ with exact zero cross-core interference. (2) Under generic $Q_{\text{mix}} \in O(d)$, pre-activations $u_{a,i} + u_{b,i}$ satisfy $\operatorname{ReLU}(u_{a,i}+u_{b,i}) - \operatorname{ReLU}(u_{a,i}) - \operatorname{ReLU}(u_{b,i}) = -\min(|u_{a,i}|, |u_{b,i}|)\mathbf{1}[u_{a,i}u_{b,i}<0]$, yielding strictly positive interference variance whenever $\mathbb{P}(u_{a,i}u_{b,i}<0) > 0$. $\square$

### A.13 Proof of Theorem 4b (Exact Chordal Welch Tight Fusion Frame Bound)
Let $P_a = Q_a Q_a^\top$ ($\operatorname{Tr}(P_a)=r$, $P_a^2=P_a$) and $S = \sum_{a=1}^M P_a$ ($\operatorname{Tr}(S) = Mr$). By Cauchy–Schwarz on eigenvalues $\lambda_1,\dots,\lambda_d$ of $S$, $\operatorname{Tr}(S^2) \ge \frac{1}{d}(\operatorname{Tr} S)^2 = \frac{M^2 r^2}{d}$ (equality iff $S = \rho I_d$). Expanding $\operatorname{Tr}(S^2) = Mr + \sum_{a \neq b}\|Q_a^\top Q_b\|_F^2$ yields $\sum_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge Mr(\rho - 1)$; dividing by $M(M-1)$ gives $\max_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge \frac{1}{M(M-1)}\sum_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge \frac{r(\rho - 1)}{M - 1} = \frac{r(Mr - d)}{d(M - 1)}$. $\square$

### A.14 Proof of Theorem 4c (Exact Linear Matched-Filter SNR & Haar Ratio)
For $x = \sum_{c\in A(x)} U_c^\top s_c$ ($U_a U_c^\top = \delta_{ac} I_r$), $\hat{s}_a = \sqrt{\rho}\,Q_a^\top(W_{\text{comp}} x) = s_a + \sum_{b\in A(x)\setminus\{a\}} (Q_a^\top Q_b) s_b$. With independent $s_c \sim \mathcal{N}(0, I_r)$, signal power is $\mathbb{E}\|s_a\|_2^2 = r$ and interference power is $\sum_{b\neq a}\|Q_a^\top Q_b\|_F^2$. For Equi-Chordal TFF ($\|Q_a^\top Q_b\|_F^2 = \frac{r(\rho-1)}{M-1}$), this gives $\operatorname{SNR}_{\text{lin}}^{\text{ETF}} = \frac{M-1}{(k_{\text{act}}-1)(\rho-1)}$ ($+\infty$ at $k_{\text{act}}=1$, $\frac{1}{\rho-1}$ at $k_{\text{act}}=M$). For independent Haar frames, $\mathbb{E}[Q_b Q_b^\top] = \frac{r}{d}I_d$ implies $\mathbb{E}\|Q_a^\top Q_b\|_F^2 = \frac{r^2}{d}$ and $\operatorname{SNR}_{\text{lin}}^{\text{Haar}} = \frac{d}{(k_{\text{act}}-1)r}$, giving ratio $\frac{(M-1)r}{Mr-d} = \frac{1-1/M}{1-1/\rho} > 1$ for all $\rho > 1, d > r$. $\square$

### A.15 Proof of Theorem 4d (Superposition–Flattening Law-1 Closure)
Given $W_{\text{comp}}^{\text{ETF}} = \rho^{-1/2}\sum_{a=1}^M Q_a U_a$ with $U_a U_b^\top = \delta_{ab} I_r$ and $\sum_{a=1}^M Q_a Q_a^\top = \rho I_d$:
$$
W_{\text{comp}}^{\text{ETF}}\big(W_{\text{comp}}^{\text{ETF}}\big)^\top = \frac{1}{\rho}\sum_{a=1}^M\sum_{b=1}^M Q_a (U_a U_b^\top) Q_b^\top = \frac{1}{\rho}\sum_{a=1}^M Q_a Q_a^\top = I_d.
$$
Hence all $d$ nonzero eigenvalues equal $1$, giving $\operatorname{PR}(W_{\text{comp}}^{\text{ETF}}) = d$ and $\kappa_2(W_{\text{comp}}^{\text{ETF}}) = d / \operatorname{PR} = 1.000000$. $\square$
