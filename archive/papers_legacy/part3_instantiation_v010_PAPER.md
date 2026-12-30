# Concept Instantiation Windows, 1-Bit Scale-Quotient Seeds, Multi-Generation Contraction, and Reversible Closed-Loop Theory ($\mathcal{I} \leftrightarrow \mathcal{E}$)

**Subproject:** `concept_instantiation` v0.1.0 (MIT) · **Monorepo:** [`small-matrix-weight-physics`](../../README.md) · **Part 2 Companion:** [`posthoc-concept-extraction`](../posthoc-concept-extraction/PAPER.md)  
**Navigation:** [README (`README.md`)](README.md) · [中文论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [中文说明 (`README_ZH.md`)](README_ZH.md) · [Audit & Falsification Log (`AUDIT_LOG.md`)](AUDIT_LOG.md)

> [!NOTE]
> **Attribution / Scope:** The core conjecture and structural design were proposed by the human author. Proofs, code, experiments, and audit-log entries were generated with AI assistance and are included for reproducibility. The author cannot independently explain every proof step; readers are encouraged to verify via the provided scripts and [`AUDIT_LOG.md`](AUDIT_LOG.md). This monograph is a public record of an AI-assisted conjecture → adversarial critique → proof → pre-registered experiment → independent audit workflow, not a claim of peer-reviewed correctness.

---

## Abstract

Post-hoc data-free concept extraction ($\mathcal{E}$) recovers invariant subspaces and tight-frame cores from independently trained checkpoints, yet extraction is only half of a closed scientific theory: extraction succeeds only if training *first instantiated* the latent concept cleanly inside weight space, and an extracted core is useful only if it can be *re-instantiated* onto unseen constraints, packed without capacity collapse, and cycled across generations without weight-space drift. We formalize the **Forward Instantiation Operator** $\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto \theta$ and close the **Bidirectional Loop** $\mathcal{I} \leftrightarrow \mathcal{E}$ across four coupled pillars evaluated strictly on three domain-neutral pure-math primitives (low-rank Gaussian subspace, algebraic cyclic groups $\mathbb{Z}_{17}/\mathbb{Z}_{23}$, and persistent-drift Ornstein–Uhlenbeck latent dynamical sequences) over small-matrix architectures (`5L ReLU/GELU MLP`, `Pre-RMSNorm ResMLP`, `2L Tiny Transformer`):

1. **Pillar 1 — Effective Instantiation Window ($\mathcal{W}_{\text{eff}}$; Theorems 1a–1b):** Separates genuine weight-space instantiation from Lazy-NTK lock-in, gradient-starvation shortcuts, optimizer- and architecture-aware over-weight-decay collapse (coupled $L_2$ in homogeneous MLPs vs. the $\epsilon_{\text{Adam}}$-regime bifurcation in AdamW), and Leap-$\ge 4$ saddle stalls; proves an exact nested-constraint / RKHS parameter-norm grokking bifurcation; and pairs $\mathcal{I}$ with $\mathcal{E}$ in a two-checkpoint Anti-Shortcut Gate (**signed `AUROC = 1.0000`, `p₂ = 4.65e-08`**).
2. **Pillar 2 — 1-Bit Seed Directed Training (Theorems 2a–2b):** Proves that 1-bit sign supervision acts as an exact $\mathbb{R}_{>0}$ scale-quotient denoiser cutting orthogonal-nuisance leakage by **`5.99×–8.06×`** (`5L ReLU MLP`) / **`3.36×–7.85×`** (`Pre-RMSNorm ResMLP`) vs. all five linear-amplitude losses and by **`4.61×–7.57×`** (`5L ReLU MLP`) / **`3.64×–4.73×`** (`Pre-RMSNorm ResMLP`) relative to `rank_norm`/`log_sign` (`p₂ = 0.00195`), alongside exact radial-concept (`RMSNorm = 0.5043`), shift, and asymmetric-bias impossibility boundaries; and proves low-Leap dimensionality collapse (`d_in → r`), amplitude-corrupted $\mathbb{Z}_{23}$ grokking rescue (honestly disclosing `WD_Only (wd=2.0) = 0.7189`), and **Probit-Dithering Calibration** recovering unobservable Kalman-filtered latent OU drift states (`conv0_R2 = +0.2847` vs `Huber_Corrupt +0.1583`, `p₂ = 0.00195`).
3. **Pillar 3 — Re-Instantiability Geometry, Capacity Crossover & Multi-Generation Loops (Theorems 3a–3c):** Proves simultaneous optimality of antithetic tight-frame compilation (`ETF`: `κ₂ = 1.0000`, `A_cone = 0.1250`, `μ_dead = 0.0000`) over `ZeroPad_RankR` (`μ_dead = 0.9375`, `+16.01% FR, 13.30×` faster), maps the tiny-matrix three-zone crossover (`ρ_ReLU ≤ 1 → 1 < ρ_ReLU ≤ 2 → ρ_lin > 1`), and proves anchored multi-generation contraction & accumulation versus fresh-student self-breeding collapse (**scarce-data `G=6`: `+0.4356 ov / +18.97% FR` over `Fresh_SingleGen_M3`, `p₂ = 0.00195`**; self-healing `g0=0.4477 → g3=0.9920`).
4. **Pillar 4 — Bidirectional Reversibility & Defect Decomposition ($\mathcal{I} \leftrightarrow \mathcal{E}$; Theorems 4a–4b):** Frames closure rigorously via gauge-quotiented Grassmannian retraction defects $\Delta_{\text{rev}} = (\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$ with $\delta_{\text{cone}} = \mu_{\text{dead}} + (\kappa_2 - 1)/r \in [0, 2 - 1/r]$. Decoupled 10,000-draw seed-stratified permutation tests confirm both axes independently (**fixed `δ_cone=0`: `ρ = +0.9654, p₂ = 9.999e-05`; fixed `δ_sub=0`: `ρ = +0.8047, p₂ = 9.999e-05`**; `6a` composite `+0.9338` pre-fix, **`+0.9848`** post-Bugfix #2), while reporting an honest null result on arbitrary unpaired $\mathbb{Z}_{17}$ seeds (`AUROC = 0.3333, p₂ = 0.4286`).

Across all six pre-registered Stage 2 falsification suites (`N = 10` independent seeds/cell, strict two-sided `p₂ < 0.05`, `0` NaN/Inf, `JB ≤ 0.5335`, `max_norm_rel_err = 8.37e-09`), we record **`0 KILL TRIGGERS | 6/6 HONEST PARTIAL (STRONG CORE CORROBORATION)`**, accompanied by six mandatory methodological disclosures and two `v0.1.0` standalone package bugfixes.

---

## 0. Introduction, Epistemic Ledger & Pure-Math Primitives

Parts 1 (`small_matrix_rmt` v0.1.1) and 2 ([`concept_extraction` v0.1.0](../posthoc-concept-extraction/PAPER.md)) established the symmetry group $\mathcal{G}_{\text{arch}}$ of small-matrix neural weights, Law-1 spectral flattening ($\kappa_2 = d/\operatorname{PR} \downarrow 1$), and the **Reverse Extraction Operator** $\mathcal{E}: (\theta^{(1)}, \dots, \theta^{(M)}) \mapsto (\widehat{\Pi}_{\mathcal{S}_0}, W_{\text{core}})$—operating post-hoc with zero real data, zero shared initialization, and zero joint retraining. Part 2 also uncovered genuine physical barriers: the $\mathbb{Z}_{17}$ `64%` grokking data-fraction wall, the Leap-4 saddle stall on `D3_AbsFold`, the `2r` ReLU cone-mixing wall, the $\rho_{\text{lin}} = 2$ chordal Welch `0 dB` wall, and the high-rank 8-moat Depth-2 spectral compression wall.

Part 3 closes the loop by formalizing the **Forward Instantiation Operator** $\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto \theta$ and the **Bidirectional Closed-Loop Dynamics** $\mathcal{I} \leftrightarrow \mathcal{E}$. All code in the released `concept_instantiation v0.1.0` package (`src/concept_instantiation/`) is **100% standalone** (requiring Python `3.9+`, `numpy`, `scipy`, `torch`; optional `matplotlib` for `[figures]`), with **zero `small_matrix_rmt` and zero `concept_extraction` runtime dependency**.

### Epistemic Separation Ledger

| Category | Designation | Scope |
| :--- | :--- | :--- |
| **(A) Proven Mathematical Theorems** | **Theorems 1a–1b, 2a–2b, 3a–3c, 4a–4b** | Exact spectral, measure-theoretic, optimization, and Grassmannian theorems with self-contained proofs in **Appendix A (A.1–A.11)**. |
| **(B) Analytical Benchmarks & Primitives** | **Primitives I–III (§0.1)** | Pure-math testbeds across `5L ReLU/GELU MLP`, `Pre-RMSNorm ResMLP`, and `2L Tiny Transformer` ($d \in \{16, 32, 64, 256\}$). |
| **(C) Pre-Registered Stage 2 Validation** | **`P1`–`P6` (§6, `N = 10` seeds/cell)** | Immutable RTX 4080 evaluation (`9,591.73s`), strict two-sided `p₂`, `7/7` SHA-256 digests (`AUDIT_LOG.md`). Stage 1 exploratory sanity prototypes (`Probes A–G`, `N=3–5`) are archived strictly separately in [`AUDIT_LOG.md`](AUDIT_LOG.md) §1 and never substituted for Stage 2 results. |
| **(D) Disclosures & Limitations** | **§7 (D1–D6 + 2 `v0.1.0` Bugfixes)** | Verbatim methodological caveats, exact misses against strict pre-registered gates, honest null results, and release bugfixes. |

### 0.1 Three Domain-Neutral Pure-Math Primitives

1. **Primitive I — Continuous Low-Rank Directional Subspace ($z = U_0 x \in \mathbb{R}^r$, $r = 4, d_{\text{in}} = 32$):**
   Inputs $x \sim \mathcal{N}(0, I_{d_{\text{in}}})$, orthonormal basis $U_0 \in \operatorname{St}(r, d_{\text{in}})^\top$ ($U_0 U_0^\top = I_r$), orthogonal 2D nuisance subspace $V_{\text{nuis}} \perp \mathcal{S}_0 = \operatorname{row}(U_0)$. Corrupted continuous observations follow
   $$
   y = \alpha(x) \cdot f(U_0 x) + \eta, \qquad \alpha(x) = \alpha_{\text{nuis}}(V_{\text{nuis}} x) \cdot \xi_{\text{heavy}} > 0,
   $$
   spanning Leap-1 half-spaces ($\operatorname{sign}(w^\top z)$), Leap-2 bilinear quadratics ($f_{\text{src}}(z) = z_1 z_2 + z_3 z_4$, with unseen orthogonal $B_{\text{new}} = \mathbf{1}[z_1 z_3 - z_2 z_4 > 0]$ satisfying exact population Joint Bayes $0.5000$ by Lemma A.10 and empirical `JB <= 0.5335 <= 0.55`), Leap-4 parity stalls ($\operatorname{sign}(z_1 z_2 z_3 z_4)$), shifted/asymmetric regimes (`Shift_c1.5`, `AsymBias_0.5`), and purely radial targets ($B_{\text{rad}} = \mathbf{1}[\|z\|_2^2 > \tau_{\text{med}}]$ with $\tau_{\text{med}}$ fitted strictly on `X_tr`).
2. **Primitive II — Discrete Algebraic Group ($\mathbb{Z}_p$, $p \in \{17, 23\}$):**
   Pairs $(a, b) \in \mathbb{Z}_p \times \mathbb{Z}_p$ ($N = p^2 \in \{289, 529\}$) embedded via exact $\operatorname{cond}(E) = 1.000$ Helmert-Simplex representations or discrete token IDs (`2L Tiny Transformer`). Primary targets are $(a + b) \bmod p$; cyclic Fourier-sector auxiliary bits $b_k^{\cos}(a, b) = \mathbf{1}[\cos(2\pi k(a+b)/p) > 0]$, $b_k^{\sin}(a, b) = \mathbf{1}[\sin(2\pi k(a+b)/p) > 0]$ (and corrupted counterparts) are built **strictly on `tr_idx`** with zero validation leakage.
3. **Primitive III — Latent Persistent-Drift Ornstein–Uhlenbeck Sequence ($x_{1:T} \in \mathbb{R}^{T \times d}$, $T = 16, H = 8, d = 32, r = 2$):**
   Discrete-time linear-Gaussian dynamical system with unobservable velocity/drift $v_t \in \mathbb{R}^r$, noisy latent displacement $\Delta s_t \in \mathbb{R}^r$, and $(d - r)$ orthogonal AR(1)/OU nuisance processes $n_t \in \mathbb{R}^{d-r}$:
   $$
   v_t = \rho_v v_{t-1} + \sigma_v \varepsilon_t^{(v)}, \qquad \Delta s_t = v_{t-1} + \sigma_s \varepsilon_t^{(s)}, \qquad x_t = U_0^\top \Delta s_t + U_\perp^\top n_t \in \mathbb{R}^d,
   $$
   strictly asserting causal separation (`ds_next = ds[:, burn+T]` outside observed `X = x[:, burn:burn+T]`), with optional future amplitude corruption $\alpha_{T+1} \Delta s_{T+1}$. The cheap 1-bit seed is $\operatorname{sign}(u^\top \Delta s_{T+1})$; downstream unseen readouts (`n_few = 150`, post-trunk `final_norm = None`) probe unobservable Kalman drift $\hat{v}_T$, asymmetric first-passage excursion $g_{\text{asym}}(x_{1:T}) := \mathbf{1}[\max_{1 \le h \le H}(s_{T+h,0} - s_{T,0}) > \kappa_+ \land \min_{1 \le h \le H}(s_{T+h,0} - s_{T,0}) > -\kappa_-]$, and convex rectified drift $g_{\text{conv}}(x_{1:T}) := \operatorname{ReLU}((s_{T+H,0} - s_{T,0}) - \tau_+)$.

---

## 1. Pillar 1 — Effective Instantiation Window ($\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto W$)

Equating **in-task validation accuracy** $\mathcal{A}_{\text{val}}(\theta)$ with **weight-space concept instantiation** is a pervasive error: linearized NTK learners and simplicity-bias shortcuts can achieve high training or even moderate validation accuracy while Layer-1 weights stay dispersed orthogonally across all $d_{\text{in}}$ dimensions ($\operatorname{ov}(\mathcal{S}_1, \mathcal{S}_0) \approx r/d_{\text{in}}$).

**Definition 1.1 (Instantiation Quality Vector & Effective Window).** Given latent concept $\mathcal{C}_0$ ($\mathcal{S}_0 = \operatorname{row}(U_0)$, $\dim \mathcal{S}_0 = r < d_{\text{in}}$) and training configuration $\mathcal{C}$, let $\theta = \mathcal{I}(\mathcal{C}_0; \mathcal{C})$ and define
$$
\mathcal{Q}(\theta; \mathcal{C}_0) := \Big(\underbrace{\operatorname{ov}(\mathcal{S}_1(\theta), \mathcal{S}_0)}_{\text{subspace recovery}},\; \underbrace{\mathcal{E}_{\text{sig}}(\theta) := \frac{\|W_1 \Pi_{\mathcal{S}_0}\|_F^2}{\|W_1\|_F^2}}_{\text{concept energy concentration}},\; \underbrace{\mathcal{A}_{\text{val}}(\theta)}_{\text{in-task gen.}},\; \underbrace{\mathcal{T}_{\text{FR}}(\theta; B_{\text{new}})}_{\text{unseen frozen transfer}}\Big).
$$
Configuration $\mathcal{C}$ lies inside the $(\epsilon_{\text{ov}}, \tau_{\text{val}}, \delta_{\text{tr}})$-**Effective Instantiation Window** $\mathcal{W}_{\text{eff}}(\mathcal{C}_0)$ iff $\operatorname{ov}(\mathcal{S}_1(\theta), \mathcal{S}_0) \ge 1 - \epsilon_{\text{ov}}$, $\mathcal{A}_{\text{val}}(\theta) \ge \tau_{\text{val}}$ (`G9`: $0.80$ continuous / $0.85$ grokked $\mathbb{Z}_p$), and $\mathcal{T}_{\text{FR}}(\theta; B_{\text{new}}) \ge \mathcal{T}_{\text{FR}}(\theta_{\text{scratch}}; B_{\text{new}}) + \delta_{\text{tr}}$.

### Theorem 1a (Three-Regime Instantiation Phase Diagram — Proof in App. A.1)

*Consider an $L$-layer small-matrix network ($L \ge 2$, width $d$, input dimension $d_{\text{in}}$) with Layer-1 initialization $W_1(0) = \sigma_{\text{init}} W_1^{\text{std}}$, target Leap complexity $L_{\text{leap}} := \operatorname{Leap}(\mathcal{T})$, effective curvature $\gamma_{\text{sig}} > 0$, and weight decay $\lambda_{\text{wd}} \ge 0$ trained for $T$ steps. Parameter space partitions into three regimes:*

1. ***Regime I — Under-Constrained / Lazy NTK / Gradient-Starvation Shortcut / Memorization Collapse:***
   - *(I-a) Lazy / NTK Boundary:* Under $\alpha_{\text{lazy}}$-scaled output $f_\alpha(x) = \alpha_{\text{lazy}}(f(\theta; x) - f(\theta_0; x))$ trained with **SGD learning rate $\eta = \eta_0 / \alpha_{\text{lazy}}^2$** (scale-invariant Adam cancels $\alpha_{\text{lazy}}$, and narrow $d=32$ lacks tangent-kernel rank), $\|\Delta W_1\|_F \le O(\alpha_{\text{lazy}}^{-1})$ and
     $$
     \big|\operatorname{ov}(\mathcal{S}_1(\theta_T), \mathcal{S}_0) - \operatorname{ov}(\mathcal{S}_1(\theta_0), \mathcal{S}_0)\big| \;\le\; \frac{\sqrt{2}\,C_0}{\alpha_{\text{lazy}}(\Delta_{\text{init}} - C_0/\alpha_{\text{lazy}})} \;\xrightarrow{\alpha_{\text{lazy}} \to \infty}\; 0.
     $$
   - *(I-b) Gradient-Starvation Shortcut Boundary:* If an orthogonal Leap-1 feature $u_{\text{short}} \perp \mathcal{S}_0$ agrees on fraction $1 - \varepsilon_{\text{short}}$ of `X_tr`, reaching margin $m_t = \Omega(\log(1/\varepsilon_{\text{short}}))$ starves residual logistic gradients along $\mathcal{S}_0$ to $O(\varepsilon_{\text{short}})$. When $\varepsilon_{\text{short}}$ falls below the noise/WD threshold, training accuracy approaches `100%` while un-shortcutted validation collapses toward `50%` and $\operatorname{ov}(\mathcal{S}_1, \mathcal{S}_0)$ falls sharply below Regime II.
   - *(I-c) Unregularized Memorization Floor:* At $\lambda_{\text{wd}} = 0$ (or $n_{\text{tr}} < n_{\text{crit}}$), $W_1 \Pi_{\mathcal{S}_0}^\perp$ absorbs noise without pruning, driving $\mathcal{E}_{\text{sig}} \to r/d_{\text{in}}$.
2. ***Regime II — Effective Instantiation Window $\mathcal{W}_{\text{eff}}(\mathcal{C}_0)$:*** *When $\alpha_{\text{lazy}} = O(1)$, $n_{\text{tr}} \ge n_{\text{crit}}(\mathcal{C}_0, L_{\text{leap}})$, $\lambda_{\min} \le \lambda_{\text{wd}} \le \lambda_{\max}$, and $L_{\text{leap}} \le L_{\max}$, SGD with weight decay contracts orthogonal nuisance energy exponentially up to a finite-sample floor:*
   $$
   \mathbb{E}\|W_1(t)\Pi_{\mathcal{S}_0}^\perp\|_F^2 \;\le\; e^{-2\eta\lambda_{\text{wd}} t}\|W_1(0)\Pi_{\mathcal{S}_0}^\perp\|_F^2 + O\!\left(\frac{\eta\,d(d_{\text{in}}-r)\sigma_{\text{grad}}^2}{n_{\text{tr}} \lambda_{\text{wd}}}\right),
   $$
   *sustaining $\|W_1(t)\Pi_{\mathcal{S}_0}\|_F^2 = \Omega(d)$ and driving $\operatorname{ov}(\mathcal{S}_1(\theta_T), \mathcal{S}_0) \to 1$.*
3. ***Regime III — Over-Constrained / Optimizer- & Architecture-Aware WD Collapse / Leap-$\ge 4$ Stall:***
   - *(III-a) Trivial-Zero Collapse:* Under **coupled $L_2$** in **bias-free homogeneous $L$-layer ReLU MLPs ($L \ge 3$)** (excluding Pre-RMSNorm ResMLPs, whose normalized blocks are degree-$0$ scale-invariant), $\theta = 0$ is the unique global minimizer for $\lambda > \lambda_{\max}^{\text{L2}} := (2\log 2)^{(L-2)/L}(C_L \mathbb{E}\|x\|_2)^{2/L}$. Under **decoupled AdamW**, moderate $\lambda_{\text{wd}}$ merely enforces $|w_i| \lesssim 1/\lambda_{\text{wd}}$; true trivial-zero collapse triggers when homogeneous gradients $|g_i| = O(\|W\|^{L-1})$ drop into the **$\epsilon_{\text{Adam}}$-dominated regime ($|g_i| \ll 10^{-8}$)**, breaking scale invariance and causing exponential contraction $\|W_1(t)\|_F \propto (1 - \eta\lambda_{\text{wd}})^t \to 0$.
   - *(III-b) Leap-$\ge 4$ Saddle Stall:* Targets with zero Hermite/Fourier projections below degree $L_{\text{leap}} \ge 4$ require $\tilde{\Omega}(d_{\text{in}}^{\max(L_{\text{leap}}-1,1)})$ samples/steps for online 1-pass SGD (and $\tilde{\Omega}(d_{\text{in}}^{\max(L_{\text{leap}},2)})$ for batch GD), stalling at chance validation under polynomial small-matrix budgets.

### Theorem 1b (Minimum-Norm Grokking Bifurcation & Two-Checkpoint Anti-Shortcut Gate — Proof in App. A.2)

1. ***Data-Fraction Bifurcation on Finite Groups ($\mathbb{Z}_p$):*** *Let $\theta_{\text{gen}}$ be the minimal-norm generalizing Fourier circuit of constant squared parameter norm $C_{\text{grp}}(p) := \|\theta_{\text{gen}}\|_2^2$ independent of $f = n_{\text{tr}} / p^2$, and let $\Phi_{\text{mem}}(f) := \inf_{\theta \in \Theta_{\text{unstruct}}(f)} \|\theta\|_2^2$ be the minimal squared parameter norm of an unstructured interpolator on a nested subset $\mathcal{D}_{\text{tr}}(f)$ (in the NTK/RKHS limit, $\Phi_{\text{mem}}^{\text{NTK}}(f) = \operatorname{Tr}(Y_{\text{tr}}^\top K_{\text{tr}}^{-1} Y_{\text{tr}})$, strictly increasing with every non-redundant constraint via the Schur-complement increment $\|r_{n+1}\|_2^2 / s_{n+1} > 0$ and scaling as $\Theta(f \cdot p^2)$ for bounded-spectrum lookup kernels). Whenever $\Phi_{\text{mem}}(0^+) < C_{\text{grp}}(p) < \Phi_{\text{mem}}(1)$ and $\lambda_{\text{wd}} \in (\lambda_{\min}, \lambda_{\max})$, a unique critical fraction $f_{\text{crit}}(p) \in (0, 1)$ separates memorization ($f < f_{\text{crit}}$) from grokking ($f > f_{\text{crit}}$), directly explaining Part 2's $\mathbb{Z}_{17}$ `64%` vs. `80%` cliff.*
2. ***Two-Checkpoint Anti-Shortcut Gate:*** *Given two checkpoints $\theta^{(1)}, \theta^{(2)}$ trained on tasks $B_1, B_2$ sharing $\mathcal{C}_0$ with $\mathbb{P}_{\text{Bayes}}(B_2 \mid B_1) \le 0.55$ and disjoint potential shortcuts $\mathcal{U}_{\text{short}}^{(1)} \perp \mathcal{U}_{\text{short}}^{(2)}$, $\theta^{(1)}$ is certified inside $\mathcal{W}_{\text{eff}}(\mathcal{C}_0)$ iff (G-Val) both clear `G9`, (G-Spec) Part 2's extraction operator $\mathcal{E}(\theta^{(1)}, \theta^{(2)})$ clears its `DeflatedNull` spectral threshold, and (G-Unseen) the extracted core yields positive frozen transfer on unseen $B_{\text{new}}$.*

---

## 2. Pillar 2 — 1-Bit Seed Directed Training (Scale-Quotient Denoiser & Concept-Anchor Curriculum)

We strictly distinguish *optimizer-induced* multiplicative noise (which can aid basin escape) from *observation-channel* amplitude and heavy-tail corruption $y = \alpha(x) f(U_0 x) + \eta$.

### Theorem 2a (1-Bit $\mathbb{R}_{>0}$-Quotient Denoising & Impossibility Boundaries — Proof in App. A.3)

*Under Primitive I with $y = \alpha_{\text{nuis}}(x_\perp)\xi_{\text{heavy}} f(U_0 x) + \eta$ ($\alpha_{\text{nuis}}, \xi_{\text{heavy}} > 0$, independent symmetric $\eta$):*

1. ***Exact $\mathbb{R}_{>0}$-Quotient Invariance:*** *At $\eta = 0$, $b(x) := \operatorname{sign}(y) = \operatorname{sign}(f(U_0 x))$ identically for every positive $\alpha(x) > 0$, even when $\mathbb{E}[\xi_{\text{heavy}}^2] = \infty$ and $\alpha_{\text{nuis}}(x_\perp)$ varies arbitrarily. Under symmetric $\eta$, $\operatorname{sign}(\mathbb{P}(b=+1\mid x) - \frac{1}{2}) = \operatorname{sign}(f(U_0 x))$ everywhere, and $|\partial_g \ell_{\text{1bit}}| \le 1$ guarantees uniformly bounded gradient variance.*
2. ***MSE Collapse vs. Universal $L^2$ Bayes-Variance Nuisance Leakage:*** *When $\mathbb{E}[\xi_{\text{heavy}}^2] = \infty$, population MSE risk and gradient variance are infinite (whereas Huber, $L_1$, and Trimmed-MSE retain robustness when $\alpha_{\text{nuis}} \equiv 1$). Whenever $\alpha_{\text{nuis}}(x_\perp)$ is non-constant, every symmetric convex regression loss (`MSE`, fixed or adaptive-MAD `Huber`, `L1`, `Trimmed-MSE`) and every smooth strictly monotone compressed transform (`rank_norm`, `log_sign`, `tanh`) induces a strictly increasing odd conditional minimizer $\hat{y}^*(x) = \varphi_\rho(\alpha_{\text{nuis}}(x_\perp) f(U_0 x))$ ($\varphi_\delta'(s) > 0$ via implicit differentiation for fixed-$\delta$ Huber). By orthogonal projection in $L^2(\mathcal{N}(0, I_{d_{\text{in}}}))$, any pure-$\mathcal{S}_0$ network suffers strictly positive irreducible excess risk $\mathbb{E}[\operatorname{Var}(\hat{y}^*(x) \mid U_0 x)] > 0$, forcing nonzero nuisance leakage $\|W_1 \Pi_{\mathcal{S}_0}^\perp\|_F > 0$. Linear-amplitude losses suffer both large subspace overlap drop and high `nuisLeak`; compressed transforms largely preserve `ov`/`FR` yet retain markedly higher `nuisLeak` than `1bit_bce`.*
3. ***Exact Radial, Shift & Asymmetric-Bias Impossibility Boundaries:*** *(a) If $f_{\text{pos}}(z) > 0$ a.e., then $\operatorname{sign}(\alpha(x) f_{\text{pos}}(z)) \equiv +1$ a.e. (`H = 0`, exact `50.0%` chance). (b) Under non-zero offset $c \neq 0$ or asymmetric additive bias $\mu_{\text{bias}} \neq 0$, $\operatorname{sign}(\alpha(x) f(z) + \mu_{\text{bias}}) = \operatorname{sign}(f(z) + \mu_{\text{bias}}/\alpha(x))$ destroys $\mathbb{R}_{>0}$-invariance, entangling $\alpha_{\text{nuis}}(x_\perp)$ and dropping `1bit_bce` below robust continuous rivals (`rank_norm`, `Huber`, `L1`). (c) Under $x \sim \mathcal{N}(0, I_{d_{\text{in}}})$, $R = \|U_0 x\|_2$ is strictly independent of $\hat{z} = U_0 x / \|U_0 x\|_2$, so any scale-normalized pure core $\operatorname{RMSNorm}(W_{\text{core}} x)$ satisfies $I(R; \operatorname{RMSNorm}(W_{\text{core}} x)) = 0$ (exact `50.0%` radial ceiling), whereas unnormalized degree-1 ReLU norms $\|h_1(x)\|_2$, impure `RMSNorm` ratios $\|U_0 x\|/\|x_\perp\|$, and unnormalized ResMLP skip streams leak $R$.*

### Theorem 2b (1-Bit Concept-Anchor Curriculum, Probit-Dithering & Wrong-Basin Boundary — Proof in App. A.4)

1. ***Effective Leap Collapse (Primitive I):*** *Anchoring Layer 1 on $r$ Leap-1 directional signs spanning $\mathcal{S}_0$ reduces effective ambient dimension $d_{\text{in}} \to r$, slashing degree-$k$ saddle-escape complexity by $(d_{\text{in}}/r)^{k-1}$ under online 1-pass SGD (`512×` at `d_in=32, r=4, k=4`) and $(d_{\text{in}}/r)^k$ under batch GD (`4096×`). Any clean Leap-1 anchor achieves this subspace reduction; 1-bit sign anchors uniquely add exact $\mathbb{R}_{>0}$-quotient immunity under heavy-tail + nuisance-modulated amplitude corruption.*
2. ***Amplitude-Corrupted Cyclic Auxiliaries (Primitive II, $\mathbb{Z}_p$):*** *Under clean noiseless $\alpha \equiv 1$, continuous trigonometric auxiliaries match or beat binarized cyclic bits (which add odd-harmonic distortion). Under multiplicative token-nuisance + heavy-tailed corruption $\alpha(a, b) > 0$, continuous MSE/Huber cyclic auxiliaries collapse to $1/p$ chance, whereas `1Bit_Cyclic_Corrupt` (with cosine LR) preserves grokking acceleration relative to matched-WD scratch, `RandomLookup_1Bit`, and `WrongOp_Mult_1Bit`—subject to the empirical caveat that stronger weight decay alone (`WD_Only`) can dominate low-data grokking (Disclosure #3).*
3. ***Probit-Dithering Latent-State Calibration (Primitive III, OU Sequences):*** *With intrinsic Gaussian innovation noise $\sigma_s > 0$, 1-bit BCE on $\operatorname{sign}(u^\top \Delta s_{T+1})$ does not saturate; its unique Bayes-optimal logit is*
   $$
   g^*(x_{1:T}) = \operatorname{logit}\!\left(\Phi\!\left(\frac{u^\top \hat{v}_T}{\sigma_{\text{eff}}}\right)\right) = \sqrt{\frac{8}{\pi}}\,\frac{u^\top \hat{v}_T}{\sigma_{\text{eff}}} + O\!\left(\left(\frac{u^\top \hat{v}_T}{\sigma_{\text{eff}}}\right)^3\right), \qquad \sigma_{\text{eff}}^2 = u^\top P_T u + \sigma_s^2,
   $$
   *a strictly increasing $C^\infty$ bijection of the unobservable Kalman-filtered state $u^\top \hat{v}_T$ (circumventing Theorem 2a(3)'s noiseless ray-invariant wall). Omitting post-trunk `final_norm` preserves this latent magnitude, unlocking unseen asymmetric excursion ($g_{\text{asym}}$) and convex rectified-drift ($g_{\text{conv}}$) readouts.*
4. ***Wrong-Basin Negative Transfer:*** *Misaligned seeds ($\omega = \operatorname{ov}(\mathcal{S}_{\text{seed}}, \mathcal{S}_0) \ll 1$, e.g., orthogonal subspaces, random lookup bits, or nuisance processes) prune energy along $\mathcal{S}_0$ below the isotropic Kaiming floor, inducing strictly negative transfer below scratch.*

---

## 3. Pillar 3 — Re-Instantiability Geometry, Capacity Crossover & Multi-Generation Dynamics

### Theorem 3a (Dual $(\kappa_2, \mathcal{A}_{\text{cone}})$ Optimality for Re-Instantiability — Proof in App. A.5)

*For any norm-matched Layer-1 core $W_1 = A U_0 \in \mathbb{R}^{d \times d_{\text{in}}}$ ($d \ge 2r, \|A\|_F^2 = 2d$), define spectral flatness $\kappa_2(A) := r / \operatorname{PR}(A) \in [1, r]$, minimum ReLU cone aperture $\mathcal{A}_{\text{cone}}(W_1) := \min_{u \in \mathbb{S}^{r-1}} \frac{1}{\|W_1\|_F^2}\sum_{i=1}^d \operatorname{ReLU}(a_i^\top u)^2 \in [0, \frac{1}{2r}]$, and dead-Jacobian measure $\mu_{\text{dead}}(W_1) := \mathbb{P}_{z \sim \mathcal{N}(0, I_r)}(\operatorname{rank}(A_{\text{act}(z)}) < r) \in [0, 1]$:*

1. ***Simultaneous Global Optimality of `ETF`:*** *Antithetic tight-frame compilation $A_{\text{ETF}} = \sqrt{d/r}[Q_f; -Q_f]$ ($Q_f^\top Q_f = I_r$) achieves exact $\kappa_2 = 1.0000$, $\mathcal{A}_{\text{cone}} = \frac{1}{2r}$, AND almost-everywhere local ReLU Jacobian isometry $A_{\text{act}(z)}^\top A_{\text{act}(z)} = \frac{d}{r} I_r \implies \mu_{\text{dead}} = 0$ identically.*
2. ***$\kappa_2 = 1$ Alone Fails & Strict Naming Disambiguation:*** *`ZeroPad_RankR` ($[U_0; 0]$, $r$ nonzero rows) has $\kappa_2 = 1.0000$ yet $\mathcal{A}_{\text{cone}} = 0$ and $\mu_{\text{dead}} = 1 - 2^{-r}$ (`0.9375` at $r=4$), creating a severe frozen ceiling and slower fine-tuning. Distinctly, `SVD_NaiveAvg_Raw` ($d$ nonzero rows) preserves positive cone coverage when $U_0$ is exact, failing instead via subspace corruption $\delta_{\text{sub}}$ under active nuisance ($\gamma > \sqrt{M}$). `HalfCone` yields $\mathcal{A}_{\text{cone}} = 0, \mu_{\text{dead}} > 0$; `HeavyTail` ($\sigma_1/\sigma_r = c \gg 1$) gives $\Omega(c^2)$ Hessian conditioning. Well-conditioned `Proj` (`Proj_Iso`) matches `ETF` on isotropic frozen transfer, while `ETF` guarantees worst-case invariant reset regardless of source pathology.*

### Theorem 3b (Within-Concept Synergy vs. Cross-Concept Three-Zone Conflict — Proof in App. A.6)

1. ***Within-Concept Synergy (Shared $\mathcal{S}_0$):*** *Jointly training $K$ tasks sharing $\mathcal{S}_0$ with independent active nuisances $\mathcal{N}_1, \dots, \mathcal{N}_K \subset \mathcal{S}_0^\perp$ reinforces gradients coherently along $\mathcal{S}_0$ while dispersing nuisance energy as $1/K^2$, yielding $\operatorname{SNR}_{\text{eff}}^{\text{synergy}}(K) = \Theta(K \cdot \operatorname{SNR}_1)$.*
2. ***Cross-Concept Three-Zone Crossover ($K$ Orthogonal $r$-Subspaces in Width $d$):*** *With linear load $\rho_{\text{lin}} = Kr/d$ and antithetic ReLU load $\rho_{\text{ReLU}} = 2Kr/d$:*
   - **Zone A ($\rho_{\text{ReLU}} \le 1$):** *Disjoint $2r$-neuron antithetic cones yield exact zero cross-concept interference and Law-1 $\kappa_2(W_1) = d/(Kr)$ flattening.*
   - **Zone B ($1 < \rho_{\text{ReLU}} \le 2$):** *Linear capacity suffices, yet ReLU cannot allocate $2r$ disjoint neurons per concept—forcing shared mixing or reduced cones and triggering a sharp drop right above $K = d/(2r)$.*
   - **Zone C ($\rho_{\text{lin}} > 1$):** *Chordal Welch packing lower bounds average pairwise interference by $\frac{r(\rho_{\text{lin}} - 1)}{K - 1}$, capping dense linear SNR at $\frac{1}{\rho_{\text{lin}} - 1}$ (`0 dB` at $\rho_{\text{lin}} = 2$) alongside Adler & Shavit's (`2409.15318`) $\Omega(\sqrt{m'\log m'})$ active-computation bound.*

### Theorem 3c (Multi-Generation Weight-Space Collapse vs. Anchored Contraction — Proof in App. A.7)

*Strictly separated from data-space Model Collapse and Hilbert-space self-distillation, iterate $W_{\text{core}}^{(g)} \xrightarrow{\mathcal{I}^M} \{\theta^{(g,m)}\}_{m=1}^M \xrightarrow{\mathcal{E}} W_{\text{core}}^{(g+1)}$ for $g = 0, \dots, G - 1$:*

1. ***Pure Self-Breeding Replacement Collapse (`init_w1 = None`):*** *Freshly initialized students trained strictly on $n_{\text{sb}}$ synthetic labels from generation $g$ undergo unbiased Grassmannian diffusion with per-step drift variance $\sigma_{\text{drift}}^2 = \Theta((d_{\text{in}} - r)/n_{\text{sb}})$ and zero restoring drift toward $\mathcal{S}_0$, yielding geometric decay $\mathbb{E}[q_g - r/d_{\text{in}}] = (\prod_{t=0}^{g-1}\beta_t)(q_0 - r/d_{\text{in}}) \to 0$.*
2. ***Gauge-Blind Anchored Drift:*** *Under independent per-child permutations $P_{g,m} \in S_d$ and active nuisance ($\gamma > 1$), `Anchored_NaiveAvg` accumulates orthogonal nuisance and `Anchored_SVD_NaiveAvg_Raw` fails when $\gamma > \sqrt{M}$.*
3. ***Constraint-Anchored Contraction (`ProjMean` + `ETF`, Fresh Data/Tasks per Gen):*** *Under Regularity Condition **(H-Cont)** ($\delta_g \le c_0 \varepsilon_g + \delta_{\text{floor}}$ with $c_0 < \Delta_{\text{emp}} - 2\delta_{\max}$), Davis–Kahan intersection enforces affine contraction $\varepsilon_g \le \rho_{\text{con}}^g \varepsilon_0 + \frac{\varepsilon_\infty}{1 - \rho_{\text{con}}}$ ($\rho_{\text{con}} < 1$) while `CompileETF` resets $\kappa_2 \equiv 1.0000, \mu_{\text{dead}} \equiv 0, \mathcal{A}_{\text{cone}} \equiv \frac{1}{2r}$ every generation—enabling both scarce-data accumulation beyond `Fresh_SingleGen_M3` and exponential self-healing from corrupted $g=0$ cores.*

---

## 4. Pillar 4 — Bidirectional Reversibility & Closure Theory ($\mathcal{I} \leftrightarrow \mathcal{E}$)

Because stochastic SGD training is neither deterministic nor order-monotone, we do not claim a strict category-theoretic adjunction on raw weights. Instead, we formalize $\mathcal{I} \leftrightarrow \mathcal{E}$ on the gauge-quotiented Grassmannian $\mathfrak{C}_r = \operatorname{Gr}(r, d_{\text{in}})$ modulo $\mathcal{G}_{\text{arch}} \times O(r)$.

### Theorem 4a (Asymptotic Left/Right Retraction & Closure Idempotence — Proof in App. A.8)

*For $M$ tasks inside $\mathcal{W}_{\text{eff}}(\mathcal{C}_0)$ satisfying Part 2 Theorem 2a's identifiability gap $\Delta_{\text{emp}} > 0$ with $\|\widehat{P}_m - P_m\|_{\text{op}} \le \epsilon_{\text{inst}} < \frac{1}{2}\Delta_{\text{emp}}$:*
1. ***Left-Inverse Unit Defect:*** $\delta_{\text{unit}} := \|\Pi_{\mathcal{E}(\mathcal{I}^M(\mathcal{C}_0))} - \Pi_{\mathcal{S}_0}\|_{\text{op}} \le \frac{\epsilon_{\text{inst}}}{\Delta_{\text{emp}} - 2\epsilon_{\text{inst}}} \to 0$.
2. ***Right-Inverse Functional Equivalence:*** *Over measurable heads $\mathcal{H}_{\text{meas}}$, for any unseen $L_f$-Lipschitz target and 1-Lipschitz loss, $\mathcal{R}^*(W_{\text{core}}^{\text{ETF}}) - \mathcal{R}^*(W_{\text{oracle}}^{\text{ETF}}) \le L_f\sqrt{2r}\,\delta_{\text{op}}$ (tightening to $2r L_f^2 \delta_{\text{op}}^2$ for MSE, and $C_{\text{iso}}\Gamma(f)\sqrt{r}\,\delta_{\text{op}}$ via Gaussian isoperimetry for discontinuous binary targets with finite boundary surface area $\Gamma(f)$).*
3. ***Asymptotic Closure Idempotence:*** *Under Theorem 3c(3), $\mathcal{T} := \mathcal{E} \circ \mathcal{I}^M$ contracts to $\Pi_{\mathcal{S}_0}$, yielding $\mathcal{T}^2 \approx \mathcal{T}$.*

### Theorem 4b (Exact Round-Trip Irreversibility Defect Decomposition — Proof in App. A.9)

*Under exact full-tensor Frobenius norm matching (`rel_err < 1e-6`), define $\Delta_{\text{rev}} := (\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$:*
$$
\delta_{\text{sub}}(\widehat{\mathcal{S}}_0, \mathcal{S}_0) := \frac{1}{\sqrt{r}}\|\Pi_{\widehat{\mathcal{S}}_0} - \Pi_{\mathcal{S}_0}\|_F \in \big[0, \sqrt{2}\big],
$$
$$
\delta_{\text{cone}}(W_{\text{core}}) := \begin{cases} \mu_{\text{dead}}(W_{\text{core}}) + \dfrac{\kappa_2(W_{\text{core}}|_{\widehat{\mathcal{S}}_0}) - 1}{r}, & \|W_{\text{core}}|_{\widehat{\mathcal{S}}_0}\|_F > 0 \;\land\; \hat{r} > 0, \\[6pt] 2 - \dfrac{1}{r}, & W_{\text{core}}|_{\widehat{\mathcal{S}}_0} = 0 \;\lor\; \hat{r} = 0, \end{cases} \qquad \delta_{\text{cone}} \in \left[0, 2 - \frac{1}{r}\right],
$$
*with the functional gap decomposing identically into (I) subspace-loss risk ($\le C_{\text{sub}}\delta_{\text{sub}}$), (II) cone/spectral distortion risk (governed by $\delta_{\text{cone}}$, **100% repairable post-hoc by `ETF`**), and (III) non-invertible optimization/multiplicity hysteresis $\delta_{\text{basin}}$ (e.g., $\mathbb{Z}_p$ sparse DFT frequency choice, ReLU kink misalignment, high-rank Depth-2 compression, finite-sample head error).*

### Grand Unification Ledger (Parts 1, 2, and 3)

| Trilogy Part | Primary Object | Role in $\Delta_{\text{rev}} = (\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$ |
| :--- | :--- | :--- |
| **Part 1 (`small_matrix_rmt` v0.1.1)** | Gauge group $\mathcal{G}_{\text{arch}}$ & Law-1 flattening ($\kappa_2 \downarrow 1$) | Quotients out reversible symmetry so benign permutations/rotations are not mistaken for irreversibility. |
| **Part 2 (`concept_extraction` v0.1.0)** | Reverse operator $\mathcal{E}$ (`ProjMean`, `SpecGram`, `ETF`, `PR-CondRepCore`, `Grassmann-ETF`) | Drives $\delta_{\text{sub}} \to 0$ and $\delta_{\text{cone}} \to 0$ post-hoc with zero real data, plus Welch packing. |
| **Part 3 (`concept_instantiation` v0.1.0)** | Forward operator $\mathcal{I}$, $\mathcal{W}_{\text{eff}}$, 1-bit seeds, multi-gen loop & $\Delta_{\text{rev}}$ | Certifies $\mathcal{I} \in \mathcal{W}_{\text{eff}}$, cuts $\delta_{\text{sub}}/\delta_{\text{basin}}$ under corruption & Leap barriers, proves anchored contraction, and closes $\mathcal{I} \leftrightarrow \mathcal{E}$. |

---

## 5. Verified Related Work & Open-Source Frontier Positioning

Every citation, venue, arXiv ID, and repository URL below traces strictly to our verified Stage 1 literature survey (57 live-verified URLs, 51 arXiv IDs) and Part 2 [`PAPER.md`](../posthoc-concept-extraction/PAPER.md).

- **Pillar 1 — Lazy/NTK, Leap Complexity, Grokking & Simplicity Bias:** Jacot et al. (NeurIPS 2018, [`1806.07572`](https://arxiv.org/abs/1806.07572)), Chizat, Oyallon & Bach (NeurIPS 2019, [`1812.07956`](https://arxiv.org/abs/1812.07956)), and Yang & Hu $\mu\text{P}$ (ICML 2021, [`2011.14522`](https://arxiv.org/abs/2011.14522)) established lazy-vs-rich scaling. Abbe, Boix-Adserà & Misiakiewicz (COLT 2022 [`2202.08658`](https://arxiv.org/abs/2202.08658); COLT 2023 [`2302.11055`](https://arxiv.org/abs/2302.11055)) and Yang, Zhao & Zhu (`ϵ`-rank, [`2412.05144`](https://arxiv.org/abs/2412.05144)) established MSP/Leap/staircase barriers. Power et al. ([`2201.02177`](https://arxiv.org/abs/2201.02177)), Liu, Michaud & Tegmark ([`2210.01117`](https://arxiv.org/abs/2210.01117)), Gromov ([`2301.02679`](https://arxiv.org/abs/2301.02679)), Lyu et al. (ICLR 2024, [`2311.18817`](https://arxiv.org/abs/2311.18817)), and Tian $\mathbf{Li}_2$ ([`2509.21519`](https://arxiv.org/abs/2509.21519)) mapped grokking phase diagrams, complemented by [`Sea-Snell/grokking`](https://github.com/Sea-Snell/grokking), [`catmcgee/learn-mechanistic-interpretability`](https://github.com/catmcgee/learn-mechanistic-interpretability), and [`elicit/machine-learning-list`](https://github.com/elicit/machine-learning-list). Shah et al. (NeurIPS 2020, [`2006.07710`](https://arxiv.org/abs/2006.07710)), Hermann & Lampinen (NeurIPS 2020, [`2006.12433`](https://arxiv.org/abs/2006.12433); follow-up [`2405.05847`](https://arxiv.org/abs/2405.05847)), Pezeshki et al. (NeurIPS 2021, [`2011.09468`](https://arxiv.org/abs/2011.09468)), and Ash & Adams (NeurIPS 2020, [`1910.08475`](https://arxiv.org/abs/1910.08475)) established simplicity bias, gradient starvation, and warm-start penalties. *Our delta:* uniting all four boundaries into one extraction-gated window $\mathcal{W}_{\text{eff}}$ with exact RKHS parameter-norm bifurcation and optimizer-aware WD collapse.
- **Pillar 2 — 1-Bit Compressed Sensing, Heavy-Tail Robustness & Curricula:** Plan & Vershynin ([`1109.4299`](https://arxiv.org/abs/1109.4299), [`1202.1212`](https://arxiv.org/abs/1202.1212), [`1502.04071`](https://arxiv.org/abs/1502.04071)) proved convex single-index direction recovery from 1-bit measurements (open repos: [`theophilec/1-bit-cs-with-lp-reproduction`](https://github.com/theophilec/1-bit-cs-with-lp-reproduction), [`shuai-huang/1Bit-CS`](https://github.com/shuai-huang/1Bit-CS)). Sun, Zhou & Fan (*JASA* 2020, [`1706.06991`](https://arxiv.org/abs/1706.06991)) established Adaptive Huber bounds; Hodgkinson & Mahoney (ICML 2021, [`2006.06293`](https://arxiv.org/abs/2006.06293)) characterized *optimizer* multiplicative noise. Curricula and transfer include Bengio et al. (ICML 2009), Abbe, Cornacchia & Lotfi (NeurIPS 2023, [`2306.16921`](https://arxiv.org/abs/2306.16921)), Panigrahi et al. (ICLR 2025 Oral, [`2410.05464`](https://arxiv.org/abs/2410.05464)), Xu et al. *GrokTransfer* (ICLR 2025, [`2504.13292`](https://arxiv.org/abs/2504.13292)), and Koh et al. CBMs (ICML 2020, [`2007.04612`](https://arxiv.org/abs/2007.04612)); weight compression includes [`mgiachetti/little-bit`](https://github.com/mgiachetti/little-bit) and [`microsoft/bitnet-b1.58-2B-4T`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T). *Our delta:* 1-bit *concept-seed supervision* simultaneously delivering exact $\mathbb{R}_{>0}$-quotient nuisance suppression (`4.61×–7.57×` MLP / `3.64×–4.73×` ResMLP vs. `rank_norm`/`log_sign`; `5.99×–8.06×` / `3.36×–7.85×` vs. linear-amplitude losses), radial/shift impossibility laws, Leap-4 corruption immunity, and Probit-Dithered Kalman state calibration.
- **Pillar 3 — Neural Collapse, Spectral Merging, Superposition & Model Collapse:** Papyan, Han & Donoho (*PNAS* 2020, [`2008.08186`](https://arxiv.org/abs/2008.08186)) and Galanti, György & Hutter (ICLR 2022, [`2112.15121`](https://arxiv.org/abs/2112.15121)) characterized ETF transfer; `Iso-C` ([`2502.04959`](https://arxiv.org/abs/2502.04959)), `SVC` ([`2602.05536`](https://arxiv.org/abs/2602.05536)), and `TSV-M` ([`2412.00081`](https://arxiv.org/abs/2412.00081)) target one-shot shared-base merging. Adler & Shavit ([`2409.15318`](https://arxiv.org/abs/2409.15318)), Hänni et al. ([`2408.05451`](https://arxiv.org/abs/2408.05451)), Liu, Liu & Gore ([`2505.10465`](https://arxiv.org/abs/2505.10465)), and `TALL-masks` ([`2405.07813`](https://arxiv.org/abs/2405.07813)) analyze superposed computation. Autophagous *data-space* collapse and *Hilbert-space* self-distillation cover Furlanello et al. BANs (ICML 2018, [`1805.04770`](https://arxiv.org/abs/1805.04770)), Mobahi, Farajtabar & Bartlett (NeurIPS 2020, [`2002.05715`](https://arxiv.org/abs/2002.05715)), Shumailov et al. (*Nature* 2024, [`2305.17493`](https://arxiv.org/abs/2305.17493)), Alemohammad et al. MAD (ICLR 2024, [`2307.01850`](https://arxiv.org/abs/2307.01850)), Dohmatob et al. ([`2402.07043`](https://arxiv.org/abs/2402.07043), [`2402.07712`](https://arxiv.org/abs/2402.07712)), and Gerstgrasser et al. ([`2404.01413`](https://arxiv.org/abs/2404.01413)). *Our delta:* dual $(\kappa_2, \mu_{\text{dead}})$ re-instantiability laws, tiny-matrix `ρ_ReLU=1 → ρ_lin=2` crossover, and *weight-space* anchored contraction vs. fresh-student self-breeding.
- **Pillar 4 — Bidirectional Semantics & One-Way Circuit Extractors:** Cruttwell et al. ([`2103.01931`](https://arxiv.org/abs/2103.01931)) formalized gradient lenses; `ACE` ([`joshseth/cores`](https://github.com/joshseth/cores), [`2602.22600`](https://arxiv.org/abs/2602.22600)), `unisub` ([`toshi2k2/unisub`](https://github.com/toshi2k2/unisub), [`2512.05117`](https://arxiv.org/abs/2512.05117)), `APD`/`SPD` ([`goodfire-ai/spd`](https://github.com/goodfire-ai/spd), [`2506.20790`](https://arxiv.org/abs/2506.20790)), `Bilinear MLPs` ([`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition), [`2410.08417`](https://arxiv.org/abs/2410.08417)), Gao et al. weight-sparse transformers ([`2511.13653`](https://arxiv.org/abs/2511.13653)), Yan et al. `SWD` ([`2608.03913`](https://arxiv.org/abs/2608.03913)), [`pykan`](https://github.com/KindXiaoming/pykan), and [`LieSD`](https://github.com/hulx2002/LieSD) are one-way (`E`-side) or custom-architecture approaches, with [`mais-lean`](https://github.com/seinari-ai/mais-lean) offering a natural Lean 4 formalization target. *Our delta:* closed-loop $\mathcal{I} \leftrightarrow \mathcal{E}$ retraction defects on standard dense architectures.

---

## 6. Stage 2 Empirical Verification (`N = 10` Seeds/Cell, Strict Two-Sided `p₂`)

All Stage 2 runs executed sequentially on an NVIDIA GeForce RTX 4080 (`9,591.73s` total wall-clock, `float64` metrics/stats, `0` NaN/Inf across all 7 JSONs, `max_norm_rel_err = 8.37e-09 << 1e-6`, `JB_tr ≤ 0.5230`, `JB_va ≤ 0.5335`, `small_matrix_rmt_loaded = False`). Full SHA-256 hash provenance and Stage 1 exploratory probe tables (`Probes A–G`, resolving `2 [FATAL]`, `5 [MAJOR]`, `3 [MINOR]`) are archived in [`AUDIT_LOG.md`](AUDIT_LOG.md).

**Overall Pre-Registered Stage 2 Ledger:** **`0 KILL TRIGGERS | 6/6 HONEST PARTIAL (STRONG CORE CORROBORATION)`**.

### 6.1 `P1` — Effective Instantiation Window & Anti-Shortcut Gate (`PARTIAL`, `6/7`, No Kill)

![Pillar 1: Three-regime instantiation window, Lazy-NTK d=256, Anti-Shortcut Gate, and Z_17 bifurcation](figures/fig1_pillar1_window.png)

| Arm (`N=10` seeds, `d=32` unless noted) | `tr_acc` | `va_acc` | `ov_U0` | `sigE` | `‖W₁‖_F` | `FR_Bnew` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Window_wd1e-2` (`5L ReLU MLP`) | `1.0000` | `0.9330` | **`0.9842`** | `0.6649` | `4.8908` | **`0.8547`** |
| `Window_wd5e-2` (`5L ReLU MLP`) | `1.0000` | `0.9342` | `0.9830` | `0.6647` | `4.3167` | `0.8548` |
| `Shortcut_99.5` (matched `AdamW wd=2e-2`) | `0.9996` | `0.5598` | `0.4547` | `0.2733` | `4.5271` | `0.6817` |
| `OverWD_AdamW_wd15` (`5L ReLU MLP`) | `0.4992` | `0.4975` | `0.0000` | `0.0000` | **`5.550e-26`** | `0.5000` |
| `OverWD_CoupledL2_0.25` (homogeneous MLP) | `0.4992` | `0.4975` | `0.0000` | `0.1278` | **`3.883e-11`** | `0.5000` |
| `Leap4_Stall` (`5L ReLU MLP`) | `0.9653` | `0.5012` | `0.1393` | `0.1264` | `6.4434` | `0.5643` |
| `ResMLP_Window_wd1e-2` (`Pre-RMSNorm`) | `0.9989` | `0.9457` | **`0.9918`** | `0.6308` | `4.3435` | `0.8267` |
| `ResMLP_Shortcut_99.5` | `0.9996` | `0.5753` | `0.6586` | `0.2990` | `3.9338` | `0.7249` |
| `ResMLP_OverWD_AdamW_wd15` *(Thm 1a scope!)* | `0.8145` | **`0.8012`** | **`0.8704`** | `0.7622` | `0.1818` | `0.7989` |
| `Lazy_SGD_d256_a50` (`2L d=256`, `rel_dw1=0.059`) | `0.9265` | `0.8047` | **`0.1716`** | `0.1348` | `9.2256` | `0.6730` |
| `Rich_d256_Window` (`2L d=256`, `rel_dw1=1.955`) | `1.0000` | `0.9444` | **`0.9964`** | `0.6951` | `21.2224` | **`0.8930`** |

- **Two-Checkpoint Anti-Shortcut Gate (`1b`):** `Window_wd1e-2` (`spec_r_hat=4.10, spec_top_z=5.6022, extracted_ov_U0=0.9917, extracted_FR_Bnew=0.9269`) vs. all 4 non-window regimes (`spec_r_hat=0.00, extracted_FR=0.5000`): **signed `AUROC = 1.0000` (`p₂ = 4.65e-08` on `gate_score`; `p₂ = 1.19e-06` on `spec_top_z`)**.
- **$\mathbb{Z}_{17}$ Bifurcation (`1c`):** `f=0.45 → 0.75` at `wd=1.0` jumps `0.3667 → 0.9306` (`+0.5639, p₂ = 0.00195`), and `f=0.80, wd=0` inflates embedding norm `56.11×` (`24.0354` vs `0.4284, p₂ = 0.00195`).
- **Exact Miss:** `Shortcut_99.5` cleared non-kill `+0.40 ov` (`Win - SC = +0.5295 ov, +17.30% FR, p₂ = 0.00195`) while missing strict `ov ≤ 0.25` and `+20% FR`.

### 6.2 `P2` — 1-Bit Scale-Quotient Denoiser & Impossibility Boundaries (`PARTIAL`, `3/5`, No Kill)

![Pillar 2a: 1-bit scale-quotient denoiser vs linear-amplitude and compressed continuous losses plus impossibility walls](figures/fig2_pillar2_onebit_quotient.png)

| Loss Arm (`5L ReLU MLP`, `N=10`) | `R0_Clean` `ov / nuisLk / FR` | `R1_Heavy` `ov / nuisLk / FR` | `R2_NuisMod` `ov / nuisLk / FR` | `R2H_Heavy` `ov / nuisLk / FR` | `Shift_c1.5` `ov / FR` | `AsymBias_0.5` `ov / FR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1bit_bce`** | `0.9839 / 0.0218 / 0.8544` | **`0.9839 / 0.0218 / 0.8544`** | **`0.9839 / 0.0218 / 0.8544`** | **`0.9839 / 0.0218 / 0.8544`** | `0.6961 / 0.7495` | `0.7318 / 0.7960` |
| `mse` | `0.9784 / 0.0300 / 0.8527` | `0.5618 / 0.0486 / 0.7201` | `0.6672 / 0.1446 / 0.7692` | `0.4377 / 0.1306 / 0.6754` | `0.6361 / 0.7553` | `0.6488 / 0.7614` |
| `huber_fixed` | `0.9812 / 0.0273 / 0.8525` | `0.9360 / 0.0380 / 0.8158` | `0.7294 / 0.1623 / 0.8057` | `0.6961 / 0.1369 / 0.7896` | `0.7105 / 0.7801` | `0.7165 / 0.7895` |
| `huber_adapt_mad` *(train-only)* | `0.9809 / 0.0280 / 0.8528` | `0.9163 / 0.0379 / 0.8033` | `0.7264 / 0.1617 / 0.8108` | `0.6942 / 0.1385 / 0.7880` | `0.7067 / 0.7805` | `0.7132 / 0.7865` |
| `l1` | `0.9876 / 0.0266 / 0.8599` | `0.9487 / 0.0357 / 0.8263` | `0.7300 / 0.1610 / 0.8175` | `0.7239 / 0.1308 / 0.7993` | `0.7096 / 0.7695` | `0.7221 / 0.7947` |
| `trimmed_mse` | `0.9864 / 0.0242 / 0.8582` | `0.9226 / 0.0389 / 0.8034` | `0.7302 / 0.1758 / 0.8165` | `0.7058 / 0.1430 / 0.7808` | `0.7200 / 0.7890` | `0.7279 / 0.8031` |
| `rank_norm` *(train-only)* | `0.9928 / 0.0167 / 0.8774` | `0.9563 / 0.0327 / 0.8299` | `0.8236 / 0.1651 / 0.8704` | `0.9438 / 0.1131 / 0.8412` | **`0.8236 / 0.8704`** | **`0.8236 / 0.8704`** |
| `log_sign` | `0.9961 / 0.0153 / 0.8823` | `0.9840 / 0.0257 / 0.8460` | `0.8783 / 0.1520 / 0.8675` | `0.9728 / 0.1006 / 0.8470` | `0.7185 / 0.7611` | `0.7393 / 0.8121` |
| `tanh_5` | `0.9905 / 0.0266 / 0.8400` | `0.9872 / 0.0284 / 0.8360` | `0.9833 / 0.0541 / 0.8321` | `0.9829 / 0.0306 / 0.8261` | `0.6736 / 0.7246` | `0.7711 / 0.7767` |

- **Replicated on `Pre-RMSNorm ResMLP`:** Zero linear-amplitude kills on `R2/R2H` (`1bit_bce`: `ov=0.9912, nuisLk=0.0265`); `nuisLeak` ratios vs `rank_norm` `4.73× / 3.71×`, vs `log_sign` `4.40× / 3.64×`, vs `l1` `7.85× / 4.41×`, vs `huber_fixed` `7.27× / 4.52×` (all `p₂ = 0.00195`).
- **Radial Impossibility & Exact Misses:** `sign_pos_rad = 0.5037`, `pure_core_rmsnorm = 0.5043` vs `pure_core_unnorm = 0.9578` (`p₂ = 0.00195`), `impure_trained_rmsnorm = 0.7517`, `resmlp_skip = 0.8333`, `single_halfspace_k1 = 0.6335`, `huber_centered_rad = 0.8271` (`+0.3227` vs RMSNorm, `p₂ = 0.00195`; shy of `≥ 0.88`). Under `Shift_c1.5`, `1bit - rank_norm = -0.1274 ov` (MLP) / `-0.1814` (ResMLP, `p₂ = 0.00195`); under `AsymBias_0.5`, `-0.0918 ov` (MLP, `p₂ = 0.00391`, `0.0082` shy of `-0.10`; ResMLP `-0.0589, p₂ = 0.0840`).

### 6.3 `P3` — 1-Bit Concept-Anchor Curriculum Across Primitives I–III (`PARTIAL`, `2/3`, No Kill)

![Pillar 2b: Leap-4 anchoring, corrupted Z_23 grokking, and causal OU latent-state probing](figures/fig3_pillar2b_curriculum.png)

- **`(3a)` Primitive I Leap-4 (`sign(z1 z2 z3 z4)`):** `1Bit_Aligned` (`va=0.8504, ov_warm=0.9968, ov_U0=0.9953, st75=355.0`) and `1Bit_Aligned_Cotrain` (`0.8569 / 0.9978 / 0.9973 / 327.5`) beat `Scratch` (`0.4988 / 0.1279`), `Corrupt_MSE_Seed` (`0.5534 / 0.4587`), `Corrupt_Huber_Seed` (`0.7878 / 0.7117`), and `WrongBasin` (`0.4970 / 4.54e-4`) (all `p₂ = 0.00195`). **Disclosure #2:** `1Bit_Aligned` used `d_aux=4` Leap-1 halfspaces vs `d_aux=1` Leap-2 `y` for MSE/Huber, and `Clean_MSE_Seed` converged faster on clean data (`235.0` vs `355.0`, `p₂ = 0.0156`).
- **`(3b)` Primitive II $\mathbb{Z}_{23}$ `f=0.45` (cosine LR, train-only aux):** `1Bit_Cyclic_Corrupt = 0.4368` (`va_best=0.4581`) beats `Scratch_wd1.0 (0.2646)`, `Continuous_SinCos_Corrupt_MSE (0.0447)`, `Continuous_SinCos_Corrupt_Huber (0.0430)`, `RandomLookup_1Bit (0.0698)`, and `WrongOp_Mult_1Bit (0.1749)` on `10/10` seeds (`p₂ = 0.00195`), matching `Continuous_SinCos_Clean (0.3663, p₂ = 0.2500)`. **Disclosure #3:** `WD_Only (wd=2.0) = 0.7189` outperformed `1Bit_Cyclic_Corrupt (wd=1.0) = 0.4368` (`p₂ = 0.00391`).
- **`(3c)` Primitive III OU Sequence (`2L Causal Transformer`, `n_few=150`, `final_norm=None`):**

| Arm (`N=10` seeds) | `ov_U0` | `vT0_R2` | `vT1_R2` | `asym0` | `conv0_R2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Oracle_Kalman` *(ceiling)* | `1.0000` | `+0.7560` | `-0.0046` | `0.7864` | `+0.3686` |
| `Linear_RawX` | `0.0000` | `+0.4755` | `+0.4719` | `0.6494` | `-0.0937` |
| `Scratch` | `0.0683` | `+0.4399` | `+0.4652` | `0.6829` | `+0.1021` |
| **`1Bit_Axis0`** | **`0.4615`** | **`+0.5622`** (`74.4%` Oracle) | `+0.2900` | **`0.7239`** | **`+0.2847`** |
| **`1Bit_BothAxes`** | **`0.7328`** | `+0.5018` | `+0.5163` | `0.7156` | `+0.2427` |
| `MSE_Clean` / `MSE_Corrupt` *(clip 100)* | `0.3934 / 0.2676` | `+0.5260 / +0.5310` | `+0.3473 / +0.3063` | `0.7009 / 0.7119` | `+0.1066 / +0.1071` |
| `Huber_Corrupt` | `0.3071` | `+0.5078` | `+0.2838` | `0.6964` | `+0.1583` |
| `WrongAxis1_1Bit` / `Nuisance_1Bit` | `0.4700 / 0.0456` | `+0.2779 / +0.2265` | `+0.5766 / +0.2485` | `0.6461 / 0.6231` | `+0.0873 / +0.0706` |

- `1Bit_Axis0` crushes `Huber_Corrupt` on `conv0_R2` (`+0.1265, p₂ = 0.00195`) and `ov_U0` (`1.5030×, p₂ = 0.00195`, shy of `2.0×`); axis selectivity `vT0 - vT1 = +0.2723 (p₂ = 0.00195)`; negative transfer `Nuisance_1Bit - Scratch = -0.2134 vT0 (p₂ = 0.00195)`. **Disclosure #4:** `clip_grad_norm_(100.0)` on `MSE_Corrupt` narrowed `vT0` gap to `+0.0312 (p₂ = 0.0645)` while `conv0` remained `+0.1776 (p₂ = 0.00195)`.

### 6.4 `P4` — Re-Instantiability Geometry & Tiny-Matrix Capacity Crossover (`PARTIAL`, `2/5`, No Kill)

![Pillar 3a/3b: Norm-matched re-instantiability geometries and d=16/32 synergy-vs-conflict crossover](figures/fig4_pillar3_geometry_capacity.png)

- **`(4a)` Geometry (`max_norm_rel_err = 5.49e-09`, `source_va ≥ 0.9405`):** `ETF` (`k2=1.0000, aper=0.1250, mu_dead=0.0000, FR=0.9791, FT=0.9534, st75=12.0, sgd75=151.0`) beats `ZeroPad_RankR` (`FR=0.8190, FT=0.7346, st75=159.6, 13.30×`), `HalfCone` (`0.8651, 0.8943, 56.0, 4.67×`), `HeavyTail` (`k2=3.0461, 0.9461, 0.9488, 23.5, 1.96×`), and `Scratch` (`0.6351, 0.9111, 73.0, 6.08×`, all `p₂ = 0.00195`). Honest parity holds with `Proj_Iso` (`0.9800, p₂ = 0.4219`; SGD75 `ETF` `1.76×` faster, `p₂ = 0.0039`) and `SVD_NaiveAvg_Raw` on exact `U_0` (`0.9775, p₂ = 0.2148`). Misses: `ETF - HeavyTail = +3.30% FR` (shy of `+4%`), `ETF vs Proj_Aniso` AdamW `st75` `12.0 vs 15.0 (p₂ = 0.1562)`. See Disclosure #1 (`X_tr` readout split in `4a`).
- **`(4b)` Synergy vs. Conflict:** Within-concept `ov_U0` rises monotonically (`d=16`: `0.4967 → 0.6247, p₂ = 0.0039`; `d=32`: `0.4966 → 0.7192, p₂ = 0.0020`; `d=16 FR K4-K1 = +0.0336, p₂ = 0.1309`). Cross-concept **`d=16`**: flat `K1=0.9517, K2=0.9497 (p₂ = 0.4316)` → sharp `K3` (`ρ_ReLU=1.5`) drop `min=0.7485 (-19.79%, p₂ = 0.00195)` → Welch `K8` (`ρ_lin=2.0`) collapse **`min=0.4987`**. **`d=32`**: flat `K1–K4 (0.9496–0.9422)` → sharp `K6` drop `min=0.6321 (-30.03%, p₂ = 0.00195)`.

### 6.5 `P5` — `G = 6` Multi-Generation Closed Loop (`PARTIAL`, `2/3`, No Kill)

![Pillar 3c: G=6 multi-generation trajectories across Standard, ScarceData, and Corrupted-g0 Self-Healing](figures/fig5_pillar3c_multigen.png)

| Arm (`G=6, M=3`, fresh data/tasks/gen) | `Standard_n4000` (`g0 → g6 ov / FR / κ₂`) | `ScarceData_n600` (`g0 → g6 ov / FR / κ₂`) | `Corrupted_g0_SelfHeal` (`g0 → g3 → g6 ov / FR`) |
| :--- | :---: | :---: | :---: |
| `PureSelfBreed` *(`init_w1 = None`)* | `0.995/0.944 → 0.961/0.829 (1.017)` | `0.995/0.935 →` **`0.137/0.562`** `(1.163)` | `0.448/0.544 → 0.978/0.854 → 0.956/0.830` *(D5!)* |
| `Fresh_SingleGen_M3` | `0.995/0.944 → 0.988/0.919 (1.000)` | `0.995/0.935 →` **`0.404/0.549`** `(1.455)` | `0.448/0.544 → 0.988/0.914 → 0.988/0.919` |
| `Anchored_NaiveAvg` | `0.995/0.944 → 0.592/0.759 (1.119)` | `0.995/0.935 → 0.396/0.656 (1.124)` | `0.448/0.544 → 0.606/0.755 → 0.619/0.758` |
| `Anchored_SVD_NaiveAvg_Raw` | `0.995/0.944 → 0.686/0.658 (1.255)` | `0.995/0.935 → 0.647/0.637 (1.285)` | `0.448/0.544 → 0.716/0.683 → 0.649/0.646` |
| `Anchored_ProjMean_Proj` | `0.995/0.944 → 0.992/0.930 (1.023)` | `0.995/0.935 → 0.829/0.727 (1.072)` | `0.448/0.544 → 0.992/0.924 → 0.992/0.927` |
| **`Anchored_ProjMean_ETF`** | `0.995/0.944 →` **`0.992/0.927 (1.000)`** | `0.995/0.935 →` **`0.840/0.739 (1.008)`** | `0.448/0.544 →` **`0.992/0.927 → 0.992/0.929`** |

- **`(5b)` ScarceData accumulation:** `ETF` beats `Fresh_SingleGen_M3` by **`+0.4356 ov` and `+18.97% FR` (`p₂ = 0.00195`)**.
- **`(5c)` Self-healing:** `ETF` contracts `g0=0.4477/0.5440 → g3=0.9920/0.9267` (`p₂ = 0.00195`).
- **`(5a)` Standard:** `ETF` beats `NaiveAvg (+16.88%)`, `SVD_Raw (+26.96%)`, and `PureSelfBreed (+9.85%)` (`p₂ = 0.00195`), matching `ProjMean_Proj` (`0.9273` vs `0.9300, p₂ = 0.6758`). Miss: `Fresh_SingleGen_M3` saturated at `n=4000` (`ETF - Fresh = +0.87% FR, p₂ = 0.0195`, shy of `+8%`), and `PureSelfBreed (n_sb=4000)` decayed `-11.51% FR` (`ov=0.9608`, Disclosure #5).

### 6.6 `P6` — Reversibility Closure & Decoupled Defect Decomposition (`PARTIAL`, `1/3`, No Kill)

![Pillar 4: End-to-end defect regimes, decoupled Spearman decompositions, and Z_17 unpaired honest null](figures/fig6_pillar4_reversibility.png)

- **`(6a)` End-to-end regimes (`max_norm_rel_err = 8.37e-09`):** `Oracle_ETF (0.0000, 0.0000, 0.0000, FR=0.9805)` → **`Window_ProjMean_ETF (0.1633, 0.0000, 0.0435, FR=0.9370)`** → `Window_ProjMean_Proj (0.1633, 0.0054, 0.0451, FR=0.9354)` → `Window_SVD_NaiveAvg_Raw (1.0267, 0.0061, 0.3550, FR=0.6254)` → `Outside_Lazy_ETF (1.3092, 0.0000, 0.4530, FR=0.5274)` → `Outside_WDCollapse_ETF` (`δ_func=0.4804, FR=0.5000`; pre-fix `(1.0000, 1.0000)` → Bugfix #2 `(1.4142, 1.7500)`). `WinETF` beats `SVD_Raw`, `Lazy`, and `WD` (`p₂ = 0.00195`), narrowly above strict `0.15/0.03` bars (and well below kill `0.08`).
- **`(6b)` Decoupled 10,000-draw seed-stratified permutation tests (ALL PASS):**
  - Fixed `δ_cone = 0` (`deg0 → deg90`): **`Spearman ρ = +0.9654`, `mean_within = +0.9829`, `p₂ = 9.999e-05`**.
  - Fixed `δ_sub = 0` (`ETF → ZeroPad_RankR`): **`Spearman ρ = +0.8047`, `mean_within = +0.8516`, `p₂ = 9.999e-05`**.
  - Composite `c = 0.25`: `6a` **`+0.9338` pre-fix / `+0.9848` post-Bugfix #2** (`within = +0.9342, p₂ = 9.999e-05`); union **`+0.9648` (`within = +0.9740, p₂ = 9.999e-05`)**.
- **`(6c)` Honest null result (Disclosure #6):** Unpaired same-task $\mathbb{Z}_{17}$ pairs (`G9≥0.85`: `6/10` vs `8/10`) yielded `z_ov = +0.4102` vs `z_dj = +0.0400`, exact signed **`AUROC = 0.3333 (p₂ = 0.4286)`** (sparse DFT frequency multiplicity, unflipped).

---

## 7. Mandatory Disclosures, `v0.1.0` Bugfixes, Limitations & Future Directions

### 7.1 Six Mandatory Methodological Disclosures & Two `v0.1.0` Bugfixes

1. **Disclosure #1 (`G2` Split Scope in `P4(4a)` & `P6(6a)`):** Frozen `B_new` readouts in `P4(4a)` (`Proj_Iso`) and `P6(6a)` (`Window_*`) were fitted on `X_tr (n=4000)` rather than `X_few (n=500)`, with `X_va` strictly disjoint and `JB ≤ 0.5335`. (`P1`, `P2`, `P3`, `P4(4b)`, and `P5` enforced strict 3-way `X_tr/X_few/X_va`.)
2. **Disclosure #2 (`P3(3a)` Anchor Dimensionality Asymmetry):** `1Bit_Aligned` pretrained on 4D Leap-1 halfspaces (`d_aux=4`) whereas `Clean/Corrupt_MSE/Huber` pretrained on 1D Leap-2 `y` (`d_aux=1`); `Clean_MSE` converged faster on clean data (`235.0` vs `355.0` steps, `p₂ = 0.0156`), and `Corrupt_Huber` recovered to `ov_U0 = 0.9731` after Leap-4 fine-tuning.
3. **Disclosure #3 (`P3(3b)` Weight-Decay Dominance):** At `f=0.45` on $\mathbb{Z}_{23}$, `WD_Only (wd=2.0) = 0.7189` outperformed `1Bit_Cyclic_Corrupt (wd=1.0) = 0.4368` (`p₂ = 0.00391`). At matched `wd=1.0`, `1Bit_Cyclic_Corrupt` beat all five controls on `10/10` seeds (`p₂ = 0.00195`).
4. **Disclosure #4 (`P3(3c)` Grad Clipping & `Huber_Corrupt` Scope):** `MSE_Corrupt` used `clip_grad_norm_(100.0)` (`vT0 +0.0312, p₂ = 0.0645; conv0 +0.1776, p₂ = 0.00195`); `Axis0 / Huber_Corrupt` `ov` ratio was `1.5030×` (`p₂ = 0.00195`, shy of `2.0×`) alongside `conv0 +0.2847 vs +0.1583`.
5. **Disclosure #5 (`P5` `n_sb=4000` Drift Scaling & `5c` Teacher Start):** `Standard PureSelfBreed` used `n_sb=4000` (`-11.51% FR`) vs `ScarceData n_sb=600` (`0.137/0.562`), illustrating $\sigma_{\text{drift}}^2 = \Theta((d-r)/n_{\text{sb}})$; in `5c`, `PureSelfBreed g=0` used ground-truth `b_src_tr`, so `5c` evaluates `Anchored_ProjMean_ETF` self-healing only.
6. **Disclosure #6 (`P6(6c)` Unpaired $\mathbb{Z}_{17}$ Null):** Arbitrary unpaired $\mathbb{Z}_{17}$ seeds yield `AUROC = 0.3333 (p₂ = 0.4286)` because independently trained seeds pick disjoint sparse DFT frequency subsets (`ov_pairs_z_gram` from `-2.9838` to `+8.9357`).
7. **Two `v0.1.0` Package Bugfixes:** (a) `make_disjoint_splits(n_few=0)` empty-split guard (test #17); (b) `compute_round_trip_defect` exact Theorem 4b boundary `(√2, 2 - 1/r)` on 0-row `U_hat` / zero core (test #18; immutable Stage 2 JSONs reflect pre-fix `sp_comp_6a = +0.9338`, conservatively below post-fix **`+0.9848`**).

### 7.2 Honest Limitations & Future Directions

- **Small-Matrix & Synthetic Scope:** All empirical validation operates on pure-math small-matrix primitives (`d ∈ {16, 32, 64, 256}`, `2L–5L` MLPs/ResMLPs/Transformers); generalizing $\mathcal{W}_{\text{eff}}$ and multi-generation contraction to billion-parameter pretrained backbones and non-Gaussian input spectra remains open.
- **Unresolved Algorithmic Multiplicity (`P6(6c)`):** Grouping $\mathbb{Z}_p$ checkpoints by dominant DFT frequency signature before applying `zero_diag_off_gram_overlap` is an immediate follow-up to separate algorithmic multiplicity from concept non-reversibility.
- **Exact Formalization:** Theorems 1a–1b, 2a–2b, 3a–3c, and 4a–4b (especially the RKHS Schur increment, dual $(\kappa_2, \mathcal{A}_{\text{cone}})$ optimality, and zero-row $\delta_{\text{cone}}$ continuity) are strong candidates for Lean 4 mechanization (e.g., following `mais-lean`).
- **Regularity Condition `(H-Cont)`:** Proving Condition `(H-Cont)` from first-principles gradient flow dynamics rather than verifying it empirically remains an open theoretical target.

---

## Appendix A. Complete Self-Contained Mathematical Proofs (A.1–A.11)

### A.1 Proof of Theorem 1a (Three-Regime Instantiation Phase Diagram & Optimizer-Aware Window Bounds)

**(1) Regime I — Lazy NTK Lock-In and Gradient Starvation:**
- *(I-a) Lazy Scaling Bound:* Under $f_\alpha(\theta; x) = \alpha_{\text{lazy}}(f(\theta; x) - f(\theta_0; x))$ trained by gradient flow $\dot{\theta} = -\alpha_{\text{lazy}}^{-2}\nabla_\theta\mathcal{L}(f_\alpha(\theta))$ (SGD $\eta = \eta_0/\alpha_{\text{lazy}}^2$), $\|\dot{\theta}(t)\|_2 = \alpha_{\text{lazy}}^{-1}\|\nabla_\theta f(\theta_t)^\top \nabla_{f_\alpha}\mathcal{L}\|_2$, giving $\|\Delta W_1\|_F \le C/\alpha_{\text{lazy}}$ over $T_{\text{conv}} = O(1)$. With initialization gap $\Delta_{\text{init}} := \sigma_r(W_1(0)) - \sigma_{r+1}(W_1(0)) > 0$, Wedin's $\sin\Theta$ theorem gives $\|\sin\Theta(V_r(T), V_r(0))\|_{\text{op}} \le \frac{\|\Delta W_1\|_{\text{op}}}{\Delta_{\text{init}} - \|\Delta W_1\|_{\text{op}}}$, and projector trace overlap satisfies $|\operatorname{ov}(V_r(T), U_0) - \operatorname{ov}(V_r(0), U_0)| \le \frac{\sqrt{2}\,C}{\alpha_{\text{lazy}}(\Delta_{\text{init}} - C/\alpha_{\text{lazy}})} \to 0$.
- *(I-b) Gradient Starvation:* With orthogonal Leap-1 shortcut $u_{\text{short}} \perp \mathcal{S}_0$ agreeing on fraction $1 - \varepsilon_{\text{short}}$ of `X_tr`, $\mathbb{E}[y(u_{\text{short}}^\top x)] = (1-2\varepsilon_{\text{short}})\sqrt{2/\pi} = \Omega(1)$ drives rapid shortcut margin $m_t \ge \log((1-\varepsilon_{\text{short}})/\varepsilon_{\text{short}})$, capping logistic residuals at $\sigma(-m_t) \le \varepsilon_{\text{short}}$ on shortcut-aligned samples and starving $\|\nabla_{W_1}\mathcal{L}\cdot \Pi_{\mathcal{S}_0}\|_F \le O(\varepsilon_{\text{short}})$ below the WD/noise floor.

**(2) Regime II — Orthogonal Nuisance Contraction (SGD + WD):**
Decompose $W_1 = W_\parallel + W_\perp$ with $W_\parallel = W_1\Pi_{\mathcal{S}_0}$, $W_\perp = W_1\Pi_{\mathcal{S}_0}^\perp$. Since $y \perp x_\perp$, the population gradient vanishes at $W_\perp = 0$ and $H_{\perp\perp} \succeq 0$. Under mini-batch SGD with gradient noise $\sigma_{\text{grad}}^2/n_{\text{tr}}$ per coordinate and weight decay $\lambda_{\text{wd}}$,
$$
\mathbb{E}\|W_\perp(t+1)\|_F^2 \;\le\; (1 - \eta\lambda_{\text{wd}})^2 \mathbb{E}\|W_\perp(t)\|_F^2 + \eta^2 \frac{d(d_{\text{in}}-r)\sigma_{\text{grad}}^2}{n_{\text{tr}}} \implies \mathbb{E}\|W_\perp(T)\|_F^2 \;\le\; e^{-2\eta\lambda_{\text{wd}}T}\|W_\perp(0)\|_F^2 + \frac{\eta\,d(d_{\text{in}}-r)\sigma_{\text{grad}}^2}{\lambda_{\text{wd}}n_{\text{tr}}},
$$
while $\|W_\parallel(T)\|_F^2 = \Omega(d)$, driving $\mathcal{E}_{\text{sig}} \to 1$ and $\operatorname{ov} \to 1$.

**(3) Regime III — Coupled $L_2$ vs. AdamW $\epsilon_{\text{Adam}}$-Regime Collapse & Leap-$\ge 4$ Stall:**
- For bias-free homogeneous $L$-layer ReLU MLPs ($L \ge 3$, excluding Pre-RMSNorm ResMLPs), $f(\rho\hat{\theta}; x) = \rho^L f(\hat{\theta}; x)$ with $|f(\hat{\theta}; x)| \le C_L\|x\|_2$ on $\|\hat{\theta}\|_2 = 1$. Since $\log(1+e^{-u}) > 0$ and $\log(1+e^{-u}) \ge \log 2 - u/2$, any global minimizer beating $\theta = 0$ satisfies $\frac{\lambda}{2}\rho^2 < \log 2$ and $\frac{\lambda}{2}\rho^2 < \frac{\rho^L}{2}C_L\mathbb{E}\|x\|_2$, implying $\lambda < \lambda_{\max}^{\text{L2}} := (2\log 2)^{(L-2)/L}(C_L\mathbb{E}\|x\|_2)^{2/L}$. Above $\lambda_{\max}^{\text{L2}}$, $\theta = 0$ is the unique global minimizer.
- Under decoupled AdamW ($w_{t+1} = (1-\eta\lambda_{\text{wd}})w_t - \eta\hat{m}_t/(\sqrt{\hat{v}_t}+\epsilon_{\text{Adam}})$), moderate $\lambda_{\text{wd}}$ stays scale-invariant ($|g_i| \gg \epsilon_{\text{Adam}}$), enforcing $|w_i| \lesssim 1/\lambda_{\text{wd}}$. When strong $\lambda_{\text{wd}}$ shrinks norms so $|g_i| = O(\|W\|^{L-1}) \ll \epsilon_{\text{Adam}} = 10^{-8}$, scale invariance breaks: $w_{t+1} = (1-\eta\lambda_{\text{wd}})w_t + O(\eta\|W\|^{L-1}/\epsilon_{\text{Adam}})$, collapsing $\|W_1(t)\|_F \propto (1-\eta\lambda_{\text{wd}})^t \to 0$.
- For zero-lower-Hermite degree $k = L_{\text{leap}} \ge 4$, initial neuron correlation scales as $O(\|U_0 w\|_2^k) = O(d_{\text{in}}^{-k/2})$ (gradient $O(d_{\text{in}}^{-(k-1)/2})$), forcing $\tilde{\Omega}(d_{\text{in}}^{\max(k-1,1)})$ online SGD and $\tilde{\Omega}(d_{\text{in}}^{\max(k,2)})$ batch GD sample/time complexity (Abbe et al., 2023). $\square$

### A.2 Proof of Theorem 1b (Minimum-Norm Grokking Bifurcation & Anti-Shortcut Gate)

**(1)** Let $\mathcal{D}_{\text{tr}}(f) \subset \mathbb{Z}_p \times \mathbb{Z}_p$ be a nested family of size $n_{\text{tr}} = f p^2$. An exact sparse Fourier circuit $\theta_{\text{gen}}$ satisfies all $p^2$ pairs with constant squared parameter norm $C_{\text{grp}}(p) = \|\theta_{\text{gen}}\|_2^2$. For unstructured interpolators $\Theta_{\text{unstruct}}(f)$, nested shrinking implies monotonicity of $\Phi_{\text{mem}}(f) := \inf_{\theta \in \Theta_{\text{unstruct}}(f)} \|\theta\|_2^2$. In the linearized NTK/RKHS regime ($K_{\text{tr}} = J_{\text{tr}} J_{\text{tr}}^\top \succ 0$), the minimum-$L_2$-norm parameter displacement $\Delta\theta_{\text{mem}} = J_{\text{tr}}^\top K_{\text{tr}}^{-1} Y_{\text{tr}}$ has exact squared parameter norm $\Phi_{\text{mem}}^{\text{NTK}}(f) = \operatorname{Tr}(Y_{\text{tr}}^\top K_{\text{tr}}^{-1} Y_{\text{tr}})$. Appending a new pair $(x_{n+1}, y_{n+1})$ with Schur complement $s_{n+1} = K_{n+1,n+1} - k^\top K_n^{-1} k > 0$ and residual $r_{n+1} = y_{n+1} - Y_n^\top K_n^{-1} k \neq 0$ yields by block inversion $\Phi_{\text{mem}}^{\text{NTK}}(n+1) - \Phi_{\text{mem}}^{\text{NTK}}(n) = \|r_{n+1}\|_2^2 / s_{n+1} > 0$, scaling as $\Theta(f p^2)$ for bounded-spectrum kernels. Hence $\Phi_{\text{mem}}(0^+) < C_{\text{grp}}(p) < \Phi_{\text{mem}}(1)$ implies a unique first-order crossing $f_{\text{crit}}(p) \in (0, 1)$.

**(2)** For independently trained $\theta^{(1)}, \theta^{(2)}$ with disjoint potential shortcuts $\mathcal{U}_{\text{short}}^{(1)} \perp \mathcal{U}_{\text{short}}^{(2)}$ and $\mathbb{P}_{\text{Bayes}}(B_2 \mid B_1) \le 0.55$: Regime III fails `(G-Val)`; Lazy-NTK/Memorizers produce isotropic bulk subspaces failing `(G-Spec)` (`r̂ = 0`) and `(G-Unseen)`; disjoint shortcuts satisfy $\mathcal{S}_1 \cap \mathcal{S}_2 = \{0\}$, failing `(G-Spec)` and `(G-Unseen)`; only Regime II clears all three. $\square$

### A.3 Proof of Theorem 2a (1-Bit $\mathbb{R}_{>0}$-Quotient Denoising & Impossibility Boundaries)

**(1)** Since $\alpha(x) > 0$, at $\eta = 0$, $\operatorname{sign}(\alpha(x) f(U_0 x)) = \operatorname{sign}(f(U_0 x))$. For symmetric $\eta$ with CDF $F_\eta$, $\mathbb{P}(b=+1\mid x) = \mathbb{E}_\xi[F_\eta(\alpha(x) f(U_0 x))]$, crossing $\frac{1}{2}$ iff $f(U_0 x) = 0$. Since $|\partial_g \ell_{\text{1bit}}(g, b)| = (1 + e^{bg})^{-1} \le 1$, gradient second moments remain finite regardless of $\xi_{\text{heavy}}$'s tail exponent.

**(2)** When $\mathbb{E}[\xi_{\text{heavy}}^2] = \infty$, Minkowski's inequality gives infinite MSE risk and gradient variance. Under non-constant $\alpha_{\text{nuis}}(x_\perp) > 0$, set $s(x) = \alpha_{\text{nuis}}(x_\perp) f(U_0 x)$. For symmetric convex loss $\rho$ or strictly monotone transform $T(y)$, the conditional minimizer $\hat{y}^*(x) = \varphi_\rho(s(x))$ is strictly increasing in $s$ (for fixed-$\delta$ Huber, implicit differentiation of $\mathbb{E}_{\xi,\eta}[\psi_\delta(a - \xi s - \eta)] = 0$ yields $\varphi_\delta'(s) = \mathbb{E}[\xi \mathbf{1}\{|a^*-\xi s-\eta|<\delta\}] / \mathbb{E}[\mathbf{1}\{|a^*-\xi s-\eta|<\delta\}] > 0$; for $L_1$, $\varphi_{L_1}(s) = \operatorname{med}(\xi) s$). Thus $\hat{y}^*$ is not $\sigma(U_0 x)$-measurable, so orthogonal projection in $L^2(\mathcal{N}(0, I_{d_{\text{in}}}))$ gives strictly positive irreducible excess risk $\inf_{h \in L^2(\sigma(U_0 x))} \mathbb{E}[(h(U_0 x) - \hat{y}^*(x))^2] = \mathbb{E}[\operatorname{Var}(\hat{y}^*(x)\mid U_0 x)] > 0$, forcing $\|W_1 \Pi_{\mathcal{S}_0}^\perp\|_F > 0$.

**(3)** Positive radial $f_{\text{pos}} > 0$ gives $\operatorname{sign}(\alpha f_{\text{pos}}) \equiv +1$ (`H=0`). Shift/bias gives $\operatorname{sign}(\alpha f + \mu_{\text{bias}}) = \operatorname{sign}(f + \mu_{\text{bias}}/\alpha)$, entangling $\alpha_{\text{nuis}}(x_\perp)$. Polar factorization $z = R\hat{z}$ ($R \perp \hat{z}$) implies $\operatorname{RMSNorm}(A R\hat{z}) = \operatorname{RMSNorm}(A\hat{z})$ is $\sigma(\hat{z})$-measurable, so $I(R; \operatorname{RMSNorm}(W_{\text{core}} x)) = 0$ (exact `50.0%` median-threshold Bayes ceiling), whereas unnormalized degree-1 $\|\operatorname{ReLU}(A R\hat{z})\|_2 = R\|\operatorname{ReLU}(A\hat{z})\|_2$ and impure `RMSNorm` ratios retain $R$. $\square$

### A.4 Proof of Theorem 2b (Leap Collapse, Probit-Dithering & Wrong-Basin Boundary)

**(1)** Anchoring on $r$ Leap-1 halfspaces $\operatorname{sign}(u_j^\top x)$ ($\mathbb{E}[b_j x] = \sqrt{2/\pi} u_j$) yields $W_1 = A U_0 + E_\perp$ ($\|E_\perp\|_F / \|A\|_F \ll 1$, $\operatorname{rank}(A) = r$), reducing degree-$k$ parity complexity from $\tilde{\Theta}(d_{\text{in}}^{\max(k-1,1)})$ to $\tilde{\Theta}(r^{\max(k-1,1)})$ under online 1-pass SGD (ratio $(d_{\text{in}}/r)^{k-1}$; batch GD $(d_{\text{in}}/r)^k$).

**(2)** In the linear-Gaussian OU system, $U_0 x_{1:T} = \Delta s_{1:T}$ is sufficient for $v_T$, with Gaussian posterior $v_T \mid x_{1:T} \sim \mathcal{N}(\hat{v}_T, P_T)$ and $u^\top \Delta s_{T+1} \mid x_{1:T} \sim \mathcal{N}(u^\top \hat{v}_T, \sigma_{\text{eff}}^2)$ ($\sigma_{\text{eff}}^2 = u^\top P_T u + \sigma_s^2 > 0$). Thus $p^*(x_{1:T}) = \Phi(\zeta)$ ($\zeta = u^\top \hat{v}_T / \sigma_{\text{eff}}$), and the unique BCE minimizer is $g^*(x_{1:T}) = \operatorname{logit}(\Phi(\zeta)) = \sqrt{8/\pi}\,\zeta + \frac{2}{3\sqrt{2\pi}}(\frac{4}{\pi} - 1)\zeta^3 + O(\zeta^5)$, strictly increasing ($\frac{d}{d\zeta}\operatorname{logit}(\Phi(\zeta)) = \frac{\phi(\zeta)}{\Phi(\zeta)(1-\Phi(\zeta))} > 0$) and invertible for $\hat{v}_T$. By Markovianity, all future functionals ($g_{\text{asym}}, g_{\text{conv}}$) have Bayes predictors depending strictly on $\hat{v}_T$.

**(3)** When $\mathcal{S}_{\text{seed}} \perp \mathcal{S}_0$, pre-training with WD prunes $\|W_1\Pi_{\mathcal{S}_0}\|_F^2$ below the Kaiming floor $\frac{r}{d_{\text{in}}}\|W_1(0)\|_F^2$, yielding chance frozen transfer and exponentially delayed fine-tuning saddle escape. $\square$

### A.5 Proof of Theorem 3a (Dual $(\kappa_2, \mathcal{A}_{\text{cone}})$ Re-Instantiability Optimality)

**(1)** Averaging $g(u) = \frac{1}{\|A\|_F^2}\sum_{i=1}^d \operatorname{ReLU}(a_i^\top u)^2$ over $\operatorname{Unif}(\mathbb{S}^{r-1})$ and using $\operatorname{ReLU}(t)^2 + \operatorname{ReLU}(-t)^2 = t^2$ gives $\int g(u)\,d\mu(u) = \frac{1}{2r}$, so $\mathcal{A}_{\text{cone}}(W_1) \le \frac{1}{2r}$.

**(2)** For $A_{\text{ETF}} = \sqrt{d/r}[Q_f; -Q_f]$ ($Q_f^\top Q_f = I_r$): $A_{\text{ETF}}^\top A_{\text{ETF}} = \frac{2d}{r} I_r$ ($\kappa_2 = 1.0000$); each pair contributes $(q_i^\top u)^2$, giving $g_{\text{ETF}}(u) \equiv \frac{1}{2r}$; and for a.e. $z \in \mathbb{R}^r$, exactly one row per pair is active, giving $A_{\text{act}(z)}^\top A_{\text{act}(z)} = \frac{d}{r} Q_f^\top Q_f = \frac{d}{r} I_r$ ($\mu_{\text{dead}} = 0$ identically) and exact linear recovery $z = \sqrt{r/d}\,Q_f^\top(h_1^+ - h_1^-)$.

**(3)** `ZeroPad_RankR` ($[I_r; 0]$) has $\kappa_2 = 1$ yet vanishes at $u = -\frac{1}{\sqrt{r}}\mathbf{1}$ ($\mathcal{A}_{\text{cone}} = 0$) and has full rank only on the positive orthant ($\mu_{\text{dead}} = 1 - 2^{-r}$). `HalfCone` ($a_i^\top u_0 \ge 0$) gives $\mathcal{A}_{\text{cone}} = 0$ at $-u_0$. `HeavyTail` ($\sigma_1/\sigma_r = c$) yields Fisher/Gram condition number $c^2$, requiring $\Omega(c^2 \log(1/\epsilon))$ first-order steps. $\square$

### A.6 Proof of Theorem 3b (Within-Concept Synergy vs. Three-Zone Conflict)

**(1)** For $K$ tasks sharing $\mathcal{S}_0$ with mutually orthogonal nuisances $\mathcal{N}_1, \dots, \mathcal{N}_K \subset \mathcal{S}_0^\perp$ ($Kr_{\text{nuis}} \le d_{\text{in}} - r$), joint gradient $G = \frac{1}{K}\sum_k (G_{k,\parallel} + G_{k,\perp})$ has expected per-direction signal energy $\eta_s/(Kr)$ (or higher if aligned) versus nuisance energy $\eta_n/(K^2 r_{\text{nuis}})$, giving $\operatorname{SNR}_{\text{eff}}^{\text{synergy}}(K) = \Theta(K \cdot \operatorname{SNR}_1)$.

**(2)** For $K$ orthogonal $r$-subspaces in width $d$: Zone A ($\rho_{\text{ReLU}} = 2Kr/d \le 1$) assigns disjoint $2r$-row antithetic blocks with zero interference and $\kappa_2(W_1) = d/(Kr)$. Zone B ($1 < \rho_{\text{ReLU}} \le 2$) forces either shared ReLU mixing or sub-$2r$ cones (Steinitz positive-basis lower bound $r+1$ rows, regular $(r+1)$-simplex aperture $\frac{1}{r(r+1)} < \frac{1}{2r}$). Zone C ($\rho_{\text{lin}} = Kr/d > 1$) obeys the chordal Welch bound $\frac{1}{K(K-1)}\sum_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge \frac{r(\rho_{\text{lin}}-1)}{K-1}$ and matched-filter SNR $\le \frac{1}{\rho_{\text{lin}}-1}$ (`0 dB` at $\rho_{\text{lin}} = 2$). $\square$

### A.7 Proof of Theorem 3c (Multi-Generation Collapse vs. Anchored Contraction)

**(1)** For fresh-student `PureSelfBreed` (`init_w1 = None`), $O(d_{\text{in}} - r)$ rotational symmetry of finite-sample isotropic sampling noise around $P_g = \Pi_{\widehat{\mathcal{S}}_0^{(g)}}$ forces $\mathbb{E}[P_{g+1} \mid P_g] = \beta_g P_g + (1 - \beta_g)\frac{r}{d_{\text{in}}} I_{d_{\text{in}}}$ with $\beta_g = 1 - \frac{d_{\text{in}}}{d_{\text{in}} - r}\epsilon_g \in (0, 1)$, yielding $\mathbb{E}[q_g - r/d_{\text{in}}] = (\prod_{t=0}^{g-1}\beta_t)(q_0 - r/d_{\text{in}}) \to 0$.

**(2)** Under independent permutations $P_{g,m} \in S_d$ and $\gamma > 1$, `NaiveAvg` retains constant nuisance-to-signal ratio and `SVD_NaiveAvg_Raw` fails when $\gamma > \sqrt{M}$.

**(3)** `ProjMean` is $O(d) \times O(r)$- and $\gamma$-invariant. Under **(H-Cont)** ($\delta_g \le c_0\varepsilon_g + \delta_{\text{floor}}$, $c_0 < \Delta_{\text{emp}} - 2\delta_{\max}$), Davis–Kahan yields $\varepsilon_{g+1} \le \frac{\delta_g}{\Delta_{\text{emp}} - 2\delta_g} \le \rho_{\text{con}}\varepsilon_g + \varepsilon_\infty$ ($\rho_{\text{con}} < 1$), so $\varepsilon_g \le \rho_{\text{con}}^g \varepsilon_0 + \frac{\varepsilon_\infty}{1-\rho_{\text{con}}}$, while `CompileETF` resets $\kappa_2 \equiv 1, \mu_{\text{dead}} \equiv 0, \mathcal{A}_{\text{cone}} \equiv \frac{1}{2r}$ at every step. $\square$

### A.8 Proof of Theorem 4a (Asymptotic Retraction & Idempotence)

**(1)** Equal-rank projectors satisfy $\|\Pi_{\widehat{\mathcal{S}}_0} - \Pi_{\mathcal{S}_0}\|_{\text{op}} = \|\sin\Theta(\widehat{\mathcal{S}}_0, \mathcal{S}_0)\|_{\text{op}} \le \frac{\epsilon_{\text{inst}}}{\Delta_{\text{emp}} - 2\epsilon_{\text{inst}}} \to 0$.

**(2)** For Procrustes-aligned $\widetilde{U}_0 = R^* \widehat{U}_0$, $\|\widetilde{U}_0 - U_0\|_F^2 = 4\sum_j \sin^2(\theta_j/2) \le 2r\,\delta_{\text{op}}^2$. Using exact antithetic invertibility $\hat{z} = R^*\sqrt{r/d}\,Q_f^\top(h_1^+ - h_1^-)$, $\tilde{h}(h_1) = h_{\text{or}}^*(\operatorname{ReLU}(F_{\text{anti}}\hat{z})) \in \mathcal{H}_{\text{meas}}$ bounds 1-Lipschitz excess risk by $L_f \mathbb{E}\|(\widetilde{U}_0 - U_0)x\|_2 \le L_f\|\widetilde{U}_0 - U_0\|_F \le L_f\sqrt{2r}\,\delta_{\text{op}}$ (MSE: $2r L_f^2 \delta_{\text{op}}^2$; discontinuous binary with finite Gaussian surface area $\Gamma(f)$: $C_{\text{iso}}\Gamma(f)\sqrt{r}\,\delta_{\text{op}}$).

**(3)** By Proof A.7(3), $\mathcal{T} = \mathcal{E} \circ \mathcal{I}^M$ contracts toward $\Pi_{\mathcal{S}_0}$, so $\|\Pi_{\mathcal{T}^2(W)} - \Pi_{\mathcal{T}(W)}\|_{\text{op}} \to 0$. $\square$

### A.9 Proof of Theorem 4b (Exact Round-Trip Irreversibility Defect Decomposition)

**(1)** In Björck–Golub canonical bases, $\delta_{\text{sub}} = \frac{1}{\sqrt{r}}\|\Pi_{\widehat{\mathcal{S}}_0} - \Pi_{\mathcal{S}_0}\|_F = \sqrt{\frac{2}{r}\sum_j \sin^2\theta_j} \in [0, \sqrt{2}]$. Taking $f^*(U_0 x) = v_1^\top x$ for the maximal principal angle $\theta_1$ gives $\mathbb{E}|h(\Pi_{\widehat{\mathcal{S}}_0} x) - v_1^\top x| \ge \sqrt{2/\pi}\sin\theta_1 \ge \delta_{\text{sub}}/\sqrt{\pi}$.

**(2)** Since $\mu_{\text{dead}} \in [0, 1]$ and $(\kappa_2 - 1)/r \in [0, 1 - 1/r]$, $\delta_{\text{cone}} \in [0, 2 - 1/r]$, attaining its continuous supremum $2 - 1/r$ at $W_{\text{core}}|_{\widehat{\mathcal{S}}_0} = 0$ and vanishing identically on `CompileETF` by Proof A.5(2).

**(3)** Adding and subtracting $\mathcal{R}^*_{\text{head}}(W_{\widehat{\mathcal{S}}_0}^{\text{ETF}})$ and $\mathcal{R}^*_{\text{head}}(W_{\text{core}})$ gives the exact telescoping identity $\delta_{\text{func}} = [\mathcal{R}^*_{\text{head}}(W_{\widehat{\mathcal{S}}_0}^{\text{ETF}}) - \mathcal{R}^*_{\text{head}}(W_{\text{oracle}}^{\text{ETF}})] + [\mathcal{R}^*_{\text{head}}(W_{\text{core}}) - \mathcal{R}^*_{\text{head}}(W_{\widehat{\mathcal{S}}_0}^{\text{ETF}})] + \delta_{\text{basin}}$. $\square$

### A.10 Lemma A.10 (Exact Joint Bayes on Orthogonal Bilinear Primitives)

For $z \sim \mathcal{N}(0, I_4)$, $B_1 = \mathbf{1}[z_1 z_2 + z_3 z_4 > 0]$, and $B_{\text{new}} = \mathbf{1}[z_1 z_3 - z_2 z_4 > 0]$, the orthogonal involution $(z_1, z_2, z_3, z_4) \mapsto (z_1, z_2, -z_3, -z_4)$ preserves $\mathcal{N}(0, I_4)$ and $B_1$ while negating $z_1 z_3 - z_2 z_4$, yielding exact $\mathbb{P}_{\text{Bayes}}(B_{\text{new}} \mid B_1) = 0.5000$. $\square$

### A.11 Lemma A.11 (Exact Steady-State Kalman Dither Variance in Primitive III)

For each scalar OU axis ($v_t = \rho_v v_{t-1} + \sigma_v \varepsilon_t^{(v)}, \Delta s_t = v_{t-1} + \sigma_s \varepsilon_t^{(s)}$), the Riccati recursion $P_{t+1} = \frac{\rho_v^2 \sigma_s^2 P_t}{P_t + \sigma_s^2} + \sigma_v^2$ converges to the unique positive root $P_\infty$ of $P_\infty^2 + (\sigma_s^2(1-\rho_v^2) - \sigma_v^2) P_\infty - \sigma_v^2\sigma_s^2 = 0$, giving $R^2_{\text{Kalman}}(v_T) = 1 - \frac{(1-\rho_v^2)P_\infty}{\sigma_v^2}$. At $\rho_v=0.94, \sigma_v=0.28, \sigma_s=0.45$, $\operatorname{Var}(v_T) = 0.6735$, $P_\infty = 0.1564$, and $R^2_{\text{Kalman}} = 0.7678$. $\square$

---

## References (Verified Primary Sources)

- Abbe, E., Boix-Adserà, E., & Misiakiewicz, T. (2022). *The merged-staircase property.* COLT 2022, [arXiv:2202.08658](https://arxiv.org/abs/2202.08658).
- Abbe, E., Boix-Adserà, E., & Misiakiewicz, T. (2023). *SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics.* COLT 2023, [arXiv:2302.11055](https://arxiv.org/abs/2302.11055).
- Abbe, E., Cornacchia, E., & Lotfi, A. (2023). *Provable advantage of curriculum learning on parity targets with mixed inputs.* NeurIPS 2023, [arXiv:2306.16921](https://arxiv.org/abs/2306.16921).
- Adler, N., & Shavit, N. (2024). *On the complexity of neural computation in superposition.* [arXiv:2409.15318](https://arxiv.org/abs/2409.15318).
- Alemohammad, S., et al. (2024). *Self-consuming generative models go MAD.* ICLR 2024, [arXiv:2307.01850](https://arxiv.org/abs/2307.01850).
- Ash, J. T., & Adams, R. P. (2020). *On warm-starting neural network training.* NeurIPS 2020, [arXiv:1910.08475](https://arxiv.org/abs/1910.08475).
- Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). *Curriculum learning.* ICML 2009.
- Bushnaq, L., et al. (2025). *Stochastic Parameter Decomposition (`SPD`).* [arXiv:2506.20790](https://arxiv.org/abs/2506.20790), [`goodfire-ai/spd`](https://github.com/goodfire-ai/spd).
- Chizat, L., Oyallon, E., & Bach, F. (2019). *On lazy training in differentiable programming.* NeurIPS 2019, [arXiv:1812.07956](https://arxiv.org/abs/1812.07956).
- Cruttwell, G. S. H., et al. (2021). *Categorical foundations of gradient-based learning.* [arXiv:2103.01931](https://arxiv.org/abs/2103.01931).
- Dohmatob, E., Feng, Y., Yang, P., Charton, F., & Kempe, J. (2024). *A tale of tails.* ICML 2024, [arXiv:2402.07043](https://arxiv.org/abs/2402.07043).
- Dohmatob, E., Feng, Y., & Kempe, J. (2024). *Model collapse demystified: The case of regression.* NeurIPS 2024, [arXiv:2402.07712](https://arxiv.org/abs/2402.07712).
- Furlanello, T., et al. (2018). *Born again neural networks.* ICML 2018, [arXiv:1805.04770](https://arxiv.org/abs/1805.04770).
- Galanti, T., György, A., & Hutter, M. (2022). *On the role of neural collapse in transfer learning.* ICLR 2022, [arXiv:2112.15121](https://arxiv.org/abs/2112.15121).
- Gao, L., et al. (2025). *Weight-sparse transformers have interpretable circuits.* [arXiv:2511.13653](https://arxiv.org/abs/2511.13653).
- Gerstgrasser, M., et al. (2024). *Is model collapse inevitable?* [arXiv:2404.01413](https://arxiv.org/abs/2404.01413).
- Gromov, A. (2023). *Grokking modular arithmetic.* [arXiv:2301.02679](https://arxiv.org/abs/2301.02679).
- Hermann, K. L., & Lampinen, A. K. (2020). *What shapes feature representations?* NeurIPS 2020, [arXiv:2006.12433](https://arxiv.org/abs/2006.12433).
- Hodgkinson, L., & Mahoney, M. W. (2021). *Multiplicative noise and heavy tails in stochastic optimization.* ICML 2021, [arXiv:2006.06293](https://arxiv.org/abs/2006.06293).
- Jacot, A., Gabriel, F., & Hongler, C. (2018). *Neural tangent kernel.* NeurIPS 2018, [arXiv:1806.07572](https://arxiv.org/abs/1806.07572).
- Kaushik, P., et al. (2025). *Universal subspaces (`unisub`).* [arXiv:2512.05117](https://arxiv.org/abs/2512.05117), [`toshi2k2/unisub`](https://github.com/toshi2k2/unisub).
- Koh, P. W., et al. (2020). *Concept bottleneck models.* ICML 2020, [arXiv:2007.04612](https://arxiv.org/abs/2007.04612).
- Liu, Z., Michaud, E. J., & Tegmark, M. (2022). *Omnigrok.* [arXiv:2210.01117](https://arxiv.org/abs/2210.01117).
- Lyu, K., et al. (2024). *Dichotomy of early and late phase implicit biases can provably induce grokking.* ICLR 2024, [arXiv:2311.18817](https://arxiv.org/abs/2311.18817).
- Mobahi, H., Farajtabar, M., & Bartlett, P. L. (2020). *Self-distillation amplifies regularization in Hilbert space.* NeurIPS 2020, [arXiv:2002.05715](https://arxiv.org/abs/2002.05715).
- Panigrahi, A., et al. (2025). *Progressive distillation induces an implicit curriculum.* ICLR 2025 (Oral), [arXiv:2410.05464](https://arxiv.org/abs/2410.05464).
- Papyan, V., Han, X. Y., & Donoho, D. L. (2020). *Prevalence of neural collapse.* *PNAS* 117(40), [arXiv:2008.08186](https://arxiv.org/abs/2008.08186).
- Pearce, T., et al. (2024). *Bilinear MLPs.* [arXiv:2410.08417](https://arxiv.org/abs/2410.08417), [`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition).
- Pezeshki, M., et al. (2021). *Gradient starvation.* NeurIPS 2021, [arXiv:2011.09468](https://arxiv.org/abs/2011.09468).
- Plan, Y., & Vershynin, R. (2011/2013). *One-bit compressed sensing by linear programming.* *CPAM*, [arXiv:1109.4299](https://arxiv.org/abs/1109.4299).
- Plan, Y., & Vershynin, R. (2012). *Robust 1-bit compressed sensing and sparse logistic regression.* [arXiv:1202.1212](https://arxiv.org/abs/1202.1212).
- Plan, Y., & Vershynin, R. (2015/2016). *The generalized Lasso with non-linear observations.* *IEEE Trans. Inf. Theory* 62(3), [arXiv:1502.04071](https://arxiv.org/abs/1502.04071).
- Power, A., et al. (2022). *Grokking.* [arXiv:2201.02177](https://arxiv.org/abs/2201.02177).
- Schiffman, J. (2026). *Algorithmic core extraction (`ACE`).* [arXiv:2602.22600](https://arxiv.org/abs/2602.22600), [`joshseth/cores`](https://github.com/joshseth/cores).
- Shah, H., et al. (2020). *The pitfalls of simplicity bias in neural networks.* NeurIPS 2020, [arXiv:2006.07710](https://arxiv.org/abs/2006.07710).
- Shumailov, I., et al. (2024). *AI models collapse when trained on recursively generated data.* *Nature*, [arXiv:2305.17493](https://arxiv.org/abs/2305.17493).
- Sun, Q., Zhou, W., & Fan, J. (2020). *Adaptive Huber regression.* *JASA* 115(529), [arXiv:1706.06991](https://arxiv.org/abs/1706.06991).
- Tian, Y. (2025). *Provable scaling laws of feature emergence from learning dynamics of grokking ($\mathbf{Li}_2$).* [arXiv:2509.21519](https://arxiv.org/abs/2509.21519).
- Xu, Z., Ni, Z., Wang, Y., & Hu, W. (2025). *Let me grok for you (`GrokTransfer`).* ICLR 2025, [arXiv:2504.13292](https://arxiv.org/abs/2504.13292).
- Yan, C., et al. (2026). *Sparse weight decomposition for efficient circuit extraction (`SWD`).* [arXiv:2608.03913](https://arxiv.org/abs/2608.03913).
- Yang, G., & Hu, E. J. (2021). *Tensor Programs IV ($\mu\text{P}$).* ICML 2021, [arXiv:2011.14522](https://arxiv.org/abs/2011.14522).
- Yang, J., Zhao, Y., & Zhu, Q. (2024). *$\epsilon$-rank and the staircase phenomenon.* [arXiv:2412.05144](https://arxiv.org/abs/2412.05144).
