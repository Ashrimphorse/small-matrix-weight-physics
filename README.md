# Small-Matrix Weight Physics (`small_matrix_rmt`)

[![Version: 0.2.0](https://img.shields.io/badge/version-0.2.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER.md)

**Why do tiny neural networks look like random noise the smarter and more compressed they get — and how can you inspect weights, LoRA adapters, grokking trajectories, and layer transferability with zero data?**

> **Navigation:** [English Research Paper (`PAPER.md`)](PAPER.md) · [中文研究论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [中文说明 (`README_ZH.md`)](README_ZH.md) · [Transparent Pre-Registered Audit & Falsification Ledger (`AUDIT_LOG.md`)](AUDIT_LOG.md)
> **Companion Subprojects:** [Post-Hoc Concept Extraction & Weight-Space Superposition Composition (`projects/posthoc-concept-extraction/`, `concept-extraction-v0.1.0`)](projects/posthoc-concept-extraction/README.md) · [Concept Instantiation & Reversible Closed-Loop Theory (`projects/concept-instantiation-theory/`, `concept-instantiation-v0.1.0`)](projects/concept-instantiation-theory/README.md) — self-contained MIT packages, audited proofs, and transparent falsification ledgers (zero `small_matrix_rmt` runtime dependency).

> [!NOTE]
> **Attribution / Scope:** The core conjecture and structural design were proposed by the human author. Proofs, experiments, and audit-log entries were generated with AI assistance and are included for reproducibility. The author cannot independently explain every proof step; readers are encouraged to verify via the provided scripts and [`AUDIT_LOG.md`](AUDIT_LOG.md). This repository is a public record of an AI-assisted conjecture → proof → experiment workflow, not a claim of peer-reviewed correctness.

---

## The Paradox in 15 Seconds

Classic single-layer weight-health metrics (like HTSR / WeightWatcher) expect heavy-tailed singular-value spikes, assuming wide layers and one feature per direction. In tiny layers (`16×16`, `32×32`, or low-rank LoRA adapters `r ∈ {8, 16, 32}`), packing more features into fewer dimensions forces singular values **flatter** toward white noise — while scrambling cross-layer wiring or single attention heads destroys accuracy without moving single-layer spectra.

**What `small_matrix_rmt v0.2.0` gives you:**

| Who is this for / Use case | What you get |
| :--- | :--- |
| **Data-free checkpoint & LoRA diagnostics (`diagnose`, `lora`)** | Inspect PyTorch MLPs, Pre-RMSNorm ResMLPs, `SmallViT`, `SmallCharGPT`, `nn.TransformerEncoder`, and PEFT/custom **LoRA adapters** (by-construction $GL(r)$ check `<= 9.41e-14`; rank-matched Spectral Surrogate `|Z_base| = 1.000`) in **`30.8 ms` (scalar) / `66.6 ms` (multi-output `d_out=64, K=16`) at $d = 1024$** via $O(M d^2)$ Hutch++ & batched VJP — separating matched-recipe random-label memorizers (`D_WH = 1.000` on 6/6 Fashion-MNIST & CIFAR-10 cells + Tiny-Shakespeare Char-GPT) and partial label noise (`0/20/40%`, `D_WH` Spearman `+0.718`). |
| **Causal grokking early warning & layer-reset gating (`compare`)** | Online **100% causal** plateau detection on modular-addition grokking (`z_core_l2` leads `test_acc` by `+1,536.5` / `+1,907.5` steps on $\mathbb{Z}_{17}$ / $\mathbb{Z}_{23}$, `test_acc` self-lead = `0.0`; note single-layer `m1_kappa2` also leads `+1,745` / `+1,356`), real-vision memorizer bifurcation at step `40` (`D_WH = 1.000`), and data-free `Probe-CKA` gating (beats Constant `k=1` by `+10.6%` under **Frozen-Core** `Hier_5L` transfer while rejecting **`80–100%`** negative controls; Fine-Tuning peaks at `Keep All`). |
| **Unspun, pre-registered deep-learning physics (`V1–V10` + CLI)** | **29 pre-registered criteria** across synthetic & real vision/text/LoRA benchmarks openly scored with strictly pre-declared directional signs (**`5 CORROBORATED`, `1 OUTCOME A`, `11 PARTIAL`, `12 REFUTED`** — every kill trigger & boundary documented verbatim in [`AUDIT_LOG.md`](AUDIT_LOG.md)), plus the safe `weights_only=True` `small-matrix-rmt` CLI on both CUDA and CPU. |

![Real vision, real text, and real LoRA diagnostics in v0.2.0](figures/fig7_real_data_and_lora.png)

*Across real Fashion-MNIST, CIFAR-10, Tiny-Shakespeare 2L Char-GPT, and rank `8/16/32` LoRA adapters (`V1–V3`), strictly matched single-primary diagnostics separate random-label memorizers (`D_WH = 1.000` across all 6 vision cells & Char-GPT), track 0/20/40% partial label noise (`D_WH 2.51 → 4.02 → 4.05`, $\rho = +0.718$), transfer across 100% disjoint Fashion-MNIST classes (`+3.4%`, Bonferroni-3 $p = 0.041$), separate rank-matched Spectral Surrogates (`|Z_base| = 1.000`, 6/6) and Vision/Text orthogonal LoRA adapters (`C_LoRA_subspace = 1.000`, 6/6), while honestly surfacing failures (`Char-GPT HeadQK = 0.665`, `CIFAR-10 ViT VO = 0.703`, `V2` ladder `S_struct_trf ρ = -0.168`, `Text LoRA dk2 = 0.000`).*

---

## Install & Try in 30 Seconds

Requires Python `3.9+` and `setuptools>=77.0.3` (PEP 639 license metadata). Works on **both CUDA and CPU**:

```bash
pip install -e .
# Optional: include matplotlib for scripts/generate_figures.py & scripts/generate_v2_figures.py
pip install -e ".[figures]"
```

```python
import torch
import torch.nn as nn
import small_matrix_rmt as smr

torch.manual_seed(0)

# 1. O(d)-invariant diagnostics for MLP, ResMLP, and Transformer (v0.2.0)
resmlp = smr.SmallResMLP(d_in=32, d_model=32, d_out=10, n_blocks=3, use_final_norm=True)
rdiag = smr.diagnose_model(resmlp, n_probes=256)
print("ResMLP:", {k: round(rdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "res_rho_sum", "m3_dag_Z_comp_rms"]})
# -> ResMLP: {'S_struct': 0.0, 'm4_dirichlet_wh': 1.3019, 'res_rho_sum': 0.3982, 'm3_dag_Z_comp_rms': 1.3691}

gpt = smr.SmallCharGPT(vocab_size=65, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_seq_len=64)
gdiag = smr.diagnose_transformer(gpt, seq_len=8, n_probes=128, n_rot=6, compute_m4=True)
print("CharGPT:", {k: round(gdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "attn_qk_E_min", "attn_vo_E_min"]})
# -> CharGPT: {'S_struct': 0.0002, 'm4_dirichlet_wh': 1.0797, 'attn_qk_E_min': 2.2145, 'attn_vo_E_min': 2.3362}

# 2. Exact GL(r)-invariant LoRA adapter diagnostics (Theorem 3f)
lora_layer = smr.LoRALinear(nn.Linear(64, 64, bias=False), rank=8, alpha=16.0)
nn.init.normal_(lora_layer.lora_B, std=0.05)  # simulate a trained adapter (B starts at 0 at init)
ldiag = smr.diagnose_lora_adapter(lora_layer.lora_B, lora_layer.lora_A, W_base=lora_layer.weight, scaling=lora_layer.scaling)
print("LoRA:", {k: round(ldiag[k], 4) for k in ["kappa2", "kappa2_wishart_null", "norm_ratio", "Z_base_mean"]})
# -> LoRA: {'kappa2': 1.2358, 'kappa2_wishart_null': 1.2733, 'norm_ratio': 0.2851, 'Z_base_mean': 0.5869}
```

For **data-free multi-layer transferability gating (`Probe-CKA`)** and the **safe `small-matrix-rmt` CLI** (runs on both CUDA and CPU; defaults to **`torch.load(..., weights_only=True)`** with `--config` for `state_dict` checkpoints — pass `--unsafe-pickle` only for trusted pickled `nn.Module` files):

```python
import small_matrix_rmt as smr

m_b1 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
m_b2 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
pred = smr.compute_probe_cka_overlap(m_b1, m_b2, n_probes=512, n_null=16)
print({"k_star_pred": pred["k_star_pred"], "z_core": [round(z, 2) for z in pred["z_core_per_layer"]]})
```

```bash
# Built-in CLI (weights_only=True safe default; pass --unsafe-pickle ONLY for trusted pickled nn.Module files)
small-matrix-rmt benchmark --widths 32 64 128 256 --d-out 64 --device cpu --n-probes 64
small-matrix-rmt diagnose --ckpt state_dict.pt --arch resmlp --config '{"d_in":32,"d_model":32,"d_out":10,"n_blocks":3}' --device auto --json
small-matrix-rmt compare --ckpt-a src_b1.pt --ckpt-b src_b2.pt --arch mlp --config '{"dims":[32,32,32,1]}' --method probe-cka --json
```

---

## Technical Details & Full Evidence (Expand to Read)

<details>
<summary><strong>The Six Laws &amp; v0.2.0 Theoretical Extensions — Theorems, Empirical Laws &amp; Refuted Boundaries (Click to expand)</strong></summary>

### Why Small-Matrix Weight Physics?

Classic single-layer spectral weight diagnostics (**HTSR** / **SETOL**) evaluate power-law tails $\rho(\lambda) \sim \lambda^{-\alpha}$ assuming wide matrices ($d \gg 100$) and orthogonal monosemantic features. At small matrix widths ($d \in \{16, 32\}$) and low-rank adapters ($r \in \{8, 16, 32\}$), single-layer HTSR suffers three fundamental failures:
1. **Superposition Flattening Inversion:** Packing $K > d$ superposed features into $d \times d$ weights drives frames toward the Welch bound and **flattens** single-layer singular spectra toward (or below) the white Wishart bulk.
2. **Gauge Vulnerability:** Single-layer singular values are broken by ReLU neuron rescaling $D_\ell \in \mathbb{R}_{>0}^{d_\ell}$, Transformer head transforms $GL(d_h)$, and LoRA adapter transforms $GL(r)$.
3. **Cross-Layer Blindness:** One-sided hidden permutations $\Pi_\ell$, nonlinearity-breaking rotations $Q_\ell \in O(d_\ell)$, and single-head scrambles collapse test accuracy while leaving single-layer spectra `100%` unchanged by construction.

`small_matrix_rmt v0.2.0` replaces brittle single-layer power-law fits with **exact architecture-matched symmetry quotients (Theorems 3a–3f)**, **exact finite-$N$ analytical nulls** (Wishart, Wishart-product ratio-of-means, $S_d$-QAP, Schur-Lemma Haar-$O(d)$ composition, Cho–Saul), **fail-closed $O(d_{\text{model}})$-invariant global non-randomness `S_struct_res/trf` scores** (exact under $O(d)\times GL(d_h)\times S_H\times D_\ell\times \gamma_\ell$, invariant *in distribution* under finite-`n_rot` MC hidden $P_\ell$), **Wiener–Hermite Dirichlet Roughness $\mathcal{D}_{\text{WH}}$** (Theorem 4b), **per-head weakest-link circuits**, **data-free `Probe-CKA` / Pullback `Z_core` transferability gates**, and **$O(M d^2)$ Hutch++ & batched VJP scalability** up to $d = 1024$.

### Summary of Laws & v0.2.0 Additions (Strictly Pre-Declared Signed Evaluations)

Across **29 pre-registered criteria** (10 Stage 2 + 9 Stage 3 + 10 v0.2.0 `V1–V10`), the exact unspun verdict tally is **`5 CORROBORATED`, `1 OUTCOME A`, `11 PARTIAL`, `12 REFUTED`** ([`AUDIT_LOG.md`](AUDIT_LOG.md)):

1. **Law 1 — Superposition–HTSR Flattening & Width Phase Diagram (Thms 1a–1b; `P1`, `C1`, `V7`):** Exact ETF attenuation $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$ (vanishes iff $\operatorname{CV}^2(a) = o(K/d)$) and Wachter compression $\kappa_2(\tau) = 2 - \tau < 2$. Fixed-$K=3d$ sparsity flattens $\kappa_2(W_2)$ (`3.66 → 1.90`, $\rho = +0.970$) while raising $R^2$. In `V7` ($d = 8 \to 256$), controlled superposition confirms that the `d = K` dip (`0.713 / 0.679 / 0.644`) is reproduced identically by element- and row-shuffled controls (`0.710–0.718 / 0.682–0.685 / 0.645–0.646` — Wishart square-MP denominator curvature), `HTSR alpha_Hill Pi_1` is identically `0.5000` across all widths, and real near-linear Fashion-MNIST MLPs (`D_WH = 1.40`, `F_NL < 0.4044`) sit below the nonlinear-folding null `p_fold`, inverting `S_struct` on `Pi_1` while `m3_Z_align_min` holds `1.000` (`V7` `REFUTED`).
2. **Law 2 — 1-Bit Folding Bifurcation & Dark-Knowledge Bandwidth (Props 2a–2b; `P2`, `P3`, `X1`):** Identical 1-bit scalar-readout networks jump **$11.4\times\text{--}22.0\times$** in $r_{\text{bend}}$ from linear to nonlinear targets across ReLU, Biased ReLU, GELU, and SiLU (`P2`, `X1` `CORROBORATED`), while same-data 1-bit distillation adds only `+0.3–1.1%` over fairly tuned scratch (`P3` `REFUTED`).
3. **Law 3 — Architecture-Matched Symmetry Quotients Including Exact LoRA $GL(r)$ (Thms 3a–3f; `P4`, `X1–X4`, `V3`, `V4`):** Machine-precision canonical quotients across ReLU/Biased ReLU (`< 2.5e-14`), GELU/SiLU/Tanh (`2.5e-14`), Pre-RMSNorm/Pre-LN ResMLP (`< 1e-10` global $c$; pure within-block $D_\ell = 2.13\times 10^{-14}$), Multi-Head Transformers / ViT / Char-GPT (pure within-FFN $D_\ell$ `S_trf = 3.44e-15`, `Z_rot <= 2.13e-14`, `m4_E_bend <= 5.14e-12`), and **Theorem 3f LoRA adapters $\Delta W = s B A$** (by-construction $GL(r)$ FP check `9.41e-14`, exact finite-$(m,n,r)$ Wishart-product ratio-of-means null $\kappa_2^{\text{LoRA-null}} = \frac{r(mn + (m+n)(r+1) + r + 3)}{mnr + 2(m+n+r+1)}$, rank-matched Spectral Surrogate `|Z_base| = 1.000` [6/6], and `C_LoRA_subspace = 1.000` across Vision & Text; `V3` `CORROBORATED`).
4. **Law 4 — Functional Roughness ($\mathcal{D}_{\text{WH}}$, Thm 4b), Per-Head Weakest-Link, Training Dynamics & $O(M d^2)$ Scaling (`C2`, `C3`, `V1`, `V2`, `V4–V6`, `V8`):**
   - **Wiener–Hermite Dirichlet Roughness $\mathcal{D}_{\text{WH}} \ge 1$ (population bound):** Physically measures **functional nonlinearity / decision-boundary roughness**. Under matched `(steps, lr, wd, bs)`, random-label memorizers and 20%/40% partial label-noise models create jagged high-degree boundaries (`D_WH = 1.000` across **ALL 6/6 real vision cells**, **Tiny-Shakespeare Char-GPT**, **ResMLP**, and **`T2_ContSeq`**; partial-noise sweep `2.51 → 4.02 → 4.05`, $\rho = +0.718$). Conversely, when learning rich nonlinear Fourier/syntax circuits from flat initialization (`T1_Z17` `0.130`, `V5` grokking `+0.47/+0.54`, `V6-M3`), `D_WH` rises naturally and is **excluded** from signed structural health gates. `S_struct_res/trf` act as global non-randomness scores (`vs Rand = 1.000`), NOT single-layer Transformer surgical detectors (`T1/T2` pools `0.605 / 0.6275`, `V4` `REFUTED`) or real-vision memorizer detectors (`0.94–0.997`).
   - **Per-Head Weakest-Link Diagnostics:** Pre-declared primaries `attn_qk_E_min` and `attn_vo_E_min` lift `T1_Z17` (`0.870 / 0.970`, paired $p = 0.00195$; `sharp 0.950`, `s4/out 1.000`), `T2_ContSeq` (`HeadVO = 0.925`, `HeadQK = 0.820 < 0.85`), and `Char-GPT HeadVO = 0.880` (`V2` `REFUTED` on honest kill gate `Char-GPT HeadQK = 0.665 < 0.75`).
   - **Training Dynamics Movies (`V5` `PARTIAL`, `V6` `CORROBORATED`):** Under a **100% causal online plateau detector** (`test_acc` self-lead = exact `0.0`), `z_core_l2` leads `test_acc` on $\mathbb{Z}_{17}$ (`+1,536.5`, `10/10`, $p = 0.00195$) and $\mathbb{Z}_{23}$ (`+1,907.5`, `9/10`, $p = 0.00391$) and beats `m1_kappa2` on $\mathbb{Z}_{23}$ ($p = 0.0078$), while single-layer `m1_kappa2` also leads causally (`+1,745 / +1,356`, tying `z_core_l2` on $\mathbb{Z}_{17}$). Movie #2 (`FMNIST ResMLP`, matched recipe) hits `D_WH >= 0.90` at step `40` (`gen_te = 0.839`, `mem_tr = 0.438`, `30×` sample ratio); Movie #3 (`Char-GPT`, strictly signed + first-differenced detrended gate) passes `attn_qk_E_min` (`rho = -1.000`, `rho_diff = -0.887`, $p < 10^{-3}$) and `z_core_l2` (`rho = -0.986`, `rho_diff = -0.517`, $p = 0.004$) while `step`/`param_l2`/`alpha_Hill` vanish under detrending.
   - **$O(M d^2)$ Scalability (`V8` `PARTIAL`):** Multi-output `d_out = 64, K = 16` runs at `d = 512` in **`31.7 ms (50.9 MB)`** and `d = 1024` in **`66.6 ms (116.1 MB)`** on RTX 4080 (scalar `d_out = 1`: `16.7 / 30.8 ms`); Hutch++ err up to `d = 512` is `<= 2.31%`, multi-output `D_WH` err is `1.22%–2.66%` (`F_NL` max mean err `8.82%` at `d = 128` $\to$ `PARTIAL`), CPU slopes are `1.15–1.21`, and all 6 `D_WH` bootstrap 95% CI lows are `>= 1.0`.
5. **Laws 5 & 6 — Concept Purification, Hierarchical $k^* \ge 2$ & Data-Free `Probe-CKA` Gating (`P6–P7`, `V1`, `V9`, `V10`):** Under full-tensor norm matching (`match_all_parameter_norms <= 5.19e-9`, `V10` `CORROBORATED`), `PurifyCore` transfers `+7.5%..+20.8%` on synthetic benchmarks and **`+3.4%` (`p = 0.0137`, Bonferroni-3 `p = 0.0410`, shuffled `+0.2%`) across 100% disjoint real Fashion-MNIST classes (`{0,1,2,4} → {3:Dress, 6:Shirt}`)** (`V1`). Replacing raw weight matching with **Data-Free Canonical-Network `Probe-CKA`** (`< 1e-12` gauge-invariant) unlocks multi-layer $k^* \ge 2$ **Frozen-Core (`FR`)** detection: on `Hier_5L` (`k_emp_FR = 3`), `Probe-CKA` beats Constant `k = 1` by **`+10.6%` ($p = 3.91\times 10^{-3}$)** and `Keep All` by **`+17.7%` ($p = 1.95\times 10^{-3}$)** while rejecting **`80–100%`** of controls (`100%` ortho, `80%` mem; note **Fine-Tuning `FT` peaks monotonically at `Keep All` `k_emp_FT = 3/4`**, `V9` `PARTIAL`); fixed Transformer Pullback/Token-Probe CKA lifts `T2_ContSeq` `Z(1)` to `4.83` (`100%` rej) and `T1_Z17` `Z(1)` to `2.68` (`100%/90%` rej).

</details>

<details>
<summary><strong>Complete v0.2.0 Pre-Registered Scorecard (V1–V10) &amp; Archival v0.1.1 Benchmarks (Click to expand)</strong></summary>

### `v0.2.0` Pre-Registered Verification Scorecard (`results/v2/v2_master_summary.json` — `3 CORROBORATED, 4 PARTIAL, 3 REFUTED`)

| ID | Benchmark & Pre-Registered Gate | Strict Signed Verdict | Headline Verified Numbers (Single Primary Metrics, Pre-Declared Signs) | Honest Failures & Boundaries |
| :--- | :--- | :---: | :--- | :--- |
| **`V1`** | Real Vision (`Fashion-MNIST` & `CIFAR-10` × MLP/ResMLP/ViT, Partial Noise, Disjoint Transfer) | **`PARTIAL`** | **6/6 cells `1.000`** matched-recipe random-label mem via primary `D_WH (Gen<Mem)`; **60k partial noise `0/20/40%`**: `D_WH 2.51 → 4.02 → 4.05` (`0v40 AUC=1.000`, `ρ=+0.718, p=0.003`); **100% disjoint `FMNIST` transfer (`{0,1,2,4}→{3,6}`)**: primary `PurifyCore_k2 = 0.865` vs `Scratch = 0.832` (`+3.4%, p=0.0137, Bonf-3=0.041`, shuf `+0.2%`); `Probe-CKA` rejects `10/10` footwear & `10/10` mem. | `CIFAR-10 ViT` (`n_probes=128<3072`) `VO=0.703, FFN_Pi=0.680, FFN_Q S_trf=0.500`; `CIFAR-10 MLP Q1 l1=0.320/zr_min=0.120`; `FMNIST MLP S_struct=0.000` (`Pi_1=0.060`); `S_struct_res/trf` rate real-vision mem `0.94–0.997` (partial noise `S_res=0.080`); `FMNIST ResMLP stream=0.000`. |
| **`V2`** | Real Text (`Tiny-Shakespeare` 2L Causal `SmallCharGPT`, `d=32, H=2`, `N=10`) | **`REFUTED`** | Val `PPL = 6.75`, `mem_val_ce = 21.37` (`ppl` clamped `e^20`), `min_D_WH = 2.494`, `c=1 vo_E/s4 <= 3.55e-15`, `c=2.7 E_bend = 1.42e-11`, primary `Mem D_WH = 1.000`, `HeadVO_E = 0.880`, `FFN_Pi = 0.940`, `FFN_Q zr_min = 0.960`; fixed-`d=32` ladder (`n=12`): `steps ρ=-0.911`, `head_sharp=-0.762 (holm=0.040)`, `D_WH=-0.713` vs `alpha_Hill=-0.035`. | **Kill trigger:** `HeadQK_E = 0.665 < 0.75` (`p_pair=0.0156`); causal LM mem inversions: `res_rho_tot_sum = 0.070`, `stream = 0.000`, `attn_qk_s4_min = 0.200`, **`S_struct_trf = 0.120`** (ladder `S_struct_trf = -0.168, holm=1.0`). |
| **`V3`** | Real LoRA Adapters (`r ∈ {8, 16, 32}`, Matched-Budget Vision `ResMLP` & Text `Char-GPT`) | **`CORROBORATED`** | By-construction $GL(r)$ FP check `9.41e-14` (raw ratio broke `12.44`); matched-budget converged `H vs M` (`Vision m_tr=1.000`, `Text m_tr=0.971–0.985`): **`eta_F = 1.000` (6/6)**; rank-matched **Spectral Surrogate (`etaDiff<=3.9e-9`)**: **`|Z_base| = 1.000` (6/6)**; same-task split vs genuine Vision & Text Orthogonal-task (`o_ppl=19.7–25.1`) & Mem: **`C_LoRA_subspace = 1.000` (6/6)**; distinct `C_LoRA_global` (`max diff 0.191`). | Honest boundary: 65-class Text `H vs M` `delta_kappa2_null = 0.000` & `|Z_base| = 0.000–0.083` invert even against converged `0.971–0.985` memorizers; Gaussian-null `dk2 = 1.000` is an analytical-null sanity check. |
| **`V4`** | Residual & Transformer Diagnostics (`ResMLP_4Blk`, `T1_Z17` [`wd 0.35v0.02`], `T2_ContSeq`, `N=10`) | **`REFUTED`** | Fail-closed verified; pure within-FFN $D_\ell$ ($P_\ell=I$): `ResMLP 2.1e-14`, `T2 <= 2.8e-14`, `T1 S_trf=3.4e-15, Z_rot<=2.1e-14, E_bend=5.14e-12`; `c=1 vo<=8.0e-15`; `ResMLP/T2` `D_WH/rho/stream = 1.000` (fixing v0.1.1 `0.000`); `T1 qk_s4=1.000`, `HeadQK_E=0.870` (`sharp 0.950`), `HeadVO_E=0.970`, `FFN_Pi=0.990`, `FFN_Q zr_min=0.970`; `T2 HeadVO_E=0.925`; `S_struct` vs Rand `1.000`. | **Kill triggers:** `S_struct_trf` fails single-layer surgical pools (**`T1 0.605, T2 0.6275`**) & `ResMLP 5-pop = 0.8125 < 0.85`; `T2 HeadQK_E = 0.820 < 0.85`, `FFN_Pi = 0.490`, `FFN_Q = 0.580`; **`T1 D_WH = 0.130`** (`17.5×` WD gap); `T1 c=2.7 E_bend = 2.88e-6` (`eps=1e-12`); MC hidden-$P_\ell$ jitter (`2.51–8.33`, G10). |
| **`V5`** | Training Dynamics Movie #1 — **100% Causal** Grokking Detector (`Z_17`, `Z_23`, 40 frames, `N=10`) | **`PARTIAL`** | `10/10` grokked both (`91.4% / 92.6%`); `test_acc` causal self-lead = **exact `0.0`**; **`z_core_l2`** leads `test_acc` causally by **`+1,536.5` (`10/10, p=0.00195`)** on $\mathbb{Z}_{17}$ & **`+1,907.5` (`9/10, p=0.00391`)** on $\mathbb{Z}_{23}$ (beating `param_l2` `-10,620/-3,618` and beating `m1_kappa2` on $\mathbb{Z}_{23}$, `p=0.0078`); matched `q25/q50` `z_core_l2`: `+2,711/+2,803` & `+4,078/+3,767`. | Single-layer control **`m1_kappa2` ALSO leads causally (`+1,745 / +1,356`)**, tying `z_core_l2` on $\mathbb{Z}_{17}$ (`p = 0.438`); causally `m4_E_bend` lags (`-1,447/-2,894`), `Z_align_min` misses (`0/10` & `-2,412`), and `D_WH` rises (`+0.47/+0.54`). |
| **`V6`** | Training Dynamics Movies #2 & #3 (Matched `FMNIST` Bifurcation & Signed/Detrended `Char-GPT`) | **`CORROBORATED`** | Movie #2 (matched `1800@4e-3`, finer early steps): `D_WH` `t_sep = step 40` (final `1.000`; `rho_sum` step `120`); Movie #3 (`PPL 76.4→6.76`, **strictly signed + detrended `rho_diff` gate, zero `abs(rho)`**): **`attn_qk_E_min` (`ρ=-1.000, ρ_diff=-0.887, p<1e-3`)** & **`z_core_l2` (`ρ=-0.986, ρ_diff=-0.517, p=0.004`)** pass while `step`/`param_l2`/`alpha_Hill` vanish (`p_diff >= 0.57`). | Movie #2 at step 40 already has `gen_te=0.839, mem_tr=0.438` (`30×` sample/epoch ratio `60k vs 2k`); 4/6 signed Movie #3 metrics fail (`S_trf -0.479, VO_E +0.582, FFN_Pi +0.184, FFN_Q +0.264`); single `n_probes=64` float32 frame `min_D_WH = 0.859` (means `>= 1.0`). |
| **`V7`** | Ultra-Mini → Medium Width Phase Diagram (`d = 8..256`) | **`REFUTED`** | `V7-A`: element-/row-shuffled controls (`0.710–0.718 / 0.682–0.685 / 0.645–0.646`) reproduce Wishart's exact `d = K` dip (`0.713 / 0.679 / 0.644`); `V7-B`: `FMNIST` `kappa2` climbs `1.65 → 12.34` with **`HTSR alpha_Hill Pi_1 == 0.5000` identically**; `V7-C`: `Char-GPT` `PPL 10.03 → 5.51`, `S_struct_trf 0.39 → 0.99`, **`min_D_WH = 1.410 >= 1.0`**. | **Kill triggers:** `d = K` ratio dip is square-MP denominator curvature (`d_c = [8,8,8]`); on near-linear `FMNIST` (`D_WH = 1.40`), `p_fold` sits below `0.4044`, inverting `S_struct` on `Pi_1` (`0.292 → 0.000`) while `Z_align_min = 1.000`. |
| **`V8`** | $O(M d^2)$ Hutch++ & Batched VJP Scalability (`CUDA d=32..1024 + CPU d=32..512`, `d_out ∈ {1, 64}`) | **`PARTIAL`** | **Multi-output `d_out=64, K=16` (`output_exact=False`):** RTX 4080 `d=256: 19.5 ms`, **`d=512: 31.7 ms (50.9 MB)`**, **`d=1024: 66.6 ms (116.1 MB)`** (scalar: `16.7 / 30.8 ms`); Hutch++ err up to `d=512` **`<= 2.31%`**; multi-out `D_WH` err `1.22%–2.66%`; CPU slopes `1.15–1.21` (CUDA `0.59–0.72` latency-bound); **all 6 `D_WH` 95% CI lows `>= 1.0`** (`d=1024: [1.25, 1.29]`). | Multi-output `d_out=64, K=16` `F_NL` mean rel error reached **`8.82%`** at `d=128` (`> 5%` strict gate); scalar `d_out=1` `0.0000%` is an exact-autograd sanity check. |
| **`V9`** | Hierarchical $k^* \ge 2$ (`Hier_4L/5L`, `u_j=|s_{2j}|-|s_{2j+1}|`, `JB_500k=0.5333`) & Fixed Transformer `Z_core` | **`PARTIAL`** | **Frozen-Core (`FR`):** `Hier_4L k_emp_FR=2` (`Probe-CKA med=2.0`, `vs KeepAll +15.6% p=7.8e-3`, `100%/100%` rej); **`Hier_5L k_emp_FR=3` (`Probe-CKA` beats Constant `k=1` by `+10.6% p=3.91e-3`, `vs KeepAll +17.7%`, `perm p=1e-4`, `100%` ortho / `80%` mem rej)**; `T2` Pullback `Z(1)=4.83` (`100%` rej), `T1` Token-CKA `Z(1)=2.68` (`100%/90%` rej). | **Protocol boundary:** Interior peaks hold **ONLY under Frozen-Core (`FR`)** — **Fine-Tuning (`FT`) peaks monotonically at `Keep All` (`k_emp_FT = 3/4`)**! `Hier_4L` `FR Probe vs k=1` `+6.8%` NS (`p = 0.084`, 2/10 `k=3` seeds); `T1_Z17` `k>=1 = 50% < 70%`; tasks designed post-v0.1.1. |
| **`V10`** | Historical Loose-End & Security Closure (Full-Tensor Norms, CPU, Safe `weights_only=True` CLI) | **`CORROBORATED`** | `match_all_parameter_norms <= 5.19e-9` across all 5 architectures; CPU smoke PASS; **all 5 safe CLI checks** (`diagnose`, `compare`, `benchmark --d-out 64`, `resmlp --n-rot 0` fail-closed, `chargpt --fast`) `rc=0, valid_json=True`. | — |

### Archival `v0.1.1` Summary (`19` Criteria: `2 CORROBORATED, 1 OUTCOME A, 7 PARTIAL, 9 REFUTED`)
- Held-out synthetic 7-pop P5a `S_struct`: **`0.9985` ($d=16$) / `1.0000` ($d=32$)** vs. HTSR `0.701`; 4L/5L interior $\Pi_\ell$ `Z_align_min`: **`1.000`**; 1-bit $r_{\text{bend}}$ jump: **`11.4×–22.0×`** (`P2`, `X1` `CORROBORATED`); 4/7 deep MLP Layer-$k$ LOSO interior peaks (`+3.3%..+9.8%`, $p \le 5.9\times 10^{-3}$), weight-space `Z_core` `97.1%` control rejection vs. `0.0%` for Constant `k=1` (full breakdown in [`PAPER.md`](PAPER.md) §4.1–4.5 & [`AUDIT_LOG.md`](AUDIT_LOG.md) §2–4).

</details>

<details>
<summary><strong>All 10 Publication Figures Gallery (`fig1..10`) (Click to expand)</strong></summary>

| Figure | Description |
| :--- | :--- |
| ![Fig 1](figures/fig1_theory_and_1bit_bifurcation.png) | **Fig 1:** 1-Bit Bottleneck Phase Bifurcation across ReLU, Biased ReLU, GELU, and SiLU (`11.4×–22.0×` $r_{\text{bend}}$ jump). |
| ![Fig 2](figures/fig2_superposition_and_simpson_fix.png) | **Fig 2:** Superposition–HTSR Paradox: Fixed-$K=3d$ sparsity flattening ($\rho = +0.970$), Wachter curve + `C1` kill trigger, and Transformer `PR/d_h` vs. absolute `PR`. |
| ![Fig 3](figures/fig3_continuous_fusion_and_memorizer.png) | **Fig 3:** Null-calibrated `S_struct` (`0.9985 / 1.0000`), complete 14-interface `Z_align_min` (`1.000`), and strict signed $\rho_1 \in \{0.25, 0.45\}$ memorizer stress test. |
| ![Fig 4](figures/fig4_cross_architecture_matrix.png) | **Fig 4:** Cross-architecture symmetry invariance (`10^-15..10^-13`), strict signed detection/memorizer matrix (zero sign-flipping), `PurifyCore` transfer, and right-censored `≥` $\mathbb{Z}_{17}$ speedups. |
| ![Fig 5](figures/fig5_layer_split_depth_law.png) | **Fig 5:** Layer-Split Reset Dynamics (`4/7` LOSO-significant deep MLPs, `3/7` inconclusive, `0/7` Keep All, $P_{\text{null}} = 0.195$). |
| ![Fig 6](figures/fig6_datafree_kstar_prediction.png) | **Fig 6:** Data-free `Z_core` transferability gate vs. Constant `k = 1` & layer-index baselines (`97.1%` vs. `0.0%` control rejection; 10k stratified permutation `within-stratum ρ = +0.165, p_two = 0.0079`). |
| ![Fig 7](figures/fig7_real_data_and_lora.png) | **Fig 7 (`v0.2.0`):** Real Vision (`Fashion-MNIST`, `CIFAR-10` matched-recipe random-label mem + 60k partial noise + 100% disjoint transfer), Real Text (`Tiny-Shakespeare` 2L Char-GPT), and Real LoRA (`r ∈ {8, 16, 32}`, Spectral Surrogate & Vision/Text orthogonal overlap) (`V1–V3`). |
| ![Fig 8](figures/fig8_res_trf_closure.png) | **Fig 8 (`v0.2.0`):** Residual/Transformer diagnostics (`v0.1.1` vs. `v0.2.0` memorizer sign fix & per-head weakest-link `HeadQK/VO`), hierarchical $k^* \ge 2$ `Probe-CKA` (`FR` interior peaks vs. `FT Keep All`), and fixed Transformer `Z_core` (`V4`, `V9`). |
| ![Fig 9](figures/fig9_training_dynamics_movies.png) | **Fig 9 (`v0.2.0`):** Training dynamics movies — **100% causal** $\mathbb{Z}_{17}$ & $\mathbb{Z}_{23}$ grokking online plateau detector (`z_core_l2` vs. `m1_kappa2` / `test_acc = 0`), matched `FMNIST` bifurcation (`step 40`), and strictly signed + detrended (`rho_diff`) `Char-GPT` emergence (`V5–V6`). |
| ![Fig 10](figures/fig10_width_phase_diagram_and_scalability.png) | **Fig 10 (`v0.2.0`):** Width phase diagram (`d = 8..256`) with `elem_shuf`/`row_shuf` controls, exact `HTSR Pi_1 == 0.500` line, real-data `p_fold` boundary, and multi-output `d_out=64, K=16` $O(M d^2)$ scalability up to `d = 1024` (`66.6 ms`, `D_WH` 95% CIs `>= 1.0`) (`V7–V8`). |

</details>

---

## Reproducing Everything

The library, safe `weights_only=True` CLI, and all **`36` unit tests** (`tests/test_suite.py`) run cleanly on **both CUDA and CPU**; full GPU experiment suites were verified on an NVIDIA RTX 4080 (`4183.0s` for `V1–V10`; set `SMR_DATA_DIR` to cache Fashion-MNIST / CIFAR-10 / Tiny-Shakespeare raw downloads outside the repository).

```bash
# 1. Install editable package (with optional matplotlib for figures) and run all 36 unit tests (~20s)
pip install -e ".[figures]"
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Reproduce v0.2.0 GPU suites V1-V10 end-to-end (--run executes training; omit --run to re-aggregate JSONs)
python experiments/v2/run_v2_all.py --run

# 3. Regenerate v0.2.0 figures (fig7..10) & v0.1.1 archival figures (fig1..6)
python scripts/generate_v2_figures.py
python scripts/generate_figures.py

# 4. (Optional) Reproduce archival Stage 3 (C1-C4, X1-X4, P7) & check ported Stage 2 scripts
python experiments/stage2/run_stage2.py --check
python experiments/run_all.py
python experiments/reanalyze_signed_and_baselines.py
```

---

## Citation & License

Released under the [MIT License](LICENSE).

```bibtex
@misc{small_matrix_weight_physics_2026,
  title        = {Small-Matrix Weight Physics: Gauge-Invariant Data-Free Diagnostics, Real-Data Transfer, LoRA Quotients, and Training Dynamics},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source software and technical whitepaper (v0.2.0)},
  note         = {MIT License; includes small\_matrix\_rmt PyTorch package, CLI, and 29-criterion pre-registered audit ledger}
}
```
