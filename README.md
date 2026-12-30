# Small-Matrix Weight Physics (`small-matrix-weight-physics v1.0.0`)

[![Version: 1.0.0](https://img.shields.io/badge/version-1.0.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Tests: 88/88 CPU](https://img.shields.io/badge/tests-88%2F88%20PASS%20(CPU)-brightgreen.svg)](tests/)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER.md)

**A unified, gauge-invariant calculus for diagnosing, instantiating, extracting, composing, and programming latent concepts directly in small neural weight matrices — with zero external data and an unspun 45-criterion falsification ledger (gates specified in code prior to final `N=10` execution; not externally timestamped).**

> **Navigation:** [English Monograph (`PAPER.md`)](PAPER.md) · [中文统一专著 (`PAPER_ZH.md`)](PAPER_ZH.md) · [中文说明 (`README_ZH.md`)](README_ZH.md) · [Unified Audit Ledger (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [Immutable Legacy Archive (`archive/README.md`)](archive/README.md)

> [!NOTE]
> **Attribution / Scope:** The core conjecture and structural design were proposed by the human author. Proofs, experiments, and audit-log entries were generated with AI assistance and are included for reproducibility. The author cannot independently explain every proof step; readers are encouraged to verify via the provided scripts and [`AUDIT_LOG.md`](AUDIT_LOG.md). This repository is a public record of an AI-assisted conjecture → proof → experiment workflow, not a claim of peer-reviewed correctness.

---

## The Unified Paradigm in 15 Seconds

Classic wide-matrix spectral metrics (such as HTSR / WeightWatcher) expect heavy-tailed singular-value spikes, assuming wide layers and one feature per direction. In tiny neural layers (`d ∈ [8, 128]`) and low-rank LoRA adapters (`r ∈ {8, 16, 32}`), packing more concepts into fewer dimensions drives singular spectra **flatter** toward white noise, while continuous/discrete functional gauge symmetries ($\mathcal{G}_{\text{arch}}$) scramble raw weights without altering the computed function.

Release **`v1.0.0`** unifies three previously separate releases — **Part 1** (`small_matrix_rmt v0.2.0`), **Part 2** (`concept_extraction v0.1.0`), and **Part 3** (`concept_instantiation v0.1.0`) — into **one closed-loop paradigm** over the gauge-quotiented parameter manifold $\Theta/\mathcal{G}_{\text{arch}}$:

```text
  [Noise Symmetry G_noise] ──(Thm U1: 0-Face Matching)──┐
                                                        v
  Concept Space C0 = (Gr(r, d_in), k*) ──── I (Forward Instantiation) ────> [theta] in Theta / G_arch
           ^                                                                          |
           |  Delta_rev = (delta_sub, delta_cone, delta_func)             Diagnose: M1-M4, D_WH,
           |                                                              LoRA GL(r), Probe-CKA,
   ETF Outline Core (+) Aligned ResidualScratchpad                        Output-PCA Hutch++ VJP
   DirectSum_2r | ETF-Comp (Welch) | LoRA TSV-Polar                                   |
           ^                                                                          v
           └──────────────── E (Reverse Extraction & Localization) <──────────────────┘
                 GrassmannCore-ProjMean | Zero-Diag Gram | PR-CondRepCore
```

### Clean 4-Subpackage Architecture (`small_matrix_rmt v1.0.0`, Zero Duplication)

All legacy `_compat.py` and `_ce_compat.py` duplication has been removed (`88/88` CPU unit tests PASS: `36` Part 1 + `20` Part 2 + `18` Part 3 + `14` `v1.0.0`). Backward-compatible thin shims `concept_extraction` and `concept_instantiation` re-export directly from `small_matrix_rmt.{extraction,instantiation}` with identity semantics.

| Submodule | Role in Unified Calculus | Key Public APIs |
| :--- | :--- | :--- |
| **`small_matrix_rmt.diagnostics`** *(+ top-level Part 1 modules)* | Gauge-quotiented data-free diagnostics ($\Theta/\mathcal{G}_{\text{arch}}$), LoRA $GL(r)$, `Probe-CKA`, & $O(M d^2)$ scalability | `diagnose_model`, `diagnose_resmlp`, `diagnose_transformer`, `diagnose_lora_adapter`, `compute_probe_cka_overlap`, `fast_vjp_m4_bending` (`independent_sketch=True`, Cor. U3.1) |
| **`small_matrix_rmt.instantiation`** *(shim: `concept_instantiation`)* | Forward instantiation ($\mathcal{I}$), effective windows $\mathcal{W}_{\text{eff}}$, 0-bit `ETF` seeds, **Theorem U1** 1-bit quotients & round-trip defect | `select_onebit_quotient`, `median_sign_1bit_target`, `pairwise_rank_1bit_targets`, `angular_sector_1bit_target` (`mode="chirality"`), `cyclic_parity_1bit_target`, `build_geometry_core`, `compute_round_trip_defect` |
| **`small_matrix_rmt.extraction`** *(shim: `concept_extraction`)* | Post-hoc reverse extraction ($\mathcal{E}$), Voiculescu bulk null, Zero-Diag Gram gates, depth localization & Welch composition | `grassmann_proj_mean`, `grassmann_spec_gram`, `zero_diag_off_gram_overlap`, `zero_diag_trace_gram_overlap`, `pr_cond_repcore_localize`, `compose_direct_sum_2r`, `compose_grassmann_etf`, `ProjectedTrunkMLP` |
| **`small_matrix_rmt.programming`** | Closed-loop weight-space programming (`ETF Outline ⊕ Aligned ResidualScratchpad`, **Theorem U3**) & LoRA `TSV-Polar` fusion | `ConceptCore`, `LayerResidualBypass`, `ResidualScratchpad`, `OutlineScratchpadModel`, `MultiModelOutlineScratchpad`, `ConceptProgram`, `compile_program`, `compile_multimodel_outline_scratchpad`, `compose_lora_tsv_polar`, `verify_round_trip` |

---

## 3-Tier Epistemic Stratification (45-Criterion Ledger)

Every historical verdict across Parts 1–3 (`41` criteria: `6 CORROBORATED`, `1 OUTCOME_A`, `18 PARTIAL`, `16 REFUTED`) is preserved **verbatim** with zero retroactive editing, zero sign-flipping, and `29/29` SHA-256 verified JSON digests ([`AUDIT_LOG.md`](AUDIT_LOG.md)). The `4` unified `v1.0.0` GPU suites (`U1`–`U4`, gates specified in code prior to final `N = 10` execution; not externally timestamped; `3,431.96s` on RTX 4080, strict two-sided `p₂` + Holm–Bonferroni) scored **`2 CORROBORATED` (`U2`, `U3`), `1 PARTIAL` (`U1`), and `1 REFUTED` (`U4`)** — bringing the **45-criterion combined ledger** to **`8 CORROBORATED`, `1 OUTCOME_A`, `19 PARTIAL`, `17 REFUTED`** (**`8` Tier 1, `34` Tier 2, `3` Tier 3**).

| Epistemic Tier | What Belongs Here | Headline Status & Verified Evidence |
| :--- | :--- | :--- |
| **Tier 1 — Strict Conclusions** | Proven theorems (`Thm 1a–1b`, `Thm 3a–3f`, `Thm 4b`, Part 2 `Thm 1a–1c, 2a–2e, 3a–3b, 4a–4d`, Part 3 `Thm 1a–1b, 4b`, unified `Thm U1–U3` & `Cor. U3.1`) + strict `CORROBORATED` primary suites (`8` total: `6` historical + **`U2`**, **`U3`**). | **6 historical `CORROBORATED`:** `P1_S2_P2` (1-bit $r_{\text{bend}}$ `11.41×/15.69×`), `P1_S3_X1` (cross-activation `18.8–22.0×`, signed `1.000`), `P1_V2_V3` (LoRA $GL(r) \le 9.41\times 10^{-14}$, Spectral Surrogate `|Z_base|=1.000` 6/6, `C_LoRA_subspace=1.000` 6/6), `P1_V2_V6` (FMNIST `D_WH` sep `step 40`; detrended Char-GPT `attn_qk_E_min` $\rho_{\text{diff}}=-0.887$ & `z_core_l2` `-0.517`), `P1_V2_V10` (full-tensor norm match `≤ 5.19e-9`, safe `weights_only=True` CLI), `P2_P3` (`10/10` LOSO depth ladder `k*=1→2→3`).<br>**`2` new `v1.0.0` `CORROBORATED`:** **`U2`** (Holm `17/17 < 0.05`, `p_holm=0.0332`: 8-moat `DiamondMoat-D2` `ETF+SP = 0.7127` Clean / `0.7041` Nuis beats all 6 rivals incl. apples-to-apples `M=1` `0.6722 / 0.6120`; **genuine `G=6` re-extraction + Procrustes loop** keeps residual drift `0.1733` vs unaligned `1.4367` [`FR_res 0.7599 vs 0.4766`, `+28.33%`]) & **`U3`** (`U3a` closes `V8`: `K=32` matched `Haar32 → PCA32` cuts `F_NL` `4.92%→0.70%` [`7.04×`, `d=32`] / `4.51%→2.41%` [`1.87×`, `d=128`], `M_pop=8192` err `10.22–11.34%`, `d=1024 73.71 ms`, `6/6` CIs `≥ 1.0`; `U3b` closes Part 3 D#1/#2 + Bugfix #2: `X_few` `ETF=0.9596`, `rho_6pt=+0.9534` & non-constructed `rho_4pt=+0.9036`, matched `d_aux=4` Leap-4 `1Bit_4D=0.8525`). |
| **Tier 2 — Empirical Regularities & Physical Boundary Laws** | `34` criteria (`32` historical + **`U1` `PARTIAL`** + **`U4` `REFUTED`**) establishing reproducible empirical laws and **genuine physical/impossibility boundaries** (never hidden!). | • **Superposition Flattening & Square-MP Curvature (`C1`, `V7`):** Fixed-$K=3d$ sparsity flattens $\kappa_2$ ($\rho=+0.862/+0.970$); `d=K` Wishart dip (`0.713/0.679/0.644`) is reproduced identically by `elem_shuf`/`row_shuf` (`0.710–0.718`).<br>• **`Prop 4` / Rank Ceiling (`P1_S3_C2`):** Full-rank $r = d_{\text{in}}$ empties $\mathcal{S}_0^\perp$, collapsing multi-model subspace extraction ($\hat{r}=0$).<br>• **`V2` Soft-Attention `HeadQK` & `V4` Global `S_struct_trf`:** Causal Char-GPT `HeadQK = 0.665 < 0.75` (`T2`: `0.820`); `S_struct_trf` is a global non-randomness score (`vs Rand = 1.000`), failing surgical pools (`0.605 / 0.6275`), real-vision memorizers (`0.070–0.188`), and fixed-$d$ PPL ladders (`-0.168`).<br>• **`V5` Single-Layer Grokking Tie:** `z_core_l2` leads `test_acc` causally (`+1,536.5 / +1,907.5` steps), beating `m1_kappa2` on $\mathbb{Z}_{23}$ ($p=0.0078$) while tying on $\mathbb{Z}_{17}$ ($p=0.438$).<br>• **`V7` Near-Linear `p_fold` & `HTSR Pi_1 == 0.5000`:** On near-linear FMNIST MLPs (`D_WH=1.40`, `F_NL < 0.4044`), `S_struct` inverts (`0.000`; use `m3_Z_align_min = 1.000`), while `HTSR alpha_Hill Pi_1` stays identically `0.5000` across `d=8..256`.<br>• **`V9` Protocol Dichotomy:** Interior depth peaks (`k*=2, 3`) and `Probe-CKA` gains (`+10.64%` on `Hier_5L`) hold strictly under **Frozen-Core (`FR`)**; **Fine-Tuning (`FT`)** rises monotonically to `Keep All`.<br>• **Algebraic Impossibility Walls:** Radial `RMSNorm` ceiling (`0.504` vs unnorm `0.958`, `P3_P2` / Thm U1); ReLU `b=-1` collapse (`sparse_k1` `0.8024→0.5389` at `ρ=1.5`; `dense_kM` `0.6507→0.5886` at `ρ=1.0`, `0.5878→0.5594` at `ρ=1.5`) & $\rho>2$ wall (`P2_P6` / Thm U2); unpaired $\mathbb{Z}_{17}$ DFT multiplicity (`AUROC=0.3333`, `p₂=0.4286`, `P3_P6(6c)`); `WD_Only (wd=2.0)` $\mathbb{Z}_{23}$ dominance (`0.7189 vs 0.4368`, `P3_P3(3b)`); Leap-4 saddle wall (`P2_P3`, `P3_P1`).<br>• **`v1.0.0` `U1` (`PARTIAL`) & `U4` (`REFUTED`) Boundaries:** **`U1`** (`5/5` symmetry-center groups PASS `ov_U0=0.983–0.996`; **4D `PhaseRot_SO2`** rivals `mse_4d=0.1159 / huber_4d=0.1026` crushed by `chirality=0.9848`; **`NoisyFace_10pct`** `sign_zero=0.9642`; **`PerSampleShift`** confirms global-shift scope as `median_sign` collapses to `0.4514/0.2973`; clean unbiased ReLU radial `0.7976` vs `ResMLP 0.9269`). **`U4` (`REFUTED` — honest real-data limits!):** `U4a` source-only PCA + localized `ConceptProgram` (`0.8427`, `fw_rej=100%, mem_rej=100%`) beats `MSE` (`0.7992/0.8025`) & `Scratch` (`0.8234`), yet **non-degenerate wrong-threshold 1-bit rivals (`0.8459/0.8467`) tie it (`p₂=0.910/0.922`)**; `U4b` LoRA `r=16` passes `GL(16)=3.77e-14`, `|Z_base|=1.0000`, `C_LoRA=1.0000`, and `TSV_ETF_Polar (34.92)` beats untuned `TaskArith λ=1.0 (52.76, p_holm=0.0195)`, yet **disjoint-`val_tune` tuned `TaskArith λ*=0.50 (35.66)` & `NaiveAvg (35.67)` tie `TSV_ETF_Polar` (`p₂=0.375`)**. |
| **Tier 3 — Immutable Archive** | `3` superseded Stage-2 criteria (`P1_S2_P1`, `P1_S2_P4`, `P1_S2_P5a`), retired `_compat.py`/`_ce_compat.py` shims, Stage-2a bug runs, and all verbatim predecessor releases. | Preserved bit-for-bit in [`archive/README.md`](archive/README.md): **`6`** legacy EN+ZH papers, **`3`** legacy audit ledgers, **`17`** archived Part 2/3 JSONs (`17/17` SHA-256 exact) + **`12`** in-place Part 1 JSONs (`results/`, `29/29` verified). |

---

## Install & 30-Second CPU-Verified Quickstart

Requires Python `3.9+`, `torch>=2.0`, `numpy>=1.22`, `scipy>=1.9`, and `setuptools>=77.0.3` (PEP 639). Works cleanly on **both CUDA and CPU** (`88/88` CPU tests pass).

```bash
pip install -e .
# Optional: include matplotlib for regenerating publication figures
pip install -e ".[figures]"
```

### Python API (All 4 Unified Submodules — Live-Verified CPU Outputs)

```python
import numpy as np
import torch
import torch.nn as nn
import small_matrix_rmt as smr
import concept_extraction as ce      # thin zero-duplication shim -> smr.extraction
import concept_instantiation as ci   # thin zero-duplication shim -> smr.instantiation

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
# -> Quotient[R2H_Mult]:       sign_zero             | R_plus_mult         | feasible= True
# -> Quotient[Shift_c1.5]:     median_sign           | R_pos_affine_sym    | feasible= True
# -> Quotient[AddShift_Mono]:  pairwise_rank         | Diff_plus_R         | feasible= True
# -> Quotient[PhaseRot_SO2]:   angular_sector_1bit   | SO2_radial_scale    | feasible= True
# -> Quotient[Cyclic_Wrap2pi]: cyclic_parity_1bit    | Z_p_cyclic          | feasible= True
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
# -> quotient: 'median_sign', kappa2_sub: 1.0, mu_dead: 0.0, delta_cone: 0.0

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
# -> compile_mode: 'outline_scratchpad', quotient: 'median_sign', core_kappa2: 1.0, core_mu_dead: 0.0, core_depth_k: 2, has_scratchpad: True

# 7. benchmark — O(M d^2) Hutch++ & Cor. U3.1 Output-PCA Stiefel VJP scaling
small-matrix-rmt benchmark --widths 32 64 128 --d-out 64 --device cpu --n-probes 64 --n-vjp-dirs 32
# Scalability Benchmark | device=cpu | dtype=torch.float32
#  width |  k2_method |    k2_ms |   k2_err |    m4_ms |    r_pr |      MB
# ----------------------------------------------------------------------
#     32 |      exact |     0.29 |   0.0015 |    38.04 |   14.31 |       -
#     64 |      exact |     0.05 |   0.0192 |     6.52 |   30.54 |       -
#    128 |    hutchpp |     0.52 |   0.0044 |     9.35 |   57.22 |       -
```

*(Note: `compose --mode direct_sum_2r --d-out 16` returned `w_comp_shape: [16, 32], kappa2: 3.8092, rho_relu: 1.0` on the same two synthetic checkpoints.)*

---

## Unified `v1.0.0` Publication Figures (`fig1`–`fig8`)

| Figure | File | Core Scientific Story |
| :--- | :--- | :--- |
| **Fig 1** | [`figures/fig1_unified_closed_loop_and_gauge.png`](figures/fig1_unified_closed_loop_and_gauge.png) | Unified $\Theta/\mathcal{G} \leftrightarrow \mathcal{I} \leftrightarrow \mathcal{E} \leftrightarrow \oplus_{\text{ETF}}$ schematic, machine-precision invariance (`≤ 5.1e-12`) across all 5 architectures, and `D_WH (Gen < Mem) = 1.000` unification alongside honest `S_struct_trf` limits. |
| **Fig 2** | [`figures/fig2_u1_symmetry_center_matching.png`](figures/fig2_u1_symmetry_center_matching.png) | **Theorem U1 (`U1` `PARTIAL`):** `9×7` symmetry-center heatmap (`7` core + `PerSampleShift` + `NoisyFace_10pct`), 4D `PhaseRot` rivals (`0.1159/0.1026`), `PerSampleShift` scope limit (`0.4514`), `NoisyFace_10pct` (`0.9642`), & radial impossibility (`0.5027` vs `0.7976/0.9269`). |
| **Fig 3** | [`figures/fig3_extraction_identifiability_and_depth.png`](figures/fig3_extraction_identifiability_and_depth.png) | Reverse extraction $\mathcal{E}$ (`ProjMean` `+37.6%` vs `SVD-Proj`, `SpecGram` `0/10` at $\gamma=1.86$), Voiculescu $\lambda_+^{\text{free}}$ & `Zero-Diag Gram`, and `D=1,2,3` LOSO depth ladder (`k*=1→2→3`). |
| **Fig 4** | [`figures/fig4_u2_outline_scratchpad_wall_breaker.png`](figures/fig4_u2_outline_scratchpad_wall_breaker.png) | **Theorem U3 (`U2` `CORROBORATED`):** Breaking the 8-moat `DiamondMoat-D2` wall (incl. `M=1` `0.6722/0.6120`, `32-D` Scratch) + **genuine `G=6` Procrustes re-extraction** (`0.1733` vs `1.4367`, `FR_res 0.7599` vs `0.4766`). |
| **Fig 5** | [`figures/fig5_capacity_dichotomy_and_welch_etf.png`](figures/fig5_capacity_dichotomy_and_welch_etf.png) | **Theorem U2:** Three-zone crossover (`Zone A → B → C`), `ETF-Comp` Welch bound attainment vs. `Iso-C`/`RandOrtho`/`NaiveTA`, and ReLU `b=-1` / `1-1/ρ` MMSE bounds (`ℓ₁` basis pursuit exact vs unclassified `0.35–1.0` band). |
| **Fig 6** | [`figures/fig6_u3_vjp_scalability_and_closures.png`](figures/fig6_u3_vjp_scalability_and_closures.png) | **Corollary U3.1 (`U3a`)** `Haar16 → Haar32 → PCA32` decomposition (`7.04×/1.87×` method gain, `M_pop=8192`, `d=1024 73.71 ms`), plus **`U3b`** `X_few` `ETF`, `rho_6pt=+0.9534` / `rho_4pt=+0.9036`, & Leap-4 closures. |
| **Fig 7** | [`figures/fig7_u4_real_data_concept_programs.png`](figures/fig7_u4_real_data_concept_programs.png) | **End-to-End Real Data (`U4` `REFUTED`):** Source-only PCA FMNIST (`R2H_Mult: sign_zero`, `AddShift_Pos: median_sign`; `Localized 0.8427` vs wrong-threshold 1-bit `0.8459/0.8467` tie, `fw=100%, mem=100%`), & Shakespeare LoRA `r=16` (`TSV_ETF_Polar 34.92` vs tuned `TaskArith 35.66` & `NaiveAvg 35.67`). |
| **Fig 8** | [`figures/fig8_dynamics_multigen_and_ecology_roadmap.png`](figures/fig8_dynamics_multigen_and_ecology_roadmap.png) | Causal grokking lead-time (`V5`), detrended Char-GPT dynamics (`V6`), scarce-data `G=6` contraction (`P3_P5`), and **Conjecture U4** 3-phase concept ecology roadmap. |

---

## Reproducing Everything

- **Run all `88` CPU unit tests (`~42s`, zero GPU required):**
  ```bash
  CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p "test_*.py" -v
  ```
  Covers `36` Part 1 (`tests/test_suite.py`) + `20` Part 2 (`tests/test_extraction.py`) + `18` Part 3 (`tests/test_instantiation.py`) + `14` `v1.0.0` (`tests/test_programming_v1.py`).
- **Verify all `29/29` immutable legacy JSON SHA-256 digests:** Listed in full in [`AUDIT_LOG.md`](AUDIT_LOG.md) §3 and [`archive/README.md`](archive/README.md).
- **Unified `v1.0.0` GPU Suite (`U1`–`U4`):** `python experiments/v3_unified/run_u_all.py` (`3,431.96s` / `57.2 min` on NVIDIA GeForce RTX 4080; `5/5` strictly finite JSONs SHA-256 verified under `results/v3_unified/` in [`AUDIT_LOG.md`](AUDIT_LOG.md) §5).
- **Legacy `v0.2.0` GPU Suite (`V1`–`V10`):** `python experiments/v2/run_v2_all.py --run` (`4,183.0s` on RTX 4080; omit `--run` to re-aggregate immutable `results/v2/*.json`).

---

## Citation & License

Released under the [MIT License](LICENSE).

```bibtex
@misc{small_matrix_weight_physics_v100_2026,
  title        = {Small-Matrix Weight Physics: A Unified Closed-Loop Calculus for Gauge-Invariant Diagnostics, Concept Extraction, Forward Instantiation, and Weight-Space Programming},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source software and unified monograph (v1.0.0)},
  note         = {MIT License; includes small\_matrix\_rmt v1.0.0, immutable legacy archive, and 45-criterion falsification ledger}
}
```
