# Immutable Legacy Archive & Provenance Index (`archive/`)

This directory preserves the **bit-for-bit verbatim** historical record of all three predecessor releases merged into `small-matrix-weight-physics v1.0.0`:

- **Part 1 (`small-matrix-weight-physics v0.2.0`):** State space, gauge quotient diagnostics, LoRA, dynamics, phase diagram, and scalability.
- **Part 2 (`concept-extraction v0.1.0`):** Post-hoc concept extraction, identifiability, depth localization, and Welch/ETF composition.
- **Part 3 (`concept-instantiation v0.1.0`):** Concept instantiation windows, 1-bit scale-quotient seeds, multi-generation contraction, and reversible closed-loop theory.

> **Archival Policy:** Every file in `papers_legacy/`, `ledgers_legacy/`, and `results_legacy/` is an unmodified, read-only verbatim copy. Every historical `CORROBORATED`, `PARTIAL`, `OUTCOME_A`, and `REFUTED` verdict, kill trigger, bug disclosure, and negative result is preserved intact with **zero retroactive editing and zero cherry-picking**.

---

## Directory Layout (`27` Files Total)

```text
archive/
├── README.md                                  (this index)
├── papers_legacy/                             (6 verbatim legacy papers, EN + ZH)
├── ledgers_legacy/                            (3 verbatim legacy audit logs)
└── results_legacy/
    ├── part2_extraction/
    │   ├── stage2a/                           (6 immutable Stage 2a JSONs)
    │   └── stage2b/                           (4 immutable Stage 2b JSONs)
    └── part3_instantiation/                   (7 immutable Stage 2 JSONs)
```

Part 1's `12` immutable JSON artifacts remain in place under [`../results/`](../results/) and are indexed with read-only pointers below (no redundant duplication inside the repository).

---

## 1. Archived Legacy Papers (`papers_legacy/`, 6 Files)

| File | Source Release | Bytes | SHA-256 Digest |
| :--- | :--- | ---: | :--- |
| [`papers_legacy/part1_v020_PAPER.md`](papers_legacy/part1_v020_PAPER.md) | Part 1 `v0.2.0` (EN) | `153,392` | `f69b18c93358447f9e4603c1f1d9b581e081980e01027829626bbe259d957935` |
| [`papers_legacy/part1_v020_PAPER_ZH.md`](papers_legacy/part1_v020_PAPER_ZH.md) | Part 1 `v0.2.0` (ZH) | `147,452` | `fead4ce529794e1d039476675764c1bf9f393fb9afdb42db393653ac14cda332` |
| [`papers_legacy/part2_extraction_v010_PAPER.md`](papers_legacy/part2_extraction_v010_PAPER.md) | Part 2 `v0.1.0` (EN) | `75,280` | `5b3ac388fb38b955400fb63b370560cfb96f51ffe9abc9b1bf66c5641de65d3c` |
| [`papers_legacy/part2_extraction_v010_PAPER_ZH.md`](papers_legacy/part2_extraction_v010_PAPER_ZH.md) | Part 2 `v0.1.0` (ZH) | `44,272` | `01d569fec2462dad4ff66baea6e0d31119b1dca50adc3b6198cf7f4af21664bd` |
| [`papers_legacy/part3_instantiation_v010_PAPER.md`](papers_legacy/part3_instantiation_v010_PAPER.md) | Part 3 `v0.1.0` (EN) | `83,211` | `1a911456f30757c1189a459cbec3d96cdfe183e33675b4a67e9aa8be7c269f8c` |
| [`papers_legacy/part3_instantiation_v010_PAPER_ZH.md`](papers_legacy/part3_instantiation_v010_PAPER_ZH.md) | Part 3 `v0.1.0` (ZH) | `68,820` | `e24ef8361900cfee13debaaab590e620a983d73dac1120b0bc63084ddc9a2e1c` |

## 2. Archived Legacy Audit Ledgers (`ledgers_legacy/`, 3 Files)

| File | Source Release | Bytes | SHA-256 Digest | Historical Tally |
| :--- | :--- | ---: | :--- | :--- |
| [`ledgers_legacy/part1_v020_AUDIT_LOG.md`](ledgers_legacy/part1_v020_AUDIT_LOG.md) | Part 1 `v0.2.0` | `46,595` | `a2fe19b9609fe92e15862f88db273a9723d89ed58eb174b0388b08040b825b40` | `29` criteria: `5 CORROBORATED`, `1 OUTCOME_A`, `11 PARTIAL`, `12 REFUTED` |
| [`ledgers_legacy/part2_extraction_v010_AUDIT_LOG.md`](ledgers_legacy/part2_extraction_v010_AUDIT_LOG.md) | Part 2 `v0.1.0` | `33,680` | `083c0a37b8cb9f346e5dee4ce7d32335199b74c4184f65eff1f7af2c1131fa01` | Stage 2a: `1 CORR / 1 PART / 4 REF`; Stage 2b: `P1b REF / P2b PART / P5b REF` |
| [`ledgers_legacy/part3_instantiation_v010_AUDIT_LOG.md`](ledgers_legacy/part3_instantiation_v010_AUDIT_LOG.md) | Part 3 `v0.1.0` | `32,214` | `730c288164dd0a141b661c3e172c382ba30b31690cd6f8072f85040150225b55` | `6` criteria: `0` kill triggers, `6/6 PARTIAL` |

---

## 3. Verified Immutable JSON Artifacts (`results_legacy/`, 17/17 SHA-256 Matches)

Every artifact below was copied bit-for-bit, verified strictly finite (`allow_nan=False`, `0` `NaN`/`Inf` entries), and matched (`17/17` exact 64-hex equality) against the SHA-256 digest recorded in its corresponding legacy audit ledger.

### 3.1 Part 2 Stage 2a (`results_legacy/part2_extraction/stage2a/`, 6 Files)

| Artifact | Bytes | SHA-256 Digest | Ledger Check |
| :--- | ---: | :--- | :---: |
| [`p1_extraction.json`](results_legacy/part2_extraction/stage2a/p1_extraction.json) | `231,854` | `78e280d25b861333caccd4de6af4deab9976380d537a6042f7705ff7c659b8db` | **EXACT** |
| [`p2_identifiability.json`](results_legacy/part2_extraction/stage2a/p2_identifiability.json) | `18,535` | `f808cc89dba110017316c79437eae27862d66acd143ff53a840c9bfb6487d3d6` | **EXACT** |
| [`p34_depth_hierarchy.json`](results_legacy/part2_extraction/stage2a/p34_depth_hierarchy.json) | `76,622` | `89cd7aacaa18a2a50e47988be4531592b4d05b85ccb430d45328ffdf1d1b2474` | **EXACT** |
| [`p5_repcore.json`](results_legacy/part2_extraction/stage2a/p5_repcore.json) | `29,855` | `77d047f31a0a0be2c86aca843b3ddd1e5f73758fe33bd047916add6ddb10d6c8` | **EXACT** |
| [`p6_composition.json`](results_legacy/part2_extraction/stage2a/p6_composition.json) | `231,761` | `cd6b7038a2a723c3f9d8882dca9f2c20e3d37c930ad6a29006de3dc0491375d7` | **EXACT** |
| [`stage2_scorecard.json`](results_legacy/part2_extraction/stage2a/stage2_scorecard.json) | `34,041` | `6712b1bc70c1d54b6a5da797fe35ddd6077a7ef46a8e5401e850d984a6820043` | **EXACT** |

### 3.2 Part 2 Stage 2b (`results_legacy/part2_extraction/stage2b/`, 4 Files)

| Artifact | Bytes | SHA-256 Digest | Ledger Check |
| :--- | ---: | :--- | :---: |
| [`stage2b_p1b.json`](results_legacy/part2_extraction/stage2b/stage2b_p1b.json) | `49,780` | `9ef369cfdc365b25f2c6d64dbbc42bdc9dc927ff4d48e2c4ed09f1272aa62e8e` | **EXACT** |
| [`stage2b_p2b.json`](results_legacy/part2_extraction/stage2b/stage2b_p2b.json) | `4,861` | `01d1dc7270d1eb3197444a862fec833c8bc575700e4ba9c39fd0df8932a564a3` | **EXACT** |
| [`stage2b_p5b.json`](results_legacy/part2_extraction/stage2b/stage2b_p5b.json) | `29,486` | `c14c6ece57d1a5766d6ba3d6aa6be6bc50e94d30520229a7a0bb804babab5c56` | **EXACT** |
| [`stage2b_scorecard.json`](results_legacy/part2_extraction/stage2b/stage2b_scorecard.json) | `1,912` | `596163dddda220ff63314d498c25ba0ab8e7d4347233decde812cf8b7e8abd0b` | **EXACT** |

### 3.3 Part 3 Stage 2 (`results_legacy/part3_instantiation/`, 7 Files)

| Artifact | Bytes | SHA-256 Digest | Ledger Check |
| :--- | ---: | :--- | :---: |
| [`p1_window.json`](results_legacy/part3_instantiation/p1_window.json) | `140,416` | `d9ba75c1201679221ad2b07653cf4c9d5137d980df6352d7b024b2b929943642` | **EXACT** |
| [`p2_onebit_quotient.json`](results_legacy/part3_instantiation/p2_onebit_quotient.json) | `548,249` | `8b687491264e100894b7100f0d9bf7cf3d0faa87192f0b88173114e7a508b6e2` | **EXACT** |
| [`p3_onebit_curriculum.json`](results_legacy/part3_instantiation/p3_onebit_curriculum.json) | `72,350` | `322eea58c0afb0a39ede66756fa236cc1a4208f155da7afe75e2271bd290bc99` | **EXACT** |
| [`p4_reinst_geometry.json`](results_legacy/part3_instantiation/p4_reinst_geometry.json) | `141,382` | `5662cac4e66b5f2bd0062dc23503e5f8264b4bfbd3f4d4602ba619a50873388d` | **EXACT** |
| [`p5_multigen_loop.json`](results_legacy/part3_instantiation/p5_multigen_loop.json) | `414,123` | `977fc4243cef66b778906fd757e278927e064c00c17940bb17594c20024e847c` | **EXACT** |
| [`p6_reversibility.json`](results_legacy/part3_instantiation/p6_reversibility.json) | `115,306` | `ecfd8dc890e2d55c8c3d118e5e629fb1d8befc5d16e1edf89094ab280ed4d924` | **EXACT** |
| [`stage2_scorecard.json`](results_legacy/part3_instantiation/stage2_scorecard.json) | `8,394` | `1b0985579de7dbfd3d6a8a3f69dabc23ea19e4545aaaeada1db4a74ffa0e45ca` | **EXACT** |

### 3.4 Part 1 In-Place Immutable Results Pointers (`../results/`, 12 Files)

Part 1 (`v0.1.1` / `v0.2.0`) raw JSON outputs remain at their original paths inside `results/` so existing scripts and references stay valid:

| In-Place Path | Bytes | SHA-256 Digest |
| :--- | ---: | :--- |
| [`../results/exp1_loopholes.json`](../results/exp1_loopholes.json) | `320,790` | `e5f1a18edd91147bf7c7e8dbe19013a64a177bfe496d75a76bcef0de69e55896` |
| [`../results/exp2_cross_arch.json`](../results/exp2_cross_arch.json) | `99,436` | `c951e954e860a3a2180bacf313f28fabda0d657effeef15bc78d520c6ebfc0c6` |
| [`../results/exp3_layer_split.json`](../results/exp3_layer_split.json) | `78,063` | `d8a0db2983dcf1fbef4f1689dd4a95aef661cb56bc2efd1ff94fdc3133eed2de` |
| [`../results/master_summary.json`](../results/master_summary.json) | `28,046` | `5b5cf4e805fba8239a8cc42feaed76fb7a20ac33c737717afc781fde9ba1391b` |
| [`../results/signed_audit_addendum.json`](../results/signed_audit_addendum.json) | `308,012` | `3e4993dd263c708c1e88366f3a50d9bc4b7611b215b31fc358d8d6536c5089bc` |
| [`../results/stage2_baseline_scorecard.json`](../results/stage2_baseline_scorecard.json) | `75,796` | `a802a977208bf33ca53f1547a7583bc747c8889fd620b9430a997143263a479c` |
| [`../results/v2/dynamics_movies.json`](../results/v2/dynamics_movies.json) | `149,007` | `175f1c315fcb9c7a77666c6a9ef4a8036399dfea0be369938cd563298dbf8741` |
| [`../results/v2/exp_v2_1_vision_lora.json`](../results/v2/exp_v2_1_vision_lora.json) | `142,819` | `6b123bd5a66c1d1bc0ed083cbe939277f13c46129576e5cc8bfa419a71d53374` |
| [`../results/v2/exp_v2_2_gpt_dynamics.json`](../results/v2/exp_v2_2_gpt_dynamics.json) | `144,282` | `943611f57fc89f11d32ef82d7947b98b5b67b9afb511549b800b12f06bd7a055` |
| [`../results/v2/exp_v2_3_phase_scalability.json`](../results/v2/exp_v2_3_phase_scalability.json) | `54,781` | `363f13c63db3a1f858da7ca63ab297a7463eac1c2ef4102569c71fb16e7feb65` |
| [`../results/v2/exp_v2_4_closure_hier.json`](../results/v2/exp_v2_4_closure_hier.json) | `64,219` | `881458d2e77ca3135fa3c8326779d96afc01f30c346859f4c062ff0465393a2c` |
| [`../results/v2/v2_master_summary.json`](../results/v2/v2_master_summary.json) | `8,018` | `f5efce9761e89ab282d85b300c81355bb161dee6af345cfaba296879f5857fc6` |

---

## 4. Complete Index of Pruned, Superseded & Bounded Legacy Techniques

To keep the `v1.0.0` front-line API sharp without erasing failed ideas, every retired heuristic, superseded baseline, fixed bug, and negative boundary condition from Parts 1–3 is cataloged below (zero cherry-picking):

### 4.1 Retired Duplication & Compatibility Shims
- **Part 2 `concept_extraction/_compat.py`** and **Part 3 `concept_instantiation/_ce_compat.py`:** Duplicated MIT copies of `SmallMLP`, `SmallResMLP`, `SmallTransformer`, gauge helpers, and extraction operators used when Parts 2 and 3 shipped separately. Removed from the unified core; `concept_extraction` and `concept_instantiation` are now thin zero-duplication re-exports over `small_matrix_rmt.{extraction,instantiation}`.

### 4.2 Part 1 (`v0.1.x` / `v0.2.0`) Retired, Superseded & Strictly Bounded Methods
- **`legacy_table2_score` / hard `Z_rot_energy > 2` gate (`P5a`):** Missed ultra-isotropic `d=32 mixed_deg23` (`10/10` FN); superseded by continuous `S_struct`.
- **Non-fail-closed partial-pillar `S_struct` (`v0.1.0` ResMLP `0.210`):** Replaced in `v0.1.1+` by strict fail-closed `S_struct = None` when required pillars are missing.
- **`Z_align_max` multi-layer score (`Stage 2 → C3/X2`):** Masked broken interior layers (`0.330` on `L5_relu Pi2`); superseded by weakest-link `Z_align_min`.
- **Raw HTSR $\alpha_{\text{Hill}}$ as standalone structural/layer-break detector (`P5a`, `V7`):** Gauge-breaking under scaling/permutation and pinned identically to `0.5000` on `Pi_1` across widths `d=8..256`; retained strictly as a comparison baseline.
- **Unprojected Stiefel VJP denominator (`pre-v0.2.0` `scalability.py`/`metrics.py`):** Allowed `D_WH < 1` on rank-1 affine maps; replaced by exact subspace-projected `cov_y_proj` with `float64` accumulation and variance-reduced multi-output probes in `v1.0.0`.
- **`nn.Linear`-only norm matching (`Stage 2/3` G3):** Left `nn.Embedding`, `Conv2d`, `cls_token`, `pos_embed`, and `wi_p` unmatched; superseded by `match_all_parameter_norms` (`<= 5.19e-9`).
- **Pre-Round-1 `v0.2.0` non-causal `V5` `m_final` threshold detector & unsigned `abs(rho)` `V6` trajectory gate:** Replaced by strictly past-only online plateau detection (`test_acc` self-lead `= 0.0`) and strictly signed + first-differenced `rho_diff` gating.
- **Retired universal-claim expectations (retained as explicit negative boundaries):**
  - `S_struct` on near-linear `F_NL < 0.4044` MLPs (`FMNIST_MLP Pi_1 = 0.060`, `S_struct = 0.000`; use `m3_Z_align_min`).
  - `S_struct_trf` / `S_struct_res` on single-layer surgical pools (`T1 = 0.605`, `T2 = 0.6275`) and real-vision memorizers (`FMNIST_ResMLP = 0.070`, `CharGPT = 0.120`).
  - `canon_scale_product` path-norm on deep `L5` MLPs (inverted signed `AUROC = 0.030/0.000`).
  - `Z_comp` as a universal ResMLP / `T2_ContSeq` memorizer metric (inverted raw `0.000` in `X3/X4`; superseded by `D_WH`).
  - `V7-A` Wishart `d=K` ratio trough (reproduced by `elem_shuf`/`row_shuf` controls: square-MP denominator curvature).
  - `V9` `FT Keep All` vs. Frozen-Core interior `k*` peaks (interior peaks hold under `FR`, while `FT` rises monotonically to `Keep All`).
  - Single-layer `m1_kappa2_mean` vs. `z_core_l2` on `Z_17` (`V5`: tie, `p = 0.438`) and `WD_Only (wd=2.0)` on $\mathbb{Z}_{23}$ `f=0.45`.
  - Default `torch.load` pickle deserialization in CLI (replaced by `weights_only=True` with explicit `--unsafe-pickle` opt-in).

### 4.3 Part 2 (`concept-extraction v0.1.0`) Retired, Superseded & Strictly Bounded Methods
- **Raw truncated `SVD(NaiveAvg)`:** Destroyed the ReLU activation cone when compared against cone-preserving projections; superseded by fair `SVD(NaiveAvg)-Proj` as comparison baseline and `GrassmannCore-ProjMean` as primary extractor.
- **`NaiveAvg` & post-hoc `AlignCore`:** Collapsed under active nuisance (`FamA-Nuis γ = 1.86`: `-24.0%` / `-13.7%` vs. `ProjMean`) and failed on cyclic groups.
- **`SpecGram` under strong active nuisance ($\gamma^2 \ge M$):** Collapsed `0/10` on `FamA-Nuis (γ = 1.86, M = 3)`; retained specifically for clean low-nuisance / `M = 2` regimes.
- **Gavish–Donoho `2.858 * median(s)` thresholding on weight-decayed $\mathbb{Z}_{17}$ spectra (`P1` Stage 2a):** Produced erratic ranks `[3,3,0,3,0,3,3,2,1,3]`; superseded by explicit `"sv15"` / `"energy95"` rank selectors (while noting ungrokked `64%` $\mathbb{Z}_{17}$ fails `G9`).
- **Unconstrained Haar `CondRepCore` (Stage 1 Probe 5):** Leaked `k = 2` on `75%` of $D = 1$ seeds; superseded by block-restricted residualized `PR-CondRepCore`.
- **Stage 2a Layer-1-fixed `_select_repcore_rank_null()` (`P5` bug):** Inflated `null_max ≈ 0.99`, forcing `r_hat = 0` on `10/10` clean `DiamondMoat-D2` seeds; superseded by the Theorem-4 full-trunk input-rotation null.
- **Stage 2a/2b `repcore_proj(..., layer_k=2)` folding into `linears[2]`:** Wiped out by downstream `reset_parameters()` on Layer 3 (`RepCore-Proj_k2 == B1_only_k2` bit-for-bit); superseded by frozen post-activation buffer `ProjectedTrunkMLP`.
- **Single-cut `RepCore-Distill_k2` on high-rank 8-moat Depth-2 (`P5b` wall):** Trailed `PurifyCore_k1` (`0.630/0.591 < 0.673/0.675`); superseded in the `v1.0.0` front-line API by `OutlineScratchpadModel` (`ETF Outline Core ⊕ Coordinate-Aligned ResidualScratchpad`).
- **Old Procrustes `Z(1)` null vs. Zero-Diag Gram (`P2d`):** Retains nonzero null overlap (`0.455–0.882` vs. `3.27e-35` / `0.000` for Zero-Diag Gram).
- **Double-stratified literal `(cell, layer)` permutation test (`P4`):** Stripped all layer and depth variance (`p_two = 0.6352`); reported verbatim alongside `LAYER`-stratified and `CELL`-stratified tests.
- **Negative ReLU bias $b_i < 0$ inside signed bottlenecks (`P6b-B`):** Collapsed Probe 4C `sparse_1of6` (`0.994 → 0.768 → 0.549`) and Stage 2a `M6_rho1.5` frozen-head `sparse_k1` (`0.8024 → 0.5389`; `dense_kM`: `0.6507 → 0.5886` at `ρ=1.0`, `0.5878 → 0.5594` at `ρ=1.5`); retired as a signed-bottleneck mechanism.
- **Composition baselines kept strictly as controls:** `DirectSum_r`, `Rotated_Ortho_Q`, `TaskArith`, `Iso-C`, `RandOrtho`, and `NaiveTA` (outperformed by `DirectSum_2r` in Regime I and `ETF-Comp` in Regime II-A).

### 4.4 Part 3 (`concept-instantiation v0.1.0`) Retired, Superseded & Strictly Bounded Methods
- **Warm-started and fresh-student `PureSelfBreed`:** Retired as positive iteration schemes; retained strictly as drift/collapse controls (`Standard_n4000 -11.5% FR`; `ScarceData_n600 ov=0.137, FR=0.562`).
- **`ZeroPad_RankR` vs. `SVD_NaiveAvg_Raw` conflation & pathological cores (`HalfCone`, `HeavyTail`):** Disambiguated and superseded by norm-matched `ETF` (`κ₂ = 1.000, μ_dead = 0.000`).
- **Raw `sign(y)` (`1bit_bce`) under additive shift (`Shift_c1.5`) or asymmetric bias (`AsymBias_0.5`):** Collapsed below `rank_norm` (`-0.1274 / -0.0918 ov`); superseded in `v1.0.0` by symmetry-center-matched `select_onebit_quotient(noise_geometry)` (adding pairwise rank, angular sector, and cyclic parity quotients).
- **Linear-amplitude losses under heavy-tailed multiplicative noise (`R2H`)** and **radial `RMSNorm` impossibility control (`0.504` vs. unnormalized `0.958`):** Preserved strictly as falsification/impossibility controls.
- **Constant-LR $\mathbb{Z}_{23}$ auxiliary training (Stage 1 Probe B1):** Triggered slingshot instability (`0.696 < Scratch 0.742`); superseded by cosine-annealed LR.
- **Stage 2 `make_disjoint_splits(..., n_few=0)` crash:** Fixed in `v0.1.0` Bugfix #1 (empty split handling).
- **Stage 2 `compute_round_trip_defect` zero-row `U_hat` `(1.0, 1.0)` sentinel:** Replaced in `v0.1.0` Bugfix #2 by exact Theorem 4b boundary $(\sqrt{2}, 2 - 1/r)$.
- **Unpaired $\mathbb{Z}_{17}$ DFT-subset `zero_diag_off_gram_overlap` pairing (`P6(6c)`):** Yields `AUROC = 0.3333 (p₂ = 0.4286)` when models are not grouped by shared frequency subset; documented as an honest null boundary.

---

## 5. Provenance & Domain-Neutrality Audit Note

- Verified `0` `.html` files, `0` local/personal paths, `0` internal codenames, and `0` non-technical/off-domain leaks across all `27` files in `archive/`.
- *Note on automated keyword scans:* `papers_legacy/part1_v020_PAPER.md` and `part1_v020_PAPER_ZH.md` contain `8` occurrences of the author surname **Stock** (*Stock et al., 2019, Equi-normalization*, a deep-learning gauge-invariance reference). All legacy files are strictly domain-neutral deep-learning weight-space research artifacts.
