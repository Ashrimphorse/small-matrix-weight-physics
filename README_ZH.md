# 小矩阵权重物理学（`small-matrix-weight-physics v1.0.0`）

[![Version: 1.0.0](https://img.shields.io/badge/version-1.0.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Tests: 88/88 CPU](https://img.shields.io/badge/tests-88%2F88%20PASS%20(CPU)-brightgreen.svg)](tests/)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER_ZH.md)

**一套统一、规范不变的小矩阵神经网络概念动力学与权重空间编程微积分——在零外部数据下完成诊断、实例化、逆向提取、零重训组合与概念级编译，并附带零粉饰的 45 项证伪总账（判定门控在最终 `N=10` 运行前写入代码，非外部时间戳登记）。**

> **文档导航：** [中文统一专著 (`PAPER_ZH.md`)](PAPER_ZH.md) · [英文专著 (`PAPER.md`)](PAPER.md) · [英文主页 (`README.md`)](README.md) · [统一审计总账 (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [不可变历史归档 (`archive/README.md`)](archive/README.md)

> [!NOTE]
> **署名与范围声明（Attribution / Scope）：** 本项目的核心猜想与结构设计由人类作者提出；数学证明、实验代码与审计日志在 AI 辅助下生成，并全部公开以供独立复现。作者无法独立逐行解释每一条证明步骤，欢迎读者通过本仓库提供的脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行检验。本仓库是对一次“AI 辅助：猜想 → 证明 → 实验 → 对抗审计”研究流程的公开记录，不代表经过传统同行评议的正确性背书。

---

## 15 秒看懂统一范式

经典的宽矩阵谱诊断指标（如 HTSR / WeightWatcher）默认网络层足够宽、每个方向只存一个特征，因而期待重尾奇异值尖峰。但在微型神经层（`d ∈ [8, 128]`）与低秩 LoRA 适配器（`r ∈ {8, 16, 32}`）中，把更多概念塞进更少维度会把奇异谱**压平**成类似随机白噪声的分布，而连续/离散的函数规范对称群（$\mathcal{G}_{\text{arch}}$）又能在完全不改变网络函数的前提下任意打乱原始权重。

**`v1.0.0`** 将此前独立的三大发行版——**Part 1**（`small_matrix_rmt v0.2.0`）、**Part 2**（`concept_extraction v0.1.0`）与 **Part 3**（`concept_instantiation v0.1.0`）——统一为规范商流形 $\Theta/\mathcal{G}_{\text{arch}}$ 上的**单一闭环微积分**：

```text
  [噪声对称群 G_noise] ──(定理 U1：零面匹配)──┐
                                              v
  概念空间 C0 = (Gr(r, d_in), k*) ──── I (前向实例化) ────> [theta] in Theta / G_arch
           ^                                                          |
           |  Delta_rev = (delta_sub, delta_cone, delta_func)  诊断: M1-M4, D_WH,
           |                                                   LoRA GL(r), Probe-CKA,
   ETF 轮廓核心 (+) 对齐残差草稿本                              Output-PCA Hutch++ VJP
   DirectSum_2r | ETF-Comp (Welch) | LoRA TSV-Polar                   |
           ^                                                          v
           └──────────────── E (逆向提取与深度定位) <─────────────────┘
                 GrassmannCore-ProjMean | 零对角 Gram | PR-CondRepCore
```

### 零重复四子包架构（`small_matrix_rmt v1.0.0`）

全部历史 `_compat.py` 与 `_ce_compat.py` 重复代码已彻底移除（`88/88` 项 CPU 单元测试全过：`36` Part 1 + `20` Part 2 + `18` Part 3 + `14` `v1.0.0`）。向后兼容薄垫片 `concept_extraction` 与 `concept_instantiation` 直接同一性重导出 `small_matrix_rmt.{extraction,instantiation}`。

| 子模块 | 在统一微积分中的定位 | 核心公开接口 |
| :--- | :--- | :--- |
| **`small_matrix_rmt.diagnostics`** *(+ 顶层 Part 1 模块)* | 规范商无数据诊断（$\Theta/\mathcal{G}_{\text{arch}}$）、LoRA $GL(r)$、`Probe-CKA` 与 $O(M d^2)$ 可扩展引擎 | `diagnose_model`, `diagnose_resmlp`, `diagnose_transformer`, `diagnose_lora_adapter`, `compute_probe_cka_overlap`, `fast_vjp_m4_bending`（`independent_sketch=True`, 推论 U3.1） |
| **`small_matrix_rmt.instantiation`** *(垫片：`concept_instantiation`)* | 前向实例化（$\mathcal{I}$）、有效窗口 $\mathcal{W}_{\text{eff}}$、0-bit `ETF` 种子、**定理 U1** 1-bit 商族与往返缺陷 | `select_onebit_quotient`, `median_sign_1bit_target`, `pairwise_rank_1bit_targets`, `angular_sector_1bit_target`（`mode="chirality"`）, `cyclic_parity_1bit_target`, `build_geometry_core`, `compute_round_trip_defect` |
| **`small_matrix_rmt.extraction`** *(垫片：`concept_extraction`)* | 事后逆向提取（$\mathcal{E}$）、Voiculescu 体边缘零分布、零对角 Gram 门控、深度定位与 Welch 组合 | `grassmann_proj_mean`, `grassmann_spec_gram`, `zero_diag_off_gram_overlap`, `zero_diag_trace_gram_overlap`, `pr_cond_repcore_localize`, `compose_direct_sum_2r`, `compose_grassmann_etf`, `ProjectedTrunkMLP` |
| **`small_matrix_rmt.programming`** | 闭环权重空间编程（`ETF 轮廓 ⊕ 对齐残差草稿本`，**定理 U3**）与 LoRA `TSV-Polar` 融合 | `ConceptCore`, `LayerResidualBypass`, `ResidualScratchpad`, `OutlineScratchpadModel`, `MultiModelOutlineScratchpad`, `ConceptProgram`, `compile_program`, `compile_multimodel_outline_scratchpad`, `compose_lora_tsv_polar`, `verify_round_trip` |

---

## 三层认识论分层（45 项总账）

Part 1–3 的全部 `41` 项历史判据（`6 CORROBORATED`、`1 OUTCOME_A`、`18 PARTIAL`、`16 REFUTED`）**逐字原样保留**，零事后篡改、零符号翻转，全部 `29/29` 个历史 JSON 通过 SHA-256 校验（[`AUDIT_LOG.md`](AUDIT_LOG.md)）。`4` 套统一 `v1.0.0` GPU 实验（`U1`–`U4`，判定门控在最终 `N = 10` 执行前写入代码、非外部时间戳登记；RTX 4080 总耗时 `3,431.96s`，严格双侧 `p₂` + Holm–Bonferroni）取得 **`2 CORROBORATED`（`U2`、`U3`）、`1 PARTIAL`（`U1`）与 `1 REFUTED`（`U4`）**——合计 **45 项总账**为 **`8 CORROBORATED`、`1 OUTCOME_A`、`19 PARTIAL`、`17 REFUTED`**（**Tier 1：`8` 项，Tier 2：`34` 项，Tier 3：`3` 项**）。

| 认识论层级 | 涵盖范围 | 核心状态与已核验证据 |
| :--- | :--- | :--- |
| **第一层（Tier 1 — 严格结论）** | 已证定理（`Thm 1a–1b`、`Thm 3a–3f`、`Thm 4b`、Part 2 `Thm 1a–1c, 2a–2e, 3a–3b, 4a–4d`、Part 3 `Thm 1a–1b, 4b`、统一 `Thm U1–U3` 与 `Cor. U3.1`）+ 严格 `CORROBORATED` 主套件（共 `8` 项：`6` 项历史 + **`U2`**、**`U3`**）。 | **6 项历史 `CORROBORATED`：** `P1_S2_P2`（1-bit $r_{\text{bend}}$ 跃升 `11.41×/15.69×`）、`P1_S3_X1`（跨激活 `18.8–22.0×`，定向 `1.000`）、`P1_V2_V3`（LoRA $GL(r) \le 9.41\times 10^{-14}$，同秩频谱替身 `|Z_base|=1.000` 6/6、`C_LoRA_subspace=1.000` 6/6）、`P1_V2_V6`（FMNIST `D_WH` 第 `40` 步分叉；去趋势 Char-GPT `attn_qk_E_min` $\rho_{\text{diff}}=-0.887$ & `z_core_l2` `-0.517`）、`P1_V2_V10`（全张量范数匹配 `≤ 5.19e-9`，安全 `weights_only=True` CLI）、`P2_P3`（`10/10` LOSO 深度阶梯 `k*=1→2→3`）。<br>**`2` 项新增 `v1.0.0` `CORROBORATED`：** **`U2`**（Holm `17/17 < 0.05`, `p_holm=0.0332`：8 护城河 `DiamondMoat-D2` `ETF+SP = 0.7127` 洁净 / `0.7041` 干扰击败全部 6 个对手含同口径 `M=1` `0.6722 / 0.6120`；**真实 `G=6` 重提取 + Procrustes 闭环**将残差漂移压制在 `0.1733` vs 未对齐 `1.4367` [`FR_res 0.7599 vs 0.4766`, `+28.33%`]）与 **`U3`**（`U3a` 闭环 `V8`：同预算 `K=32` `Haar32 → PCA32` 将 `F_NL` 从 `4.92%→0.70%` [`7.04×`, `d=32`] / `4.51%→2.41%` [`1.87×`, `d=128`]，`M_pop=8192` 误差 `10.22–11.34%`，`d=1024 73.71 ms`，`6/6` CI 下界 `≥ 1.0`；`U3b` 闭环 Part 3 披露 #1/#2 + Bugfix #2：`X_few` `ETF=0.9596`，`rho_6pt=+0.9534` 与非构造 `rho_4pt=+0.9036`，等维 `d_aux=4` Leap-4 `1Bit_4D=0.8525`）。 |
| **第二层（Tier 2 — 实证规律与物理边界律）** | `34` 项判据（`32` 项历史 + **`U1` `PARTIAL`** + **`U4` `REFUTED`**）——建立可复现规律与**真实物理/不可能性边界**（绝不隐瞒）。 | • **叠加平坦化与方阵 MP 曲率（`C1`, `V7`）：** 固定 $K=3d$ 稀疏扫描平坦化 $\kappa_2$（$\rho=+0.862/+0.970$）；`d=K` Wishart 凹谷（`0.713/0.679/0.644`）被 `elem_shuf`/`row_shuf` 完全复现（`0.710–0.718`）。<br>• **`Prop 4` / 秩上限（`P1_S3_C2`）：** 满秩 $r = d_{\text{in}}$ 令 $\mathcal{S}_0^\perp=\emptyset$，多模型子空间提取归零（$\hat{r}=0$）。<br>• **`V2` 软注意力 `HeadQK` 与 `V4` 全局 `S_struct_trf`：** 因果 Char-GPT `HeadQK = 0.665 < 0.75`（`T2`: `0.820`）；`S_struct_trf` 属全局非随机评分（`vs Rand = 1.000`），在单层手术池（`0.605 / 0.6275`）、真实视觉记忆器（`0.070–0.188`）与固定 `d` 困惑度梯队（`-0.168`）失利。<br>• **`V5` 单层顿悟打平：** `z_core_l2` 因果领先 `test_acc`（`+1,536.5 / +1,907.5` 步），在 $\mathbb{Z}_{23}$ 击败 `m1_kappa2`（$p=0.0078$），但在 $\mathbb{Z}_{17}$ 打平（$p=0.438$）。<br>• **`V7` 近线性 `p_fold` 与 `HTSR Pi_1 == 0.5000`：** 近线性 FMNIST MLP（`D_WH=1.40`, `F_NL < 0.4044`）导致 `S_struct` 反转（`0.000`；请改用 `m3_Z_align_min = 1.000`），`HTSR alpha_Hill Pi_1` 在 `d=8..256` 恒为 `0.5000`。<br>• **`V9` 协议分叉：** 内部深度峰值（`k*=2, 3`）与 `Probe-CKA` 收益（`Hier_5L +10.64%`）仅在**冻结核心（`FR`）**成立；**微调（`FT`）**单调达峰于 `Keep All`。<br>• **代数不可能性壁垒：** 径向 `RMSNorm` 上限（`0.504` vs 未归一化 `0.958`, `P3_P2` / 定理 U1）；ReLU `b=-1` 坍塌（`sparse_k1` `ρ=1.5` 时 `0.8024→0.5389`；`dense_kM` `ρ=1.0` 时 `0.6507→0.5886`、`ρ=1.5` 时 `0.5878→0.5594`）与 $\rho>2$ 壁垒（`P2_P6` / 定理 U2）；未配对 $\mathbb{Z}_{17}$ DFT 多重性（`AUROC=0.3333`, `p₂=0.4286`, `P3_P6(6c)`）；`WD_Only (wd=2.0)` 在 $\mathbb{Z}_{23}$ 占优（`0.7189 vs 0.4368`, `P3_P3(3b)`）；Leap-4 鞍点壁垒（`P2_P3`, `P3_P1`）。<br>• **`v1.0.0` `U1`（`PARTIAL`）与 `U4`（`REFUTED`）真实边界：** **`U1`**（`5/5` 对称中心组全过 `ov_U0=0.983–0.996`；**4D `PhaseRot_SO2`** 对手 `mse_4d=0.1159 / huber_4d=0.1026` 仍被 `chirality=0.9848` 碾压；**`NoisyFace_10pct`** `sign_zero=0.9642`；**`PerSampleShift`** 证实全局平移适用域——`median_sign` 坍塌至 `0.4514/0.2973`；无偏 ReLU 洁净径向 `0.7976` vs `ResMLP 0.9269`）。**`U4`（`REFUTED`——诚实的真实数据边界！）：** `U4a` 源类专属 PCA + 本地化 `ConceptProgram`（`0.8427`, `fw_rej=100%, mem_rej=100%`）显著击败 `MSE`（`0.7992/0.8025`）与 `Scratch`（`0.8234`），但**非退化错阈值 1-bit 对手（`0.8459/0.8467`）与其持平（`p₂=0.910/0.922`）**；`U4b` LoRA `r=16` 通过 `GL(16)=3.77e-14`、`|Z_base|=1.0000`、`C_LoRA=1.0000`，且 `TSV_ETF_Polar (34.92)` 击败未调参 `TaskArith λ=1.0 (52.76, p_holm=0.0195)`，但**独立 `val_tune` 调参 `TaskArith λ*=0.50 (35.66)` 与 `NaiveAvg (35.67)` 同 `TSV_ETF_Polar` 持平（`p₂=0.375`）**。 |
| **第三层（Tier 3 — 不可变历史归档）** | `3` 项已替代 Stage-2 判据（`P1_S2_P1`, `P1_S2_P4`, `P1_S2_P5a`）、退役的 `_compat.py`/`_ce_compat.py` 垫片、Stage-2a 错误运行记录及全部逐字前代发行版。 | 逐比特保存于 [`archive/README.md`](archive/README.md)：**`6`** 篇中英文旧版论文、**`3`** 份旧版审计总账、**`17`** 份 Part 2/3 归档 JSON（`17/17` SHA-256 精确一致）+ **`12`** 份原位 Part 1 JSON（`results/`，`29/29` 已核验）。 |

---

## 30 秒安装与 CPU 实测上手

需 Python `3.9+`、`torch>=2.0`、`numpy>=1.22`、`scipy>=1.9` 与 `setuptools>=77.0.3`（PEP 639），原生支持 **CUDA 与 CPU**（`88/88` CPU 测试全过）。

```bash
pip install -e .
# 可选：安装 matplotlib 以重绘论文配图
pip install -e ".[figures]"
```

### Python 接口（全部 4 大统一子模块 — CPU 实时运行输出）

```python
import numpy as np
import torch
import torch.nn as nn
import small_matrix_rmt as smr
import concept_extraction as ce      # 零重复薄垫片 -> smr.extraction
import concept_instantiation as ci   # 零重复薄垫片 -> smr.instantiation

torch.manual_seed(0)

# 1. diagnostics：O(d) 不变 ResMLP/CharGPT、GL(r) LoRA 与推论 U3.1 Output-PCA Hutch++ VJP
resmlp = smr.SmallResMLP(d_in=32, d_model=32, d_out=10, n_blocks=3, use_final_norm=True)
rdiag = smr.diagnostics.diagnose_model(resmlp, n_probes=256)
print("ResMLP:", {k: round(rdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "res_rho_sum", "m3_dag_Z_comp_rms"]})
# -> ResMLP: {'S_struct': 0.0, 'm4_dirichlet_wh': 1.3019, 'res_rho_sum': 0.3982, 'm3_dag_Z_comp_rms': 1.3691}

gpt = smr.SmallCharGPT(vocab_size=65, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_seq_len=64)
gdiag = smr.diagnostics.diagnose_transformer(gpt, seq_len=8, n_probes=128, n_rot=6, compute_m4=True)
print("CharGPT:", {k: round(gdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "attn_qk_E_min", "attn_vo_E_min"]})
# -> CharGPT: {'S_struct': 0.0002, 'm4_dirichlet_wh': 1.0797, 'attn_qk_E_min': 2.2145, 'attn_vo_E_min': 2.3362}

lora_layer = smr.LoRALinear(nn.Linear(64, 64, bias=False), rank=8, alpha=16.0)
nn.init.normal_(lora_layer.lora_B, std=0.05)  # 初始化时 B 为零，模拟训练后适配器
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

# 2. instantiation：定理 U1 零面匹配律（select_onebit_quotient）
for g in ["R2H_Mult", "Shift_c1.5", "AddShift_Mono", "PhaseRot_SO2", "Cyclic_Wrap2pi", "R3_Radial_Mult"]:
    q = smr.instantiation.select_onebit_quotient(g)
    print(f"Quotient[{g}]:", q["quotient"], "|", q["symmetry_group"], "| feasible=", q["feasible"])
# -> Quotient[R2H_Mult]:       sign_zero             | R_plus_mult         | feasible= True
# -> Quotient[Shift_c1.5]:     median_sign           | R_pos_affine_sym    | feasible= True
# -> Quotient[AddShift_Mono]:  pairwise_rank         | Diff_plus_R         | feasible= True
# -> Quotient[PhaseRot_SO2]:   angular_sector_1bit   | SO2_radial_scale    | feasible= True
# -> Quotient[Cyclic_Wrap2pi]: cyclic_parity_1bit    | Z_p_cyclic          | feasible= True
# -> Quotient[R3_Radial_Mult]: radial_threshold_1bit | O_r_radial_positive | feasible= False

# 3. extraction：在 3 个共享秩-4 子空间 U0 的模型上事后执行 GrassmannCore-ProjMean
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

# 4. programming：编译 ConceptProgram（ETF 轮廓 (+) 对齐残差草稿本）并检验闭环往返误差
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

### 安全 `weights_only=True` 命令行工具（全部 7 大子命令 — CPU 实测通过）

执行 `pip install -e .` 后可直接调用 `small-matrix-rmt`（或在 `PYTHONPATH=src` 下运行 `python -m small_matrix_rmt.cli`）。先保存上方 Python 示例生成的 `state_dict` 检查点：

```python
torch.save(resmlp.state_dict(), "resmlp.pt")
for i, mod in enumerate(models):
    torch.save(mod.state_dict(), f"m{i}.pt")
```

全部加载检查点的命令默认使用 **`torch.load(..., weights_only=True)`**（仅对完全受信任的 pickle `nn.Module` 文件显式添加 `--unsafe-pickle`）：

```bash
# 1. instantiate —— 选择对称中心匹配的 1-bit 商并构建规范 ETF 核心
small-matrix-rmt instantiate --noise-geometry Shift_c1.5 --d-in 32 --r 4 --d-hid 32 --mode ETF --json
# -> quotient: 'median_sign', kappa2_sub: 1.0, mu_dead: 0.0, delta_cone: 0.0

# 2. diagnose —— 规范不变 ResMLP / MLP / Transformer / LoRA 诊断
small-matrix-rmt diagnose --ckpt resmlp.pt --arch resmlp \
  --config '{"d_in":32,"d_model":32,"d_out":10,"n_blocks":3,"use_final_norm":true}' \
  --device cpu --n-probes 256 --json
# -> S_struct: 0.0, m4_dirichlet_wh: 1.3019, res_rho_sum: 0.3982, m3_dag_Z_comp_rms: 1.3691

# 3. compare —— 无数据 Probe-CKA / Z_core / C_LoRA 可迁移性门控
small-matrix-rmt compare --ckpt-a m0.pt --ckpt-b m1.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --device cpu --method probe-cka --n-null 8 --json
# -> k_star_pred: 1, z_core_per_layer: [16.08, 6.19]

# 4. extract —— 事后 GrassmannCore-ProjMean / SpecGram 提取（可选 --localize）
small-matrix-rmt extract --ckpts m0.pt m1.pt m2.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --method proj-mean --r-out 4 --n-null 16 --device cpu --json
# -> method: 'grassmann_proj_mean', r_hat: 4, r_used: 4, spectral_cliff: 0.4673

# 5. compose —— 零重训多概念第一层组合（etf / direct_sum_2r / iso_c / rand_ortho）
# 注：ETF-Comp 精确 kappa2 = 1.000 仅在输入概念子空间两两正交时成立；子空间重叠时 kappa2 >= 1。
small-matrix-rmt compose --ckpts m0.pt m1.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --mode etf --r 4 --d-out 4 --n-iters 100 --device cpu --json
# -> mode: 'etf', w_comp_shape: [4, 32], kappa2: 1.8453, rho_lin: 2.0, welch_bound: 4.0

# 6. program —— 编译完整 ConceptProgram（ETF 轮廓 (+) 对齐残差草稿本）
small-matrix-rmt program --ckpts m0.pt m1.pt m2.pt --arch mlp \
  --config '{"dims":[32,32,32,1],"activation":"relu","bias":false}' \
  --mode outline_scratchpad --noise-geometry Shift_c1.5 \
  --r-concept 4 --depth-k 2 --residual-rank 8 --n-probes 128 --n-null 8 --device cpu --json
# -> compile_mode: 'outline_scratchpad', quotient: 'median_sign', core_kappa2: 1.0, core_mu_dead: 0.0, core_depth_k: 2, has_scratchpad: True

# 7. benchmark —— O(M d^2) Hutch++ 与推论 U3.1 Output-PCA Stiefel VJP 扩展性基准
small-matrix-rmt benchmark --widths 32 64 128 --d-out 64 --device cpu --n-probes 64 --n-vjp-dirs 32
# Scalability Benchmark | device=cpu | dtype=torch.float32
#  width |  k2_method |    k2_ms |   k2_err |    m4_ms |    r_pr |      MB
# ----------------------------------------------------------------------
#     32 |      exact |     0.29 |   0.0015 |    38.04 |   14.31 |       -
#     64 |      exact |     0.05 |   0.0192 |     6.52 |   30.54 |       -
#    128 |    hutchpp |     0.52 |   0.0044 |     9.35 |   57.22 |       -
```

*（注：在同一对合成检查点上运行 `compose --mode direct_sum_2r --d-out 16` 返回 `w_comp_shape: [16, 32], kappa2: 3.8092, rho_relu: 1.0`。）*

---

## `v1.0.0` 统一核心配图清单（`fig1`–`fig8`）

| 配图 | 文件路径 | 核心科学主线 |
| :--- | :--- | :--- |
| **图 1** | [`figures/fig1_unified_closed_loop_and_gauge.png`](figures/fig1_unified_closed_loop_and_gauge.png) | 统一 $\Theta/\mathcal{G} \leftrightarrow \mathcal{I} \leftrightarrow \mathcal{E} \leftrightarrow \oplus_{\text{ETF}}$ 示意图、5 类架构机器精度不变性（`≤ 5.1e-12`）与 `D_WH (Gen < Mem) = 1.000` 统一视图（附 `S_struct_trf` 边界）。 |
| **图 2** | [`figures/fig2_u1_symmetry_center_matching.png`](figures/fig2_u1_symmetry_center_matching.png) | **定理 U1（`U1` `PARTIAL`）：** `9×7` 对称中心热图（`7` 核心 + `PerSampleShift` + `NoisyFace_10pct`）、4D `PhaseRot` 对手（`0.1159/0.1026`）、`PerSampleShift` 边界（`0.4514`）、`NoisyFace_10pct`（`0.9642`）与径向不可能性（`0.5027` vs `0.7976/0.9269`）。 |
| **图 3** | [`figures/fig3_extraction_identifiability_and_depth.png`](figures/fig3_extraction_identifiability_and_depth.png) | 逆向提取 $\mathcal{E}$（`ProjMean` `+37.6%` vs `SVD-Proj`，$\gamma=1.86$ 下 `SpecGram` `0/10`）、Voiculescu $\lambda_+^{\text{free}}$ 与零对角 Gram、以及 `D=1,2,3` LOSO 深度阶梯（`k*=1→2→3`）。 |
| **图 4** | [`figures/fig4_u2_outline_scratchpad_wall_breaker.png`](figures/fig4_u2_outline_scratchpad_wall_breaker.png) | **定理 U3（`U2` `CORROBORATED`）：** 突破 8 护城河 `DiamondMoat-D2` 壁垒（含同口径 `M=1` `0.6722/0.6120` 与 `32-D` Scratch）及**真实 `G=6` Procrustes 重提取闭环**（`0.1733` vs `1.4367`, `FR_res 0.7599` vs `0.4766`）。 |
| **图 5** | [`figures/fig5_capacity_dichotomy_and_welch_etf.png`](figures/fig5_capacity_dichotomy_and_welch_etf.png) | **定理 U2：** 三区交叉相变（`Zone A → B → C`）、`ETF-Comp` Welch 下界达成对比 `Iso-C`/`RandOrtho`/`NaiveTA`，以及 ReLU `b=-1` / `1-1/ρ` MMSE 界（$\ell_1$ 基追踪精确区 vs 未分类 `0.35–1.0` 带）。 |
| **图 6** | [`figures/fig6_u3_vjp_scalability_and_closures.png`](figures/fig6_u3_vjp_scalability_and_closures.png) | **推论 U3.1（`U3a`）** `Haar16 → Haar32 → PCA32` 分解（`7.04×/1.87×` 纯方法增益、`M_pop=8192`、`d=1024 73.71 ms`），以及 **`U3b`** `X_few` `ETF`、`rho_6pt=+0.9534` / `rho_4pt=+0.9036` 与 Leap-4 闭环。 |
| **图 7** | [`figures/fig7_u4_real_data_concept_programs.png`](figures/fig7_u4_real_data_concept_programs.png) | **端到端真实数据（`U4` `REFUTED`）：** 源类专属 PCA FMNIST（`R2H_Mult: sign_zero`, `AddShift_Pos: median_sign`；`Localized 0.8427` vs 错阈值 1-bit `0.8459/0.8467` 持平, `fw=100%, mem=100%`），以及 Shakespeare LoRA `r=16`（`TSV_ETF_Polar 34.92` vs 调参 `TaskArith 35.66` 与 `NaiveAvg 35.67`）。 |
| **图 8** | [`figures/fig8_dynamics_multigen_and_ecology_roadmap.png`](figures/fig8_dynamics_multigen_and_ecology_roadmap.png) | 因果顿悟提前量（`V5`）、去趋势 Char-GPT 动力学（`V6`）、稀缺数据 `G=6` 收缩（`P3_P5`）与 **猜想 U4** 三相概念生态路线图。 |

---

## 一键复现与开源协议

- **运行全部 `88` 项 CPU 单元测试（约 `42s`，无需 GPU）：**
  ```bash
  CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p "test_*.py" -v
  ```
  涵盖 `36` 项 Part 1（`tests/test_suite.py`）+ `20` 项 Part 2（`tests/test_extraction.py`）+ `18` 项 Part 3（`tests/test_instantiation.py`）+ `14` 项 `v1.0.0`（`tests/test_programming_v1.py`）。
- **核验全部 `29/29` 份历史不可变 JSON 的 SHA-256 摘要：** 完整清单见 [`AUDIT_LOG.md`](AUDIT_LOG.md) §3 与 [`archive/README.md`](archive/README.md)。
- **`v1.0.0` 统一 GPU 实验套件（`U1`–`U4`）：** `python experiments/v3_unified/run_u_all.py`（NVIDIA GeForce RTX 4080 耗时 `3,431.96s` / `57.2 min`；`5/5` 份严格有限 JSON 的 SHA-256 摘要见 [`AUDIT_LOG.md`](AUDIT_LOG.md) §5）。
- **旧版 `v0.2.0` GPU 实验套件（`V1`–`V10`）：** `python experiments/v2/run_v2_all.py --run`（RTX 4080 耗时 `4,183.0s`；省略 `--run` 仅重汇总不可变 `results/v2/*.json`）。

本项目采用 [MIT 开源协议](LICENSE) 发布，BibTeX 引用格式见 [`README.md`](README.md#citation--license)。
