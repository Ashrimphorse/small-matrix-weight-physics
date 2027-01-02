# 小矩阵权重物理学（`small-matrix-weight-physics v1.1.0`）

[![Version: 1.1.0](https://img.shields.io/badge/version-1.1.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Tests: 105/105 CPU](https://img.shields.io/badge/tests-105%2F105%20PASS%20(CPU)-brightgreen.svg)](tests/)
[![Runtime: Zero torch/scipy](https://img.shields.io/badge/runtime-zero%20torch%2Fscipy-0ea5e9.svg)](src/small_matrix_rmt/runtime/)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER_ZH.md)

**一套统一、规范不变的小矩阵神经网络概念动力学与权重空间编程微积分——从静态几何（`v1.0.0`）迈向动力收缩与子空间生态学（`v1.1.0`），在零外部数据下完成诊断、实例化、逆向提取、公平配额组合、稳态控制与单干蒸馏，并附带零粉饰的 50 项证伪总账（`45` 项不可变 `v1.0.0` 判据 + `5` 项 `N = 5` 轻量原型判据；判定门控在最终运行前写入代码，非外部时间戳登记）。**

> **文档导航：** [中文统一专著 (`PAPER_ZH.md`)](PAPER_ZH.md) · [英文专著 (`PAPER.md`)](PAPER.md) · [英文主页 (`README.md`)](README.md) · [统一审计总账 (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [`v1.1.0` 实验脚本 (`experiments/v4_dynamical/`)](experiments/v4_dynamical/) · [`v1.1.0` 结果 JSON (`results/v4_dynamical/`)](results/v4_dynamical/) · [不可变历史归档 (`archive/README.md`)](archive/README.md)

> [!NOTE]
> **署名与范围声明（Attribution / Scope）：** 本项目的核心猜想与结构设计由人类作者提出；数学证明、实验代码与审计日志在 AI 辅助下生成，并全部公开以供独立复现。作者无法独立逐行解释每一条证明步骤，欢迎读者通过本仓库提供的脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行检验。本仓库是对一次“AI 辅助：猜想 → 证明 → 实验 → 对抗审计”研究流程的公开记录，不代表经过传统同行评议的正确性背书。

---

## 15 秒看懂：它是什么、为何重要

经典的宽矩阵谱诊断指标（如 HTSR / WeightWatcher）默认网络层足够宽、每个方向只存一个特征，因而期待重尾奇异值尖峰。但在微型神经层（`d ∈ [8, 128]`）与低秩 LoRA 适配器（`r ∈ {8, 16, 32}`）中，把更多概念塞进更少维度会把奇异谱**压平**成类似随机白噪声的分布，而连续/离散的函数规范对称群（$\mathcal{G}_{\text{arch}}$）又能在完全不改变网络函数的前提下任意打乱原始权重。

**`v1.0.0`** 将三大历史发行版（**Part 1** `small_matrix_rmt v0.2.0`、**Part 2** `concept_extraction v0.1.0`、**Part 3** `concept_instantiation v0.1.0`）统一为 $\Theta/\mathcal{G}_{\text{arch}}$ 上的静态闭环微积分；**`v1.1.0`** 进一步将其升级为**动力学与生态学概念权重物理学**：

- **两条统一原理**统摄尺度 $\alpha$、训练步数 $t$、序列时间 $\tau$、浮点精度 $u$、发现代数 $g$ 与多概念族 $j$ 上的演化：
  1. **原理 I — 动力规范与算子收缩原理：** 当动力算子被约束于其零均值、活跃 PR 因果或数值域收缩锥内时，可保证单调收缩与零漂移稳定性（单调 $L_2$ 收缩的精确充要条件：连续时间 $\alpha_W(G) \le 0$，离散时间 $\|A\|_2 \le 1$）。
  2. **原理 II — 子空间生态与容量守恒原理：** 在任何有限维主干（$d_{\text{eff}} < \infty$）内，正交子空间容量在递归代际 $g$ 与并发概念族 $j$ 之间严格守恒，从而保证有限自然早停（$G^* \le \lfloor d_{\text{eff}}/r_{\min}\rfloor$）、严格的阶数–敏感度单调律（$\mathcal{D}_{\text{WH}} \ge k$）以及注水配额的全局最优极大极小公平性。
- **五项新增数学结果（`Cor. U1.1`、`Thms U5–U8`）：**
  - **`Cor. U1.1`（正齐次圆锥障碍）：** 给出闭式 Beta-$\chi^2$ 圆锥贝叶斯上限（$d=r=4$ 时 `0.5000`，$r=4, d=32$ 时 `0.8916`），定量解释 `U1` 洁净径向 ReLU 缺口（`0.7976` vs `ResMLP 0.9269`）；加偏置 `bias=True` 或 Pre-RMSNorm 残差跳跃即可消除障碍。
  - **`Thm U5`（ReLU-ETF 直流梯度跑步机）：** 精确均值偏置 $\mu_{\text{ReLU}, i} = \sigma_i/\sqrt{2\pi}$（$\operatorname{PR} \le \pi^2 \approx 9.87$），分离式归一化下的线性 DC 漂移与 BF16 对消悬崖（$u=2^{-7}$，$|\mu|/\sigma \ge 128$），通过解析中心化 + 可微 `diff_bn`/`diff_ln` + FP32 读出 + 两遍重校准根治。
  - **`Thm U6`（状态循环/SSM 因果 Haar 零假设与 Crouzeix 收缩）：** 时间常值前置线性 Active-PR Haar 零假设（在 AR(1) 序列上实现 `0/36` [`0/180`] 未训练假阳性）+ 面向各向异性 Voiculescu $\lambda_+^{\text{free}}$ 失效的有限维活跃子空间 Haar 门控 + Crouzeix–Palencia 数值域收缩判据（$\alpha_W(G)<0$ / $\|A\|_2\le 1$），捕获特征值稳定但瞬态爆炸的非正规耦合。
  - **`Thm U7`（开放多代概念生态与三重门控律）：** 将 `v1.0.0` 猜想 U4 升级为定理——证明有限自然早停、无穷小恒等桥 $\left.\frac{d}{d\delta}\operatorname{NS}_\delta(f)\right|_{0^+} \equiv \mathcal{D}_{\text{WH}}(f)$、Borell OU 翻转极值性，以及三重门控准入（Haar $\wedge$ 置零+$4\times$ 符号翻转消融 $\wedge$ 敏感度上限）。
  - **`Thm U8`（多族公平配额、零泄漏冻结 ETF 与单干蒸馏）：** 用精确极大极小注水算法根治顺序 Gram–Schmidt 尾族饥饿（`0.0000` 捕获），以冻结 `bias=False` ETF + $W_\perp P_\perp$（`wd_perp`）+ $P_\perp$ 敏感度反馈实现零泄漏正交扩展，并以蒸馏 $R_{\text{dist}}^2$ 严格界定单干推理误差。

```text
  [噪声对称群 G_noise] ──(定理 U1 + 推论 U1.1：零面与圆锥)──┐
                                                             v
  概念空间 C0 = (Gr(r, d_in), k*) ── I (前向 / CenteredETFBlock) ──> [theta] in Theta / G_arch
           ^                                                                 |
           |  Delta_rev = (delta_sub, delta_cone, delta_func)     诊断: M1-M4, D_WH,
           |  定理 U5 (diff_bn/ln) | 定理 U6 (Crouzeix)           LoRA GL(r), Probe-CKA,
   注水公平配额 | 冻结 ETF (+) W_perp P_perp -> 蒸馏                逐头 Hutch++ VJP,
   三重门控生态 (定理 U7, G* 有限)                                 TrainingHealthProbe
           ^                                                                 v
           └──────────────── E (提取与因果时序 Haar 零假设) <────────────────┘
                 ProjMean (gd_sv15) | 零对角 Gram | PR-CondRepCore
```

### 零重复五子包架构（`small_matrix_rmt v1.1.0`，PEP 562 惰性加载）

全部历史 `_compat.py` 与 `_ce_compat.py` 重复代码已彻底移除（`105/105` 项 CPU 单元测试全过：`36` Part 1 + `20` Part 2 + `18` Part 3 + `14` `v1.0.0` + `8` `v1.1.0` 动力学 + `9` `v1.1.0` 运行时）。根包 `small_matrix_rmt/__init__.py` 采用 **PEP 562 惰性加载**，导入 `small_matrix_rmt.runtime` **仅加载 Python 标准库 + `numpy`**（零 `torch`、零 `scipy`）。向后兼容薄垫片 `concept_extraction` 与 `concept_instantiation`（`__version__ = "1.1.0"`）直接同一性重导出 `small_matrix_rmt.{extraction,instantiation}`。

| 子模块 | 在统一微积分中的定位 | 核心公开接口（`v1.0.0` + `v1.1.0`） |
| :--- | :--- | :--- |
| **`small_matrix_rmt.diagnostics`** *(+ 顶层 Part 1 模块)* | 规范商无数据诊断（$\Theta/\mathcal{G}_{\text{arch}}$）、LoRA $GL(r)$、非正规稳定性、逐头 VJP 与训练健康观察器 | `diagnose_model`, `diagnose_resmlp`, `diagnose_transformer`, `diagnose_lora_adapter`, `SmallRecurrentTrunk`, `diagnose_recurrent_stability`, `TrainingHealthProbe`, `fast_vjp_m4_bending(..., per_head=True, independent_sketch=True)` |
| **`small_matrix_rmt.instantiation`** *(垫片：`concept_instantiation`)* | 前向实例化（$\mathcal{I}$）、**定理 U1** 1-bit 商族、**定理 U5/U8** `CenteredETFBlock` 与往返缺陷 | `select_onebit_quotient`, `median_sign_1bit_target`, `pairwise_rank_1bit_targets`, `angular_sector_1bit_target`, `cyclic_parity_1bit_target`, `CenteredETFBlock`（`recalibrate_two_pass`, `split_optimizer_param_groups`）, `extract_orthogonal_sensitivity`, `compute_round_trip_defect` |
| **`small_matrix_rmt.extraction`** *(垫片：`concept_extraction`)* | 事后提取（$\mathcal{E}$）、时序因果 Haar 零假设、零对角 Gram、`gd_sv15` 秩交叉校验与注水公平配额 | `grassmann_proj_mean(..., r_list="gd_sv15")`, `grassmann_spec_gram`, `zero_diag_off_gram_overlap`, `pr_cond_repcore_localize(..., temporal_mode=True)`, `allocate_family_quotas`, `compose_direct_sum_2r(..., max_total_rank=R)`, `compose_grassmann_etf`, `ProjectedTrunkMLP` |
| **`small_matrix_rmt.programming`** | 闭环权重编程（`ETF 轮廓 ⊕ 对齐残差草稿本`）、**定理 U7** 三重门控、**定理 U8** 蒸馏与分块 `encode` | `ConceptCore`, `ResidualScratchpad`, `MultiModelOutlineScratchpad.encode(..., chunk_size=...)`, `ConceptProgram`, `compile_program`, `procrustes_align_frame`, `triple_gate_admit`, `distill_to_single_trunk`, `compose_lora_tsv_polar`, `verify_round_trip` |
| **`small_matrix_rmt.runtime`** *（零 `torch`、零 `scipy`）* | 独立纯 NumPy 统计检验与 FP64 批处理/流式/分块等价性核验 | `reg_incomplete_beta`, `student_t_test`, `mann_whitney_u`, `exact_signed_auroc`, `NumpyFP64MLP`, `NumpyFP64RecurrentTrunk`, `verify_streaming_fp64_equivalence` |

---

## 十条可操作工程法则（`v1.1.0`）

| # | 工程法则 | 数学依据 | 对应 `small_matrix_rmt v1.1.0` 接口 |
| :-: | :--- | :--- | :--- |
| **1** | 将 1-bit 零面 $\mathcal{H}_0$ 匹配到 $G_{\text{noise}}$；径向目标须开启 `bias=True` 或残差跳跃 | 定理 U1 + **推论 U1.1** | `select_onebit_quotient(...)`; `SmallMLP(..., bias=True)` / `SmallResMLP` |
| **2** | 用 $\sigma_i/\sqrt{2\pi}$ 解析中心化 ReLU-ETF，并保持归一化统计可微（`diff_bn`/`diff_ln`） | **定理 U5** | `CenteredETFBlock(..., center_relu=True, norm_mode="diff_bn")` |
| **3** | 低秩读出与归一化保持 FP32；权重/深度锁定后执行两遍重校准 | **定理 U5(2)–(3)** | `CenteredETFBlock.recalibrate_two_pass(batches)` + FP32 读出 |
| **4** | 循环/SSM 发现采用时间常值前置线性 Active-PR Haar 零假设（`n_null >= 24`）+ `0 FP` 未训练对照（绝不单独依赖 $\lambda_+^{\text{free}}$） | **定理 U6(a)–(b)** | `pr_cond_repcore_localize(..., temporal_mode=True, n_null=24)` + `discrepancy_haar_minus_free` |
| **5** | 用 Crouzeix 数值域收缩（$\alpha_W(G) < 0$ / $\|A\|_2 < 1$）审计循环/SSM 耦合，绝不单看特征值 | **定理 U6(c)** | `diagnose_recurrent_stability(mat, mode="continuous"\|"discrete")` |
| **6** | 强制执行三重门控准入（Haar $\wedge$ 置零+符号翻转消融 $\wedge$ 敏感度上限），让有限容量生态自然早停 | **定理 U7(a)–(c)** | `triple_gate_admit(...)` / `ConceptProgram.admit_candidate(...)` |
| **7** | 多概念族受限秩预算在跨族正交化前先用极大极小注水公平分配配额 | **定理 U8(a)–(b)** | `allocate_family_quotas(...)` / `compose_direct_sum_2r(..., max_total_rank=R)` |
| **8** | 锁定冻结 ETF（`bias=False, requires_grad=False`），新概念走 $W_\perp P_\perp$（独立 `wd_perp`）并由 $P_\perp$ 敏感度反馈采集 | **定理 U8(c)(i)–(ii)** | `CenteredETFBlock(..., freeze_etf=True, use_etf_bias=False)` + `split_optimizer_param_groups(wd_base, wd_perp)` |
| **9** | 将多教师 `OutlineScratchpad` 蒸馏到单干推理网络（支持微批分块）并校验 FP64 流式等价（`< 1e-12`） | **定理 U8(c)(iii)** | `distill_to_single_trunk(...)` + `MultiModelOutlineScratchpad.encode(..., chunk_size=...)` + `runtime.verify_streaming_fp64_equivalence(...)` |
| **10** | 监控逐头标量 VJP 与早期 `TrainingHealthProbe` 告警；结合 `"gd_sv15"` 秩交叉校验与正对角 Procrustes 对齐 | 推论 U3.1 + **定理 U5/U8** | `fast_vjp_m4_bending(..., per_head=True)`, `TrainingHealthProbe`, `grassmann_proj_mean(..., r_list="gd_sv15")`, `procrustes_align_frame(...)` |

---

## 认识论总账摘要（50 项 = 不可变 `45` 项 `v1.0.0` + `5` 项 `v1.1.0` `N = 5`）

**合并总计（`50` 项判据）：** **`11 CORROBORATED`、`1 OUTCOME_A`、`21 PARTIAL`、`17 REFUTED`**——完整保留 `v1.0.0` 不可变 `45` 项三层结构（**`8` Tier 1、`34` Tier 2、`3` Tier 3**，`34/34` 个 JSON SHA-256 精确锁定），外加 **`5`** 项独立的 `v1.1.0` 轻量原型验证（`N = 5`）判据（**`3 CORROBORATED`、`2 PARTIAL`、`0 REFUTED`**，`0` 击杀，[`AUDIT_LOG.md`](AUDIT_LOG.md) §5 登记 `6/6` 个 JSON SHA-256；绝不虚增 `v1.0.0` 的 `N = 10` 第一层计数）。

### `v1.1.0` 轻量原型验证计分卡（`D1–D5`，`N = 5`，RTX 4080，`443.12s`）

| 编号 | 验证主题与对应定理 | 门控 | 结论 | `N = 5` 核心实测指标与诚实说明 |
| :-: | :--- | :---: | :---: | :--- |
| **`D1`** | 径向圆锥（`Cor. U1.1`）与直流跑步机（`Thm U5`） | `13/13` | **`CORROBORATED`** | 理论上限 `(d=4)=0.5000`、`(d=32)=0.8916`；`d=4` 无偏 `0.5096` vs 有偏 `0.9791` / ResMLP `0.9673`；`d=32` 无偏 `0.8309`（`x_perp ΔProb=0.2187`）vs 有偏 `0.9216`（`0.0992`）；`diff_bn` `\|g_DC(0)\|=1.08e-10`、`\|\|mu\|\|_2=1.44` vs 分离式 `17.55`（`t p=2.44e-4`），`PR_uncent=8.47` vs `2.23`（`t p=1.07e-4`），`diff_ln PR=5.79`，`sig_R2=0.9199/0.9525` vs `0.8198`；CUDA BF16 对消 `0.0019 → 0.2279 (128) → 0.7376 (512)`。 |
| **`D2`** | 循环因果 Haar 与 Crouzeix（`Thm U6`） | `12/12` | **`CORROBORATED`** | **因果时序 Haar（每粒种子 `36` 槽）：** 未训练 **`0/36`（`0/180`）** 假阳性；非线性 GRU（`lin_R2=-0.0260`，`val_acc=0.8907`）`5/5` 种子 **`k*=3`**，`z=[8.94, 10.49, 8.99]`。**同算子各向异性 `grassmann_proj_mean`（`9` 矩阵/种子，`d_eff=6 < d=16`）：** Voiculescu `λ_+^free=0.7500` **`23.40±1.14` 特征值假阳性（共 `117`，`45/45` 矩阵）** vs 活跃子空间 Haar **`0.00`（`0/45`）**，`disc=+0.2108`（`n=5 p_t=1.35e-6`，`n=45 p_t=7.20e-34`）。**独立 `9` 矩阵 `H^T X` 混杂诊断（无 `/36`）：** `34.80` / `43.40` 尖峰（`disc=-0.0670`）。连续非正规 `α=-0.250 → α_W=+3.682, peak=1.186e+17`；离散非正规 `ρ=0.850 → \|\|A\|\|_2=2.041, peak=8.951e+11`；正规对照 `peak=1.00, risk=False`。*（使用精确符号置换避免 Jordan 伪谱偏移。）* |
| **`D3`** | 开放生态早停与三重门控（`Thm U7`） | `10/10` | **`CORROBORATED`** | 自然早停 `5/5` 种子 **`r_new=[4, 2, 2, 0]`**，`z=[11.61, 11.90, 12.61, 0.27]`，`ov=[0.9992, 0.9963, 0.9948]`，`ortho_max<=2.42e-16`；`D_WH=[0.9967, 2.0496, 3.0684]`（`5/5` 单调）；OU 翻转率（`Borell LB=0.1011`）：`[0.1019, 0.1826, 0.2462]`（`5/5` 单调且 `>=LB`）；三重门控：`Core_A` **`5/5`**（`d_flip=4.0000× d_zero`，`S_pert=1.97`），`Core_B` **`0/5`**，`Core_C` **`0/5`**（`S_pert=24.94`）。 |
| **`D4`** | 公平配额、冻结 ETF 与蒸馏（`Thm U8`） | `13/15` | **`PARTIAL`** *（0 击杀）* | 顺序 GS `min_cap=6.39e-32` vs 注水算法 `quotas=[3,3,3,3], min_cap=0.9828`（`5/5`）；冻结 `bias=False` `drift=0.00, d_cone<=5.55e-17, intr_f64=4.27e-16` vs 解冻 `bias=True`（`leak=0.3630, d_cone=0.0674`）；$P_\perp$ 反馈 `ortho_max=1.97e-16, ov=0.9951`；蒸馏 `R^2=0.9697±0.0011`、`delta_func=0.0303±0.0011`、`ov_u0=0.8807±0.1170`、`delta_sub=0.4479±0.2178`、`delta_cone=0.0049±0.0030`、`composite_c025=0.4491±0.2176`，FP64 流式/分块 `0.00`。*2/15 严格门控未过：FP32 缓冲存储底噪——`core_leak_f32` 均值 `2.33e-8` / 最大 `2.44e-8`（低于 `1e-6` 击杀线 `41×`）；`intr_f32` 均值 `9.70e-8` / 最大 `1.11e-7`。* |
| **`D5`** | 逐头 VJP、健康探针与 `runtime` | `9/11` | **`PARTIAL`** *（0 击杀）* | Head 1 `F_NL=1.0000`（`5/5`）、`D_WH` 均值 `2.0140`（对比混合 `0.0101 / 1.0087`）；`TrainingHealthProbe` `TPR=1.00, FPR=0.00`；分块 `encode` 显存 `134.82 → 74.82 MB`（**节省 `44.50%`**），`rel_max_diff<=2.72e-7`；`runtime` 对比 `scipy` `<=5.33e-15`，子进程零 `torch`/零 `scipy` `rc=(0,0)`，3 层 `d=64` FP64 循环流式 `<=3.33e-16`。*2/11 严格门控未过：2/5 有限 MC `D_WH` 抽样为 `1.9706/1.9721`（低于硬阈值 `>=2.00`）；1–2 ULP FP32 分块 `abs=2.38e-6`（在 `\|y\|_max=8.94`、均值 `8.19` 处；低于硬阈值 `<1e-6`）。* |

### 不可变 `v1.0.0` 三层基石（`45` 项：`8` Tier 1、`34` Tier 2、`3` Tier 3）

| 认识论层级 | 涵盖范围 | 核心状态与已核验证据 |
| :--- | :--- | :--- |
| **第一层（Tier 1）**（`8`） | `v1.0.0`/历史已证定理（`Thm 1a–1b, 3a–3f, 4b`、Part 2 `Thm 1–4`、Part 3 `Thm 1, 4b`、`Thm U1–U3`、`Cor. U3.1`）+ `6` 项历史 + **`U2`**、**`U3`**。 | **`P1_S2_P2`**（1-bit $r_{\text{bend}}$ `11.41×/15.69×`）、**`P1_S3_X1`**（`18.8–22.0×`, 定向 `1.000`）、**`P1_V2_V3`**（LoRA $GL(r)\le 9.41\times 10^{-14}$, `|Z_base|=1.000`, `C_LoRA=1.000`）、**`P1_V2_V6`**（FMNIST `D_WH` 第 `40` 步分叉；去趋势 Char-GPT `attn_qk_E_min` `-0.887`）、**`P1_V2_V10`**（`≤ 5.19e-9`, 安全 CLI）、**`P2_P3`**（`10/10` LOSO `k*=1→2→3`）、**`U2`**（Holm `17/17 < 0.05`：8 护城河 `ETF+SP = 0.7127/0.7041` 胜全部 6 对手含 `M=1`；真实 `G=6` Procrustes 闭环 `0.1733` vs `1.4367`, `FR_res +28.33%`）、**`U3`**（`U3a` `K=32` `PCA32` `7.04×/1.87×`, `d=1024 73.71 ms`; `U3b` `X_few` `ETF=0.9596`, `rho_4pt=+0.9036`, Leap-4 `1Bit_4D=0.8525`）。 |
| **第二层（Tier 2）**（`34`） | `32` 项历史 + **`U1`（`PARTIAL`）** + **`U4`（`REFUTED`）**——可复现规律与真实不可能性壁垒。 | 叠加平坦化（`C1`, `V7`）、秩上限（`P1_S3_C2`）、`HeadQK=0.665` 与全局 `S_struct_trf` 边界（`V2`, `V4`）、单层顿悟打平（`V5`）、近线性 `p_fold` 与 `HTSR Pi_1==0.5000`（`V7`）、`FR` vs `FT` 分叉（`V9`）、`RMSNorm 0.504` / ReLU `b=-1` 坍塌（`sparse_k1` `0.8024→0.5389`）/ $\rho>2$ 壁垒、**`U1`**（`5/5` 对角 `ov=0.983–0.996`; `PerSampleShift 0.4514`; 洁净径向 `0.7976` → 已由 `Cor. U1.1` 解释）、**`U4`**（FMNIST `Loc 0.8427` 与错阈值 1-bit `0.8459/0.8467` 持平；Shakespeare LoRA `TSV_ETF_Polar 34.92` 与调参 `TaskArith 35.66` 及 `NaiveAvg 35.67` 持平）。 |
| **第三层（Tier 3）**（`3`） | `3` 项已替代 Stage-2 判据（`P1_S2_P1`, `P1_S2_P4`, `P1_S2_P5a`）与逐字前代发行版。 | 逐比特归档于 [`archive/README.md`](archive/README.md)：**`6`** 篇中英文旧版论文、**`3`** 份旧版审计总账、**`17`** 份归档 JSON + **`12`** 份原位 Part 1 JSON（`29/29` SHA-256 精确一致）。 |

---

## 安装与 CPU 实测快速上手

需 Python `3.9+`（完整包需 `torch>=2.0`、`numpy>=1.22`、`scipy>=1.9`；**`small_matrix_rmt.runtime` 仅需 `numpy>=1.22`**）。

```bash
pip install -e .                  # 完整五子包微积分
pip install -e ".[runtime]"       # 轻量统计 + FP64 校验（零 torch/scipy）
pip install -e ".[figures]"       # 可选：安装 matplotlib 重绘配图
```

### (a) 6 行零 `torch` / 零 `scipy` `small_matrix_rmt.runtime` 快速上手（实测输出）

```python
import sys, numpy as np
import small_matrix_rmt.runtime as rt  # PEP 562 惰性加载：零 torch、零 scipy
assert "torch" not in sys.modules and "scipy" not in sys.modules
print("t-test:", {k: round(float(v), 6) for k, v in rt.student_t_test([1.0, 2.0, 3.0], [2.5, 3.5, 4.8]).items() if k in ("t_stat", "p_two_sided")})
print("MWU:", {k: round(float(v), 6) for k, v in rt.mann_whitney_u([1.0, 2.0, 3.0], [2.5, 3.5, 4.8]).items() if k in ("u_stat", "p_two_sided")})
print("FP64:", rt.NumpyFP64MLP.from_state_dict_numpy({"fc1.weight": np.random.default_rng(0).normal(size=(4, 3)), "fc1.bias": np.zeros(4)}, activation="relu").forward(np.ones((2, 3))).shape, "auroc=", round(rt.exact_signed_auroc([2.5, 3.5, 4.8], [1.0, 2.0, 3.0])["auroc"], 4), "torch_or_scipy=", ("torch" in sys.modules or "scipy" in sys.modules))
# -> t-test: {'t_stat': -1.815527, 'p_two_sided': 0.145057}
# -> MWU: {'u_stat': 1.0, 'p_two_sided': 0.2}
# -> FP64: (2, 4) auroc= 0.8889 torch_or_scipy= False
```

### (b) 核心 Python 接口（全部统一子模块 — CPU 实测输出）

```python
import numpy as np
import torch
import torch.nn as nn
import small_matrix_rmt as smr
import concept_extraction as ce      # 零重复薄垫片 -> smr.extraction (v1.1.0)
import concept_instantiation as ci   # 零重复薄垫片 -> smr.instantiation (v1.1.0)

print("Versions:", smr.__version__, ce.__version__, ci.__version__)
# -> Versions: 1.1.0 1.1.0 1.1.0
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
# -> Quotient[R2H_Mult]: sign_zero | R_plus_mult | feasible= True
# -> Quotient[Shift_c1.5]: median_sign | R_pos_affine_sym | feasible= True
# -> Quotient[AddShift_Mono]: pairwise_rank | Diff_plus_R | feasible= True
# -> Quotient[PhaseRot_SO2]: angular_sector_1bit | SO2_radial_scale | feasible= True
# -> Quotient[Cyclic_Wrap2pi]: cyclic_parity_1bit | Z_p_cyclic | feasible= True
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

安装后可直接调用 `small-matrix-rmt`（或在 `PYTHONPATH=src` 下运行 `python -m small_matrix_rmt.cli`）。先保存上方 Python 示例生成的 `state_dict` 检查点：

```python
torch.save(resmlp.state_dict(), "resmlp.pt")
for i, mod in enumerate(models):
    torch.save(mod.state_dict(), f"m{i}.pt")
```

全部加载检查点的命令默认使用 **`torch.load(..., weights_only=True)`**（仅对完全受信任的 pickle `nn.Module` 文件显式添加 `--unsafe-pickle`）：

```bash
# 1. instantiate —— 选择对称中心匹配的 1-bit 商并构建规范 ETF 核心
small-matrix-rmt instantiate --noise-geometry Shift_c1.5 --d-in 32 --r 4 --d-hid 32 --mode ETF --json
# -> onebit_spec.quotient: 'median_sign', core.kappa2_sub: 1.0, core.mu_dead: 0.0, core.delta_cone: 0.0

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
# -> compile_mode: 'outline_scratchpad', onebit_spec.quotient: 'median_sign', core.kappa2: 1.0, core.mu_dead: 0.0, core.depth_k: 2, has_scratchpad: True

# 7. benchmark —— O(M d^2) Hutch++ 与推论 U3.1 Output-PCA Stiefel VJP 扩展性基准（耗时随 CPU 负载浮动）
small-matrix-rmt benchmark --widths 32 64 128 --d-out 64 --device cpu --n-probes 64 --n-vjp-dirs 32
# Scalability Benchmark | device=cpu | dtype=torch.float32
#  width |  k2_method |    k2_ms |   k2_err |    m4_ms |    r_pr |      MB
# ----------------------------------------------------------------------
#     32 |      exact |     0.29 |   0.0015 |    30.82 |   14.31 |       -
#     64 |      exact |     0.05 |   0.0192 |     9.18 |   30.54 |       -
#    128 |    hutchpp |     1.45 |   0.0044 |    19.43 |   57.22 |       -
```

*（注：在配对检查点上运行 `compose --mode direct_sum_2r --r 4 --d-out 16` 返回 `mode: 'direct_sum_2r', w_comp_shape: [16, 32], kappa2: 3.8092, rho_lin: 0.5, rho_relu: 1.0`。）*

---

## 核心配图清单（`fig1`–`fig11`）

### `v1.1.0` 动力学与生态学补完配图（`fig9`–`fig11`，`results/v4_dynamical/`）

| 配图 | 文件路径 | 核心科学主线 |
| :--- | :--- | :--- |
| **图 9** | [`figures/fig9_u5_dc_treadmill_and_radial.png`](figures/fig9_u5_dc_treadmill_and_radial.png) | **推论 U1.1 与定理 U5（`D1` `CORROBORATED`）：** 圆锥径向上限（`0.500 / 0.892`）与 $x_\perp$ 泄漏、`2500` 步 `\|\|mu\|\|_2` / `PR_uncent` 曲线（分离式 vs `diff_bn`/`diff_ln`）以及 CUDA BF16 对消悬崖（`0.0019 → 0.2279 → 0.7376`）。 |
| **图 10** | [`figures/fig10_u6_u7_recurrent_crouzeix_ecology.png`](figures/fig10_u6_u7_recurrent_crouzeix_ecology.png) | **定理 U6 与 U7（`D2`–`D3` `CORROBORATED`）：** 因果 Haar **`0/36`**（`0/180`）+ 训练态 GRU `k*=3`、同算子各向异性 `grassmann_proj_mean`（**Voiculescu `23.40` vs 活跃 Haar `0.00`**，`disc=+0.2108`）、Crouzeix 瞬态爆炸 vs 正规对照（`peak=1.00`）、以及 `Gen-0..3` 自然早停（`[4, 2, 2, 0]`）+ Borell OU 翻转与三重门控（`5/5, 0/5, 0/5`）。 |
| **图 11** | [`figures/fig11_u8_fair_quota_distill_tooling.png`](figures/fig11_u8_fair_quota_distill_tooling.png) | **定理 U8 与工具链（`D4`–`D5` `PARTIAL`）：** 顺序 GS 尾族饥饿（`0.000`）vs 注水算法（`>=0.983`）、冻结 ETF 锁定（`d_cone<=5.55e-17, intr_f64=4.27e-16, core_leak_f32<=2.44e-8 [41×]`）、$P_\perp$ 反馈（`ov=0.9951`）、蒸馏 `R^2=0.9697, delta_func=0.0303, ov_u0=0.8807, delta_cone=0.0049` + FP64 流式 `0.00`、逐头 VJP（`F_NL 0.01→1.00`）与 `44.50%` 分块显存节省。 |

### `v1.0.0` 静态统一微积分核心配图（`fig1`–`fig8`，`results/v3_unified/` 与历史）

| 配图 | 文件路径 | 核心科学主线 |
| :--- | :--- | :--- |
| **图 1** | [`figures/fig1_unified_closed_loop_and_gauge.png`](figures/fig1_unified_closed_loop_and_gauge.png) | 统一 $\Theta/\mathcal{G} \leftrightarrow \mathcal{I} \leftrightarrow \mathcal{E} \leftrightarrow \oplus_{\text{ETF}}$ 示意图、5 类架构不变性（`≤ 5.1e-12`）与 `D_WH (Gen < Mem) = 1.000`。 |
| **图 2** | [`figures/fig2_u1_symmetry_center_matching.png`](figures/fig2_u1_symmetry_center_matching.png) | **定理 U1（`U1` `PARTIAL`）：** `9×7` 对称中心热图、4D `PhaseRot` 对手、`PerSampleShift` 边界（`0.4514`）、`NoisyFace_10pct`（`0.9642`）与径向上限（`0.5027` vs `0.7976/0.9269`）。 |
| **图 3** | [`figures/fig3_extraction_identifiability_and_depth.png`](figures/fig3_extraction_identifiability_and_depth.png) | 逆向提取 $\mathcal{E}$（`ProjMean` `+37.6%` vs `SVD-Proj`, `SpecGram` `0/10`）、Voiculescu $\lambda_+^{\text{free}}$ 与零对角 Gram、以及 LOSO 深度阶梯（`k*=1→2→3`）。 |
| **图 4** | [`figures/fig4_u2_outline_scratchpad_wall_breaker.png`](figures/fig4_u2_outline_scratchpad_wall_breaker.png) | **定理 U3（`U2` `CORROBORATED`）：** 突破 8 护城河 `DiamondMoat-D2`（含 `M=1`）+ 真实 `G=6` Procrustes 重提取闭环（`0.1733` vs `1.4367`, `FR_res +28.33%`）。 |
| **图 5** | [`figures/fig5_capacity_dichotomy_and_welch_etf.png`](figures/fig5_capacity_dichotomy_and_welch_etf.png) | **定理 U2：** 三区交叉相变（`Zone A → B → C`）、`ETF-Comp` Welch 下界达成，以及 ReLU `b=-1` / `1-1/ρ` MMSE 界。 |
| **图 6** | [`figures/fig6_u3_vjp_scalability_and_closures.png`](figures/fig6_u3_vjp_scalability_and_closures.png) | **推论 U3.1（`U3a`）** `Haar16 → Haar32 → PCA32`（`7.04×/1.87×`, `d=1024 73.71 ms`）+ **`U3b`** `X_few` `ETF`、`rho_4pt=+0.9036` 与 Leap-4 闭环。 |
| **图 7** | [`figures/fig7_u4_real_data_concept_programs.png`](figures/fig7_u4_real_data_concept_programs.png) | **真实数据（`U4` `REFUTED`）：** FMNIST（`Loc 0.8427` 与错阈值 1-bit `0.8459/0.8467` 持平, `fw/mem=100%`）与 Shakespeare LoRA `r=16`（`TSV_ETF_Polar 34.92` vs 调参 `TaskArith 35.66`）。 |
| **图 8** | [`figures/fig8_dynamics_multigen_and_ecology_roadmap.png`](figures/fig8_dynamics_multigen_and_ecology_roadmap.png) | 因果顿悟提前量（`V5`）、去趋势 Char-GPT 动力学（`V6`）、稀缺数据 `G=6` 收缩（`P3_P5`）与猜想 U4 路线图（已在 `v1.1.0` 升级为 `Thm U7`）。 |

---

## 一键复现与开源协议

- **运行全部 `105` 项 CPU 单元测试（无需 GPU）：**
  ```bash
  CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p "test_*.py" -v
  ```
  涵盖 `36` 项 Part 1（`test_suite.py`）+ `20` 项 Part 2（`test_extraction.py`）+ `18` 项 Part 3（`test_instantiation.py`）+ `14` 项 `v1.0.0`（`test_programming_v1.py`）+ `8` 项 `v1.1.0` 动力学（`test_dynamical_v11.py`）+ `9` 项 `v1.1.0` 零 `torch`/零 `scipy` 运行时（`test_runtime_v11.py`）。
- **核验全部 `40/40` 份锁定 JSON 的 SHA-256 摘要：** `29/29` 历史归档（[`AUDIT_LOG.md`](AUDIT_LOG.md) §3）、`5/5` `v1.0.0` `results/v3_unified/`（[`AUDIT_LOG.md`](AUDIT_LOG.md) §4.1）及 `6/6` `v1.1.0` `results/v4_dynamical/`（[`AUDIT_LOG.md`](AUDIT_LOG.md) §5.1）。
- **`v1.1.0` 轻量原型 GPU 套件（`D1`–`D5`，`N = 5`）：** `python experiments/v4_dynamical/run_d_all.py --run`（NVIDIA GeForce RTX 4080 耗时 `443.12s` / `7.4 min`；省略 `--run` 仅重汇总 [`results/v4_dynamical/`](results/v4_dynamical/) 下现有 `6/6` 份严格有限 JSON）。
- **`v1.0.0` 统一 GPU 套件（`U1`–`U4`，`N = 10`）：** `python experiments/v3_unified/run_u_all.py --run`（RTX 4080 耗时 `3,431.96s` / `57.2 min`；省略 `--run` 仅重汇总 `results/v3_unified/` 下现有 `5/5` 份严格有限 JSON）。
- **旧版 `v0.2.0` GPU 套件（`V1`–`V10`）：** `python experiments/v2/run_v2_all.py --run`（RTX 4080 耗时 `4,183.0s`；省略 `--run` 仅重汇总不可变 `results/v2/*.json`）。

本项目采用 [MIT 开源协议](LICENSE) 发布，BibTeX 引用格式见 [`README.md`](README.md#citation--license)。
