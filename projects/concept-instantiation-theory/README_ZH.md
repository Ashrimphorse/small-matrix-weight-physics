# 概念实例化窗口、1-bit 尺度商种子与可逆闭环理论（`concept_instantiation`）

[![Version: 0.1.0](https://img.shields.io/badge/version-0.1.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20%E9%A2%86%E5%9F%9F%E4%B8%AD%E7%AB%8B-purple.svg)](PAPER_ZH.md)

**神经网络训练何时才真正将隐概念*实例化*到极小权重矩阵中（而非陷入惰性核锁死、捷径饥饿或记忆化）？1-bit 符号监督能否在极端幅值污染下充当精确的尺度商去噪器与低 Leap 课程锚点？提取出的概念核又能否在多代闭环中反复重实例化而不发生权重空间坍塌？**

> **导航：** [中文研究论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [English Paper (`PAPER.md`)](PAPER.md) · [English README (`README.md`)](README.md) · [预注册审计与证伪台账 (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [父仓库 (`small-matrix-weight-physics`)](../../README_ZH.md) · [第 2 部分伴随项目 (`posthoc-concept-extraction`)](../posthoc-concept-extraction/README_ZH.md)

> [!NOTE]
> **归属与范围说明（Attribution / Scope）：** 核心猜想与结构设计由人类作者提出；数学证明、代码实现、实验运行与审计台账条目由 AI 协助生成，公开提供以供复现与检验。作者本人无法独立逐行验证全部证明步骤，鼓励读者通过随附脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行核查。本仓库是对“AI 辅助猜想 → 对抗审校 → 证明 → 预注册实验 → 独立审计”工作流的公开记录，不宣称已通过同行评审。

---

## 15 秒速览：四大理论支柱

第 2 部分（`concept_extraction` v0.1.0）在零真实数据下解决了**反向提取算子** $\mathcal{E}: (\theta^{(1)}, \dots, \theta^{(M)}) \mapsto (\widehat{\Pi}_{\mathcal{S}_0}, W_{\text{core}})$。`concept_instantiation v0.1.0` 形式化了**正向实例化算子** $\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto \theta$，并闭合了**双向闭环动力学** $\mathcal{I} \leftrightarrow \mathcal{E}$ —— 全部定理与实验严格建立在三个 100% 领域中立的纯数学原语之上（`r=4, d=32` 连续子空间、$\mathbb{Z}_{17}/\mathbb{Z}_{23}$ 代数群、持续漂移 Ornstein–Uhlenbeck 隐状态序列）：

| 支柱 | 解决的核心问题 | 核心定理 / 算子 | 经审计 Stage 2 关键结果（`N=10`，无修饰） |
| :--- | :--- | :--- | :--- |
| **1. 有效实例化窗口**（$\mathcal{I}$） | 将真正的权重空间概念实例化与惰性 NTK 锁死、梯度饥饿捷径、过强 WD 坍塌及 Leap-$\ge 4$ 鞍点停滞严格分离。 | Thms 1a–1b；`generate_primitive1_dataset`、`generate_zp_split` | **`P1`（`6/7`）：** 双检查点反捷径门控 **`AUROC = 1.0000`（`p₂ = 4.65e-08`）**；等宽惰性 NTK `ov = 0.172` 对比富特征 `0.996`（`p₂ = 0.00195`）；`ResMLP` 抵抗 AdamW `wd=15`（`ov = 0.870`），而齐次 MLP 归零坍塌（`‖W₁‖ = 5.55e-26`）。 |
| **2. 1-bit 种子导向训练** | 将 $\operatorname{sign}(y)$ 作为精确 $\mathbb{R}_{>0}$ 尺度商去噪器与低 Leap / 隐状态课程锚点，并刻画精确不可能性边界。 | Thms 2a–2b；`rank_norm_transform`、`adaptive_mad_delta`、`log_sign_transform`、`exact_kalman_filter_ou`、`build_zp_aux_targets` | **`P2`（`3/5`）& `P3`（`2/3`）：** 在 `R2/R2H` 上相对全部 5 种线性幅值损失将 `nuisLeak` 压低 **`5.99×–8.06×`**（MLP）/ **`3.36×–7.85×`**（ResMLP），相对 `rank_norm`/`log_sign` 压低 **`4.61×–7.57×`**（MLP）/ **`3.64×–4.73×`**（ResMLP，`p₂ = 0.00195`）；纯核 `RMSNorm = 0.5043`。Leap-4 `1Bit_Aligned = 0.850` 对比从头 `0.499`；OU `1Bit_Axis0` `conv0 = +0.285` 对比 `Huber_Corrupt +0.158`（`p₂ = 0.00195`）。 |
| **3. 重实例化几何、容量与多代闭环** | 刻画最大化下游迁移的核几何、映射极小矩阵协同与冲突分界，并区分锚定收缩与纯自繁殖坍塌。 | Thms 3a–3c；`build_geometry_core`、`compute_cone_metrics` | **`P4`（`2/5`）& `P5`（`2/3`）：** `ETF`（`κ₂=1.000, μ_dead=0.000, aper=0.125`）碾压 `ZeroPad_RankR`（`+16.0% FR, 快 13.3×`）；`d=16` 在 `K=3`（`ρ_ReLU=1.5`）骤降 `-19.8%` 并在 `K=8` 崩至 `min=0.499`。稀缺数据 `G=6` `ETF` 击败 `Fresh_SingleGen_M3` 达 **`+0.436 ov / +19.0% FR`**（`p₂ = 0.00195`），并实现 `g0=0.448 → g3=0.992` 自愈。 |
| **4. 可逆性与缺陷分解**（$\mathcal{I} \leftrightarrow \mathcal{E}$） | 定量刻画规范商空间上的闭合度，并将往返误差分解为子空间损失 $\delta_{\text{sub}}$、锥/谱畸变 $\delta_{\text{cone}}$ 与滞回 $\delta_{\text{func}}$。 | Thms 4a–4b；`compute_round_trip_defect`、`seed_stratified_perm_spearman` | **`P6`（`1/3`）：** 全部解耦 10k 次置换 Spearman 通过：固定 `δ_cone=0` **`ρ = +0.9654`（`p₂ = 0.00010`）**，固定 `δ_sub=0` **`ρ = +0.8047`（`p₂ = 0.00010`）**，`6a` 复合修复前 `+0.9338`（修复 #2 后 **`+0.9848`**）。`6c` 未配对 $\mathbb{Z}_{17}$ 诚实报告零结果 `AUROC = 0.3333 (p₂ = 0.429)`。 |

![支柱 1：三机制实例化窗口、反捷径门控与 Z_17 顿悟分叉](figures/fig1_pillar1_window.png)

*支柱 1（`P1`，`N=10` 种子/单元）：`5L ReLU MLP` 与 `Pre-RMSNorm ResMLP` 三机制相图、等宽 `d_hid=256` 惰性 NTK 对比富特征学习、双检查点反捷径门控（`AUROC = 1.0000`）与 $\mathbb{Z}_{17}$ 数据比例分叉。*

![支柱 2b：跨 Leap-4、污染 Z_23 与隐状态 OU 序列的 1-bit 概念锚点课程](figures/fig3_pillar2b_curriculum.png)

*支柱 2b（`P3`，`N=10` 种子/单元）：抗污染 Leap-4 锚定（`3a`）、仅训练集幅值污染 $\mathbb{Z}_{23}$ `f=0.45` 余弦学习率顿悟与诚实披露 `WD_Only (wd=2.0)`（`3b`）、以及因果 OU 隐状态探针对比 `Oracle_Kalman`、`Linear_RawX`、`MSE_Corrupt` 与 `Huber_Corrupt`（`3c`）。*

![支柱 3c：标准、稀缺数据与污染初值自愈三种机制下的 G=6 多代闭环](figures/fig5_pillar3c_multigen.png)

*支柱 3c（`P5`，`G=6`，`M=3`，每代严格抽取全新独立数据与任务）：`Anchored_ProjMean_ETF` 收缩与累积效应对比 `Fresh_SingleGen_M3`、`Anchored_NaiveAvg`、`Anchored_SVD_NaiveAvg_Raw` 及新学生替换 `PureSelfBreed`（`init_w1=None`）。*

---

## 30 秒安装与快速上手

**100% 独立安装与运行：** 仅需 Python `3.9+`、`numpy`、`scipy` 与 `torch`（可选 `[figures]` 附加依赖：`matplotlib`）；**零 `small_matrix_rmt` 且零 `concept_extraction` 运行时依赖**。

```bash
pip install -e .
```

```python
import numpy as np
import concept_instantiation as ci

# 1. 原语 I 连续子空间（严格三路不相交划分，验证 JB <= 0.55）
ds = ci.generate_primitive1_dataset(
    n_tr=1000, n_few=250, n_va=500, d_in=32, r=4,
    regime="R2H_NuisMod_Heavy", seed=0,
)
sign_invar = bool(np.array_equal((ds["splits"]["tr"]["y"] > 0), (ds["splits"]["tr"]["y_clean"] > 0)))
print("Prim I:", {"jb_tr": round(ds["jb_bnew_given_bsrc_tr"], 4), "sign_invar": sign_invar})
# -> Prim I: {'jb_tr': 0.532, 'sign_invar': True}

# 2. 等范数双几何不变量对比：ETF 对比 ZeroPad_RankR ([U_0; 0])（Thm 3a）
for mode in ("ETF", "ZeroPad_RankR"):
    core = ci.build_geometry_core(ds["U0"], mode=mode, d_hid=32, seed=0)
    cm = ci.compute_cone_metrics(core["W_core"], ds["U0"], n_z=4096, seed=0)
    print(mode, {k: round(cm[k], 4) for k in ("kappa2_sub", "cone_aperture", "mu_dead", "delta_cone")})
# -> ETF {'kappa2_sub': 1.0, 'cone_aperture': 0.125, 'mu_dead': 0.0, 'delta_cone': 0.0}
# -> ZeroPad_RankR {'kappa2_sub': 1.0, 'cone_aperture': 0.0, 'mu_dead': 0.9365, 'delta_cone': 0.9365}

# 3. v0.1.0 定理 4b 精确零行边界（修复 #2：返回 sqrt(2) 与 2 - 1/r）
etf_core = ci.build_geometry_core(ds["U0"], mode="ETF", d_hid=32, seed=0)["W_core"]
defect = ci.compute_round_trip_defect(
    etf_core, ds["U0"], fr_core=0.50, fr_oracle=0.98, U_hat=np.zeros((0, 32))
)
print("0-row defect:", {k: round(defect[k], 4) for k in ("delta_sub", "delta_cone")})
# -> 0-row defect: {'delta_sub': 1.4142, 'delta_cone': 1.75}

# 4. 原语 III 精确解析 Kalman 滤波稳态理论上限（引理 A.11）
ou = ci.generate_ou_sequence_dataset(n_tr=200, n_few=50, n_va=100, seed=0)
kf = ci.exact_kalman_filter_ou(ou["splits"]["va"]["ds_obs"])
print("Kalman OU:", {k: round(kf[k], 4) for k in ("P_T", "P_inf", "sigma_eff", "r2_kalman_theory")})
# -> Kalman OU: {'P_T': 0.1564, 'P_inf': 0.1564, 'sigma_eff': 0.5991, 'r2_kalman_theory': 0.7678}
```

---

## 无修饰 Stage 2 总台账（`results/`）

**Stage 2 总结论：** **`0 击杀触发（0 KILL TRIGGERS） | 6/6 诚实部分通过（核心机制强力佐证）`** —— 全部 `7` 份不可变 JSON 均通过严格有限性校验（`allow_nan=False`）、零 `small_matrix_rmt` 导入、`max_norm_rel_err = 8.37e-09 << 1e-6`、`JB <= 0.5335 <= 0.55` 及逐比特 SHA-256 校验（[`AUDIT_LOG.md`](AUDIT_LOG.md)）。

| 编号 | 裁定（`通过子项`） | 击杀? | 核心佐证（严格双侧 `p₂`，`N=10`） | 相对严格预注册门控的精确未达项 |
| :-: | :---: | :-: | :--- | :--- |
| **P1** | **`PARTIAL`**（`6/7`） | 否 | 反捷径门控 **`AUROC=1.0000`（`p₂=4.65e-08`）**；惰性 NTK `d=256` `ov=0.172` 对比富特征 `0.996`（`p₂=0.00195`）；过 WD 下 MLP 崩至 `5.55e-26 / 3.88e-11`（`ResMLP` 抵抗：`ov=0.870`）；Leap-4 `va=0.501`；$\mathbb{Z}_{17}$ `0.367→0.931`（`wd=0` 范数膨胀 `56.1×`）。 | 匹配 `wd=2e-2` 下 `Shortcut_99.5` 得 `ov=0.455, FR=0.682`（`Win - SC = +0.530 ov / +17.3% FR, p₂=0.00195`，通过非击杀 `+0.40 ov`，未达严格 `ov≤0.25` 与 `+20% FR`）。 |
| **P2** | **`PARTIAL`**（`3/5`） | 否 | `R1` `1bit - mse = +0.422 ov / +13.4% FR`（`p₂=0.00195`）。`R2/R2H`：MLP 与 ResMLP 双架构均击败全部 5 种线性幅值损失，且相对 `rank_norm`/`log_sign` 压低 `nuisLeak` 达 **`4.61×–7.57×`**（MLP）/ **`3.64×–4.73×`**（ResMLP，`p₂=0.00195`）。径向 `pure_core_rmsnorm=0.5043`、`sign_pos_rad=0.5037`。 | `Shift_c1.5`：`1bit - rn = -0.1274 ov`（MLP，`p₂=0.00195`）；`AsymBias_0.5`：`-0.0918 ov`（`p₂=0.00391`，距 `-0.10` 差 `0.0082`；ResMLP `-0.0589, p₂=0.084`）。`huber_centered` 径向 `=0.8271`（较 RMSNorm `+0.323`，未达 `≥0.88`）。 |
| **P3** | **`PARTIAL`**（`2/3`） | 否 | `(3a)` Leap-4 `1Bit_Aligned=0.850 / ov_w=0.997` 击败 `Scratch 0.499`、`cMSE 0.553`、`cHub 0.788`、`WrongBasin 0.497`（`p₂=0.00195`）。`(3b)` $\mathbb{Z}_{23}$ `1Bit_Cyclic_Corrupt=0.437` 在 `10/10` 种子击败 `Scratch 0.265`、`cMSE 0.045`、`cHub 0.043`、`RandomLookup 0.070`、`WrongOp_Mult 0.175`（`p₂=0.00195`）。`(3c)` `BothAxes ov=0.733`；`Axis0` `vT0=+0.562`（达 Oracle `74.3%`）、`conv0=+0.285` 对比 `Huber_Corrupt +0.158`（`p₂=0.00195`）；`Nuisance < Scratch`（`-0.213, p₂=0.00195`）。 | `(3c)` `Axis0/Huber_Corrupt ov = 1.503×`（`p₂=0.00195`，未达 `2.0×`）；梯度裁剪稳定后的 `MSE_Corrupt vT0` 差 `+0.031 (p₂=0.0645)`（`conv0` 仍 `+0.178, p₂=0.00195`）。详见下方披露 #2–#4（`WD_Only=0.719`、`3a` 锚点维数不对称）。 |
| **P4** | **`PARTIAL`**（`2/5`） | 否 | `(4a)` 精确 `ETF`（`κ₂=1.000, aper=0.125, μ_dead=0.000`）击败 `ZeroPad_RankR`（`+16.0% FR, 13.3×`）、`HalfCone`（`+11.4%, 4.67×`）、`HeavyTail`（`+3.3%, 1.96×`）、`Scratch`（`+34.4%, 6.08×`，`p₂=0.00195`）。`(4b)` `d=16`：`K=1..2` 平坦（`0.952/0.950`），`K=3` 骤降（`min=0.749, p₂=0.00195`），`K=8` Welch 坍塌（`min=0.499`）。 | `ETF - HeavyTail(κ₂=3.046)` = `+3.30% FR`（距 `+4%` 差 `0.7%`）；`ETF vs Proj_Aniso` AdamW `st75` `p₂=0.156`（SGD75 对比 `Proj_Iso`：`1.76×, p₂=0.0039`）；`d=16` 概念内 `FR K4-K1=+0.034 (p₂=0.131; ov +0.128 p₂=0.0039; d=32 ov +0.223 p₂=0.0020)`。 |
| **P5** | **`PARTIAL`**（`2/3`） | 否 | `(5b)` **稀缺数据（`n=600`）**：`ETF (0.840/0.739)` 碾压 `Fresh_SingleGen_M3 (0.404/0.549)` 达 **`+0.436 ov / +19.0% FR`**（`p₂=0.00195`）及 `PureSelfBreed (0.137/0.562)`。`(5c)` 自愈：`g0=0.448/0.544 → g3=0.992/0.927`（`p₂=0.00195`）。`(5a)` 击败 `NaiveAvg (+16.9%)`、`SVD_Raw (+27.0%)`、`PureSelfBreed (+9.9%)`（`p₂=0.00195`）；与 `Proj` 诚实持平（`0.930 vs 0.927, p₂=0.676`）。 | `(5a)` `n=4000` 下 `Fresh_SingleGen_M3` 已饱和（`0.988/0.919`；`ETF - Fresh = +0.87% FR, p₂=0.0195`，未达 `+8%`），`PureSelfBreed (n_sb=4000)` 衰减 `-11.5% FR`（`ov=0.961`），符合 $\sigma_{\text{drift}}^2=\Theta((d-r)/n_{\text{sb}})$。 |
| **P6** | **`PARTIAL`**（`1/3`） | 否 | `(6b)` 固定 `δ_cone=0` **`ρ=+0.9654`（`within=+0.9829, p₂=0.00010`）**；固定 `δ_sub=0` **`ρ=+0.8047`（`within=+0.8516, p₂=0.00010`）**；`6a` 复合修复前 `+0.9338`（修复 #2 后 **`+0.9848`**，`p₂=0.00010`）。`(6a)` `WinETF`（`d_func=0.0435`）击败 `SVD_Raw (+0.355)`、`Lazy (+0.453)`、`WD (+0.480)`（`p₂=0.00195`）。 | `(6a)` `WinETF` `d_sub=0.163`（门控 `≤0.15`）、`d_func=0.0435`（门控 `≤0.03`，击杀 `>0.08`）。`(6c)` 未配对 $\mathbb{Z}_{17}$ 对（`G9≥0.85`：`6/10` 对比 `8/10`）报告诚实零结果 **`AUROC=0.3333 (p₂=0.429)`**（稀疏 DFT 频率多重性）。 |

> [!WARNING]
> **6 项强制方法学披露与 2 项 `v0.1.0` 修复摘要（完整原文见 [`AUDIT_LOG.md`](AUDIT_LOG.md) 与 [`PAPER_ZH.md`](PAPER_ZH.md) 第 7 节）：**
> - **D1（`G2` 划分范围）：** `P4(4a)`（`Proj_Iso`）与 `P6(6a)`（`Window_*`）的冻结 `B_new` 读出头拟合在 `X_tr (n=4000)` 而非 `X_few (n=500)`；`X_va` 严格不相交且 `JB <= 0.534`。
> - **D2（`P3(3a)` 锚点不对称）：** `1Bit_Aligned` 使用 4 维 Leap-1 半空间（`d_aux=4`），`Clean/Corrupt_MSE/Huber` 使用 1 维 Leap-2 `y`（`d_aux=1`）；干净条件下 `Clean_MSE` 收敛更快（`235` 对比 `355` 步，`p₂=0.0156`）。
> - **D3（`P3(3b)` 权重衰减主导边界）：** 在 $\mathbb{Z}_{23}$ `f=0.45` 上，**`WD_Only (wd=2.0) = 0.719`** 击败 `1Bit_Cyclic_Corrupt (wd=1.0) = 0.437`（`p₂=0.00391`）；在匹配 `wd=1.0` 下，`1Bit_Cyclic_Corrupt` 于 `10/10` 种子击败全部 5 个对照（`p₂=0.00195`）。
> - **D4（`P3(3c)` 梯度裁剪与 `Huber_Corrupt`）：** `MSE_Corrupt` 施加了 `clip_grad_norm_(100.0)`（`vT0 +0.031, p₂=0.0645; conv0 +0.178, p₂=0.00195`）；`Axis0/Huber_Corrupt` `ov=1.503×`（`p₂=0.00195`，未达 `2.0×`），同时 `conv0 +0.285 vs +0.158`。
> - **D5（`P5` `n_sb=4000` 与 `5c`）：** `Standard PureSelfBreed` 使用 `n_sb=4000`（`-11.5% FR`）对比 `ScarceData n_sb=600`（`0.137/0.562`）；`5c` 中 `PureSelfBreed g=0` 使用真实标签（故 `5c` 仅评估 `Anchored_ProjMean_ETF` 自愈能力）。
> - **D6（`P6(6c)` 诚实零结果）：** 任意未配对 $\mathbb{Z}_{17}$ 种子得出 `AUROC=0.3333 (p₂=0.429)`，源自独立稀疏 DFT 频率选择多重性。
> - **`concept_instantiation v0.1.0` 修复：** (a) `make_disjoint_splits(n_few=0)` 空划分防护（测试 #17）；(b) `compute_round_trip_defect` 在 0 行 `U_hat`/零核下返回精确 Thm 4b 边界 `(√2, 2-1/r)`（测试 #18；不可变 Stage 2 JSON 按修复前计算保守得出 `sp_comp_6a = +0.9338`，修复后为 `+0.9848`）。

---

## 已核验前沿定位对比（arXiv / GitHub / Hugging Face）

| 相关工作 / 仓库（均已核验） | 研究主题 | 与 `concept_instantiation v0.1.0` 的核心差异 |
| :--- | :--- | :--- |
| Jacot et al.（[`1806.07572`](https://arxiv.org/abs/1806.07572)）、Chizat et al.（[`1812.07956`](https://arxiv.org/abs/1812.07956)）、Yang & Hu $\mu\text{P}$（[`2011.14522`](https://arxiv.org/abs/2011.14522)） | 惰性/NTK 与富特征学习缩放 | 支柱 1 将惰性锁死、饥饿捷径、WD 与 Leap-$\ge 4$ 墙统一为可由提取门控认证的窗口 $\mathcal{W}_{\text{eff}}$。 |
| Abbe et al.（[`2202.08658`](https://arxiv.org/abs/2202.08658)、[`2302.11055`](https://arxiv.org/abs/2302.11055)、[`2306.16921`](https://arxiv.org/abs/2306.16921)）、Lyu et al.（[`2311.18817`](https://arxiv.org/abs/2311.18817)）、Tian（[`2509.21519`](https://arxiv.org/abs/2509.21519)） | Leap 复杂度、稀疏优先数据课程、顿悟二分 | 补全精确 RKHS 参数范数分叉（Thm 1b）与 1-bit 符号锚点维度坍缩（`d_in → r`）。 |
| Plan & Vershynin（[`1109.4299`](https://arxiv.org/abs/1109.4299)、[`1202.1212`](https://arxiv.org/abs/1202.1212)、[`1502.04071`](https://arxiv.org/abs/1502.04071)）、Sun–Zhou–Fan（[`1706.06991`](https://arxiv.org/abs/1706.06991)）、Hodgkinson–Mahoney（[`2006.06293`](https://arxiv.org/abs/2006.06293)） | 1-bit 压缩感知、自适应 Huber、优化器乘性噪声 | 针对干扰调制的*观测*缩放；证明相对 `rank_norm`/`log_sign` 的 `4.61×–7.57×`（MLP）/ `3.64×–4.73×`（ResMLP）`nuisLeak` 优势（相对线性幅值损失为 `5.99×–8.06×` / `3.36×–7.85×`）及平移/径向失效边界。 |
| *GrokTransfer*（[`2504.13292`](https://arxiv.org/abs/2504.13292)）、Panigrahi et al.（[`2410.05464`](https://arxiv.org/abs/2410.05464)）、[`Sea-Snell/grokking`](https://github.com/Sea-Snell/grokking)、[`shuai-huang/1Bit-CS`](https://github.com/shuai-huang/1Bit-CS)、[`microsoft/bitnet-b1.58-2B-4T`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) | 连续嵌入迁移、中间检查点蒸馏、1-bit CS/权重低比特压缩 | 1-bit *概念种子监督*（区别于权重压缩与人工标注 CBM [`2007.04612`](https://arxiv.org/abs/2007.04612)）。 |
| Papyan et al.（[`2008.08186`](https://arxiv.org/abs/2008.08186)）、Galanti et al.（[`2112.15121`](https://arxiv.org/abs/2112.15121)）、Adler & Shavit（[`2409.15318`](https://arxiv.org/abs/2409.15318)） | 神经坍缩 ETF 与叠加态计算复杂度下界 | 双重 $(\kappa_2, \mu_{\text{dead}})$ 重实例化定律与极小矩阵 `ρ_ReLU=1 → ρ_lin=2` 三区跨越。 |
| Shumailov et al.（[`2305.17493`](https://arxiv.org/abs/2305.17493)）、MAD（[`2307.01850`](https://arxiv.org/abs/2307.01850)）、Dohmatob et al.（[`2402.07712`](https://arxiv.org/abs/2402.07712)）、Gerstgrasser et al.（[`2404.01413`](https://arxiv.org/abs/2404.01413)）、Mobahi et al.（[`2002.05715`](https://arxiv.org/abs/2002.05715)） | *数据空间*模型坍塌与 *Hilbert 空间*自蒸馏 | 研究每代严格新数据/新任务下的*权重空间* `E ∘ I` 闭环（收缩对比纯自繁殖坍塌）。 |
| Cruttwell et al.（[`2103.01931`](https://arxiv.org/abs/2103.01931)）、[`ACE`](https://github.com/joshseth/cores)（[`2602.22600`](https://arxiv.org/abs/2602.22600)）、[`unisub`](https://github.com/toshi2k2/unisub)（[`2512.05117`](https://arxiv.org/abs/2512.05117)）、[`SPD`](https://github.com/goodfire-ai/spd)（[`2506.20790`](https://arxiv.org/abs/2506.20790)）、`SWD`（[`2608.03913`](https://arxiv.org/abs/2608.03913)）、[`Weight-sparse`](https://arxiv.org/abs/2511.13653) | 梯度透镜与单向（`E` 侧）电路/子空间提取 | 面向标准稠密极小矩阵的双向 $\mathcal{I} \leftrightarrow \mathcal{E}$ 回缩与解耦 $(\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$ 分解。 |

---

<details>
<summary><strong>全部 6 张论文图表预览（`fig1`–`fig6`）（点击展开）</strong></summary>

| 图表 | 说明 |
| :--- | :--- |
| ![Fig 1](figures/fig1_pillar1_window.png) | **图 1：** 支柱 1 — 三机制相图、等宽惰性 NTK `d=256`、反捷径门控（`AUROC=1.0000`）与 $\mathbb{Z}_{17}$ 分叉（`P1`）。 |
| ![Fig 2](figures/fig2_pillar2_onebit_quotient.png) | **图 2：** 支柱 2a — `MLP` 与 `ResMLP` 上 `1bit_bce` 对比线性幅值与压缩连续损失、平移/非对称偏置坍塌与径向不可能性（`P2`）。 |
| ![Fig 3](figures/fig3_pillar2b_curriculum.png) | **图 3：** 支柱 2b — Leap-4 锚定（`3a`）、幅值污染 $\mathbb{Z}_{23}$ `f=0.45` 顿悟（`3b`）与因果 OU 隐状态探针（`3c`，`P3`）。 |
| ![Fig 4](figures/fig4_pillar3_geometry_capacity.png) | **图 4：** 支柱 3a/3b — 重实例化几何（`ETF` 对比 `ZeroPad_RankR`、`HalfCone`、`HeavyTail`、`Proj`、`SVD_NaiveAvg_Raw`）及 `d=16/32` 协同-冲突跨越（`P4`）。 |
| ![Fig 5](figures/fig5_pillar3c_multigen.png) | **图 5：** 支柱 3c — `Standard_n4000`、`ScarceData_n600` 与 `Corrupted_g0_SelfHeal` 三种机制的 `G=6` 多代轨迹（`P5`）。 |
| ![Fig 6](figures/fig6_pillar4_reversibility.png) | **图 6：** 支柱 4 — 端到端缺陷机制（`6a`）、解耦 `δ_sub` 与 `δ_cone` 10k 次置换 Spearman（`6b`）与未配对 $\mathbb{Z}_{17}$ 诚实零结果（`6c`，`P6`）。 |

</details>

## 复现与单元测试

```bash
# 安装独立子包并运行单元测试（含修复 #1 测试 #17 与修复 #2 测试 #18）
pip install -e .
python -m unittest discover -s tests -p "test_*.py" -v

# 直接从归档 results/*.json 重新生成全部 6 张论文图表
python scripts/plot_ci_figures.py
```

全部 7 份不可变 Stage 2 JSON 归档于 [`results/`](results/)，完整 64 位 SHA-256 校验和见 [`AUDIT_LOG.md`](AUDIT_LOG.md)。`scripts/run_*.py` 为保留原始研究冲刺布局的归档溯源脚本（原始运行曾通过 `PYTHONPATH` 只读导入 `concept_extraction v0.1.0`）；公开打包的 `src/concept_instantiation/` v0.1.0 运行时 100% 独立，**零 `small_matrix_rmt` 且零 `concept_extraction` 依赖**。

## 许可与引用

基于 [MIT 协议](LICENSE) 开源。

```bibtex
@misc{concept_instantiation_theory_2026,
  title        = {Concept Instantiation Windows, 1-Bit Scale-Quotient Seeds, Multi-Generation Contraction, and Reversible Closed-Loop Theory},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source subproject (concept\_instantiation v0.1.0), small-matrix-weight-physics},
  note         = {MIT License; includes immutable Stage 2 audit ledger (0 kill triggers, 6/6 honest partial)}
}
```
