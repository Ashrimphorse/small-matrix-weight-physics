# 小矩阵权重物理学（`small_matrix_rmt`）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER_ZH.md)

**为什么微小神经网络压得越聪明，传统权重体检反而越觉得它是白噪声？——以及如何在完全不用数据的情况下，给小矩阵做体检、抓破损、判迁移。**

> **文档导航：** [英文论文 (`PAPER.md`)](PAPER.md) · [中文完整论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [英文主页 (`README.md`)](README.md) · [透明预注册审计与证伪总账 (`AUDIT_LOG.md`)](AUDIT_LOG.md)

> [!NOTE]
> **署名与范围声明（Attribution / Scope）：** 本项目的核心猜想与结构设计由人类作者提出；数学证明、实验代码与审计日志在 AI 辅助下生成，并全部公开以供独立复现。作者无法独立逐行解释每一条证明步骤，欢迎读者通过本仓库提供的脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行检验。本仓库是对一次“AI 辅助：猜想 → 证明 → 实验 → 对抗审计”研究流程的公开记录，不代表经过传统同行评议的正确性背书。

---

## 5 秒看懂：这个项目和你有什么关系？

经典的单层权重体检指标（如 HTSR / WeightWatcher）默认网络层足够宽、每个方向只存一个特征，因而期待看到重尾奇异值尖峰。但在微型权重矩阵（`16×16`、`32×32`）里，把更多特征塞进更少的维度反而会把奇异值**压平**成类似随机白噪声的分布——与此同时，打乱跨层连线会让准确率直接跌回瞎猜，而每一层的单层谱却纹丝不动。

**这个仓库能帮你做什么：**

| 适用人群 / 场景 | 你能直接获得什么 |
| :--- | :--- |
| **无数据模型体检（`small_matrix_rmt`）** | 无需任何数据，约 50 毫秒即可检测微型或压缩 PyTorch MLP、ResMLP 与小 Transformer；即便单层谱看起来扁平，也能抓出跨层置换破损、非线性坐标系旋转，以及（在纯前馈 MLP 上）随机标签死记硬背器。 |
| **迁移前门控与分层重置参考** | 零目标数据对比两个独立训练的源检查点（`Z_core`），在 `97.1%` 的情况下拒绝无关或死记硬背的负对照模型（盲目保留第 1 层为 `0%`），并干净地重置后期过特化层。 |
| **零粉饰、预注册的深度学习物理结论** | 跨越 4 大现代小架构家族（ReLU/带偏置 ReLU/GELU/SiLU、4–5 层深 MLP、Pre-RMSNorm ResMLP、2 层 Transformer）检验 6 大定律，全部 19 项预注册判据公开计分（`2` 证实、`1` 结论 A、`7` 部分、`9` 证伪——所有失败与反转如实记录）。 |

![无数据小矩阵诊断对比经典 HTSR](figures/fig3_continuous_fusion_and_memorizer.png)

*在留出种子诊断池（`16×16` 与 `32×32`）上，经零分布校准的 `S_struct` 远比单层 HTSR 更能将完好的折叠电路与噪声、弱模型、断层破损及伪造尖峰区分开；最薄弱环节 `Z_align_min` 能抓住深层网络中的单一破损接口；严格定向跨层对齐则在非零线性相关下依然能分离前馈泛化器与随机记忆器。*

---

## 30 秒安装与上手

需 Python `3.9+` 与 `setuptools>=77.0.3`（PEP 639 许可证元数据）；安装核心包或附带 `.[figures]` 以重绘论文配图：

```bash
pip install -e .
# 可选：安装 matplotlib 以运行 scripts/generate_figures.py
pip install -e ".[figures]"
```

```python
import small_matrix_rmt as smr

mlp = smr.SmallMLP([32, 32, 32, 1], activation="relu", bias=False)
diag = smr.diagnose_model(mlp, n_probes=2048, n_rot=16)
print({k: round(diag[k], 4) for k in ["S_struct", "m3_Z_align_min", "m4_F_NL", "m4_r_bend", "m4_Z_rot_joint_max"]})

# 注：n_rot 仅适用于 MLP；SmallTransformer 因缺失 p_rot, p_fold 支柱，S_struct 闭环失效返回 None。
trf = smr.SmallTransformer(vocab_size=17, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=1)
tdiag = smr.diagnose_model(trf, n_probes=512)
print({
    "attn_qk_kappa2": round(tdiag["attn_qk_kappa2_mean"], 4),
    "m3_Z_comp_max": round(tdiag["m3_Z_comp_max"], 4),
    "ffn_Z_min": round(tdiag["ffn_m3_Z_align_min"], 4),
    "m4_F_NL": round(tdiag["m4_F_NL"], 4),
    "S_struct_status": tdiag["S_struct_status"],
})
```

**无数据可迁移性门控与 Layer-$k$ 重置（无需目标任务 $B_3$ 或任何数据）：**

```python
import small_matrix_rmt as smr

# 实际使用时请替换为训练好的 (B1, B2) 与 PurifyCore 检查点：
model_b1 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
model_b2 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
purified_model = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)

ov = smr.compute_concept_core_overlap(model_b1, model_b2)
null = smr.compute_self_contained_overlap_null(model_b1, model_b2, n_null=16)
pred = smr.predict_optimal_reset_layer(ov["C_core_per_layer"], null["null_mean_per_layer"], null["null_std_per_layer"])
reset_model = smr.apply_layer_k_reset(purified_model, k=pred["k_star_pred"], match_kaiming_norm=True)
print({"k_star_pred": pred["k_star_pred"], "z_core": [round(z, 2) for z in pred["z_core_per_layer"]]})
```

---

## 技术细节与完整证据（点击展开）

<details>
<summary><strong>六大定律完整技术细则——已证定理、实证规律与证伪边界（点击展开）</strong></summary>

### 为什么需要小矩阵权重物理学？

经典的单层权重谱诊断（**HTSR** / **SETOL**）依赖大矩阵渐近假设（$d \gg 100$）与正交单义特征假设。在小矩阵区（$d \in \{16, 32\}$），单层谱方法面临三重失效：
1. **叠加谱平坦化反转：** 将 $K > d$ 个特征以多义叠加方式压缩进 $d\times d$ 矩阵，会驱动特征框架趋向 Welch 下界并主动**拉平**单层奇异值谱，使高压缩电路在经典 HTSR 眼中形似白噪声。
2. **规范变换脆弱性：** 单层奇异值会被等价的 ReLU 神经元正缩放 $D_\ell \in \mathbb{R}_{>0}^{d_\ell}$ 或 Transformer 注意力头 $GL(d_h)$ 变换任意破坏。
3. **跨层排布盲视：** 单边置换破坏 $\Pi_\ell$ 与破坏非线性坐标轴的正交旋转 $Q_\ell \in O(d_\ell)$ 会将模型精度摧毁至随机，却在代数构造上令全部单层奇异值 `100%` 纹丝不动。

`small_matrix_rmt` 提供**架构匹配的精确函数对称商**、**有限维精确解析零分布**（Wishart、$S_d$-QAP、舒尔引理 Haar-$O(d)$ 跨电路组合、Cho–Saul）、**零分布校准连续结构评分 `S_struct`**（不在评估池上拟合任何参数，缺失支柱时闭环失效返回 `None`），以及**完全无数据的权重空间可迁移性与第一层概念门控（`Z_core`）**。

### 六大定律速览（严格区分已证定理、实证定律与证伪边界）

下文所有 AUROC 均采用**严格预声明定向符号**（零事后翻转）。跨全部 19 项预注册判据（阶段二 10 项 + 阶段三 9 项），精确总账为 **`2 CORROBORATED`、`1 OUTCOME A`、`7 PARTIAL`、`9 REFUTED`**（[`AUDIT_LOG.md`](AUDIT_LOG.md)）。

1. **定律 1 —— 叠加–HTSR 谱平坦化悖论（定理 1a–1b）：** 严格证明 ETF 谱离散度衰减 $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$（消失当且仅当 $\operatorname{CV}^2(a)=o(K/d)$）与 Wachter 压缩 $\kappa_2(\tau)=2-\tau < 2$（$\tau = d/K \in (0,1)$，低偏间隙随 $K/d \to 1^+$ 单调增大、随 $K/d \to \infty$ 回落至 MP）。固定负载 $K=3d$ 下增大稀疏叠加压力使 $\kappa_2(W_2)$ 单调平坦化（$d=32$：`3.66 → 1.90`, $\rho = +0.970, p = 3.3\times 10^{-31}$）而 $R^2$ 上升。*边界：* 早停宽模型与固定 $K=96$ 轨迹（$\rho(\hat{\alpha}_{\text{Hill}}, R^2)=-0.570$）证伪 `C1`；Transformer `T2_ContSeq` 为 `PR/d_h` 零效应（`1.005× / 1.060×`），且 `T1_Z17` 小头虽归一化高 `1.48× / 1.75×`，但其*绝对* `PR` 反而更小（`1.78 vs 2.40`）。
2. **定律 2 —— 1-bit 决策边界折叠分岔与暗知识带宽（命题 2a–2b）：** 相同 1-bit 标量输出架构从线性（$\deg_\pm=1$）到非线性（$\deg_\pm\ge 2$）的雅可比弯曲秩 $r_{\text{bend}}$ 跃升 **$11.4\times\text{--}22.0\times$**（跨 ReLU、带偏置 ReLU、GELU、SiLU，`P2`、`X1` `CORROBORATED`，$p \le 1.8\times 10^{-4}$）。与数据处理不等式（DPI）一致，同数据 1-bit 教师蒸馏相对公平调参从零训练仅增 `+0.3–1.1%`（`P3` `REFUTED`），连续暗知识增 `+1.7–3.9%`。
3. **定律 3 —— 跨四大现代架构的函数对称规范商（定理 3a–3e）：** 机器精度（`< 4.5e-13`）覆盖 ReLU/带偏置 ReLU（接地拉普拉斯 $\mathcal{B}$ + 零行活跃偏置折叠）、GELU/SiLU/Tanh（$\mathcal{G}_{\text{perm}}$ + 未平衡 $\mathcal{M}_4$）、Pre-RMSNorm/Pre-LN ResMLP（全局 $O(d)/O(d-1)$ + 一步块内平衡）与多头 Transformer（$(GL(d_h)\times GL(d_h))^H$ 双线性不变量 $M_{QK}^{(h)}, M_{VO}^{(h)}$ + 精确有限维舒尔引理 $O(d)$ 组合零分布 $Z_{\text{comp}}$）。
4. **定律 4 —— 零分布校准连续评分 `S_struct`、最薄弱环节 `Z_align_min` 与前馈记忆器分离律（命题 4）：** 采用 5 个固定解析/阶段二设计常数（无评估池拟合，缺失支柱闭环失效），`S_struct` 在留出 P5a 种子上达到 **`AUROC = 0.9985`（$d=16$，`F1=0.932`）与 `1.0000`（$d=32$，`F1=0.985`，`mixed_deg23` 漏检 `0/10`）**（对比单层 HTSR 最高 `0.701`）。`Z_align_min` 以 **`1.000`** 捕获 4/5 层 MLP 全部有效内部断层 $\Pi_\ell$（`Z_align_max` 跌至 `0.330`）。在**纯前馈 MLP** 上，即便非零线性相关（$\rho_1 \in \{0.25, 0.45\}$）压垮 `F_NL`，定向 `|Z_align|`（`0.996–1.000`）与规范路径范数（预声明 $\text{Gen}<\text{Mem}$，`1.000`）仍稳健分离记忆器。*边界：* 记忆器方向在 Pre-RMSNorm ResMLP（原始 `Z_comp=0.000`）与 `T2_ContSeq` Transformer（原始 `Z_comp=0.000`）上**完全反转**。
5. **定律 5 —— 多约束概念实例化 $\leftrightarrow$ 概念抽取（经验定律 5）：** 严格标签级联合贝叶斯防泄漏（$\le 0.55$）下，多约束联合提纯 `PurifyCore` 跨 MLP、ResMLP 与 Transformer 稳定超越 `nn.Linear` 同范数 `Scratch`/`Memorizer` 基线 **`+7.5%` 至 `+20.8%`**（$\Delta_{\text{spec}} = +7.0\text{--}27.6\%$），并在 $\mathbb{Z}_{17}$ 严格超随机阈值上取得右截尾下界 **`≥ 12×` 至 `≥ 60×`** 加速。
6. **定律 6 —— 分层重置动力学与无数据可迁移性门控（经验定律 6a–6b / P7）：** 将经典浅层通用/深层特化（Yosinski et al., 2014）拓展至零相关算法约束：**7 个单元中有 4 个（全部 4 个深层 MLP）呈现统计显著的内部最优**（相对 `Keep All` 提升 `+3.3%` 至 `+9.8%`，通过零泄漏 LOSO 检验，$p \le 5.9\times 10^{-3}$），**3 个单元**（ResMLP $p=0.064$、`T1_Z17` LOSO $p=0.77$、`T2_ContSeq` $p=0.625$）无定论（`0/7` 达峰于 `Keep All`，精确无效应零概率 $P = 25/128 = 0.195$）。基于自包含命题 4 输入旋转零分布的 `Z_core` 充当**无数据可迁移性与第一层概念门控**（`k_pred ∈ {0, 1}`）：在正任务上弱于常数 `k = 1`（逐种子 `66.5%` / 中位数 `68.5%` vs `82.7%` 神谕捕获），但提供 **`97.1%` 正交/记忆器负对照拒绝率**（常数 `k=1` 为 `0.0%`）及显著的分层 `(cell, layer)` 置换信号（`层内 ρ = +0.165, p_two = 0.0079`，10,000 次置换）。

</details>

<details>
<summary><strong>核心实验数据总表——严格预声明定向 AUROC 与定律 6 基准对比（点击展开）</strong></summary>

### 跨架构不变性、严格定向检测与概念迁移（`signed_audit_addendum.json`, `exp1..2_*.json`）

| 架构家族（$d=32$） | 对称误差 | 手术扰动检测：严格定向 AUROC | 记忆器分离：严格定向 AUROC | `PurifyCore - Scratch` ($\Delta_{\text{spec}}$) |
| :--- | :---: | :--- | :--- | :---: |
| **平滑 GELU / SiLU（3 层，`X1`）** | `2.5e-14` ($\mathcal{G}_{\text{perm}}$) | $\Pi_1, \Pi_2, Q_1$：**全 `1.000`** | `|Za|`, `path`, `S`：**全 `1.000`** | **`+15.8% / +15.8%`** (`+21.9% / +21.3%`) |
| **带偏置 ReLU（3 层，`X1`）** | `2.5e-14` ($\mathcal{G}_{\text{full}}$) | $\Pi_1, \Pi_2, Q_1$：**全 `1.000`** | `|Za|`, `path`, `S`：**全 `1.000`** | **`+14.9%`** (`+20.5%`) |
| **深层 4L/5L ReLU & GELU（`X2`）** | `1.4–3.9e-14` | 全部 10 个有效 $\Pi_\ell$：**`1.000`**（`Z_min` vs `Z_max 0.33`）；$Q_{1..3}$ `0.90–1.00`, `L5 Q4` `0.71` | `Z_min`：**`0.990–1.000`** *（L5 `path` 反转：`0.03/0.00`）* | *（见下表 Layer-$k$ 扫描）* |
| **4 块 Pre-RMSNorm ResMLP（`X3`）** | `2.9–5.8e-15` ($O(32)$) | `ResPerm` 原始 $Z_{\text{comp}}$：**`0.00 / 0.13 / 0.21`（反转）**, blk4 **`0.95`**；`BlkQ` `0.76–0.92` | **全部反转：** `Z_comp` **`0.000`** *（v0.1.0 部分支柱 `S_struct` `0.210`；v0.1.1 返回 `None`）* | **`+16.9%`** (`+24.0%`) |
| **2 层 Transformer `T1_Z17`（`X4`）** | `4.5e-13` / `7.1e-15` | `ResAttnFFN = FFN_Pi = 1.000`, `FFN_Q = 0.970`；**`HeadQK 0.500`**、**`HeadVO 0.645`** *（否决）* | `Z_comp_max` **`1.000`**, `Z_min` `0.990`（`F_NL` `0.00`） | **`+20.8%`** (`+14.9%`) |
| **2 层 Transformer `T2_ContSeq`（`X4`）** | `4.1e-15` ($\mathcal{G}_{\text{Trans}}$) | `FFN_Q` `0.910`；`ResAttnFFN` `0.660`（最优-of-9 `0.780`）；**`FFN_Pi 0.615`**、**`HeadQK 0.500`**、**`HeadVO 0.555`** *（否决）* | **全部反转：** `Z_comp_max` **`0.000`**, `Z_min` `0.160` | **`+7.5%`** (`+7.0%`) |
| **留出种子诊断池 P5a（`C3`，`N=120`）** | `< 1e-14` | `S_struct`：**`0.9985`（$d=16$）** / **`1.0000`（$d=32$，`0/10` 漏检）**（HTSR `0.701`） | 纯 MLP（$\rho_1 \le 0.45$）：`|Za|`, `path` **`0.996–1.000`** | `Z17_d32` **`≥ 30× / ≥ 60×`** 截尾加速 |

### 分层重置动力学、LOSO 无偏检验与 `Z_core` 对比常数 `k = 1`（`exp3_layer_split.json` 与 `signed_audit_addendum.json`，`P7`）

| 架构–任务单元 | $k^*_{\text{emp}} / K$ | 逐种子 $k^*_{\text{pred}}$ | **LOSO 无偏** vs Keep All ($p$) | 神谕捕获（`逐种子` / `中位` / `常数 k=1`） | 对照误报（正交 / 记忆） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4L ReLU MLP — 家族 A** | `2 / 3` *（并列 `1`）* | `{1:10}` | **`+3.45%`** (`5.9e-3`) | `99.8% / 99.8% / 99.8%` | `0% / 0%` |
| **4L ReLU MLP — $\mathbb{Z}_{17}$** | **`1 / 3`** | `{1:10}` | **`+9.77%`** (`2.0e-3`) | `100.0% / 100.0% / 100.0%` | `10% / 0%` |
| **5L ReLU MLP — 家族 A** | **`1 / 4`** | `{1:10}` | **`+5.93%`** (`2.0e-3`) | `100.0% / 100.0% / 100.0%` | `0% / 0%` |
| **4L GELU MLP — 家族 A** | **`1 / 3`** | `{1:10}` | **`+3.34%`** (`2.0e-3`) | `100.0% / 100.0% / 100.0%` | `0% / 10%` |
| **4 块 Pre-RMSNorm ResMLP** | `3 / 5` *（跳连 `.826`）* | `{0:4, 1:6}` | `+1.30%` (`6.4e-2`) | **`48.8%`** `/ 79.4% / 79.4%` | `0% / 0%` |
| **2 层 Transformer — `T1_Z17` / `T2`** | `1 / 5` · `4 / 5` | `{0:8,1:2}` · `{0:9,1:1}` | `-1.12%` (`.77`) · `+0.34%` (`.63`) | `16.5% / 0% / 100%` · `0.6% / 0% / -0.6%` | `0%/10%` · `0%/10%` |
| **汇总（7 单元）** | `0/7` Keep All ($P=.195$) | 仅 `k ∈ {0,1}` | **`4/7` 通过 LOSO** | **`66.5% / 68.5%`** vs **`82.7%`** | **`97.1%` 拒绝** *（vs `0%`）* |

> **科学诚实声明：** 全部 19 项预注册判据（阶段二 10 项 + 阶段三 9 项）中，**`2` 项 `CORROBORATED`、`1` 项 `OUTCOME A`、`7` 项 `PARTIAL`、`9` 项严格 `REFUTED`**（单计阶段三：`1 CORROBORATED [X1]`、`4 PARTIAL [C2, C4, X2, P7]`、`4 REFUTED [C1, C3, X3, X4]`）。所有失败触发点、符号反转、基线对比（`Const k=1`、`-layer_index`、分层置换 `层内 ρ = +0.165, p_two = 0.0079`）与 AI 辅助对抗审计闭环记录均在 [`AUDIT_LOG.md`](AUDIT_LOG.md) 中透明公开。

</details>

<details>
<summary><strong>全部 6 张论文核心配图一览（点击展开）</strong></summary>

| 配图 | 核心内容 |
| :--- | :--- |
| ![图 1](figures/fig1_theory_and_1bit_bifurcation.png) | **图 1：** 跨 ReLU、带偏置 ReLU、GELU、SiLU 的 1-bit 瓶颈相变分岔（$r_{\text{bend}}$ 跃升 `11.4×–22.0×`）。 |
| ![图 2](figures/fig2_superposition_and_simpson_fix.png) | **图 2：** 叠加–HTSR 悖论：固定 $K=3d$ 稀疏平坦化（$\rho=+0.970$）、Wachter 曲线与 `C1` 否决点，以及 Transformer `PR/d_h` 与绝对 `PR` 对比。 |
| ![图 3](figures/fig3_continuous_fusion_and_memorizer.png) | **图 3：** 零分布校准 `S_struct`（`0.9985 / 1.0000`）、完整 14 接口 `Z_align_min`（`1.000`）与严格定向 $\rho_1 \in \{0.25, 0.45\}$ 记忆器压力测试。 |
| ![图 4](figures/fig4_cross_architecture_matrix.png) | **图 4：** 跨四大架构对称不变性（`10^-15..10^-13`）、严格定向检测/记忆器矩阵（零符号翻转）、`PurifyCore` 迁移与右截尾 `≥` $\mathbb{Z}_{17}$ 加速。 |
| ![图 5](figures/fig5_layer_split_depth_law.png) | **图 5：** 分层重置动力学（4/7 个深层 MLP 通过 LOSO 显著性，3/7 无定论，0/7 达峰于 `Keep All`，$P_{\text{null}}=0.195$）。 |
| ![图 6](figures/fig6_datafree_kstar_prediction.png) | **图 6：** 无数据 `Z_core` 可迁移性门控对比常数 `k=1` 与层索引基线（对照拒绝 `97.1%` vs `0.0%`；10k 次分层置换 `层内 ρ=+0.165, p_two=0.0079`）。 |

</details>

---

## 一键复现与开源协议

训练脚本（`experiments/stage2/run_stage2.py`、`experiments/run_all.py`）需 CUDA GPU（已在 RTX 4080 上验证）；可通过 `common.set_deterministic` / `--deterministic` 开启严格确定性模式。

```bash
# 1. 可编辑安装（附带绘图依赖 matplotlib）并运行全部 19 项单元测试（~1.34 秒）
pip install -e ".[figures]"
python -m unittest discover -s tests -p "test_*.py" -v

# 2. 检查移植的阶段二脚本（已通过编译/导入验证；归档总账位于 results/stage2_baseline_scorecard.json）
python experiments/stage2/run_stage2.py --check
#    （可选：运行完整阶段二 GPU 实验 `python experiments/stage2/run_stage2.py`）

# 3. 端到端顺序复现全部阶段三 GPU 实验（C1-C4, X1-X4, P7）-> results/*.json
python experiments/run_all.py

# 4. 运行严格定向 AUROC、LOSO、常数 k=1 与 10,000 次分层置换重分析
python experiments/reanalyze_signed_and_baselines.py

# 5. 由 results/*.json 重绘全部 6 张论文配图
python scripts/generate_figures.py
```

本项目采用 [MIT 开源协议](LICENSE) 发布，BibTeX 引用格式见 [`README.md`](README.md#citation--license)。
