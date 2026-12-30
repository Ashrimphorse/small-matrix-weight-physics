# 事后无数据概念提取与权重空间叠加组合（`concept_extraction`）

[![Version: 0.1.0](https://img.shields.io/badge/version-0.1.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20%E9%A2%86%E5%9F%9F%E4%B8%AD%E7%AB%8B-purple.svg)](PAPER_ZH.md)

**能否在完全不使用真实数据、不依赖共享预训练锚点、也不做联合重训练的前提下，从多个独立训练的神经网络检查点中提取共享隐概念、严格刻画何时可辨识与何时不可辨识、定位概念所在的真实深度，并将多个概念核打包进单个极小权重矩阵？**

> **导航：** [中文研究论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [English Paper (`PAPER.md`)](PAPER.md) · [English README (`README.md`)](README.md) · [预注册审计与证伪台账 (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [父仓库 (`small-matrix-weight-physics`)](../../README_ZH.md)

> [!NOTE]
> **归属与范围说明（Attribution / Scope）：** 核心猜想与结构设计由人类作者提出；数学证明、代码实现、实验运行与审计台账条目由 AI 协助生成，公开提供以供复现与检验。作者本人无法独立逐行验证全部证明步骤，鼓励读者通过随附脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行核查。本仓库是对“AI 辅助猜想 → 对抗审校 → 证明 → 预注册实验 → 独立审计”工作流的公开记录，不宣称已通过同行评审。

---

## 15 秒速览：四大理论支柱

现有模型合并与可解释性方法大多依赖**共享预训练锚点**（$\theta_{\text{pre}}$）或**真实激活数据**与辅助稀疏字典。`concept_extraction v0.1.0` 提供一套**100% 领域中立、无真实数据、无共享锚点**的四支柱数学工具包，输入仅限独立随机初始化训练得到的检查点 $(\theta^{(1)}, \dots, \theta^{(M)})$：

| 支柱 | 解决的核心问题 | 核心算子 / 定理 | 经审计的关键结果（无修饰） |
| :--- | :--- | :--- | :--- |
| **1. 事后无数据概念提取** | 在强任务干扰（$\gamma > \sqrt{M}$）下无需数据与重训练即可提取共享概念核并湮灭正交噪声。 | `grassmann_proj_mean`、`grassmann_spec_gram`、`free_prob_bulk_edge`、`repcore_distill`（Prop 1、Thms 1a–1c） | **`FamA-Nuis (γ=1.86)`：** `30/30` 精确恢复 `r̂=4`，相对公平基线 **`SVD(NaiveAvg)-Proj` 提升 `+37.6%`（`p₂=0.00195`）**，`SpecGram` 崩溃至 `0/10`。高秩 8-moat D2 暴露真实谱压缩墙（`P5b`）。 |
| **2. 精确可辨识性与 Transformer 修复** | 明确刻画提取的充要条件与不可能性边界（混杂因子、部分支撑、$\mathbb{Z}_p$ 频域分裂），并修复低秩 Procrustes 零分布坍塌。 | `zero_diag_off_gram_overlap`、`zero_diag_trace_gram_overlap`（Thms 2a–2e） | **`T2_ContSeq`：** `AUROC=1.000, null=0.000`。顿悟后 **`T1_Z17 (wd=1.0)`：** `null=3.27e-35`，`AUROC=1.000`，`Z=+9.42 vs +7.53`（`ΔZ=+1.94σ, p₂=0.00195`，距 `+2.0σ` 仅差 `0.06σ`）。 |
| **3. 深层层级与自适应深度定位** | 构造无捷径的 $D=1\to 2\to 3$ 组合基准，并在无数据条件下自适应定位概念核深度 $k^*$。 | `pr_cond_repcore_localize`（Thms 3a–3b、`PR-CondRepCore`） | **`P3 CORROBORATED`：** `10/10` LOSO `k*=1→2→3`（`p₂≤0.0137`）。**`P4`：** `95%` D=1 精确 `k=1`、`10/10` D2_ReLU `k=2`、**`100%`（`160/160`）负对照拒绝**；主台账按字面 `(cell, layer)` 门控保持 `REFUTED`（`p₂=0.635`）。 |
| **4. 零重训练组合与紧框架叠加** | 将多个独立提取的概念核编译进单一小矩阵：$\rho_{\text{ReLU}}\le 1$ 零 ReLU 混合，$\rho_{\text{lin}}\in(1,3]$ 逼近弦 Welch 最优堆积。 | `compose_direct_sum_2r`、`compose_grassmann_etf`、`chordal_welch_bound`、`spectral_kappa2`（Thms 4a–4d） | **`P6 PARTIAL (0 击杀)`：** 机制 I 解锁跨概念任务 `Cross=0.847/0.720`（单核 `0.497/0.498`）；机制 II-A 达到精确 `κ₂=1.000` 与 Welch 等号，`ρ=1.0–2.0` 下 `10/10` 种子最差核精度击败 **`Iso-C`**（`p₂=0.00195`；`ρ=3.0` 稠密 `p₂=0.0371`）。 |

![支柱 1：强主动干扰下的事后无数据概念提取](figures/fig1_pillar1_extraction.png)

*干净与强主动干扰条件下 `GrassmannCore-ProjMean` 与公平 `SVD(NaiveAvg)-Proj`、`SpecGram`、`AlignCore` 及 `PurifyCore_L1` 的对比（Stage 2a + Stage 2b）。*

![支柱 3：无捷径深度阶梯 D=1, 2, 3](figures/fig3_pillar3_depth_ladder.png)

*`D=1`（`k*=1`）、`D=2`（`k*=2`）、`D=3`（`HierNet`，`k*=3`）以及未收敛 Leap-4 `D3_AbsFold` 墙的 LOSO 无偏冻结（`FR`）与微调（`FT`）曲线（`P3 CORROBORATED`）。*

![支柱 4：机制 I 直和与机制 II 弦 Welch 紧融合框架叠加](figures/fig6_pillar4_composition.png)

*零重训练组合在机制 I（`DirectSum_2r` 对比 `DirectSum_r`、`Rotated_Ortho_Q`、`TaskArith`）与机制 II-A/II-B（`ETF-Comp` 对比 `Iso-C`、`RandOrtho`、`NaiveTA_het`、精确 `κ₂=1.000` 闭合以及有符号瓶颈 `b=-1` 崩溃）上的表现。*

---

## 30 秒安装与快速上手

**100% 独立安装与运行：** 仅需 Python `3.9+`、`numpy`、`scipy` 与 `torch`（可选 `[figures]` 附加依赖：`matplotlib`）；**零 `small_matrix_rmt` 运行时依赖**。

```bash
pip install -e .
```

```python
import numpy as np
import torch
import torch.nn as nn
import concept_extraction as ce

torch.manual_seed(0)
np.random.seed(0)

# 1. 引擎 A：无数据 GrassmannCore-ProjMean 与精确自由概率噪声上沿（Thms 1a–1c）
U0 = np.linalg.qr(np.random.randn(32, 4))[0].T
W_list = []
for _ in range(3):
    nuis = np.linalg.qr(np.random.randn(32, 4))[0].T
    nuis = nuis - (nuis @ U0.T) @ U0
    nuis = np.linalg.qr(nuis.T)[0].T
    W_list.append(np.random.randn(32, 4) @ U0 + 2.0 * np.random.randn(32, 4) @ nuis)

res = ce.grassmann_proj_mean(W_list, r_list="sv15", n_null=32, seed=0)
edge = ce.free_prob_bulk_edge(M=3, alpha=4 / (32 - 4))
print("Engine A:", {"r_hat": res["r_hat"], "lambda_plus_free": round(edge["lambda_plus"], 4),
                    "delta_gap": round(edge["delta_gap"], 4)})
# -> Engine A: {'r_hat': 4, 'lambda_plus_free': 0.7109, 'delta_gap': 0.2891}

# 2. 支柱 2（Thm 2e）：非对角中心化零对角线 Gram 重叠（精确 E_Pi = 0）
E_a = np.random.randn(17, 32)
E_b = E_a @ np.linalg.qr(np.random.randn(32, 32))[0]
gram = ce.zero_diag_off_gram_overlap(E_a, E_b, n_perm=128, seed=0)
print("Thm 2e Gram:", {k: round(gram[k], 4) for k in ("raw_overlap", "exact_null_mean", "z_gram")})
# -> Thm 2e Gram: {'raw_overlap': 1.0, 'exact_null_mean': 0.0, 'z_gram': 10.9783}

# 3. 支柱 3（Thm 3b）：PR-CondRepCore 自适应无数据深度定位器
m_a = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
m_b = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
loc = ce.pr_cond_repcore_localize(m_a, m_b, arch="mlp", n_probes=512, n_null=16, seed=0)
print("PR-CondRepCore:", {"k_star_pred": loc["k_star_pred"], "z_cond": [round(z, 2) for z in loc["z_cond_per_layer"]]})
# -> PR-CondRepCore: {'k_star_pred': 0, 'z_cond': [0.96, 0.16]}

# 4. 支柱 4（Thms 4b–4d）：弦 Welch 紧融合框架叠加（M=6, r=4, d=16 -> rho=1.5）
U_orth = np.linalg.qr(np.random.randn(32, 24))[0].T
cores = [U_orth[i * 4 : (i + 1) * 4] for i in range(6)]
etf = ce.compose_grassmann_etf(cores, d_out=16, n_iters=200, seed=0)
print("ETF-Comp:", {"kappa2": round(ce.spectral_kappa2(etf["W_comp"]), 6),
                    "welch_bound": round(ce.chordal_welch_bound(16, 4, 6), 4),
                    "max_interf": round(etf["max_interf"], 4)})
# -> ETF-Comp: {'kappa2': 1.0, 'welch_bound': 0.4, 'max_interf': 0.4192}
```

---

## 无修饰双台账与强制取证披露

全部 Stage 2a 原始主 JSON 不可变存档于 [`results/stage2a/`](results/stage2a/)（`6/6` SHA-256 校验通过）；Stage 2b 修复增补 JSON 严格分离存档于 [`results/stage2b/`](results/stage2b/)（`4/4` SHA-256 校验通过）。

| 编号 | Stage 2a 不可变主裁定 | Stage 2b 修复增补（严格双侧） | 核心实证结果与边界 |
| :-: | :---: | :---: | :--- |
| **P1** | **`REFUTED`** | **`REFUTED`**（分裂） | `Clean_FamA M2/M3` 通过（`105%` PC，`ov=0.999`）；**`FamA-Nuis (γ=1.86)`** `30/30 r̂=4`，相对 **`SVD-Proj` `+37.6%`（`p₂=0.00195`）**，`SpecGram` 崩溃（`0/10`）；$\mathbb{Z}_{17}$ 在 `80%` 训练比例下 `SpecGram 0.852`，`64%` 下未顿悟（`src=0.699`）。 |
| **P2** | **`REFUTED`** | **`PARTIAL`**（0 击杀） | `(2a)` `MAE=0.010–0.016`；`(2b)` `0.48→1.00`；`(2c)` `ρ=+0.712 (p=4.19e-8)`；`(2d)` `T2` `AUROC=1.000, Z=+8.78` 及顿悟 **`T1_Z17 (wd=1.0)`** `null=3.27e-35, AUROC=1.000, +9.42 vs +7.53, ΔZ=+1.94σ (p₂=0.00195)`，距 `+2.0σ` 仅差 `0.06σ`。 |
| **P3** | **`CORROBORATED`** | （已定论） | `10/10` LOSO `k*=1→2→3`（全部 5 个 MLP 单元 `p₂≤0.0137`，`JB≤0.524`，`Lin≤0.534`，`1L_few≤0.574`）；纯零线性 `D3_AbsFold` 证实 Leap-4 墙（`0.626/0.618`）。 |
| **P4** | **`REFUTED`**（字面门控） | （探索 `T1`：`10/10` 检出、`95%` 拒绝） | 主台账按字面 `(cell, layer)` 双重分层维持 `REFUTED`（`p₂=0.6352`，`stage2_audit` 中 `0.629` 源于 10k 次 MC 置换随机种子差异）。`FR vs Const_k2`：单侧 `p_gt=0.0327`，双侧 `p₂=0.0655`（`FT`：`p₂=0.0031` 去基线 / `0.0022` 原始）。全部 5 层 `LAYER` 分层 `within-ρ=+0.336 (p₂=0.0005)`（`L1/L2/L3 ρ=+0.629/+0.802/+0.616`）、`CELL` 分层 `within-ρ=+0.767 (p₂=0.0001)`、`95%` D=1 精确 `k=1`、`10/10` D2_ReLU `k=2`、`100%`（`160/160`）负对照拒绝。 |
| **P5** | **`REFUTED`** | **`REFUTED`**（真实物理极限） | 自适应 `σ_probe` 通过（`b₁=-4`：`0.004%→25.1%`，`FR +23.6%`）；修复 Thm-4 零分布治愈 `r̂=8–13/2–6, R²=0.948–0.960`，但暴露高秩 8-moat D2 谱压缩墙（`0.630/0.591 < PC_k1 0.673/0.675`）。 |
| **P6** | **`PARTIAL`**（0 击杀） | （已定论） | 机制 I `DS2r` 全项通过（`ov=0.999`，击败 `DSr/Rot/TA/Sc`，`Cross=0.847/0.720`）；机制 II-A 精确 `κ₂=1.000` 与 Welch 等号，全部 `PW` 与 `ρ=1.0–2.0` 稠密下 `10/10` 种子击败 `Iso-C`/`RandOrtho`/`NaiveTA_het`（`p₂=0.00195`；`ρ=2.0` 稠密差 `+2.34%` 对比 `+2.50%` 门控；`ρ=3.0` 稠密差 `+0.49%, p₂=0.0371`）；机制 II-B 证实 `b=-1` 崩塌与稠密墙。 |

> [!WARNING]
> **强制取证披露（详见 [`AUDIT_LOG.md`](AUDIT_LOG.md) 与 [`PAPER_ZH.md`](PAPER_ZH.md) 第 7 节）：**
> - **`RepCore-Proj_k2` 重置缺陷披露：** Stage 2a/2b 评估中，`repcore_proj(..., layer_k=2)` 将 `Pi_A1` 折入 `linears[2]`，随即被 `_eval_arm(..., k_keep=2)` 重置，导致 `RepCore-Proj_k2` 与 `B1_only_k2` 逐比特完全一致（**不可**作为独立胜出结论引用）。公开版 `concept_extraction v0.1.0` 已通过冻结后激活投影缓冲（`ProjectedTrunkMLP`，单元测试 **#20**）修复此缺陷。
> - **`run_p34` 宽度披露：** `D=1` 使用 `d_hid=32`，而 `D=2, 3` 使用 `d_hid=64`（`D3_AbsFold` 使用 `d_hid=48`）。

---

## 开源前沿定位对比

| 相关仓库 / 论文（均已核验） | 范式与依赖 | 是否需要共享 $\theta_{\text{pre}}$ | 与 `concept_extraction v0.1.0` 的核心差异 |
| :--- | :--- | :---: | :--- |
| [`joshseth/cores`](https://github.com/joshseth/cores)（`ACE`，[`2602.22600`](https://arxiv.org/abs/2602.22600)） | 基于激活的同任务跨种子算法核 | 否 | 需真实激活与因果消融；无自由概率谱隙或跨任务 `γ` 不变权重编译。 |
| [`toshi2k2/unisub`](https://github.com/toshi2k2/unisub)（[`2512.05117`](https://arxiv.org/abs/2512.05117)） | 跨独立初始化的通用权重子空间 | 否 | 最接近的实证近邻；缺乏 Thm 1b/2a–2c 可辨识边界、`ProjMean` `γ` 不变性、`PR-CondRepCore` 与 `ETF-Comp`。 |
| [`danielm1405/iso-merging`](https://github.com/danielm1405/iso-merging)（`Iso-C`，[`2502.04959`](https://arxiv.org/abs/2502.04959)） | SVD 谱平坦化（`κ₂=1`） | 是 | 仅有紧性无等弦性；`ETF-Comp` 在最差核精度上击败 `Iso-C`（`ρ=1.0–2.0` 及全部 `PW` `p₂=0.00195`；`ρ=3.0` 稠密 `p₂=0.0371`）。 |
| [`lyymuwu/SVC`](https://github.com/lyymuwu/SVC)（[`2602.05536`](https://arxiv.org/abs/2602.05536)） | 奇异值校准消除共享谱过累积 | 是 | 与 Thm 4d 紧框架闭合高度互补。 |
| [`ronskoro/Subspace-Boosting`](https://github.com/ronskoro/Subspace-Boosting)（[`2506.16506`](https://arxiv.org/abs/2506.16506)） | HO-GSVD 缓解多专家秩坍塌 | 是 | 放大任务特有小奇异值，而非提取跨任务共享交集。 |
| [`ewsn1593/GS3R`](https://github.com/ewsn1593/GS3R)（[`2611.10881`](https://arxiv.org/abs/2611.10881)） | 持续合并中的奇异子空间分离与恢复 | 是 | 面向共享基座的顺序任务*分离*，而非独立初始化交集或 Welch 叠加。 |
| [`ApolloResearch/apd`](https://github.com/ApolloResearch/apd) 与 [`goodfire-ai/spd`](https://github.com/goodfire-ai/spd)（[`2506.20790`](https://arxiv.org/abs/2506.20790)） | 单模型参数分解（梯度 + 数据） | 单模型 | 需因果中介数据与梯度优化，对比我们的闭式多模型交集。 |
| [`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition)（[`2410.08417`](https://arxiv.org/abs/2410.08417)） | 双线性 MLP 无数据特征分解 | 单模型 | 需更换为双线性架构且仅面向单模型解释。 |
| [Anthropic Crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html) | 跨层 / 模型差分稀疏字典 | 通常需要 | 需大规模提示语料与字典训练，对比闭式零数据提取。 |
| Adler & Shavit（[`2409.15318`](https://arxiv.org/abs/2409.15318)） | 叠加态计算复杂度下界 | 理论 | 从信息论解释我们的稠密激活相变墙（`ρ ∈ [2, 3]`，Thm 4c）。 |
| [`seinari-ai/mais-lean`](https://github.com/seinari-ai/mais-lean) | 叠加几何与电路的 Lean 4 形式化 | 形式数学 | Thms 1a–1b、2e、4b、4d 机械化证明的理想方向。 |
| [`KindXiaoming/pykan`](https://github.com/KindXiaoming/pykan) 与 [`hulx2002/LieSD`](https://github.com/hulx2002/LieSD) | 符号样条提取 / Lie 对称性发现 | 单模型 | 定制 KAN+数据（`pykan`）或单网输入 Lie 群（`LieSD`），对比多检查点交集。 |

---

<details>
<summary><strong>全部 6 张论文图表预览（`fig1`–`fig6`）（点击展开）</strong></summary>

| 图表 | 说明 |
| :--- | :--- |
| ![Fig 1](figures/fig1_pillar1_extraction.png) | **图 1：** 支柱 1 — 干净与强干扰单元上 `GrassmannCore-ProjMean`、`SpecGram`、公平 `SVD(NaiveAvg)-Proj`、`AlignCore` 与 `PurifyCore_L1` 对比。 |
| ![Fig 2](figures/fig2_pillar2_identifiability.png) | **图 2：** 支柱 2 — 自由概率噪声上沿 $\lambda_+^{\text{free}}$、混杂因子释放、$\mathbb{Z}_{17}$ 频域相关性与 Thm 2e 零对角线 Gram 修复。 |
| ![Fig 3](figures/fig3_pillar3_depth_ladder.png) | **图 3：** 支柱 3 — 无捷径 `D=1, 2, 3` LOSO 深度阶梯（`FR` 与 `FT`）及 Leap-4 `D3_AbsFold` 墙（`P3 CORROBORATED`）。 |
| ![Fig 4](figures/fig4_pillar3_localizer.png) | **图 4：** 支柱 3 — `PR-CondRepCore` oracle 捕获率、`LAYER`/`CELL` 去混杂相关、`100%` 对照拒绝与顿悟 `T1_Z17` 检验（`P4`）。 |
| ![Fig 5](figures/fig5_pillar1b_repcore.png) | **图 5：** 支柱 1B — 自适应 `σ_probe` 拯救（`b₁=-4`）与修复零分布后的高秩 8-moat D2 谱压缩墙（`P5`/`P5b`）。 |
| ![Fig 6](figures/fig6_pillar4_composition.png) | **图 6：** 支柱 4 — 机制 I `DirectSum_2r` 对比 `DirectSum_r`/`Rotated_Ortho_Q`/`TaskArith`，机制 II-A `ETF-Comp` 对比 `Iso-C`/`RandOrtho`/`NaiveTA_het`，及机制 II-B `b=-1` 崩溃（`P6`）。 |

</details>

## 复现与单元测试

```bash
# 安装可编辑子包并运行单元测试（含 test #20 ProjectedTrunkMLP）
pip install -e .
python -m unittest discover -s tests -p "test_*.py" -v

# 直接从 results/stage2a/ 与 results/stage2b/ 重新生成全部 6 张论文图表
python scripts/plot_ce_figures.py
```

Stage 2a 与 Stage 2b 原始 JSON 分别存档于 [`results/stage2a/`](results/stage2a/) 与 [`results/stage2b/`](results/stage2b/)，完整 SHA-256 校验和见 [`AUDIT_LOG.md`](AUDIT_LOG.md)。`scripts/run_*.py` 为保留原始研究冲刺结构的 Stage 2 归档溯源脚本（已独立打包为 `src/` 下的 `concept_extraction` v0.1.0）。

## 许可与引用

基于 [MIT 协议](LICENSE) 开源。

```bibtex
@misc{posthoc_concept_extraction_2026,
  title        = {Post-Hoc Data-Free Concept Extraction, Identifiability Boundaries, Multi-Depth Localization, and Tight-Frame Weight-Space Composition},
  author       = {Small-Matrix Weight Physics Contributors},
  year         = {2026},
  howpublished = {Open-source subproject (concept\_extraction v0.1.0), small-matrix-weight-physics},
  note         = {MIT License; includes Stage 2a/2b pre-registered dual audit ledger}
}
```
