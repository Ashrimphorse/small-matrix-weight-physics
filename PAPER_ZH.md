# 小矩阵权重物理学：规范不变的无数据诊断、叠加谱平坦化与静态–动态分层定律

> **配套文档：** [英文完整论文 (`PAPER.md`)](PAPER.md) · [英文仓库主页 (`README.md`)](README.md) · [中文仓库主页 (`README_ZH.md`)](README_ZH.md) · [透明预注册审计与证伪总账 (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [开源 PyTorch 库 (`small_matrix_rmt` v0.1.1)](src/small_matrix_rmt/__init__.py)

---

## 摘要

经典的无数据权重谱诊断方法——最具代表性的是重尾自正则化理论（**HTSR**；Martin & Mahoney, 2021）及其统计力学扩展 **SETOL**（Martin & Hinrichs, 2025）——通过单个权重矩阵的经验谱分布幂律尾指数 $\rho(\lambda) \sim \lambda^{-\alpha}$ 评估神经网络质量。在**小矩阵区（Small-Matrix Regime）**（$d = \min(m, n) \in \{16, 32\}$）中，单层谱诊断不仅面临有限维 $N$ 估计器的统计崩溃，更遭遇两类深层物理障碍：（1）将 $K > d$ 个叠加（Superposition）特征压缩进 $d \times d$ 权重会主动**拉平**单层奇异值谱，使其趋近甚至低于白噪声 Wishart 主体；（2）单层谱在代数构造上对跨层置换/旋转破坏天然不变，却会被任意等价的函数重缩放规范变换（Gauge Symmetry）任意破坏。

本文提出一套完全领域中立（100% Domain-Neutral）的**小矩阵权重物理学六大定律**统一理论与实证框架，配套 MIT 开源 PyTorch 库 `small_matrix_rmt`，并在 5 类现代架构家族（无偏置/带偏置 ReLU MLP、平滑非齐次 GELU/SiLU MLP、4–5 层深层 MLP、4 块 Pre-RMSNorm 残差 MLP，以及 2 层多头自注意力 Transformer，$d_{\text{model}}=32, H=2, d_h=16$）上完成了 **19 项预注册判据**（每单元 $N \ge 10\text{--}15$ 随机种子，RTX 4080；两阶段严格预注册总账为 **`2 CORROBORATED`、`1 OUTCOME A`、`7 PARTIAL`、`9 REFUTED`**，全文原始记录见 [AUDIT_LOG.md](AUDIT_LOG.md)）的严格检验。本研究中所有 AUROC 均采用**严格预先声明的定向符号**（零事后翻转符号）。核心贡献与诚实界定的边界如下：

1. **叠加–HTSR 谱平坦化悖论与辛普森悖论消解（定律 1 / 定理 1a–1b）：** 严格证明了等角紧框架（ETF）谱离散度衰减恒等式 $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$（其消失当且仅当 $\operatorname{CV}^2(a) = o(K/d)$）与自由压缩 Wachter 定律 $\kappa_2(\tau) = 2 - \tau < 2 = \kappa_2^{\text{MP}}$（对渐近自由紧框架及 $\tau = d/K \in (0, 1)$ 成立，相对 MP 的低偏间隙随 $K/d \to 1^+$ 单调增大，并在 $K/d \to \infty$ 时回落至 MP 极限 $2$）。实证上，在固定负载 $K=3d$ 下增大叠加压力（降低特征激活密度 $p_{\text{active}}: 0.32 \to 0.02$）使 $\kappa_2(W_2)$ 单调平坦化（$d=32$：`3.66 → 1.90`，$\rho = +0.970, p = 3.3\times 10^{-31}$）的同时路由重构 $R^2$ 反而*提升*；而早停宽模型与固定 $K=96$ 训练轨迹暴露了清晰边界（`C1` 严格 `REFUTED`）。在 Transformer 上，小头在 $\mathbb{Z}_{17}$ 上具有更高的归一化 $\operatorname{PR}/d_h$（`1.48× / 1.75×`, $p=1.95\times 10^{-3}$），但在连续序列上为零效应（`1.005× / 1.060×`），且其*绝对* $\operatorname{PR}$ 反而更小（`1.78` vs `2.40`），揭示了本征秩归一化混杂。
2. **1-bit 决策边界折叠分岔与暗知识带宽（定律 2 / 命题 2a–2b）：** 相同架构的 1-bit 标量输出网络随阈值多项式次数 $\deg_\pm(y)$ 呈现剧烈相变，从秩-1 线性坍缩（$\deg_\pm = 1$）跃迁至高维非线性折叠（$\deg_\pm \ge 2$），雅可比弯曲有效秩 $r_{\text{bend}}$ 在 ReLU、带偏置 ReLU、GELU 与 SiLU 上跃升 **$11.4\times$ 至 $22.0\times$**（`P2`、`X1` `CORROBORATED`，$p \le 1.8\times 10^{-4}$）。与数据处理不等式（DPI）一致，面对 16 配置公平调参的从零训练基线，同数据 1-bit 教师蒸馏仅带来 `+0.3–1.1%` 增益（`P3` `REFUTED`），而连续暗知识教师带来温和的 `+1.7–3.9%` 增益。
3. **跨四大现代架构的函数对称规范商（定律 3 / 定理 3a–3e）：** 在附录 A 中严格证明并验证至机器精度（`< 4.5e-13`）的四类架构函数对称子群规范商与不变量：ReLU/带偏置 ReLU（接地拉普拉斯平衡 $\mathcal{B}$ 商去 $\mathcal{G}_{\text{full}}$，含零行活跃偏置精确折叠）、平滑 GELU/SiLU/Tanh（$\mathcal{G}_{\text{perm}}$ 且 $\mathcal{M}_4$ 严格作用于未平衡原始函数权重）、Pre-RMSNorm/Pre-LN 残差 MLP（全局 $O(d)$ / $\operatorname{Stab}_{O(d)}(\mathbf{1}) \cong O(d-1)$ 残差对称性 + RMSNorm 增益吸收 + 一步闭式块内平衡），以及多头 Transformer（$\mathcal{G}_{\text{res}} \ltimes \prod_\ell[(S_H \ltimes (GL(d_h)\times GL(d_h))^H)\times \mathcal{G}_{\text{FFN},\ell}]$ 下的双线性头不变量 $M_{QK}^{(h)} = W_Q^{(h)\top}W_K^{(h)}$ 与 $M_{VO}^{(h)} = W_O^{(h)}W_V^{(h)}$），并推导出残差/注意力跨电路组合统计量 $Z_{\text{comp}}(B, A)$ 的**有限维舒尔引理 Haar-$O(d)$ 精确零分布**。
4. **零分布校准连续结构评分 $S_{\text{struct}}$ 与前馈记忆器分离律（定律 4 / 命题 4）：** 将最薄弱环节对齐 $Z_{\text{align}}^{\min}$ 与迹+谱形联合旋转对称破缺 $Z_{\text{rot}}^{\text{joint}}$ 融合为 5 支柱连乘评分 $S_{\text{struct}} \in [0, 1]$（不在评估池上拟合任何参数，采用 5 个固定解析/阶段二设计常数并在缺失支柱时闭环失效返回 `None`），在 7 群体结构池留出种子上取得 **`AUROC = 0.9985`（$d=16$，`F1=0.932`）与 `1.0000`（$d=32$，`F1=0.985`，`mixed_deg23` 漏检 `0/10`）**（对比单层 HTSR 最高 `0.701`），并在 4/5 层 MLP 上以 **`AUROC = 1.000`** 捕获全部有效内部断层 $\Pi_\ell$（而 $Z_{\text{align}}^{\max}$ 跌至 `0.330`）。在**纯前馈 MLP** 上，即便在非零线性目标相关（$\rho_1 \in \{0.25, 0.45\}$）令 `F_NL` 失效的压力测试下，单检查点 $|Z_{\text{align}}|$（`0.996–1.000`）与规范路径范数（预声明 $\text{Gen} < \text{Mem}$，定向 `1.000`）仍稳健分离泛化器与同权重衰减记忆器；但严格定向重审表明该方向在 Pre-RMSNorm ResMLP（原始 $Z_{\text{comp}} = 0.000$；审稿前 v0.1.0 部分支柱 $S_{\text{struct}} = 0.210$，而 v0.1.1 对缺失支柱闭环失效返回 `None`）与连续序列 Transformer（`T2_ContSeq` 原始 $Z_{\text{comp}} = 0.000$，$Z_{\text{align}}^{\min} = 0.160$）上**完全反转**，从而将记忆器分离律严格界定于纯前馈 MLP（及离散词元 `T1_Z17`）。
5. **概念抽取、分层重置动力学与无数据可迁移性门控（定律 5–6 / 预测 P7）：** 多约束联合提纯（`PurifyCore`，标签级联合贝叶斯防泄漏 $\le 0.55$）跨 MLP、ResMLP 与 Transformer 在未见零相关约束上取得 **`+7.5%` 至 `+20.8%`** 的少样本迁移增益（$\Delta_{\text{spec}} = +7.0\%\text{--}+27.6\%$），并在 $\mathbb{Z}_{17}$ 严格超随机阈值上取得右截尾下界 **`≥ 12×` 至 `≥ 60×`** 加速。在跨 7 个架构–任务单元的逐层 Layer-$k$ 重置扫描中，**7 个单元中有 4 个（全部 4 个深层 MLP）呈现统计显著的内部最优深度**（相对 `Keep All` 提升 `+3.3%` 至 `+9.8%`，且通过零泄漏留一种子法 LOSO 检验，$p \le 5.9\times 10^{-3}$），而 **3 个单元**（ResMLP $p=0.064$、`T1_Z17` LOSO $p=0.77$、`T2_ContSeq` $p=0.625$）统计上无定论（`0/7` 达峰于 `Keep All`，精确无效应零概率 $P = 25/128 = 0.195$）。我们的纯权重 $Z_{\text{core}}$ 规则在严格意义上是一个**无数据可迁移性与第一层概念门控**：它从未输出 $k \ge 2$（`k_pred ∈ {0, 1}`），因此在正迁移任务上弱于常数 `k = 1` 基线（逐种子 `66.5%` / 中位数预测 `68.5%` vs 常数 `k=1` 的 `82.7%` 神谕捕获），且合并层间相关性（`+0.484`）低于 `-layer_index`（`+0.514`）；其真实且非平凡的价值在于对正交/记忆器负对照的 **`97.1%` 拒绝率**（常数 `k = 1` 为 `0.0%`），以及稳健的分层 `(cell, layer)` 置换检验层内信号（`层内 ρ = +0.165, p_two = 0.0079`，10,000 次置换）。

---

## 1. 引言、相关工作与严格认知架构

微型 $16\times 16$ 或 $32\times 32$ 权重矩阵为何能够承载复杂的算法与组合规则？仅观察训练好的权重本身，究竟哪些物理性质能够区分真正结构化的小矩阵电路，与随机噪声、低秩线性坍缩、断层破坏、对抗谱伪造或纯死记硬背？

近年的经验缩放研究表明，单位参数的智能密度正在快速提升（**Densing Law**, Xiao et al., 2025；**BitNet b1.58**, Ma et al., 2024）。然而，占主导地位的无数据权重诊断范式——由单层经验谱分布（ESD）幂律指数 $\hat{\alpha}$ 推断模型质量（**HTSR**, Martin & Mahoney, 2021；**SETOL**, Martin & Hinrichs, 2025；**FARMS**, Hu et al., 2025；**AlphaPruning**, Lu et al., 2024）——构建在宽矩阵渐近区（$d \gg 100$），默认显著特征近似正交且尾部样本数满足 $n_{\text{tail}} \gtrsim 50$。

在**小矩阵区**（$d \in \{16, 32\}$），三类独立物理失效同时发生：
1. **统计有限维崩溃：** 幂律 MLE 存在 $O(n_{\text{tail}}^{-1})$ 正偏与 $\operatorname{SE}(\hat{\alpha}) \approx 0.5\text{--}0.8$（Clauset et al., 2009），Tracy–Widom 主体边界弥散至 $d^{-2/3} \approx 10\%\text{--}16\%$ 的谱区（Johnstone, 2001；Ma, 2012），而分布式特征落于 BBP 尖峰脱体阈值之下（Baik et al., 2005；Gavish & Donoho, 2014）。
2. **几何叠加谱平坦化：** 通过多义叠加在 $d \times d$ 矩阵中存储 $K > d$ 个特征（Elhage et al., 2022；Liu et al., 2025）会驱动特征框架趋近 Welch 下界等角紧框架（Welch, 1974），主动拉平单层奇异值谱使其逼近白噪声 Wishart 主体。
3. **对称脆弱性与跨层盲视：** 单层奇异值 $\sigma_i(W_\ell)$ 会被 ReLU 函数神经元重缩放 $D_\ell \in \mathbb{R}_{>0}^{d_\ell}$（Neyshabur et al., 2015；Stock et al., 2019；Kunin et al., 2021）及 Transformer 逐头 $GL(d_h)$ 变换（Elhage et al., 2021）任意破坏，却在代数构造上对跨层置换打乱 $\Pi_\ell$ 与破坏非线性的正交旋转 $Q_\ell \in O(d_\ell)$（Ainsworth et al., 2023；Entezari et al., 2022）完全不变。

### 与现有文献的定位关系

本框架直接衔接并明确区分于六条成熟研究脉络：
- **深度学习中的随机矩阵理论与自由概率：** 将渐近自由乘积雅可比分析（Hanin & Nica, 2020；Chhaibi et al., 2022；Collins & Hayase, 2023；Wachter, 1980；Collins, 2005；Arizmendi et al., 2025）拓展至精确有限维 $d$ 小矩阵零分布（$S_d$-QAP 与舒尔引理 Haar-$O(d)$ 组合）。
- **神经网络对称商与等范数化：** 接地拉普拉斯平衡（定理 3a）将路径范数最小化（Neyshabur et al., 2015, 2017）与**等范数化（Equi-normalization）**（Stock et al., 2019）统一，并补齐精确规范偏置缩放（$\widehat{b}_\ell$）与零行活跃偏置折叠；Pre-RMSNorm/Pre-LN 正交残差流规范（定理 3c）直接对应 **SliceGPT**（Ashkboos et al., 2024）所形式化的计算不变性。
- **置换对齐与表征相似性：** 与需要在数据集上比较*激活值*的 **CKA**（Kornblith et al., 2019）和 **SVCCA**（Raghu et al., 2017）不同，我们的多实例重合度通过两步自由输出主干对齐与迭代联合残差流 Procrustes，将 **Git Re-Basin** 权重匹配（Ainsworth et al., 2023；Entezari et al., 2022）严格推广至**完全无数据的权重空间**。
- **层级可迁移性与后层重置：** 浅层学习通用可迁移特征、深层对源任务过特化的经典现象最早由 **Yosinski et al. (2014)** 在视觉领域确立，后层重初始化亦已在迁移微调（**RIFLE**, Li et al., 2020）与泛化（**Fortuitous Forgetting**, Zhou et al., 2022）中得到研究。我们的定律 6 **绝不宣称**发明了浅层通用/深层特化现象，而是：（i）在精确零标签相关算法概念（`Joint-Bayes <= 0.55`、同范数匹配、配对正交对照 $B_3^\perp$）上跨 5 类小矩阵架构隔离出*静态全层执行锁定*与*动态内部迁移*的鲜明反差；（ii）在显式常数 $k=1$ 与层索引基线对比下严格检验纯**无数据权重空间可迁移性门控**（$Z_{\text{core}}$）。
- **瓶颈复杂度、神经坍缩与顿悟：** 为规避朴素分箱互信息估计的缺陷（Saxe et al., 2019），我们以 Stein–Wiener–Hermite 雅可比弯曲与有效秩（Roy & Vetterli, 2007）刻画非线性折叠，将后层源特化联系至**神经坍缩**（Papyan et al., 2020）与瓶颈秩（Jacot, 2023），并借助**顿悟（Grokking）**（Power et al., 2022）与知识蒸馏（Hinton et al., 2015）评估循环群泛化。

### 严格认知分层（零过度宣称）

我们严格区分 **（a）已证数学定理**（完整证明见附录 A）、**（b）命题 / 解析观察**、**（c）实证支持定律**，以及 **（d）预注册证伪与适用边界**。全部 19 项预注册判据（阶段二 10 项 + 阶段三 9 项）的精确结论（`2 CORROBORATED, 1 OUTCOME A, 7 PARTIAL, 9 REFUTED`）无粉饰载于 [AUDIT_LOG.md](AUDIT_LOG.md)。

| 定律 | 形式化数学地位 | 主实证支撑（$d \in \{16, 32\}$，RTX 4080） | 诚实报告的证伪与边界 |
| :--- | :--- | :--- | :--- |
| **定律 1** | **定理 1a–1b（已证，附录 A）：** 精确 ETF 离散度恒等式（消失当且仅当 $\operatorname{CV}^2(a)=o(K/d)$）；渐近自由紧框架 Wachter $\kappa_2 = 2 - \tau < 2$（$\tau \in (0, 1)$，低偏间隙随 $K/d \to 1^+$ 单调增大、随 $K/d \to \infty$ 消失）。 | 固定 $K=3d$ 稀疏扫描（启发式定律 1 支撑）：$\rho(p_{\text{active}}, \kappa_2) = +0.862$（$d=16$）、$+0.970$（$d=32, p=3.3\times 10^{-31}$）且 $R^2$ 上升；收敛 MLP 宽 vs 小 $\operatorname{PR}/d$ 差 $2.5\text{--}3\times$。 | 跨 $K$ 合并 $\rho(\hat{\alpha}, \text{Acc})$ 触发辛普森悖论；早停宽模型（256）滞留 MP 主体且固定 $K=96$ 下 $\rho(\hat{\alpha}, R^2) = -0.570$（`C1` `REFUTED`）；Transformer `T2` 为 `PR/d_h` 零效应（`1.005×/1.060×`）且 `T1` 小头绝对 `PR` 更小（`1.78 vs 2.40`）。 |
| **定律 2** | **命题 2a–2b（附录 A）：** Wiener–Hermite 折叠下界（$\deg_\pm \ge 2$）与 1-bit 蒸馏 DPI 观察。 | 1-bit $r_{\text{bend}}$ 跨 ReLU、带偏置 ReLU、GELU、SiLU 跃升 $11.4\times\text{--}22.0\times$（`P2`、`X1` `CORROBORATED`）。 | 同数据 1-bit 教师相对公平调参从零训练仅增 `+0.3–1.1%`（`P3` `REFUTED`）；连续暗知识仅增 `+1.7–3.9%`。 |
| **定律 3** | **定理 3a–3e（已证，附录 A）：** 跨四大架构函数对称子群（不宣称代数完备性）+ 精确舒尔引理 $O(d)$ 组合零分布。 | ReLU/带偏置 ReLU、GELU/SiLU、Pre-RMSNorm ResMLP 与 2L Transformer（$(GL(d_h)\times GL(d_h))^H$）不变误差 `< 4.5e-13`；收敛 MLP 与 `T1_Z17` FFN/ResAttnFFN 手术检测 `1.000`。 | $d=16 < 2(p-1)$ 傅里叶宽度下限（`Z11/Z13`）；ResMLP `ResPerm` 反向对齐（原始 `0.00–0.21`，`X3` `REFUTED`）；Transformer 触发 5 项定向 `< 0.75` 否决阈值，含 `T2 FFN_Pi = 0.615` 与单头 `HeadQK/VO = 0.50–0.65`（`X4` `REFUTED`）。 |
| **定律 4** | **命题 4 + 零分布校准套件：** 输入旋转 $W_1 R$ 天花板；5 支柱 $S_{\text{struct}}$（无评估池拟合）+ $Z_{\text{align}}^{\min}$ + 前馈记忆器分离律。 | 留出 P5a `S_struct`：**`0.9985`（$d=16$）** 与 **`1.0000`（$d=32$，`F1=0.985`，`0/10` 漏检）**（对比 HTSR `0.701`）；4/5 层全部内部 $\Pi_\ell$ 经 `Z_align_min` 达 `1.000`；纯 MLP 在 $\rho_1 \in \{0.25, 0.45\}$ 下定向 `|Z_align|` 与路径范数 `0.996–1.000`。 | 窄 3 头 `d32 multihead_3L` `Z_min = 0.792`（`C3` `REFUTED`，`S_struct = 1.000`）；满秩 $U_0^\perp = \emptyset$ 削弱 `C_core_L1`（`C2` `PARTIAL`）；记忆器方向在 ResMLP（原始 `0.000`）、`T2_ContSeq`（原始 `0.000`）与 5 层路径范数上**反转**！ |
| **定律 5** | **经验定律 5：** 多约束联合提纯（`PurifyCore`，标签级联合贝叶斯 $\le 0.55$）vs 事后 `AlignCore`。 | `PurifyCore` 跨 MLP、ResMLP、Transformer 超越同范数 `Scratch`/`Memorizer` **`+7.5%` 至 `+20.8%`**（$\Delta_{\text{spec}} = +7.0\text{--}27.6\%$；$\mathbb{Z}_{17}$ 截尾加速 `≥ 12×–60×`）。 | 事后 `AlignCore` 在循环群上未超越规范化 `NaiveAvg`（`-2.3%..+0.9%`，`P6a` `PARTIAL`）。 |
| **定律 6** | **经验定律 6a + 无数据门控 6b：** 静态全层锁定 vs 动态内部最优（拓展 Yosinski et al., 2014）；自包含命题 4 零分布可迁移性门控。 | **4/7 单元（全部 4 个深层 MLP）** 显示显著内部峰值（相对 Keep All `+3.3%..+9.8%`，LOSO $p \le 5.9\times 10^{-3}$）；**`97.1%` 对照拒绝率**（常数 `k=1` 为 `0%`）；分层 `(cell, layer)` 置换 $\rho = +0.165, p_{\text{two}} = 0.0079$。 | 3/7 单元无定论（ResMLP $p=0.064$、`T1` LOSO $p=0.77$、`T2` $p=0.63$；`P(0/7) = 0.195`）；`k_pred ∈ {0, 1}` 弱于常数 `k=1`（逐种子 `66.5%` / 中位数 `68.5%` vs `82.7%` 神谕捕获）且合并 `Z_core`（`+0.484`）低于 `-layer_idx`（`+0.514`）。 |

---

## 2. 理论框架：小矩阵权重物理学六大定律

所有形式化证明均列于**附录 A**；下文简洁陈述精确假设与结论。

### 2.1 定律 1 —— 叠加–HTSR 谱平坦化悖论（定理 1a–1b）

对 $W \in \mathbb{R}^{m \times n}$（$d = \min(m, n), N = \max(m, n)$，奇异值 $\sigma_1 \ge \dots \ge \sigma_d \ge 0$，Gram 特征值 $\lambda_i = \sigma_i^2 / N$），定义**参与率**与**归一化谱离散度**：
$$
\operatorname{PR}(W) := \frac{\left(\sum_{i=1}^d \lambda_i\right)^2}{\sum_{i=1}^d \lambda_i^2} \in [1, d], \qquad \kappa_2(W) := \frac{d}{\operatorname{PR}(W)} = \frac{d\operatorname{Tr}\!\big((W^\top W)^2\big)}{\big(\operatorname{Tr}(W^\top W)\big)^2} = 1 + \operatorname{CV}^2(\lambda) \in [1, d].
$$

**定理 1a（精确 ETF 谱离散度衰减定律 —— 证明见附录 A.1）。** *设 $V = [v_1, \dots, v_K] \in \mathbb{R}^{d \times K}$（$d \le K \le d(d+1)/2$，实 Gerzon 上界）为任意实等角紧框架（$\|v_k\|_2 = 1$，对 $i \neq j$ 有 $(v_i^\top v_j)^2 = \mu_{\text{Welch}}^2 = \frac{K-d}{d(K-1)}$），$a_1, \dots, a_K \ge 0$ 且 $\sum_{k=1}^K a_k > 0$。则 $M = \sum_{k=1}^K a_k v_k v_k^\top$ 的特征值 $\eta_1, \dots, \eta_d$ 满足精确确定性恒等式：*
$$
\operatorname{CV}^2(\eta) := \frac{\operatorname{Var}(\eta)}{\bar{\eta}^2} = \frac{d\operatorname{Tr}(M^2)}{(\operatorname{Tr} M)^2} - 1 = \frac{d - 1}{K - 1}\,\operatorname{CV}^2(a).
$$
*特别地：（i）对矩形字典 $W = V\operatorname{diag}(\sqrt{a}) \in \mathbb{R}^{d \times K}$，$\kappa_2(W) - 1 = \frac{d-1}{K-1}\operatorname{CV}^2(a)$ 恒成立；（ii）对对称半正定方阵层 $W = M \in \mathbb{R}^{d \times d}$，$\operatorname{CV}^2(\sigma(W)) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$ 恒成立。沿任意满足 $K \le d(d+1)/2$ 且 $d/K \to 0$ 的联合序列 $d, K \to \infty$，$\operatorname{CV}^2(\eta) \to 0$ 成立**当且仅当** $\operatorname{CV}^2(a) = o(K/d)$；尤其当 $\operatorname{CV}^2(a) = O(1)$（如 $\gamma < 1/2$ 的 Zipf 权重 $a_k = k^{-\gamma}$）且 $\max_r |\eta_r/\bar{\eta} - 1| = O(\sqrt{d/K})$ 时，有 $\kappa_2(M) - 1 = \frac{4(d-1)}{K-1}\operatorname{CV}^2(a) + O((d/K)^{3/2}) \to 0$。反之，对陡峭幂律（如 $a_k = k^{-2}$，此时 $\operatorname{CV}^2(a) = \Theta(K)$），$\operatorname{CV}^2(\eta)$ 保持 $\Theta(d)$（例如 $d=16$ 时趋近 `6.0`）而**不**趋零。*

**定理 1b（自由压缩 Wachter 平坦化 —— 证明见附录 A.2）。** *设 $U, V \in \mathbb{R}^{d \times K}$ 为紧框架（$UU^\top = VV^\top = \frac{K}{d}I_d$），其行空间在 $d, K \to \infty, d/K \to \tau \in (0, 1)$ 时**渐近自由**（如独立 Haar 旋转紧框架；Wachter, 1980；Collins, 2005；Arizmendi et al., 2025）。则 $W = V U^\top \in \mathbb{R}^{d \times d}$ 对应的 $\frac{d^2}{K^2} W W^\top$ 极限经验谱服从 Wachter/Jacobi 定律，满足*
$$
\kappa_2^{\text{Wachter}}(\tau) = 2 - \tau < 2 = \kappa_2^{\text{MP}}, \qquad \operatorname{PR}_{\text{sup}}(\tau) = \frac{d}{2 - \tau} > \frac{d}{2} = \operatorname{PR}_{\text{MP}}.
$$
*方向说明：* 对任意有限负载比 $K/d = \tau^{-1} > 1$，$\kappa_2^{\text{Wachter}}(\tau) = 2 - \tau$ 严格低于 Marchenko–Pastur 值 $2$；在 $\tau \in (0, 1)$ 上，其亚 MP 平坦化间隙 $\tau = d/K$ 随 $K/d \to 1^+$（$\tau \to 1^-$，逼近 $\kappa_2 \to 1$）**单调增大**，并在 $K/d \to \infty$（$\tau \to 0^+$）时**回落消失**至 MP 极限 $2$。

**消解跨负载辛普森悖论：** 跨变负载 $K$ 合并计算 $\operatorname{Spearman}(\hat{\alpha}_{\text{Hill}}, \text{Acc})$ 会将谱平坦化与容量墙（$\text{SNR} \approx d/\sqrt{K + 2d}$）混为一谈：$K$ 增大同时拉低精度并推高 $\hat{\alpha}_{\text{Hill}}$ 进入 $[2, 4]$，制造出 HTSR 偏好失败的 $K=96$ 检查点、却惩罚高精度的 $K=4$ 模型的虚假负相关。固定 $K$ 并扫描特征激活密度 $p_{\text{active}}$（Elhage et al., 2022）消除了负载难度混杂，为定律 1 提供了启发式实证支撑（与定理 1b 直接关于 $\tau$ 的公式不同，后者我们亦在图 2B 的 $K$ 扫描中显式叠加对比）。

---

### 2.2 定律 2 —— 决策边界折叠分岔与暗知识带宽（命题 2a–2b）

设 $f_\theta: \mathbb{R}^{d_{\text{in}}} \to \mathbb{R}$ 在 $z \sim \gamma = \mathcal{N}(0, I_{d_{\text{in}}})$ 上具有标量 1-bit 输出（$d_L = 1$）。由 Stein 引理，对任意满足 $f_\theta, \nabla f_\theta \in L^2(\gamma)$ 的弱可微函数，其正交 Wiener–Hermite 分解 $f_\theta(z) = \mu_0 + g_1^\top z + f_{\ge 2}(z)$ 具有精确线性分量 $g_1 = \mathbb{E}_\gamma[\nabla_z f_\theta(z)]$。定义**非线性折叠分数**与**雅可比弯曲有效秩**（Roy & Vetterli, 2007）：
$$
\mathcal{F}_{\text{NL}}(f_\theta) := 1 - \frac{\|g_1\|_2^2}{\operatorname{Var}_\gamma(f_\theta)} \in [0, 1], \qquad \Sigma_J(f_\theta) := \mathbb{E}_\gamma\!\left[\big(\nabla_z f_\theta(z) - g_1\big)\big(\nabla_z f_\theta(z) - g_1\big)^\top\right], \qquad r_{\text{bend}}(f_\theta) := \operatorname{erank}(\Sigma_J).
$$

**命题 2a（1-bit 非线性折叠下界 —— 证明要点见附录 A.3）。** *窄 1-bit 输出（$H(Y) \le 1$ bit）本身不足以诱发非线性折叠：对线性可分目标（$\deg_\pm(y) = 1$），一维线性岭函数即可零误差分类且满足 $\mathcal{F}_{\text{NL}} = 0, r_{\text{bend}} = 1$，而带 $L_2$ 正则化的梯度下降倾向低秩/最大间隔解（Lyu & Li, 2020；Chizat & Bach, 2020；Jacot, 2023——需注意 Lyu & Li 证明的是 KKT 收敛而非普适秩-1 坍缩）。反之，若 $y(z) = \operatorname{sign}(F^*(z))$（$\deg_\pm(y) \ge 2$）满足 $\mathbb{E}_\gamma[z y(z)] = 0$ 且非平凡依赖于 $m_{\text{eff}}$ 维子空间 $U$ 中的每一方向，则任何 0–1 误差趋零且归一化间隔有界的 $f_\theta$ 必满足 $\operatorname{supp}(\Sigma_J) \supseteq U$，因而即便输出为秩-1 标量，仍有 $\operatorname{rank}(\Sigma_J) \ge m_{\text{eff}}$；若标准化 $f_\theta$ 进一步在 $L^2(\gamma)$ 中逼近 $y$（等价地，间隔集中且归一化线性相关 $\mathbb{E}_\gamma[z f_\theta(z)]/\sqrt{\operatorname{Var}_\gamma(f_\theta)} \to 0$），则 $\mathcal{F}_{\text{NL}} \to 1$。*

**命题 2b（暗知识 DPI 观察 —— 附录 A.4）。** *对马尔可夫链 $F^* \to \mathcal{D}_N \to T_{\text{1bit}}$（宽教师严格仅在同一有限 1-bit 数据集 $\mathcal{D}_N$ 上训练），数据处理不等式给出 $I(F^*; z_T \mid X) \le I(F^*; \mathcal{D}_N \mid X)$：教师不能凭空创造关于 $F^*$ 的新贝叶斯信息，因而其相对公平调参从零训练的微小提升只能源于优化/正则平滑（Hinton et al., 2015）。唯有在实值边界距离 $F^*(x_i)$ 上训练的连续目标教师 $T_{\text{cont}}$ 可传递每样本 $> 1$ bit 的信息。*

---

### 2.3 定律 3 —— 跨四大现代架构的函数对称规范商（定理 3a–3e）

本节中，每个 $\mathcal{G}_{\text{arch}}$ 均指**已证函数对称群**（保持 $f_\theta$ 或 $\operatorname{sign} f_\theta$ 不变）；**不宣称**代数完备性（不排除偶发或数据依赖的额外对称性）。完整证明见附录 A.5–A.9。

1. **定理 3a（正 1-齐次无偏置与带偏置 ReLU / LeakyReLU —— 证明见附录 A.5）：**
   在 $\mathcal{G}_{\text{full}} = (\prod_{\ell=1}^{L-1} S_{d_\ell}) \ltimes (\prod_{\ell=1}^{L-1} \mathbb{R}_{>0}^{d_\ell}) \times \mathbb{R}_{>0}^L$ 作用 $\widetilde{W}_\ell = \gamma_\ell P_\ell D_\ell W_\ell D_{\ell-1}^{-1} P_{\ell-1}^\top$ 与 $\widetilde{b}_\ell = (\prod_{m=1}^\ell \gamma_m) P_\ell D_\ell b_\ell$ 下，先将所有零行活跃偏置神经元（$\|(W_\ell)_{i,:}\|_2 = 0, \|(W_{\ell+1})_{:,i}\|_2 > 0, \phi(b_{\ell,i}) \neq 0$）精确折叠入下层偏置 $b_{\ell+1} \leftarrow b_{\ell+1} + (W_{\ell+1})_{:,i}\phi(b_{\ell,i})$，再迭代剪除严格死神经元（$\|r_i\| = 0$ 或 $\|c_i\| = 0$）。在活跃图上极小化严格凸接地拉普拉斯势能 $\Phi(u) = \sum_{\ell=1}^L \|D_\ell W_\ell D_{\ell-1}^{-1}\|_F^2$（$u_0 = u_L \equiv 0$；统一 Neyshabur et al., 2015 与 Stock et al., 2019）得到唯一平衡权重 $\overline{W}_\ell = D_\ell^* W_\ell (D_{\ell-1}^*)^{-1}$、规范权重 $\widehat{W}_\ell = \overline{W}_\ell / \|\overline{W}_\ell\|_F$ 与规范偏置 $\widehat{b}_\ell = (D_\ell^* b_\ell) / \prod_{m=1}^\ell \|\overline{W}_m\|_F$，严格满足 $\widehat{\widetilde{W}}_\ell = P_\ell \widehat{W}_\ell P_{\ell-1}^\top$、$\widehat{\widetilde{b}}_\ell = P_\ell \widehat{b}_\ell$ 与精确函数缩放 $f_{\hat{\theta}}(z) = (\prod_\ell \|\overline{W}_\ell\|_F)^{-1} f_\theta(z)$。

2. **定理 3b（平滑非齐次激活：GELU、SiLU、Tanh —— 证明见附录 A.6）：**
   因 $\phi(d_i z_i) \neq d_i \phi(z_i)$，正对角缩放 $D_\ell$ **不是**函数对称性（阶段三实验 2A 直接证实 $D_\ell$ 使 GELU/SiLU 精度变化 `19.2%–26.9%`！）。函数对称子群收缩为 $\mathcal{G}_{\text{perm}} = \prod_{\ell=1}^{L-1} S_{d_\ell}$（无偏置奇函数 `tanh` 扩展含 $\mathbb{Z}_2^{d_\ell}$ 符号翻转）。因此函数探针 $\mathcal{M}_4$ **必须**通过 autograd 直接作用于原始未平衡权重 $(W_\ell, b_\ell)$（以 $\prod_\ell \|W_\ell\|_F^2$ 归一化），而 $\mathcal{B}$ 仅作为 $\mathcal{M}_1\text{--}\mathcal{M}_3$ 的可选无标度谱诊断。

3. **定理 3c（Pre-RMSNorm / Pre-LayerNorm 残差 MLP 块 —— 证明见附录 A.7）：**
   对 $h_0 = W_{\text{in}} x$，$h_\ell = h_{\ell-1} + W_\ell^{(2)} \phi(W_\ell^{(1)} \operatorname{Norm}_\ell(h_{\ell-1}) + b_\ell^{(1)}) + b_\ell^{(2)}$，及 $y = W_{\text{out}} \operatorname{Norm}_{\text{out}}(h_{L_{\text{blk}}}) + b_{\text{out}}$：
   - **Pre-RMSNorm 增益吸收与全局正交残差对称（Ashkboos et al., 2024）：** 将逐元素 RMSNorm 增益 $g_\ell$ 乘性吸收进 $\bar{W}_\ell^{(1)} = W_\ell^{(1)}\operatorname{diag}(g_\ell)$（及 $\bar{W}_{\text{out}} = W_{\text{out}}\operatorname{diag}(g_{\text{out}})$）后，$\operatorname{Norm}_\ell$ 化归为无参 $\operatorname{RMSNorm}_0(h) = \sqrt{d}\, h / \sqrt{\|h\|_2^2 + d\varepsilon}$。任意正交矩阵 **$Q_{\text{res}} \in O(d)$** 同步作用于 $(W_{\text{in}}, W_\ell^{(1)}, W_\ell^{(2)}, b_\ell^{(2)}, W_{\text{out}}) \mapsto (Q_{\text{res}} W_{\text{in}}, W_\ell^{(1)} Q_{\text{res}}^\top, Q_{\text{res}} W_\ell^{(2)}, Q_{\text{res}} b_\ell^{(2)}, W_{\text{out}} Q_{\text{res}}^\top)$，**即便对 $\varepsilon > 0$ 亦令 $f_\theta(x)$ 恒等不变**（残差偏置协变变换 $b_\ell^{(2)} \mapsto Q_{\text{res}} b_\ell^{(2)}$，*不*破坏 $O(d)$ 对称！）。
   - **Pre-LayerNorm 残差对称：** 减均值操作固定全 1 射线 $\mathbf{1}$，使残差对称群由 $O(d)$ 收缩至稳定子群 **$\operatorname{Stab}_{O(d)}(\mathbf{1}) = \{Q \in O(d) : Q\mathbf{1} = \mathbf{1}\} \cong O(d-1)$**（SliceGPT；Ashkboos et al., 2024）——其严格包含所有全局置换 $S_d$ 为离散子群——且 LayerNorm 偏移在吸收后协变变换。
   - **全局残差标量与一步闭式块内平衡：** 当 `use_final_norm=True` 且 $\varepsilon = 0$ 时，以任意全局 $c > 0$ 缩放 $(W_{\text{in}}, W_1^{(2)}, \dots, W_{L_{\text{blk}}}^{(2)})$ 使 $f_\theta(x)$ 恒等不变（当 `use_final_norm=False` 时 $f_\theta$ 缩放 $c$ 倍，仅保持 $\operatorname{sign} f_\theta$）。在每个 ReLU 块 $\ell$ 内，隐藏缩放 $D_{\text{hid},\ell}$ 完全解耦，具有**一步精确闭式解** $s_{\ell,i} = \sqrt{\|(W_\ell^{(2)})_{:,i}\|_2 / \|(W_\ell^{(1)})_{i,:}\|_2}$，严格保持残差支路范数 $\|f_\ell\|$。

4. **定理 3d（多头自注意力 Transformer —— 证明见附录 A.8）：**
   在增益吸收后的 Pre-RMSNorm Transformer（$d_{\text{model}}, H$ 头，头维 $d_h$）中，其函数对称群为
   $$
   \mathcal{G}_{\text{Trans}} = \mathcal{G}_{\text{res}} \ltimes \prod_{\ell=1}^{L_{\text{blk}}} \left[\left(S_H \ltimes \big(GL(d_h) \times GL(d_h)\big)^H\right) \times \mathcal{G}_{\text{FFN},\ell}\right],
   $$
   其中 $\mathcal{G}_{\text{res}} = O(d_{\text{model}})$（Pre-LN 为 $O(d_{\text{model}}-1)$）协变作用于**全部**残差流附着张量——`token_embed`（$E \mapsto E Q_{\text{res}}^\top$）、`pos_embed`（$P_{\text{pos}} \mapsto P_{\text{pos}} Q_{\text{res}}^\top$）、注意力投影（$W_Q, W_K, W_V \mapsto (\cdot) Q_{\text{res}}^\top, W_O \mapsto Q_{\text{res}}(\cdot)$）、FFN 权重（$W_{\text{ff1}} \mapsto W_{\text{ff1}} Q_{\text{res}}^\top, W_{\text{ff2}} \mapsto Q_{\text{res}} W_{\text{ff2}}$）及输出头（$W_{\text{head}} \mapsto W_{\text{head}} Q_{\text{res}}^\top$）；而逐头 $G_{\ell,h}, H_{\ell,h} \in GL(d_h)$ 与头置换 $\pi_\ell \in S_H$ 按 $\widetilde{W}_Q^{(\ell,h)} = G_{\ell,h}^{-\top} W_Q^{(\ell,\pi(h))} Q_{\text{res}}^\top$、$\widetilde{W}_K^{(\ell,h)} = G_{\ell,h} W_K^{(\ell,\pi(h))} Q_{\text{res}}^\top$、$\widetilde{W}_V^{(\ell,h)} = H_{\ell,h} W_V^{(\ell,\pi(h))} Q_{\text{res}}^\top$、$\widetilde{W}_O^{(\ell,h)} = Q_{\text{res}} W_O^{(\ell,\pi(h))} H_{\ell,h}^{-1}$ 作用。双线性头电路仅经头置换与正交共轭变换：
   $$
   \widetilde{M}_{QK}^{(\ell,h)} = Q_{\text{res}}\, M_{QK}^{(\ell,\pi(h))}\, Q_{\text{res}}^\top, \qquad \widetilde{M}_{VO}^{(\ell,h)} = Q_{\text{res}}\, M_{VO}^{(\ell,\pi(h))}\, Q_{\text{res}}^\top \qquad \big(M_{QK} = W_Q^\top W_K,\; M_{VO} = W_O W_V\big).
   $$
   对 $M_{QK}^{(h)} = U \Sigma V^\top$ 做秩-$d_h$ 紧凑 SVD 即得规范平衡因子 $\overline{W}_Q^{(h)} = \Sigma^{1/2}U^\top, \overline{W}_K^{(h)} = \Sigma^{1/2}V^\top$，其奇异值 $\sqrt{\sigma_i(M_{QK}^{(h)})}$ 严格满足 $GL(d_h) \times O(d_{\text{model}})$ 不变性。

5. **定理 3e（精确有限维舒尔引理 Haar-$O(d)$ 跨电路组合零分布 —— 证明见附录 A.9）：**
   对任意上游残差算子 $A \in \mathbb{R}^{d \times n_A}$ 与下游算子 $B \in \mathbb{R}^{m_B \times d}$，记 $\widehat{G}_A = AA^\top/\|A\|_F^2$、$\widehat{G}_B = B^\top B/\|B\|_F^2$，以及 Frobenius 组合能量 $T_{\text{comp}}(B, A) = \|BA\|_F^2 / (\|B\|_F^2 \|A\|_F^2) = \operatorname{Tr}(\widehat{G}_B \widehat{G}_A)$。在残差接口施加 $Q \sim \operatorname{Haar}(O(d))$（$T_Q = \operatorname{Tr}(Q^\top \widehat{G}_B Q \widehat{G}_A)$）时，对**所有有限维 $d \ge 2$** 精确成立：
   $$
   \mu_{\text{Haar}} = \frac{1}{d}, \qquad \sigma_{\text{Haar}}^2 = \frac{2\big(\operatorname{Tr}(\widehat{G}_A^2) - \frac{1}{d}\big)\big(\operatorname{Tr}(\widehat{G}_B^2) - \frac{1}{d}\big)}{(d - 1)(d + 2)}, \qquad Z_{\text{comp}}(B, A) := \frac{T_{\text{comp}}(B, A) - \frac{1}{d}}{\sigma_{\text{Haar}}}.
   $$

**ResMLP 与 Transformer 诊断量的显式不变性划分：** 在 Pre-RMSNorm ResMLP 与 Transformer 上，指标清晰划分为 **$O(d_{\text{model}})$ 不变诊断量**（`m1_kappa2`、`PR_ratio`、`Z_comp`、`ffn_m3_Z_align`、`m4_F_NL`、`m4_r_bend`，以及在 `use_final_norm=True` 且 $\varepsilon \le 10^{-9}$ 下按读出尺度归一化的 `m4_E_bend`）与 **$S_{d_{\text{model}}}$ 坐标基诊断量**（`m2_K_ent`、`res_Z_align`、`attn_Z_align` 与 `S_struct`，其依赖离散坐标基）。

---

### 2.4 定律 4 —— 无数据可辨识天花板、零分布校准连续融合（$S_{\text{struct}}$）与前馈记忆器分离律

**命题 4（无数据输入旋转不变性天花板 —— 附录 A.10）。** *对任意在输入正交基旋转 $W_1 \mapsto W_1 R$（$R \in O(d_{\text{in}})$）下保持不变的无数据诊断量 $\mathcal{D}(\theta)$，旋转任意高精度分类器的输入层将产生评分完全相同、却在所有非各向同性目标分布上精度崩塌的网络。因此，任何旋转不变的单检查点权重指标都不可能无条件认证任务泛化。*

在这一理论边界内，我们的**四指标规范不变无数据诊断套件**（$\mathcal{M}_1$：Wishart/平衡零分布 $\kappa_2$；$\mathcal{M}_2$：框架相干性 $\mathcal{K}_{\text{Gram}}$ 与元素峰度 $\mathcal{K}_{\text{ent}}$；$\mathcal{M}_3$：有效隐层接口 $\mathcal{I}_{\text{valid}}$ 上的精确闭式零对角 $S_d$-QAP 跨层对齐 $Z_{\text{align}}$ [及残差/注意力块 $Z_{\text{comp}}$]；$\mathcal{M}_4$：无数据 Wiener–Hermite 折叠 $\mathcal{F}_{\text{NL}}, r_{\text{bend}}, E_{\text{bend}}$ 与 Haar-$O(d_\ell)$ 旋转对称破缺）引入三项阶段三升级：
1. **最薄弱环节对齐 $Z_{\text{align}}^{\min} := \min_{\ell \in \mathcal{I}_{\text{valid}}} |Z_{\text{align}}(\ell)|$**（修复审计 G8）。
2. **迹+谱形联合旋转对称破缺：** 将雅可比迹能量 $Z_{\text{rot}}^{\text{energy}}(\ell)$ 与弯曲秩谱形 $Z_{\text{rot}}^{\text{rank}}(\ell) = |r_{\text{bend}} - \mu_Q(r_{\text{bend}})|/\sigma_Q(r_{\text{bend}})$（$\sigma_Q > 10^{-4}$ 保护）合成为 $Z_{\text{rot}}^{\text{joint}}(\ell) := \sqrt{\frac{1}{2}(\max(0, Z_{\text{rot}}^{\text{energy}}(\ell))^2 + (Z_{\text{rot}}^{\text{rank}}(\ell))^2)}$，即使在迹能量趋零的超各向同性电路（`d=32 mixed_deg23`）上仍能捕获对称破缺。
3. **5 支柱零分布校准连续结构评分（$S_{\text{struct}} \in [0, 1]$，不在评估池上拟合任何参数）：** 采用 5 个固定解析/阶段二设计常数（$2\sigma$ 标准正态边界、固定 `f_nl_scale = 0.05`、拉普拉斯安全比值阈值 `3.0`）——专门度量*非线性折叠*结构完整性（因而在设计上将已训练线性坍缩电路评为 $\approx 0$！）且在任一支柱（如 $\mathcal{M}_4$）缺失时闭环失效返回 `S_struct = None`：
   $$
   S_{\text{struct}}(\theta) := \Phi\!\big(Z_{\text{align}}^{\min} - 2\big) \cdot \Phi\!\big(Z_{\text{rot}}^{\text{joint,max}} - 2\big) \cdot \Phi\!\left(\frac{\mathcal{F}_{\text{NL}} - \mu_{\mathcal{F}}^{\text{null}}}{0.05} - 2\right) \cdot \max\!\left(0,\, 1 - \frac{1}{\max(r_{\text{bend}}, 1)}\right) \cdot \Phi\!\big(6 - 2 R_{\text{trap}}\big),
   $$
   其中 $\mu_{\mathcal{F}}^{\text{null}}$ 为 ReLU MLP 的精确 Cho–Saul 零均值或平滑 MLP 的激活匹配高斯 MC 零均值，$R_{\text{trap}} := \max_{\ell : \min(m,n)\ge 2} \mathcal{K}_{\text{ent}}(\widehat{W}_\ell) / \mu_{\mathcal{K}_{\text{ent}}}^{\text{bal}}(\ell)$（高斯 $=1$，拉普拉斯 $=2$，对角尖峰 $\gg 3$）。

**前馈记忆器分离律（诚实界定范围）：** 在同权重衰减的**纯前馈 MLP**（ReLU、带偏置 ReLU、GELU、SiLU，深度 $L = 3\text{--}5$）上，随机标签记忆器表现出弱跨层方向对齐（$|Z_{\text{align}}| \approx 1.0$）与更大的规范路径范数（`canon_scale_product`，衔接 Neyshabur et al., 2017），即便在非零线性相关（$\rho_1 \in \{0.25, 0.45\}$）下亦然。但**该定向分离不能单调外推至残差/连续序列架构**：严格定向审计（§4.4）显示 Pre-RMSNorm ResMLP（`X3`）、`T2_ContSeq` Transformer（`X4`）及 5 层 MLP 路径范数（`X2`）均出现完整符号反转。对共享低秩概念子空间且具非空噪声补空间 $U_0^\perp \neq \emptyset$（或循环群对称 $\mathbb{Z}_p$）的 $M \ge 2$ 个独立实例，输入锚定第一层重合度 $\mathcal{C}_{\text{core}}^{(1)}$ 无需数据即可同时分离正交概念与记忆器。

---

### 2.5 定律 5 与定律 6 —— 概念实例化 $\leftrightarrow$ 抽取、分层重置动力学与无数据可迁移性门控

设原初概念 $C_0$（家族 A：正交隐基 $U_0 \in \mathbb{R}^{r \times d}$；家族 B：循环群 $\mathbb{Z}_p$ 配合精确 $\operatorname{cond}(E) = 1.000$ 随机旋转 Helmert-Simplex 嵌入）由 $M \ge 2$ 个零相关非线性约束 $\{B_1, \dots, B_M\}$ 实例化，并在满足**标签级联合贝叶斯防泄漏** $\mathbb{P}_{\text{Bayes}}(B_3 \mid B_1, \dots, B_M) \le 0.55$（严格度量由二值化源标签预测 $B_3$ 的上限，而非由输入或中间表征）的未见同源任务 $B_3$ 与正交负控 $B_3^\perp$ 上评估。

- **经验定律 5（联合提纯 vs 事后平均）：** 在权重衰减下让单一微型主干跨 $M$ 个零相关约束共享训练（`PurifyCore`）可对齐内部基并压制噪声轴 $U_0^\perp$。事后两步自由输出主干对齐（`AlignCore`）在规范等价孪生体上精确恢复 `cos = 1.000000000000`，但在循环群上平均独立检查点时未能超越规范化 `NaiveAvg`，因后段网络对 $B_1$ 与 $B_2$ 发生分歧特化。
- **经验定律 6a（静态执行锁定 vs 动态复用分层）：** 定义 **Layer-$k$ 重置算子** $\mathcal{R}_k(\theta_{\text{core}})$（保留主干前缀 $1\dots k$，以精确 Kaiming 范数重新初始化 $k+1\dots K$ 及读出头）。前馈 MLP 对任意 $k < K$ 均遭遇静态源任务精度完全坍缩，却在内部深度 $k^*_{\text{emp}} < K$ 取得未见 $B_3$ 迁移峰值（与 Yosinski et al., 2014；Li et al., 2020；Zhou et al., 2022 及神经坍缩末层特化 Papyan et al., 2020 呼应）。
- **经验定律 6b（无数据可迁移性与第一层概念门控）：** 给定两个独立训练的源检查点 $(\theta^{(B_1)}, \theta^{(B_2)})$，经两步自由输出主干对齐（MLP）或迭代联合残差流 Procrustes + 头/FFN 匈牙利匹配（ResMLP/Transformer，即使 $V < d_{\text{model}}$ 亦精确恢复 `1.0`）得到 $C_{\text{core}}(\ell)$，再以 $B_{\text{null}} = 16$ 个自包含命题 4 输入基替身（连续输入采用 $W_1^{(B_2)} R_b, R_b \sim \operatorname{Haar}(O(d_{\text{in}}))$；离散 Transformer 采用词元置换 $\Pi_b E^{(B_2)}$）标准化得到 $\Delta C(\ell) = C_{\text{core}}(\ell) - \mu_{\text{null}}(\ell)$ 与 $Z_{\text{core}}(\ell) = \Delta C(\ell)/\max(\sigma_{\text{null}}(\ell), 0.02)$，输出：
  $$
  k^*_{\text{pred}} := \begin{cases} 0, & Z_{\text{core}}(1) \le 2.0, \\ \max\Big\{k \in \{1, \dots, K\} : \forall \ell \le k,\; Z_{\text{core}}(\ell) > 2.0 \;\land\; \Delta C(\ell) > 0.25 \max_{j \le \ell} \Delta C(j)\Big\}, & Z_{\text{core}}(1) > 2.0. \end{cases}
  $$
  诚实基线审计（§4.5）表明，在全部 70 组种子上 $k^*_{\text{pred}}$ 实际仅取值 `{0, 1}`——其扮演的是**高特异性无数据可迁移性门控**（对不可迁移对照拒绝率 `97.1%`），而非多深度（$k \ge 2$）深度选择器。

---

## 3. 实验方法论、严格定向评估准则与工程护栏

所有实验均在单卡 NVIDIA GeForce RTX 4080 上顺序运行（归档阶段三 JSON 产自审稿前 `small_matrix_rmt` v0.1.0；最终发布版为 `v0.1.1`，含闭环失效 `S_struct` 与 RMSNorm/偏置修复，float64 规范/QAP/M4 精度，`allow_nan=False`，每单元 $N = 10\text{--}15$ 随机种子；移植的阶段二脚本位于 `experiments/stage2/`，阶段三脚本位于 `experiments/`，并可通过 `common.set_deterministic` 开启确定性）。全部结果受五项显式护栏与范围说明约束：
1. **严格预声明定向 AUROC（零符号翻转）：** 所有 AUROC 均按预声明期望方向打分（`|Z_align|, Z_comp, S_struct, F_NL` 为 `Gen > Mem`；`canon_scale_product` 为 `Gen < Mem`；所有手术扰动为 `Intact > Perturbed`）。当原始数据与期望方向相反时，原样报告 `< 0.50` 的原始 AUROC 并显式标注 `(inv)`，严禁使用 `max(A, 1-A)` 事后翻盘。多指标扫描（$k$ 个指标）同时报告预指定主指标与 Bonferroni 校正 $p$ 值（`p_bonf`）。
2. **公平从零训练调参：** 阶段二 P3 的从零训练基线经 16 配置 $\text{LR} \times \text{WD}$ 验证网格寻优（`wd = 0.1`），证伪了过度乐观的蒸馏宣称。
3. **`nn.Linear` 逐层范数匹配与配对读出头：** 全部迁移对比组与 Layer-$k$ 重置中的 `nn.Linear` 主干与读出层均精确缩放至 Kaiming Frobenius 范数（`rel_err < 1e-6`）并配对读出/重置种子。*（范围说明：`T1_Z17` 的 Transformer `nn.Embedding` 表与 `T2_ContSeq` 的外部连续输入投影张量 `wi_p` 未跨组做 Frobenius 范数匹配。）*
4. **标签级联合贝叶斯防泄漏与精确 Helmert-Simplex 嵌入：** 全部家族满足经验标签级 $\mathbb{P}_{\text{Bayes}}(B_3 \mid B_1\dots B_M) \in [0.506, 0.545] \le 0.55$ 与精确 $\operatorname{cond}(E) = 1.000$（$\text{cov\_err} \le 1.33\times 10^{-15}$）。
5. **非稻草人 HTSR 对比：** 单层 HTSR 在代数构造上对手术置换 $\Pi_\ell$ 与旋转 $Q_\ell$ 天然不变（因此 HTSR $\approx 0.50$ 是代数恒等式而非意外）；对抗 HTSR 的公平实证基准是多群体留出 P5a 池（单层 HTSR 最高 `0.701` vs `S_struct` `0.9985–1.0000`）。

---

## 4. 实证结果

### 4.1 跨 ReLU、带偏置 ReLU、GELU 与 SiLU 的 1-bit 瓶颈分岔（P2 与 X1）

![跨 ReLU、带偏置 ReLU、GELU 与 SiLU 的 1-bit 瓶颈相变分岔](figures/fig1_theory_and_1bit_bifurcation.png)
*图 1：1-bit 瓶颈相变分岔（阶段二实验 2.1 P2 与阶段三实验 2A X1）。相同结构的 3 层标量读出网络在秩-1 线性坍缩（$\deg_\pm = 1$）与全维非线性折叠（$\deg_\pm = 2$）之间发生剧烈相变，雅可比弯曲有效秩 $r_{\text{bend}}$ 跨全部四类激活/偏置家族跃升 $11.4\times$ 至 $22.0\times$。*

| 架构（3 层，1-bit 标量读出） | 线性精度（$\deg_\pm = 1$） | 二次 XOR 精度（$\deg_\pm = 2$） | $r_{\text{bend}}$（线性 $\to$ 二次） | 跃升倍数（$p$ 值） | $\mathcal{F}_{\text{NL}}$（线性 $\to$ 二次） | 有符号 $Z_{\text{align}}$（线性 $\to$ 二次） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **无偏置 ReLU（$d=16$，阶段二）** | `0.996` | `0.863` | `1.22 → 13.96` | **`11.41×`** (`3.7e-5`) | `0.019 → 0.998` | `+9.98 → -8.53` |
| **无偏置 ReLU（$d=32$，阶段二）** | `0.991` | `0.863` | `1.83 → 28.73` | **`15.69×`** (`3.7e-5`) | `0.010 → 0.999` | `+20.81 → -11.22` |
| **平滑 GELU（$d=32$，阶段三 X1）** | `0.992` | `0.878` | `1.50 → 29.09` | **`19.46×`** (`1.8e-4`) | *（X1 未记录）* | *（X1 未记录）* |
| **平滑 SiLU（$d=32$，阶段三 X1）** | `0.993` | `0.898` | `1.57 → 29.51` | **`18.84×`** (`1.8e-4`) | *（X1 未记录）* | *（X1 未记录）* |
| **带偏置 ReLU（$d=32$，阶段三 X1）** | `0.992` | `0.873` | `1.33 → 29.19` | **`21.97×`** (`1.8e-4`) | *（X1 未记录）* | *（X1 未记录）* |

在阶段二 P3 中，面对 16 配置公平调参从零训练（`wd = 0.1`），同数据 1-bit 教师蒸馏仅增加 `+0.33%` 至 `+1.07%`（证伪了我们 `+5.0%` 的预注册假设并印证命题 2b），而连续暗知识蒸馏带来温和但统计一致的 `+1.66%` 至 `+3.90%` 增益（3/4 单元 $p = 4.9\times 10^{-4}$），并伴随更高的 $r_{\text{bend}}$（`+1.9%..+8.4%`）、更强的 $|Z_{\text{align}}|$（`+1.0..+3.4`）与更平坦的 $\kappa_2$（`-0.07..-0.39`）。

---

### 4.2 叠加平坦化、辛普森悖论与 Transformer 归一化混杂（P1、C1 与 X4）

![叠加-HTSR 悖论、固定 K 稀疏律、Wachter 曲线与 Transformer 头 PR](figures/fig2_superposition_and_simpson_fix.png)
*图 2：定律 1 的去混杂检验（实验 1A C1 与实验 2D X4）。（A）固定负载 $K=3d$ 下降低特征激活密度 $p_{\text{active}}$ 单调拉平 $\kappa_2(W_2)$ 且提升 $R^2$。（B）$K$ 扫描对照平衡高斯零分布与定理 1b 的 Wachter 曲线 $\kappa_2 = 2 - d/K$，透明标注 `C1` 否决触发点 `within-K=96 Spearman(alpha_Hill, R2) = -0.570`（`p=0.0087`）。（C）Transformer 头 `PR/d_h` 与绝对 `PR` 并列展示，揭示 `T2_ContSeq` 零效应与 `T1_Z17` 本征秩归一化混杂。*

- **固定 $K = 3d$ 稀疏扫描（定律 1 启发式支撑）：** 固定 $K$（$d=16$ 时 $K=48$；$d=32$ 时 $K=96$）并降低特征激活密度 $p_{\text{active}}: 0.32 \to 0.02$，使 $\kappa_2(W_2)$ 单调平坦化（$d=16$：`3.177 → 1.909`，$\rho = +0.862, p = 8.5\times 10^{-16}$；**$d=32$：`3.658 → 1.898`，$\rho = +0.970, p = 3.3\times 10^{-31}$**）而重构 $R^2$ 持续上升（`0.504 → 0.555`；`0.532 → 0.581`），同期经典 $\hat{\alpha}_{\text{Hill}}$ 与 $R^2$ 无显著相关（$\rho = +0.057, p = 0.69$；$\rho = -0.163, p = 0.26$）。需说明 $p_{\text{active}}$ 不直接进入定理 1b；在直接 $K \ge 2d$ 扫描（图 2B）中，实证 $\kappa_2(W_2)$（`1.85–2.09`）落于平衡高斯零分布内（`1.91–1.99`），尚未严格触达渐近 Wachter 曲线 $2 - d/K$（`1.50–1.83`）。
- **导致 `C1: REFUTED` 的诚实边界：**（i）在步数 `21`（$d=16$）或 `49`（$d=32$）早停宽路由模型（$d=256$）以匹配小模型 $R^2 \approx 0.56$，使其滞留在惰性高斯 MP 主体内（`wide_iso PR/d = 0.488 / 0.467`，小/宽比 `1.08× / 0.94× < 1.8×`，而收敛 `wide_full` 降至 `0.422 / 0.368`，阶段二收敛宽教师降至 `0.16–0.18`）；（ii）在固定 $K=96$（$d=32$）内部，从弱早停走向收敛检查点时 $\kappa_2$ 上升（`1.835 → 2.019`）且 $\operatorname{Spearman}(\hat{\alpha}_{\text{Hill}}, R^2) = -0.570$（$p = 0.0087$）——即**经典 HTSR 成功排序了从弱到收敛的训练轨迹**，触发 `C1` 否决阈值！
- **Transformer 头平坦化与本征秩归一化混杂（`X4`）：** 比较小头（$d_h=16$）与宽头（$d_h=32$）2 层 Transformer 在两项任务上呈现明显分叉：
  - 在 **`T1_Z17`**（精度匹配 `84.7% vs 84.1%`）上，归一化 $\operatorname{PR}/d_h$ 在 QK 上高 `1.482×`（`0.111 vs 0.075`, $p=1.95\times 10^{-3}$）、在 VO 上高 `1.753×`（`0.122 vs 0.070`, $p=1.95\times 10^{-3}$）。**关键警示：** 它们的*绝对*参与率实为 QK **`1.78`（小）vs `2.40`（宽）** 与 VO **`1.95` vs `2.23`**——宽头在绝对意义上反而更平坦，归一化比值完全可由本征秩 $\approx 2$ 的循环群傅里叶电路除以 $d_h$ 解释，不足以独立证明多义叠加！
  - 在 **`T2_ContSeq`**（精度未匹配，小 `86.6%` vs 宽 `78.6%`）上，归一化 $\operatorname{PR}/d_h$ 为**统计零效应**：QK `0.4469 vs 0.4448`（`1.005×, p = 0.846`，绝对 `7.15 vs 14.23`），VO `0.3681 vs 0.3472`（`1.060×, p = 0.084`，绝对 `5.89 vs 11.11`，尽管 VO $\kappa_2$ 在 $p=1.95\times 10^{-3}$ 下偏低）。因此我们**不将** Transformer 头 $\operatorname{PR}/d_h$ 作为缺乏固定本征秩对照时的定律 1 独立证据。

---

### 4.3 连续零分布校准融合（$S_{\text{struct}}$）、最薄弱环节 `Z_align_min` 与 $\rho_1$ 记忆器压力测试（C2、C3 与 X2）

![零分布校准连续融合 S_struct、最薄弱环节 Z_align_min 与非零线性记忆器压力测试](figures/fig3_continuous_fusion_and_memorizer.png)
*图 3：诊断与纯前馈 MLP 记忆器漏洞封堵（实验 1B C2、实验 1C C3、实验 2B X2）。（A）留出 7 群体 P5a 检测（纵轴自 `0.0` 起）。（B）覆盖全部 4/5 层与多头单接口断层（含 `L5 ReLU/GELU Pi_1`）的 `Z_align_min` vs `Z_align_max` 完整对比。（C）非零线性相关 $\rho_1 \in \{0.25, 0.45\}$ 下的严格预声明定向 AUROC。*

1. **留出 7 群体结构检测（`C3` 第一部分）：** 在留出种子上（每宽度 $N=160$，P5a 划分 $N=120$：20 个高折叠非线性正例含 10 个 `mixed_deg23` vs 100 个随机、线性坍缩、断 $\Pi$、断 $Q$、对角尖峰负例），`S_struct`（5 个固定解析/阶段二常数，零评估池拟合）取得 $d=16$ **`AUROC = 0.9985`（`macro-F1 = 0.9316`，`mixed_deg23` 漏检 `0/10`）** 与 $d=32$ **`AUROC = 1.0000`（`macro-F1 = 0.9853`，`20/20 TP, 0/10 mixed_deg23 FN, 1/100 FP`）**（全 $N=160$：`0.9989 / 1.0000`），远超旧版 `table2`（`0.9790 / 0.9370`，漏检 `5/10` 与 `10/10`）及单层 HTSR 最佳值（`0.7008 / 0.7015`，LOOCV `0.6740 / 0.6670`）。需注意 `Pop 2`（已训练线性电路）在该非线性折叠检测器中被定义为负类，设计评分为 `0.000`。
2. **最薄弱环节 `Z_align_min`（`C3` 第二部分与 `X2`）：** 在 4/5 层 ReLU 与 GELU MLP 全部 10 个有效内部单层断层 $\Pi_\ell$（包括 `Z_max` 为 `0.98 / 0.94` 的 `L5 ReLU/GELU Pi_1`）上，**`Z_align_min` 达到精确有符号 `AUROC = 1.0000`**（$p = 1.8\times 10^{-4}$），而 `Z_align_max` 在 `L5_relu Pi_2` 跌至 `0.330`、在 `L5_gelu Pi_2` 跌至 `0.420`。严格 `C3` 唯一触发否决门槛的是 `d32 multihead_3L`（$d_{\text{out}} = 3$，完好读出接口 QAP 偏弱 `2.83`：`Z_align_min = 0.792 < 0.85`，对比盲视的 `Z_align_max = 0.521`，而 `S_struct = 1.000`）。
3. **非零线性相关压力测试（`C2`，纯 MLP）：** 同一宽度下的 $\rho_1 = 0.25$ 与 $\rho_1 = 0.45$ 单元共享同一同权重衰减（`0.02`）记忆器池（`canon_scale_product` 均值：$d=16$ 为 `1245.36`，$d=32$ 为 `1045.76`，训练于 $n_{\text{mem}} = 400 / 800$ 高斯样本）。当 $\rho_1$ 升至 `0.45` 时，泛化器 `F_NL` 降至 `0.631`（$d=16$）与 `0.652`（$d=32$）——严格*低于*记忆器（`0.881 / 0.877`，原始定向 `F_NL` AUROC 跌至 `0.000`！）。但预声明定向的 **`|Z_align|`（`0.996–1.000`）**、**`canon_scale_product`（`Gen < Mem`：定向 `1.000`，原始 `0.000`，与 Neyshabur et al., 2017 一致）** 与 **`S_struct`（`1.000`）** 在全部 4 单元稳健通过（$p \le 4.1\times 10^{-6}$，跨 $k=9$ 指标 `p_bonf <= 3.7e-5`）。多实例 `C_core_layer1` 退化至 `0.578–0.800`（vs 正交）与 `0.338–0.600`（vs 记忆器）（`C2: PARTIAL`），因 C2 目标张满全部 $r = d$ 维（$U_0^\perp = \emptyset$）。

---

### 4.4 跨架构严格定向审计与 $\mathbb{Z}_{17}$ 右截尾超随机加速（C4 与 X1–X4）

![跨架构不变性、严格定向检测矩阵、概念迁移与截尾加速](figures/fig4_cross_architecture_matrix.png)
*图 4：采用严格预声明定向 AUROC 的跨架构验证（实验 2A–2D X1–X4 与实验 1D C4）。全文零符号翻转：ResMLP（`X3`）与 `T2_ContSeq`（`X4`）记忆器反转（原始 `0.00`）以及 `X4` 全部 5 项 `< 0.75` 否决项（含 `T2 FFN_Pi = 0.615`）均原样呈现；右截尾 `C4` 加速均显式标注下界（`≥`）。*

| 架构家族（$d = 32$） | 对称误差（不变子集） | 手术检测：严格定向 AUROC（主指标 / 最优-of-$k$） | 记忆器分离：严格定向 AUROC | `PurifyCore - Scratch` ($\Delta_{\text{spec}}$) |
| :--- | :--- | :--- | :--- | :---: |
| **平滑 GELU / SiLU（3 层，`X1`）** | $\mathcal{G}_{\text{perm}}$：**`2.5e-14`**（$D_\ell$ 破坏精度 `19–27%`） | $\Pi_1, \Pi_2, Q_1$：**全 `1.000`**（`S_struct`） | `|Za|`, `path`, `S`：**全 `1.000`** | **`+15.8% / +15.8%`** (`+21.9% / +21.3%`) |
| **带偏置 ReLU（3 层，`X1`）** | $\mathcal{G}_{\text{full}}$（含 $\widehat{b}_\ell$）：**`2.5e-14`** | $\Pi_1, \Pi_2, Q_1$：**全 `1.000`**（`S_struct`） | `|Za|`, `path`, `S`：**全 `1.000`** | **`+14.9%`** (`+20.5%`) |
| **深层 4L & 5L ReLU/GELU（`X2`）** | $\mathcal{G}_{\text{full}} / \mathcal{G}_{\text{perm}}$：**`1.4–3.9e-14`** | 全部 10 个有效 $\Pi_\ell$：**`1.000`**（`Z_min`）；$Q_{1..3}$ `0.90–1.00`, `L5_relu Q4` `0.71` | `Z_min`：**`0.990–1.000`** *（L5 `path` 反转：`0.03/0.00`！）* | *（见 §4.5）* |
| **4 块 Pre-RMSNorm ResMLP（`X3`）** | $P_{\text{res}}$ `5.8e-15`, $Q_{\text{res}}$ `2.9e-15`, 块 $D_\ell$ `5.4e-15`, $c$ `3.8e-15` | `ResPerm` 原始 $Z_{\text{comp}}$：**`0.00 / 0.13 / 0.21`** *（反转！）*, blk4 **`0.95`**；`BlkPi`: `0.10–0.67`；`BlkQ`: `0.76–0.92` | **全部反转：** `Z_comp` **`0.000`**, `Z_blk` `0.230` *（v0.1.0 部分支柱 `S_struct` `0.210`；v0.1.1 返回 `None`）* | **`+16.9%`** (`+24.0%`, `vs Mem +20.3%`) |
| **2 层 Transformer `T1_Z17`（`X4`）** | $(GL(16)^2)^2 \times S_2 \times \mathcal{G}_{\text{FFN}}$：**`4.5e-13`**；$Q_{\text{res}}$ **`7.1e-15`** | `ResAttnFFN` **`1.000`**（$k=9, p_{\text{bonf}}=.0016$），`FFN_Pi` **`1.000`**（$k=6, p_{\text{bonf}}=.0011$），`FFN_Q` **`0.970`**；**`HeadQK 0.500`**、**`HeadVO 0.645`** *（否决）* | `Z_comp_max` **`1.000`**, `Z_min` **`0.990`**, `ffn_Z` `0.980`（`F_NL` 反转 `0.00`） | **`+20.8%`** (`+14.9%`, `vs Mem +17.2%`) |
| **2 层 Transformer `T2_ContSeq`（`X4`）** | 完整 $\mathcal{G}_{\text{Trans}}$：**`4.1e-15`**（原始 HTSR 破缺 `2.03`） | `FFN_Q` **`0.910`**（$p=.0022$）；`ResAttnFFN` 主指标 `Z_comp` **`0.660`**（最优-of-9 `F_NL 0.780`, $p_{\text{bonf}}=.339$）；**`FFN_Pi 0.615`**、**`HeadQK 0.500`**、**`HeadVO 0.555`** *（3 项否决！）* | **全部反转：** `Z_comp_max` **`0.000`**, `Z_min` `0.160`, `ffn_Z` `0.190`, `F_NL` `0.300` | **`+7.5%`** (`+7.0%`, `vs Mem +7.0%`) |
| **顿悟 $p$ 类 $\mathbb{Z}_{17}$（`C4`）** | $\mathcal{G}_{\text{full}}$：**`3.6e-15`**（`acc = 93.1% / 93.4%`） | $\Pi_1, \Pi_2, Q_1$：**全 `1.000`**（`Z_min`, `Z_rot_joint`, `S_struct`） | — | `Z17_d32` `L1=0.728`, **`≥ 30× / ≥ 60×`** 截尾加速 |

**严格定向审计的四项关键发现：**
1. **记忆器分离的严格适用范围：** 在预声明符号下，纯前馈 MLP（`P5b`、`C2`、`X1`、`X2` `Z_align_min`）与离散词元 `T1_Z17` 取得 `0.98–1.00` 的记忆器分离，而 **Pre-RMSNorm ResMLP（`X3`）与连续序列 Transformer（`T2_ContSeq`）均严格反转**（原始 `Z_comp = 0.000`、`Z_align_min = 0.160`，以及审稿前 v0.1.0 部分支柱 ResMLP `S_struct = 0.210` [v0.1.1 闭环失效返回 `None`]——记忆器反而具有*更高*的正向组合对齐，而泛化器通过正交/反向对齐的残差子空间路由！）。同样，在 5 层 MLP（`X2`）上，`canon_scale_product` 亦发生反转（原始 `0.970 / 1.000` $\to$ 定向 `0.030 / 0.000`）。
2. **`X4` 全部 5 项定向否决项：** 与简化摘要不同，在严格定向评分下 `X4` 触发了**五项** `< 0.75` 否决门槛：两项任务上的单头 `HeadQK`（`0.500 / 0.510`）与 `HeadVO`（`0.645 / 0.555`，被残差跳连与伙伴头掩蔽），**以及 `T2_ContSeq FFN_Pi = 0.615`**（$k=6, p_{\text{bonf}}=1.0$）；同时 `T2_ContSeq` 的 `ResAttnFFN` 在主指标 `attn_vo_ffn_Z_comp_min` 上仅达 `0.660`（`m3_Z_comp_min` 为 `0.455`，最优-of-9 `m4_F_NL = 0.780`, $p_{\text{bonf}}=0.339$）。`T2_ContSeq` 较弱的 FFN 置换敏感度与实验 3 中 `T2_ContSeq` 由注意力主导的结论（`Attn_only > FFN_only` 达 `+4.0%`, $p=5.9\times 10^{-3}$）高度一致。
3. **ResMLP 反向对齐残差几何（`X3`）：** 在 4 块 Pre-RMSNorm ResMLP 中，块 1–3 呈现*负向/反向对齐*的跨块残差组合（原始定向 `ResPerm` AUROC `0.000, 0.130, 0.210`；仅块 4 正向对齐达 `0.950`），因此盲目的正向阈值检测器在块 1–3 上失效！
4. **审计 G7 与 G9a 闭环（`C4`）：** 顿悟 $p$ 类 $\mathbb{Z}_{17}$（`93.1% / 93.4%`）在全部手术破坏上达到 **`1.000`**，而 `pclass_Z11/Z13_d16`（`3.3% / 2.2%`）证实了傅里叶宽度硬下限 $d \ge 2(p-1)$。在家族 B `Z17_d32` 未见 $B_3$ 迁移的严格超随机阈值 $\tau \in \{0.55, 0.65, 0.75\}$ 上，`Scratch`（`0.479`，达标率 `20% / 0% / 0%`，在 `T_max = 600` 处右截尾）与 `Memorizer`（`0.468`）停滞于随机以下，而 `PurifyCore`（`0.663`）取得下界加速 **`≥ 30× / ≥ 12×`**（`100% / 80%`），`Layer1_Only`（`0.728`，$\Delta_{\text{spec}} = +24.2\%$）取得 **`≥ 60× / ≥ 30× / ≥ 15×`**（`100% / 100% / 70%`）！*（注：`exp1d` 记忆器主干训练于 `wd = 0.02`，源主干训练于 `wd = 0.8`。）*

---

### 4.5 分层重置动力学、LOSO 无偏检验与无数据可迁移性门控（定律 6 / P7）

![跨 7 个架构-任务单元的分层重置深度曲线与 LOSO 无偏显著性](figures/fig5_layer_split_depth_law.png)
*图 5：跨 7 个架构–任务单元的逐层 Layer-$k$ 重置扫描（实验 3 P7，每单元 $N=10$ 种子）。**7 个单元中的 4 个**（全部 4 个深层 MLP）显示统计显著的内部最优并通过零泄漏留一种子法（LOSO）检验（$p \le 5.9\times 10^{-3}$），而 **3 个单元**（ResMLP $p=0.064$、`T1_Z17` 同种子 $p=0.23$ / LOSO $p=0.77$、`T2_ContSeq` $p=0.625$）统计无定论（`0/7` 达峰于 `Keep All`，精确无效应零概率 $P = 25/128 = 0.195$）。*

![无数据 Z_core 可迁移性门控对比常数 k=1 与层索引基线](figures/fig6_datafree_kstar_prediction.png)
*图 6：定律 6b 的诚实基线评估（`results/signed_audit_addendum.json`）。（A）分层 `(cell, layer)` 置换检验（`10,000` 次抽样：层内 $\rho = +0.165, p_{\text{two}} = 0.0079$）对照合并层索引基线（`-layer_idx: +0.514`、`1[l=1]: +0.652` > `Z_core: +0.484`）。（B）逐种子（`66.5%`）与中位数预测（`68.5%`）神谕捕获对比常数 `k = 1`（捕获 `82.7%`，**对照拒绝 `0.0%`** vs `Z_core` **对照拒绝 `97.1%`**）。*

| 单元（$K$ 组件） | 静态上限（$k<K$） | 动态 $B_3$（`k=0 → k*_emp → Keep All`） | $k^*_{\text{emp}}$ | 逐种子 $k^*_{\text{pred}}$（`{k:n}`） | 同种子 vs Keep All ($p$) | **LOSO 无偏** vs Keep All ($p$) | 神谕捕获（`逐种子` / `中位` / `常数 k=1`） | $\Delta_{\text{spec}}(k^*_{\text{emp}})$ | 种子内均值 $\rho(Z_{\text{core}})$ | 对照误报（正交 / 记忆） |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4L ReLU — 家族 A** ($K=3$) | `0.511` | `0.559 → 0.754 [k=1: .754] → 0.711` | `2` | `{1:10}` | **`+4.3%`** (`.0059`) | **`+3.45%`** (`.0059`) | `99.8% / 99.8% / 99.8%` | `+24.4%` | `+0.600` | `0% / 0%` |
| **4L ReLU — $\mathbb{Z}_{17}$** ($K=3$) | `0.497` | `0.467 → 0.748 → 0.651` *（冻结 `.814 vs .487`）* | **`1`** | `{1:10}` | **`+9.8%`** (`.0020`) | **`+9.77%`** (`.0020`) | `100.0% / 100.0% / 100.0%` | `+27.6%` | **`+0.700`** | `10% / 0%` |
| **5L ReLU — 家族 A** ($K=4$) | `0.500` | `0.553 → 0.755 → 0.695` | **`1`** | `{1:10}` | **`+5.9%`** (`.0020`) | **`+5.93%`** (`.0020`) | `100.0% / 100.0% / 100.0%` | `+24.3%` | `+0.560` | `0% / 0%` |
| **4L GELU — 家族 A** ($K=3$) | `0.500` | `0.567 → 0.754 → 0.721` | **`1`** | `{1:10}` | **`+3.3%`** (`.0020`) | **`+3.34%`** (`.0020`) | `100.0% / 100.0% / 100.0%` | `+23.6%` | **`+0.700`** | `0% / 10%` |
| **4 块 ResMLP — 家族 A** ($K=5$) | `0.826` *（跳连）* | `0.578 → 0.769 [k=1: .730] → 0.756` | `3` | `{0:4, 1:6}` | `+1.3%` (`.0645`) | `+1.30%` (`.0645`) | **`48.8%`** `/ 79.4% / 79.4%` | `+25.6%` | `+0.520` | `0% / 0%` |
| **2L Trans. — `T1_Z17`** ($K=5$) | `0.588` | `0.510 → 0.716 [Emb] → 0.674` | `1` | `{0:8, 1:2}` | `+4.2%` (`.2324`) | **`-1.12%`** (`.7695`) | `16.5% / 0.0% / 100.0%` | `+18.6%` | `+0.420` | `0% / 10%` |
| **2L Trans. — `T2_ContSeq`** ($K=5$) | `0.746` | `0.504 → 0.558 → 0.555` | `4` | `{0:9, 1:1}` | `+0.3%` (`.6250`) | `+0.34%` (`.6250`) | `0.6% / 0.0% / -0.6%` | `+5.8%` | `+0.080` | `0% / 10%` |
| **汇总（7 单元）** | — | `0/7` 达峰于 `Keep All`（$P_{\text{null}} = 0.195$） | `4/7` 显著 | 仅 `k ∈ {0,1}` | `4/7` 通过 | **`4/7` 通过** | **`66.5% / 68.5%`** vs **`82.7%`** | — | 分层 `ρ=+0.165, p=.0079` | **`97.1%`** `k*=0` *（vs `0%`）* |

**实验 3 与定向重分析的三项坦诚结论：**
1. **全部 4 个深层 MLP 内部最优稳健成立（零胜者诅咒偏差）：** 通过留一种子法（LOSO）严格样本外选择 $k^*_{-s} = \arg\max_{k \in \{0..K-1\}} \text{mean}_{j\neq s} \operatorname{Acc}_j(k)$，全部 4 个深层 MLP 均显著通过（`+3.45%` 至 `+9.77%`，全部 $p \le 5.9\times 10^{-3}$；冻结核心 $\mathbb{Z}_{17}$ 更是跃升 `+32.7%`，`0.814 vs 0.487`！）。相比之下，ResMLP（`+1.30%, p=0.0645`）、`T1_Z17`（同种子 `+4.2%, p=0.23`，LOSO `-1.12%, p=0.77`）与 `T2_ContSeq`（`+0.34%, p=0.625`）在统计上**无定论**。
2. **定律 6b 是无数据可迁移性门控，而非多深度选择器：** 在全部 70 组种子上，`k_star_pred` 仅取值 `{0, 1}`。因此在已知可迁移的正任务上，平凡常数规则 `k = 1` 取得更高的均值神谕捕获（`82.7%`，`4/7` 精确命中），高于 `Z_core`（逐种子 `66.5%` / 中位数预测 `68.5%`，`3/7` 精确命中），且朴素合并 `Spearman(Z_core, marg) = +0.484` 弱于 `-layer_index`（`+0.514`）与 `1[l=1]`（`+0.652`）。`Z_core` 提供的、任何常数规则或层索引都无法替代的价值在于：（i）对不可迁移正交概念（`1.4%` 误报）与记忆器（`4.3%` 误报）的 **`97.1%` 拒绝率**（常数 `k=1` 为 `0.0%`）；（ii）统计显著且**无伪重复的层内 `(cell, layer)` 信号**（跨 28 层的 `10,000` 次分层置换：层内合并 $\rho = +0.1647, p_{\text{two}} = 0.0079$；合并观测 `+0.4843` vs 层内置换零分布 `+0.4174 ± 0.0237, p_two = 0.0047`）。
3. **Transformer 输出 `k*_pred = 0` 的精确零分布机理：** 在 `exp3_layer_split_law.py` 中，**`T1_Z17`** 使用离散 `vocab_size = 17 < d_model = 32` 词元置换零分布，而 **`T2_ContSeq`** 使用连续 `d_in = 16 < d_model = 32` Haar-$O(16)$ 输入旋转零分布。两者均在秩亏输入矩阵（`17` 或 `16 < 32`）上拟合无约束 $32\times 32$ 正交 Procrustes 矩阵 $Q_{\text{res}} \in O(32)$，从而吸收了零分布方差，将 $Z_{\text{core}}(1)$ 压缩至 `0.76`（`T1`）与 `0.36`（`T2`）（均低于 `2.0`）。以 Gram 不变 $E E^\top$ 余弦重合度替代无约束 $O(d_{\text{model}})$ Procrustes 是直接的后续改进方向。

---

## 5. 局限性与开放问题

1. **命题 4 天花板：** 缺乏数据或多实例锚定时，单检查点诊断无法突破 $W_1 \mapsto W_1 R$ 输入基旋转不变性。
2. **纯 MLP 之外的记忆器符号反转：** 残差/连续序列模型（`X3`、`T2_ContSeq`）因反向对齐的残差流路由反转了预声明记忆器与 `ResPerm` 方向，亟需面向特定架构的定向理论。
3. **`C_core_layer1` 的子空间条件：** 多实例第一层重合度依赖非空噪声补空间 $U_0^\perp \neq \emptyset$（或离散群对称），在满秩 $r = d$ 平衡符号翻转目标（`C2`）上性能退化。
4. **Transformer 单头掩蔽与秩亏 Procrustes 零分布：** 单头破坏（`HeadQK/VO`）被残差跳连与完好伙伴头掩蔽，且 $V, d_{\text{in}} < d_{\text{model}}$ 零分布压缩 `Z_core(1)`。
5. **尺度与真实预训练主干：** 将框架从 $d \in \{16, 32\}$ 合成数学/算法基准扩展至 $d \in \{64, 128, 256\}$ 真实预训练模型仍有待开展。

---

## 6. 复现性与开源软件可用性

全部算子、诊断工具、手术扰动与重置工具均随 `small_matrix_rmt` **v0.1.1** 发布（`src/small_matrix_rmt/`，`tests/test_suite.py` 共 19 项单元测试在 `1.34s` 内全部通过）。**阶段三（`9/9` 判据与严格定向/基线重分析）**由 `python experiments/run_all.py` 与 `python experiments/reanalyze_signed_and_baselines.py` 端到端复现，全部 6 张论文图由 `python scripts/generate_figures.py` 重绘（归档阶段三 JSON 记录自审稿前 `v0.1.0` 构建；`v0.1.1` 合入了全部审稿后库修复，含缺失支柱架构上的闭环失效 `S_struct`）。对于阶段二（`P1–P6d`），`experiments/stage2/` 随附移植后的实验脚本（已通过 `python experiments/stage2/run_stage2.py --check` 编译/导入验证）与归档基线总账 `results/stage2_baseline_scorecard.json`（训练脚本需 CUDA GPU；可通过 `common.set_deterministic` 开启严格确定性模式）。

---

## 附录 A. 形式化证明与解析推导

### A.1 定理 1a 证明（ETF 谱离散度衰减与尾部正则性）
记 $S_1 = \sum_{k=1}^K a_k > 0$，$S_2 = \sum_{k=1}^K a_k^2$。由 $\|v_k\|_2 = 1$ 得 $\operatorname{Tr}(M) = \sum_k a_k \|v_k\|_2^2 = S_1$，故 $\bar{\eta} = S_1/d$。展开 $\operatorname{Tr}(M^2) = \sum_{i,j} a_i a_j (v_i^\top v_j)^2 = S_2 + \mu_{\text{Welch}}^2(S_1^2 - S_2) = (1-\mu_{\text{Welch}}^2)S_2 + \mu_{\text{Welch}}^2 S_1^2$。代入 $1 - \mu_{\text{Welch}}^2 = \frac{K(d-1)}{d(K-1)}$ 与 $\mu_{\text{Welch}}^2 - \frac{1}{d} = -\frac{d-1}{d(K-1)}$ 得
$$
\sum_{r=1}^d (\eta_r - \bar{\eta})^2 = \operatorname{Tr}(M^2) - \frac{S_1^2}{d} = \frac{d-1}{d(K-1)}(K S_2 - S_1^2).
$$
两边除以 $d\bar{\eta}^2 = S_1^2/d$ 即得精确恒等式 $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}(\frac{K S_2}{S_1^2} - 1) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$。对矩形 $W = V\operatorname{diag}(\sqrt{a})$，$WW^\top = M$ 故 $\lambda_r = \eta_r$，（i）精确成立；对对称半正定方阵 $W = M$，$\sigma_r(W) = \eta_r$ 故 $\operatorname{CV}^2(\sigma) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$。记 $\eta_r = \bar{\eta}(1+\delta_r)$，其中 $\frac{1}{d}\sum\delta_r = 0$ 且 $v := \frac{1}{d}\sum\delta_r^2 = \operatorname{CV}^2(\eta)$，则 $\frac{1}{d}\sum(1+\delta_r)^2 = 1+v$ 且 $\frac{1}{d}\sum(1+\delta_r)^4 = 1+6v+\frac{4}{d}\sum\delta_r^3+\frac{1}{d}\sum\delta_r^4$，得 $\kappa_2(M)-1 = \frac{4v + O(\max_r|\delta_r|\cdot v)}{(1+v)^2}$。当 $d,K\to\infty$ 且 $K\le d(d+1)/2$ 时，$\operatorname{CV}^2(\eta)\to 0 \iff \operatorname{CV}^2(a)=o(K/d)$；在 $\operatorname{CV}^2(a)=O(1)$ 且 $\max_r|\delta_r|=O(\sqrt{d/K})$ 下有 $\kappa_2(M)-1 = \frac{4(d-1)}{K-1}\operatorname{CV}^2(a) + O((d/K)^{3/2})$。反例：取 $a_k = k^{-2}$，有 $S_1\to \pi^2/6, S_2\to \pi^4/90$，从而 $\operatorname{CV}^2(a) = \frac{K S_2}{S_1^2}-1 = \frac{2}{5}K + O(1)$，故 $\operatorname{CV}^2(\eta)\to \frac{2}{5}(d-1) = 6.0$（$d=16$）。$\square$

### A.2 定理 1b 证明（自由压缩 Wachter 矩恒等式）
令 $\tilde{U} = \sqrt{\frac{d}{K}} U, \tilde{V} = \sqrt{\frac{d}{K}} V$，则 $P = \tilde{U}^\top \tilde{U}$ 与 $Q = \tilde{V}^\top \tilde{V}$ 是 $\mathbb{R}^{K\times K}$ 中秩为 $d$ 的正交投影，归一化迹 $\phi(P) = \phi(Q) = d/K = \tau \in (0, 1)$。$\frac{d^2}{K^2} W W^\top = \tilde{V}\tilde{U}^\top \tilde{U}\tilde{V}^\top$ 的非零特征值与 $QPQ$ 在 $\operatorname{im}(Q)$ 上的 $d$ 个特征值重合。当 $P, Q$ 在非交换概率空间 $(M_K(\mathbb{R}), \phi = \frac{1}{K}\operatorname{Tr})$ 中渐近自由时（Wachter, 1980；Collins, 2005），Bernoulli($\tau$) 投影的自由累积量为 $\kappa_1 = \tau, \kappa_2 = \tau(1-\tau)$，经非交叉划分展开得 $\phi(QPQ) = \phi(P)\phi(Q) = \tau^2$ 与 $\phi((QPQ)^2) = \phi(PQPQ) = \tau^2\phi(P)\phi(Q) + 2\tau(1-\tau)\tau^2 = 2\tau^3 - \tau^4$。将迹从 $K$ 限制到 $d$ 维支集 $\operatorname{im}(Q)$ 需除以 $\tau$：$m_1 = \tau^2/\tau = \tau$，$m_2 = (2\tau^3 - \tau^4)/\tau = \tau^2(2-\tau)$，故 $\kappa_2^{\text{Wachter}}(\tau) = m_2/m_1^2 = 2 - \tau < 2$。$\square$

### A.3 命题 2a 证明要点（Wiener–Hermite 折叠下界）
由 Stein 引理写作 $f_\theta(z) = \mu_0 + g_1^\top z + f_{\ge 2}(z)$，$g_1 = \mathbb{E}_\gamma[\nabla_z f_\theta]$。若 $\operatorname{supp}(\Sigma_J) \subseteq V \subsetneq U$，则存在单位向量 $u \in U \cap V^\perp$ 使得 $u^\top(\nabla_z f_\theta(z) - g_1) = 0$ $\gamma$-几乎处处成立，即 $f_\theta(z) = h(P_V z) + (g_1^\top u)(u^\top z)$ 沿 $u$ 严格仿射。因 $y(z) = \operatorname{sign}(F^*(z))$ 满足 $\mathbb{E}_\gamma[z y(z)] = 0$ 且沿 $u$ 非单调变号，任一沿 $u$ 的仿射截面在正测度柱集上必然产生远离零的条件 0–1 误差，与 $\mathbb{P}(\operatorname{sign}(f_\theta)\neq y)\to 0$ 矛盾，故 $\operatorname{rank}(\Sigma_J) \ge \dim(U) = m_{\text{eff}}$。又由 Parseval 正交性 $\operatorname{Var}_\gamma(f_\theta) = \|g_1\|_2^2 + \operatorname{Var}_\gamma(f_{\ge 2})$，标准化 $f_\theta$ 在 $L^2(\gamma)$ 逼近偶函数 $y$ 时 $g_1 = \mathbb{E}_\gamma[z f_\theta(z)] \to \mathbb{E}_\gamma[z y(z)] = 0$，得 $\mathcal{F}_{\text{NL}} \to 1$。$\square$

### A.4 命题 2b 证明（1-bit DPI 观察）
由于 $T_{\text{1bit}}$ 仅是 $\mathcal{D}_N$ 的（可随机化）函数，条件于 $X$ 满足马尔可夫链 $F^* \to \mathcal{D}_N \to z_T$。由数据处理不等式直接得 $I(F^*; z_T \mid X) \le I(F^*; \mathcal{D}_N \mid X)$。$\square$

### A.5 定理 3a 证明（接地拉普拉斯平衡与活跃偏置折叠）
对任意零行神经元 $(\ell, i)$（$(W_\ell)_{i,:} = 0$），其激活后输出恒为常数 $\phi(b_{\ell,i})$，故执行 $b_{\ell+1} \leftarrow b_{\ell+1} + (W_{\ell+1})_{:,i}\phi(b_{\ell,i})$ 并清零 $(W_{\ell+1})_{:,i}, b_{\ell,i}$ 恒等保持 $f_\theta(x)$。迭代剪除死神经元后，所有存活神经元均连通至固定边界 $\{0, L\}$。对 $\Phi(u) = \sum_{\ell=1}^L \sum_{i,j} (W_\ell)_{ij}^2 e^{2(u_{\ell,i}-u_{\ell-1,j})}$（$u_0 = u_L \equiv 0$），二次型 $v^\top \nabla^2\Phi(u) v = 4\sum_{\ell,i,j}(W_\ell)_{ij}^2 e^{2(u_{\ell,i}-u_{\ell-1,j})}(v_{\ell,i}-v_{\ell-1,j})^2 > 0$ 对所有 $v \neq 0$ 严格成立（因每连通分量均触及 $v=0$ 的接地边界），证得严格凸性、强制性与唯一全局极小点 $u^*$（满足 $\|( \overline{W}_\ell )_{i,:}\|_2 = \|( \overline{W}_{\ell+1} )_{:,i}\|_2$）。对任意 $(\{P_\ell\}, \{D_\ell\}, \{\gamma_\ell\}) \in \mathcal{G}_{\text{full}}$，令 $\Gamma = \prod_{\ell=1}^L \gamma_\ell$、$c_\ell = \frac{\ell}{L}\ln\Gamma - \sum_{m=1}^\ell \ln\gamma_m$（$c_0 = c_L = 0$，$\gamma_\ell e^{c_\ell - c_{\ell-1}} = \Gamma^{1/L}$）。作换元 $u_\ell = P_\ell^\top \tilde{u}_\ell + \ln D_\ell - c_\ell\mathbf{1}$ 得 $\widetilde{\Phi}(\tilde{u}) = \Gamma^{2/L}\Phi(u)$，于是 $\overline{\widetilde{W}}_\ell = \Gamma^{1/L} P_\ell \overline{W}_\ell P_{\ell-1}^\top$，经 Frobenius 归一化精确消去 $\Gamma^{1/L}$ 得 $\widehat{\widetilde{W}}_\ell = P_\ell \widehat{W}_\ell P_{\ell-1}^\top$；对偏置， $\tilde{D}_\ell^* \widetilde{b}_\ell = \Gamma^{\ell/L} P_\ell D_\ell^* b_\ell$ 除以 $\prod_{m=1}^\ell \|\overline{\widetilde{W}}_m\|_F = \Gamma^{\ell/L}\prod_{m=1}^\ell \|\overline{W}_m\|_F$ 亦精确消去 $\Gamma^{\ell/L}$，得 $\widehat{\widetilde{b}}_\ell = P_\ell \widehat{b}_\ell$ 与 $f_{\hat{\theta}}(z) = (\prod_\ell \|\overline{W}_\ell\|_F)^{-1} f_\theta(z)$。$\square$

### A.6 定理 3b 证明（平滑非齐次对称）
对任意逐元素激活 $\phi$ 与 $P_\ell \in S_{d_\ell}$ 均有 $P_\ell \phi(z) = \phi(P_\ell z)$，故 $\widetilde{W}_\ell = P_\ell W_\ell P_{\ell-1}^\top, \widetilde{b}_\ell = P_\ell b_\ell$ 恒等保持 $f_\theta$；对无偏置奇函数 `tanh` 还可扩充符号置换 $S_\ell \in \{\pm 1\}^{d_\ell}$。反之，$\phi(d z) = d\phi(z)$ 对所有 $z\in\mathbb{R}$ 仅对分段线性齐次函数成立，故对角缩放必然改变平滑激活的函数输出。$\square$

### A.7 定理 3c 证明（Pre-RMSNorm / Pre-LN ResMLP 与一步平衡）
吸收增益 $g_\ell$ 后 $W_\ell^{(1)}\operatorname{diag}(g_\ell)\operatorname{RMSNorm}_0(h) = \bar{W}_\ell^{(1)}\operatorname{RMSNorm}_0(h)$。对任意 $Q \in O(d)$ 有 $\|Qh\|_2^2 = \|h\|_2^2$，故对所有 $\varepsilon \ge 0$ 恒有 $\operatorname{RMSNorm}_0(Qh) = Q\operatorname{RMSNorm}_0(h)$。对层号 $\ell$ 归纳：$\tilde{h}_0 = Q W_{\text{in}} x = Q h_0$，且
$$
\tilde{h}_\ell = Q h_{\ell-1} + Q W_\ell^{(2)} \phi\!\big(W_\ell^{(1)} Q^\top Q \operatorname{RMSNorm}_0(h_{\ell-1}) + b_\ell^{(1)}\big) + Q b_\ell^{(2)} = Q h_\ell,
$$
从而 $\tilde{y} = W_{\text{out}} Q^\top Q \operatorname{RMSNorm}_0(h_{L_{\text{blk}}}) + b_{\text{out}} = y$。对 Pre-LayerNorm，$\operatorname{LN}_0(h)$ 含中心化投影 $I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top$，与 $Q \in O(d)$ 交换当且仅当 $Q\mathbf{1} = \mathbf{1}$，即 $Q \in \operatorname{Stab}_{O(d)}(\mathbf{1}) \cong O(d-1)$（SliceGPT；Ashkboos et al., 2024）。当 $\varepsilon = 0$ 时 $\operatorname{RMSNorm}_0(ch) = \operatorname{RMSNorm}_0(h)$，故以 $c > 0$ 缩放 $(W_{\text{in}}, \{W_\ell^{(2)}, b_\ell^{(2)}\})$ 得 $\tilde{h}_\ell = c h_\ell$ 且在 `use_final_norm=True` 时恒等保持 $y$。在 ReLU 块 $\ell$ 内，极小化 $\sum_i(s_i^2\|(W_\ell^{(1)})_{i,:}\|_2^2 + s_i^{-2}\|(W_\ell^{(2)})_{:,i}\|_2^2)$ 逐神经元解耦，由均值不等式得唯一闭式解 $s_i^* = \sqrt{\|(W_\ell^{(2)})_{:,i}\|_2 / \|(W_\ell^{(1)})_{i,:}\|_2}$ 且恒等保持块输出。$\square$

### A.8 定理 3d 证明（Transformer 规范与双线性不变量）
增益吸收后设各词元满足 $\tilde{h}_t = Q_{\text{res}} h_t$（由 $\tilde{E} = E Q_{\text{res}}^\top, \tilde{P}_{\text{pos}} = P_{\text{pos}} Q_{\text{res}}^\top$ 初始化）。直接代入变换后的 $(W_Q, W_K, W_V, W_O)$ 得
$$
\widetilde{M}_{QK}^{(h)} = Q_{\text{res}} W_Q^{(\pi(h))\top} G_h^{-1} G_h W_K^{(\pi(h))} Q_{\text{res}}^\top = Q_{\text{res}} M_{QK}^{(\pi(h))} Q_{\text{res}}^\top, \qquad \widetilde{M}_{VO}^{(h)} = Q_{\text{res}} M_{VO}^{(\pi(h))} Q_{\text{res}}^\top.
$$
因此注意力打分 $(Q_{\text{res}} u_t)^\top \widetilde{M}_{QK}^{(h)} (Q_{\text{res}} u_s) = u_t^\top M_{QK}^{(\pi(h))} u_s$ 完全不变，多头求和 $\sum_h \alpha_{ts}^{(\pi(h))} Q_{\text{res}} M_{VO}^{(\pi(h))} u_s = Q_{\text{res}} \Delta h_t^{\text{attn}}$ 协变变换，FFN 块由定理 3c 协变变换，末层读出 $\widetilde{W}_{\text{head}}\operatorname{RMSNorm}_0(Q_{\text{res}} h_t^{(L)}) = y_t$ 不变。紧凑 SVD $M_{QK}^{(h)} = U \Sigma V^\top$ 给出 $\overline{W}_Q^{(h)\top}\overline{W}_K^{(h)} = M_{QK}^{(h)}$，奇异值 $\sqrt{\sigma_i(M_{QK}^{(h)})}$ 严格满足 $GL(d_h)\times O(d_{\text{model}})$ 不变性。$\square$

### A.9 定理 3e 证明（精确有限维舒尔引理 Haar-$O(d)$ 组合方差）
记 $X = \widehat{G}_A, Y = \widehat{G}_B \in \operatorname{Sym}_d(\mathbb{R})$（$\operatorname{Tr} X = \operatorname{Tr} Y = 1$），分解为标量与无迹对称部分 $X = \frac{1}{d}I_d + \tilde{X}, Y = \frac{1}{d}I_d + \tilde{Y}$（$\tilde{X}, \tilde{Y} \in \mathcal{V}_0 := \{M \in \operatorname{Sym}_d(\mathbb{R}) : \operatorname{Tr} M = 0\}$）。对 $Q \sim \operatorname{Haar}(O(d))$，有 $T_Q = \frac{1}{d} + \operatorname{Tr}(Q^\top \tilde{Y} Q \tilde{X})$。因 $Q \mapsto Q^\top(\cdot)Q$ 在实维数 $D_0 = \frac{d(d+1)}{2}-1 = \frac{(d-1)(d+2)}{2}$ 的 $\mathcal{V}_0$ 上**不可约**（对一切 $d \ge 2$ 成立）：（1）$\mathbb{E}_Q[Q^\top\tilde{Y}Q] = 0$，得精确均值 $\mu_{\text{Haar}} = \frac{1}{d}$；（2）线性算子 $L(\tilde{X}) := \mathbb{E}_Q[\langle Q^\top\tilde{Y}Q, \tilde{X}\rangle_F\, Q^\top\tilde{Y}Q]$ 与不可约实正交型 $O(d)$ 表示交换，由实数域舒尔引理 $L = c I_{\mathcal{V}_0}$。在 $\mathcal{V}_0$ 的标准正交基上取迹得 $c D_0 = \mathbb{E}_Q[\|Q^\top\tilde{Y}Q\|_F^2] = \|\tilde{Y}\|_F^2$，于是
$$
\sigma_{\text{Haar}}^2 = \langle L(\tilde{X}), \tilde{X}\rangle_F = \frac{\|\tilde{X}\|_F^2 \|\tilde{Y}\|_F^2}{D_0} = \frac{2\big(\operatorname{Tr}(X^2) - \frac{1}{d}\big)\big(\operatorname{Tr}(Y^2) - \frac{1}{d}\big)}{(d-1)(d+2)}. \qquad \square
$$

### A.10 命题 4 证明（输入旋转不变性天花板）
若 $\mathcal{D}(W_1 R, W_2, \dots, W_L) = \mathcal{D}(W_1, \dots, W_L)$ 对所有 $R \in O(d_{\text{in}})$ 成立，则对任意以精度 $1-\epsilon$ 求解非各向同性任务 $y(x)$ 的模型 $f_\theta$，取 $R \in O(d_{\text{in}})$ 将 $y$ 的信息子空间旋转至正交补空间，所得 $\tilde{f}(x) = f_\theta(Rx)$ 保持 $\mathcal{D}(\tilde{\theta}) = \mathcal{D}(\theta)$ 不变，而测试精度崩塌（例如平衡二分类跌至 $\approx 50\%$）。$\square$

---

## 7. 参考文献

*（全部 41 篇文献均在正文中实际引用，与英文版 `PAPER.md` 一一对应，零未验证引用。）*

1. Ainsworth, S. K., Hayase, J., & Srinivasa, S. (2023). *Git Re-Basin: Merging Models modulo Permutation Symmetries.* ICLR 2023. [arXiv:2209.04836](https://arxiv.org/abs/2209.04836)
2. Arizmendi, O., Fujie, K., Perales, D., & Ueda, Y. (2025). *$S$-transform in Finite Free Probability.* [arXiv:2408.09337](https://arxiv.org/abs/2408.09337)
3. Ashkboos, S., Croci, M. L., Nascimento, M. G. d., Hoefler, T., & Hensman, J. (2024). *SliceGPT: Compress Large Language Models by Deleting Rows and Columns.* ICLR 2024. [arXiv:2401.15024](https://arxiv.org/abs/2401.15024)
4. Baik, J., Ben Arous, G., & Péché, S. (2005). *Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices.* Annals of Probability, 33(5):1643–1697.
5. Chhaibi, R., Daouda, T., & Kahn, E. (2022). *Free Probability for Predicting the Performance of Feed-Forward Fully Connected Neural Networks.* NeurIPS 2022.
6. Chizat, L., & Bach, F. (2020). *Implicit Bias of Gradient Descent for Wide Two-Layer Neural Networks Trained with the Logistic Loss.* COLT 2020.
7. Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). *Power-law distributions in empirical data.* SIAM Review, 51(4):661–703.
8. Collins, B. (2005). *Product of random projections, Jacobi ensembles and universality problems arising from free probability.* Probab. Theory Relat. Fields, 133:315–344.
9. Collins, B., & Hayase, T. (2023). *Asymptotic Freeness of Layerwise Jacobians Caused by Invariance of Multilayer Perceptron: The Haar Orthogonal Case.* Commun. Math. Phys.
10. Elhage, N., et al. (2021). *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
11. Elhage, N., et al. (2022). *Toy Models of Superposition.* Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)
12. Entezari, R., Sedghi, H., Saukh, O., & Neyshabur, B. (2022). *The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks.* ICLR 2022. [arXiv:2110.06296](https://arxiv.org/abs/2110.06296)
13. Gavish, M., & Donoho, D. L. (2014). *The Optimal Hard Threshold for Singular Values is $4/\sqrt{3}$.* IEEE Trans. Inf. Theory, 60(8):5040–5053.
14. Hanin, B., & Nica, M. (2020). *Products of Many Large Random Matrices and Gradients in Deep Neural Networks.* Commun. Math. Phys., 376(1):287–322.
15. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network.* [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
16. Hu, Y., Goel, K., Killiakov, V., & Yang, Y. (2025). *Eigenspectrum Analysis of Neural Networks without Aspect Ratio Bias (FARMS).* [arXiv:2506.06280](https://arxiv.org/abs/2506.06280)
17. Jacot, A. (2023). *Bottleneck Structure in Learned Features: Low-Dimension vs Regularity Tradeoff.* NeurIPS 2023.
18. Johnstone, I. M. (2001). *On the distribution of the largest eigenvalue in principal components analysis.* Annals of Statistics, 29(2):295–327.
19. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). *Similarity of Neural Network Representations Revisited (CKA).* ICML 2019. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
20. Kunin, D., Sagastuy-Brena, J., Ganguli, S., Yamins, D. L. K., & Tanaka, H. (2021). *Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics.* ICLR 2021.
21. Li, X., Grandvalet, Y., Davoine, F., Cheng, J., Cui, Y., Zhang, H., Belongie, S., Li, Y.-H., & Hoyer, G. (2020). *RIFLE: Backpropagation in Depth for Deep Transfer Learning through Re-Initializing the Fully-connected LayEr.* ICML 2020. [arXiv:2002.11895](https://arxiv.org/abs/2002.11895)
22. Liu, Y., Liu, Z., & Gore, J. (2025). *Superposition Yields Robust Neural Scaling.* NeurIPS 2025. [arXiv:2505.10465](https://arxiv.org/abs/2505.10465)
23. Lu, H., Zhou, Y., Liu, S., Wang, Z., Mahoney, M. W., & Yang, Y. (2024). *AlphaPruning: Using Heavy-Tailed Self Regularization Theory for Improved Layer-wise Pruning of Large Language Models.* NeurIPS 2024.
24. Lyu, K., & Li, J. (2020). *Gradient Descent Maximizes the Margin of Homogeneous Neural Networks.* ICLR 2020.
25. Ma, S., Wang, H., Ma, L., et al. (2024). *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.* [arXiv:2402.17764](https://arxiv.org/abs/2402.17764)
26. Ma, Z. (2012). *Accuracy of the Tracy–Widom limits for the extreme eigenvalues in white Wishart matrices.* Bernoulli, 18(1):322–359.
27. Martin, C. H., & Hinrichs, C. (2025). *SETOL: A Semi-Empirical Theory of (Deep) Learning.* [arXiv:2507.17912](https://arxiv.org/abs/2507.17912)
28. Martin, C. H., & Mahoney, M. W. (2021). *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning.* JMLR, 22(165):1–73.
29. Neyshabur, B., Bhojanapalli, S., McAllester, D., & Srebro, N. (2017). *Exploring Generalization in Deep Learning.* NeurIPS 2017. [arXiv:1706.08947](https://arxiv.org/abs/1706.08947)
30. Neyshabur, B., Salakhutdinov, R., & Srebro, N. (2015). *Path-SGD: Path-Normalized Optimization in Deep Neural Networks.* NeurIPS 2015.
31. Papyan, V., Han, X. Y., & Donoho, D. L. (2020). *Prevalence of Neural Collapse during the terminal phase of deep learning training.* PNAS.
32. Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
33. Raghu, M., Gilmer, J., Yosinski, J., & Sohl-Dickstein, J. (2017). *SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability.* NeurIPS 2017.
34. Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality.* EUSIPCO 2007, pp. 606–610.
35. Saxe, A. M., Bansal, Y., Dapello, J., Advani, M., Kolchinsky, A., Tracey, B. D., & Cox, D. D. (2019). *On the Information Bottleneck Theory of Deep Learning.* J. Stat. Mech., 2019(12):124020.
36. Stock, P., Graham, B., Gribonval, R., & Jégou, H. (2019). *Equi-normalization of Neural Networks.* ICLR 2019. [arXiv:1810.02581](https://arxiv.org/abs/1810.02581)
37. Wachter, K. W. (1980). *The limiting empirical measure of multiple discriminant ratios.* Annals of Statistics, 8(5):937–957.
38. Welch, L. R. (1974). *Lower bounds on the maximum cross-correlation of signals.* IEEE Trans. Inf. Theory, 20(3):397–399.
39. Xiao, C., Cai, J., Zhao, W., et al. (2025). *Densing Law of LLMs.* Nature Machine Intelligence. [arXiv:2412.04315](https://arxiv.org/abs/2412.04315)
40. Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). *How transferable are features in deep neural networks?* NeurIPS 2014. [arXiv:1411.1792](https://arxiv.org/abs/1411.1792)
41. Zhou, H., Vani, A., Larochelle, H., & Courville, A. (2022). *Fortuitous Forgetting in Connectionist Networks.* ICLR 2022. [arXiv:2202.00155](https://arxiv.org/abs/2202.00155)
