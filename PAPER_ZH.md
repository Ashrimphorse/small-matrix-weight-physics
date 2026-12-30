# 统一概念权重物理学：规范商概念动力学、对称中心匹配的 1-bit 种子、残差草稿本代数与概念级权重空间编程

> **软件包与发行版本：** `small-matrix-weight-physics`（**`small_matrix_rmt v1.0.0`**，MIT 协议；零重复薄垫片 `concept_extraction` 与 `concept_instantiation`；默认安全 `weights_only=True` CLI）
> **配套文档：** [英文专著 (`PAPER.md`)](PAPER.md) · [仓库主页 (`README.md`)](README.md) · [统一 45 项证伪与溯源总账 (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [不可变历史归档 (`archive/README.md`)](archive/README.md)
> **领域范围：** 100% 领域中立的数学深度学习物理学、代数群表示论、信息论与抽象潜变量动力学系统。

> [!NOTE]
> **署名与范围声明（Attribution / Scope）：** 本项目的核心猜想与结构设计由人类作者提出；数学证明、实验代码与审计日志在 AI 辅助下生成，并全部公开以供独立复现。作者无法独立逐行解释每一条证明步骤，欢迎读者通过本仓库提供的脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行检验。本仓库是对一次“AI 辅助：猜想 → 证明 → 实验 → 对抗审计”研究流程的公开记录，不代表经过传统同行评议的正确性背书。
>
> **认识论完整性承诺：** 全部 **41** 项历史判据（Part 1–3）的原始裁决均**逐字原样保留**，零事后阈值篡改、零符号翻转的 AUROC、零随机种子挑选；所有新增 `v1.0.0` 验证套件（`U1`–`U4`）的评估门控均在最终 $N = 10$ GPU 执行前写入代码（非外部时间戳登记），并依据严格双侧非参数检验（$p_2 < 0.05$）及 Holm–Bonferroni 多重检验校正进行评估。

---

## 摘要

小矩阵神经网络权重（$d = \min(m, n) \in [8, 128]$，算法上可扩展至 $d = 1024$）将高密度组合概念存储于低维子空间、多面体激活锥、双线性注意力/LoRA 回路及多深度非线性流形之中，彻底打破了经典宽矩阵随机矩阵理论（RMT）的前提假设。以重尾自正则化（**HTSR** [76]）和 **SETOL** [75] 为代表的单层经验谱诊断指标，在小矩阵区间因有限样本（finite-$N$）幂律估计偏差 [21, 55, 73]、叠加态谱平坦化效应 [33, 66, 108]、对函数重缩放对称性的敏感性 [61, 81, 101] 以及对跨层置换/正交旋转破坏的完全盲区 [7, 34] 而系统性失效。

本专著将此前三条各自独立的研究脉络——**Part 1**（*状态空间、规范商、LoRA、动力学与可扩展性*，`small_matrix_rmt v0.2.0`）、**Part 2**（*事后无数据概念提取、可辨识性、多深度定位与 Welch 组合*，`concept_extraction v0.1.0`）与 **Part 3**（*前向实例化窗口、1-bit 尺度商种子、多代收缩与双向可逆性*，`concept_instantiation v0.1.0`）——统一为一套单一闭环的数学理论（**概念动力学与权重空间代数**，$\Theta/\mathcal{G}_{\text{arch}} \leftrightarrow \mathcal{I} \leftrightarrow \mathcal{E} \leftrightarrow \oplus_{\text{ETF}}$）与工程范式（**概念级权重空间编程**，`small_matrix_rmt v1.0.0`）。这一统一建立在四大支柱之上：

1. **全部 41 项历史判据的三层认识论分层：** 我们既不隐瞒证伪也不粉饰部分成立的结果，而是逐字原样保留全部 **41** 项历史判据裁决（`6 CORROBORATED`、`1 OUTCOME_A`、`18 PARTIAL`、`16 REFUTED`；`17/17` 份归档旧版 JSON 在 [`archive/README.md`](archive/README.md) 中通过 SHA-256 核验，另有 `12` 份原位 Part 1 JSON），并将其清晰分层为**第一层（Tier 1 — 严格结论）**、**第二层（Tier 2 — 实证规律与物理/不可能性边界律）**与**第三层（Tier 3 — 已淘汰/已替代的历史归档）**。
2. **三项全新统一理论定理与一项方差缩减推论（完整自包含证明见附录 A.1–A.4）：**
   - **定理 U1（0-bit 胚胎态极小极大几何与对称中心匹配律）：** 证明范数匹配的第一层核心同时达成极小极大方向 ReLU 能量 $E_+(v; A) \equiv \frac{1}{2r}$ 与最优条件数（$\kappa_2 = 1.000, \mu_{\text{dead}} = 0$）**当且仅当** $A$ 为满足精确对极射线能量平衡的紧框架——对极等角紧框架（`ETF`）为其典型构造性实现——并证明将 1-bit 商映射 $q_{\mathcal{H}_0}$ 的零面 $\mathcal{H}_0$ 匹配至观测噪声对称性 $G_{\text{noise}}$ 的群论不变性与超额风险界（$\mathbb{R}_{>0}$ 对应 `sign_zero`，逐样本 $\mathbb{R}_{>0} \times$ 全局常数平移对应 `median_sign`，全局严格单调重参数化对应 `pairwise_rank`，$SO(2) \times \mathbb{R}_{>0}^2$ 对应 `angular_sector_1bit` 手性，周期 $2\pi\mathbb{Z}$ 环绕 / $\mathbb{Z}_p$ 相位对应 `cyclic_parity_1bit`，以及径向轨道坍塌）。
   - **定理 U2（容量拥挤可逆性的充分条件界——区分经典 $\ell_1$ 基追踪与稠密/ReLU 不可逆性）：** 建立将过载叠加态（$d < K$）划分为如下两类的充分条件：(a) 经典 $\ell_1$ 基追踪下的*可逆稀疏线性叠加态*（$\mu(W) < \frac{1}{2s-1}$ 或 RIP $\delta_{2s} < \sqrt{2}-1$，区别于经验训练的 ReLU SAE，且将 $O(\sqrt{d}) < s \le d$ 线性区间留作未分类），以及 (b) *可证不可逆的稠密同时碰撞（$s > d$，相对 MMSE 下界 $\ge 1 - d/s$）与带符号瓶颈 ReLU 截断（$b \le 0$ 或 $s > d/2$）*——后者对**任意**提升宽度 $D_{\text{lift}} \in [K, \infty)$ 的**每一个**可测解码器或 SAE 均产生物理级信息湮灭。
   - **定理 U3（`ETF 轮廓核心 ⊕ 坐标对齐分层残差草稿本`）：** 证明精确的对极线性坐标解码恒等式 $D_{\text{ETF}}\operatorname{ReLU}(W_{\text{core}}^{\text{ETF}} x) \equiv \widehat{U}_0 x$、零损失单教师分解（`OutlineScratchpadModel` 全主干 $O(r_1)$ 不变性）、无数据多模型正交干扰静默与第一层回声剥离——突破 Part 2 `P5b` 的高秩 8 护城河 Depth-2 壁垒——同时证明对齐坐标/残差通路（`s_aligned`, `h_res`）的精确 $O(r_1)$ 不变性、未对齐旋转下的严格正 $L^2(\gamma)$ 坍塌误差，以及锐利的正交 Procrustes 漂移界 $\le \sqrt{r_1}\,\delta_{\text{sub}}$。
   - **推论 U3.1（独立草图 Output-PCA Hutch++ Stiefel VJP）：** 保证每个投影二次迹型（而非非线性比值 `F_NL`/`D_WH`）的精确条件无偏性、总体高斯 Poincaré 下界 $\mathcal{D}_{\text{WH}}^{\text{pop}}(U_{\text{H++}} f_\theta) \ge 1$ 的确定性保持（除非对 $Z_{\text{eval}}$ 白化，否则存在 $O(M^{-1/2})$ 有限探针协方差抖动），并彻底消除前 $k_{\text{top}}$ 个输出特征模态的方差贡献（精确残差方差为 $\frac{2 d_\perp (d_\perp - k_{\text{res}})}{k_{\text{res}}(d_\perp - 1)(d_\perp + 2)}\|\widetilde{A}_\perp\|_F^2$）。
3. **四套全新统一 GPU 套件（`U1`–`U4`，$N = 10$ 独立种子/单元，严格双侧 $p_2$ + Holm–Bonferroni，RTX 4080，`3,431.96 s`）：**
   全部四套套件均在最终 $N = 10$ 执行前将评估门控写入代码（非外部时间戳登记；`0` `NaN`/`Inf`、`0` AUROC 符号翻转，SHA-256 摘要存盘于 `results/v3_unified/`），取得 **`2 CORROBORATED, 1 PARTIAL, 1 REFUTED`**（**`U2` 与 `U3` `CORROBORATED`**；**`U1` `PARTIAL`**；**`U4` `REFUTED`**，使透明公开的 45 项总账扩展至 **`8 CORROBORATED, 1 OUTCOME_A, 19 PARTIAL, 17 REFUTED`** —— `8` 项 Tier 1、`34` 项 Tier 2、`3` 项 Tier 3）。具体而言：**`U1`** 通过全部 `5/5` 对称中心匹配对角子检查（`ov_U0 = 0.952–0.996`、`nuisLeak = 0.009–0.033`、$p_2 \le 0.00391$），含 4D 匹配的 `PhaseRot_SO2` 连续对照（MLP `0.1159/0.1026`，ResMLP `0.0931/0.1674`）及 `NoisyFace_10pct`（`sign_zero 0.9642/0.0365`），在 `PerSampleShift`（`median_sign 0.4514`）上确认全局平移边界，并揭示无偏置（`bias=False`）齐次 ReLU MLP 的洁净径向分离上限为 `0.7976`（对比 `Pre-RMSNorm ResMLP` 的 `0.9269`）；**`U2`**（`17/17` Holm $p_{\text{holm}} = 0.0332 < 0.05$）在洁净（`0.7127`）与活跃干扰（`0.7041`）双单元突破 Part 2 `P5b` 的 8 护城河 `DiamondMoat-D2` 壁垒并击败包括同口径 `M = 1`（`0.6722/0.6120`）在内的全部 6 个对照，同时验证了真实的 `G = 6` 多代重提取 + Procrustes 对齐（残差漂移 `0.1733` 对比 `1.4367`，第 0 代 `FR_res 0.7599` 对比 `0.4766`，$p_{\text{holm}} = 0.0332$）；**`U3`** 闭环 Part 1 `V8`（`Output-PCA K=32` `F_NL 0.70%–2.41%`，较预算匹配 `Haar-32` 取得 `1.87×–7.04×` 纯方法增益，`d = 1024` 耗时 `73.71 ms`，`6/6` CI 下界 $\ge 1.0$，并记录 `M_pop = 8192` 采样下界审计）与 Part 3 披露 #1–#2（`ETF = 0.9596`，非构造 4 点 $\rho_{\text{4pt}} = +0.9036$ 并列 $\rho_{\text{6pt}} = +0.9534$，匹配 `d_aux = 4` Leap-4 `0.8525`，Holm `13/14 < 0.05`）；而 **`U4`** 在源类专用 PCA Fashion-MNIST [110]（`ConceptProgram_Localized 0.8427` 击败 `MSE 0.7992/0.8025` 与 `Scratch 0.8234` 并实现 `100%` 对照拒绝，却与非退化错阈值 1-bit 对手 `0.8459/0.8467` 打平）和 Tiny-Shakespeare LoRA [48] `r = 16`（`GL(16) ≤ 3.77e-14`、`|Z_base|`/`C_LoRA` `AUROC = 1.0000`，但不交调优 `TaskArith λ* = 0.50` [`35.66`] 与 `NaiveAvg` [`35.67`] 重合并与 `TSV_ETF_Polar` [`34.92`, $p_2 = 0.375$] 打平）上确立了两条诚实的 Tier-2 真实数据证伪边界。
4. **Part 4 形式化路线图（猜想 U4）：** 刻画迭代概念派生树（$A + B \to C \to D/E$）在三大宏观相区（相干涌现 $\to$ 受阻派生 $\to$ 普适性/强混沌）间的集体涌现可逆性边界，并提出三条可证伪的反过度嵌套稳定化准则。

---

## 1. 引言、统一架构与三层认识论宪章

### 1.1 从碎片化诊断迈向闭环概念权重物理学

现代经验缩放律表明，单参数承载的表征容量正在快速提升（**Densing Law** [109]；**BitNet b1.58** [72]）。然而，主流的无数据权重诊断范式——基于单层经验谱分布（ESD）幂律指数 $\hat{\alpha}$ 推断模型状态（**HTSR** [76]、**SETOL** [75]、**FARMS** [49]、**AlphaPruning** [69]）——诞生于宽矩阵渐近区间（$d \gg 100$），默认特征近乎正交且谱尾部拥有 $n_{\text{tail}} \gtrsim 50$ 个特征值。一旦进入**小矩阵区间**（$d \in [8, 64]$），四重结构性障碍便同时显现：

1. **有限样本统计坍塌：** 幂律极大似然估计遭受 $O(n_{\text{tail}}^{-1})$ 偏差与巨大标准误 [21]，Tracy–Widom 体边缘在谱上展宽达 $O(d^{-2/3})$ [55, 73]，分布式特征则潜藏于 Baik–Ben Arous–Péché（BBP）尖峰阈值之下 [12, 40]。
2. **叠加态谱平坦化：** 通过多义叠加（superposition）[33, 44, 66] 将 $K > d$ 个特征压缩进 $d \times d$ 权重矩阵时，特征框架会趋近 Welch 下界等角紧框架 [108]，从而将单层奇异谱压平至（甚至低于）Marchenko–Pastur 体分布 [106]。
3. **对称性脆弱与跨层盲区：** 单层奇异值 $\sigma_i(W_\ell)$ 会被保持网络函数不变的神经元重缩放 $D_\ell \in \mathbb{R}_{>0}^{d_\ell}$ [61, 81, 101] 及注意力头内 $GL(d_h)$ 变换 [32] 任意扭曲，却对跨层置换打乱 $\Pi_\ell$ 和摧毁非线性的正交旋转 $Q_\ell \in O(d_\ell)$ 完全失明 [7, 34]。
4. **缺乏闭环动力学：** 单纯的静态诊断无法解释训练过程*何时*真正将潜概念实例化进权重空间（区别于 Lazy-NTK 锁定 [20, 54]、梯度饥饿捷径 [45, 86, 96] 或顿悟延迟 [42, 67, 71, 79, 90, 104, 119]），无法回答如何在零真实数据、零共享锚点下事后提取共享概念，无法在不触发容量坍塌的前提下编译多概念，也无法判定迭代“提取—实例化”闭环何时收敛收缩、何时发散坍塌。

**`v1.0.0`** 在规范商权重流形 $\Theta / \mathcal{G}_{\text{arch}}$ 上以一套单一闭环的代数与动力学微积分同时弥合了上述四大缺口：

```text
                       [Noise Symmetry G_noise]
                                  |
                  (Thm U1: Symmetry-Center Matching)
                                  v
  +------------------+    I (Forward Instantiation)    +---------------------------+
  | Concept Space C0 | ------------------------------> | Gauge-Quotiented Weights  |
  | Subspace Gr(r,d) |  W_eff, 0-bit ETF center,       |   [theta] in Theta / G    |
  | Depth k* in N    |  matched 1-bit seeds q_{H0}     |  (MLP, ResMLP, Trf, LoRA) |
  +------------------+                                 +---------------------------+
          ^                                                         |
          |                                           Diagnose (M1-M4, D_WH, S_struct,
    Verify Closure                                    GL(r) Z_base, Probe-CKA, VJP-H++)
    Delta_rev =                                                     |
   (d_sub, d_cone,                                                  v
     d_func)                                           +---------------------------+
          |                                            |  Reverse Extraction E     |
          |                                            |  GrassmannCore-ProjMean   |
  +--------------------------------------+             |  Zero-Diag Gram (Thm E2e) |
  | Compilation & Scratchpad Algebra     | <---------- |  PR-CondRepCore (k*)      |
  | DirectSum_2r | ETF-Comp (Welch)      |             |  Concept-Space Residual   |
  | ETF Outline (+) Aligned Scratchpad   |             |    MAXVAR CCA (Thm U3)    |
  | LoRA TSV-Polar Multi-Adapter Fusion  |             +---------------------------+
  +--------------------------------------+
```

![图 1：闭环概念权重微积分、5 类架构规范不变性与配方匹配下的 D_WH 记忆器分离](figures/fig1_unified_closed_loop_and_gauge.png)

### 1.2 与现有文献的定位对比（120 篇已核验参考文献）

本统一框架与七大既有研究前沿直接衔接，并具有清晰的边界区分：

- **随机矩阵理论、自由概率与可扩展迹估计：** 将渐近自由乘积雅可比分析 [9, 18, 22, 23, 43, 106] 推广至精确的有限 $d$ 小矩阵零分布（$S_d$-QAP、Schur 引理 Haar-$O(d)$ 复合、Voiculescu 自由投影体边缘 $\lambda_\pm^{\text{free}}$ 及有限 $(m,n,r)$ LoRA Wishart 乘积均值比零分布），并借助勾股型 **Hutch++** [50, 77] 与独立草图 Output-PCA Stiefel VJP 扩展至 $d = 1024$。
- **神经对称性商、RMSNorm 与 LoRA：** 锚定图拉普拉斯平衡化（定理 3a）统一了路径范数极小化 [80, 81] 与**等范数化（Equi-normalization）** [101]，并引入精确协变偏置缩放与零行活跃偏置折叠；Pre-RMSNorm [118] / Pre-LN 正交残差流规范与 **SliceGPT** 计算不变性 [11] 对接，并通过定理 3f 扩展至 **LoRA** 适配器 [48] 的精确 $GL(r)$ 商空间，覆盖真实视觉（**Fashion-MNIST** [110]、**CIFAR-10** [60]、**ViT** [30]）与字符级语言模型。
- **模型融合、不变核心与参数分解：** 向量/掩码融合方法（**Task Arithmetic** [52]、**TIES** [112]、**DARE** [117]、**TALL-masks** [107]）及谱融合方法（**TSV-M** [39]、**KnOTS** [102]、**Iso-C/Iso-CTS** [74]、**Core Space** [82]、**Subspace-Boosting** [100]、**SVC** [64]、**ESM** [65]、**GS3R** [97]）均默认存在共享预训练锚点 $\theta_{\text{pre}}$ 并以多任务保持为目标，而非独立初始化下的正交干扰湮灭。基于对称性对齐的融合（**Git Re-Basin** [7]、**OTFusion** [99]）缺乏连续的概念内 $O(r)$ 不变性。近期独立初始化与参数分解工作——**`unisub`** [56]、**`ACE`** [95]（需要在同任务模型上采集真实激活数据与因果消融）、**`SPD`** [15]、**双线性 MLP（Bilinear MLPs）** [85]、**权重稀疏 Transformer** [38] 以及 **`SWD`** [113]——通常依赖真实数据、定制架构或仅覆盖单向提取（$\mathcal{E}$ 侧）。本框架在标准稠密网络上实现事后**零真实数据**操作，并真正闭合双向环路 $\mathcal{I} \leftrightarrow \mathcal{E}$（区别于范畴论梯度透镜 [25]）。
- **可辨识性、表征相似性与层重置：** 经典多任务可辨识性 [6, 35, 51, 57, 62, 68, 92, 105] 工作于激活空间，而 **CKA** [59]、**SVCCA** [91] 与统计相似性检验 [27] 需在真实数据集上比较激活；我们在*模 $\mathcal{G}_{\text{arch}}$ 的权重空间*及其 Grassmann 流形 [4, 14] 上直接证明可辨识性，并引入无数据 `Probe-CKA` 与 `PR-CondRepCore`。在“浅层通用/深层专有”迁移律 [116] 与深层重置（**RIFLE** [63]、**Fortuitous Forgetting** [120]）基础上，我们跨越精确深度阶梯 $D = 1, 2, 3$ [2, 16, 115] 分离零标签相关的算法概念（$\mathbb{P}_{\text{Bayes}} \le 0.55$）。
- **惰性/富特征跃迁、课程、1-bit 感知与瓶颈：** 串联 Lazy-NTK 缩放 [20, 54, 114]、简洁性偏置与热启动惩罚 [10, 45, 86, 96]、Leap/阶梯壁垒 [1, 2, 115]、顿悟动力学 [42, 67, 71, 79, 90, 104, 119]、课程学习与概念瓶颈 [3, 13, 58, 83, 111]、暗知识蒸馏 [46]、瓶颈正则性 [53, 93, 94]，以及 **1-bit 压缩感知** [87, 88, 89] 与鲁棒重尾回归 [47, 103]——我们针对一般观测噪声群建立了普适的**对称中心匹配律**（定理 U1）。
- **叠加态、框架理论与神经坍塌：** 通过定理 U2 的稀疏 $\ell_1$ 基追踪与稠密/ReLU 不可逆性充分条件界，将 Welch/Grassmann 紧融合框架 [17, 24, 26, 31, 108] 与**神经坍塌（Neural Collapse）** ETF 迁移理论 [37, 84] 衔接到叠加态计算复杂性界 [5, 33, 44, 66]。
- **多代迭代与模型坍塌：** 严格区分本框架的*权重空间*锚定收缩 vs. 新学生自繁衍扩散与*数据空间*自噬坍塌（**MAD** [8]、*Nature* 模型坍塌 [98]、尾部/回归界 [28, 29, 41]）及*希尔伯特空间*自蒸馏（**BANs** [36, 78]）。

### 1.3 三层认识论宪章（零粉饰、零事后修改）

本专著中的每一条主张均被划归至以下三个严格互斥的认识论层级之一：

| 层级 | 定位 | 严格认定标准 | 在 `v1.0.0` 中的处理方式 |
| :-: | :--- | :--- | :--- |
| **Tier 1** | **严格结论（Strict Conclusions）** | 已证数学定理（完整证明见附录 A）+ 通过全部主 `CORROBORATE` 门控且零 `KILL` 触发的评估门控判据（或由 `U1`–`U4` 在严格双侧 $p_2 < 0.05$ 下新闭环的判据）。 | 构成前沿理论法则与 `small_matrix_rmt v1.0.0` 生产级算子。 |
| **Tier 2** | **实证规律与物理/不可能性边界律（Empirical Regularities & Boundary Laws）** | 建立可复现实验区间或锐利负面/适用边界的历史 `PARTIAL`、`OUTCOME_A` 或具实质科学价值的 `REFUTED` 判据（例如径向轨道不可能性、稠密 ReLU $b=-1$ / $\rho > 2$ 壁垒、软注意力 `HeadQK`、近线性 `F_NL < 0.4044`、`FR` vs. `FT Keep All`、方阵 MP 曲率、未配对 $\mathbb{Z}_{17}$ DFT 多重性、`WD_Only` $\mathbb{Z}_{23}$ 占优）。 | 与 Tier 1 并列显著报告，作为明确的适用范围与不可能性边界——绝不掩盖。 |
| **Tier 3** | **已淘汰旧版与不可变归档（Pruned Legacy & Archive `archive/`）** | 已被替代的 Stage-2 判据（`P1_S2_P1`, `P1_S2_P4`, `P1_S2_P5a`）、退役的 `_compat`/`_ce_compat` 垫片、硬阈值旧版评分、已修复的历史缺陷及全部逐字前代论文/审计总账/JSON。 | 以只读逐比特形态封存于 [`archive/`](archive/README.md)，附 `17/17` 已核验 SHA-256 摘要及 `12` 份原位 Part 1 JSON 指针。 |

---

## 2. 统一数学理论

我们将 Part 1–3 的基础定律整合为紧凑的统一记号——**状态空间与规范商（定律 1–4）**、**逆向提取与组合（定理 E1–E4）**以及**前向实例化与可逆性（定理 I1–I4）**——随后正式陈述**三项全新统一理论定理（`U1`–`U3`）**与**推论 U3.1**。`U1`–`U3` 及 `U3.1` 的完整自包含证明见**附录 A.1–A.4**；所有基础定律的统一推导见**附录 A.5–A.18**。

### 2.1 状态空间、函数规范商与可扩展诊断（Part 1 整合）

对于 $W \in \mathbb{R}^{m \times n}$（记 $d = \min(m, n)$、$N = \max(m, n)$、奇异值 $\sigma_1 \ge \dots \ge \sigma_d \ge 0$、Gram 特征值 $\lambda_i = \sigma_i^2 / N$），定义参与比（Participation Ratio）与归一化谱离散度：
$$
\operatorname{PR}(W) := \frac{\left(\sum_{i=1}^d \lambda_i\right)^2}{\sum_{i=1}^d \lambda_i^2} \in [1, d], \qquad \kappa_2(W) := \frac{d}{\operatorname{PR}(W)} = \frac{d\operatorname{Tr}((W^\top W)^2)}{(\operatorname{Tr}(W^\top W))^2} = 1 + \operatorname{CV}^2(\lambda) \in [1, d].
$$

- **定理 1a–1b（叠加态—HTSR 谱平坦化 — 附录 A.5）：**
  *(1a)* 对任意实 `ETF` $V = [v_1, \dots, v_K] \in \mathbb{R}^{d \times K}$（$d \le K \le d(d+1)/2$，$(v_i^\top v_j)^2 = \frac{K-d}{d(K-1)}$）及 $a_k \ge 0$，$M = \sum_{k=1}^K a_k v_k v_k^\top$ 的特征值 $\eta$ 满足精确恒等式 $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$，该值在 $d/K \to 0$ 时趋零**当且仅当** $\operatorname{CV}^2(a) = o(K/d)$（对 $a_k = k^{-2}$ 等陡峭幂律失效，此时 $\operatorname{CV}^2(a) = \Theta(K)$）。
  *(1b)* 对渐近自由紧框架 $U, V \in \mathbb{R}^{d \times K}$（$d/K \to \tau \in (0, 1)$），$W = VU^\top$ 服从 Wachter 律 [22, 106] $\kappa_2^{\text{Wachter}}(\tau) = 2 - \tau < 2 = \kappa_2^{\text{MP}}$，其低于 MP 的凹谷在 $K/d \to 1^+$ 时显著拉大，而在 $K/d \to \infty$ 时回归至 $2$。
- **命题 2a–2b（1-bit 决策边界折叠与暗知识 DPI — 附录 A.6）：**
  在 $z \sim \gamma = \mathcal{N}(0, I_{d_{\text{in}}})$ 上令 $g_1 = \mathbb{E}_\gamma[\nabla_z f_\theta]$，定义 $\mathcal{F}_{\text{NL}} := 1 - \|g_1\|_F^2 / \operatorname{Tr}(\operatorname{Cov}_\gamma f_\theta)$、$\Sigma_J := \mathbb{E}_\gamma[(\nabla_z f_\theta - g_1)^\top(\nabla_z f_\theta - g_1)]$ 与 $r_{\text{bend}} := \operatorname{erank}(\Sigma_J)$ [93]。线性可分 1-bit 目标（$\deg_\pm = 1$）在 $L_2$ 隐式偏置 [19, 53, 70] 下趋向秩-1 解（$\mathcal{F}_{\text{NL}} = 0, r_{\text{bend}} = 1$）；而支撑于 $m_{\text{eff}}$ 维 $U$ 上的 $\deg_\pm \ge 2$ 平衡目标迫使 $\operatorname{rank}(\Sigma_J) \ge m_{\text{eff}}$ 并在 $L^2(\gamma)$ 收敛下推高 $\mathcal{F}_{\text{NL}} \to 1$。由马尔可夫链 $F^* \to \mathcal{D}_N \to T_{\text{1bit}}$ 上的数据处理不等式（DPI），同数据 1-bit 教师蒸馏相比公平调优的从头训练不产生任何新的贝叶斯信息 [46]。
- **定理 3a–3f（跨 5 类架构匹配的精确函数对称商 — 附录 A.7–A.9）：**
  *(3a — 齐次 ReLU/LeakyReLU)* 零行活跃偏置折叠结合锚定图拉普拉斯平衡化 $\mathcal{B}(\theta) = \arg\min_{u_0=u_L=0} \sum_\ell \|D_\ell W_\ell D_{\ell-1}^{-1}\|_F^2$ [81, 101] 将 $\mathcal{G}_{\text{full}} = (\prod S_{d_\ell}) \ltimes (\prod \mathbb{R}_{>0}^{d_\ell}) \times \mathbb{R}_{>0}^L$ 商去为附带协变偏置 $\widehat{b}_\ell$ 的离散置换群。
  *(3b — 光滑 GELU/SiLU/Tanh)* 函数对称子群收缩为 $\mathcal{G}_{\text{perm}} = \prod S_{d_\ell}$（奇函数 `tanh` 另含 $\mathbb{Z}_2^{d_\ell}$）；$\mathcal{M}_4$ 直接评估原始权重。
  *(3c — Pre-RMSNorm / Pre-LN ResMLP)* 增益吸收后剩余全局 $O(d)$（Pre-RMSNorm [118]）或 $\operatorname{Stab}_{O(d)}(\mathbf{1}) \cong O(d-1)$（Pre-LN [11]），附协变残差偏置 $b_\ell^{(2)}$、全局标量 $c > 0$（`use_final_norm=True, \varepsilon=0`）与单步闭式块内平衡化。
  *(3d — 多头 Transformer)* $\mathcal{G}_{\text{Trans}} = \mathcal{G}_{\text{res}} \ltimes \prod_\ell[(S_H \ltimes (GL(d_h)^2)^H) \times \mathcal{G}_{\text{FFN},\ell}]$，逐头通过双线性回路 $M_{QK}^{(\ell,h)} = W_Q^\top W_K$ 与 $M_{VO}^{(\ell,h)} = W_O W_V$ 商化 [32]。
  *(3e — 精确有限 $d$ Schur 引理 Haar-$O(d)$ 零分布)* 对 $\widehat{G}_A = AA^\top/\|A\|_F^2, \widehat{G}_B = B^\top B/\|B\|_F^2$，$T_{\text{comp}}(B, A) = \operatorname{Tr}(\widehat{G}_B\widehat{G}_A)$ 在 $Q \sim \operatorname{Haar}(O(d))$ 下对所有 $d \ge 2$ 拥有精确均值 $\frac{1}{d}$ 与精确方差 $\frac{2(\operatorname{Tr}\widehat{G}_A^2 - 1/d)(\operatorname{Tr}\widehat{G}_B^2 - 1/d)}{(d-1)(d+2)}$。
  *(3f — 精确 LoRA $GL(r)$ 商空间 [48])* 对 $\Delta W = s B A$ 执行瘦 QR-SVD（复杂度 $O((m+n)r^2 + r^3)$）得到规范最小 Frobenius 因子 $\overline{B} = Q_B U_r \Sigma_r^{1/2}, \overline{A} = \Sigma_r^{1/2} V_r^\top Q_A^\top$、精确有限 $(m,n,r)$ Wishart 乘积均值比零分布 $\kappa_2^{\text{LoRA-null}} = \frac{r(mn + (m+n)(r+1) + r + 3)}{mnr + 2(m+n+r+1)}$、Schur 引理基权重对齐量 $Z_{\text{base}}$、范数比 $\eta_F = \|\Delta W\|_F/\|W_0\|_F$ 及免匹配子空间重叠度 $C_{\text{LoRA}}^{\text{sub}}$。
- **命题 4 与定理 4b（输入旋转零分布与 Wiener–Hermite Dirichlet 粗糙度 — 附录 A.10）：**
  对任意弱可微函数 $f_\theta \in H^1(\gamma)$，高斯 Poincaré 不等式强制成立总体下界
  $$
  \mathcal{D}_{\text{WH}}(f_\theta) := \frac{\mathbb{E}_\gamma[\|\nabla_z f_\theta(z)\|_F^2]}{\operatorname{Tr}(\operatorname{Cov}_\gamma(f_\theta))} = 1 + \frac{\sum_{k \ge 2} (k - 1)\,\mathcal{E}_k(f_\theta)}{\sum_{k \ge 1} \mathcal{E}_k(f_\theta)} \;\ge\; 1,
  $$
  等号成立当且仅当 $f_\theta$ 为仿射函数。在匹配优化配方下，$\mathcal{D}_{\text{WH}}$ 作为普适的无数据函数非线性/决策边界粗糙度度量，在 MLP、ResMLP、ViT 与因果 Transformer 上有效分离光滑泛化器与高阶记忆器。
- **护栏 G10 不变性分区：** 严格区分精确确定性不变量（`< 1e-12`：$\mathcal{M}_1\text{--}\mathcal{M}_3$、$\mathcal{D}_{\text{WH}}$、`attn_qk/vo_E_min` [在 $c=1$ 处]、$C_{\text{LoRA}}$、`Probe-CKA`）与有限 `n_rot` 蒙特卡洛 Haar-$O(d_{\text{hid}})$ 估计量（`p_rot`、`Z_rot_joint`、`S_struct_res/trf`）。

### 2.2 逆向提取、精确可辨识性、深度定位与 Welch 组合（Part 2 整合）

- **定理 E1a–E1c（`GrassmannCore` 与 Voiculescu 自由概率体边缘 — 附录 A.11）：**
  从单位 Frobenius 范数规范化第一层权重 $\widehat{W}_1^{(m)} = A_m U_0 + E_m$（$m = 1 \dots M$，$\gamma = \|E_m\|_{\text{op}}/\|A_m\|_{\text{op}}$）出发，**`GrassmannCore-ProjMean`** 对活跃秩-$r_m$ 投影算子求平均 $\bar{P} = \frac{1}{M}\sum_m P_m$，对任意各向异性 $A_m$ 具备精确 $O(d) \times O(r)$ 不变性（而 `SpecGram` 要求各向同性 $A_m$ 且在 $\gamma^2 \ge M$ 时坍塌，公平 `SVD(NaiveAvg)-Proj` 在 $\gamma > \sqrt{M}$ 时坍塌）。记 $D = d_{\text{in}} - r$、$\alpha = r_{\text{nuis}}/D$，自由独立的 Bernoulli($\alpha$) 干扰投影算子具有精确极限谱支撑边缘
  $$
  \lambda_\pm^{\text{free}}(M, \alpha) = \frac{1 + (M - 2)\alpha \pm 2\sqrt{(M - 1)\alpha(1 - \alpha)}}{M}, \qquad \Delta_{\text{gap}}(M, \alpha) = \frac{\big(\sqrt{(M-1)(1-\alpha)} - \sqrt{\alpha}\big)^2}{M} > 0 \iff \alpha < 1 - \frac{1}{M}.
  $$
  有限 $D$ 尾部通过 `DeflatedNull` 逐维校准，得到 Davis–Kahan 误差界 $\|\sin\Theta(\widehat{\mathcal{S}}_0, \mathcal{S}_0)\|_{\text{op}} \le \epsilon / (\Delta_{\text{emp}} - 2\epsilon)$，**对干扰幅值 $\gamma$ 实现 100% 不变**。
- **定理 E2a–E2e（权重空间可辨识性、不可能性与零对角 Gram — 附录 A.12–A.13）：**
  *(E2a)* $\bigcap_m \mathcal{S}_m = \mathcal{S}_0$ 当且仅当满足全概念支撑（$\mathcal{S}_m \supseteq \mathcal{S}_0$）、秩上限（$r < d_{\text{in}}, r_{\text{nuis}} < D$）、零公共干扰（$\bigcap \mathcal{N}_m = \{0\}$）及 $M \ge M_{\text{crit}} = \lceil (1-\alpha)^{-1}\rceil$。
  *(E2b — 混杂因子纠缠)* 可交换共享混杂因子 $\mathcal{S}_{\text{conf}} \perp \mathcal{S}_0$ 对任意 $O(d_{\text{in}})$-等变提取器施加 $1/2$ 误差下界，直到被无混杂任务 $B_{M+1}$ 打破。
  *(E2c — $\mathbb{Z}_p$ 傅里叶多重性)* 独立顿悟的 $\mathbb{Z}_p$ 模型精确交集于共享 DFT 频率 $\bigoplus_{k \in \bigcap S_m} V_k$（空交集导致零重叠）。
  *(E2d — $O(r)$ vs. $S_r$)* Gram/子空间算子仅在模 $O(r)$ 意义下可辨识；进一步破缺至 $S_r$ 依赖共享多面体 ReLU 折痕超平面。
  *(E2e — 零对角 Gram)* 通过离散词元的去对角中心化 $\widetilde{G}^{\text{off}}$（精确 $\mathbb{E}_\Pi = 0$）、连续输入的无迹化 $\widetilde{G}^{\text{tr}}$（精确 Schur 方差 $\frac{2}{(d_{\text{in}}-1)(d_{\text{in}}+2)}$）及拉回算子 $\mathcal{K}_{QK}, \mathcal{K}_{VO}$，根除秩亏 $O(d_{\text{model}})$ Procrustes 零空间吸收问题（$n \le d_{\text{model}}$）。
- **定理 E3a–E3b（Depth-2 障碍与 `PR-CondRepCore` — 附录 A.14）：**
  没有任何有限宽单隐层 ReLU 网络能够恒等表征紧致轮廓二维 $L_1$ 菱形护城河 $||s_1|+|s_2|-c_1| - \mu_2$（无穷直线分布拉普拉斯），而双隐层仅需 6 个单元即可精确表达。**`PR-CondRepCore`** 通过线性残差化 $\widetilde{H}_\ell^{(m)} = (I - B_{<\ell}B_{<\ell}^\top)\bar{H}_\ell^{(m)}$ 并以受限于活跃 PR 子空间的 Haar 旋转 $Q_{\text{full}}^{(b)} = V_{\text{eff}} Q_b V_{\text{eff}}^\top + \Pi_{\text{eff}}^\perp$（$r_{\text{eff}} = \lceil \operatorname{PR}(\bar{H}_{\ell-1}^{(2)})\rceil$）校准前 $q$ 阶岭 CCA，完成多深度概念定位（$D = 1, 2, 3$），在保持精确活跃 Frobenius 范数的同时阻断死神经元各向异性膨胀。
- **定理 E4a–E4d（零重训组合与定律 1 闭环 — 附录 A.15）：**
  在区 I（$\rho_{\text{ReLU}} = 2Mr/d \le 1$）内，对极 **`DirectSum_2r`** 实现精确零跨概念干扰并解锁零重训双线性交叉任务 $B^{(a\otimes b)}$。在区 II（$\rho = Mr/d > 1$）内，交替极小极大弦距排斥结合紧框架极分解投影 [26] 达成 Conway–Hardin–Sloane 弦距 Welch 下界 [24] $\mathcal{I}_{\text{Welch}} = \frac{r(\rho-1)}{M-1}$，实现精确线性匹配滤波信噪比 $\frac{M-1}{(k_{\text{act}}-1)(\rho-1)}$（在稠密 $\rho = 2$ 处为 `0 dB`），并且——**当输入概念子空间 $\{U_a\}_{a=1}^M$ 相互正交时**——满足 $W_{\text{comp}}^{\text{ETF}}(W_{\text{comp}}^{\text{ETF}})^\top = I_d \implies \kappa_2 = 1.000000$（正式闭环定律 1；当输入子空间存在重叠时，框架坐标下仍精确紧致，而 $\kappa_2(W_{\text{comp}}^{\text{ETF}}) \ge 1$ 反映子空间重叠）。

### 2.3 前向实例化、再实例化性与双向可逆性（Part 3 整合）

- **定理 I1a–I1b（有效实例化窗口 $\mathcal{W}_{\text{eff}}$ 与 RKHS 顿悟分岔 — 附录 A.16）：**
  训练相图划分为区 I（Lazy-NTK $\alpha_{\text{lazy}} \to \infty$ SGD、梯度饥饿捷径、无正则记忆）、区 II（$\mathcal{W}_{\text{eff}}$：正交干扰以 $e^{-2\eta\lambda_{\text{wd}} t}$ 指数收缩）与区 III（耦合 $L_2$ 齐次 $\lambda_{\max}^{\text{L2}}$ 或 AdamW $\epsilon_{\text{Adam}}$-区间的平凡零点坍塌；Leap-$\ge 4$ 鞍点停滞）。在 $\mathbb{Z}_p$ 上，嵌套约束下的 NTK/RKHS 参数范数 $\Phi_{\text{mem}}^{\text{NTK}}(f) = \operatorname{Tr}(Y_{\text{tr}}^\top K_{\text{tr}}^{-1} Y_{\text{tr}})$ 按 Schur 补增量 $\|r_{n+1}\|_2^2/s_{n+1} > 0$ 严格递增，并在唯一临界数据比例 $f_{\text{crit}}(p)$ 处上穿常数级电路范数 $C_{\text{grp}}(p)$，可由**双检查点反捷径门控**实现无数据认证。
- **定理 I2a–I2b（1-bit 尺度商去噪、Leap 降阶与 Probit 抖动校准 — 附录 A.17）：**
  在乘性重尾+干扰污染 $y = \alpha_{\text{nuis}}(x_\perp)\xi_{\text{heavy}} f(z)$ 下，`sign(y)` 完全湮灭 $\alpha > 0$，而任意对称凸回归损失及光滑单调变换均遭受严格为正的 $L^2(\gamma)$ 条件方差干扰泄漏。将第一层锚定在 Leap-1 方向符号上可将环境维度从 $d_{\text{in}}$ 坍缩至 $r$（将 Leap-$k$ 鞍点复杂度在线削减 $(d_{\text{in}}/r)^{k-1}$、批处理削减 $(d_{\text{in}}/r)^k$）。在含噪 OU 动力学序列（$\sigma_s > 0$）上，1-bit BCE 诱发 **Probit 抖动校准** $g^*(x_{1:T}) = \operatorname{logit}(\Phi(u^\top \hat{v}_T/\sigma_{\text{eff}}))$，在省去 `final_norm` 时双射编码不可观测的 Kalman 漂移 $\hat{v}_T$。
- **定理 I3a–I3c 与 I4a–I4b（再实例化几何、锚定收缩与往返缺陷 $\Delta_{\text{rev}}$ — 附录 A.18）：**
  对极 `ETF` 同时最优达成 $\kappa_2 = 1.000, \mathcal{A}_{\text{cone}} = \frac{1}{2r}, \mu_{\text{dead}} = 0$（区别于 $\kappa_2 = 1$ 但 $\mu_{\text{dead}} = 1 - 2^{-r}$ 的 `ZeroPad_RankR`）。微型矩阵依次穿越三个容量区（$\rho_{\text{ReLU}} \le 1 \to 1 < \rho_{\text{ReLU}} \le 2 \to \rho_{\text{lin}} > 1$）。跨代演化中，新学生 `PureSelfBreed` 以方差 $\Theta((d_{\text{in}}-r)/n_{\text{sb}})$ 扩散，而约束锚定的 `ProjMean + ETF` 在 `(H-Cont)` 下呈仿射收缩。闭环可逆性 $\mathcal{I} \leftrightarrow \mathcal{E}$ 分解为 $\Delta_{\text{rev}} = (\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$，其 Bugfix #2 零核心精确边界为 $(\sqrt{2}, 2 - 1/r)$。

---

### 2.4 全新统一理论定理（`v1.0.0` 核心突破 — 完整证明见附录 A.1–A.4）

#### 定理 U1（0-bit 胚胎态极小极大几何与对称中心匹配律）

记 $\mathcal{W}_{\text{norm}}(U_0, d)$ 为所有范数匹配的第一层核心集合 $W_1 = A U_0 \in \mathbb{R}^{d \times d_{\text{in}}}$（$d \ge 2r, \|A\|_F^2 = c_0 > 0$），对单位分化轴 $v \in \mathbb{S}^{r-1}$ 定义方向 ReLU 能量 $E_+(v; A) := \frac{1}{c_0}\sum_{i=1}^d \operatorname{ReLU}(a_i^\top v)^2$。独立地，设 $y = g(x_\perp, \xi) \cdot f(z) \in \mathcal{Y}$ 为受可测**噪声对称群** $G_{\text{noise}}$（作用于 $\mathcal{Y}$）污染的洁净概念信号 $f(z)$，并设 $q_{\mathcal{H}_0}: \mathcal{Y} \setminus \mathcal{H}_0 \to \{\pm 1\}$ 为由余维-1 **0-bit 对称中心（零面，0-face）** $\mathcal{H}_0$ 诱导的 1-bit 商映射，其将 $\mathcal{Y} \setminus \mathcal{H}_0 = \mathcal{Y}_+ \sqcup \mathcal{Y}_-$ 一分为二（对成对商则定义于 $\mathcal{Y}^2$ 上）。

1. **（0-bit 胚胎态极小极大最优性）：** 对每一个 $W_1 = A U_0 \in \mathcal{W}_{\text{norm}}(U_0, d)$，均有
   $$
   \min_{v \in \mathbb{S}^{r-1}} E_+(v; A) \;\le\; \frac{1}{2r} \;\le\; \max_{v \in \mathbb{S}^{r-1}} E_+(v; A), \qquad \sup_{v \in \mathbb{S}^{r-1}} v^\top \!\left(\frac{r}{c_0} A^\top A\right)^{-1} v \;\ge\; 1.
   $$
   上述两极小极大界——连同 $\kappa_2(A) = 1.000$、$\mu_{\text{dead}}(A) = 0$ 以及几乎处处成立的局部 ReLU 雅可比等距性 $A_{\text{act}(z)}^\top A_{\text{act}(z)} = \frac{c_0}{2r} I_r$（面向*任意*未来 1-bit 轴 $v \in \mathbb{S}^{r-1}$ 的最坏方向重构误差为零）——同时达成**当且仅当** $A$ 为紧框架（$A^\top A = \frac{c_0}{r} I_r$）且满足**对极射线能量平衡**（对每一单位射线 $u \in \mathbb{S}^{r-1}$ 有 $\sum_{i : a_i \parallel u} \|a_i\|_2^2 = \sum_{i : a_i \parallel -u} \|a_i\|_2^2$）。对极等角紧框架（`ETF`，$A_{\text{ETF}} = \sqrt{\frac{c_0}{2r}}[Q_f; -Q_f]$）提供了一组典型构造性实现（非成对的平衡行向量集合，例如 $\{\sqrt{2}e_1, -e_1, -e_1, \sqrt{2}e_2, -e_2, -e_2\}$，同样满足该精确充要等价条件）。
2. **（对称中心匹配律）：**
   - *(a) 精确零泄漏不变性：* 对所有 $g \in G_{\text{noise}}, u \notin \mathcal{H}_0$ 恒有 $q_{\mathcal{H}_0}(g \cdot u) = q_{\mathcal{H}_0}(u)$ **当且仅当**零面 $\mathcal{H}_0$ 及两侧腔室 $\mathcal{Y}_\pm$ 均为 **$G_{\text{noise}}$-不变**（$G_{\text{noise}} \cdot \mathcal{Y}_\pm = \mathcal{Y}_\pm$），此时恒有 $\mathbb{E}[\operatorname{Var}(q_{\mathcal{H}_0}(y) \mid z)] = 0$。
   - *(b) 非退化性与轨道坍塌不可能性：* $H(q_{\mathcal{H}_0}(f(z))) > 0$ **当且仅当** $\mathbb{P}(f(z) \in \mathcal{Y}_+) \in (0, 1)$。一旦 $f(z)$ 几乎必然落在单一 $G_{\text{noise}}$-轨道内（例如 $G_{\text{mult}} = \mathbb{R}_{>0}$ 作用下的严格正径向信号 $f_{\text{pos}}(z) = \|z\|_2^2 \in \mathbb{R}_{>0}$），**每一个** $G_{\text{noise}}$-不变商映射均几乎必然为常数（$H(q_{\mathcal{H}_0}(f(z))) = 0$，对任意平衡洁净二值径向目标 $\operatorname{sign}(\|z\|_2^2 - \tau_{\text{med}})$ 携带零互信息，从而在该平衡洁净目标上将准确率锁定于 `50.0%` 上限）。
   - *(c) 零面失配超额风险下界：* 每当 $\mathcal{H}'_0$ 不具备 $G_{\text{noise}}$-不变性且干扰作用 $g(x_\perp, \xi)$ 在正测度集合上跨过 $\mathcal{H}'_0$ 非平凡地依赖 $x_\perp$ 时，纯 $\mathcal{S}_0$ 超额风险 $\inf_{h \in L^2(\sigma(z))} \mathbb{E}[(h(z) - m^*(x))^2] = \mathbb{E}_z[\operatorname{Var}_{x_\perp}(m^*(x) \mid z)] > 0$ 严格为正，因此任意贝叶斯最优预测器 $m^*(x)$ 均非平凡地依赖 $x_\perp$（任何纯 $\mathcal{S}_0$ 预测器均承受严格次优的贝叶斯风险）。
3. **（五类典型观测机制与精确适用范围）：** 结论 (2) 对三类逐样本群作用给出精确噪声不变性——(i) `sign_zero`（$\{0\}$，逐样本 $\mathbb{R}_{>0}$）、(iv) `angular_sector_1bit` 手性（$\{\det[y^{(a)}, y^{(b)}] = 0\}$，逐样本 $SO(2) \times \mathbb{R}_{>0}^2$）以及 (v) `cyclic_parity_1bit`（$\{y \equiv 0, \pi \pmod{2\pi}\}$；$\mathbb{R}$ 上逐样本周期 $2\pi\mathbb{Z}$ 环绕，$\mathbb{Z}_p$ 上为离散模相位 $\operatorname{sign}(\sin(2\pi k y / p))$）——并直接推广至两类全局重参数化机制：(ii) `median_sign`（$\{\operatorname{med}(y)\}$，对称 $f$ 上的**逐样本 $\mathbb{R}_{>0}$ 缩放复合*全局*常数平移 $c \in \mathbb{R}$**，挽救 Part 3 的 `Shift_c1.5` 与 `AsymBias_0.5`，而逐样本干扰平移 $c(x_\perp)$ 将发生泄漏！）、(iii) `pairwise_rank`（$\Delta = \{y_i = y_j\}$，**全局严格单调重参数化** $\psi(f(z)) + c$，$\psi \in \operatorname{Diff}^+(\mathbb{R})$），外加 (vi) 洁净径向壳层（$\alpha \equiv 1$ 时的 $\{\|z\|_2^2 = \tau_{\text{med}}\}$，会被核心后 `RMSNorm` 破坏）。*（证明：附录 A.1。）*

#### 定理 U2（容量拥挤可逆性的充分条件界——区分经典 $\ell_1$ 基追踪与稠密/ReLU 不可逆性）

设 $W = [w_1, \dots, w_K] \in \mathbb{R}^{d \times K}$（$d < K, \|w_j\|_2 = 1$）具有互相关系数 $\mu(W) = \max_{i \neq j} |w_i^\top w_j|$，通过线性瓶颈 $h = Wa \in \mathbb{R}^d$ 或 ReLU 瓶颈 $h_+ = \operatorname{ReLU}(Wa - c\mathbf{1}) \in \mathbb{R}_+^d$（$c \ge 0$）编码 $s$-稀疏概念向量 $a \in \Sigma_s^K$（$|T| = \|a\|_0 = s$）。

1. **（(a) 部分 —— 经由经典 $\ell_1$ 基追踪的可逆稀疏线性叠加态）：** 依据经典互相关 / RIP 稀疏恢复理论 [26, 31, 87–89, 108]（如 Donoho–Elad / Gribonval–Nielsen / Candès 基追踪界），若 $\mu(W) < \frac{1}{2s-1}$（`ETF` 可满足至 $s < \frac{1}{2}(1 + \sqrt{\frac{d(K-1)}{K-d}}) = \Omega(\sqrt{d})$，而在 RIP $\delta_{2s} < \sqrt{2}-1$ 下可达 $s = \Theta(d/\log(K/d))$），则任意 $2s$ 列子矩阵均满足 $\lambda_{\min}(W_S^\top W_S) \ge 1 - (2s-1)\mu(W) > 0$，$W$ 在 $\Sigma_s^K$ 上严格单射，且尽管 $d \ll K$，凸**$\ell_1$ 基追踪** $\mathcal{L}_{\ell_1}(h) = \arg\min_{Wu=h} \|u\|_1$ 仍可**零误差**（$\delta_{\text{func}} = 0$）恢复 $a$。*（适用范围说明：该结论刻画凸 $\ell_1$ 基追踪——而非经验训练的 ReLU 编码器 SAE——且在未知支撑恢复下将中间线性区间 $O(\sqrt{d}) < s \le d$ [或 $\Theta(d/\log(K/d)) < s \le d$] 留作未分类。）*
2. **（(b) 部分 —— 任意提升维度 $D_{\text{lift}}$ 下可证不可逆的稠密碰撞与带符号瓶颈 ReLU 截断）：** 对**每一个**可测解码器——包括提升宽度 $D_{\text{lift}} \in [K, \infty)$ 为**任意值**的**每一个**经验训练过完备 SAE $\mathcal{D}: \mathbb{R}^d \to \mathbb{R}^{D_{\text{lift}}} \to \mathbb{R}^K$：
   - *（稠密同时碰撞，$s > d$）：* 对 $a_T \sim \mathcal{N}(0, \sigma_a^2 I_s)$，$\dim\ker(W_T) \ge s - d \ge 1$ 施加不可突破的下界
     $$
     \inf_{\mathcal{D}} \mathbb{E}\big[\|\mathcal{D}(Wa) - a\|_2^2\big] \;\ge\; \sigma_a^2 (s - d) \;>\; 0 \qquad \Longleftrightarrow \qquad \frac{\operatorname{MMSE}}{\mathbb{E}\|a\|_2^2} \;\ge\; 1 - \frac{d}{s} = 1 - \frac{1}{\rho_{\text{act}}}.
     $$
   - *（带符号瓶颈 ReLU 负半轴 / 负偏置湮灭，$c \ge 0$）：* 每当 $s > d/2$（即便 $c = 0$，对应区 B 的 $2r$ 壁垒！）**或**任意 $s \ge 1$ 且 $c > 0$（对应 Part 2 `P6b-B` 的 $b = -1$ 壁垒！），秩亏事件 $\Omega_{\text{dead}} = \{N_{\text{act}}(u) < s\}$ 均具严格正测度，从而在任意提升维度下诱发严格正的条件纤维方差 $\inf_{\mathcal{D}} \mathbb{E}\|\mathcal{D}(h_+) - a\|_2^2 > 0$（且随 $c \to \infty$ 有 $I(a_T; h_+) \to 0$ 指数衰减）。几乎处处无损 ReLU 恢复成立**当且仅当** $W_T$ 满足**半空间满秩覆盖**（对几乎处处 $u = W_T a_T$ 有 $\operatorname{rank}(W_{\text{act}(u), T}) = s$，要求 $d \ge 2s$ 且 $c \le 0$）；对极 $[Q; -Q]$ 是其典型*充分*线性解码器实现（非对极框架如 $d = 5, s = 2$ 的正五边形亦满足半空间满秩覆盖）。*（证明：附录 A.2。）*

#### 定理 U3（无损 `ETF 轮廓核心 ⊕ 坐标对齐分层残差草稿本`）

设 $W_{\text{core}}^{\text{ETF}} = \alpha F_{\text{anti}} \widehat{U}_0 \in \mathbb{R}^{d_{\text{core}} \times d_{\text{in}}}$（$d_{\text{core}} \ge 2 r_1$），并配备对极解码器 $D_{\text{ETF}} := \frac{2}{\alpha} F_{\text{anti}}^\top$。

1. **（精确坐标解码、零损失分解与旋转范围）：** 对全部 $x \in \mathbb{R}^{d_{\text{in}}}$ 恒有 $D_{\text{ETF}}\operatorname{ReLU}(W_{\text{core}}^{\text{ETF}} x) \equiv \widehat{U}_0 x$，同时 $\kappa_2 = 1.000, \mu_{\text{dead}} = 0$。任意单教师 $k^*$ 层 MLP 主干均可无表达损失地分解为 $\Theta_{\text{compiled}} = W_{\text{core}}^{\text{ETF}} \oplus \{C_1, W_{1\perp}, (W_{\ell,\text{core}}, H_{\ell\perp})_{\ell=2}^{k^*}\}$（`OutlineScratchpadModel`），同步更新 $Q_{\text{frame}} \leftarrow Q_{\text{frame}} Q^\top$ 时其重建主干 `forward_trunk` 对任意 $O(r_1)$ 基旋转 $\widehat{U}_0 \mapsto Q \widehat{U}_0$ 逐比特不变。对于拼接多模型特征映射 $\Phi_{\text{compiled}}(x) = [h_1^{\text{ETF}}(x);\; h_{\text{res}}(x)]$（`MultiModelOutlineScratchpad`），更新 $Q_{\text{frame}} \leftarrow Q_{\text{frame}} Q^\top$ 在机器精度下恒等保持对齐坐标读出 `s_aligned` 与**下游残差通路 `h_res`**（而原始第一层 ETF 轮廓半边 `h_1^{\text{ETF}}(x) = \operatorname{ReLU}(W_{\text{core}}^{\text{ETF}} x)` 随轮廓基一同旋转）。
2. **（无数据多模型干扰静默与第一层回声剥离）：** 在纯概念空间探针 $Z_{\text{sub}} = S \widehat{U}_0$ 上置 $W_{1\perp} \equiv 0$ 可 100% 静默所有正交第一层/Depth-2 干扰 $\mathcal{N}_m \subset \mathcal{S}_0^\perp$（$E_m \widehat{U}_0^\top = 0$）。投影 $H_{2\perp}^{(m)}(S) = (I - B_1^{\text{ETF}}(B_1^{\text{ETF}})^\top)\bar{H}_2^{(m,\text{pure})}(S)$ 剥离全部线性与第一层 ETF 回声（因为 $\operatorname{col}(S) \subseteq \operatorname{col}(B_1^{\text{ETF}})$），从而支持闭式岭 MAXVAR-CCA 编译至 $\Phi_{\text{compiled}}(x) = h_1^{\text{ETF}}(x) \oplus \frac{1}{M}\sum_{m=1}^M A_m(h_2^{(m,\text{pure})}(Q_{\text{frame}} D_{\text{ETF}} h_1^{\text{ETF}}(x)) - \mu_2^{(m)})$，实现**零神经蒸馏误差**并突破 Part 2 `P5b` 的 8 护城河 Depth-2 壁垒！
3. **（坐标失配坍塌与多代 Procrustes 漂移界）：** 若在不更新 $Q_{\text{frame}}$ 的情况下旋转 $\widehat{U}_0 \mapsto Q \widehat{U}_0$（$Q \sim \operatorname{Haar}(O(r_1))$），尽管所有第一层范数与 $\Pi_{\widehat{\mathcal{S}}_0}$ 保持不变，却会在任意非径向 Depth-2 映射（如 $L_1$ 菱形护城河！）上诱发严格为正的失真 $\mathbb{E}\|v(Qs) - v(s)\|_2^2 = 2(\mathbb{E}\|v(s)\|_2^2 - \mathbb{E}\|\bar{v}_{\text{rad}}(\|s\|_2)\|_2^2) > 0$。反之，闭式正交 Procrustes 对齐 $Q_g^* = \arg\min_{Q \in O(r_1)} \|Q \widehat{U}_0^{(g+1)} - \widehat{U}_0^{(g)}\|_F$ 将坐标漂移上界限制在 $\sqrt{r_1}\,\delta_{\text{sub}}$，当 $\delta_{\text{sub}} = 0$ 时达成精确零漂移。*（证明：附录 A.3。）*

#### 推论 U3.1（独立草图 Output-PCA Hutch++ Stiefel VJP）

利用来自**统计独立**微型草图 $Z_{\text{sk}} \perp Z_{\text{eval}}$（$n_{\text{sk}} = 64$）估计的前 $k_{\text{top}} = \lfloor K/2 \rfloor$ 个输出主成分 $Q_{\text{top}}$ 构造 $U_{\text{H++}} = [Q_{\text{top}}^\top;\; \sqrt{\frac{d_{\text{out}} - k_{\text{top}}}{k_{\text{res}}}}(B_\perp V_\perp)^\top] \in \mathbb{R}^{K \times d_{\text{out}}}$，可同时保证：(i) **每一个独立投影二次迹型** $\operatorname{Tr}(U_{\text{H++}} A U_{\text{H++}}^\top)$（$A \in \{\bar{J}\bar{J}^\top, \Sigma_J^{\text{out}}, C_y\}$；由这些迹构成的非线性比值 $\widehat{\mathcal{F}}_{\text{NL}}$ 与 $\widehat{\mathcal{D}}_{\text{WH}}$ 并非逐项无偏）的精确条件无偏性 $\mathbb{E}[U_{\text{H++}}^\top U_{\text{H++}} \mid Z_{\text{sk}}] = I_{d_{\text{out}}}$；(ii) 每次探针抽样均确定性保持**总体**高斯 Poincaré 下界 $\mathcal{D}_{\text{WH}}^{\text{pop}}(U_{\text{H++}} f_\theta) \ge 1$（除非对 $Z_{\text{eval}}$ 作样本白化，否则存在 $O(M^{-1/2})$ 有限探针协方差抖动）；以及 (iii) 前 $k_{\text{top}}$ 个输出特征模态的方差贡献归零，精确残差条件方差为 $\frac{2\, d_\perp (d_\perp - k_{\text{res}})}{k_{\text{res}}(d_\perp - 1)(d_\perp + 2)}\|\widetilde{A}_\perp\|_F^2$。*（证明：附录 A.4。）*

---

## 3. 全部 41 项历史判据的三层认识论综合（Part 1–3）

在 Part 1–3 中，共有 **41** 项判据（其评估门控均在 GPU 执行前锁定于各自旧版代码库中）在 NVIDIA RTX 4080 上完成评估（`Part 1`：横跨 Stage 2、Stage 3 与 `v0.2.0` 的 `29` 项判据；`Part 2`：横跨 Stage 2a + Stage 2b 双总账的 `6` 项判据；`Part 3`：`6` 项判据）。全部原始裁决均逐字原样保留（`6 CORROBORATED`、`1 OUTCOME_A`、`18 PARTIAL`、`16 REFUTED`；完整机器核验 JSON 见 `AUDIT_LOG.md` 与 [`archive/`](archive/README.md)）。表 3.1 将全部 41 项判据清晰分层为 **Tier 1**、**Tier 2** 与 **Tier 3**，并明确标出哪些历史边界由 **`v1.0.0`（`U1`–`U4`）** 解决或提升。

### 3.1 完整 41 项判据分层总账

| # | 注册 ID | Part / 套件 | 不可变原始裁决 *（+ 增补说明）* | 关键逐字定量证据 | 层级 | `v1.0.0` 定位 / 提升状态 |
| :-: | :--- | :--- | :---: | :--- | :-: | :--- |
| 1 | `P1_S2_P1` | Part 1 / Stage 2 | `REFUTED` | 宽层 `PR/d=0.16–0.18` vs 微层 `0.42–0.54`；跨 $K$ 合并 `Spearman(hill,acc)=-0.556` | **T3** | 已由 `C1` 与 `V7` 替代；归档于 `archive/` |
| 2 | `P1_S2_P2` | Part 1 / Stage 2 | **`CORROBORATED`** | 1-bit `linear→quad_xor`：$r_{\text{bend}}/d$ **`11.41× / 15.69×`**，$\mathcal{F}_{\text{NL}}$ `0.01→0.999`（$p \le 3.7\times 10^{-5}$） | **T1** | **Tier-1 严格结论**（定律 2 折叠分岔） |
| 3 | `P1_S2_P3` | Part 1 / Stage 2 | `REFUTED` | 同数据 1-bit 教师较调优从头训练 `+0.33%..+1.07%`（`wd=0.1`）；连续 `+1.66%..+3.90%` | **T2** | **Tier-2 边界律**（命题 2b DPI 带宽上限） |
| 4 | `P1_S2_P4` | Part 1 / Stage 2 | `REFUTED` | $\mathcal{G}_{\text{full}} \le 7.1\times 10^{-15}$；唯一失利项为未收敛 $\mathbb{Z}_{11}$ 上的 `0.847`（`0.520`） | **T3** | 已由 `C4`（`pclass_Z17 = 1.000`）与 `X1` 替代；归档 |
| 5 | `P1_S2_P5a` | Part 1 / Stage 2 | `REFUTED` | 旧版硬门控 `table2` 漏检 `d32 mixed_deg23`（`10/10` FN）；5 特征 LOOCV `1.000` | **T3** | 已由 `C3` 连续 `S_struct`（`0.9985/1.0000`）替代；归档 |
| 6 | `P1_S2_P5b` | Part 1 / Stage 2 | `OUTCOME_A` | 普通 MLP 泛化 vs 匹配 WD 记忆：`|Z_align(1)|`、`F_NL`、`r_bend/d`、path-norm 均为 **`1.0000`** | **T2** | **Tier-2 实证规律**（在 `V1`/`V4` 中与 `D_WH` 统一） |
| 7 | `P1_S2_P6a` | Part 1 / Stage 2 | `PARTIAL` | `PurifyCore` FT vs Scratch **`+11.6%..+18.0%`**；事后 `AlignCore` 在 $\mathbb{Z}_p$ 失利（`-2.3%..+0.9%`） | **T2** | **Tier-2 实证规律**（`AlignCore` 已由 `GrassmannCore` 替代） |
| 8 | `P1_S2_P6b` | Part 1 / Stage 2 | `REFUTED` | 未见 $B_3$ 上 `Layer1_Only`（重置 `W_2`）优于 `PurifyCore`（`0.689 vs 0.631` FT） | **T2** | **Tier-2 边界律**（定律 6 分层切分律起源） |
| 9 | `P1_S2_P6c` | Part 1 / Stage 2 | `PARTIAL` | $\Delta_{\text{spec}}$：`A16 +26.7%`、`A32 +19.9%`、`B32 +16.3%`、`B16 +9.1%`（距 `+10%` 差 `0.9%`） | **T2** | **Tier-2 实证规律**（相对 $B_3^\perp$ 的概念特异性） |
| 10 | `P1_S2_P6d` | Part 1 / Stage 2 | `PARTIAL` | 全部 4 单元 `C_core_layer1` 为 `0.915–1.000`；全主干 `C_core_mean` 跌至 `0.870` | **T2** | **Tier-2 实证规律**（Layer 2+ 升级为 `PR-CondRepCore`） |
| 11 | `P1_S3_C1` | Part 1 / Stage 3 | `REFUTED` | 固定 $K=3d$ 稀疏度 $\rho(p_{\text{act}}, \kappa_2) = \mathbf{+0.862 / +0.970}$；惰性宽层与固定 $K=96$ 内 HTSR 触发 kill | **T2** | **Tier-2 边界律**（固定 $K$ 平坦化 vs 惰性/同 $K$ 极限） |
| 12 | `P1_S3_C2` | Part 1 / Stage 3 | `PARTIAL` | 普通 MLP 记忆 `|Z_align| 0.996–1.000`、`S_struct 1.000` 顶住 $\rho_1=0.45$；$r=d$ 处 `C_core` 跌落 | **T2** | **Tier-2 边界律**（由定理 E2a 秩上限 $r < d_{\text{in}}$ 解释） |
| 13 | `P1_S3_C3` | Part 1 / Stage 3 | `REFUTED` | 留出集 `S_struct` **`0.9985 / 1.0000`**（`0/10` FN）；唯一 kill 为 `d32 multihead_3L Z_min = 0.792` | **T2** | **Tier-2 边界律**（窄 3 输出 QAP 天花板；`S_struct = 1.000`） |
| 14 | `P1_S3_C4` | Part 1 / Stage 3 | `PARTIAL` | `pclass_Z17 d32/d64`：`Pi/Q = 1.000`，加速 `≥60×/30×/15×`；`d=16` 触及 $d < 2(p-1)$ 下界 | **T2** | **Tier-2 边界律**（$d < 2(p-1)$ 傅里叶宽度下界） |
| 15 | `P1_S3_X1` | Part 1 / Stage 3 | **`CORROBORATED`** | `gelu`、`silu`、`relu_biased`：$r_{\text{bend}}$ **`18.8–22.0×`**，全部带符号 `Pi/Q/Mem = 1.000`，`PC-Scr +14.9..+15.8%` | **T1** | **Tier-1 严格结论**（跨激活规范不变性与折叠） |
| 16 | `P1_S3_X2` | Part 1 / Stage 3 | `PARTIAL` | 4L/5L MLP：`10/10` 内部 $\Pi_\ell = \mathbf{1.000}$（`Z_align_min`）；深层 `L5 Q4 = 0.710`，`L5` path-norm 反转 | **T2** | **Tier-2 边界律**（`Z_align_min` vs 深层 `Q4` 与 `L5` path-norm） |
| 17 | `P1_S3_X3` | Part 1 / Stage 3 | `REFUTED` | Pre-RMSNorm ResMLP 定理 3c `≤5.8e-15`，`PC-Scr +16.9%`；旧 `Z_comp` mem `0.000` 与 `ResPerm` blk1–3 | **T2** | **Tier-2 边界律**（mem 在 `V1`/`V4` 中经 `D_WH` 从 `0.000→1.000` 治愈） |
| 18 | `P1_S3_X4` | Part 1 / Stage 3 | `REFUTED` | 2L Transformer 定理 3d `≤4.5e-13`，`T1 FFN_Pi = 1.000`；软注意力 `HeadQK/VO`（`0.50–0.65`）与 `T2 FFN_Pi` 触发 kill | **T2** | **Tier-2 边界律**（`V4` 中 `T1 HeadQK/VO → 0.870/0.970` 且 `T2` mem 治愈） |
| 19 | `P1_S3_P7` | Part 1 / Stage 3 | `PARTIAL` | `4/7` MLP 达 LOSO 显著（`+3.45%..+9.77%`）；`Z_core` 拒绝率 `97.1%`，层内 $\rho=+0.165$；`Const k=1` 胜于捕获法 | **T2** | **Tier-2 边界律**（第一层门控 vs `Const k=1`；在 `P2_P3`/`V9` 扩展） |
| 20 | `P1_V2_V1` | Part 1 / v0.2.0 | `PARTIAL` | 真实视觉（6/6 单元）：**`D_WH (Gen<Mem) = 1.000`**，0/20/40% 噪声 $\rho=+0.718$，不交 FMNIST `+3.35%`；CIFAR-10 ViT `0.680–0.703` 且近线性 FMNIST MLP `S_struct=0.000` | **T2** | **Tier-2 实证 + 边界律**（`D_WH` 普适记忆律；`F_NL < 0.4044` 与 CIFAR-10 ViT 边界） |
| 21 | `P1_V2_V2` | Part 1 / v0.2.0 | `REFUTED` | Tiny-Shakespeare Char-GPT：`D_WH=1.000`、`HeadVO=0.880`、`FFN_Pi=0.940`、`FFN_Q=0.960`；被 `HeadQK=0.665` 击杀；`S_struct_trf` mem `0.120` 与梯队 `-0.168` | **T2** | **Tier-2 边界律**（因果软注意力 `HeadQK` 与全局 `S_struct_trf` 极限） |
| 22 | `P1_V2_V3` | Part 1 / v0.2.0 | **`CORROBORATED`** | 真实视觉与文本 LoRA（$r \in \{8,16,32\}$）：$GL(r) \le 9.41\times 10^{-14}$，`eta_F=1.000`（6/6），**谱替身 `|Z_base|=1.000`（6/6）**，**`C_LoRA_subspace=1.000`（6/6）** | **T1** | **Tier-1 严格结论**（LoRA $GL(r)$ 商；在 `U4b` 中扩展至 `TSV_ETF_Polar`） |
| 23 | `P1_V2_V4` | Part 1 / v0.2.0 | `REFUTED` | `ResMLP`/`T2` `D_WH=1.000`，`T1 HeadQK/VO=0.870/0.970`；被 `S_struct_trf` 手术池（`0.605/0.6275`）、`T2 FFN_Pi=0.490`、`T1 D_WH=0.130`（`17.5×` WD 差距）击杀 | **T2** | **Tier-2 边界律**（`S_struct_res/trf` 严格限定为对随机基线的全局非随机性） |
| 24 | `P1_V2_V5` | Part 1 / v0.2.0 | `PARTIAL` | 100% 因果在线顿悟（`test_acc=0.0`）：`z_core_l2` 领先 `+1536.5/+1907.5`（`p≤.0039`），在 $\mathbb{Z}_{23}$ 击败 `m1_kappa2`（`p=.0078`）但在 $\mathbb{Z}_{17}$ 打平（`p=.438`） | **T2** | **Tier-2 边界律**（$\mathbb{Z}_{17}$ 上单层谱 `m1_kappa2` 打平） |
| 25 | `P1_V2_V6` | Part 1 / v0.2.0 | **`CORROBORATED`** | FMNIST `D_WH` 第 `40` 步分叉；去趋势 Char-GPT `attn_qk_E_min`（$\rho_{\text{diff}}=-0.887$）与 `z_core_l2`（`-0.517`）通过，而 `step`/`param_l2`/`alpha_Hill` 消失 | **T1** | **Tier-1 严格结论**（去趋势训练动力学；披露 `4/6` 未通过指标） |
| 26 | `P1_V2_V7` | Part 1 / v0.2.0 | `REFUTED` | `d=8..256`：Wishart `d=K` 凹谷（`0.713/0.679/0.644`）被 `elem_shuf`/`row_shuf` 完全复现；FMNIST `HTSR Pi_1 == 0.5000`；近线性 `S_struct` 反转 | **T2** | **Tier-2 边界律**（方阵 MP 分母曲率与 `HTSR Pi_1 = 0.5000` 盲区） |
| 27 | `P1_V2_V8` | Part 1 / v0.2.0 | `PARTIAL` | Hutch++ 至 `d=512` 误差 `≤2.31%`，`d=1024` 耗时 `66.6 ms`，全部 `D_WH` CI 下界 `≥1.0`；唯一失利为多输出 `d_out=64` `F_NL` `8.82% > 5%` | **T2** | **已闭环（`U3a` `CORROBORATED`）**：推论 U3.1 将最大 `F_NL` 误差降至 `2.41%`（较 `Haar-32` `1.87×–7.04×`），`d=1024` `73.71 ms` |
| 28 | `P1_V2_V9` | Part 1 / v0.2.0 | `PARTIAL` | `Hier_4L/5L`（`FR`）：`k_emp_FR=2/3`，`Probe-CKA` 优于 `Const k=1`（5L 上 `+10.64%, p=.0039`）；**`FT` 在 `Keep All` 单调达峰** | **T2** | **Tier-2 边界律**（`FR` 内部峰值 vs `FT Keep All` 协议二分） |
| 29 | `P1_V2_V10` | Part 1 / v0.2.0 | **`CORROBORATED`** | `match_all_parameter_norms ≤ 5.19e-9`（5 类架构）；纯 CPU 冒烟通过；5/5 安全 `weights_only=True` CLI 检查通过 | **T1** | **Tier-1 严格结论**（范数匹配与安全 CLI 基线） |
| 30 | `P2_P1` | Part 2 / St2a+2b | `REFUTED` *（P1b：`REFUTED` 分裂）* | 洁净 Fam A 达 `105%` PC（`ov=0.999`）；**`FamA-Nuis (γ=1.86)`**：`30/30 r̂=4`，较 `SVD-Proj` **`+37.6%`**（`p₂=.00195`），`SpecGram` `0/10`；$\mathbb{Z}_{17}$ `64%` 未顿悟 G9 失败 | **T2** | **Tier-2 实证 + 边界律**（`ProjMean` $\gamma$-不变性 vs $\mathbb{Z}_{17}$ $f_{\text{crit}}$ 悬崖） |
| 31 | `P2_P2` | Part 2 / St2a+2b | `REFUTED` *（P2b：`PARTIAL`，0 kill）* | 定理 E1b `MAE 0.010–0.016`；混杂因子 `0.48→1.00`；$\mathbb{Z}_{17}$ `ρ=+0.712`；`T2` `1.000`；已顿悟 `T1_Z17 (wd=1.0)` `null=3.27e-35`、`AUROC=1.000`、`ΔZ=+1.94σ`（差 `0.06σ`） | **T2** | **Tier-2 实证规律**（零对角 Gram 定理 E2e 与可辨识性定理 E2a–E2d，2b 零 kill） |
| 32 | `P2_P3` | Part 2 / Stage 2a | **`CORROBORATED`** | 全部 5 个收敛 MLP 上 `10/10` 精确 LOSO 阶梯 `k*=1→2→3`（`p₂ ≤ 0.0137`，`JB ≤ 0.524`）；`D3_AbsFold` 触及 Leap-4 壁垒（`0.626`） | **T1** | **Tier-1 严格结论**（多深度阶梯 $D=1,2,3$ + Leap-4 边界） |
| 33 | `P2_P4` | Part 2 / Stage 2a | `REFUTED` *（字面双重分层）* | `95%` D1 精确 `k=1`、`10/10` D2_ReLU `k=2`、`100%`（`160/160`）对照拒绝、`FT` 胜过 `k2`（`p₂=.0031`）、`LAYER`-strat `p₂=.0005`；字面 `(cell,layer)` `p₂=0.6352` 触发 kill | **T2** | **Tier-2 实证 + 方法学边界**（如实披露字面退化与 `LAYER`/`CELL` 检验） |
| 34 | `P2_P5` | Part 2 / St2a+2b | `REFUTED` *（P5b：`REFUTED` 极限）* | 自适应 $\sigma_{\text{probe}}$ 挽救 $b_1=-4$（FR `+23.6%`）；`P5b` 修复定理 4 零分布后暴露 8 护城河 D2 单切口壁垒（`0.630/0.591 < PC_k1 0.673/0.675`）；`RepCore-Proj_k2` 经 `ProjectedTrunkMLP` 修复 | **T2** | **壁垒已突破（`U2` `CORROBORATED`）**：`ETF+SP` 洁净 `0.7127` / 干扰 `0.7041`（$p_2 \le .00586$） |
| 35 | `P2_P6` | Part 2 / Stage 2a | `PARTIAL` *（0 kill）* | `DirectSum_2r` 通过（`Cross=0.847/0.720`）；区 II-A `κ₂=1.000`、达成 Welch 等式、`10/10` 种子胜过 `Iso-C`（`p₂=.00195`，`ρ=2.0` `+2.34%` vs `+2.5%`）；区 II-B `b=-1` 坍塌 | **T2** | **由定理 U2 统一！**（稀疏 SAE 可提升 vs 稠密/ReLU 不可逆二分律） |
| 36 | `P3_P1` | Part 3 / Stage 2 | `PARTIAL` *（0 kill，6/7）* | 反捷径门控 **`AUROC=1.0000`**（`p₂=4.65e-8`）；Lazy `0.172 vs 0.996`；Over-WD `5.55e-26`；ResMLP 抗坍塌；$\mathbb{Z}_{17}$ `0.367→0.931`；`Shortcut_99.5` `ov=0.455`（差 `+0.530`） | **T2** | **Tier-2 实证规律**（有效实例化窗口 $\mathcal{W}_{\text{eff}}$，0 kill） |
| 37 | `P3_P2` | Part 3 / Stage 2 | `PARTIAL` *（0 kill，3/5）* | `R2/R2H` `1bit_bce` 较 `rank_norm`/`log_sign` 削减 `nuisLeak` `3.64×–7.57×`；Radial `RMSNorm=0.504`；`Shift_c1.5`/`AsymBias_0.5` 击破 `sign_zero`（`-0.127/-0.092`） | **T2** | **已提升（`U1` `PARTIAL`，`5/5` 匹配通过）**：`median_sign` 挽救 `Shift`/`AsymBias`（`0.984/0.023`） |
| 38 | `P3_P3` | Part 3 / Stage 2 | `PARTIAL` *（0 kill，2/3）* | Leap-4 `1Bit_Aligned=0.850`；$\mathbb{Z}_{23}$ `1Bit_Cyclic=0.437` 优于匹配 WD 对手（披露 `WD_Only=0.719`）；OU `conv0=+0.285 vs +0.158`（`ov` `1.50×` vs `2.0×`） | **T2** | **披露 #2 已闭环（`U3b` `CORROBORATED`）**：匹配 `d_aux=4` `0.8525`；`WD_Only` $\mathbb{Z}_{23}$ 保留为 T2 |
| 39 | `P3_P4` | Part 3 / Stage 2 | `PARTIAL` *（0 kill，2/5）* | `ETF`（`κ₂=1.000, μ_dead=0`）优于 `ZeroPad (+16.0%, 13.3×)`、`HalfCone (+11.4%)`、`HeavyTail (+3.3%)`；区 A→B→C 交叉（`K3 -19.8%`）；披露 #1（`X_tr`） | **T2** | **披露 #1 已闭环（`U3b` `CORROBORATED`）**：不交 `X_few` `ETF=0.9596`（`10/10` 全胜） |
| 40 | `P3_P5` | Part 3 / Stage 2 | `PARTIAL` *（0 kill，2/3）* | 稀缺 `n=600` **`ETF` 较 `Fresh_M3` `+0.436 ov / +19.0% FR`**；自愈 `0.448→0.992`；标准 `n=4000` `Fresh_M3` 饱和（`+0.87%, p₂=.0195`），`SB -11.5%` | **T2** | **Tier-2 实证规律**（锚定收缩；真实 Depth-2 `G=6` Procrustes 漂移 `0.1733` vs `1.4367` 在 `U2` 中获证） |
| 41 | `P3_P6` | Part 3 / Stage 2 | `PARTIAL` *（0 kill，1/3）* | 固定 `δ_cone=0 ρ=+0.965`、固定 `δ_sub=0 ρ=+0.805`（`p₂=1e-4`），修复 Bugfix #2 后 `6a` 复合 `+0.985`；未配对 $\mathbb{Z}_{17}$ 零分布 `AUROC=0.333 (p₂=.429)` | **T2** | **披露 #1 + Bugfix #2 已闭环（`U3b` `CORROBORATED`）**：`ρ_4pt=+0.9036` / `ρ_6pt=+0.9534`；未配对 $\mathbb{Z}_{17}$ 保留为 T2 |

![图 3：活跃干扰下的逆向提取、可辨识性边界与 D=1,2,3 深度阶梯](figures/fig3_extraction_identifiability_and_depth.png)

![图 5：容量拥挤可逆性界、三区交叉相变与弦距 Welch ETF 组合](figures/fig5_capacity_dichotomy_and_welch_etf.png)

---

## 4. `v1.0.0` 统一 GPU 验证（`U1`–`U4`）

全部四套统一验证套件均依据在最终 $N = 10$ 执行前写入代码的判定门控评估（非外部时间戳登记；每单元 $N = 10$ 个独立随机种子，严格双侧非参数检验 $p_2$ 及各套件内 Holm–Bonferroni 族错误率多重校正 $p_{\text{holm}}$，零 AUROC 符号翻转，三方严格不交 `X_tr / X_few / X_va`，`full_tensor_norm_match < 1e-6`，`JB <= 0.55`，通过 `experiments/v3_unified/run_u_all.py` 在 NVIDIA RTX 4080 上顺序执行，并以严格有限的 `allow_nan=False` JSON 格式及 SHA-256 溯源摘要导出至 `results/v3_unified/`）。

### 4.0 `v1.0.0` GPU 核验总账（`results/v3_unified/u_master_summary.json`）

在 NVIDIA GeForce RTX 4080 上顺序执行全部四套套件共耗时 **`3,431.96 s`（`57.2 min`）**，**`0` 个 `NaN`/`Inf` 条目**，**最终裁决：`2 CORROBORATED, 1 PARTIAL, 1 REFUTED`**（总汇摘要 SHA-256：`5e87a1d789036c0ca27423a35bab3dc78fefa2905ff3ddd8e2b5cfc3a7ade5c4`）。与全部 41 项不可变历史判据合并后，统一的 **45 项判据总账** 最终定格为 **`8 CORROBORATED, 1 OUTCOME_A, 19 PARTIAL, 17 REFUTED`**（`8` 项 Tier 1、`34` 项 Tier 2 [`32` 项历史 + `U1 PARTIAL` + `U4 REFUTED`]、`3` 项 Tier 3）。

| 套件 | 裁决 | 子检查 | `KILL` | 耗时 (s) | 核心 `N = 10` 发现 | 工件路径与 64 位 SHA-256 摘要 |
| :---: | :---: | :---: | :-: | ---: | :--- | :--- |
| **`U1`** | `PARTIAL` | `5/6` | `0` | `2,171.43` | **5/5** 匹配检查通过（`ov_U0 0.952–0.996`，`nuisLeak 0.009–0.033`，$p_2 \le 0.00391$），含 4D `PhaseRot_SO2` 对手（`0.1159/0.1026`）与 `NoisyFace_10pct`（`0.9642`）；`PerSampleShift` 确认全局平移壁垒（`median 0.4514`）；无偏置 ReLU 洁净径向 `0.7976 < 0.85`（对比 `ResMLP 0.9269`） | `exp_u1_symmetry_matching.json`（`f3d11e9c5fa57ba7766e543c258948ba7c1646885af68e6b4fd72ffc15024a29`） |
| **`U2`** | **`CORROBORATED`** | `3/3` | `0` | `531.23` | Holm **`17/17 < 0.05`（`p_holm = 0.0332`）**：突破 `P5b` 8 护城河壁垒（洁净 `0.7127` 与干扰 `0.7041` 击败含 `M=1` `0.6722/0.6120` 在内的全部 6 个对照）；真实 `G = 6` 重提取 + Procrustes 残差漂移 `0.1733` 对比 `1.4367` 且第 0 代 `FR_res 0.7599` 对比 `0.4766` | `exp_u2_outline_scratchpad.json`（`0b0b659377bb2d1d5be1b48587913fbdfafcb7dc7847620a70e5271b386f4921`） |
| **`U3`** | **`CORROBORATED`** | `8/8`（`5+3`） | `0` | `281.33` | **`U3a`（闭环 `V8`）：** `PCA32` `F_NL 0.70%–2.41%`（较 `Haar-32` `1.87×–7.04×`），`D_WH ≤ 0.81%`，`d=1024` `73.71 ms`，`6/6` CI 下界 $\ge 1.0$，记录 `M_pop = 8192` 下界。**`U3b`（闭环披露 #1–#2，Holm `13/14 < 0.05`）：** `ETF = 0.9596`，`ρ_4pt = +0.9036` / `ρ_6pt = +0.9534`，Leap-4 `0.8525` | `exp_u3_partial_closures.json`（`b15efb97531575920b1f5db0ed549f5ab5d32eb67fa006d057893fe6d4aca6e3`） |
| **`U4`** | **`REFUTED`** | `U4a: REF` · `U4b: 3/4 (REF)` | `2` | `447.98` | **`U4a` FMNIST（源类专用 PCA）：** `Loc 0.8427` 与 `ETF_k1 0.8400` 击败 `MSE 0.7992/0.8025` 与 `Scratch 0.8234`，对照拒绝 `100%/100%`，却与非退化错阈值 1-bit 对手 `0.8459/0.8467` 打平（`p_2 ≥ 0.910`，KILL）。**`U4b` LoRA `r=16`：** `GL(16) ≤ 3.77e-14`，`|Z_base|`/`C_LoRA` `AUROC = 1.0000`，但**不交调优** `TaskArith λ*=0.50`（`35.66`）重合 `NaiveAvg`（`35.67`）并与 `TSV_ETF_Polar`（`34.92`，`p_2 = 0.375`，KILL）打平 | `exp_u4_real_concept_programming.json`（`eeb3e014dcb6669b48bcf768aa9e93623a5c3fef8c3c6bd992b55a1f9fef5503`） |

### 4.1 `U1` — 方向 A：对称中心匹配律、全局平移适用范围与径向不可能性

**实验设计：** 同时评估 `5L ReLU MLP`（`[32,32,32,32,32,1], bias=False`）与 `Pre-RMSNorm ResMLP`（`d=32, 3 blocks`）在**七类核心噪声机制**（`R2H_Mult` [逐样本 $\mathbb{R}_{>0}$]、`R2H_Skew` [逐样本 $\mathbb{R}_{>0}$，非零中位数以区分 `sign_zero` 与 `median_sign`]、`Shift_c1.5` 与 `AsymBias_0.5` [逐样本 $\mathbb{R}_{>0}$ $\times$ 全局常数平移 $-1.5 / +0.5$]、`AddShift_Mono` [全局严格增函数 $\exp(0.8\operatorname{clip}(f_1)) + 1.5$]、`PhaseRot_SO2` [逐样本 $SO(2)\times\mathbb{R}_{>0}^2$，增设观测全部 4 列 `[ya0,ya1,yb0,yb1]` 的 **4D 多输出连续对手 `mse_4d` 与 `huber_4d`** 并列 1 列基线] 以及 `Cyclic_Wrap2pi` [逐样本 $2\pi\mathbb{Z}$ 环绕]）与**七组监督分支**（`sign_zero`、`median_sign`、`pairwise_rank`、`angular_sector_1bit` 手性、`cyclic_parity_1bit`、`mse`、`huber_adapt_mad`）的交叉矩阵，外加 `5L ReLU MLP` 上两个靶向范围探测机制：**`PerSampleShift`**（$y = \alpha_{\text{nuis}} f_1 + c(x_\perp)$，含真实逐样本干扰平移 $c(x_\perp) = 2.5(0.8 v_0 - 1.1 v_1)$）与 **`NoisyFace_10pct`**（乘性 `R2H_Mult` 外加洁净信号零面附近经验 `9.85%` 的随机标签翻转），以及 **`R3_Radial_Mult`** 不可能性对照（`sign_zero`、`median_sign`、`pure_core_RMSNorm` 对比洁净 `radial_threshold_1bit` 与未归一化核心）。

**已锁定 CORROBORATE / KILL 门控：** 若全部典型对称群在其匹配的 1-bit 商上均达成 `ov_U0 >= 0.95` 与 `nuisLeak <= 0.05`，且在严格双侧 $p_2 < 0.005$ 下击败连续与失配对手（包括 `median_sign` 在 `Shift_c1.5` 与 `AsymBias_0.5` 上实现 $\ge +0.15$ `ov_U0` 提升及 $\ge 3\times$ 更低 `nuisLeak`），同时 `R3_Radial_Mult` 将 `sign_zero` 与 `pure_core_RMSNorm` 锁定在 `[0.47, 0.53]` 内且洁净 `radial_threshold_1bit >= 0.85`，则判定 `CORROBORATED`。若任一典型群未达 `ov_U0 >= 0.85` 或未能击败 `mse`/`huber_adapt_mad`（$p_2 \ge 0.05$），或径向不可能性对照超过 `0.56`，则判定 `REFUTED`。

**`N = 10` 实测结果 —— 裁决：`PARTIAL`（`0` KILL，`5/6` 主检查通过，`2,171.43 s`，`max_jb_tr = 0.5230`，`max_jb_va = 0.5335`）：**

表 4.1a 报告 `5L ReLU MLP`（`bias = False`）上完整的 `9 × 7`（`+ 4D` 对手）矩阵（`ov_U0 / nuisLeak / FR_Bnew`，10 种子均值）：

| 噪声机制 | `sign_zero` | `median_sign` | `pairwise_rank` | `angular_sector` | `cyclic_parity` | `mse` *（SO2 上含 4D）* | `huber_adapt` *（SO2 上含 4D）* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R2H_Mult`**（逐样本 $\mathbb{R}_{>0}$） | **`0.983/0.023/0.856`** | `0.984/0.023/0.856` | `0.979/0.115/0.858` | `0.845/0.042/0.763` | `0.386/0.073/0.652` | `0.436/0.139/0.683` | `0.694/0.145/0.792` |
| **`R2H_Skew`**（$\mathbb{R}_{>0}$，非 0 中位） | **`0.952/0.033/0.787`** | `0.881/0.090/0.794` | `0.781/0.141/0.832` | `0.857/0.064/0.775` | `0.255/0.080/0.607` | `0.423/0.143/0.644` | `0.661/0.145/0.761` |
| **`Shift_c1.5`**（$\mathbb{R}_{>0} \times$ 全局 $-1.5$） | `0.692/0.186/0.748` | **`0.984/0.023/0.856`** | `0.890/0.146/0.873` | `0.765/0.122/0.763` | `0.125/0.233/0.581` | `0.626/0.132/0.739` | `0.708/0.144/0.775` |
| **`AsymBias_0.5`**（$\mathbb{R}_{>0} \times$ 全局 $+0.5$） | `0.742/0.148/0.799` | **`0.984/0.023/0.856`** | `0.890/0.146/0.873` | `0.742/0.089/0.768` | `0.366/0.171/0.630` | `0.631/0.143/0.752` | `0.717/0.152/0.797` |
| **`AddShift_Mono`**（全局 $\operatorname{Diff}^+$） | `0.124/0.063/0.549` | `0.983/0.024/0.854` | **`0.996/0.009/0.901`** | `0.800/0.030/0.753` | `0.887/0.040/0.764` | `0.840/0.037/0.756` | `0.910/0.040/0.755` |
| **`PhaseRot_SO2`**（$SO(2)\times\mathbb{R}_{>0}^2$） | `0.124/0.059/0.554` | `0.123/0.064/0.554` | `0.103/0.107/0.564` | **`0.985/0.023/0.858`** | `0.133/0.064/0.570` | `0.116/0.116/0.562` *（4D：**`0.116/0.125/0.556`**）* | `0.106/0.112/0.567` *（4D：**`0.103/0.145/0.567`**）* |
| **`Cyclic_Wrap2pi`**（逐样本 $2\pi\mathbb{Z}$） | `0.310/0.321/0.615` | `0.306/0.322/0.618` | `0.588/0.517/0.663` | `0.682/0.229/0.734` | **`0.983/0.023/0.856`** | `0.232/0.507/0.608` | `0.241/0.505/0.607` |
| **`PerSampleShift`**（$c(x_\perp)$ 范围探针） | `0.464/0.294/0.738` | `0.451/0.297/0.744` | `0.497/0.332/0.803` | `0.576/0.241/0.734` | `0.122/0.062/0.564` | `0.458/0.246/0.753` | `0.471/0.276/0.777` |
| **`NoisyFace_10pct`**（`9.85%` 零面翻转） | **`0.964/0.037/0.825`** | `0.964/0.035/0.826` | `0.932/0.117/0.839` | `0.825/0.066/0.770` | `0.313/0.080/0.640` | `0.435/0.132/0.671` | `0.698/0.143/0.794` |

表 4.1b 报告**完整的 `5 × 7`（+ 4D `PhaseRot_SO2`）`Pre-RMSNorm ResMLP` 复现**（含全部非对角对手，揭示在无噪 `AddShift_Mono` 上 ResMLP 平滑基线可逼近 1-bit 商）：

| ResMLP 噪声机制 | `sign_zero` | `median_sign` | `pairwise_rank` | `angular_sector` | `cyclic_parity` | `mse` *（SO2 上含 4D）* | `huber_adapt` *（SO2 上含 4D）* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R2H_Mult`** | **`0.988/0.026/0.903`** | `0.990/0.030/0.907` | `0.990/0.083/0.909` | `0.937/0.039/0.881` | `0.598/0.083/0.835` | `0.682/0.123/0.865` | `0.740/0.134/0.887` |
| **`Shift_c1.5`** | `0.739/0.133/0.885` | **`0.989/0.028/0.907`** | `0.992/0.085/0.915` | `0.816/0.110/0.887` | `0.301/0.150/0.770` | `0.795/0.142/0.900` | `0.753/0.181/0.922` |
| **`AddShift_Mono`** | `0.133/0.062/0.625` | `0.989/0.027/0.907` | **`0.997/0.013/0.930`** | `0.913/0.033/0.874` | `0.980/0.028/0.899` | `0.934/0.033/0.903` | `0.995/0.016/0.925` |
| **`PhaseRot_SO2`** | `0.148/0.059/0.639` | `0.131/0.063/0.653` | `0.103/0.141/0.676` | **`0.991/0.026/0.908`** | `0.139/0.065/0.650` | `0.096/0.115/0.628` *（4D：**`0.093/0.128/0.627`**）* | `0.140/0.157/0.686` *（4D：**`0.167/0.204/0.695`**）* |
| **`Cyclic_Wrap2pi`** | `0.398/0.305/0.773` | `0.407/0.309/0.775` | `0.674/0.494/0.847` | `0.719/0.206/0.874` | **`0.988/0.026/0.903`** | `0.215/0.414/0.741` | `0.231/0.411/0.728` |

- **关键统计与范围发现（$N = 10$，严格双侧 $p_2$ + Holm–Bonferroni 下界披露）：**
  1. *核心对称匹配与 4D `PhaseRot_SO2` 对照：* 全部 5/5 主匹配子检查均于 $p_2 \le 0.00391$ 通过（`R2H_Mult` 中 `sign_zero` 较 `pairwise_rank` 削减 `nuisLeak` `5.0×`，并击败 `mse`/`huber` 达 `+0.5477/+0.2894`，$p_2 = 0.00195$；`R2H_Skew` 将 `sign_zero` 与 `median_sign` 分离 `+0.0716 ov`，$p_2 = 0.00391$；`Shift_c1.5`/`AsymBias_0.5` 中 `median_sign` 挽救 `sign_zero` 达 `+0.2917/+0.2423`，`nuisLeak` 降低 `8.0×/6.4×`，$p_2 = 0.00195$）。向 `PhaseRot_SO2` 上的连续对手提供**全部 4 列观测 `[ya0,ya1,yb0,yb1]`** 彻底排除了 4D 对比 1D 的信息混杂：`angular_sector_1bit` 手性在 **`5L MLP`**（`0.9848` 对比 `0.1159 / 0.1026`，`+0.8689 / +0.8821`，$p_2 = 0.00195$，`10/10`）与 **`ResMLP`**（`0.9905` 对比 `0.0931 / 0.1674`，`+0.8974 / +0.8231`，$p_2 = 0.00195$，`10/10`）上仍全面碾压 `mse_4d` 与 `huber_4d`。
  2. *精确代数商健全性检查披露与非平凡 `NoisyFace_10pct` 验证：* 由于精确对称作商在匹配种子上复现完全相同的二值标签向量 $\mathbf{1}[f_1 > 0]$，对角配对（`Shift_c1.5` 对比 `AsymBias_0.5` 上的 `median_sign`/`pairwise_rank`，以及 `R2H_Mult` `sign_zero` 对比 `Cyclic_Wrap2pi` `cyclic_parity`）在代数构造上逐比特相等（充当精确不变性健全性检查，而非独立学习样本）。尤为关键的是，**`NoisyFace_10pct`**（其中匹配 1-bit 商自身在零面附近承受 `9.85%` 的经验翻转）证实 `sign_zero`（`0.9642/0.0365`）**仍**击败 `mse`（`+0.5290`，$p_2 = 0.00195$）、`huber`（`+0.2660`，$p_2 = 0.00195$）以及 `pairwise_rank` 的 `nuisLeak`（`-0.0809`，$p_2 = 0.00195$），同时与 `median_sign`（`0.9637/0.0354`）打平。
  3. *全局平移适用范围确认（`PerSampleShift`）与无噪 ResMLP 上的非唯一性：* 在真实逐样本干扰平移 $c(x_\perp)$ 下，`median_sign` 坍塌至 `0.4514/0.2973`（较全局 `Shift_c1.5` `-0.5327 ov`、`+0.2741 nuisLeak`，$p_2 = 0.00195$），且 `pairwise_rank` 泄漏至 `0.4965/0.3316`（较 `AddShift_Mono` `+0.3222 nuisLeak`，$p_2 = 0.00195$），确认了定理 U1(3) 的精确全局平移适用范围。在无噪 `AddShift_Mono` 上，`median_sign`（`0.983/0.989`）几乎追平 `pairwise_rank`（`0.996/0.997`）；在 ResMLP 上，`huber` 达 `0.995`，而 `Shift_c1.5` 上的 `pairwise_rank`（`0.992`，`nuisLeak=0.085`）在 `ov_U0` 上略微超过 `median_sign`（`0.989`，`nuisLeak=0.028`）。
  4. *径向不可能性对照与诚实 `PARTIAL` 机制（`5/6` 子检查）：* 两项构造级不可能性检查（`sign_zero_mult = 0.5037 ± 0.0126`，全 1 商标签；`pure_core_RMSNorm = 0.5027 ± 0.0134`，确定性范数擦除；对比 `pure_core_unnorm = 0.9580 ± 0.0058`）在双架构上均精确落在 `50%`，而乘性径向目标上非不变的 `median_sign` 则通过泄漏经验尺度分布达到 `0.6106 ± 0.0095`（MLP）/ `0.6366 ± 0.0099`（ResMLP）。唯一未过门控项（`radial_impossibility_control: False`）为**无偏置（`bias = False`）`5L ReLU MLP`** 上的洁净无缩放 `radial_threshold_1bit`（`0.7976 ± 0.0084 < 0.85`），对比 `Pre-RMSNorm ResMLP` 的 **`0.9269 ± 0.0091`**，揭示出一条真实几何边界：无偏置齐次 ReLU MLP（$f(\lambda x) = \lambda f(x)$）形成过原点的锥面，缺少显式偏置或残差范数调制时无法洁净分离各向同性球面 $\{\|z\|_2^2 = \tau\}$。
  5. *Holm–Bonferroni 多重检验下界：* 在 $N = 10$ 下，精确最小可达双侧 Wilcoxon p 值为 $p_{2,\min} = 2/2^{10} = 0.001953$。将 `U1` 内全部 $m = 86$ 项配对检验合并施加了数学 Holm 下界 $86 \times 0.001953 = 0.1680$，故 $N = 10$ 时 `0/86` 项检验可达成 $p_{\text{holm}} < 0.05$（导致脚本在 $p_{\text{holm}} < 0.01$ 下的严格 `audit_closure_checks` 布尔值显示为 `False`，尽管每项核心 `U1` 对比均触及精确 `10/10` 种子下界 $p_2 = 0.00195$）。

![图 2：对称中心匹配律 9x7 热图（含 PerSampleShift 与 NoisyFace_10pct）、4D PhaseRot 干扰对比与径向不可能性](figures/fig2_u1_symmetry_center_matching.png)

### 4.2 `U2` — 方向 B：`ETF 轮廓核心 ⊕ 对齐残差草稿本` 突破 `P5b` 8 护城河壁垒与真实 `G=6` Procrustes 对齐

**实验设计：** 在**洁净**与**活跃干扰（`3×4D` Depth-2 菱形护城河干扰）**两种机制下精确复现 Part 2 `P5b` 的高秩 8 护城河 `DiamondMoat-D2` 测试床（`d_in=32, r=16`，8 道护城河，`d_hid=64`，`5L ReLU MLP`，严格三方不交 `40,000 / 400 / 4,000`，`G9 src >= 0.80`，`JB <= 0.55`，每单元 `N = 10` 种子）。将 `ETF_Outline_Plus_Scratchpad`（`MultiModelOutlineScratchpad`：对极 `W_core^ETF` [`d_outline=32`, $\kappa_2=1.000, \mu_{\text{dead}}=0$] $\oplus$ 闭式残差化 MAXVAR-CCA 汇聚旁路 `r_res=32`, `w2_svd_rank=24`，总计 `64` 维，零真实数据）与 `Unaligned_Scratchpad`（`aligned=False` Haar $O(r_1)$ 框架旋转消融）、`SingleCut_RepCore_Distill`（Part 2 `P5b` 基线）、`PurifyCore_k1`、`B1_only_k2`、同口径 **`ETF_SingleModel_M1`**（`compile_multimodel_outline_scratchpad([src_models[0]], ...)` 的精确 `M = 1` 路径）、`PurifyCore_k2`（联合训练上界）以及 `Scratch`（原始 `32` 维输入上的未训练读出，因 `d_f = 32` 无法与 `64` 维参考头作范数匹配故采用标准 Kaiming $\sqrt{2/\text{fan\_out}}$ 范数；所有 `64` 维冻结主干分支共享 `< 5e-8` 的精确全张量范数匹配）进行对比。配套 **`U2-B`** 执行**真实的 `G = 6` 多代重提取 + Procrustes 循环**（`N = 10`, `d_in=32, r=4, d_hid=64`）：在每一代 $g = 0 \to \dots \to 5$ 上，全新的 $M = 3$ 个子模型在全新独立的任务/数据/干扰上训练（由编译出的 ETF 轮廓热启动），经由 `grassmann_proj_mean` 重新提取 $\widehat{U}_0^{(g+1)}$（**零**真值 $U_0$、**零**注入已知 $Q$！），并计算真实正交 Procrustes 对齐 $Q_g^* = \text{procrustes\_align\_frame}(\widehat{U}_0^{(g)}, \widehat{U}_0^{(g+1)})$，测量真实残差分支漂移相对定理 U3(3) 解析界 $\sqrt{r_1}\,\delta_{\text{sub}}$ 的比值及冻结第 0 代读出精度（`FR_res` 与 `FR_full`）。

**已锁定 CORROBORATE / KILL 门控：** 若在**洁净与干扰双单元**上 `ETF_Outline_Plus_Scratchpad` 均于 $p_2 < 0.01$ 下击败 `SingleCut_RepCore_Distill`（$\ge +4.0\%$）、`Unaligned_Scratchpad`（$\ge +6.0\%$）、`PurifyCore_k1`（$\ge +1.5\%$）、`B1_only_k2`（洁净 $\ge +1.5\%$ / 干扰 $\ge +3.0\%$）及 `Scratch`（$\ge +9.0\%$），**并且**真实 `U2-B` 对齐后 `G=6` 残差漂移显著优于未对齐（$p_2 < 0.01$），同时保持冻结第 0 代残差分支 `FR_res` 并满足定理 U3(3) 上界，则判定 `CORROBORATED`。若在任一单元未能击败 `PurifyCore_k1`、`B1_only_k2`、`SingleCut_RepCore_Distill` 或 `Unaligned_Scratchpad`（$p_2 \ge 0.05$），或真实 `U2-B` Procrustes 未能阻止残差坍塌，则判定 `REFUTED`。

**`N = 10` 实测结果 —— 裁决：**`CORROBORATED`**（`0` KILL，`3/3` 子检查全通过，Holm **`17/17 < 0.05` [`p_holm = 0.03320`]**，`531.23 s`，`max_norm_rel_err = 4.68 × 10^{-8}`）：**

表 4.2a 给出**洁净**（`G9 src = 0.8142`，`max_jb_va = 0.5253`）与**活跃干扰**（`G9 src = 0.8049`，`max_jb_va = 0.5195`）双单元 8 护城河 `DiamondMoat-D2` 上全部八个分支的冻结核心（`FR`）精度（第一层 ETF 轮廓满足 `ov_U0 ≈ 0.998`，$\kappa_2 \equiv 1.000$，$\mu_{\text{dead}} \equiv 0.0$）：

| 方法（`64` 维冻结主干范数匹配 `< 5e-8`；`Scratch` `32` 维原始） | 洁净 `FR`（`mean ± sd`） | $\Delta$（`ETF+SP − Arm`） | 洁净 $p_2$ / $p_{\text{holm}}$（胜场） | 干扰 `FR`（`mean ± sd`） | $\Delta$（`ETF+SP − Arm`） | 干扰 $p_2$ / $p_{\text{holm}}$（胜场） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ETF_Outline_Plus_Scratchpad`（定理 U3，$M=3$，零数据）** | **`0.7127 ± 0.0112`** | — | — | **`0.7041 ± 0.0167`** | — | — |
| `Unaligned_Scratchpad`（Haar $O(r_1)$ 消融） | `0.6026 ± 0.0130` | **`+11.01%`** | `0.00195` / `0.0332`（`10/10`） | `0.6064 ± 0.0136` | **`+9.77%`** | `0.00195` / `0.0332`（`10/10`） |
| `SingleCut_RepCore_Distill`（Part 2 `P5b` 基线） | `0.6265 ± 0.0226` | **`+8.62%`** | `0.00195` / `0.0332`（`10/10`） | `0.5860 ± 0.0238` | **`+11.82%`** | `0.00195` / `0.0332`（`10/10`） |
| `PurifyCore_k1`（仅第一层上界参考） | `0.6791 ± 0.0107` | **`+3.36%`** | `0.00195` / `0.0332`（`10/10`） | `0.6825 ± 0.0102` | **`+2.17%`** | `0.00586` / `0.0332`（`9/10`） |
| `B1_only_k2`（单源 Depth-2 主干） | `0.6855 ± 0.0221` | **`+2.71%`** | `0.00586` / `0.0332`（`9/10`） | `0.6407 ± 0.0161` | **`+6.34%`** | `0.00195` / `0.0332`（`10/10`） |
| `ETF_SingleModel_M1`（精确 $M = 1$ 编译器路径） | `0.6722 ± 0.0226` | **`+4.05%`** | `0.00391` / `0.0332`（`9/10`） | `0.6120 ± 0.0129` | **`+9.21%`** | `0.00195` / `0.0332`（`10/10`） |
| `Scratch`（`32` 维原始输入，Kaiming $\sqrt{2/\text{fan\_out}}$ 范数） | `0.5660 ± 0.0098` | **`+14.67%`** | `0.00195` / `0.0332`（`10/10`） | `0.5664 ± 0.0139` | **`+13.78%`** | `0.00195` / `0.0332`（`10/10`） |
| *`PurifyCore_k2`（联合训练神谕上界）* | *`0.7862 ± 0.0321`* | *`-7.35%`* | *`0.00195` / `0.0332`（`0/10`）* | *`0.7907 ± 0.0325`* | *`-8.66%`* | *`0.00195` / `0.0332`（`0/10`）* |

- **突破 `P5b` 8 护城河壁垒并验证多模型汇聚与对齐：** `ETF_Outline_Plus_Scratchpad` 在**洁净**（`0.7127` vs `SingleCut 0.6265`，`+8.62%`）与**活跃干扰**（`0.7041` vs `SingleCut 0.5860`，`+11.82%`）双场景均决定性突破 Part 2 `P5b` 壁垒，击败包括同口径 **`ETF_SingleModel_M1`**（洁净 `+4.05%`，干扰 `+9.21%`，证实多模型残差 CCA 汇聚强力抑制了单模型 Depth-2 干扰！）在内的全部六个对照——且每一项对比均通过 Holm–Bonferroni 校正（$p_{\text{holm}} = 0.0332 < 0.05$）。破坏 ETF 坐标对齐（`Unaligned_Scratchpad`）虽保留相同第一层权重范数与投影算子，仍导致精度暴跌 **`-11.01%`**（洁净）与 **`-9.77%`**（干扰）——直接验证定理 U3(3)。
- **真实 `U2-B`（`G = 6` 重提取 + 正交 Procrustes 循环，`max_jb_va = 0.5133`）：** 跨越 `10` 种子 × `6` 代真实重训练与 `grassmann_proj_mean` 重提取（零真值 $U_0$、零注入 $Q$），真实概念重叠度稳守 `ov_u0_true = [0.9969..0.9969]`（`dsub_dir_g6 = 0.1785`，`dsub_chain_g6 = 0.1785`，`dsub_sin_g6 = 0.1154`）。**Procrustes 对齐将 $g = 6$ 残差分支漂移抑制在 `0.1733`，对比未对齐 `1.4367`**（`-1.2635`，$p_2 = 0.00195$，$p_{\text{holm}} = 0.0332$，`10/10`），遵守定理 U3(3) 的解析非循环坐标漂移界，最大实测/上界比值为 **`0.0075 <= 1.0`**。关键在于，冻结第 0 代残差分支精度 `FR_res` 在对齐下由 $g = 0$ 的 `0.7570` 稳健保持至 $g = 6$ 的 **`0.7599`**，而未对齐则坍塌至 **`0.4766`**（**`+28.33%`**，$p_2 = 0.00195$，$p_{\text{holm}} = 0.0332$，`10/10`）。与定理 U3(1) 的旋转范围限定完全一致，未对齐的第一层轮廓半边 `h_core` 随重提取旋转（`aligned_core_drift_g6 = 1.1705`），故连接完整拼接 `[h_core; h_res]` 的固定第 0 代读出头从 `0.8163` 降至对齐 `0.6387` 对比未对齐 `0.4744`（`+16.43%`，$p_{\text{holm}} = 0.0332$）。*（独立的注入已知 $Q$ 的 float32 精度健全性测试已干净隔离为 `algebraic_rotation_unit_check`：对齐最大漂移 `2.71 × 10^{-7}` 对比未对齐 `0.9270`，位于 `U2-B` 门控之外。）*

![图 4：洁净与活跃干扰下突破 8 护城河 DiamondMoat-D2 壁垒与真实 G=6 Procrustes 对齐](figures/fig4_u2_outline_scratchpad_wall_breaker.png)

### 4.3 `U3` — 可修复 `PARTIAL` 项的靶向闭环（`U3a` V8 Stiefel VJP 与 `U3b` Part 3 披露 #1–#2）

**实验设计：**
- **`U3a`（闭环 Part 1 `V8` —— 预算与方法分离及总体采样下界）：** 在 `SmallMLP([d,d,d,64], activation="gelu", bias=False)`（`d ∈ {32, 64, 128}`，`float64`，全部 `N = 10` 种子！）上将推论 U3.1 `Output-PCA Hutch++ Stiefel K = 32`（`independent_sketch=True`）与**预算匹配的 `Haar_Stiefel_K32`** 及 **`Haar_Stiefel_K16`** 正面对决。显式同时记录：(i) **同探针输出草图相对误差**（相对相同 `M = 256` 探针上的精确 `compute_m4_module`，分离输出草图方差），以及 (ii) **总体参考相对误差**（相对 `M_pop = 8,192` 探针，揭示 `M = 256` 输入采样下界）。同时执行 `d=32..1024`（`float32`）CUDA 扩展性、`d=32..512` CPU 扩展性、至 `d=512` 的 Hutch++ $\kappa_2$ 误差及全部 6 个 CUDA 宽度上 `D_WH` 的 10 次 bootstrap 95% CI。
- **`U3b`（闭环 Part 3 披露 #1 与 #2 + Bugfix #2）：** (i) 在严格三方不交的洁净 `X_few`（`n_few=500`, `N=10`, `max_norm_rel_err < 1e-6`）上复核 `P4(4a)`（`ETF` 对比 `ZeroPad_RankR`、`HalfCone`、`HeavyTail`、`Scratch`）以及应用 Bugfix #2 精确零核心边界 $(\sqrt{2}, 2-1/r)$ 后的 `P6(6a)`，经由 10,000 次 `seed_stratified_perm_spearman` 同时报告 6 点 $\rho_{\text{6pt}}$ 及**非构造 4 点 $\rho_{\text{4pt}}$**（剔除构造的 Oracle 与零核心端点）；(ii) 严格匹配 `d_aux = 4` 的 Leap-4 锚点检验（`R2H_NuisMod_Heavy` 下 `1Bit_Aligned_4D` 对比 `Clean_MSE_4D`、`Corrupt_MSE_4D`、`Corrupt_Huber_4D` [固定 $\delta = 1.0$，对齐 Part 3 `P3`]、`WrongBasin_4D` 与 `Scratch`，`N=10`，附套件内 Holm–Bonferroni 校正）。

**已锁定 CORROBORATE / KILL 门控：** `U3a` 要求 **`F_NL` 与 `D_WH` 二者**的最大同探针平均相对误差 `< 5.0%`（且 `E_bend`/`r_bend` 上亦 `< 5.0%`），`d=1024` CUDA 耗时 `< 120 ms`，至 `d=512` 的 Hutch++ $\kappa_2 \le 5.0\%$，且 6/6 `D_WH` 95% CI 下界 $\ge 1.0$。`U3b` 要求严格在 `X_few` 上 `ETF` 击败 `ZeroPad_RankR`（$\ge +8\%$）、`HalfCone`（$\ge +5\%$）、`Scratch`（$\ge +25\%$）与 `HeavyTail`（$p_2 < 0.01$），Bugfix #2 复合相关 $\rho \ge +0.90$（$p_2 < 0.001$），且匹配 `d_aux=4` 的 `1Bit_Aligned_4D` 击败 `Corrupt_MSE_4D`（`va` $\ge +15\%$，`ov_warm` $\ge +0.30$）与 `Corrupt_Huber_4D`（`ov_warm` $\ge +0.15$ 且 `va` $p_2 < 0.05$）。

**`N = 10` 实测结果 —— 裁决：**`CORROBORATED`**（`0` KILL，`U3a = CORROBORATED` [`5/5`, `15.48 s`] 且 `U3b = CORROBORATED` [`3/3`, `265.85 s`, `max_norm_rel_err = 6.93 × 10^{-9}`]）：**

- **`U3a` — 闭环 Part 1 `V8`（预算与方法分离 + `M_pop = 8,192` 下界，`d_out = 64`，`N = 10`）：**

  | 宽度 $d$ | `Haar-16` `F_NL` | `Haar-32` `F_NL` | **推论 U3.1 `PCA-32`** `F_NL` / `D_WH` / `E_bend` / `r_bend` | 纯方法增益（`H32 → PCA32` `F_NL`, $p_2$ / $p_{\text{holm}}$） | `Pop-8192` `F_NL`（`Ex256` / `PCA32`） | CUDA `m4_ms`（`D_WH` 95% CI 下界） |
  | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `32` | `6.15%` | `4.92%` | **`0.70% / 0.18% / 0.77% / 0.15%`** | **`7.04×`**（`0.00195` / `0.0469`） | `11.23% / 11.00%` | `25.33 ms`（`1.248 ≥ 1.0`） |
  | `64` | `6.84%` | `3.54%` | **`1.83% / 0.48% / 1.32% / 0.40%`** | `1.93×`（`0.193` / `1.00`；`r_bend` `p_holm=0.0469`） | `11.45% / 11.34%` | `30.11 ms`（`1.251 ≥ 1.0`） |
  | `128` | `5.85%` | `4.51%` | **`2.41% / 0.81% / 2.24% / 1.18%`** | **`1.87×`**（`0.0488` / `0.732`；`r_bend p_2=0.0488`） | `7.99% / 10.22%` | `19.45 ms`（`1.240 ≥ 1.0`） |
  | `256`/`512`/`1024` | *（CUDA 扩展性）* | `κ₂` 误差 `2.31% / 1.29%` | CUDA 斜率 `0.680` · CPU 斜率 `1.226` | — | — | `21.74 / 42.04 /` **`73.71 ms`**（`1.245 / 1.242 / 1.255`） |

  分离探针预算（`K = 16 → 32`，`1.25×–1.93×`）与推论 U3.1 的 Output-PCA 方法（`Haar-32 → PCA-32`，`F_NL` 上 **`1.87×–7.04×`**，`d=32` `D_WH` 上 **`4.86×`**，`r_bend` 最高 `9.44×`）证明该方法在预算翻倍之外仍带来显著方差缩减——将每一项同探针（`M = 256`）输出草图误差严格压制在 `< 2.5%`（对比 `5.0%` 门控），同时 `d = 1024` 中位耗时为 **`73.71 ms`**（`[70.86, 74.77] ms < 120 ms`），Hutch++ $\kappa_2$ 最大误差为 `2.31% <= 5.0%`，且 **6/6** 的 `D_WH` 95% CI 下界位于 `[1.240, 1.255] >= 1.0`。尤为关键的是，**`M_pop = 8,192`** 审计表明即便对精确 `compute_m4_module`，`M = 256` 探针上的有限探针输入采样误差仍达 `7.99%–11.45%`（`PCA-32`：`F_NL` 上 `10.22%–11.34%`，`D_WH` 上 `2.61%–2.91%`），故输出草图噪声完全处于次要地位；若需 `< 5%` 的*总体* `F_NL` 精度应将 `n_probes` 提升至 `>= 1024`。**Part 1 `V8` 正式闭环！**

- **`U3b` — 闭环 Part 3 披露 #1 与 #2 + Bugfix #2（Holm `13/14 < 0.05` [`p_holm = 0.02734`]）：**
  1. *不交 `X_few` `P4(4a)`（`n_few = 500`, `N = 10`）：* **`ETF = 0.9596 ± 0.0069`** 在 **`10/10` 种子**上全面击败 `HeavyTail`（`0.9441 ± 0.0084`，`+1.56%`）、`HalfCone`（`0.8819 ± 0.0261`，`+7.77%`）、`ZeroPad_RankR`（`0.8240 ± 0.0082`，`+13.56%`）与 `Scratch`（`0.5636 ± 0.0145`，`+39.60%`）（均 $p_2 = 0.00195$，$p_{\text{holm}} = 0.02734$）。
  2. *不交 `X_few` `P6(6a)` + Bugfix #2（同时报告 6 点与非构造 4 点 $\rho$）：* 横跨四个非构造的已训练工作点（`Window_ProjMean_ETF FR = 0.9167`、`Window_ProjMean_Proj 0.9172`、`Window_SVD_NaiveAvg_Raw 0.5884`、`Outside_Lazy_ETF 0.5082`），10,000 次种子分层 Spearman 达 **`ρ_4pt = +0.9036`**（`mean_within_rho = +0.8800`，$p_2 = 0.00010$）；纳入两个构造端点（`Oracle_ETF FR = 0.9602` 及构造上命中 Bugfix #2 边界 `δ_sub = 1.4142`、`δ_cone = 1.7500` 的 `Outside_WDCollapse_ETF FR = 0.5000`）则得 **`ρ_6pt = +0.9534`**（`mean_within_rho = +0.9600`，$p_2 = 0.00010$）。
  3. *匹配 `d_aux = 4` Leap-4 锚点（`R2H_NuisMod_Heavy`, `N = 10`, Huber 固定 $\delta = 1.0$）：* **`1Bit_Aligned_4D`**（`va = 0.8525 ± 0.0134`，`ov_warm = 0.9968 ± 0.0006`，`ov_ft = 0.9955`）全面击败 `Clean_MSE_4D`（`va = 0.7984 ± 0.0129`，`+5.41%`，$p_{\text{holm}} = 0.02734$，`10/10`）、`Corrupt_Huber_4D`（`va = 0.8157 ± 0.0256`，`+3.69%`，$p_2 = 0.00586$，$p_{\text{holm}} = 0.02734$，`9/10`；`ov_warm = 0.6896 ± 0.0417`，`+0.3072`，$p_{\text{holm}} = 0.02734$，`10/10`）、`Corrupt_MSE_4D`（`va = 0.5621 ± 0.0501`，`+29.04%`，$p_{\text{holm}} = 0.02734$；`ov_warm = 0.5469`，`+0.4499`，$p_{\text{holm}} = 0.02734$）、`WrongBasin_4D`（`va = 0.4958`，`ov_warm = 0.0005`）与 `Scratch`（`va = 0.4963`，`ov_warm = 0.1279`）。**Part 3 披露 #1 与 #2 正式双双闭环！**

![图 6：Output-PCA Hutch++ Stiefel VJP 预算与方法分离闭环 V8 及 Part 3 披露 #1 和 #2 闭环](figures/fig6_u3_vjp_scalability_and_closures.png)

### 4.4 `U4` — 端到端真实数据概念级权重空间编程（诚实 Tier-2 证伪边界）

**实验设计：**
- **`U4a`（真实 Fashion-MNIST [110] `ConceptProgram`，`N = 10`）：** 严格仅在源类 `{0:T-shirt, 1:Trouser, 2:Pullover, 4:Coat}`（`24,000` 张训练图像；已核验 PCA 拟合中含 **`0` 张目标类 `{3:Dress, 6:Shirt}` 与 `0` 张鞋类 `{5,7,9}` 图像**，解释方差 `85.95%`）上拟合**源类专用 32 维 PCA** $\to$ 迁移至未见目标类 `{3:Dress, 6:Shirt}`（`n_few = 32`，`2,000` 测试样本，`max_norm_rel_err = 5.28 × 10^{-9}`）。评估两种受污染源分布机制：`FMNIST_R2H_Mult`（$y = \alpha_{\text{nuis}}\xi_{\text{heavy}} b_\pm \to$ 匹配 `sign_zero`，**非退化失配 1-bit** `shifted_sign_zero_1.5` [`p+ = 0.285`]）与 `FMNIST_AddShift_Pos`（$y = \alpha_{\text{nuis}}\xi_{\text{heavy}} b_\pm + 2.5 \to$ 匹配 `median_sign`，**非退化失配 1-bit** `quantile_80` [`p+ = 0.200`]）。执行真实流水线 **`ConceptProgram_Localized`**（使用每个种子实际定位到的 `k*` 执行 `select_onebit_quotient → instantiate → diagnose_model (D_WH) → compute_probe_cka_overlap`！）及 **`CompileProgram_ETF_k1`**（真实 `compile_program` / `GrassmannCore-ProjMean + ETF` 第一层核心，$\kappa_2 = 1.0000$），并列对比固定 `k = 2` 的 `ConceptProgram_Matched_k2`、`MSE_Cont_k2`、`Mismatched_1Bit_k2`、`Huber_Adapt_k2`、未对齐单任务 `NaiveAvg_k2` 与 `Scratch`。
- **`U4b`（真实 Tiny-Shakespeare LoRA [48] `r = 16`，`N = 10`）：** 共享 `SmallCharGPT`（`d=64, H=4, L=2, V=65`）主干并在不交切分（`LA1, LA2`、正交 `LB1`、谱替身、随机标签记忆器）上训练平衡的 `r = 16` LoRA 适配器。验证文本（`111,540` tokens）被切分为**严格不交的 `val_tune`（`0..55,770`）与 `val_eval`（`55,770..111,540`，`eval_span = 8,192`）**：`TaskArith` 缩放因子 $\lambda \in \{0.3, 0.5, 0.7, 1.0\}$ 与 `TSV_ETF_Polar` 缩放因子 $s \in \{0.5, 0.7, 0.85, 1.0\}$ 均严格在 `val_tune` 上调优并于留出 `val_eval` 上评估，同时并列未调优 `TaskArith (λ = 1.0)` 与 `NaiveAvg`。

**已锁定 CORROBORATE / KILL 门控：** `U4a` 要求双机制下 `ConceptProgram_Localized` 均击败 `Scratch`（$\ge +2.0\%, p_2 < 0.05$）、`MSE` 与非退化 `Mismatched_1Bit`（$\ge +2.5\%, p_2 < 0.01$）及 `NaiveAvg`（$p_2 < 0.05$），`Probe-CKA` 对照拒绝率 $\ge 90\%$，打乱对照 `|acc - 0.5| < 0.03`（若 `Loc` 未能在 $p_2 < 0.05$ 下击败 `MSE` 或非退化 `Mismatched_1Bit` 则触发 KILL）。`U4b` 要求 `GL(16) <= 1e-12`，谱替身 `|Z_base|` 与 `C_LoRA_subspace` 带符号 `AUROC >= 0.95`，且 `TSV_ETF_Polar_tuned` 在平均与最坏留出 PPL 上均击败 `NaiveAvg` 与**不交调优的 `TaskArith (λ*)`**（若 `TSV_tuned` 未能在 $p_2 < 0.05$ 下于平均 PPL 击败 `TA_tuned` 则触发 KILL）。

**`N = 10` 实测结果 —— 裁决：**`REFUTED`**（`2` KILL：`U4a = REFUTED` [`290.98 s`]，`U4b = REFUTED` [`157.00 s`, `3/4` 检查通过]）：**

- **`U4a` — 真实 Fashion-MNIST 源类专用 PCA `ConceptProgram`（`k* = [2,2,2,2,2,2,3,2,2,2]`，`fw_rej = 100%`，`mem_rej = 100%`，`shuf = 0.4630 ± 0.0660`）：**

  | 污染机制（匹配 vs 错阈值 1-bit） | `ConceptProgram_Localized`（`D_WH`） | `CompileProgram_ETF_k1`（`κ₂=1.0`） | `Matched_k2` | `MSE_Cont_k2`（`D_WH`, $p_2$） | `Mismatched_1Bit_k2`（`D_WH`, $p_2$） | `Huber_Adapt_k2`（$p_2$） | `NaiveAvg_k2`（$p_2$） | `Scratch`（$p_2$） |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`FMNIST_R2H_Mult`**（`sign_zero` vs `shift +1.5`, `p+=0.285`） | **`0.8427 ± 0.0291`**（`1.48`） | `0.8400 ± 0.0332` | `0.8416 ± 0.0300` | `0.7992 ± 0.0306`（`3.22`, **`0.00391`**） | `0.8459 ± 0.0278`（`1.62`, `0.910`） | `0.8370 ± 0.0183`（`0.695`） | `0.8357 ± 0.0203`（`1.000`） | `0.8234 ± 0.0220`（**`0.03711`**） |
  | **`FMNIST_AddShift_Pos`**（`median_sign` vs `q_80`, `p+=0.200`） | **`0.8427 ± 0.0291`**（`1.48`） | `0.8400 ± 0.0332` | `0.8416 ± 0.0300` | `0.8025 ± 0.0315`（`3.30`, **`0.00977`**） | `0.8467 ± 0.0225`（`1.52`, `0.922`） | `0.8384 ± 0.0178`（`0.846`） | `0.8357 ± 0.0203`（`1.000`） | `0.8234 ± 0.0220`（**`0.03711`**） |

  *诚实 `U4a` 证伪边界（`KILL: FMNIST_AddShift_Pos_Loc_vs_Mismatched_not_sig`）：* 在 100% 源类专用 PCA 隔离下，真实的 `ConceptProgram_Localized`（`0.8427`）与 `CompileProgram_ETF_k1`（`0.8400`，对比 `Scratch` `p_2 = 0.0469`）干净击败 `MSE_Cont_k2`（`+4.35% / +4.02%`，$p_2 = 0.00391 / 0.00977$；将粗糙度 `D_WH` 降低 `> 2.1×`：`1.48` 对比 `3.22 / 3.30`）与 `Scratch`（`+1.94%`，$p_2 = 0.03711$），并达成 **`100%` 鞋类与 `100%` 记忆器拒绝率**（`m = 30` Holm 下界 `0.0586`）。**然而**，将退化常值标签分支替换为非退化错阈值 1-bit 对手（`shifted_sign_zero_1.5` 与 `quantile_80`）后显现：**任何非退化二值阈值**仍能抑制重尾乘性离群点（`D_WH = 1.62 / 1.52`）并保持离散二分类图像边界（`0.8459 / 0.8467`，在 `p_2 = 0.910 / 0.922` 上与 `Loc 0.8427` 统计打平）！因此，不同于 `U1` 中的连续概念信号（其中零面失配会显著泄漏正交干扰），离散二分类图像标签只要二值量化消除了重尾尺度方差，便表现出宽阔的阈值容忍度。

- **`U4b` — 真实 Tiny-Shakespeare LoRA（`r = 16`，`SmallCharGPT`，不交 `val_tune`/`val_eval`，`N = 10`，`3/4` 检查通过）：**
  - **诊断与路由（`3/3` 通过）：** `GL(16)` 规范化在 `float64` 下的最大误差为 **`3.77 × 10^{-14}`**（`<= 1e-12`；原始因子被破坏达 `≥ 1.81×`）。谱替身 `|Z_base|` 取得带符号 **`AUROC = 1.0000`**（健康 `2.7978 ± 0.4794` 对比谱替身 `0.1884 ± 0.1627`，$p_2 = 0.000183$）。子空间路由 `C_LoRA_subspace` 在 `same_vs_orth`（`0.4142 ± 0.0311` 对比 `0.0958 ± 0.0074`，$p_2 = 0.000183$）与 `same_vs_mem`（`0.4142` 对比 `0.0741 ± 0.0082`，$p_2 = 0.000183$）上均取得带符号 **`AUROC = 1.0000`**，且同概念融合保持 `PPL_A = 13.20 ± 0.61`。
  - **留出 `val_eval` 上的平衡双域 LoRA 组合（`PPL`, 越低越优）：**

  | 模型 / 融合器（`r = 16`, `N = 10`, 不交 `val_eval`） | 域 A `PPL` | 域 B `PPL` | 平均 `PPL`（`mean ± sd`） | 最坏域 `PPL`（`mean ± sd`） | 对比 `TSV_tuned` 配对 $p_2$ / $p_{\text{holm}}$（`Mean / Worst`） |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | `Base`（未适配） | `2394.87` | `2411.38` | `2403.12 ± 515.02` | `2813.36 ± 924.92` | — |
  | `LA1` / `LB1`（单域） | `13.05` / `237.26` | `240.64` / `13.06` | `126.84` / `125.16` | `240.64` / `237.26` | — |
  | `TaskArith` 未调优（$\lambda = 1.0$） | `44.27 ± 13.65` | `61.24 ± 11.91` | `52.76 ± 7.01` | `64.37 ± 12.03` | **`0.00195` / `0.0195`**（`10/10`）/ **`0.00195` / `0.0195`** |
  | `TaskArith` **已调优**（$\lambda^* = 0.50$ [`9/10`], `0.70` [`1/10`]） | `31.95 ± 3.53` | `39.37 ± 5.22` | `35.66 ± 2.41` | `39.56 ± 4.95` | `0.375` / `1.00`（`6/10`）/ `0.695` / `1.00`（`3/10`） |
  | `NaiveAvg`（$\frac{1}{2}(\Delta W_A + \Delta W_B)$） | `32.26 ± 3.07` | `39.08 ± 5.28` | `35.67 ± 2.40` | **`39.27 ± 5.02`** | `0.375` / `1.00`（`6/10`）/ `0.557` / `1.00`（`3/10`） |
  | **`TSV_ETF_Polar` 固定（`s = 0.70`）** | `30.81 ± 3.29` | **`39.05 ± 6.25`** | `34.93 ± 2.02` | `39.56 ± 5.72` | — |
  | **`TSV_ETF_Polar` 已调优（`s* = 0.70` [`9/10`], `0.85` [`1/10`]）** | **`30.67 ± 3.36`** | `39.18 ± 6.26` | **`34.92 ± 2.02`** | `39.70 ± 5.72` | — |

  *诚实 `U4b` 证伪边界（`KILL: TSV_tuned_vs_TA_tuned_mean_not_sig`）：* 尽管 `GL(16)` 不变性、谱替身 `|Z_base|` 与 `C_LoRA_subspace` 路由全部三项门控均以 `1.0000` 通过，且 `TSV_ETF_Polar_tuned` 碾压未调优 `TaskArith (λ = 1.0)`（平均 PPL `-17.83`，$p_{\text{holm}} = 0.0195$，`10/10`），但在不交 `val_tune` 上调优 `TaskArith` 标量会选出 $\lambda^* = 0.50$（`9/10` 种子），使 `TaskArith_tuned`（`35.66`）直接重合至 `NaiveAvg`（`35.67`）并与 `TSV_ETF_Polar_tuned`（`34.92`，$\Delta = -0.74$，$p_2 = 0.375$，$p_{\text{holm}} = 1.00$）统计打平。由于 `LA1` 与 `LB1` 本身近乎正交（`C_LoRA_orth = 0.0958`），简单的标量阻尼（`λ* ≈ 0.50`）已足以消除谱过度累积 [39, 64] 而无需极分解正交化——这是一条极富启发性的 Tier-2 真实数据适用范围律！

![图 7：源类专用 PCA Fashion-MNIST 上的 ConceptProgram 与不交调优 Tiny-Shakespeare LoRA r=16](figures/fig7_u4_real_data_concept_programs.png)

---

## 5. 概念级权重空间编程（`small_matrix_rmt v1.0.0`）

`v1.0.0` 将全部三个历史库合并为一个零重复的 MIT 协议 Python/PyTorch 软件包，划分为四大清晰子包（并保留 100% 向后兼容的顶层导入及零重复薄垫片 `concept_extraction` 与 `concept_instantiation`）：

- **`small_matrix_rmt.diagnostics`：** `adapters`（`SmallMLP`、`SmallResMLP`、`SmallTransformer`、`SmallViT`、`SmallCharGPT`、`match_all_parameter_norms`）、`gauge`（定理 3a–3d）、`metrics`（$\mathcal{M}_1\text{--}\mathcal{M}_4$、$\mathcal{D}_{\text{WH}}$、`S_struct`）、`concept`（`Z_core`、`Probe-CKA`、拉回重叠度）、`lora`（定理 3f $GL(r)$ 规范化与 `C_LoRA`）以及 `scalability`（勾股型 Hutch++ 与推论 U3.1 `independent_sketch` Output-PCA Stiefel VJP）。
- **`small_matrix_rmt.extraction`：** 引擎 A（`grassmann_proj_mean`、`grassmann_spec_gram`、`free_prob_bulk_edge`）、定理 E2e（`zero_diag_off_gram_overlap`、`zero_diag_trace_gram_overlap`、`compute_transformer_pullbacks`）、引擎 B 与深度定位（`ProjectedTrunkMLP`、`adaptive_probe_sigma`、`repcore_maxvar_cca`、`repcore_proj`、`repcore_distill`、`pr_cond_repcore_localize`）以及组合算子（`compose_direct_sum_2r`、`compose_grassmann_etf`、`chordal_welch_bound`）。
- **`small_matrix_rmt.instantiation`：** 具备严格三方不交切分的原语 I–III 生成器（Bugfix #1 `n_few=0` 安全）、方向 A 对称中心匹配算子（`select_onebit_quotient`、`median_sign_1bit_target`、`pairwise_rank_1bit_loss`、`angular_sector_1bit_target` [含 `"chirality"` 模式]、`cyclic_parity_1bit_target`）、几何核心构建器（`build_geometry_core`、`compute_cone_metrics`）及精确往返缺陷度量（`compute_round_trip_defect`，含 Bugfix #2 精确 $(\sqrt{2}, 2-1/r)$ 零核心边界）。
- **`small_matrix_rmt.programming`：** 高层**概念级权重空间编程**原语——`ConceptCore`、`LayerResidualBypass`、`ResidualScratchpad`、`OutlineScratchpadModel`（支持 `aligned=True/False` 消融与 `apply_frame_rotation` 的单教师零损失分解）、`MultiModelOutlineScratchpad` / `compile_multimodel_outline_scratchpad`（定理 U3 闭式干扰静默汇聚残差旁路，同时支持 $M \ge 2$ 与 $M = 1$）、`procrustes_align_frame`（精确正交 Procrustes 对齐 $Q^* = \arg\min_{Q \in O(r)} \|Q U_{\text{new}} - U_{\text{ref}}\|_F$）、`compose_lora_tsv_polar`（$GL(r)$ 不变多适配器极分解融合）、`ConceptProgram`、`compile_program` 以及 `verify_round_trip`。
- **安全 `weights_only=True` CLI（`small-matrix-rmt`）：** 七大子命令——`diagnose`、`compare`、`instantiate`、`extract`、`compose`、`program` 与 `benchmark`——默认严格通过 `torch.load(..., weights_only=True)` 加载检查点（仅对完全受信任的旧版模块显式添加 `--unsafe-pickle`），并对 pickle 模块拒绝、文件缺失与畸形 JSON 统一输出单行可操作的 stderr 诊断并以退出码 `2` 优雅退出。

---

## 6. 面向 Part 4 的未来路线图：概念生态与集体涌现（形式化猜想 U4）

尽管 `v1.0.0` 已闭合单概念与成对组合环路（$\Theta/\mathcal{G} \leftrightarrow \mathcal{I} \leftrightarrow \mathcal{E} \leftrightarrow \oplus_{\text{ETF}}$），将权重空间编程扩展至自主多代概念库仍会引出一种全新的集体现象：**迭代概念派生有向无环图（DAG）** $A + B \to C \to \{D, E\} \to \cdots$，其中派生概念自身又作为更高阶派生的输入。

在派生深度 $g$ 处定义三个规范不变的宏观序参量：
1. **祖先回溯缺陷（Ancestor Retraction Defect）：** $\Delta_{\text{sub}}^{(g)} := \frac{1}{\sqrt{r_0}}\|\Pi_{\mathcal{S}_g^{\text{anc}}} - \Pi_{\mathcal{S}_0}\|_F \in [0, \sqrt{2}]$。
2. **容量—粗糙度态（Capacity–Roughness State）：** $(\rho_{\text{lin}}^{(g)}, k_{\text{eff}}^{(g)}, \mathcal{D}_{\text{WH}}^{(g)})$，联合刻画活跃叠加负载 $\rho_{\text{lin}}^{(g)} = K_g r / d$、`PR-CondRepCore` 定位的回路深度 $k_{\text{eff}}^{(g)}$ 及 Wiener–Hermite Dirichlet 粗糙度 $\mathcal{D}_{\text{WH}}^{(g)}$。
3. **条件残差创新比（Conditional Residual Innovation Ratio）：** $\eta_{\text{res}}^{(g)} := \|\Psi_{g\perp}\|_F^2 / \|\Psi_g\|_F^2 \in [0, 1]$。

**形式化猜想 U4（概念生态的三大集体相）。** *随着派生深度 $g$、负载 $\rho_{\text{lin}}^{(g)}$ 及非线性组合阶数的增加，迭代概念派生树将经历两次宏观相变，分隔出三个相区：*
- **相 I —— 相干涌现（可逆概念树）：** $\rho_{\text{lin}}^{(g)} \le 1$，$\mathcal{D}_{\text{WH}}^{(g)} = O(k_{\text{eff}}^{(g)})$，且锚定收缩条件 `(H-Cont)` 成立（$c_0 < \Delta_{\text{emp}} - 2\delta_{\max}$）。祖先概念 $(A, B)$ 可经由 `ETF 轮廓核心 ⊕ 对齐残差草稿本` 在后代 $(C, D, E)$ 中保持无损可寻址性（$\Delta_{\text{sub}}^{(g)} \le \varepsilon_\infty / (1-\rho_{\text{con}})$），且具备精确的 `PR-CondRepCore` 深度分辨率。
- **相 II —— 受阻派生（部分/叠加可逆性）：** $1 < \rho_{\text{lin}}^{(g)} \le \rho_{\text{crit}} \approx 2$ 或处于中等非线性混合区（$\operatorname{Leap}(\mathcal{F}_g) \in \{2, 3\}$ 且无草稿本解耦）。稀疏激活线性后代在互相关/RIP 区间内仍可经 $\ell_1$ 基追踪恢复（定理 U2a），而稠密同时派生除非通过定理 U3 解耦，否则将撞上 `0 dB` Welch 信噪比壁垒（$\operatorname{SNR} = 1/(\rho_{\text{lin}}-1)$）与单切口谱坍塌。
- **相 III —— 普适性 / 强混沌（不可逆祖先擦除）：** $\rho_{\text{lin}}^{(g)} > \rho_{\text{crit}}$、$\mathcal{D}_{\text{WH}}^{(g)} \to \infty$ 或无锚定自噬繁衍（`init = None`, $M = 1$）。祖先子空间发生不可逆混叠（$\Delta_{\text{sub}}^{(g)} \to \sqrt{2}$，`PR-CondRepCore` $Z_{\text{cond}} \to 0$），弛豫至跨不同祖先谱系不可区分的普适随机矩阵/混沌体统计分布。

**可证伪的反过度嵌套稳定化协议（Part 4 证伪目标）：**
1. **低秩权重衰减下限：** 将 $\lambda_{\text{wd}}$ 维持在 $[\lambda_{\min}, \lambda_{\max}] \subset \mathcal{W}_{\text{eff}}$ 内，以便在每一代持续收缩正交干扰能量并界定 $\mathcal{D}_{\text{WH}}^{(g)}$。
2. **锚定多代选择（`M >= M_crit` + `ETF` + Procrustes）：** 要求每个节点具备 $M \ge \lceil (1-\alpha)^{-1}\rceil$ 个独立约束子节点，将第一层重置为规范 `ETF`（$\kappa_2 \equiv 1, \mu_{\text{dead}} \equiv 0$），并对每个挂载的 `ResidualScratchpad` 施加正交 Procrustes 对齐 $Q_g^*$。
3. **`PR-CondRepCore` 树深度早停门控：** 在首次出现 $Z_{\text{cond}}(k^*+1) \le 2.0$ 或 $\Delta C(k^*+1) \le 0.03$（或残差创新比 $\eta_{\text{res}}^{(k^*+1)}$ 跌破定理 4 全主干输入旋转零分布）的层深度 $k^*$ 处终止概念树嵌套，防止盲目过度嵌套滑入相 III 混沌。

![图 8：因果顿悟动力学、多代收缩 vs 自繁衍以及猜想 U4 集体生态相区](figures/fig8_dynamics_multigen_and_ecology_roadmap.png)

---

## 7. 局限性、效度威胁与归档溯源

我们在正面结论之外着重声明六项具体适用边界：
1. **Tier-2 物理与架构边界：** Softmax 注意力冗余限制了因果 Transformer 上的单头 `HeadQK` 检测（`V2: 0.665`）；全局 `S_struct_res/trf` 在单层手术池与真实视觉记忆器上失利（`V1`、`V2`、`V4`）；近线性 `F_NL < 0.4044` MLP 会反转 `S_struct`（`V1`、`V7`）；层级内部峰值（`k* >= 2`）仅在冻结核心（`FR`）协议下成立，微调（`FT`）则单调上升至 `Keep All`（`V9`）；单层 `m1_kappa2` 在 $\mathbb{Z}_{17}$ 因果顿悟上与 `z_core_l2` 打平（`V5`）；低数据 $\mathbb{Z}_{23}$ 顿悟上单纯更强权重衰减（`WD_Only`）占据主导（`P3_P3(3b)`）；逐样本干扰平移 $c(x_\perp)$ 击破 `median_sign`/`pairwise_rank`（`U1 PerSampleShift: 0.451/0.497`）；无偏置（`bias=False`）齐次 ReLU MLP 的洁净径向球面分离上限为 `0.7976`（对比 `Pre-RMSNorm ResMLP` 的 `0.9269`，`U1`）；在源类专用 PCA Fashion-MNIST（`U4a` `REFUTED`）上，非退化错阈值 1-bit 对手（`0.8459/0.8467`）在离散二分类标签上与定位 `ConceptProgram`（`0.8427`）打平；而在近正交 `r = 16` Tiny-Shakespeare LoRA 适配器（`C_LoRA_orth = 0.0958`，`U4b` `REFUTED`）上，不交调优 `TaskArith (λ* = 0.50)`（`35.66`）重合 `NaiveAvg`（`35.67`）并与 `TSV_ETF_Polar_tuned`（`34.92`，$p_2 = 0.375$）统计打平。
2. **不可能性天花板：** 未知乘性缩放下的纯径向概念（定理 U1(2b)）、稠密同时叠加（$s > d$）与带符号瓶颈 ReLU 截断（$b \le 0$，定理 U2(b)）、可交换混杂因子（定理 E2b）、满秩概念（$r = d_{\text{in}}$，定理 E2a）以及未配对 $\mathbb{Z}_p$ 稀疏 DFT 频率多重性（`P3_P6(6c)`）均属刚性代数极限，而非算法缺陷。
3. **规模范围：** 尽管推论 U3.1 将 $\mathcal{M}_1$ 与 $\mathcal{M}_4$ 诊断清晰扩展至宽度 $d = 1024$（`U3a` CUDA 中位耗时 `73.71 ms`，见 §4.3；且 `M_pop = 8,192` 确认 `M = 256` 有限探针输入采样误差主导输出草图噪声），端到端提取与闭环实验（`U1`–`U4`）目前聚焦于紧凑小矩阵模型（$d \in [16, 64]$）及秩-16 LoRA 适配器；将多模型 `MultiModelOutlineScratchpad` 推广至十亿参数基础模型仍属开放未来工作。
4. **自适应探针边界：** 权重锚定的 `adaptive_probe_sigma` 可治愈负偏置 $b_1 \ll 0$ 下的死 ReLU 坍塌，但零均值合成高斯探测在缺少输入中心化时无法处理任意非零真实数据均值偏移 $\mu_x \neq 0$。
5. **可复现性与不可变归档：** 全部 `17` 份 Part 2 与 Part 3 旧版 JSON（`6` 份 Stage 2a + `4` 份 Stage 2b + `7` 份 Part 3 Stage 2）、`6` 份逐字旧版论文（中英文）与 `3` 份逐字旧版 `AUDIT_LOG.md` 文件均以只读形态封存于 [`archive/`](archive/README.md)，附 `17/17` 已核验 64 位十六进制 SHA-256 摘要（`12` 份 Part 1 JSON 保留于 `results/` 原位）。全部 `88` 项 `v1.0.0` 单元测试（`tests/`，纯 CPU 可复现）及 `U1`–`U4` 脚本（`experiments/v3_unified/`）严格执行有限 JSON（`allow_nan=False`）、零硬编码本机路径及 100% 领域中立。
6. **认识论署名：** 正如页首声明所述，本专著记录了一套 AI 辅助的理论、实验与审计流程；鼓励读者亲自核验附录 A 中的每一条证明，并直接基于 SHA-256 锁定的 JSON 工件与 `AUDIT_LOG.md` 复核每一张数值表格。


---

## 附录 A：完整数学证明

> **自包含与归档证明结构：** 附录 **A.1–A.4** 给出四项全新 `v1.0.0` 理论成果（**定理 U1、U2、U3** 与 **推论 U3.1**）的完整逐行证明。附录 **A.5–A.18** 给出全部整合版 Part 1–3 定理的自包含推导，并交叉链接至 [`archive/papers_legacy/`](archive/README.md) 中的逐字归档专著。

---

### A.1 定理 U1 的证明（0-bit 胚胎态极小极大几何与对称中心匹配律）

**第 (1) 部分证明 —— 极小极大最优性与精确对极能量平衡。**
记 $\sigma_{r-1}$ 为 $\mathbb{S}^{r-1}$ 上唯一的 $O(r)$-不变概率测度，设 $W_1 = A U_0 \in \mathcal{W}_{\text{norm}}(U_0, d)$，其行向量 $a_1^\top, \dots, a_d^\top \in \mathbb{R}^r$ 满足 $\|A\|_F^2 = \sum_{i=1}^d \|a_i\|_2^2 = c_0 > 0$。

1. *球面平均与 $E_+(v; A) \equiv \frac{1}{2r}$ 的精确刻画：* 对任意非零向量 $a_i \in \mathbb{R}^r$，选取 $R_i \in O(r)$ 将 $a_i / \|a_i\|_2$ 映射至 $e_1$。由 $\sigma_{r-1}$ 的旋转不变性与对极对称性 $v_1 \stackrel{d}{=} -v_1$，
   $$
   \int_{\mathbb{S}^{r-1}} \operatorname{ReLU}(a_i^\top v)^2\,d\sigma_{r-1}(v)
   = \|a_i\|_2^2 \int_{\mathbb{S}^{r-1}} \max(v_1, 0)^2\,d\sigma_{r-1}(v)
   = \frac{\|a_i\|_2^2}{2} \int_{\mathbb{S}^{r-1}} v_1^2\,d\sigma_{r-1}(v)
   = \frac{\|a_i\|_2^2}{2r},
   $$
   其中最后一步利用了 $\sum_{j=1}^r \int_{\mathbb{S}^{r-1}} v_j^2\,d\sigma_{r-1}(v) = \int_{\mathbb{S}^{r-1}} \|v\|_2^2\,d\sigma_{r-1}(v) = 1$ 及坐标可交换性。对 $i=1,\dots,d$ 求和并除以 $c_0 = \sum_{i=1}^d \|a_i\|_2^2$ 得 $\int_{\mathbb{S}^{r-1}} E_+(v; A)\,d\sigma_{r-1}(v) = \frac{1}{2r}$。由紧球面 $\mathbb{S}^{r-1}$ 上的连续性，
   $$
   \min_{v \in \mathbb{S}^{r-1}} E_+(v; A) \;\le\; \frac{1}{2r} \;\le\; \max_{v \in \mathbb{S}^{r-1}} E_+(v; A),
   $$
   等号成立当且仅当对所有 $v \in \mathbb{S}^{r-1}$ 恒有 $E_+(v; A) \equiv \frac{1}{2r}$。利用 $\operatorname{ReLU}(t)^2 + \operatorname{ReLU}(-t)^2 = t^2$，有 $E_+(v; A) + E_+(-v; A) = \frac{1}{c_0} v^\top (A^\top A) v$，而 $E_+(v; A) - E_+(-v; A) = \frac{1}{c_0}\sum_{i=1}^d (a_i^\top v)|a_i^\top v|$。因此 $E_+(v; A) \equiv \frac{1}{2r}$ 成立**当且仅当**同时满足 (a) $A^\top A = \frac{c_0}{r} I_r$（$\kappa_2(A) = 1.000$）以及 (b) $\mathbb{S}^{r-1}$ 上恒有 $\psi(v) := \sum_{i=1}^d (a_i^\top v)|a_i^\top v| \equiv 0$。由于 $t \mapsto t|t|$ 的二阶导数为 $2\operatorname{sign}(t)$（跨越 $t = 0$ 产生 $+4$ 跳跃）且在 $t \neq 0$ 处 $C^\infty$，故在超平面 $\{v : u^\top v = 0\}$（$u \in \mathbb{S}^{r-1}$）的任意一般点 $v_0$（位于与 $\{a_j^\top v = 0\}$ [$a_j \nparallel \pm u$] 的低维交集之外）处，方向二阶导数 $\partial_u^2 \psi$ 跨越 $u^\top v = 0$ 的跳跃量恰好为 $4(\sum_{a_i \parallel u} \|a_i\|_2^2 - \sum_{a_i \parallel -u} \|a_i\|_2^2)$。因此 $\psi \equiv 0$ **当且仅当** $A$ 满足**对极射线能量平衡**：对每一单位射线 $u \in \mathbb{S}^{r-1}$ 均有 $\sum_{a_i \parallel u} \|a_i\|_2^2 = \sum_{a_i \parallel -u} \|a_i\|_2^2$。

2. *最坏逆条件数下界：* 对任意满足 $\operatorname{rank}(A) = r$ 的 $A$，归一化 Gram 矩阵 $M_A := \frac{r}{c_0} A^\top A \succ 0$ 具有 $\operatorname{Tr}(M_A) = r$，故 $\lambda_{\min}(M_A) \le 1$ 且 $\sup_{v \in \mathbb{S}^{r-1}} v^\top M_A^{-1} v = \lambda_{\min}(M_A)^{-1} \ge 1$，等号成立当且仅当 $A^\top A = \frac{c_0}{r} I_r$（当 $\operatorname{rank}(A) < r$ 时为 $+\infty$）。

3. *精确局部雅可比等距性与典型 `ETF` 实现：* 每当 $A$ 既紧致（$A^\top A = \frac{c_0}{r} I_r$）又满足对极射线能量平衡时，将 $A$ 的非零行按对极射线对 $\{\pm u\}$ 划分。对任意 $z \notin \bigcup_{i=1}^d \{a_i^\top z = 0\}$（零测超平面并集的补集），每一对 $\{\pm u\}$ 恰有一条半射线激活，向 $G_{\text{act}}(z; A)$ 贡献 $(\sum_{a_i \parallel u} \|a_i\|_2^2)\,u u^\top = \frac{1}{2}(\sum_{a_i \parallel \pm u} \|a_i\|_2^2)\,u u^\top$。对全部射线对求和得 $G_{\text{act}}(z; A) = \frac{1}{2} A^\top A = \frac{c_0}{2r} I_r$ a.e.，从而得出 $\operatorname{rank}(A_{\text{act}(z)}) = r$ a.e.（$\mu_{\text{dead}} = 0$）、$\Pi_{\operatorname{row}(A_{\text{act}(z)})} = I_r$ a.e.，以及恒等式 $E_+(v; A) = \frac{1}{c_0} v^\top G_{\text{act}}(v; A) v = \frac{1}{2r}$。对极 `ETF` $A_{\text{ETF}} = \sqrt{\frac{c_0}{2r}} [Q_f;\; -Q_f]$（$Q_f \in \operatorname{St}(r, \lfloor d/2 \rfloor)$）给出了此类框架的典型构造（但成对行向量并非必要：例如 $\{\sqrt{2}e_1, -e_1, -e_1, \sqrt{2}e_2, -e_2, -e_2\}$ 不含 $\pm$ 行对，却仍满足 $A^\top A = 4 I_2$ 及精确对极射线能量平衡）。

**第 (2) 部分证明 —— 对称中心匹配律。**
- *(2a) 精确零泄漏不变性：*
  - （$\Leftarrow$）假设 $G_{\text{noise}} \cdot \mathcal{Y}_+ = \mathcal{Y}_+$ 且 $G_{\text{noise}} \cdot \mathcal{Y}_- = \mathcal{Y}_-$。对任意 $u \in \mathcal{Y}_+$ 及 $g \in G_{\text{noise}}$，有 $g \cdot u \in \mathcal{Y}_+$，故 $q_{\mathcal{H}_0}(g \cdot u) = +1 = q_{\mathcal{H}_0}(u)$；对 $u \in \mathcal{Y}_-$ 同理。代入 $g = g(x_\perp, \xi) \in G_{\text{noise}}$ 与 $u = f(z)$，只要 $f(z) \notin \mathcal{H}_0$ 就有 $q_{\mathcal{H}_0}(y) = q_{\mathcal{H}_0}(f(z))$，其严格关于 $\sigma(z)$ 可测。因此 $\mathbb{E}[q_{\mathcal{H}_0}(y) \mid x] = q_{\mathcal{H}_0}(f(z))$ 仅依赖 $z$，且 $\mathbb{E}[\operatorname{Var}(q_{\mathcal{H}_0}(y) \mid z)] = 0$。
  - （$\Rightarrow$）反之，若对所有 $g \in G_{\text{noise}}$ 和 $u \in \mathcal{Y} \setminus \mathcal{H}_0$ 均有 $q_{\mathcal{H}_0}(g \cdot u) = q_{\mathcal{H}_0}(u)$，则 $u \in \mathcal{Y}_+ \implies g \cdot u \in \mathcal{Y}_+$，故 $g \cdot \mathcal{Y}_+ \subseteq \mathcal{Y}_+$。因 $G_{\text{noise}}$ 为群，对 $g^{-1} \in G_{\text{noise}}$ 施加同一包含关系得 $\mathcal{Y}_+ = g \cdot (g^{-1} \cdot \mathcal{Y}_+) \subseteq g \cdot \mathcal{Y}_+$，故 $g \cdot \mathcal{Y}_+ = \mathcal{Y}_+$。同理 $g \cdot \mathcal{Y}_- = \mathcal{Y}_-$，由补集关系得 $g \cdot \mathcal{H}_0 = \mathcal{H}_0$。
- *(2b) 非退化性与轨道坍塌不可能性：* 对二值变量 $B = q_{\mathcal{H}_0}(f(z)) \in \{\pm 1\}$，香农熵 $H(B) = h_2(\mathbb{P}(B=+1)) > 0 \iff \mathbb{P}(f(z) \in \mathcal{Y}_+) \in (0, 1)$。若 $f(z)$ 几乎必然落在单一轨道 $G_{\text{noise}} \cdot u_0$ 内，则包含 $u_0$ 的那个 $G_{\text{noise}}$-不变腔室必然包含整条轨道 $G_{\text{noise}} \cdot u_0$，迫使 $\mathbb{P}(f(z) \in \mathcal{Y}_+) \in \{0, 1\}$ 且 $H(B) = 0$。因此 $B$ 独立于任意洁净概念目标 $T(z)$（特别地，仅基于 $B$ 训练的分类器对平衡洁净二值径向目标 $\operatorname{sign}(\|z\|_2^2 - \tau_{\text{med}})$ 携带零互信息，准确率被锁定在 `50.0%` 上限）。
- *(2c) 零面失配超额风险下界：* 因 $x \sim \gamma = \mathcal{N}(0, I_{d_{\text{in}}})$ 且 $\mathcal{S}_0 \perp \mathcal{S}_0^\perp$，随机向量 $z = U_0 x$ 与 $x_\perp = \Pi_{\mathcal{S}_0}^\perp x$ 统计独立。记 $m^*(x) = \mathbb{E}[q_{\mathcal{H}'_0}(g(x_\perp, \xi) \cdot f(z)) \mid z, x_\perp] \in L^2(\gamma)$。$m^*$ 在闭子空间 $L^2(\sigma(z)) \subset L^2(\gamma)$ 上的正交投影为条件期望 $\bar{m}(z) = \mathbb{E}[m^*(x) \mid z] = \mathbb{E}_{x_\perp}[m^*(z, x_\perp) \mid z]$。由 $L^2(\gamma)$ 中的勾股定理，
  $$
  \inf_{h \in L^2(\sigma(z))} \mathbb{E}\big[(h(z) - m^*(x))^2\big]
  = \mathbb{E}\big[(m^*(x) - \bar{m}(z))^2\big]
  = \mathbb{E}_z\big[\operatorname{Var}_{x_\perp}(m^*(z, x_\perp) \mid z)\big].
  $$
  当 $\mathcal{H}'_0$ 非 $G_{\text{noise}}$-不变且 $g(x_\perp, \xi)$ 在正测度集合 $E$ 的 $z$ 上随 $x_\perp$ 跨越边界变化时，对 $z \in E$ 映射 $x_\perp \mapsto m^*(z, x_\perp)$ 非常值，导致 $E$ 上 $\operatorname{Var}_{x_\perp}(m^*(z, x_\perp) \mid z) > 0$，从而 $\mathcal{R}_{\text{excess}}^{\text{pure-}\mathcal{S}_0} > 0$。故任意贝叶斯最优预测器 $m^*(x)$ 均非平凡地依赖 $x_\perp$，且每个纯 $\mathcal{S}_0$ 模型均承受严格次优的贝叶斯风险。

**第 (3) 部分证明 —— 五类典型观测机制的逐一核验。**
1. *逐样本乘性群 $\mathbb{R}_{>0}$（`sign_zero`）：* $\alpha > 0 \implies \alpha(0, \infty) = (0, \infty)$ 且 $\alpha(-\infty, 0) = (-\infty, 0)$；$\mathcal{H}_0 = \{0\}$。
2. *对称 $f$ 上的逐样本 $\mathbb{R}_{>0}$ 缩放 $\times$ 全局常数平移 $c \in \mathbb{R}$（`median_sign`）：* 因 $f(z) \stackrel{d}{=} -f(z)$ 且 $\alpha(x_\perp)\xi > 0$ 独立于 $z$，$\tilde{u} = \alpha(x_\perp)\xi f(z)$ 满足 $\tilde{u} \stackrel{d}{=} -\tilde{u}$ 且唯一总体中位数为 $0$，故对任意*全局*常数 $c \in \mathbb{R}$ 恒有 $\operatorname{med}(y) = \operatorname{med}(\tilde{u} + c) = c$。减去 $\operatorname{med}(y) = c$ 即恢复 (1)：$\operatorname{sign}(y - \operatorname{med}(y)) = \operatorname{sign}(\alpha \xi f(z)) = \operatorname{sign}(f(z))$。*（注：逐样本干扰平移 $c(x_\perp)$ 会逐样本移动过零点并破坏该不变性，由 (2c) 产生严格正超额风险。）*
3. *全局严格单调重参数化 $\psi \in \operatorname{Diff}^+(\mathbb{R})$（`pairwise_rank`）：* 在 $\mathcal{Y}^2 = \mathbb{R}^2$ 上，对任意全局严格增函数 $\psi$ 与常数 $c \in \mathbb{R}$，$\psi(f(z_i)) + c > \psi(f(z_j)) + c \iff f(z_i) > f(z_j)$，故由对角线 $\Delta = \{y_i = y_j\}$ 分隔的腔室 $\mathcal{Y}_+ = \{y_i > y_j\}$ 与 $\mathcal{Y}_- = \{y_i < y_j\}$ 在样本对间严格保持。
4. *逐样本平面旋转与径向缩放群 $SO(2) \times \mathbb{R}_{>0}^2$（`angular_sector_1bit` 手性）：* 对 $R(\phi) \in SO(2)$（$\det R(\phi) = +1$）及 $r_a, r_b > 0$，
   $$
   \det\big[r_a R(\phi) w_a,\; r_b R(\phi) w_b\big] = r_a r_b \det(R(\phi)) \det[w_a, w_b] = r_a r_b \det[w_a, w_b].
   $$
   因 $r_a r_b > 0$，$\det[y^{(a)}, y^{(b)}]$ 的符号在 $SO(2) \times \mathbb{R}_{>0}^2$ 下恒不变，不变零面为 $\{\det = 0\}$。
5. *逐样本周期环绕群 $2\pi\mathbb{Z}$（`cyclic_parity_1bit`）：* 对任意 $m \in \mathbb{Z}$，$\sin(f_{\text{ang}}(z) + 2\pi m) = \sin(f_{\text{ang}}(z))$；在 $(-\pi, \pi) \setminus \{0\}$ 上，$\operatorname{sign}(\sin(y)) = \operatorname{sign}(f_{\text{ang}}(z))$（在 $\mathbb{Z}_p$ 上类似地为 $\operatorname{sign}(\sin(2\pi k y / p))$）。
6. *径向内部/外部：* 在 $y = \alpha(x_\perp)\xi \|z\|_2^2$（$\alpha\xi \in \mathbb{R}_{>0}$）下，$\mathbb{R}_{>0}$ 在 $\mathbb{R}_{>0}$ 上传递作用，由 (2b) 一切尺度不变商均坍塌。在洁净无缩放径向目标（$\alpha \equiv 1$）上，$\mathcal{H}_0 = \{\|z\|_2^2 = \tau_{\text{med}}\}$ 分离内外，但任意核心后 `RMSNorm` 映射 $z \mapsto z/\|z\|_2$ 在各向同性高斯 $z \sim \mathcal{N}(0, I_r)$ 下与 $\|z\|_2$ 独立，将平衡洁净径向目标上的准确率锁定在 `50.0%` 上限。$\square$

---

### A.2 定理 U2 的证明（容量拥挤可逆性的充分条件界）

**第 (a) 部分证明 —— 经由经典 $\ell_1$ 基追踪的可逆稀疏线性叠加态。**
设 $W = [w_1, \dots, w_K] \in \mathbb{R}^{d \times K}$ 具有单位列向量 $\|w_j\|_2 = 1$ 及互相关系数 $\mu = \mu(W) := \max_{i \neq j} |w_i^\top w_j| < \frac{1}{2s - 1}$（Donoho–Elad、Gribonval–Nielsen 与 Candès 的经典稀疏恢复互相关/基追踪理论；参见 `[26, 31, 87–89, 108]`）。

1. *基于 Gershgorin 圆盘定理的单射性：* 对任意支撑集 $S \subset [K]$（$|S| \le 2s$），Gram 矩阵 $G_S = W_S^\top W_S \in \mathbb{R}^{|S| \times |S|}$ 对角元素为 $(G_S)_{jj} = 1$，非对角元素满足 $|(G_S)_{ij}| \le \mu$。$G_S$ 的每个特征值 $\lambda$ 均落于某个 Gershgorin 圆盘 $|\lambda - 1| \le \sum_{i \in S \setminus \{j\}} |(G_S)_{ij}| \le (|S|-1)\mu \le (2s-1)\mu$ 内，故
   $$
   \lambda_{\min}(W_S^\top W_S) \ge 1 - (2s-1)\mu > 0.
   $$
   因此对所有 $|S| \le 2s$ 均有 $\ker(W_S) = \{0\}$。若 $a, a' \in \Sigma_s^K$ 满足 $W a = W a'$，则 $\operatorname{supp}(a - a')$ 基数至多为 $2s$ 且 $W(a - a') = 0$，必有 $a = a'$。

2. *精确 $\ell_1$ 基追踪唯一性：* 设 $a \in \Sigma_s^K$，$T = \operatorname{supp}(a)$，$|T| \le s$，假设 $u = a + \delta \in \mathbb{R}^K$ 满足 $W u = W a$ 且 $\delta \neq 0$，即 $W \delta = 0$。对任意 $j \in T$ 将 $W \delta = 0$ 与 $w_j$ 作内积得
   $$
   0 = w_j^\top W \delta = \delta_j + \sum_{i \neq j} (w_j^\top w_i)\,\delta_i
   \implies |\delta_j| \le \mu \sum_{i \neq j} |\delta_i| = \mu\big(\|\delta\|_1 - |\delta_j|\big)
   \implies (1 + \mu)|\delta_j| \le \mu\|\delta\|_1.
   $$
   对所有 $j \in T$ 求和得 $(1 + \mu)\|\delta_T\|_1 \le |T|\mu\|\delta\|_1 \le s\mu\|\delta\|_1$。因 $\mu < \frac{1}{2s-1} \iff 2s\mu < 1 + \mu \iff \frac{s\mu}{1+\mu} < \frac{1}{2}$，故成立严格零空间性质 $\|\delta_T\|_1 < \frac{1}{2}\|\delta\|_1$，等价于 $\|\delta_{T^c}\|_1 = \|\delta\|_1 - \|\delta_T\|_1 > \|\delta_T\|_1$。在 $T$ 上应用反三角不等式得
   $$
   \|a + \delta\|_1 = \|a_T + \delta_T\|_1 + \|\delta_{T^c}\|_1 \ge \|a_T\|_1 - \|\delta_T\|_1 + \|\delta_{T^c}\|_1 > \|a_T\|_1 = \|a\|_1.
   $$
   因此 $a$ 是 $\mathcal{L}_{\ell_1}(Wa) = \arg\min_{Wu=Wa}\|u\|_1$ 的唯一全局极小点。代入 Welch 下界 $\mu_{\text{ETF}} = \sqrt{\frac{K-d}{d(K-1)}}$ `[108]` 即得 $s < \frac{1}{2}\big(1 + \sqrt{\frac{d(K-1)}{K-d}}\big) = \Omega(\sqrt{d})$。（需要强调的是，这确立的是凸 $\ell_1$ 基追踪而非经验训练的单次前向 ReLU SAE 的精确恢复性，且在未知支撑恢复下将线性区间 $O(\sqrt{d}) < s \le d$ 留作未分类。）

**第 (b) 部分证明 —— 任意提升维度 $D_{\text{lift}}$ 下的可证不可逆性。**
首先注意，任意复合 $\psi \circ \phi_{\text{SAE}}: \mathbb{R}^d \to \mathbb{R}^{D_{\text{lift}}} \to \mathbb{R}^K$ 本质上均为一个可测函数 $\mathcal{D}: \mathbb{R}^d \to \mathbb{R}^K$；因此对*全体*可测解码器 $\mathcal{D}: \mathbb{R}^d \to \mathbb{R}^K$ 成立的任何信息论或 $L^2$ MMSE 下界，均一致适用于任意有限或无穷宽度 $D_{\text{lift}}$ 的一切 SAE 或字典提升。

- *(b-i) 稠密同时碰撞（$s > d$）：* 固定 $T \subset [K]$（$|T| = s > d$）并取 $a_T \sim \mathcal{N}(0, \sigma_a^2 I_s)$（$a_{T^c} = 0$）。作正交分解 $\mathbb{R}^s = \operatorname{row}(W_T) \oplus \ker(W_T)$ 并写 $a_T = a_\parallel + a_\perp$，其中 $a_\perp = \Pi_{\ker(W_T)} a_T$。因 $a_T$ 为各向同性高斯分布且 $\operatorname{row}(W_T) \perp \ker(W_T)$，随机向量 $a_\parallel$ 与 $a_\perp$ 统计独立，故 $h = W_T a_T = W_T a_\parallel$ 与 $a_\perp$ 独立。由条件期望的 $L^2$ 正交投影性，全局 MMSE 解码器为 $\mathcal{D}^*(h) = \mathbb{E}[a_T \mid h] = \mathbb{E}[a_\parallel \mid h] + \mathbb{E}[a_\perp] = \mathbb{E}[a_\parallel \mid h] \in \operatorname{row}(W_T)$，从而
  $$
  \inf_{\mathcal{D}} \mathbb{E}\big[\|\mathcal{D}(Wa) - a\|_2^2\big]
  = \mathbb{E}\big[\|\mathcal{D}^*(h) - a_\parallel\|_2^2\big] + \mathbb{E}\big[\|a_\perp\|_2^2\big]
  \ge \sigma_a^2 \operatorname{Tr}\big(\Pi_{\ker(W_T)}\big)
  = \sigma_a^2 \dim\ker(W_T) \ge \sigma_a^2(s - d) > 0.
  $$
  除以 $\mathbb{E}\|a\|_2^2 = \sigma_a^2 s$ 即得精确相对 MSE 下界 $\operatorname{MMSE}/\mathbb{E}\|a\|_2^2 \ge 1 - d/s = 1 - 1/\rho_{\text{act}}$。

- *(b-ii) 带符号瓶颈 ReLU 截断与负偏置（$b_i = -c \le 0$）：* 令 $u = W_T a_T$（$a_T \sim \mathcal{N}(0, I_s)$）及 $h_+ = \operatorname{ReLU}(u - c\mathbf{1})$，将 $\mathbb{R}^s$ 划分为激活掩码胞腔 $\mathcal{M}_I = \{a_T \in \mathbb{R}^s : (W_T a_T)_i > c\;\forall i \in I,\; (W_T a_T)_j \le c\;\forall j \notin I\}$。
  1. *秩亏事件 $\Omega_{\text{dead}} = \bigcup_{|I| < s} \mathcal{M}_I$ 具严格正概率：* 若 $c > 0$，则 $\{a_T : W_T a_T < c\mathbf{1}\}$ 包含 $0 \in \mathbb{R}^s$ 的一个非空开球，故 $\mathbb{P}(\mathcal{M}_\emptyset) > 0$ 严格成立（已有 $|I| = 0 < s$）。若 $c = 0$ 且 $s > d/2$，设 $W_T$ 无全零行，则 $u_i \neq 0$ a.s. 且 $u \stackrel{d}{=} -u$，故 $N_{\text{act}}(u) + N_{\text{act}}(-u) = d$ a.s.，得出 $\mathbb{E}[N_{\text{act}}(u)] = d/2 < s$，必然迫使 $\mathbb{P}(N_{\text{act}}(u) < s) > 0$。
  2. *严格正的纤维方差：* 在任意满足 $|I| < s$ 且 $\mathbb{P}(\mathcal{M}_I) > 0$ 的胞腔 $\mathcal{M}_I$ 上，给定 $h_+ = (y_I, 0_{I^c})$ 会将 $a_T$ 限制于仿射纤维 $\mathcal{F}(y_I) = \{a_T : W_{I,T} a_T = y_I + c\mathbf{1}_I\}$（维数为 $s - \operatorname{rank}(W_{I,T}) \ge s - |I| \ge 1$）与开多面体区域 $\{a_T : W_{I^c,T} a_T < c\mathbf{1}_{I^c}\}$ 的交集。对 $\mathcal{M}_I$ 上几乎处处可达的 $y_I$，该交集是正维仿射空间 $\mathcal{F}(y_I)$ 的非空开子集，其上 $a_T$ 的条件密度为严格正的截断高斯分布。因此 $\mathcal{M}_I$ 上几乎处处有 $\operatorname{Tr}\operatorname{Cov}(a_T \mid h_+, \mathcal{M}_I) > 0$，从而
     $$
     \inf_{\mathcal{D}} \mathbb{E}\big[\|\mathcal{D}(h_+) - a_T\|_2^2\big]
     = \mathbb{E}\big[\operatorname{Tr}\operatorname{Cov}(a_T \mid h_+)\big]
     \ge \sum_{|I| < s} \mathbb{P}(\mathcal{M}_I)\,\mathbb{E}\!\left[\operatorname{Tr}\operatorname{Cov}(a_T \mid h_+, \mathcal{M}_I)\,\Big|\,\mathcal{M}_I\right] > 0.
     $$
  3. *指数偏置坍塌与半空间满秩覆盖：* 由高斯尾界 $\bar{\Phi}(t) \le e^{-t^2/2}$（$t > 0$），$\mathbb{P}(h_+ \neq 0) \le \sum_{i=1}^d \bar{\Phi}(c / \|w_{i,T}\|_2) \le d \exp(-c^2 / (2\sigma_{\max}^2)) \to 0$（$c \to \infty$），驱动 $I(a_T; h_+) \to 0$。反之，几乎处处无损 ReLU 恢复成立**当且仅当**对几乎处处 $u = W_T a_T$ 均有 $\operatorname{rank}(W_{\text{act}(u), T}) = s$（半空间满秩覆盖，其在 $c = 0$ 时要求 $d \ge 2s$，且要求 $c \le 0$ 使 $\mathcal{M}_\emptyset$ 测度为零）。当 $W_T = [Q; -Q]$（$Q \in \operatorname{St}(s, d/2)$）且 $b = 0$ 时，线性恒等式 $Q a_T = \operatorname{ReLU}(Q a_T) - \operatorname{ReLU}(-Q a_T)$ 提供了典型*充分*线性解码器实现；然而对极配对并非必要（例如 $\mathbb{R}^2$ 中 $d = 5, s = 2$ 的正五边形框架在每个非零方向均满足 $\operatorname{rank}(W_{\text{act}(u), T}) = 2$，可经分段最小二乘精确反演）。$\square$

---

### A.3 定理 U3 的证明（`ETF 轮廓核心 ⊕ 坐标对齐残差草稿本`）

**第 (1) 部分证明 —— 精确对极坐标解码、零损失分解与旋转范围。**
令 $z = \widehat{U}_0 x \in \mathbb{R}^{r_1}$ 及 $p = \frac{\alpha}{\sqrt{2}} Q_f z \in \mathbb{R}^{d_{\text{pair}}}$（$d_{\text{pair}} = \lfloor d_{\text{core}}/2 \rfloor \ge r_1$，$Q_f^\top Q_f = I_{r_1}$）。由构造有 $W_{\text{core}}^{\text{ETF}} x = [p;\; -p]$（若 $d_{\text{core}}$ 为奇数则末尾补零），且 $D_{\text{ETF}} = \frac{2}{\alpha} F_{\text{anti}}^\top = \frac{\sqrt{2}}{\alpha}[Q_f^\top,\; -Q_f^\top]$。对 $p \in \mathbb{R}^{d_{\text{pair}}}$ 逐坐标应用标量恒等式 $\operatorname{ReLU}(t) - \operatorname{ReLU}(-t) = t$ 得
$$
D_{\text{ETF}}\,\operatorname{ReLU}\!\big(W_{\text{core}}^{\text{ETF}} x\big)
= \frac{\sqrt{2}}{\alpha}\big(Q_f^\top \operatorname{ReLU}(p) - Q_f^\top \operatorname{ReLU}(-p)\big)
= \frac{\sqrt{2}}{\alpha} Q_f^\top p
= Q_f^\top Q_f z = z = \widehat{U}_0 x.
$$
由定理 U1(1)，$W_{\text{core}}^{\text{ETF}}$ 满足 $\kappa_2 = 1.000$、$\mu_{\text{dead}} = 0$ 与 $\mathcal{A}_{\text{cone}} = \frac{1}{2r_1}$。对任意单 $k^*$ 层 MLP 主干 $(W_\ell, b_\ell)_{\ell=1}^{k^*}$，分解 $W_1 = W_1 \widehat{U}_0^\top \widehat{U}_0 + W_1(I - \widehat{U}_0^\top \widehat{U}_0) = C_1 \widehat{U}_0 + W_{1\perp}$ 对所有 $x \in \mathbb{R}^{d_{\text{in}}}$ 恒等给出 $W_1 x + b_1 = C_1 D_{\text{ETF}} \operatorname{ReLU}(W_{\text{core}}^{\text{ETF}} x) + W_{1\perp} x + b_1$，且 $W_\ell = W_{\ell,\text{core}} + H_{\ell\perp}$ 零误差复现所有更高层 $\ell = 2, \dots, k^*$。在任意正交旋转 $\widehat{U}_0 \mapsto Q \widehat{U}_0$（$Q \in O(r_1)$）下，旋转后的 ETF 核心输出 $D_{\text{ETF}} \operatorname{ReLU}(W_{\text{core}}^{\text{ETF,rot}} x) = Q \widehat{U}_0 x$；同步更新 $Q_{\text{frame}} \leftarrow Q_{\text{frame}} Q^\top$ 可得 $s_{\text{aligned}}(x) = Q_{\text{frame}} Q^\top (Q \widehat{U}_0 x) = Q_{\text{frame}} \widehat{U}_0 x$，从而逐比特保持所有下游残差层（`OutlineScratchpadModel` 完整主干及 `MultiModelOutlineScratchpad` 的 `h_res` 残差分支）不变（而原始第一层 ETF 轮廓半边 $h_1^{\text{ETF}}(x) = \operatorname{ReLU}(W_{\text{core}}^{\text{ETF,rot}} x)$ 随 $Q$ 旋转）。

**第 (2) 部分证明 —— 多模型干扰静默与第一层回声剥离。**
在纯概念空间探针 $Z_{\text{sub}} = S \widehat{U}_0$（$S \in \mathbb{R}^{N \times r_1}$）上，当 $\widehat{\mathcal{S}}_0 = \mathcal{S}_0$ 时，任意满足 $\operatorname{row}(E_m) \subseteq \mathcal{S}_0^\perp$ 的正交干扰权重块 $E_m$ 均满足 $\widehat{U}_0 E_m^\top = 0$，故恒有 $Z_{\text{sub}} E_m^\top = S (\widehat{U}_0 E_m^\top) = 0$；由连续性，对有限样本 $\delta_{\text{sub}} > 0$ 有 $\|\widehat{U}_0 \Pi_{\mathcal{S}_0}^\perp\|_F \le \sqrt{r_1}\,\delta_{\text{sub}}$，将残余干扰激发界定为 $O(\delta_{\text{sub}})$。其次，由第 (1) 部分，$S = H_1^{\text{ETF}}(Z_{\text{sub}}) D_{\text{ETF}}^\top$，故 $\operatorname{col}(S) \subseteq \operatorname{col}(H_1^{\text{ETF}}(Z_{\text{sub}})) = \operatorname{col}(B_1^{\text{ETF}})$（其中 $B_1^{\text{ETF}}$ 为中心化 $H_1^{\text{ETF}}(Z_{\text{sub}})$ 的标准正交基）。因此残差化第二层探针矩阵 $H_{2\perp}^{(m)}(S) = (I - B_1^{\text{ETF}}(B_1^{\text{ETF}})^\top)\bar{H}_2^{(m,\text{pure})}(S)$ 恒满足 $(B_1^{\text{ETF}})^\top H_{2\perp}^{(m)}(S) = 0$ 及 $\bar{S}^\top H_{2\perp}^{(m)}(S) = 0$，100% 剥离线性与第一层 ReLU 回声。故堆叠 MAXVAR 矩阵 $\frac{1}{M}\sum_{m=1}^M Q_{2\perp}^{(m)} (Q_{2\perp}^{(m)})^\top$ 的前 $r_{\text{res}}$ 个奇异向量 $\Psi_{2\perp}(S)$ 仅分离纯粹的共享非线性 Depth-2 结构，且岭投影 $A_m = \Psi_{2\perp}^\top \bar{H}_2^{(m,\text{pure})}((\bar{H}_2^{(m,\text{pure})})^\top \bar{H}_2^{(m,\text{pure})} + N\lambda I)^{-1}$ 给出闭式零蒸馏汇聚草稿本。

**第 (3) 部分证明 —— 坐标失配坍塌与多代 Procrustes 漂移界。**
分解 $v(s) = \bar{v}_{\text{rad}}(\|s\|_2) + v_{\text{ang}}(s)$，其中 $\bar{v}_{\text{rad}}(\rho) := \mathbb{E}_{u \sim \sigma_{r_1 - 1}}[v(\rho u)]$。由定义，对任意固定半径 $\rho = \|s\|_2$ 与 $Q \sim \operatorname{Haar}(O(r_1))$，均有 $\mathbb{E}_Q[v_{\text{ang}}(Q s) \mid s] = 0$ 且 $\bar{v}_{\text{rad}}(\|Qs\|_2) = \bar{v}_{\text{rad}}(\|s\|_2)$。因此
$$
\mathbb{E}_{Q, s}\big[\|v(Qs) - v(s)\|_2^2\big]
= \mathbb{E}_{Q, s}\big[\|v_{\text{ang}}(Qs) - v_{\text{ang}}(s)\|_2^2\big]
= \mathbb{E}_{Q,s}\|v_{\text{ang}}(Qs)\|_2^2 + \mathbb{E}_s\|v_{\text{ang}}(s)\|_2^2 - 2\,\mathbb{E}_s\big[\langle v_{\text{ang}}(s), \mathbb{E}_Q[v_{\text{ang}}(Qs) \mid s]\rangle\big].
$$
因 $s \sim \mathcal{N}(0, I_{r_1})$ 具有 $O(r_1)$ 不变性，故 $Qs \stackrel{d}{=} s$，前两项均等于 $\mathbb{E}\|v_{\text{ang}}(s)\|_2^2$，交叉项恒为 $0$。由 $\bar{v}_{\text{rad}}$ 与 $v_{\text{ang}}$ 的 $L^2$ 正交性，对任意非径向映射 $v$ 均有 $\mathbb{E}\|v_{\text{ang}}(s)\|_2^2 = \mathbb{E}\|v(s)\|_2^2 - \mathbb{E}\|\bar{v}_{\text{rad}}(\|s\|_2)\|_2^2 > 0$。

对多代对齐，设 $\widehat{U}_0^{(g+1)} (\widehat{U}_0^{(g)})^\top = U_g \Sigma_g V_g^\top$ 为奇异值分解，其中 $\Sigma_g = \operatorname{diag}(\cos\theta_1, \dots, \cos\theta_{r_1})$ 为子空间 $\widehat{\mathcal{S}}_0^{(g+1)}$ 与 $\widehat{\mathcal{S}}_0^{(g)}$ 主夹角 $\theta_j \in [0, \pi/2]$ 的余弦 `[14]`。取 $Q_g^* = V_g U_g^\top \in O(r_1)$ 最大化 $\operatorname{Tr}(Q M_g) = \sum_{j=1}^{r_1} \cos\theta_j$，得
$$
\|Q_g^* \widehat{U}_0^{(g+1)} - \widehat{U}_0^{(g)}\|_F^2
= 2r_1 - 2\sum_{j=1}^{r_1} \cos\theta_j
= 4\sum_{j=1}^{r_1} \sin^2\!\left(\frac{\theta_j}{2}\right)
\le 2\sum_{j=1}^{r_1} \sin^2\theta_j
= \|\Pi_{\widehat{\mathcal{S}}_0^{(g+1)}} - \Pi_{\widehat{\mathcal{S}}_0^{(g)}}\|_F^2
= r_1\,\delta_{\text{sub}}^2,
$$
其中不等式利用了 $\theta \in [0, \pi/2]$ 时 $2\sin^2(\theta/2) = 1 - \cos\theta \le 1 - \cos^2\theta = \sin^2\theta$。两边开方即得 $\|Q_g^* \widehat{U}_0^{(g+1)} - \widehat{U}_0^{(g)}\|_F \le \sqrt{r_1}\,\delta_{\text{sub}}$，每当 $\widehat{\mathcal{S}}_0^{(g+1)} = \widehat{\mathcal{S}}_0^{(g)}$ 时恒等于 $0$。$\square$

---

### A.4 推论 U3.1 的证明（独立草图 Output-PCA Hutch++ Stiefel VJP）

设 $Q_{\text{top}} \in \operatorname{St}(k_{\text{top}}, d_{\text{out}})$ 提取自独立草图 $Z_{\text{sk}} \perp Z_{\text{eval}}$，设 $B_\perp \in \operatorname{St}(d_\perp, d_{\text{out}})$（$d_\perp = d_{\text{out}} - k_{\text{top}}$）张成 $\ker(Q_{\text{top}}^\top)$ 使得 $Q_{\text{top}} Q_{\text{top}}^\top + B_\perp B_\perp^\top = I_{d_{\text{out}}}$，并独立于 $(Z_{\text{sk}}, Z_{\text{eval}})$ 抽取 $V_\perp \sim \operatorname{Haar}(\operatorname{St}(k_{\text{res}}, d_\perp))$。置 $U_{\text{H++}} = [Q_{\text{top}}^\top;\; \sqrt{d_\perp / k_{\text{res}}}\,(B_\perp V_\perp)^\top] \in \mathbb{R}^{K \times d_{\text{out}}}$。

1. *投影二次迹型的精确条件无偏性：* 因 $V_\perp \sim \operatorname{Haar}(\operatorname{St}(k_{\text{res}}, d_\perp))$，$O(d_\perp)$ 不变性蕴含 $\mathbb{E}[V_\perp V_\perp^\top] = c I_{d_\perp}$，且 $\operatorname{Tr}(c I_{d_\perp}) = \mathbb{E}[\operatorname{Tr}(V_\perp^\top V_\perp)] = k_{\text{res}}$，故 $c = k_{\text{res}} / d_\perp$。于是
   $$
   \mathbb{E}_{V_\perp}\!\big[U_{\text{H++}}^\top U_{\text{H++}} \mid Z_{\text{sk}}\big]
   = Q_{\text{top}} Q_{\text{top}}^\top + \frac{d_\perp}{k_{\text{res}}} B_\perp \left(\frac{k_{\text{res}}}{d_\perp} I_{d_\perp}\right) B_\perp^\top
   = Q_{\text{top}} Q_{\text{top}}^\top + B_\perp B_\perp^\top = I_{d_{\text{out}}}.
   $$
   由迹的线性性与 $(Z_{\text{sk}}, V_\perp)$ 相对 $Z_{\text{eval}}$ 的独立性，对每个独立二次迹型 $A \in \{\bar{J}\bar{J}^\top, \Sigma_J^{\text{out}}, C_y\}$ 恒有 $\mathbb{E}[\operatorname{Tr}(U_{\text{H++}} A U_{\text{H++}}^\top) \mid Z_{\text{sk}}] = \operatorname{Tr}(A)$（注意由这些迹构成的非线性比值统计量 $\widehat{\mathcal{F}}_{\text{NL}}$ 与 $\widehat{\mathcal{D}}_{\text{WH}}$ 并非逐项无偏）。
2. *确定性总体 Poincaré 下界（$\mathcal{D}_{\text{WH}}^{\text{pop}} \ge 1$）：* 给定 $(Z_{\text{sk}}, V_\perp)$，$U_{\text{H++}}$ 为独立于 $z \sim \gamma$ 的固定确定性矩阵，故 $g(z) = U_{\text{H++}} f_\theta(z) \in \mathbb{R}^K$ 的各坐标梯度为 $\nabla_z g_k(z) = (U_{\text{H++}} \nabla_z f_\theta(z))_k$。对每个坐标 $k = 1, \dots, K$ 应用总体高斯 Poincaré 不等式 $\mathbb{E}_\gamma[\|\nabla_z g_k\|_2^2] \ge \operatorname{Var}_\gamma(g_k)$ 并对 $k$ 求和，即在每一次探针抽样上确定性地得到 $\mathcal{D}_{\text{WH}}^{\text{pop}}(g) = \frac{\mathbb{E}_\gamma[\|\nabla_z g\|_F^2]}{\operatorname{Tr}(\operatorname{Cov}_\gamma(g))} \ge 1$（未白化的 $M$ 个有限探针批 $Z_{\text{eval}}$ 在精确仿射映射上呈现围绕 $1.0$ 的 $O(M^{-1/2})$ 协方差抖动）。
3. *残差尾部 Stiefel 方差：* 对任意对称阵 $A \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$，
   $$
   \operatorname{Tr}\big(U_{\text{H++}} A U_{\text{H++}}^\top\big) = \operatorname{Tr}(Q_{\text{top}}^\top A Q_{\text{top}}) + \frac{d_\perp}{k_{\text{res}}}\operatorname{Tr}(V_\perp^\top A_\perp V_\perp), \qquad A_\perp := B_\perp^\top A B_\perp.
   $$
   给定 $Z_{\text{sk}}$ 后第一项为确定性常数（零方差！）。记 $\widetilde{A}_\perp = A_\perp - \frac{\operatorname{Tr}A_\perp}{d_\perp} I_{d_\perp}$，注意到对 $Q \sim \operatorname{Haar}(O(d_\perp))$ 有 $V_\perp V_\perp^\top \stackrel{d}{=} Q \Pi_{k_{\text{res}}} Q^\top$（其中 $\widetilde{\Pi}_{k_{\text{res}}} = \Pi_{k_{\text{res}}} - \frac{k_{\text{res}}}{d_\perp} I_{d_\perp}$ 满足 $\|\widetilde{\Pi}_{k_{\text{res}}}\|_F^2 = \frac{k_{\text{res}}(d_\perp - k_{\text{res}})}{d_\perp}$），直接套用 Part 1 定理 3e（附录 A.8）立得精确条件方差
   $$
   \operatorname{Var}_{V_\perp}\!\Big(\operatorname{Tr}(U_{\text{H++}} A U_{\text{H++}}^\top)\;\Big|\; Z_{\text{sk}}\Big)
   = \left(\frac{d_\perp}{k_{\text{res}}}\right)^2 \frac{2}{(d_\perp - 1)(d_\perp + 2)} \|\widetilde{\Pi}_{k_{\text{res}}}\|_F^2 \|\widetilde{A}_\perp\|_F^2
   = \frac{2\, d_\perp (d_\perp - k_{\text{res}})}{k_{\text{res}}(d_\perp - 1)(d_\perp + 2)} \|\widetilde{A}_\perp\|_F^2,
   $$
   其在 $k_{\text{res}} = 1$ 处精确还原经典秩-1 Stiefel 迹方差 $\frac{2 d_\perp}{d_\perp + 2}\|\widetilde{A}_\perp\|_F^2$，并彻底消除占主导地位的前 $k_{\text{top}}$ 个输出特征模态的全部方差贡献 `[77]`。$\square$

---

### A.5 Part 1 定理 1（定理 1a–1b：小矩阵 RMT 失效与尾部盲区）

对 $d \times d_{\text{in}}$ 白高斯权重矩阵（$Q = d_{\text{in}}/d \ge 1$），Marchenko–Pastur 体分布支撑于 $[\lambda_-, \lambda_+] = [(1 - Q^{-1/2})^2, (1 + Q^{-1/2})^2]$，其有限 $d$ Tracy–Widom 边缘涨落以 $O(d^{-2/3})$ 缩放 `[12, 55, 73]`。在小宽度 $d \in [8, 32]$ 处，有限尺寸边缘展宽淹没了窄间隔 BBP 尖峰，且 $\lambda_+$ 以上仅留存少于 $k \le 5$ 个高阶奇异值，致使 Hill 幂律尾部估计器的标准误高达 $\hat{\alpha}_{\text{Hill}} / \sqrt{k} \ge 0.45\,\hat{\alpha}_{\text{Hill}}$ `[21, 76]`。此外，任何仅依赖单层奇异谱 $\{s_i(W_\ell)\}$ 的诊断指标在数学上恒不变于独立的左右正交旋转 $W_\ell \mapsto U_\ell W_\ell V_\ell^\top$（以及隐藏层置换 $\Pi_\ell$），从而对结构化主干与隐藏层置换破坏后的主干赋予完全相同的统计量（`AUROC = 0.5000`）。完整证明见 [`archive/papers_legacy/part1_v020_PAPER.md`](archive/papers_legacy/part1_v020_PAPER.md)（附录 A.1）。$\square$

### A.6 Part 1 定理 2（命题 2a–2b：折叠分岔与同数据 1-bit DPI 上限）

1. *命题 2a（折叠分岔）：* 任意偶宇称二次概念 $f(x) = g(z)$（$f(-x) = f(x)$）的一阶 Hermite 投影 $g_1 = \mathbb{E}_\gamma[\nabla_x f(x)] = \mathbb{E}_\gamma[x f(x)] = 0$，故任何高精度逼近器 $f_\theta \approx f$ 均满足 $\|g_1(\theta)\|_F^2 \to 0$ 而 $\operatorname{Tr}(\operatorname{Cov}_\gamma f_\theta) > 0$，迫使 $\mathcal{F}_{\text{NL}}(\theta) = 1 - \|g_1\|_F^2 / \operatorname{Tr}(\operatorname{Cov}_\gamma f_\theta) \to 1$。进一步，由于 $\nabla_x f_\theta(x)$ 必须在张成二次鞍面/XOR 型的至少两个正交方向上变化，雅可比协方差 $\Sigma_J = \operatorname{Cov}_\gamma(\nabla_x f_\theta)$ 的秩 $\ge 2$，迫使 $r_{\text{bend}} = \operatorname{erank}(\Sigma_J) \ge 2$（对比线性半空间的 $r_{\text{bend}} \approx 1$）。
2. *命题 2b（同数据 1-bit DPI 极限）：* 在不引入新无标签数据或重尾噪声的相同训练集 $X_{\text{tr}}$ 上，将教师 logit $T(x) \in \mathbb{R}$ 经 1-bit 符号映射传递构成马尔可夫链 $Y \to T(X) \to \operatorname{sign}(T(X))$。由数据处理不等式（DPI），$I(Y; \operatorname{sign}(T(X))) \le \min(I(Y; T(X)), 1\text{ bit})$，只要连续间隔携带有非冗余曲率信息，同数据 1-bit 蒸馏就严格受限于连续 logit 蒸馏之下。完整证明见 [`archive/papers_legacy/part1_v020_PAPER.md`](archive/papers_legacy/part1_v020_PAPER.md)（附录 A.2）。$\square$

### A.7 Part 1 定理 3（定理 3a–3d：跨架构精确规范商构造）

对任意具有保持输入—输出行为 $f_{g \cdot \theta} \equiv f_\theta$ 的结构对称群 $\mathcal{G}_{\text{arch}}$ 的网络 $f_\theta$：
- *ReLU MLP（定理 3a）：* 在 $W_\ell \mapsto P_\ell D_\ell W_\ell D_{\ell-1}^{-1} P_{\ell-1}^\top$（$P_\ell \in S_{d_\ell}$，$D_\ell \in \mathbb{R}_{>0}^{d_\ell}$）作用下，锚定图拉普拉斯平衡化（推广了路径等范数化 `[101]`）通过均衡行/列范数 $\sum_j |W_{\ell,ij}|^2 = \sum_k |W_{\ell+1,ki}|^2$ 唯一固定正对角平衡因子 $D_\ell$（除全局齐次缩放外），将 $\mathcal{G}_{\text{ReLU}}$ 约化为纯置换 $P_\ell$；后者在 Gram/耦合算子上作相似变换并在 $\mathcal{M}_1\text{--}\mathcal{M}_4$ 中恒等抵消。
- *光滑/带偏置 MLP（定理 3b）：* 非齐次激活（$\text{GELU}, \text{SiLU}$）与非零偏置破坏 $D_\ell$，仅余纯 $S_{d_\ell}$ 置换不变性，被 $\mathcal{M}_1\text{--}\mathcal{M}_4$ 与 `Z_align` 恒等保持。
- *Pre-RMSNorm ResMLP（定理 3c）：* 全局正交残差旋转 $Q \in O(d_{\text{model}})$ 以 $W_{\text{in}} \mapsto Q W_{\text{in}}$、$W_{\text{up},\ell} \mapsto W_{\text{up},\ell} Q^\top$、$W_{\text{down},\ell} \mapsto Q W_{\text{down},\ell}$、$W_{\text{out}} \mapsto W_{\text{out}} Q^\top$ 作用，同时逐块标量缩放 $\gamma_\ell > 0$ 被 Pre-RMSNorm 吸收（`RMSNorm(\gamma x) = RMSNorm(x)` `[118]`）；每一处缩并 $W_{\text{up},\ell} W_{\text{down},\ell}$ 恒等抵消 $Q^\top Q = I$，Gram 迹则抵消内部置换 $P_\ell$。
- *Pre-RMSNorm 多头 Transformer（定理 3d）：* 在每个注意力头 $h$ 内，$W_{Q,h} \mapsto M_h W_{Q,h} Q^\top$、$W_{K,h} \mapsto M_h^{-\top} W_{K,h} Q^\top$（$M_h \in GL(d_h)$）在模 $Q \in O(d_{\text{model}})$ 意义下保持双线性注意力核 $W_{Q,h}^\top W_{K,h}$；而 $W_{V,h} \mapsto N_h W_{V,h} Q^\top$、$W_{O,h} \mapsto Q W_{O,h} N_h^{-1}$（$N_h \in GL(d_h)$）在模 $Q$ 意义下保持 $W_{O,h} W_{V,h}$；头置换 $S_H$ 在跨头求和/排序不变量 `attn_qk_E_min` 与 `attn_vo_E_min` 中抵消。完整证明见 [`archive/papers_legacy/part1_v020_PAPER.md`](archive/papers_legacy/part1_v020_PAPER.md)（附录 A.3）。$\square$

### A.8 Part 1 定理 3e（Schur 引理精确 Haar $O(d)$ 耦合零分布）

设 $A, B \in \operatorname{Sym}^2(\mathbb{R}^d)$，其无迹部分为 $\tilde{A} = A - \frac{\operatorname{Tr}A}{d}I_d$ 与 $\tilde{B} = B - \frac{\operatorname{Tr}B}{d}I_d$，并设 $Q \sim \operatorname{Haar}(O(d))$。在共轭作用 $X \mapsto Q X Q^\top$ 下，$\operatorname{Sym}^2(\mathbb{R}^d)$ 分解为两个不等价的不可约 $O(d)$-表示：$\mathbb{R} I_d$（维数 $1$）与 $\operatorname{Sym}_0^2(\mathbb{R}^d)$（维数 $N_0 = \frac{d(d+1)}{2} - 1 = \frac{(d-1)(d+2)}{2}$）。由 Schur 引理，$O(d)$-等变映射 $X \mapsto \mathbb{E}_Q[\langle \tilde{A}, Q X Q^\top \rangle Q X Q^\top]$ 在 $\operatorname{Sym}_0^2(\mathbb{R}^d)$ 上必为标量倍 $c I_{\operatorname{Sym}_0^2}$。在 $\operatorname{Sym}_0^2(\mathbb{R}^d)$ 的一组标准正交基 $\{E_\alpha\}_{\alpha=1}^{N_0}$ 上取迹得 $c N_0 = \mathbb{E}_Q[\sum_\alpha \langle \tilde{A}, Q E_\alpha Q^\top \rangle^2] = \|\tilde{A}\|_F^2$，故 $c = \|\tilde{A}\|_F^2 / N_0$。与 $\tilde{B}$ 作内积即得精确均值与方差：
$$
\mathbb{E}_Q[\langle A, Q B Q^\top \rangle] = \frac{\operatorname{Tr}(A)\operatorname{Tr}(B)}{d}, \qquad
\operatorname{Var}_Q[\langle A, Q B Q^\top \rangle] = \frac{\|\tilde{A}\|_F^2 \|\tilde{B}\|_F^2}{N_0} = \frac{2}{(d-1)(d+2)}\|\tilde{A}\|_F^2 \|\tilde{B}\|_F^2.
$$
完整证明见 [`archive/papers_legacy/part1_v020_PAPER.md`](archive/papers_legacy/part1_v020_PAPER.md)（附录 A.4）。$\square$

### A.9 Part 1 定理 3f（LoRA $GL(r)$ 商与 Wishart 乘积均值比）

在 $\Delta W = B A$（$B \in \mathbb{R}^{d_{\text{out}} \times r}$，$A \in \mathbb{R}^{r \times d_{\text{in}}}$）与任意 $M \in GL(r)$ 下，$(B', A') = (BM, M^{-1}A)$ 严格保持 $\Delta W = B' A'$ 不变。取约简 QR 分解 $B = Q_B R_B$ 与 $A^\top = Q_A R_A$，则 $\Delta W$ 的非零奇异值等于 $r \times r$ 核心矩阵 $R_B R_A^\top$ 的奇异值（代价 $O(r^2(d_{\text{out}}+d_{\text{in}}))$），且恒 $GL(r)$-不变；前 $r$ 维列/行子空间 $\operatorname{col}(B), \operatorname{row}(A)$ 及其主夹角相似度 $C_{\text{LoRA}}^{\text{sub}}$ 亦然。对独立各向同性高斯因子 $B_{ij} \sim \mathcal{N}(0, \sigma_B^2)$、$A_{ij} \sim \mathcal{N}(0, \sigma_A^2)$（`[43, 48]`），有 $\mathbb{E}[\|\Delta W\|_F^2] = r d_{\text{out}} d_{\text{in}} \sigma_B^2 \sigma_A^2$，且 $\mathbb{E}[\|W_0 \Delta W^\top\|_F^2] = \frac{r}{d_{\text{out}}}\|W_0\|_F^2 \mathbb{E}[\|\Delta W\|_F^2]$，给出基权重—适配器谱对齐量 `Z_base` 的精确均值比各向同性零分布基线（在 6/6 视觉与文本 LoRA 单元上实现 `|Z_base| = 1.000`）。完整证明见 [`archive/papers_legacy/part1_v020_PAPER.md`](archive/papers_legacy/part1_v020_PAPER.md)（附录 A.5）。$\square$

### A.10 Part 1 命题 4 与定理 4b（输入旋转天花板与精确 $\mathcal{D}_{\text{WH}} \ge 1$）

- *命题 4（输入旋转天花板）：* 对任意正交输入旋转 $Q \in O(d_{\text{in}})$ 令 $\theta' = (W_1 Q, W_2, \dots, W_L)$。因 $\gamma = \mathcal{N}(0, I_{d_{\text{in}}})$ 具有 $O(d_{\text{in}})$ 不变性，有 $f_{\theta'}(z) = f_\theta(Qz) \stackrel{d}{=} f_\theta(z)$ 且 $\nabla_z f_{\theta'}(z) = (\nabla f_\theta)(Qz)\,Q$ 保持一切范数与协方差，令 $\mathcal{M}_1, \mathcal{M}_2, \mathcal{M}_3, \mathcal{M}_4, \mathcal{D}_{\text{WH}}$ 恒等不变，同时将输入概念子空间旋转为 $\mathcal{S}_0 \mapsto Q^\top \mathcal{S}_0$。因此无数据单模型诊断测量的是内部函数复杂度而非外部标签对齐度。
- *定理 4b（精确 Wiener–Hermite Dirichlet 粗糙度界 $\mathcal{D}_{\text{WH}} \ge 1$）：* 将每个坐标 $f_j \in L^2(\gamma)$ 按标准正交多元 Hermite 多项式 $\{H_\alpha\}_{\alpha \in \mathbb{N}_0^{d_{\text{in}}}}$ 展开为 $f_j(z) = \sum_\alpha c_{j,\alpha} H_\alpha(z)$。利用精确 Hermite 求导恒等式 $\partial_i H_\alpha = \sqrt{\alpha_i}\,H_{\alpha - e_i}$ 与正交归一性，
  $$
  \operatorname{Tr}\big(\operatorname{Cov}_\gamma f_\theta\big) = \sum_{j=1}^{d_{\text{out}}} \sum_{|\alpha| \ge 1} c_{j,\alpha}^2,
  \qquad
  \mathbb{E}_\gamma\big[\|\nabla_z f_\theta(z)\|_F^2\big] = \sum_{j=1}^{d_{\text{out}}} \sum_{|\alpha| \ge 1} |\alpha|\,c_{j,\alpha}^2.
  $$
  因每个非常数多重指标均满足 $|\alpha| \ge 1$，故 $\mathcal{D}_{\text{WH}}(f_\theta) = \frac{\sum_{|\alpha| \ge 1} |\alpha|\,\|c_\alpha\|_2^2}{\sum_{|\alpha| \ge 1} \|c_\alpha\|_2^2} \ge 1$，等号成立当且仅当 $f_\theta$ 严格仿射（仅含 $|\alpha| = 1$），且因所有非线性项满足 $|\alpha| \ge 2$ 而有 $\mathcal{D}_{\text{WH}} \ge 1 + \mathcal{F}_{\text{NL}}$。完整证明见 [`archive/papers_legacy/part1_v020_PAPER.md`](archive/papers_legacy/part1_v020_PAPER.md)（附录 A.6）。$\square$

### A.11 Part 2 定理 E1a–E1c（`GrassmannCore-ProjMean` 与 Voiculescu 自由概率体边缘）

- *定理 E1a（精确 $O(d)\times O(r)$ 与 $\gamma$-幅值不变性）：* 对第 $m$ 个模型的第一层前 $r_m$ 维右奇异子空间 $\mathcal{S}_m = \mathcal{S}_0 \oplus \mathcal{N}_m$ 及正交投影算子 $P_m = V_m V_m^\top$，任意左侧正交变换 $W_1^{(m)} \mapsto Q_m W_1^{(m)}$ 或任意缩放正交干扰幅值 $\gamma_m = \|E_m\|_{\text{op}}/\|A_m\|_{\text{op}} \in (0, \infty)$ 均保持 $P_m = \Pi_{\mathcal{S}_0} + \Pi_{\mathcal{N}_m}$ **恒等不变**（只要 $\mathcal{S}_0 \subseteq \mathcal{S}_m$）。因此 $\bar{P} = \frac{1}{M}\sum_{m=1}^M P_m = \Pi_{\mathcal{S}_0} + \frac{1}{M}\sum_{m=1}^M \Pi_{\mathcal{N}_m}$ 在 $\mathcal{S}_0$ 上取特征值 $1$，且与 $\gamma_m$ 完全无关。
- *定理 E1b（Voiculescu 自由概率干扰体边缘）：* 在维数为 $D = d_{\text{in}} - r$ 的正交补空间 $\mathcal{S}_0^\perp$ 中，设 $Q_1, \dots, Q_M$ 为秩 $r_{\text{nuis}}$、纵横比 $\alpha = r_{\text{nuis}} / D \in (0, 1)$ 的独立 Haar 正交投影算子。当 $D \to \infty$ 时，$\{Q_m\}_{m=1}^M$ 渐近自由 `[9, 18, 22, 23]` 且服从相同的 Bernoulli($\alpha$) 谱测度 $\mu_\alpha = (1-\alpha)\delta_0 + \alpha \delta_1$。$\mu_\alpha$ 的 Voiculescu $R$-变换为 $R_\alpha(w) = \frac{w - 1 + \sqrt{(w-1)^2 + 4\alpha w}}{2w}$；由自由加性得 $R_{\sum Q_m}(w) = M R_\alpha(w)$，经 Stieltjes 变换反演即得 $\frac{1}{M}\sum_{m=1}^M Q_m$ 绝对连续体支撑的精确边缘：
  $$
  \lambda_\pm^{\text{free}}(M, \alpha) = \frac{1 + (M-2)\alpha \pm 2\sqrt{(M-1)\alpha(1-\alpha)}}{M} \in [0, 1].
  $$
  注意 $\lambda_+^{\text{free}} < 1 \iff (M-1)(1-\alpha) > 1 - (M-1)\alpha \iff M > (1-\alpha)^{-1}$，这精确解释了分离阈值 $M_{\text{crit}} = \lceil (1-\alpha)^{-1} \rceil$。
- *定理 E1c（逐维 `DeflatedNull`）：* 在有限 $D$ 下，将 $\lambda_k(\bar{P})$ 逐维比对经已接受 $k-1$ 维去势（deflated）后的 $B$ 组独立 Haar 投影系综的经验分位数，可在兼顾有限 $D$ 边缘涨落的同时控制族错误率。完整证明见 [`archive/papers_legacy/part2_extraction_v010_PAPER.md`](archive/papers_legacy/part2_extraction_v010_PAPER.md)（附录 A.1）。$\square$

### A.12 Part 2 定理 E2a–E2d（可辨识性、混杂因子不可能性与自适应探针）

- *定理 E2a（第一层充要可辨识性）：* 精确恢复 $\ker(\bar{P} - I) = \mathcal{S}_0$ 成立当且仅当：(i) 全概念支撑 $\mathcal{S}_0 \subseteq \bigcap_{m=1}^M \mathcal{S}_m$，(ii) 严格秩上限 $r < d_{\text{in}}$ 且 $r_{\text{nuis}} < D$，以及 (iii) 零公共干扰 $\bigcap_{m=1}^M \mathcal{N}_m = \{0\}$（对 Haar $\mathcal{N}_m$ 几乎必然成立当且仅当 $M \ge M_{\text{crit}} = \lceil (1-\alpha)^{-1}\rceil$）。
- *定理 E2b（无混杂不可能性）：* 若全部 $M$ 个模型除 $\mathcal{S}_0$ 外还共享一个可交换干扰子空间 $\mathcal{S}_c \subset \mathcal{S}_0^\perp$，则仅凭 $\{[\theta^{(m)}]\}_{m=1}^M$ 无法在代数上区分 $\mathcal{S}_0$ 与 $\mathcal{S}_c$：任何在 $\mathcal{S}_0$ 与 $\mathcal{S}_c$ 联合重标下不变的估计量必返回 $\mathcal{S}_0 \oplus \mathcal{S}_c$（重叠度受限于 $\le r/(r+r_c)$，对应 Part 2 `P2` 中的 `0.48 -> 1.00`）。
- *定理 E2c（$\mathbb{Z}_p$ 离散 DFT 频率重叠）：* 在模加 $\mathbb{Z}_p$ 上，每个已顿悟模型选取一组傅里叶频率子集 $\Omega_m \subset \{1, \dots, (p-1)/2\}$ `[42, 79, 119]`。`ProjMean` 恢复的共享交集精确为 $\operatorname{span}\{\cos(\frac{2\pi k \cdot}{p}), \sin(\frac{2\pi k \cdot}{p}) : k \in \bigcap_{m=1}^M \Omega_m\}$，当 $\bigcap_m \Omega_m = \emptyset$ 时归零（未配对稀疏频率多重性）。
- *定理 E2d（权重锚定 `adaptive_probe_sigma`）：* 对权重为 $w_i$、负偏置为 $b_i < 0$ 的第一层神经元，高斯探针 $z \sim \mathcal{N}(0, \sigma^2 I_{d_{\text{in}}})$ 以概率 $\bar{\Phi}(-b_i / (\sigma \|w_i\|_2))$ 激活神经元 $i$。置 $\sigma = \max(1.0, c_{\text{probe}} \cdot \operatorname{median}_i(|b_i| / \|w_i\|_2))$ 可在任意负偏置下一致保证 $\mathbb{P}(w_i^\top z + b_i > 0) \ge \bar{\Phi}(1/c_{\text{probe}}) > 0$。完整证明见 [`archive/papers_legacy/part2_extraction_v010_PAPER.md`](archive/papers_legacy/part2_extraction_v010_PAPER.md)（附录 A.2）。$\square$

### A.13 Part 2 定理 E2e（`Zero-Diag Gram` 与 Transformer 双线性拉回）

设 $E_1, E_2 \in \mathbb{R}^{V \times d_{\text{model}}}$ 为两个独立初始化 Transformer 的离散词元嵌入（$d_{\text{model}} > \operatorname{rank}(E_m)$）。正交 Procrustes 对齐 $\max_{Q \in O(d_{\text{model}})} \langle E_1 Q, E_2 \rangle$ 会将虚假对齐吸收入 $E_m$ 的 $(d_{\text{model}} - r)$ 维零空间。改用词元 Gram 矩阵 $G_m = E_m E_m^\top \in \mathbb{R}^{V \times V}$，它们是**精确的 $O(d_{\text{model}})$ 不变量**（$E_m Q (E_m Q)^\top = E_m E_m^\top$）。对在词表置换 $\Pi \in S_V$ 下检验的离散词元，将对角线归零并减去非对角均值可得满足 $\sum_{i \neq j} (\widetilde{G}_m^{\text{off}})_{ij} = 0$ 与 $(\widetilde{G}_m^{\text{off}})_{ii} = 0$ 的 $\widetilde{G}_m^{\text{off}}$。在均匀随机置换 $\Pi \sim \operatorname{Unif}(S_V)$ 下，每个有序对 $(i, j)$（$i \neq j$）均匀映射至全体 $V(V-1)$ 个非对角对上，给出精确零期望：
$$
\mathbb{E}_\Pi\big[\langle \widetilde{G}_1^{\text{off}}, \Pi \widetilde{G}_2^{\text{off}} \Pi^\top \rangle\big]
= \frac{1}{V(V-1)} \left(\sum_{i \neq j} (\widetilde{G}_1^{\text{off}})_{ij}\right)\left(\sum_{k \neq l} (\widetilde{G}_2^{\text{off}})_{kl}\right) = 0.
$$
对连续输入 $X \in \mathbb{R}^{d_{\text{in}} \times d_{\text{model}}}$，减去迹部分所得 $\widetilde{G}_m^{\text{tr}} = G_m - \frac{\operatorname{Tr}G_m}{d_{\text{in}}} I_{d_{\text{in}}}$ 满足定理 3e 的精确 Schur 零分布方差 $\frac{2}{(d_{\text{in}}-1)(d_{\text{in}}+2)}$。最后，通过 $\mathcal{K}_{QK}^{(h)} = E W_{Q,h}^\top W_{K,h} E^\top$ 与 $\mathcal{K}_{VO}^{(h)} = E W_{O,h} W_{V,h} E^\top$ 将注意力双线性型拉回至词元空间，恒等抵消 $Q \in O(d_{\text{model}})$ 与 $GL(d_h)$ 头规范。完整证明见 [`archive/papers_legacy/part2_extraction_v010_PAPER.md`](archive/papers_legacy/part2_extraction_v010_PAPER.md)（附录 A.2.5）。$\square$

### A.14 Part 2 定理 E3a–E3b（Depth-$k^* \ge 2$ 菱形护城河与 `PR-CondRepCore`）

- *定理 E3a（菱形护城河 Depth-2 下界）：* 考虑 $L_1$ 菱形护城河特征 $v_j(s) = ||s_{2j}| + |s_{2j+1}| - c_1| - \mu_2$（$c_1 = \sqrt{2/\pi}\cdot 2$）。因 $v_j$ 对坐标符号翻转不变且沿包围有界菱形的 $|s_{2j}| + |s_{2j+1}| = c_1$ 存在 $4$ 条非光滑折痕，任何受限于 $r_1$ 维线性预投影且缺少第二层非线性折叠的单隐层 ReLU 表示均承受远离 $0$ 的严格正 $L^2(\gamma)$ 逼近误差；而双层 ReLU 回路在第一层计算 $|s_k| = \operatorname{ReLU}(s_k) + \operatorname{ReLU}(-s_k)$、第二层精确计算 $|u - c_1| = \operatorname{ReLU}(u - c_1) + \operatorname{ReLU}(c_1 - u)$。
- *定理 E3b（`PR-CondRepCore` 活跃 PR 受限 Haar 零分布）：* 在第 $\ell \ge 2$ 层，记 $\widetilde{H}_\ell^{(m)} = (I - B_{<\ell}B_{<\ell}^\top)\bar{H}_\ell^{(m)}$ 为对第 $(<\ell)$ 层残差化后的激活。设 $W_\ell^{(m)}$ 具有有效活跃子空间 $V_{\text{eff}} \in \operatorname{St}(r_{\text{eff}}, d_{\ell-1})$（$r_{\text{eff}} = \lceil \operatorname{PR}(H_{\ell-1}^{(m)}) \rceil$）。在 $\mathbb{R}^{d_{\ell-1}}$ 上施加全 Haar 旋转会将活跃坐标混入死/未用的正交补 $\Pi_{\text{eff}}^\perp$，从而人为压低零分布 CCA 分数；将零分布延续旋转限制为 $Q_{\text{full}}^{(b)} = V_{\text{eff}} Q_b V_{\text{eff}}^\top + \Pi_{\text{eff}}^\perp$（$Q_b \sim \operatorname{Haar}(O(r_{\text{eff}}))$）既精确保持边际激活协方差范数与参与比，又在活跃子空间内彻底随机化所有层间连接，给出用于检验真实第 $\ell$ 层共享计算的精确校准统计量 $Z_{\text{cond}}(\ell)$。完整证明见 [`archive/papers_legacy/part2_extraction_v010_PAPER.md`](archive/papers_legacy/part2_extraction_v010_PAPER.md)（附录 A.3）。$\square$

### A.15 Part 2 定理 E4a–E4d（`DirectSum_2r` 与 Welch 下界 `ETF-Comp`）

- *定理 E4a（`DirectSum_2r` 零干扰区 I）：* 当 $\rho_{\text{ReLU}} = 2Mr/d \le 1$ 时，选取 $M$ 个相互正交的 Stiefel 块 $Q_1, \dots, Q_M \in \operatorname{St}(r, d/2)$（$Q_a^\top Q_b = \delta_{ab} I_r$）并置 $W_{\text{DS}} = \frac{1}{\sqrt{2}}\sum_{a=1}^M [Q_a U_a;\; -Q_a U_a]$，即可将 $d$ 个隐神经元划分为 $M$ 个零跨概念干扰的不交对极子空间，并具精确逐概念线性读出 $Q_a^\top(h_+^{(1)} - h_+^{(2)}) = U_a x$，实现零重训双线性交叉任务 $B^{(a \otimes b)}(U_a x, U_b x)$。
- *定理 E4b–E4d（`ETF-Comp` 弦距 Welch 下界与稠密线性信噪比）：* 当 $\rho_{\text{lin}} = Mr/d > 1$ 时，任意 $M$ 个 $r$ 维子空间 $\{Q_a\}_{a=1}^M \subset \operatorname{St}(r, d)$ 均满足 Conway–Hardin–Sloane 弦距 Welch 下界 `[24, 108]`：
  $$
  \max_{a \neq b} \|Q_a^\top Q_b\|_F^2 \;\ge\; \frac{1}{M(M-1)}\sum_{a \neq b} \|Q_a^\top Q_b\|_F^2
  = \frac{\operatorname{Tr}\!\big((\sum_{a=1}^M Q_a Q_a^\top)^2\big) - Mr}{M(M-1)}
  \;\ge\; \frac{\frac{(Mr)^2}{d} - Mr}{M(M-1)} = \frac{r(\rho_{\text{lin}} - 1)}{M - 1},
  $$
  由对 $\sum_{a=1}^M Q_a Q_a^\top$ 特征值应用 Cauchy–Schwarz 不等式得出，**等号成立当且仅当** (i) 所有成对重叠度 $\|Q_a^\top Q_b\|_F^2$ 相等（等角）且 (ii) $\sum_{a=1}^M Q_a Q_a^\top = \rho_{\text{lin}} I_d$（紧框架；因此**每当输入概念子空间 $\{U_a\}_{a=1}^M$ 相互正交时**，$W_{\text{comp}}^{\text{ETF}} (W_{\text{comp}}^{\text{ETF}})^\top = \rho_{\text{lin}}^{-1}\sum_{a=1}^M Q_a Q_a^\top = I_d \implies \kappa_2 = 1.000$！）。在全部 $M$ 个各向同性单位方差概念同时稠密激活 $h = \sum_{b=1}^M Q_b z_b$ 时，向 $Q_a$ 投影得到信号能量 $\mathbb{E}\|z_a\|_2^2 = r$ 与总干扰能量 $\sum_{b \neq a} \|Q_a^\top Q_b\|_F^2 = r(\rho_{\text{lin}} - 1)$，给出精确稠密线性信噪比天花板 $\operatorname{SNR}_{\text{lin}} = \frac{1}{\rho_{\text{lin}} - 1}$（$\rho_{\text{lin}} = 2$ 时为 `0 dB`）。完整证明见 [`archive/papers_legacy/part2_extraction_v010_PAPER.md`](archive/papers_legacy/part2_extraction_v010_PAPER.md)（附录 A.4）。$\square$

### A.16 Part 3 定理 I1a–I1b（$\mathcal{W}_{\text{eff}}$ 与 RKHS 顿悟相变）

- *定理 I1a（有效窗口 $\mathcal{W}_{\text{eff}}$）：* 在 Lazy-NTK 极限 $\alpha_{\text{lazy}} \to \infty$ `[20, 54]` 下，参数位移以 $O(\alpha_{\text{lazy}}^{-1})$ 缩放，将第一层特征投影算子冻结在随机初始化处（$\operatorname{ov}(\mathcal{S}_1, \mathcal{S}_0) \to r/d_{\text{in}}$）。反之，在具有有界损失梯度 Lipschitz 常数 $L_g$ 的 2-齐次 ReLU MLP 上，耦合 $L_2$ 权重衰减 $\lambda_{\text{wd}} > \lambda_{\max}^{\text{L2}}$ 时原点 $\theta = 0$ 变为全局吸引子（而在解耦 AdamW 下，一旦 $\lambda_{\text{wd}} > \lambda_{\max}^{\text{AdamW}}(\epsilon_{\text{Adam}})$，收缩步长 $\eta\lambda_{\text{wd}}\theta_t$ 即压倒有界 Adam 更新 $|\Delta_{\text{Adam}}| \le \eta$）。介于两者之间的正是 SGD 既能逃离惰性停滞又能避免 WD 坍塌的富特征学习窗口 $\mathcal{W}_{\text{eff}}$。
- *定理 I1b（RKHS Schur 补顿悟相变）：* 设 $K_n \succ 0$ 为 $n$ 个训练样本上的核 Gram 矩阵，其最小范数 RKHS 插值解满足 $\|f_n\|_{\mathcal{H}}^2 = y_n^\top K_n^{-1} y_n$。追加一个核向量为 $k_n$、Schur 补为 $s_{n+1} = K(x_{n+1}, x_{n+1}) - k_n^\top K_n^{-1} k_n > 0$ 的新样本 $(x_{n+1}, y_{n+1})$ 满足精确分块求逆恒等式
  $$
  \|f_{n+1}\|_{\mathcal{H}}^2 - \|f_n\|_{\mathcal{H}}^2 = \frac{\big(y_{n+1} - \hat{f}_n(x_{n+1})\big)^2}{s_{n+1}} \ge 0,
  $$
  每当记忆解未能预测 $y_{n+1}$ 时严格为正。故记忆解的 RKHS 参数范数随数据比例 $f = n/N_{\text{tot}}$ 严格单调递增，而 $\mathbb{Z}_p$ 上紧凑的结构化傅里叶电路具有常数 $O(1)$ 范数；两条范数曲线的交点定义临界顿悟阈值 $f_{\text{crit}}(p)$，超过该阈值后权重衰减偏爱泛化电路 `[42, 71, 90]`。完整证明见 [`archive/papers_legacy/part3_instantiation_v010_PAPER.md`](archive/papers_legacy/part3_instantiation_v010_PAPER.md)（附录 A.1）。$\square$

### A.17 Part 3 定理 I2a–I2b（1-bit 尺度商去噪与 Probit 抖动校准）

- *定理 I2a（1-bit 乘性尺度商去噪）：* 系定理 U1(2a)–(3) 在 $G_{\text{noise}} = \mathbb{R}_{>0}$ 与 $\mathcal{H}_0 = \{0\}$ 时的特例：对 $y = \alpha(x_\perp)\xi f(z)$（$\alpha\xi > 0$），$\operatorname{sign}(y) = \operatorname{sign}(f(z))$ 100% 消除了正交重尾乘性方差，而连续 MSE/Huber 回归器承受正比于 $\operatorname{Var}(\alpha(x_\perp)\xi)\mathbb{E}[f(z)^2]$ 的超额方差，将权重拉入 $\mathcal{S}_0^\perp$ `[47, 87–89, 103]`。
- *定理 I2b（含噪动力学序列上的 Probit 抖动校准）：* 考虑离散时间 Ornstein–Uhlenbeck / 线性高斯状态空间序列 $x_{1:T}$，其潜 Kalman 后验为 $v_T \mid x_{1:T} \sim \mathcal{N}(\hat{v}_T, \Sigma_T)$，含噪未来标量目标为 $y = u^\top v_T + \varepsilon_s$（$\varepsilon_s \sim \mathcal{N}(0, \sigma_s^2)$ 独立于 $x_{1:T}$）。则 $y \mid x_{1:T} \sim \mathcal{N}(u^\top \hat{v}_T, \sigma_{\text{eff}}^2)$，其中 $\sigma_{\text{eff}}^2 = u^\top \Sigma_T u + \sigma_s^2 > 0$。故 BCE 损失下的贝叶斯最优 1-bit 逻辑预测器为精确 Probit 抖动：
  $$
  g^*(x_{1:T}) = \operatorname{logit}\!\Big(\mathbb{P}(y > 0 \mid x_{1:T})\Big) = \operatorname{logit}\!\left(\Phi\!\left(\frac{u^\top \hat{v}_T}{\sigma_{\text{eff}}}\right)\right),
  $$
  它是*幅值* $u^\top \hat{v}_T$（而不仅是符号！）的严格单调光滑函数，从而允许 1-bit BCE 模型恢复连续线性 Kalman 漂移估计——前提是主干后不存在抹除 $\hat{v}_T$ 范数的 `RMSNorm`。完整证明见 [`archive/papers_legacy/part3_instantiation_v010_PAPER.md`](archive/papers_legacy/part3_instantiation_v010_PAPER.md)（附录 A.2）。$\square$

### A.18 Part 3 定理 I3a–I3c 与 I4a–I4b（再实例化、收缩与闭环 $\Delta_{\text{rev}}$）

- *定理 I3a（锥精确 `ETF` 再实例化）：* 由定理 U1(1)，将提取基 $\widehat{U}_0$ 编译至典型对极紧框架 $W_{\text{core}}^{\text{ETF}} = \sqrt{\frac{2d}{r}} F_{\text{anti}} \widehat{U}_0$ 可达成 $\delta_{\text{cone}} = 0$（$\kappa_2 = 1.000$、$\mu_{\text{dead}} = 0$、$\mathcal{A}_{\text{cone}} = \frac{1}{2r}$），在冻结核心读出下严格优于半空间偏斜、秩亏或病态核心。
- *定理 I3b–I3c（锚定收缩 vs 无锚定自繁衍扩散）：* 在约束锚定 `ProjMean + ETF` 下跨越各代 $g = 0, 1, \dots, G-1$ 时，若满足收缩假设 `(H-Cont)`（$c_0 < \Delta_{\text{emp}} - 2\delta_{\max}$，有限样本子代提取噪声受限于 $\varepsilon_\infty$），则主夹角子空间缺陷 $\varepsilon_g := \delta_{\text{sub}}(\widehat{\mathcal{S}}_0^{(g)}, \mathcal{S}_0)$ 满足仿射收缩递推 $\varepsilon_{g+1} \le \rho_{\text{con}} \varepsilon_g + \varepsilon_\infty$（$\rho_{\text{con}} < 1$），从而给出一致有界误差 $\varepsilon_g \le \rho_{\text{con}}^g \varepsilon_0 + \frac{\varepsilon_\infty}{1-\rho_{\text{con}}}$ 并能从受污染初值 $\varepsilon_0 \gg 0$ 自愈。反之，在第 $g$ 代生成的 $n_{\text{sb}}$ 个合成标签上从头训练的新学生 `PureSelfBreed`（`init = None`, $M=1$）每步都会累积独立的各向同性 Grassmann 估计噪声，在 $\operatorname{Gr}(r, d_{\text{in}})$ 上形成每步方差 $\sigma_{\text{drift}}^2 = \Theta((d_{\text{in}} - r)/n_{\text{sb}})$ 的类鞅随机游走并最终导致模型坍塌 `[8, 28, 29, 41, 98]`。
- *定理 I4a–I4b（闭环可逆性缺陷 $\Delta_{\text{rev}}$）：* 设 $h_{\text{Oracle}}(x) = \operatorname{ReLU}(W_{\text{Oracle}}^{\text{ETF}} x)$ 与 $h_{\text{core}}(x) = \operatorname{ReLU}(W_{\text{core}} x)$ 具有相等的 Frobenius 范数。由 $\operatorname{ReLU}$ 的 $1$-Lipschitz 性质与 $\widehat{\mathcal{S}}_0, \mathcal{S}_0$ 间的正交对齐，读出特征差异清晰分解为子空间失配 $\delta_{\text{sub}}$、几何锥/条件数失真 $\delta_{\text{cone}}$ 及有限样本优化盆地差距 $\delta_{\text{basin}}$：
  $$
  \delta_{\text{func}} := \max\!\big(0,\; \mathcal{T}_{\text{FR}}(\text{Oracle\_ETF}) - \mathcal{T}_{\text{FR}}(W_{\text{core}})\big) \;\le\; C_{\text{sub}}\,\delta_{\text{sub}} + C_{\text{cone}}\,\delta_{\text{cone}} + \delta_{\text{basin}},
  $$
  并在空核心极限 $\hat{r} = 0$ 处达到精确极大边界值 $(\delta_{\text{sub}}, \delta_{\text{cone}}) = (\sqrt{2},\; 2 - 1/r)$（与活跃秩坍塌时 $\mu_{\text{dead}} \to 1$ 且 $\kappa_2|_{\widehat{\mathcal{S}}_0} \to r$ 的极限相吻合）。完整证明见 [`archive/papers_legacy/part3_instantiation_v010_PAPER.md`](archive/papers_legacy/part3_instantiation_v010_PAPER.md)（附录 A.3–A.4）。$\square$

---

## 参考文献（References）

1. Abbe, E., Boix-Adserà, E., & Misiakiewicz, T. (2022). *The merged-staircase property.* COLT 2022. [arXiv:2202.08658](https://arxiv.org/abs/2202.08658)
2. Abbe, E., Boix-Adserà, E., & Misiakiewicz, T. (2023). *SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics.* COLT 2023. [arXiv:2302.11055](https://arxiv.org/abs/2302.11055)
3. Abbe, E., Cornacchia, E., & Lotfi, A. (2023). *Provable advantage of curriculum learning on parity targets with mixed inputs.* NeurIPS 2023. [arXiv:2306.16921](https://arxiv.org/abs/2306.16921)
4. Absil, P.-A., Mahony, R., & Sepulchre, R. (2004). *Riemannian geometry of Grassmann manifolds with a view on algorithmic computation.* Acta Appl. Math., 80(2), 199–220.
5. Adler, J., & Shavit, N. (2024). *On the complexity of neural computation in superposition.* [arXiv:2409.15318](https://arxiv.org/abs/2409.15318)
6. Ahuja, K., Mahajan, D., Wang, Y., & Bengio, Y. (2023). *Interventional causal representation learning.* ICML 2023. [arXiv:2209.11924](https://arxiv.org/abs/2209.11924)
7. Ainsworth, S. K., Hayase, J., & Srinivasa, S. (2023). *Git Re-Basin: Merging Models modulo Permutation Symmetries.* ICLR 2023. [arXiv:2209.04836](https://arxiv.org/abs/2209.04836) · [`samuela/git-re-basin`](https://github.com/samuela/git-re-basin)
8. Alemohammad, S., et al. (2024). *Self-consuming generative models go MAD.* ICLR 2024. [arXiv:2307.01850](https://arxiv.org/abs/2307.01850)
9. Arizmendi, O., Fujie, K., Perales, D., & Ueda, Y. (2025). *$S$-transform in Finite Free Probability.* [arXiv:2408.09337](https://arxiv.org/abs/2408.09337)
10. Ash, J. T., & Adams, R. P. (2020). *On warm-starting neural network training.* NeurIPS 2020. [arXiv:1910.08475](https://arxiv.org/abs/1910.08475)
11. Ashkboos, S., Croci, M. L., Nascimento, M. G. d., Hoefler, T., & Hensman, J. (2024). *SliceGPT: Compress Large Language Models by Deleting Rows and Columns.* ICLR 2024. [arXiv:2401.15024](https://arxiv.org/abs/2401.15024)
12. Baik, J., Ben Arous, G., & Péché, S. (2005). *Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices.* Annals of Probability, 33(5):1643–1697.
13. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). *Curriculum learning.* ICML 2009.
14. Björck, Å., & Golub, G. H. (1973). *Numerical methods for computing angles between linear subspaces.* Math. Comp., 27(123), 579–594.
15. Bushnaq, L., Braun, D., & Sharkey, L. (2025). *Stochastic Parameter Decomposition (`SPD`).* [arXiv:2506.20790](https://arxiv.org/abs/2506.20790) · [`goodfire-ai/spd`](https://github.com/goodfire-ai/spd)
16. Cagnetta, F., Petrini, L., Tomasini, U. M., Favero, A., & Wyart, M. (2024). *How deep neural networks learn compositional data: The Random Hierarchy Model.* Phys. Rev. X, 14, 031001. [arXiv:2307.02129](https://arxiv.org/abs/2307.02129)
17. Casazza, P. G., & Kutyniok, G. (2004). *Frames of subspaces.* Contemp. Math., 345, 87–113.
18. Chhaibi, R., Daouda, T., & Kahn, E. (2022). *Free Probability for Predicting the Performance of Feed-Forward Fully Connected Neural Networks.* NeurIPS 2022.
19. Chizat, L., & Bach, F. (2020). *Implicit Bias of Gradient Descent for Wide Two-Layer Neural Networks Trained with the Logistic Loss.* COLT 2020.
20. Chizat, L., Oyallon, E., & Bach, F. (2019). *On lazy training in differentiable programming.* NeurIPS 2019. [arXiv:1812.07956](https://arxiv.org/abs/1812.07956)
21. Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). *Power-law distributions in empirical data.* SIAM Review, 51(4):661–703.
22. Collins, B. (2005). *Product of random projections, Jacobi ensembles and universality problems arising from free probability.* Probab. Theory Relat. Fields, 133:315–344.
23. Collins, B., & Hayase, T. (2023). *Asymptotic Freeness of Layerwise Jacobians Caused by Invariance of Multilayer Perceptron: The Haar Orthogonal Case.* Commun. Math. Phys.
24. Conway, J. H., Hardin, R. H., & Sloane, N. J. A. (1996). *Packing lines, planes, etc.: Packings in Grassmannian spaces.* Exp. Math., 5(2), 139–159.
25. Cruttwell, G. S. H., et al. (2021). *Categorical foundations of gradient-based learning.* [arXiv:2103.01931](https://arxiv.org/abs/2103.01931)
26. Dhillon, I. S., Heath, R. W., Strohmer, T., & Tropp, J. A. (2008). *Constructing packings in Grassmannian manifolds via alternating projection.* Exp. Math., 17(1), 9–35. [arXiv:0709.0535](https://arxiv.org/abs/0709.0535)
27. Ding, F., Denain, J.-S., & Steinhardt, J. (2021). *Grounding representation similarity through statistical testing.* NeurIPS 2021. [arXiv:2108.01661](https://arxiv.org/abs/2108.01661)
28. Dohmatob, E., Feng, Y., & Kempe, J. (2024). *Model collapse demystified: The case of regression.* NeurIPS 2024. [arXiv:2402.07712](https://arxiv.org/abs/2402.07712)
29. Dohmatob, E., Feng, Y., Yang, P., Charton, F., & Kempe, J. (2024). *A tale of tails.* ICML 2024. [arXiv:2402.07043](https://arxiv.org/abs/2402.07043)
30. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT).* ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
31. Eldar, Y. C., Kuppinger, P., & Bölcskei, H. (2010). *Block-sparse signals: Uncertainty relations and efficient recovery.* IEEE Trans. Signal Process., 58(6), 3042–3054.
32. Elhage, N., et al. (2021). *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
33. Elhage, N., et al. (2022). *Toy Models of Superposition.* Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)
34. Entezari, R., Sedghi, H., Saukh, O., & Neyshabur, B. (2022). *The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks.* ICLR 2022. [arXiv:2110.06296](https://arxiv.org/abs/2110.06296)
35. Fumero, M., et al. (2023). *Leveraging sparse and shared feature activations for disentangled representation learning.* NeurIPS 2023. [arXiv:2304.07939](https://arxiv.org/abs/2304.07939)
36. Furlanello, T., et al. (2018). *Born again neural networks.* ICML 2018. [arXiv:1805.04770](https://arxiv.org/abs/1805.04770)
37. Galanti, T., György, A., & Hutter, M. (2022). *On the role of neural collapse in transfer learning.* ICLR 2022. [arXiv:2112.15121](https://arxiv.org/abs/2112.15121)
38. Gao, L., et al. (2025). *Weight-sparse transformers have interpretable circuits.* [arXiv:2511.13653](https://arxiv.org/abs/2511.13653)
39. Gargiulo, A. A., et al. (2025). *Task singular vectors.* CVPR 2025. [arXiv:2412.00081](https://arxiv.org/abs/2412.00081) · [`AntoAndGar/task_singular_vectors`](https://github.com/AntoAndGar/task_singular_vectors)
40. Gavish, M., & Donoho, D. L. (2014). *The Optimal Hard Threshold for Singular Values is $4/\sqrt{3}$.* IEEE Trans. Inf. Theory, 60(8):5040–5053.
41. Gerstgrasser, M., et al. (2024). *Is model collapse inevitable?* [arXiv:2404.01413](https://arxiv.org/abs/2404.01413)
42. Gromov, A. (2023). *Grokking modular arithmetic.* [arXiv:2301.02679](https://arxiv.org/abs/2301.02679)
43. Hanin, B., & Nica, M. (2020). *Products of Many Large Random Matrices and Gradients in Deep Neural Networks.* Commun. Math. Phys., 376(1):287–322.
44. Hänni, K., Mendel, J., Vaintrob, D., & Chan, L. (2024). *Mathematical models of computation in superposition.* ICML 2024 Workshop. [arXiv:2408.05451](https://arxiv.org/abs/2408.05451)
45. Hermann, K. L., & Lampinen, A. K. (2020). *What shapes feature representations?* NeurIPS 2020. [arXiv:2006.12433](https://arxiv.org/abs/2006.12433)
46. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network.* [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
47. Hodgkinson, L., & Mahoney, M. W. (2021). *Multiplicative noise and heavy tails in stochastic optimization.* ICML 2021. [arXiv:2006.06293](https://arxiv.org/abs/2006.06293)
48. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
49. Hu, Y., Goel, K., Killiakov, V., & Yang, Y. (2025). *Eigenspectrum Analysis of Neural Networks without Aspect Ratio Bias (FARMS).* [arXiv:2506.06280](https://arxiv.org/abs/2506.06280)
50. Hutchinson, M. F. (1990). *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines.* Communications in Statistics — Simulation and Computation, 19(2):433–450.
51. Hyvärinen, A., Sasaki, H., & Turner, R. E. (2019). *Nonlinear ICA using auxiliary variables and generalized contrastive learning.* AISTATS 2019. [arXiv:1805.08651](https://arxiv.org/abs/1805.08651)
52. Ilharco, G., et al. (2023). *Editing models with task arithmetic.* ICLR 2023. [arXiv:2212.04089](https://arxiv.org/abs/2212.04089)
53. Jacot, A. (2023). *Bottleneck Structure in Learned Features: Low-Dimension vs Regularity Tradeoff.* NeurIPS 2023.
54. Jacot, A., Gabriel, F., & Hongler, C. (2018). *Neural tangent kernel.* NeurIPS 2018. [arXiv:1806.07572](https://arxiv.org/abs/1806.07572)
55. Johnstone, I. M. (2001). *On the distribution of the largest eigenvalue in principal components analysis.* Annals of Statistics, 29(2):295–327.
56. Kaushik, P., Chaudhari, S., Vaidya, A., Chellappa, R., & Yuille, A. (2025). *The universal weight subspace hypothesis.* [arXiv:2512.05117](https://arxiv.org/abs/2512.05117) · [`toshi2k2/unisub`](https://github.com/toshi2k2/unisub)
57. Khemakhem, I., Kingma, D. P., Monti, R. P., & Hyvärinen, A. (2020). *Variational autoencoders and nonlinear ICA.* AISTATS 2020. [arXiv:1907.04809](https://arxiv.org/abs/1907.04809)
58. Koh, P. W., et al. (2020). *Concept bottleneck models.* ICML 2020. [arXiv:2007.04612](https://arxiv.org/abs/2007.04612)
59. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). *Similarity of Neural Network Representations Revisited (CKA).* ICML 2019. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
60. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images (CIFAR-10).* Technical Report, University of Toronto.
61. Kunin, D., Sagastuy-Brena, J., Ganguli, S., Yamins, D. L. K., & Tanaka, H. (2021). *Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics.* ICLR 2021.
62. Lachapelle, S., et al. (2023). *Synergies between disentanglement and sparsity: Multi-task learning.* ICML 2023. [arXiv:2211.14666](https://arxiv.org/abs/2211.14666)
63. Li, X., Grandvalet, Y., Davoine, F., Cheng, J., Cui, Y., Zhang, H., Belongie, S., Li, Y.-H., & Hoyer, G. (2020). *RIFLE: Backpropagation in Depth for Deep Transfer Learning through Re-Initializing the Fully-connected LayEr.* ICML 2020. [arXiv:2002.11895](https://arxiv.org/abs/2002.11895)
64. Li, Y., Peng, Z., Zhang, X., Guo, H., Duan, Y., & Shi, Z. (2026). *When shared knowledge hurts: Spectral over-accumulation in model merging (SVC).* ICML 2026. [arXiv:2602.05536](https://arxiv.org/abs/2602.05536) · [`lyymuwu/SVC`](https://github.com/lyymuwu/SVC)
65. Li, Z., Qi, Y., Tian, X., & Geng, X. (2026). *Model merging in the essential subspace (ESM).* CVPR 2026. [arXiv:2602.20208](https://arxiv.org/abs/2602.20208) · [`kiddo127/ESM`](https://github.com/kiddo127/ESM)
66. Liu, Y., Liu, Z., & Gore, J. (2025). *Superposition Yields Robust Neural Scaling.* NeurIPS 2025. [arXiv:2505.10465](https://arxiv.org/abs/2505.10465)
67. Liu, Z., Michaud, E. J., & Tegmark, M. (2022). *Omnigrok.* [arXiv:2210.01117](https://arxiv.org/abs/2210.01117)
68. Locatello, F., et al. (2019). *Challenging common assumptions in the unsupervised learning of disentangled representations.* ICML 2019. [arXiv:1811.12359](https://arxiv.org/abs/1811.12359)
69. Lu, H., Zhou, Y., Liu, S., Wang, Z., Mahoney, M. W., & Yang, Y. (2024). *AlphaPruning: Using Heavy-Tailed Self Regularization Theory for Improved Layer-wise Pruning of Large Language Models.* NeurIPS 2024.
70. Lyu, K., & Li, J. (2020). *Gradient Descent Maximizes the Margin of Homogeneous Neural Networks.* ICLR 2020.
71. Lyu, K., et al. (2024). *Dichotomy of early and late phase implicit biases can provably induce grokking.* ICLR 2024. [arXiv:2311.18817](https://arxiv.org/abs/2311.18817)
72. Ma, S., Wang, H., Ma, L., et al. (2024). *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.* [arXiv:2402.17764](https://arxiv.org/abs/2402.17764)
73. Ma, Z. (2012). *Accuracy of the Tracy–Widom limits for the extreme eigenvalues in white Wishart matrices.* Bernoulli, 18(1):322–359.
74. Marczak, D., Magistri, S., Cygert, S., Twardowski, B., Bagdanov, A. D., & van de Weijer, J. (2025). *No task left behind: Isotropic model merging (Iso-C & Iso-CTS).* ICML 2025. [arXiv:2502.04959](https://arxiv.org/abs/2502.04959) · [`danielm1405/iso-merging`](https://github.com/danielm1405/iso-merging)
75. Martin, C. H., & Hinrichs, C. (2025). *SETOL: A Semi-Empirical Theory of (Deep) Learning.* [arXiv:2507.17912](https://arxiv.org/abs/2507.17912)
76. Martin, C. H., & Mahoney, M. W. (2021). *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning.* JMLR, 22(165):1–73.
77. Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). *Hutch++: Optimal Stochastic Trace Estimation.* SOSA 2021, pp. 142–155. [arXiv:2010.09649](https://arxiv.org/abs/2010.09649)
78. Mobahi, H., Farajtabar, M., & Bartlett, P. L. (2020). *Self-distillation amplifies regularization in Hilbert space.* NeurIPS 2020. [arXiv:2002.05715](https://arxiv.org/abs/2002.05715)
79. Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability.* ICLR 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
80. Neyshabur, B., Bhojanapalli, S., McAllester, D., & Srebro, N. (2017). *Exploring Generalization in Deep Learning.* NeurIPS 2017. [arXiv:1706.08947](https://arxiv.org/abs/1706.08947)
81. Neyshabur, B., Salakhutdinov, R., & Srebro, N. (2015). *Path-SGD: Path-Normalized Optimization in Deep Neural Networks.* NeurIPS 2015.
82. Panariello, A., et al. (2025). *Accurate and efficient low-rank model merging in core space.* NeurIPS 2025. [arXiv:2509.17786](https://arxiv.org/abs/2509.17786) · [`apanariello4/core-space-merging`](https://github.com/apanariello4/core-space-merging)
83. Panigrahi, A., et al. (2025). *Progressive distillation induces an implicit curriculum.* ICLR 2025 (Oral). [arXiv:2410.05464](https://arxiv.org/abs/2410.05464)
84. Papyan, V., Han, X. Y., & Donoho, D. L. (2020). *Prevalence of Neural Collapse during the terminal phase of deep learning training.* PNAS, 117(40). [arXiv:2008.08186](https://arxiv.org/abs/2008.08186)
85. Pearce, M. T., Dooms, T., Rigg, A., Oramas, J. M., & Sharkey, L. (2024). *Bilinear MLPs enable weight-based mechanistic interpretability.* [arXiv:2410.08417](https://arxiv.org/abs/2410.08417) · [`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition)
86. Pezeshki, M., et al. (2021). *Gradient starvation.* NeurIPS 2021. [arXiv:2011.09468](https://arxiv.org/abs/2011.09468)
87. Plan, Y., & Vershynin, R. (2011/2013). *One-bit compressed sensing by linear programming.* CPAM. [arXiv:1109.4299](https://arxiv.org/abs/1109.4299)
88. Plan, Y., & Vershynin, R. (2012). *Robust 1-bit compressed sensing and sparse logistic regression.* [arXiv:1202.1212](https://arxiv.org/abs/1202.1212)
89. Plan, Y., & Vershynin, R. (2015/2016). *The generalized Lasso with non-linear observations.* IEEE Trans. Inf. Theory, 62(3). [arXiv:1502.04071](https://arxiv.org/abs/1502.04071)
90. Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
91. Raghu, M., Gilmer, J., Yosinski, J., & Sohl-Dickstein, J. (2017). *SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability.* NeurIPS 2017. [arXiv:1706.05806](https://arxiv.org/abs/1706.05806)
92. Roeder, G., Metz, L., & Kingma, D. P. (2021). *On linear identifiability of learned representations.* ICML 2021. [arXiv:2007.00810](https://arxiv.org/abs/2007.00810)
93. Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality.* EUSIPCO 2007, pp. 606–610.
94. Saxe, A. M., Bansal, Y., Dapello, J., Advani, M., Kolchinsky, A., Tracey, B. D., & Cox, D. D. (2019). *On the Information Bottleneck Theory of Deep Learning.* J. Stat. Mech., 2019(12):124020.
95. Schiffman, J. S. (2026). *Transformers converge to invariant algorithmic cores (ACE).* [arXiv:2602.22600](https://arxiv.org/abs/2602.22600) · [`joshseth/cores`](https://github.com/joshseth/cores)
96. Shah, H., et al. (2020). *The pitfalls of simplicity bias in neural networks.* NeurIPS 2020. [arXiv:2006.07710](https://arxiv.org/abs/2006.07710)
97. Shin, J., Yu, S., Kim, J., & Park, J. (2026). *GS3R: Global singular subspace separation and restoration.* NeurIPS 2026. [arXiv:2611.10881](https://arxiv.org/abs/2611.10881) · [`ewsn1593/GS3R`](https://github.com/ewsn1593/GS3R)
98. Shumailov, I., et al. (2024). *AI models collapse when trained on recursively generated data.* Nature. [arXiv:2305.17493](https://arxiv.org/abs/2305.17493)
99. Singh, S. P., & Jaggi, M. (2020). *Model fusion via optimal transport (OTFusion).* NeurIPS 2020. [arXiv:1910.05653](https://arxiv.org/abs/1910.05653) · [`sidak/otfusion`](https://github.com/sidak/otfusion)
100. Skorobogat, A., Roth, S., & Georgescu, M.-I. (2025). *Subspace-Boosting.* [arXiv:2506.16506](https://arxiv.org/abs/2506.16506) · [`ronskoro/Subspace-Boosting`](https://github.com/ronskoro/Subspace-Boosting)
101. Stock, P., Graham, B., Gribonval, R., & Jégou, H. (2019). *Equi-normalization of Neural Networks.* ICLR 2019. [arXiv:1810.02581](https://arxiv.org/abs/1810.02581)
102. Stoica, G., et al. (2025). *Model merging with SVD to tie the knots (KnOTS).* ICLR 2025. [arXiv:2410.19735](https://arxiv.org/abs/2410.19735) · [`gstoica27/KnOTS`](https://github.com/gstoica27/KnOTS)
103. Sun, Q., Zhou, W., & Fan, J. (2020). *Adaptive Huber regression.* JASA, 115(529). [arXiv:1706.06991](https://arxiv.org/abs/1706.06991)
104. Tian, Y. (2025). *Provable scaling laws of feature emergence from learning dynamics of grokking ($\mathbf{Li}_2$).* [arXiv:2509.21519](https://arxiv.org/abs/2509.21519)
105. von Kügelgen, J., et al. (2021). *Self-supervised learning with data augmentations provably isolates content from style.* NeurIPS 2021. [arXiv:2106.04619](https://arxiv.org/abs/2106.04619)
106. Wachter, K. W. (1980). *The limiting empirical measure of multiple discriminant ratios.* Annals of Statistics, 8(5):937–957.
107. Wang, K., et al. (2024). *Localizing task information (TALL-masks).* ICML 2024. [arXiv:2405.07813](https://arxiv.org/abs/2405.07813) · [`nik-dim/tall_masks`](https://github.com/nik-dim/tall_masks)
108. Welch, L. R. (1974). *Lower bounds on the maximum cross-correlation of signals.* IEEE Trans. Inf. Theory, 20(3), 397–399.
109. Xiao, C., Cai, J., Zhao, W., et al. (2025). *Densing Law of LLMs.* Nature Machine Intelligence. [arXiv:2412.04315](https://arxiv.org/abs/2412.04315)
110. Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
111. Xu, Z., Ni, Z., Wang, Y., & Hu, W. (2025). *Let me grok for you (`GrokTransfer`).* ICLR 2025. [arXiv:2504.13292](https://arxiv.org/abs/2504.13292)
112. Yadav, P., et al. (2023). *TIES-Merging.* NeurIPS 2023. [arXiv:2306.01708](https://arxiv.org/abs/2306.01708)
113. Yan, C., et al. (2026). *Sparse weight decomposition for efficient circuit extraction (`SWD`).* [arXiv:2608.03913](https://arxiv.org/abs/2608.03913)
114. Yang, G., & Hu, E. J. (2021). *Tensor Programs IV ($\mu\text{P}$).* ICML 2021. [arXiv:2011.14522](https://arxiv.org/abs/2011.14522)
115. Yang, J., Zhao, Y., & Zhu, Q. (2024). *$\epsilon$-rank and the staircase phenomenon.* [arXiv:2412.05144](https://arxiv.org/abs/2412.05144)
116. Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). *How transferable are features in deep neural networks?* NeurIPS 2014. [arXiv:1411.1792](https://arxiv.org/abs/1411.1792)
117. Yu, L., et al. (2024). *Language models are Super Mario (DARE).* ICML 2024. [arXiv:2311.03099](https://arxiv.org/abs/2311.03099)
118. Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization (RMSNorm).* NeurIPS 2019. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
119. Zhong, Z., Liu, Z., Tegmark, M., & Andreas, J. (2023). *The Clock and the Pizza.* NeurIPS 2023. [arXiv:2306.17844](https://arxiv.org/abs/2306.17844)
120. Zhou, H., Vani, A., Larochelle, H., & Courville, A. (2022). *Fortuitous Forgetting in Connectionist Networks.* ICLR 2022. [arXiv:2202.00155](https://arxiv.org/abs/2202.00155)
