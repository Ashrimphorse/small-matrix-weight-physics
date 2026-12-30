# 概念实例化窗口、1-bit 尺度商种子、多代收缩与可逆闭环理论（$\mathcal{I} \leftrightarrow \mathcal{E}$）

**子项目：** `concept_instantiation` v0.1.0（MIT） · **父仓库：** [`small-matrix-weight-physics`](../../README_ZH.md) · **第 2 部分伴随论文：** [`posthoc-concept-extraction`](../posthoc-concept-extraction/PAPER_ZH.md)  
**导航：** [中文说明 (`README_ZH.md`)](README_ZH.md) · [English Paper (`PAPER.md`)](PAPER.md) · [English README (`README.md`)](README.md) · [预注册审计与证伪台账 (`AUDIT_LOG.md`)](AUDIT_LOG.md)

> [!NOTE]
> **归属与范围说明（Attribution / Scope）：** 核心猜想与结构设计由人类作者提出；数学证明、代码实现、实验运行与审计台账条目由 AI 协助生成，公开提供以供复现与检验。作者本人无法独立逐行验证全部证明步骤，鼓励读者通过随附脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行核查。本论文是对“AI 辅助猜想 → 对抗审校 → 证明 → 预注册实验 → 独立审计”工作流的公开记录，不宣称已通过同行评审。

---

## 摘要

事后无数据概念提取（$\mathcal{E}$）可从独立训练的检查点中恢复不变子空间与紧框架核，但提取只是闭合科学理论的一半：提取能够成功的前提是训练*首先将隐概念干净地实例化*进权重空间，而被提取的概念核只有在能够*重实例化*到未见约束、无容量坍塌地叠加、并在多代闭环中不发生权重漂移时才具备完整物理意义。本文形式化**正向实例化算子** $\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto \theta$，并在三个 100% 领域中立的纯数学原语（低秩高斯子空间、$\mathbb{Z}_{17}/\mathbb{Z}_{23}$ 代数循环群、持续漂移 Ornstein–Uhlenbeck 隐状态序列）与标准极小矩阵架构（`5L ReLU/GELU MLP`、`Pre-RMSNorm ResMLP`、`2L Tiny Transformer`）上闭合**双向闭环** $\mathcal{I} \leftrightarrow \mathcal{E}$：

1. **支柱 1 — 有效实例化窗口（$\mathcal{W}_{\text{eff}}$；定理 1a–1b）：** 将真正的权重空间实例化与惰性 NTK 锁死、梯度饥饿捷径、优化器与架构感知的过强权重衰减坍塌（齐次 MLP 的耦合 $L_2$ 对比 AdamW 的 $\epsilon_{\text{Adam}}$ 机制分叉）及 Leap-$\ge 4$ 鞍点停滞严格分离；证明精确的嵌套约束 / RKHS 参数范数顿悟分叉；并将 $\mathcal{I}$ 与 $\mathcal{E}$ 组成双检查点反捷径门控（**有符号 `AUROC = 1.0000`，`p₂ = 4.65e-08`**）。
2. **支柱 2 — 1-bit 种子导向训练（定理 2a–2b）：** 证明 1-bit 符号监督构成精确的 $\mathbb{R}_{>0}$ 尺度商去噪器，在 `R2/R2H` 上相对全部五种线性幅值损失将正交干扰泄漏压低 **`5.99×–8.06×`**（`5L ReLU MLP`）/ **`3.36×–7.85×`**（`Pre-RMSNorm ResMLP`），相对 `rank_norm`/`log_sign` 压低 **`4.61×–7.57×`**（`5L ReLU MLP`）/ **`3.64×–4.73×`**（`Pre-RMSNorm ResMLP`，`p₂ = 0.00195`），同时给出精确径向（`RMSNorm = 0.5043`）、平移与非对称偏置不可能性边界；并证明低 Leap 维度坍缩（`d_in → r`）、幅值污染 $\mathbb{Z}_{23}$ 顿悟拯救（诚实披露 `WD_Only (wd=2.0) = 0.7189`）以及 **Probit 抖动校准**恢复不可观测 Kalman 漂移状态（`conv0_R2 = +0.2847` 对比 `Huber_Corrupt +0.1583`，`p₂ = 0.00195`）。
3. **支柱 3 — 重实例化几何、容量跨越与多代闭环（定理 3a–3c）：** 证明对偶紧框架编译（`ETF`：`κ₂ = 1.0000`、`A_cone = 0.1250`、`μ_dead = 0.0000`）相对 `ZeroPad_RankR`（`μ_dead = 0.9375`，`+16.01% FR, 快 13.30×`）的双重全局最优性；刻画极小矩阵三区跨越（`ρ_ReLU ≤ 1 → 1 < ρ_ReLU ≤ 2 → ρ_lin > 1`）；并证明锚定多代收缩与累积相对新学生自繁殖坍塌的分离（**稀缺数据 `G=6` 较 `Fresh_SingleGen_M3` 提升 `+0.4356 ov / +18.97% FR`，`p₂ = 0.00195`**；自愈 `g0=0.4477 → g3=0.9920`）。
4. **支柱 4 — 双向可逆性与缺陷分解（$\mathcal{I} \leftrightarrow \mathcal{E}$；定理 4a–4b）：** 在规范商 Grassmann 流形上以三元缺陷 $\Delta_{\text{rev}} = (\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$（其中 $\delta_{\text{cone}} = \mu_{\text{dead}} + (\kappa_2 - 1)/r \in [0, 2 - 1/r]$）刻画回缩闭合度。解耦 10,000 次种子分层置换检验同时验证两轴（**固定 `δ_cone=0`：`ρ = +0.9654, p₂ = 9.999e-05`；固定 `δ_sub=0`：`ρ = +0.8047, p₂ = 9.999e-05`**；`6a` 复合修复前 `+0.9338`、修复 #2 后 **`+0.9848`**），并诚实报告任意未配对 $\mathbb{Z}_{17}$ 种子的零结果（`AUROC = 0.3333, p₂ = 0.4286`）。

在全部六项预注册 Stage 2 证伪套件（`N = 10` 独立种子/单元，严格双侧 `p₂ < 0.05`，`0` NaN/Inf，`JB ≤ 0.5335`，`max_norm_rel_err = 8.37e-09`）上，本文记录 **`0 击杀触发 | 6/6 诚实部分通过（核心机制强力佐证）`**，并附带六项强制方法学披露与两项 `v0.1.0` 独立包修复。

---

## 0. 引言、认识论分级与纯数学原语

第 1 部分（`small_matrix_rmt` v0.1.1）与第 2 部分（[`concept_extraction` v0.1.0](../posthoc-concept-extraction/PAPER_ZH.md)）建立了极小矩阵权重的对称规范群 $\mathcal{G}_{\text{arch}}$、定律 1 谱平坦化（$\kappa_2 = d/\operatorname{PR} \downarrow 1$）与事后零数据**反向提取算子** $\mathcal{E}: (\theta^{(1)}, \dots, \theta^{(M)}) \mapsto (\widehat{\Pi}_{\mathcal{S}_0}, W_{\text{core}})$，同时揭示了真实物理墙（$\mathbb{Z}_{17}$ `64%` 顿悟壁垒、`D3_AbsFold` Leap-4 停滞、`2r` ReLU 锥混合墙、$\rho_{\text{lin}}=2$ 弦 Welch `0 dB` 墙与高秩 8-moat D2 谱压缩墙）。

第 3 部分通过形式化**正向实例化算子** $\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto \theta$ 与**双向闭环** $\mathcal{I} \leftrightarrow \mathcal{E}$ 完成理论闭合。发布的 `concept_instantiation v0.1.0` 运行时 **100% 独立**（仅需 Python `3.9+`、`numpy`、`scipy`、`torch`，可选 `[figures]` `matplotlib`），**零 `small_matrix_rmt` 且零 `concept_extraction` 运行时依赖**。

### 认识论分离台账

| 类别 | 标识 | 范围 |
| :--- | :--- | :--- |
| **(A) 已证数学定理** | **定理 1a–1b、2a–2b、3a–3c、4a–4b** | 精确谱、测度论、优化与 Grassmann 流形定理，完整自包含证明见**附录 A（A.1–A.11）**。 |
| **(B) 解析基准原语** | **原语 I–III（§0.1）** | 覆盖 `5L ReLU/GELU MLP`、`Pre-RMSNorm ResMLP` 与 `2L Tiny Transformer`（$d \in \{16, 32, 64, 256\}$）。 |
| **(C) 预注册 Stage 2 实证** | **`P1`–`P6`（§6，`N = 10` 种子/单元）** | RTX 4080 不可变主评估（`9,591.73s`），严格双侧 `p₂`，`7/7` SHA-256 校验（[`AUDIT_LOG.md`](AUDIT_LOG.md)）。Stage 1 探索探针（`Probes A–G`，`N=3–5`）严格分离归档，不替代主结论。 |
| **(D) 披露与局限** | **§7（D1–D6 与 2 项 `v0.1.0` 修复）** | 原文级方法学披露、相对严格预注册门控的精确未达项、诚实零结果与发布修复。 |

### 0.1 三个领域中立纯数学原语

1. **原语 I — 连续低秩方向子空间（$z = U_0 x \in \mathbb{R}^r$，$r = 4, d_{\text{in}} = 32$）：**
   输入 $x \sim \mathcal{N}(0, I_{d_{\text{in}}})$，正交基 $U_0 \in \operatorname{St}(r, d_{\text{in}})^\top$（$U_0 U_0^\top = I_r$），正交 2 维干扰子空间 $V_{\text{nuis}} \perp \mathcal{S}_0 = \operatorname{row}(U_0)$。污染连续观测服从
   $$
   y = \alpha(x) \cdot f(U_0 x) + \eta, \qquad \alpha(x) = \alpha_{\text{nuis}}(V_{\text{nuis}} x) \cdot \xi_{\text{heavy}} > 0,
   $$
   覆盖 Leap-1 半空间（$\operatorname{sign}(w^\top z)$）、Leap-2 双线性二次型（$f_{\text{src}}(z) = z_1 z_2 + z_3 z_4$，未见正交 $B_{\text{new}} = \mathbf{1}[z_1 z_3 - z_2 z_4 > 0]$ 由引理 A.10 具有精确总体 Joint Bayes $0.5000$，实测 `JB ≤ 0.5335 ≤ 0.55`）、Leap-4 奇偶（$\operatorname{sign}(z_1 z_2 z_3 z_4)$）、平移/非对称偏置机制（`Shift_c1.5`、`AsymBias_0.5`）及纯径向目标（$B_{\text{rad}} = \mathbf{1}[\|z\|_2^2 > \tau_{\text{med}}]$，$\tau_{\text{med}}$ 严格仅在 `X_tr` 上拟合）。
2. **原语 II — 离散代数群（$\mathbb{Z}_p$，$p \in \{17, 23\}$）：**
   输入对 $(a, b) \in \mathbb{Z}_p \times \mathbb{Z}_p$（$N = p^2 \in \{289, 529\}$）经精确 $\operatorname{cond}(E) = 1.000$ Helmert-Simplex 表示或离散 token ID 嵌入（`2L Tiny Transformer`）。主任务为 $(a + b) \bmod p$；循环 Fourier 扇区辅助比特 $b_k^{\cos}(a, b) = \mathbf{1}[\cos(2\pi k(a+b)/p) > 0]$、$b_k^{\sin}(a, b) = \mathbf{1}[\sin(2\pi k(a+b)/p) > 0]$ 及幅值污染变体**严格仅在 `tr_idx` 构造**，零验证集泄漏。
3. **原语 III — 持续漂移 Ornstein–Uhlenbeck 隐状态序列（$x_{1:T} \in \mathbb{R}^{T \times d}$，$T = 16, H = 8, d = 32, r = 2$）：**
   离散时间线性高斯动力学系统，含不可观测速度/漂移状态 $v_t \in \mathbb{R}^r$、带噪隐位移 $\Delta s_t \in \mathbb{R}^r$ 与 $(d - r)$ 个正交 AR(1)/OU 干扰过程 $n_t \in \mathbb{R}^{d-r}$：
   $$
   v_t = \rho_v v_{t-1} + \sigma_v \varepsilon_t^{(v)}, \qquad \Delta s_t = v_{t-1} + \sigma_s \varepsilon_t^{(s)}, \qquad x_t = U_0^\top \Delta s_t + U_\perp^\top n_t \in \mathbb{R}^d,
   $$
   严格断言因果分离（`ds_next = ds[:, burn+T]` 位于观测窗口 `X = x[:, burn:burn+T]` 之外），可选未来幅值污染 $\alpha_{T+1} \Delta s_{T+1}$。廉价 1-bit 种子为 $\operatorname{sign}(u^\top \Delta s_{T+1})$；下游少样本未见读出（`n_few = 150`，主干后 `final_norm = None`）探测不可观测 Kalman 漂移 $\hat{v}_T$、非对称首达偏移 $g_{\text{asym}}(x_{1:T}) := \mathbf{1}[\max_{1 \le h \le H}(s_{T+h,0} - s_{T,0}) > \kappa_+ \land \min_{1 \le h \le H}(s_{T+h,0} - s_{T,0}) > -\kappa_-]$ 与凸整流漂移 $g_{\text{conv}}(x_{1:T}) := \operatorname{ReLU}((s_{T+H,0} - s_{T,0}) - \tau_+)$。

---

## 1. 支柱 1 — 有效实例化窗口（$\mathcal{I}: (\mathcal{C}_0, \mathcal{C}) \mapsto W$）

将**任务内验证精度** $\mathcal{A}_{\text{val}}(\theta)$ 等同于**权重空间概念实例化**是一种常见误区：线性化 NTK 学习器与简单性偏置捷径均可在第 1 层权重分散在全部 $d_{\text{in}}$ 维（$\operatorname{ov}(\mathcal{S}_1, \mathcal{S}_0) \approx r/d_{\text{in}}$）的同时达到高训练精度甚至中等验证精度。

**定义 1.1（实例化质量向量与有效窗口）。** 给定隐概念 $\mathcal{C}_0$（$\mathcal{S}_0 = \operatorname{row}(U_0)$，$\dim \mathcal{S}_0 = r < d_{\text{in}}$）与训练配置 $\mathcal{C}$，令 $\theta = \mathcal{I}(\mathcal{C}_0; \mathcal{C})$，定义
$$
\mathcal{Q}(\theta; \mathcal{C}_0) := \Big(\underbrace{\operatorname{ov}(\mathcal{S}_1(\theta), \mathcal{S}_0)}_{\text{子空间恢复}},\; \underbrace{\mathcal{E}_{\text{sig}}(\theta) := \frac{\|W_1 \Pi_{\mathcal{S}_0}\|_F^2}{\|W_1\|_F^2}}_{\text{概念能量集中度}},\; \underbrace{\mathcal{A}_{\text{val}}(\theta)}_{\text{任务内泛化}},\; \underbrace{\mathcal{T}_{\text{FR}}(\theta; B_{\text{new}})}_{\text{未见冻结迁移}}\Big).
$$
配置 $\mathcal{C}$ 位于 $(\epsilon_{\text{ov}}, \tau_{\text{val}}, \delta_{\text{tr}})$-**有效实例化窗口** $\mathcal{W}_{\text{eff}}(\mathcal{C}_0)$ 当且仅当 $\operatorname{ov}(\mathcal{S}_1(\theta), \mathcal{S}_0) \ge 1 - \epsilon_{\text{ov}}$、$\mathcal{A}_{\text{val}}(\theta) \ge \tau_{\text{val}}$（`G9`：连续 $0.80$ / 顿悟 $\mathbb{Z}_p$ $0.85$）且 $\mathcal{T}_{\text{FR}}(\theta; B_{\text{new}}) \ge \mathcal{T}_{\text{FR}}(\theta_{\text{scratch}}; B_{\text{new}}) + \delta_{\text{tr}}$。

### 定理 1a（三机制实例化相图与定量窗口界 — 证明见附录 A.1）

*考虑 $L$ 层极小矩阵网络（$L \ge 2$，宽度 $d$，输入维数 $d_{\text{in}}$），第 1 层初始化 $W_1(0) = \sigma_{\text{init}} W_1^{\text{std}}$，目标 Leap 复杂度 $L_{\text{leap}} := \operatorname{Leap}(\mathcal{T})$，有效曲率 $\gamma_{\text{sig}} > 0$，权重衰减 $\lambda_{\text{wd}} \ge 0$，训练 $T$ 步。参数空间划分为三种机制：*

1. ***机制 I — 欠约束 / 惰性 NTK / 梯度饥饿捷径 / 记忆化坍塌：***
   - *(I-a) 惰性 / NTK 边界：* 在 $\alpha_{\text{lazy}}$ 缩放输出 $f_\alpha(x) = \alpha_{\text{lazy}}(f(\theta; x) - f(\theta_0; x))$ 与 **SGD 学习率 $\eta = \eta_0 / \alpha_{\text{lazy}}^2$**（尺度不变的 Adam 会抵消 $\alpha_{\text{lazy}}$，窄宽 $d=32$ 亦缺乏足够切核秩）下，$\|\Delta W_1\|_F \le O(\alpha_{\text{lazy}}^{-1})$ 且
     $$
     \big|\operatorname{ov}(\mathcal{S}_1(\theta_T), \mathcal{S}_0) - \operatorname{ov}(\mathcal{S}_1(\theta_0), \mathcal{S}_0)\big| \;\le\; \frac{\sqrt{2}\,C_0}{\alpha_{\text{lazy}}(\Delta_{\text{init}} - C_0/\alpha_{\text{lazy}})} \;\xrightarrow{\alpha_{\text{lazy}} \to \infty}\; 0.
     $$
   - *(I-b) 梯度饥饿捷径边界：* 若正交 Leap-1 特征 $u_{\text{short}} \perp \mathcal{S}_0$ 在 `X_tr` 的 $1 - \varepsilon_{\text{short}}$ 比例上与标签一致，达到边际 $m_t = \Omega(\log(1/\varepsilon_{\text{short}}))$ 后会将 $\mathcal{S}_0$ 方向的逻辑残差梯度饥饿压至 $O(\varepsilon_{\text{short}})$，导致训练接近 `100%` 而无捷径验证跌近 `50%`。
   - *(I-c) 无正则记忆化下界：* $\lambda_{\text{wd}} = 0$ 或 $n_{\text{tr}} < n_{\text{crit}}$ 时，$W_1 \Pi_{\mathcal{S}_0}^\perp$ 无修剪地吸收噪声，使 $\mathcal{E}_{\text{sig}} \to r/d_{\text{in}}$。
2. ***机制 II — 有效实例化窗口 $\mathcal{W}_{\text{eff}}(\mathcal{C}_0)$：*** *在窗口内 SGD + 权重衰减以指数速度将正交干扰能量压向有限样本下界：*
   $$
   \mathbb{E}\|W_1(t)\Pi_{\mathcal{S}_0}^\perp\|_F^2 \;\le\; e^{-2\eta\lambda_{\text{wd}} t}\|W_1(0)\Pi_{\mathcal{S}_0}^\perp\|_F^2 + O\!\left(\frac{\eta\,d(d_{\text{in}}-r)\sigma_{\text{grad}}^2}{n_{\text{tr}} \lambda_{\text{wd}}}\right),
   $$
   *同时保持 $\|W_1(t)\Pi_{\mathcal{S}_0}\|_F^2 = \Omega(d)$ 并驱动 $\operatorname{ov}(\mathcal{S}_1(\theta_T), \mathcal{S}_0) \to 1$。*
3. ***机制 III — 过约束 / 优化器与架构感知 WD 坍塌 / Leap-$\ge 4$ 停滞：***
   - *(III-a) 平凡归零坍塌：* 在**无偏置齐次 $L$ 层 ReLU MLP（$L \ge 3$）**（排除具 0 次尺度不变性的 Pre-RMSNorm ResMLP）上，耦合 $L_2$ 超过 $\lambda_{\max}^{\text{L2}} := (2\log 2)^{(L-2)/L}(C_L \mathbb{E}\|x\|_2)^{2/L}$ 时 $\theta = 0$ 为唯一全局极小。解耦 **AdamW** 下中等 WD 仅维持 $|w_i| \lesssim 1/\lambda_{\text{wd}}$；真正归零坍塌发生在齐次梯度 $|g_i| = O(\|W\|^{L-1})$ 跌入 **$\epsilon_{\text{Adam}}$ 主导区（$|g_i| \ll 10^{-8}$）**后，破坏尺度不变性并触发 $\|W_1(t)\|_F \propto (1 - \eta\lambda_{\text{wd}})^t \to 0$。
   - *(III-b) Leap-$\ge 4$ 鞍点停滞：* 低于阶数 $L_{\text{leap}} \ge 4$ 的 Hermite/Fourier 投影为零时，在线单遍 SGD 需 $\tilde{\Omega}(d_{\text{in}}^{\max(L_{\text{leap}}-1,1)})$、批量 GD 需 $\tilde{\Omega}(d_{\text{in}}^{\max(L_{\text{leap}},2)})$，在多项式极小矩阵预算下停滞于随机水平。

### 定理 1b（最小范数顿悟分叉与双检查点反捷径门控 — 证明见附录 A.2）

1. ***有限群（$\mathbb{Z}_p$）数据比例一阶相变：*** *泛化稀疏 Fourier 电路具有与 $f = n_{\text{tr}}/p^2$ 无关的常数平方参数范数 $C_{\text{grp}}(p) := \|\theta_{\text{gen}}\|_2^2$；嵌套子集 $\mathcal{D}_{\text{tr}}(f)$ 上非结构化插值器的最小平方参数范数 $\Phi_{\text{mem}}(f) := \inf_{\theta \in \Theta_{\text{unstruct}}(f)} \|\theta\|_2^2$ 单调不减（NTK/RKHS 极限下为 $\operatorname{Tr}(Y_{\text{tr}}^\top K_{\text{tr}}^{-1} Y_{\text{tr}})$，每增一非冗余约束严格增加 Schur 补增量 $\|r_{n+1}\|_2^2 / s_{n+1} > 0$，有界谱核下为 $\Theta(f p^2)$）。当 $\Phi_{\text{mem}}(0^+) < C_{\text{grp}}(p) < \Phi_{\text{mem}}(1)$ 且 $\lambda_{\text{wd}} \in (\lambda_{\min}, \lambda_{\max})$ 时，唯一临界比例 $f_{\text{crit}}(p)$ 分隔记忆化与顿悟，直接解释第 2 部分 $\mathbb{Z}_{17}$ 的 `64%` 对比 `80%` 峭壁。*
2. ***双检查点反捷径门控：*** *在共享 $\mathcal{C}_0$、$\mathbb{P}_{\text{Bayes}}(B_2 \mid B_1) \le 0.55$ 且潜在捷径正交的独立训练对 $(\theta^{(1)}, \theta^{(2)})$ 上，同时通过 `(G-Val)`、`DeflatedNull` `(G-Spec)` 与未见任务 `(G-Unseen)` 当且仅当 $\theta^{(1)} \in \mathcal{W}_{\text{eff}}(\mathcal{C}_0)$。*

---

## 2. 支柱 2 — 1-bit 种子导向训练（尺度商去噪器与概念锚点课程）

本文严格区分*优化器诱导*乘性噪声（可辅助逃离鞍盆）与*观测通道*幅值及重尾污染 $y = \alpha(x) f(U_0 x) + \eta$。

### 定理 2a（1-bit $\mathbb{R}_{>0}$ 尺度商去噪与不可能性边界 — 证明见附录 A.3）

1. ***精确 $\mathbb{R}_{>0}$ 商不变性：*** *$\eta = 0$ 时对任意 $\alpha(x) > 0$ 恒有 $b(x) := \operatorname{sign}(y) = \operatorname{sign}(f(U_0 x))$；对称独立 $\eta$ 下 $\operatorname{sign}(\mathbb{P}(b=+1\mid x) - \frac{1}{2}) = \operatorname{sign}(f(U_0 x))$ 处处成立，且 $|\partial_g \ell_{\text{1bit}}| \le 1$ 保证梯度二阶矩一致有界。*
2. ***MSE 崩溃与连续损失普适 $L^2$ 干扰泄漏：*** *$\mathbb{E}[\xi_{\text{heavy}}^2] = \infty$ 时总体 MSE 风险与梯度方差无穷大（$\alpha_{\text{nuis}} \equiv 1$ 时 Huber/$L_1$/Trimmed-MSE 仍保持鲁棒）。一旦 $\alpha_{\text{nuis}}(x_\perp)$ 非常数，全部对称凸回归损失（`MSE`、固定/自适应 MAD `Huber`、`L1`、`Trimmed-MSE`）与严格单调压缩变换（`rank_norm`、`log_sign`、`tanh`）的最优条件预测 $\hat{y}^*(x) = \varphi_\rho(\alpha_{\text{nuis}}(x_\perp) f(U_0 x))$ 严格递增依赖 $s = \alpha_{\text{nuis}} f$（固定 $\delta$ Huber 隐函数导数 $\varphi_\delta'(s) > 0$）。由 $L^2(\mathcal{N}(0, I_{d_{\text{in}}}))$ 正交投影，任意纯 $\mathcal{S}_0$ 网络必然承担严格正的不可约超额风险 $\mathbb{E}[\operatorname{Var}(\hat{y}^*(x)\mid U_0 x)] > 0$，迫使 $\|W_1 \Pi_{\mathcal{S}_0}^\perp\|_F > 0$。*
3. ***径向、平移与非对称偏置不可能性边界：*** *(a) 恒正径向 $f_{\text{pos}}(z) > 0$ 使 $\operatorname{sign}(\alpha f_{\text{pos}}) \equiv +1$（$H=0$，精确 `50.0%`）；(b) 非零平移 $c \neq 0$ 或非对称偏置 $\mu_{\text{bias}} \neq 0$ 产生 $\operatorname{sign}(f(z) + \mu_{\text{bias}}/\alpha(x))$，破坏不变性并使 `1bit_bce` 跌破 `rank_norm`/Huber/`L1`；(c) 极坐标分解 $z = R\hat{z}$（$R \perp \hat{z}$）令纯核 `RMSNorm(W_core x)` 满足 $I(R; \operatorname{RMSNorm}(W_{\text{core}} x)) = 0$（精确 `50.0%` 径向上限），而未归一化 1 次齐次 ReLU 范数 $\|h_1(x)\|_2$、非纯核 `RMSNorm` 比值 $\|U_0 x\|/\|x_\perp\|$ 与 ResMLP 残差跳连均会泄漏 $R$。*

### 定理 2b（1-bit 概念锚点课程、Probit 抖动校准与错盆边界 — 证明见附录 A.4）

1. ***有效 Leap 维度坍缩（原语 I）：*** *在张成 $\mathcal{S}_0$ 的 $r$ 个 Leap-1 方向符号上锚定第 1 层可将有效环境维数从 $d_{\text{in}}$ 降至 $r$，在线单遍 SGD 鞍点逃离复杂度缩减 $(d_{\text{in}}/r)^{k-1}$（`d=32,r=4,k=4` 为 `512×`），批量 GD 缩减 $(d_{\text{in}}/r)^k$（`4096×`）；1-bit 锚点的独有优势在于对重尾 + 干扰调制幅值污染的完全免疫。*
2. ***幅值污染循环辅助监督（原语 II，$\mathbb{Z}_p$）：*** *无污染 $\alpha \equiv 1$ 时连续正余弦持平或优于二值化比特（后者引入奇次谐波畸变）；在乘性 token 干扰 + 重尾污染下连续 MSE/Huber 崩至 $1/p$ 随机水平，余弦学习率下的 `1Bit_Cyclic_Corrupt` 仍保持顿悟加速（须诚实披露更高 WD 单独作用可在低数据下占优，见披露 #3）。*
3. ***Probit 抖动隐状态校准（原语 III，OU 序列）：*** *高斯创新噪声 $\sigma_s > 0$ 使 1-bit BCE 唯一贝叶斯最优 logit 不饱和：*
   $$
   g^*(x_{1:T}) = \operatorname{logit}\!\left(\Phi\!\left(\frac{u^\top \hat{v}_T}{\sigma_{\text{eff}}}\right)\right) = \sqrt{\frac{8}{\pi}}\,\frac{u^\top \hat{v}_T}{\sigma_{\text{eff}}} + O\!\left(\left(\frac{u^\top \hat{v}_T}{\sigma_{\text{eff}}}\right)^3\right), \qquad \sigma_{\text{eff}}^2 = u^\top P_T u + \sigma_s^2,
   $$
   *构成不可观测 Kalman 状态 $u^\top\hat{v}_T$ 的严格递增 $C^\infty$ 双射（借内生随机抖动突破定理 2a(3) 无噪射线不变墙）；省去主干后 `final_norm` 可保留幅值并解锁非对称与凸读出。*
4. ***错盆负迁移边界：*** *失配种子（$\omega \ll 1$）将 $\mathcal{S}_0$ 方向权重修剪至各向同性 Kaiming 下界以下，产生严格低于从头训练的负迁移。*

---

## 3. 支柱 3 — 重实例化几何、容量跨越与多代闭环

### 定理 3a（双重 $(\kappa_2, \mathcal{A}_{\text{cone}})$ 重实例化最优性 — 证明见附录 A.5）

对等范数核 $W_1 = A U_0 \in \mathbb{R}^{d \times d_{\text{in}}}$（$d \ge 2r, \|A\|_F^2 = 2d$），定义谱平坦度 $\kappa_2(A) := r/\operatorname{PR}(A) \in [1, r]$、最小 ReLU 锥孔径 $\mathcal{A}_{\text{cone}}(W_1) := \min_{u \in \mathbb{S}^{r-1}} \frac{1}{\|W_1\|_F^2}\sum_{i=1}^d \operatorname{ReLU}(a_i^\top u)^2 \in [0, \frac{1}{2r}]$ 与死 Jacobian 测度 $\mu_{\text{dead}}(W_1) := \mathbb{P}_{z \sim \mathcal{N}(0, I_r)}(\operatorname{rank}(A_{\text{act}(z)}) < r) \in [0, 1]$：
1. ***`ETF` 双重全局最优：*** *对偶紧框架 $A_{\text{ETF}} = \sqrt{d/r}[Q_f; -Q_f]$ 同时达到精确 $\kappa_2 = 1.0000$、$\mathcal{A}_{\text{cone}} = \frac{1}{2r}$ 以及几乎处处局部 ReLU Jacobian 等距 $A_{\text{act}(z)}^\top A_{\text{act}(z)} = \frac{d}{r}I_r \implies \mu_{\text{dead}} = 0$。*
2. ***仅 $\kappa_2=1$ 不足与严格命名消歧：*** *`ZeroPad_RankR`（`[U_0; 0]`，仅 $r$ 个非零行）满足 $\kappa_2 = 1.0000$，却有 $\mathcal{A}_{\text{cone}} = 0$ 与 $\mu_{\text{dead}} = 1 - 2^{-r}$（$r=4$ 时 `0.9375`）。严格区别于全部 $d$ 行非零的 `SVD_NaiveAvg_Raw`（在精确 $U_0$ 上保持正锥覆盖，仅在 $\gamma > \sqrt{M}$ 时因 $\delta_{\text{sub}}$ 失败）。`HalfCone` 令 $\mathcal{A}_{\text{cone}}=0, \mu_{\text{dead}}>0$；`HeavyTail`（$\sigma_1/\sigma_r = c \gg 1$）导致 $\Omega(c^2)$ Hessian 条件数。良态 `Proj_Iso` 在各向同性冻结迁移上与 `ETF` 诚实持平，而 `ETF` 保证最差情况的精确重置。*

### 定理 3b（概念内协同与跨概念三区冲突 — 证明见附录 A.6）

1. ***概念内协同：*** *共享 $\mathcal{S}_0$ 且干扰正交/非相干的 $K$ 个任务获得 $\operatorname{SNR}_{\text{eff}}^{\text{synergy}}(K) = \Theta(K \cdot \operatorname{SNR}_1)$。*
2. ***跨概念三区跨越（$\rho_{\text{lin}} = Kr/d, \rho_{\text{ReLU}} = 2Kr/d$）：*** ***Zone A（$\rho_{\text{ReLU}} \le 1$）*** 分配互斥 $2r$ 行对偶块实现零干扰及 $\kappa_2 = d/(Kr)$ 下降；***Zone B（$1 < \rho_{\text{ReLU}} \le 2$）*** 触发 ReLU `2r` 锥混合墙导致 $K = d/(2r)$ 后骤降；***Zone C（$\rho_{\text{lin}} > 1$）*** 受弦 Welch 界 $\frac{r(\rho_{\text{lin}}-1)}{K-1}$ 与稠密 SNR 上界 $\frac{1}{\rho_{\text{lin}}-1}$（$\rho_{\text{lin}}=2$ 达 `0 dB`）及 Adler & Shavit（[`2409.15318`](https://arxiv.org/abs/2409.15318)）叠加计算下界制约。*

### 定理 3c（多代权重空间坍塌与锚定收缩 — 证明见附录 A.7）

严格区别于数据空间模型坍塌与 Hilbert 空间自蒸馏：(1) 新学生替换 **`PureSelfBreed`（`init_w1 = None`）** 在有限伪标签 $n_{\text{sb}}$ 下发生无恢复漂移的 Grassmann 扩散（$\sigma_{\text{drift}}^2 = \Theta((d_{\text{in}}-r)/n_{\text{sb}})$），$\mathbb{E}[q_g - r/d_{\text{in}}] = (\prod_{t=0}^{g-1}\beta_t)(q_0 - r/d_{\text{in}}) \to 0$；(2) 独立子模型行置换 $P_{g,m} \in S_d$ 与 $\gamma > 1$ 下 `Anchored_NaiveAvg` 累积干扰、`Anchored_SVD_NaiveAvg_Raw` 失稳；(3) 在每代严格新数据/新任务与正则条件 **(H-Cont)** 下，**`ProjMean + ETF`** 满足仿射收缩 $\varepsilon_g \le \rho_{\text{con}}^g \varepsilon_0 + \frac{\varepsilon_\infty}{1-\rho_{\text{con}}}$ 并每代重置 $\kappa_2 \equiv 1.0000, \mu_{\text{dead}} \equiv 0, \mathcal{A}_{\text{cone}} \equiv \frac{1}{2r}$，兼具稀缺数据累积与污染初值自愈能力。

---

## 4. 支柱 4 — 双向可逆性与缺陷分解（$\mathcal{I} \leftrightarrow \mathcal{E}$）

由于随机 SGD 非确定且非单调，本文不宣称原始权重上的字面范畴论伴随，而是在规范商 Grassmann 流形 $\mathfrak{C}_r = \operatorname{Gr}(r, d_{\text{in}})$ 模 $\mathcal{G}_{\text{arch}} \times O(r)$ 上刻画可测回缩缺陷：

- **定理 4a（渐近左右回缩与幂等性，证明见附录 A.8）：** 单位缺陷 $\delta_{\text{unit}} \le \frac{\epsilon_{\text{inst}}}{\Delta_{\text{emp}} - 2\epsilon_{\text{inst}}} \to 0$；在可测读出类 $\mathcal{H}_{\text{meas}}$ 下 1-Lipschitz 超额风险受限于 $L_f\sqrt{2r}\,\delta_{\text{op}}$（MSE 为 $2r L_f^2 \delta_{\text{op}}^2$，有限高斯表面积 $\Gamma(f)$ 二元任务为 $C_{\text{iso}}\Gamma(f)\sqrt{r}\,\delta_{\text{op}}$）；$\mathcal{T} = \mathcal{E} \circ \mathcal{I}^M$ 渐近幂等 $\mathcal{T}^2 \approx \mathcal{T}$。
- **定理 4b（往返不可逆缺陷分解，证明见附录 A.9）：** 在全张量 Frobenius 范数匹配（`rel_err < 1e-6`）前提下，定义 $\Delta_{\text{rev}} := (\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$：
$$
\delta_{\text{sub}}(\widehat{\mathcal{S}}_0, \mathcal{S}_0) := \frac{1}{\sqrt{r}}\|\Pi_{\widehat{\mathcal{S}}_0} - \Pi_{\mathcal{S}_0}\|_F \in \big[0, \sqrt{2}\big],
$$
$$
\delta_{\text{cone}}(W_{\text{core}}) := \begin{cases} \mu_{\text{dead}}(W_{\text{core}}) + \dfrac{\kappa_2(W_{\text{core}}|_{\widehat{\mathcal{S}}_0}) - 1}{r}, & \|W_{\text{core}}|_{\widehat{\mathcal{S}}_0}\|_F > 0 \;\land\; \hat{r} > 0, \\[6pt] 2 - \dfrac{1}{r}, & W_{\text{core}}|_{\widehat{\mathcal{S}}_0} = 0 \;\lor\; \hat{r} = 0, \end{cases} \qquad \delta_{\text{cone}} \in \left[0, 2 - \frac{1}{r}\right],
$$
功能差 $\delta_{\text{func}}$ 恒等拆解为 (I) 子空间损失风险（$\le C_{\text{sub}}\delta_{\text{sub}}$）、(II) 锥/谱畸变风险（由 $\delta_{\text{cone}}$ 主导，**可通过 `ETF` 事后无数据 100% 修复**）与 (III) 非可逆优化/多重性滞回 $\delta_{\text{basin}}$ 三项。

| 三部曲阶段 | 核心对象 | 在 $\Delta_{\text{rev}} = (\delta_{\text{sub}}, \delta_{\text{cone}}, \delta_{\text{func}})$ 中的角色 |
| :--- | :--- | :--- |
| **第 1 部分（`small_matrix_rmt` v0.1.1）** | 规范群 $\mathcal{G}_{\text{arch}}$ 与定律 1 平坦化 | 商去可逆对称性，避免将良性置换/旋转误判为不可逆性。 |
| **第 2 部分（`concept_extraction` v0.1.0）** | 反向算子 $\mathcal{E}$（`ProjMean`、`SpecGram`、`ETF`、`PR-CondRepCore`） | 无数据压低 $\delta_{\text{sub}} \to 0$ 与 $\delta_{\text{cone}} \to 0$，完成紧框架叠加。 |
| **第 3 部分（`concept_instantiation` v0.1.0）** | 正向算子 $\mathcal{I}$、$\mathcal{W}_{\text{eff}}$、1-bit 种子、多代闭环与 $\Delta_{\text{rev}}$ | 认证 $\mathcal{I} \in \mathcal{W}_{\text{eff}}$，抗污染破除 Leap 墙，证明锚定收缩并闭合 $\mathcal{I} \leftrightarrow \mathcal{E}$。 |

---

## 5. 已核验相关工作与开源前沿定位

全部引文、会议、arXiv ID 与仓库链接均核验自 Stage 1 文献综述（57 条实时验证链接，51 个 arXiv ID）与第 2 部分 [`PAPER_ZH.md`](../posthoc-concept-extraction/PAPER_ZH.md)：

- **支柱 1 — 惰性/NTK、Leap 复杂度、顿悟与简单性偏置：** Jacot et al.（NeurIPS 2018，[`1806.07572`](https://arxiv.org/abs/1806.07572)）、Chizat et al.（NeurIPS 2019，[`1812.07956`](https://arxiv.org/abs/1812.07956)）、Yang & Hu $\mu\text{P}$（ICML 2021，[`2011.14522`](https://arxiv.org/abs/2011.14522)）；Abbe et al. MSP/Leap（COLT 2022 [`2202.08658`](https://arxiv.org/abs/2202.08658)、COLT 2023 [`2302.11055`](https://arxiv.org/abs/2302.11055)）、Yang et al. $\epsilon$-rank（[`2412.05144`](https://arxiv.org/abs/2412.05144)）；Power/Liu/Gromov/Lyu/Tian（[`2201.02177`](https://arxiv.org/abs/2201.02177)、[`2210.01117`](https://arxiv.org/abs/2210.01117)、[`2301.02679`](https://arxiv.org/abs/2301.02679)、[`2311.18817`](https://arxiv.org/abs/2311.18817)、[`2509.21519`](https://arxiv.org/abs/2509.21519)）及 [`Sea-Snell/grokking`](https://github.com/Sea-Snell/grokking)；Shah/Hermann–Lampinen/Pezeshki/Ash–Adams（[`2006.07710`](https://arxiv.org/abs/2006.07710)、[`2006.12433`](https://arxiv.org/abs/2006.12433)、[`2405.05847`](https://arxiv.org/abs/2405.05847)、[`2011.09468`](https://arxiv.org/abs/2011.09468)、[`1910.08475`](https://arxiv.org/abs/1910.08475)）。*本文增量：* 将四重边界统一为由提取门控认证的窗口 $\mathcal{W}_{\text{eff}}$，并补全 RKHS 参数范数分叉与优化器感知 WD 坍塌。
- **支柱 2 — 1-bit 压缩感知、重尾鲁棒与课程学习：** Plan & Vershynin（[`1109.4299`](https://arxiv.org/abs/1109.4299)、[`1202.1212`](https://arxiv.org/abs/1202.1212)、[`1502.04071`](https://arxiv.org/abs/1502.04071)）与 [`theophilec/1-bit-cs-with-lp-reproduction`](https://github.com/theophilec/1-bit-cs-with-lp-reproduction)、[`shuai-huang/1Bit-CS`](https://github.com/shuai-huang/1Bit-CS)；Sun–Zhou–Fan（*JASA* 2020，[`1706.06991`](https://arxiv.org/abs/1706.06991)）、Hodgkinson–Mahoney（ICML 2021，[`2006.06293`](https://arxiv.org/abs/2006.06293)）；Bengio et al.（ICML 2009）、Abbe–Cornacchia–Lotfi（NeurIPS 2023，[`2306.16921`](https://arxiv.org/abs/2306.16921)）、Panigrahi et al.（ICLR 2025 Oral，[`2410.05464`](https://arxiv.org/abs/2410.05464)）、Xu et al. *GrokTransfer*（ICLR 2025，[`2504.13292`](https://arxiv.org/abs/2504.13292)）、CBM（[`2007.04612`](https://arxiv.org/abs/2007.04612)）以及 [`mgiachetti/little-bit`](https://github.com/mgiachetti/little-bit)、[`microsoft/bitnet-b1.58-2B-4T`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)。*本文增量：* 1-bit *概念种子监督*同时提供相对 `rank_norm`/`log_sign` 的 `4.61×–7.57×`（MLP）/ `3.64×–4.73×`（ResMLP）`nuisLeak` 压制（相对线性幅值损失为 `5.99×–8.06×` / `3.36×–7.85×`）、径向/平移不可能性边界、抗污染 Leap-4 破壁与 Probit 抖动 Kalman 状态校准。
- **支柱 3 — 神经坍缩、谱合并、叠加与模型坍塌：** Papyan et al.（*PNAS* 2020，[`2008.08186`](https://arxiv.org/abs/2008.08186)）、Galanti et al.（ICLR 2022，[`2112.15121`](https://arxiv.org/abs/2112.15121)）、`Iso-C`/`SVC`/`TSV-M`（[`2502.04959`](https://arxiv.org/abs/2502.04959)、[`2602.05536`](https://arxiv.org/abs/2602.05536)、[`2412.00081`](https://arxiv.org/abs/2412.00081)）；Adler & Shavit（[`2409.15318`](https://arxiv.org/abs/2409.15318)）、Hänni et al.（[`2408.05451`](https://arxiv.org/abs/2408.05451)）、Liu, Liu & Gore（[`2505.10465`](https://arxiv.org/abs/2505.10465)）、`TALL-masks`（[`2405.07813`](https://arxiv.org/abs/2405.07813)）；BANs/Mobahi（[`1805.04770`](https://arxiv.org/abs/1805.04770)、[`2002.05715`](https://arxiv.org/abs/2002.05715)）与 Shumailov/MAD/Dohmatob/Gerstgrasser（[`2305.17493`](https://arxiv.org/abs/2305.17493)、[`2307.01850`](https://arxiv.org/abs/2307.01850)、[`2402.07043`](https://arxiv.org/abs/2402.07043)、[`2402.07712`](https://arxiv.org/abs/2402.07712)、[`2404.01413`](https://arxiv.org/abs/2404.01413)）。*本文增量：* 双重 $(\kappa_2, \mu_{\text{dead}})$ 重实例化律、极小矩阵三区跨越与*权重空间*锚定收缩对比纯自繁殖。
- **支柱 4 — 双向语义与单向电路提取：** Cruttwell et al.（[`2103.01931`](https://arxiv.org/abs/2103.01931)）、[`ACE`](https://github.com/joshseth/cores)（[`2602.22600`](https://arxiv.org/abs/2602.22600)）、[`unisub`](https://github.com/toshi2k2/unisub)（[`2512.05117`](https://arxiv.org/abs/2512.05117)）、[`SPD`](https://github.com/goodfire-ai/spd)（[`2506.20790`](https://arxiv.org/abs/2506.20790)）、[`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition)（[`2410.08417`](https://arxiv.org/abs/2410.08417)）、权重稀疏 Transformer（[`2511.13653`](https://arxiv.org/abs/2511.13653)）、`SWD`（[`2608.03913`](https://arxiv.org/abs/2608.03913)）、[`pykan`](https://github.com/KindXiaoming/pykan)、[`LieSD`](https://github.com/hulx2002/LieSD) 与 [`mais-lean`](https://github.com/seinari-ai/mais-lean)。*本文增量：* 标准稠密架构上的双向 $\mathcal{I} \leftrightarrow \mathcal{E}$ 回缩缺陷分解。

---

## 6. Stage 2 实证检验（`N = 10` 种子/单元，严格双侧 `p₂`）

全部实验顺序运行于 NVIDIA GeForce RTX 4080（总耗时 `9,591.73s`，`float64` 指标与检验，`0` NaN/Inf，`max_norm_rel_err = 8.37e-09 << 1e-6`，`JB_tr ≤ 0.5230`，`JB_va ≤ 0.5335`，`small_matrix_rmt_loaded = False`）。完整 SHA-256 校验和与 Stage 1 探索探针（`Probes A–G`，闭合 `2 [FATAL]`、`5 [MAJOR]`、`3 [MINOR]`）见 [`AUDIT_LOG.md`](AUDIT_LOG.md)。

**总裁定：** **`0 击杀触发 | 6/6 诚实部分通过（核心机制强力佐证）`**。

### 6.1 `P1` — 有效实例化窗口与反捷径门控（`PARTIAL`，`6/7`，无击杀）

![支柱 1：三机制实例化窗口、等宽惰性 NTK、反捷径门控与 Z_17 分叉](figures/fig1_pillar1_window.png)

| 实验臂（`N=10`，除注明外 `d=32`） | `tr_acc` | `va_acc` | `ov_U0` | `sigE` | `‖W₁‖_F` | `FR_Bnew` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Window_wd1e-2`（`5L ReLU MLP`） | `1.0000` | `0.9330` | **`0.9842`** | `0.6649` | `4.8908` | **`0.8547`** |
| `Window_wd5e-2`（`5L ReLU MLP`） | `1.0000` | `0.9342` | `0.9830` | `0.6647` | `4.3167` | `0.8548` |
| `Shortcut_99.5`（匹配 `AdamW wd=2e-2`） | `0.9996` | `0.5598` | `0.4547` | `0.2733` | `4.5271` | `0.6817` |
| `OverWD_AdamW_wd15`（`5L ReLU MLP`） | `0.4992` | `0.4975` | `0.0000` | `0.0000` | **`5.550e-26`** | `0.5000` |
| `OverWD_CoupledL2_0.25`（齐次 MLP） | `0.4992` | `0.4975` | `0.0000` | `0.1278` | **`3.883e-11`** | `0.5000` |
| `Leap4_Stall`（`5L ReLU MLP`） | `0.9653` | `0.5012` | `0.1393` | `0.1264` | `6.4434` | `0.5643` |
| `ResMLP_Window_wd1e-2`（`Pre-RMSNorm`） | `0.9989` | `0.9457` | **`0.9918`** | `0.6308` | `4.3435` | `0.8267` |
| `ResMLP_Shortcut_99.5` | `0.9996` | `0.5753` | `0.6586` | `0.2990` | `3.9338` | `0.7249` |
| `ResMLP_OverWD_AdamW_wd15`（Thm 1a 边界） | `0.8145` | **`0.8012`** | **`0.8704`** | `0.7622` | `0.1818` | `0.7989` |
| `Lazy_SGD_d256_a50`（`2L d=256`, `rel_dw1=0.059`） | `0.9265` | `0.8047` | **`0.1716`** | `0.1348` | `9.2256` | `0.6730` |
| `Rich_d256_Window`（`2L d=256`, `rel_dw1=1.955`） | `1.0000` | `0.9444` | **`0.9964`** | `0.6951` | `21.2224` | **`0.8930`** |

- **双检查点反捷径门控（`1b`）：** `Window_wd1e-2`（`spec_r_hat=4.10, spec_top_z=5.6022, extracted_ov_U0=0.9917, extracted_FR_Bnew=0.9269`）对比全部 4 种非窗口机制（`spec_r_hat=0.00, extracted_FR=0.5000`）：**有符号 `AUROC = 1.0000`（`gate_score` `p₂ = 4.65e-08`；`spec_top_z` `p₂ = 1.19e-06`）**。
- **$\mathbb{Z}_{17}$ 分叉（`1c`）：** `wd=1.0` 下 `f=0.45 → 0.75` 从 `0.3667` 跃升至 `0.9306`（`+0.5639, p₂ = 0.00195`），`f=0.80, wd=0` 嵌入范数膨胀 `56.11×`（`24.0354` 对比 `0.4284, p₂ = 0.00195`）。
- **精确未达项：** `Shortcut_99.5` 通过非击杀 `+0.40 ov`（`Win - SC = +0.5295 ov, +17.30% FR, p₂ = 0.00195`），未达严格 `ov ≤ 0.25` 与 `+20% FR`。

### 6.2 `P2` — 1-bit 尺度商去噪器与不可能性边界（`PARTIAL`，`3/5`，无击杀）

![支柱 2a：1-bit 尺度商去噪器对比线性幅值与压缩连续损失及不可能性边界](figures/fig2_pillar2_onebit_quotient.png)

| 损失臂（`5L ReLU MLP`，`N=10`） | `R0_Clean` `ov / nuisLk / FR` | `R1_Heavy` `ov / nuisLk / FR` | `R2_NuisMod` `ov / nuisLk / FR` | `R2H_Heavy` `ov / nuisLk / FR` | `Shift_c1.5` `ov / FR` | `AsymBias_0.5` `ov / FR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1bit_bce`** | `0.9839 / 0.0218 / 0.8544` | **`0.9839 / 0.0218 / 0.8544`** | **`0.9839 / 0.0218 / 0.8544`** | **`0.9839 / 0.0218 / 0.8544`** | `0.6961 / 0.7495` | `0.7318 / 0.7960` |
| `mse` | `0.9784 / 0.0300 / 0.8527` | `0.5618 / 0.0486 / 0.7201` | `0.6672 / 0.1446 / 0.7692` | `0.4377 / 0.1306 / 0.6754` | `0.6361 / 0.7553` | `0.6488 / 0.7614` |
| `huber_fixed` | `0.9812 / 0.0273 / 0.8525` | `0.9360 / 0.0380 / 0.8158` | `0.7294 / 0.1623 / 0.8057` | `0.6961 / 0.1369 / 0.7896` | `0.7105 / 0.7801` | `0.7165 / 0.7895` |
| `huber_adapt_mad`（仅训练集） | `0.9809 / 0.0280 / 0.8528` | `0.9163 / 0.0379 / 0.8033` | `0.7264 / 0.1617 / 0.8108` | `0.6942 / 0.1385 / 0.7880` | `0.7067 / 0.7805` | `0.7132 / 0.7865` |
| `l1` | `0.9876 / 0.0266 / 0.8599` | `0.9487 / 0.0357 / 0.8263` | `0.7300 / 0.1610 / 0.8175` | `0.7239 / 0.1308 / 0.7993` | `0.7096 / 0.7695` | `0.7221 / 0.7947` |
| `trimmed_mse` | `0.9864 / 0.0242 / 0.8582` | `0.9226 / 0.0389 / 0.8034` | `0.7302 / 0.1758 / 0.8165` | `0.7058 / 0.1430 / 0.7808` | `0.7200 / 0.7890` | `0.7279 / 0.8031` |
| `rank_norm`（仅训练集） | `0.9928 / 0.0167 / 0.8774` | `0.9563 / 0.0327 / 0.8299` | `0.8236 / 0.1651 / 0.8704` | `0.9438 / 0.1131 / 0.8412` | **`0.8236 / 0.8704`** | **`0.8236 / 0.8704`** |
| `log_sign` | `0.9961 / 0.0153 / 0.8823` | `0.9840 / 0.0257 / 0.8460` | `0.8783 / 0.1520 / 0.8675` | `0.9728 / 0.1006 / 0.8470` | `0.7185 / 0.7611` | `0.7393 / 0.8121` |
| `tanh_5` | `0.9905 / 0.0266 / 0.8400` | `0.9872 / 0.0284 / 0.8360` | `0.9833 / 0.0541 / 0.8321` | `0.9829 / 0.0306 / 0.8261` | `0.6736 / 0.7246` | `0.7711 / 0.7767` |

- **`Pre-RMSNorm ResMLP` 双架构复现：** `R2/R2H` 上全部 5 种线性幅值损失零击杀（`1bit_bce`：`ov=0.9912, nuisLk=0.0265`）；`nuisLeak` 比值相对 `rank_norm` 为 `4.73× / 3.71×`、`log_sign` 为 `4.40× / 3.64×`、`l1` 为 `7.85× / 4.41×`、`huber_fixed` 为 `7.27× / 4.52×`（均 `p₂ = 0.00195`）。
- **径向不可能性与精确未达项：** `sign_pos_rad = 0.5037`、`pure_core_rmsnorm = 0.5043` 对比 `pure_core_unnorm = 0.9578`（`p₂ = 0.00195`）、`impure_trained_rmsnorm = 0.7517`、`resmlp_skip = 0.8333`、`single_halfspace_k1 = 0.6335`、`huber_centered_rad = 0.8271`（较 RMSNorm `+0.3227`，`p₂ = 0.00195`，未达 `≥0.88`）。`Shift_c1.5` 中 `1bit - rank_norm = -0.1274 ov`（MLP）/ `-0.1814`（ResMLP，`p₂ = 0.00195`）；`AsymBias_0.5` 中 `-0.0918 ov`（MLP，`p₂ = 0.00391`，距 `-0.10` 差 `0.0082`；ResMLP `-0.0589, p₂ = 0.0840`）。

### 6.3 `P3` — 1-bit 概念锚点课程（`PARTIAL`，`2/3`，无击杀）

![支柱 2b：Leap-4 锚定、污染 Z_23 顿悟与因果 OU 隐状态探针](figures/fig3_pillar2b_curriculum.png)

- **`(3a)` 原语 I Leap-4：** `1Bit_Aligned`（`va=0.8504, ov_warm=0.9968, ov_U0=0.9953, st75=355.0`）与 `1Bit_Aligned_Cotrain`（`0.8569 / 0.9978 / 0.9973 / 327.5`）击败 `Scratch (0.4988 / 0.1279)`、`Corrupt_MSE (0.5534 / 0.4587)`、`Corrupt_Huber (0.7878 / 0.7117)` 与 `WrongBasin (0.4970 / 4.54e-4)`（均 `p₂ = 0.00195`）。披露 #2：`d_aux=4` 对比 `1`，干净 `Clean_MSE` 收敛更快（`235.0` 对比 `355.0`，`p₂ = 0.0156`）。
- **`(3b)` 原语 II $\mathbb{Z}_{23}$ `f=0.45`（余弦 LR，仅训练集辅助）：** `1Bit_Cyclic_Corrupt = 0.4368`（`va_best=0.4581`）在 `10/10` 种子击败 `Scratch_wd1.0 (0.2646)`、`cMSE (0.0447)`、`cHub (0.0430)`、`RandomLookup (0.0698)`、`WrongOp_Mult (0.1749)`（`p₂ = 0.00195`），与 `SinCos_Clean (0.3663, p₂ = 0.2500)` 持平。披露 #3：**`WD_Only (wd=2.0) = 0.7189`** 高于 `1Bit_Cyclic_Corrupt (wd=1.0)`（`p₂ = 0.00391`）。
- **`(3c)` 原语 III OU 隐状态序列（`2L Causal Transformer`，`n_few=150`，`final_norm=None`）：**

| 实验臂（`N=10` 种子） | `ov_U0` | `vT0_R2` | `vT1_R2` | `asym0` | `conv0_R2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Oracle_Kalman`（理论上限） | `1.0000` | `+0.7560` | `-0.0046` | `0.7864` | `+0.3686` |
| `Linear_RawX` | `0.0000` | `+0.4755` | `+0.4719` | `0.6494` | `-0.0937` |
| `Scratch` | `0.0683` | `+0.4399` | `+0.4652` | `0.6829` | `+0.1021` |
| **`1Bit_Axis0`** | **`0.4615`** | **`+0.5622`**（Oracle `74.4%`） | `+0.2900` | **`0.7239`** | **`+0.2847`** |
| **`1Bit_BothAxes`** | **`0.7328`** | `+0.5018` | `+0.5163` | `0.7156` | `+0.2427` |
| `MSE_Clean` / `MSE_Corrupt`（裁剪 100） | `0.3934 / 0.2676` | `+0.5260 / +0.5310` | `+0.3473 / +0.3063` | `0.7009 / 0.7119` | `+0.1066 / +0.1071` |
| `Huber_Corrupt` | `0.3071` | `+0.5078` | `+0.2838` | `0.6964` | `+0.1583` |
| `WrongAxis1_1Bit` / `Nuisance_1Bit` | `0.4700 / 0.0456` | `+0.2779 / +0.2265` | `+0.5766 / +0.2485` | `0.6461 / 0.6231` | `+0.0873 / +0.0706` |

`1Bit_Axis0` 在 `conv0_R2` 上击败 `Huber_Corrupt`（`+0.1265, p₂ = 0.00195`）、`ov_U0` 达 `1.5030×`（`p₂ = 0.00195`，未达 `2.0×`）；轴选择性 `vT0 - vT1 = +0.2723 (p₂ = 0.00195)`；负迁移 `Nuisance_1Bit - Scratch = -0.2134 vT0 (p₂ = 0.00195)`。披露 #4：`MSE_Corrupt` 施加 `clip_grad_norm_(100.0)` 后 `vT0` 差缩至 `+0.0312 (p₂ = 0.0645)`，`conv0` 仍 `+0.1776 (p₂ = 0.00195)`。

### 6.4 `P4` — 重实例化几何与极小矩阵容量跨越（`PARTIAL`，`2/5`，无击杀）

![支柱 3a/3b：等范数重实例化几何与 d=16/32 协同-冲突跨越](figures/fig4_pillar3_geometry_capacity.png)

- **`(4a)` 几何（`max_norm_rel_err = 5.49e-09`, `source_va ≥ 0.9405`）：** `ETF`（`k2=1.0000, aper=0.1250, mu_dead=0.0000, FR=0.9791, FT=0.9534, st75=12.0, sgd75=151.0`）击败 `ZeroPad_RankR (0.8190, 0.7346, 159.6, 13.30×)`、`HalfCone (0.8651, 0.8943, 56.0, 4.67×)`、`HeavyTail (k2=3.0461, 0.9461, 0.9488, 23.5, 1.96×)` 与 `Scratch (0.6351, 0.9111, 73.0, 6.08×)`（均 `p₂ = 0.00195`），与 `Proj_Iso (0.9800, p₂ = 0.4219; SGD75 快 1.76× p₂ = 0.0039)` 和精确 `U_0` 上 `SVD_NaiveAvg_Raw (0.9775, p₂ = 0.2148)` 诚实持平。未达项：`ETF - HeavyTail = +3.30% FR`（距 `+4%` 差 `0.7%`）；`ETF vs Proj_Aniso` AdamW `st75` `12.0 vs 15.0 (p₂ = 0.1562)`。见披露 #1。
- **`(4b)` 协同与冲突：** 概念内 `ov_U0` 单调上升（`d=16`：`0.4967→0.6247, p₂=0.0039`；`d=32`：`0.4966→0.7192, p₂=0.0020`；`d=16 FR K4-K1=+0.0336, p₂=0.1309`）。跨概念 **`d=16`**：`K1=0.9517, K2=0.9497 (p₂=0.4316)` → `K3` 骤降 `min=0.7485 (-19.79%, p₂=0.00195)` → `K8` 崩至 `min=0.4987`；**`d=32`**：`K1–K4 (0.9496–0.9422)` → `K6` 骤降 `min=0.6321 (-30.03%, p₂=0.00195)`。

### 6.5 `P5` — `G = 6` 多代闭环（`PARTIAL`，`2/3`，无击杀）

![支柱 3c：标准、稀缺数据与污染初值自愈三种机制的 G=6 多代轨迹](figures/fig5_pillar3c_multigen.png)

| 实验臂（`G=6, M=3`，每代全新数据/任务） | `Standard_n4000`（`g0 → g6 ov / FR / κ₂`） | `ScarceData_n600`（`g0 → g6 ov / FR / κ₂`） | `Corrupted_g0_SelfHeal`（`g0 → g3 → g6 ov / FR`） |
| :--- | :---: | :---: | :---: |
| `PureSelfBreed`（`init_w1=None`） | `0.995/0.944 → 0.961/0.829 (1.017)` | `0.995/0.935 →` **`0.137/0.562`** `(1.163)` | `0.448/0.544 → 0.978/0.854 → 0.956/0.830`（D5） |
| `Fresh_SingleGen_M3` | `0.995/0.944 → 0.988/0.919 (1.000)` | `0.995/0.935 →` **`0.404/0.549`** `(1.455)` | `0.448/0.544 → 0.988/0.914 → 0.988/0.919` |
| `Anchored_NaiveAvg` | `0.995/0.944 → 0.592/0.759 (1.119)` | `0.995/0.935 → 0.396/0.656 (1.124)` | `0.448/0.544 → 0.606/0.755 → 0.619/0.758` |
| `Anchored_SVD_NaiveAvg_Raw` | `0.995/0.944 → 0.686/0.658 (1.255)` | `0.995/0.935 → 0.647/0.637 (1.285)` | `0.448/0.544 → 0.716/0.683 → 0.649/0.646` |
| `Anchored_ProjMean_Proj` | `0.995/0.944 → 0.992/0.930 (1.023)` | `0.995/0.935 → 0.829/0.727 (1.072)` | `0.448/0.544 → 0.992/0.924 → 0.992/0.927` |
| **`Anchored_ProjMean_ETF`** | `0.995/0.944 →` **`0.992/0.927 (1.000)`** | `0.995/0.935 →` **`0.840/0.739 (1.008)`** | `0.448/0.544 →` **`0.992/0.927 → 0.992/0.929`** |

稀缺数据 `ETF` 较 `Fresh_SingleGen_M3` 提升 **`+0.4356 ov / +18.97% FR`（`p₂ = 0.00195`）**；自愈 `g0=0.4477/0.5440 → g3=0.9920/0.9267`（`p₂ = 0.00195`）；标准数据下 `ETF` 击败 `NaiveAvg (+16.88%)`、`SVD_Raw (+26.96%)`、`PureSelfBreed (+9.85%)`（`p₂ = 0.00195`），并与 `ProjMean_Proj` 诚实持平（`0.9273 vs 0.9300, p₂ = 0.6758`）。未达项：`n=4000` 下 `Fresh_SingleGen_M3` 已饱和（`+0.87% FR, p₂ = 0.0195`，未达 `+8%`）；`PureSelfBreed (n_sb=4000)` 衰减 `-11.51% FR`（披露 #5）。

### 6.6 `P6` — 双向可逆性与解耦缺陷分解（`PARTIAL`，`1/3`，无击杀）

![支柱 4：端到端缺陷机制、解耦 Spearman 分解与未配对 Z_17 诚实零结果](figures/fig6_pillar4_reversibility.png)

- **`(6a)` 端到端机制（`max_norm_rel_err = 8.37e-09`）：** `Oracle_ETF (0.0000, 0.0000, 0.0000, FR=0.9805)` → **`Window_ProjMean_ETF (0.1633, 0.0000, 0.0435, FR=0.9370)`** → `Window_ProjMean_Proj (0.1633, 0.0054, 0.0451, FR=0.9354)` → `Window_SVD_NaiveAvg_Raw (1.0267, 0.0061, 0.3550, FR=0.6254)` → `Outside_Lazy_ETF (1.3092, 0.0000, 0.4530, FR=0.5274)` → `Outside_WDCollapse_ETF`（`δ_func=0.4804, FR=0.5000`；修复前 `(1.0000, 1.0000)`，修复 #2 后 `(1.4142, 1.7500)`）。`WinETF` 显著击败 `SVD_Raw`、`Lazy` 与 `WD`（`p₂ = 0.00195`），略高于严格 `0.15/0.03` 门控（远低于击杀线 `0.08`）。
- **`(6b)` 解耦 10k 次种子分层置换检验（全通过）：** 固定 `δ_cone=0` **`ρ = +0.9654`（`within = +0.9829, p₂ = 9.999e-05`）**；固定 `δ_sub=0` **`ρ = +0.8047`（`within = +0.8516, p₂ = 9.999e-05`）**；复合 `6a` **`+0.9338` 修复前 / `+0.9848` 修复 #2 后**（`p₂ = 9.999e-05`）；并集 **`+0.9648`（`within = +0.9740, p₂ = 9.999e-05`）**。
- **`(6c)` 诚实零结果（披露 #6）：** 未配对同任务 $\mathbb{Z}_{17}$ 对（`G9≥0.85`：`6/10` 对比 `8/10`）得 `z_ov = +0.4102` 对比 `z_dj = +0.0400`，有符号 **`AUROC = 0.3333 (p₂ = 0.4286)`**（未翻转）。

---

## 7. 强制披露、`v0.1.0` 修复、局限性与未来方向

1. **披露 #1（`P4(4a)`/`P6(6a)` 划分范围）：** 冻结 `B_new` 读出头拟合于 `X_tr (n=4000)` 而非 `X_few (n=500)`，`X_va` 严格不相交且 `JB ≤ 0.5335`（`P1`、`P2`、`P3`、`P4(4b)`、`P5` 均执行严格三路划分）。
2. **披露 #2（`P3(3a)` 锚点不对称）：** `1Bit_Aligned` 使用 4 维 Leap-1 半空间（`d_aux=4`）对比 MSE/Huber 的 1 维 Leap-2 `y`（`d_aux=1`）；干净条件下 `Clean_MSE` 收敛更快（`235.0` 对比 `355.0`，`p₂ = 0.0156`），`Corrupt_Huber` 在 Leap-4 微调后恢复至 `ov_U0 = 0.9731`。
3. **披露 #3（`P3(3b)` 权重衰减主导边界）：** $\mathbb{Z}_{23}$ `f=0.45` 下 `WD_Only (wd=2.0) = 0.7189` 优于 `1Bit_Cyclic_Corrupt (wd=1.0) = 0.4368`（`p₂ = 0.00391`）；匹配 `wd=1.0` 时 `1Bit_Cyclic_Corrupt` 在 `10/10` 种子击败全部 5 个对照（`p₂ = 0.00195`）。
4. **披露 #4（`P3(3c)` 梯度裁剪与 `Huber_Corrupt`）：** `MSE_Corrupt` 施加 `clip_grad_norm_(100.0)`（`vT0 +0.0312, p₂ = 0.0645; conv0 +0.1776, p₂ = 0.00195`）；`Axis0 / Huber_Corrupt` `ov = 1.5030×`（`p₂ = 0.00195`，未达 `2.0×`），同时 `conv0 +0.2847 vs +0.1583`。
5. **披露 #5（`P5` `n_sb=4000` 漂移缩放与 `5c`）：** `Standard PureSelfBreed` 使用 `n_sb=4000`（`-11.51% FR`）对比 `ScarceData n_sb=600`（`0.137/0.562`）；`5c` 中 `PureSelfBreed g=0` 使用真实标签，故 `5c` 仅评估 `Anchored_ProjMean_ETF` 自愈。
6. **披露 #6（`P6(6c)` 未配对 $\mathbb{Z}_{17}$ 零结果）：** 独立随机种子选取不同稀疏 DFT 频率子集导致 `AUROC = 0.3333 (p₂ = 0.4286)`，呼应第 2 部分定理 2c。
7. **两项 `v0.1.0` 独立包修复：** (a) `make_disjoint_splits(n_few=0)` 空划分防护（测试 #17）；(b) `compute_round_trip_defect` 在 0 行 `U_hat`/零核下返回精确 Thm 4b 边界 `(√2, 2 - 1/r)`（测试 #18；不可变 JSON 修复前保守为 `sp_comp_6a = +0.9338`，修复后为 **`+0.9848`**）。

**局限与展望：** 实验局限于领域中立的极小矩阵纯数学原语（`d ∈ {16, 32, 64, 256}`、`2L–5L`）；向十亿级预训练主干与非高斯输入谱推广、按主导 DFT 频域分组重测 `P6(6c)`、对条件 **(H-Cont)** 给出第一性原理证明，以及对定理 1a–4b 进行 Lean 4 机械化形式验证均为开放研究方向。

---

## 附录 A. 完整自包含数学证明（A.1–A.11）

### A.1 定理 1a 证明（三机制相图与优化器感知边界）
**(1) 惰性 NTK 与梯度饥饿：** $f_\alpha(\theta; x) = \alpha_{\text{lazy}}(f(\theta; x) - f(\theta_0; x))$ 配合梯度流 $\dot{\theta} = -\alpha_{\text{lazy}}^{-2}\nabla_\theta\mathcal{L}(f_\alpha(\theta))$（SGD $\eta = \eta_0/\alpha_{\text{lazy}}^2$）使 $\|\dot{\theta}(t)\|_2 = \alpha_{\text{lazy}}^{-1}\|\nabla_\theta f(\theta_t)^\top \nabla_{f_\alpha}\mathcal{L}\|_2$，积分得 $\|\Delta W_1\|_F \le C/\alpha_{\text{lazy}}$。在初始化奇异隙 $\Delta_{\text{init}} := \sigma_r(W_1(0)) - \sigma_{r+1}(W_1(0)) > 0$ 下，Wedin $\sin\Theta$ 定理给出 $\|\sin\Theta(V_r(T), V_r(0))\|_{\text{op}} \le \frac{\|\Delta W_1\|_{\text{op}}}{\Delta_{\text{init}} - \|\Delta W_1\|_{\text{op}}}$，故 $|\operatorname{ov}(V_r(T), U_0) - \operatorname{ov}(V_r(0), U_0)| \le \frac{\sqrt{2}C}{\alpha_{\text{lazy}}(\Delta_{\text{init}} - C/\alpha_{\text{lazy}})} \to 0$。对于正交 Leap-1 捷径 $u_{\text{short}}$（一致率 $1 - \varepsilon_{\text{short}}$），$\mathbb{E}[y(u_{\text{short}}^\top x)] = (1-2\varepsilon_{\text{short}})\sqrt{2/\pi} = \Omega(1)$ 驱动边际 $m_t \ge \log((1-\varepsilon_{\text{short}})/\varepsilon_{\text{short}})$，将一致样本上残差压至 $\sigma(-m_t) \le \varepsilon_{\text{short}}$ 并饥饿 $\|\nabla_{W_1}\mathcal{L}\cdot\Pi_{\mathcal{S}_0}\|_F \le O(\varepsilon_{\text{short}})$。  
**(2) 有效窗口：** 分解 $W_1 = W_\parallel + W_\perp$。由于 $y \perp x_\perp$，$W_\perp=0$ 处总体梯度为零且 $H_{\perp\perp}\succeq 0$；小批 SGD+WD 满足 $\mathbb{E}\|W_\perp(t+1)\|_F^2 \le (1-\eta\lambda_{\text{wd}})^2\mathbb{E}\|W_\perp(t)\|_F^2 + \eta^2 \frac{d(d_{\text{in}}-r)\sigma_{\text{grad}}^2}{n_{\text{tr}}}$，展开得 $\mathbb{E}\|W_\perp(T)\|_F^2 \le e^{-2\eta\lambda_{\text{wd}}T}\|W_\perp(0)\|_F^2 + \frac{\eta d(d_{\text{in}}-r)\sigma_{\text{grad}}^2}{\lambda_{\text{wd}}n_{\text{tr}}}$，同时 $\|W_\parallel(T)\|_F^2 = \Omega(d)$。  
**(3) 过强 WD 与 Leap-$\ge 4$：** 无偏置齐次 $L \ge 3$ 层 ReLU MLP（排除 Pre-RMSNorm ResMLP）满足 $f(\rho\hat{\theta}; x) = \rho^L f(\hat{\theta}; x)$ 与 $|f(\hat{\theta}; x)| \le C_L\|x\|_2$。由 $h(u)=\log(1+e^{-u}) > 0$ 与 $h(u) \ge \log 2 - u/2$，优于 $\theta=0$ 的任意全局极小必满足 $\frac{\lambda}{2}\rho^2 < \log 2$ 且 $\frac{\lambda}{2}\rho^2 < \frac{\rho^L}{2}C_L\mathbb{E}\|x\|_2$，消去 $\rho$ 得 $\lambda_{\max}^{\text{L2}} := (2\log 2)^{(L-2)/L}(C_L\mathbb{E}\|x\|_2)^{2/L}$。解耦 AdamW 在 $|g_i| \gg \epsilon_{\text{Adam}}$ 时维持 $|w_i| \lesssim 1/\lambda_{\text{wd}}$；当强 WD 将梯度压至 $|g_i| = O(\|W\|^{L-1}) \ll \epsilon_{\text{Adam}} = 10^{-8}$ 时失去尺度不变性，更新退化为 $(1-\eta\lambda_{\text{wd}})w_t + O(\eta\|W\|^{L-1}/\epsilon_{\text{Adam}})$ 并指数归零。Leap-$k \ge 4$ 下初始相关阶 $O(d_{\text{in}}^{-k/2})$，需 $\tilde{\Omega}(d_{\text{in}}^{\max(k-1,1)})$ 在线 SGD / $\tilde{\Omega}(d_{\text{in}}^{\max(k,2)})$ 批量 GD。$\square$

### A.2 定理 1b 证明（最小范数顿悟分叉与反捷径门控）
**(1)** 泛化稀疏 Fourier 电路 $\theta_{\text{gen}}$ 满足全部 $p^2$ 对，其平方参数范数 $C_{\text{grp}}(p) = \|\theta_{\text{gen}}\|_2^2$ 与 $f$ 无关。嵌套子集 $\mathcal{D}_{\text{tr}}(f_1) \subsetneq \mathcal{D}_{\text{tr}}(f_2)$ 使记忆可行集缩小，故 $\Phi_{\text{mem}}(f) := \inf_{\theta \in \Theta_{\text{unstruct}}(f)}\|\theta\|_2^2$ 单调不减。在 NTK/RKHS 极限（$K_{\text{tr}} = J_{\text{tr}}J_{\text{tr}}^\top \succ 0$）下，最小 $L_2$ 参数位移 $\Delta\theta_{\text{mem}} = J_{\text{tr}}^\top K_{\text{tr}}^{-1} Y_{\text{tr}}$ 的精确平方参数范数为 $\Phi_{\text{mem}}^{\text{NTK}}(f) = \operatorname{Tr}(Y_{\text{tr}}^\top K_{\text{tr}}^{-1} Y_{\text{tr}})$；追加样本 $(x_{n+1}, y_{n+1})$ 由分块求逆产生 Schur 补增量 $\|r_{n+1}\|_2^2 / s_{n+1} > 0$（对有界谱查表核呈 $\Theta(fp^2)$）。从而 $\Phi_{\text{mem}}(0^+) < C_{\text{grp}}(p) < \Phi_{\text{mem}}(1)$ 保证唯一临界点 $f_{\text{crit}}(p) \in (0, 1)$。  
**(2)** 机制 III 违反 `(G-Val)`；惰性/记忆化产生各向同性体谱（$\hat{r}=0$），正交捷径满足 $\mathcal{S}_1 \cap \mathcal{S}_2 = \{0\}$（$\hat{r}=0$），均违反 `(G-Spec)` 与 `(G-Unseen)`；唯独机制 II 同时通过三门控。$\square$

### A.3 定理 2a 证明（$\mathbb{R}_{>0}$ 商去噪与不可能性边界）
**(1)** $\alpha(x) > 0$ 时无噪 $\operatorname{sign}(\alpha(x) f(U_0 x)) = \operatorname{sign}(f(U_0 x))$；独立对称 $\eta$ 下 $\mathbb{P}(b=+1\mid x) = \mathbb{E}_\xi[F_\eta(\alpha(x) f(U_0 x))]$ 仅在 $f(U_0 x)=0$ 处跨过 $\frac{1}{2}$。因 $|\partial_g \ell_{\text{1bit}}(g,b)| = (1+e^{bg})^{-1} \le 1$，梯度二阶矩一致有限。  
**(2)** $\mathbb{E}[\xi_{\text{heavy}}^2] = \infty$ 时 Minkowski 不等式推出 MSE 风险与梯度方差无穷大。令 $s(x) = \alpha_{\text{nuis}}(x_\perp) f(U_0 x)$；对任意对称凸损失 $\rho$ 或严格单调变换 $T(y)$，条件极小 $\hat{y}^*(x) = \varphi_\rho(s(x))$ 对 $s$ 严格递增（固定 $\delta$ Huber 对 $\mathbb{E}[\psi_\delta(a-\xi s-\eta)]=0$ 隐函数求导得 $\varphi_\delta'(s) = \mathbb{E}[\xi\mathbf{1}\{|a^*-\xi s-\eta|<\delta\}] / \mathbb{E}[\mathbf{1}\{|a^*-\xi s-\eta|<\delta\}] > 0$；$L_1$ 为 $\operatorname{med}(\xi)s$）。非常数 $\alpha_{\text{nuis}}(x_\perp)$ 使 $\hat{y}^*$ 非 $\sigma(U_0 x)$-可测，由 $L^2(\mathcal{N}(0, I_{d_{\text{in}}}))$ 正交投影得 $\inf_{h \in L^2(\sigma(U_0 x))}\mathbb{E}[(h(U_0 x) - \hat{y}^*(x))^2] = \mathbb{E}[\operatorname{Var}(\hat{y}^*(x)\mid U_0 x)] > 0$，迫使 $\|W_1\Pi_{\mathcal{S}_0}^\perp\|_F > 0$。  
**(3)** $f_{\text{pos}}>0$ 使 $\operatorname{sign}(\alpha f_{\text{pos}})\equiv +1$（$H=0$）；平移/偏置使边界变为 $f + \mu_{\text{bias}}/\alpha = 0$，混入 $\alpha_{\text{nuis}}(x_\perp)$；极坐标 $z=R\hat{z}$（$R\perp\hat{z}$）令 $\operatorname{RMSNorm}(AR\hat{z})=\operatorname{RMSNorm}(A\hat{z})$ 严格 $\sigma(\hat{z})$-可测（$I=0$，中位数阈值精确上限 `50.0%`），而未归一化 1 次齐次 $\|\operatorname{ReLU}(AR\hat{z})\|_2 = R\|\operatorname{ReLU}(A\hat{z})\|_2$ 与非纯核 `RMSNorm` 比值均保留 $R$。$\square$

### A.4 定理 2b 证明（Leap 坍缩、Probit 抖动与错盆边界）
**(1)** $r$ 个 Leap-1 半空间 $\operatorname{sign}(u_j^\top x)$（$\mathbb{E}[b_j x] = \sqrt{2/\pi}u_j$）将输入压至 $W_1 = A U_0 + E_\perp$（$\|E_\perp\|_F/\|A\|_F \ll 1, \operatorname{rank}(A)=r$），令阶数 $k$ 奇偶复杂度比率达 $(d_{\text{in}}/r)^{k-1}$（在线单遍 SGD）或 $(d_{\text{in}}/r)^k$（批量 GD）。  
**(2)** 线性高斯 OU 系统中 $U_0 x_{1:T} = \Delta s_{1:T}$ 是 $v_T$ 的充分统计量，后验 $v_T\mid x_{1:T} \sim \mathcal{N}(\hat{v}_T, P_T)$，故 $u^\top\Delta s_{T+1}\mid x_{1:T} \sim \mathcal{N}(u^\top\hat{v}_T, \sigma_{\text{eff}}^2)$（$\sigma_{\text{eff}}^2 = u^\top P_T u + \sigma_s^2 > 0$）。从而 $p^*(x_{1:T}) = \Phi(\zeta)$（$\zeta = u^\top\hat{v}_T/\sigma_{\text{eff}}$），唯一 BCE 最优 logit 为 $g^*(x_{1:T}) = \operatorname{logit}(\Phi(\zeta)) = \sqrt{8/\pi}\,\zeta + \frac{2}{3\sqrt{2\pi}}(\frac{4}{\pi}-1)\zeta^3 + O(\zeta^5)$，因导数 $\frac{\phi(\zeta)}{\Phi(\zeta)(1-\Phi(\zeta))} > 0$ 而严格递增可逆。由 Markov 性，全部未来泛函（$g_{\text{asym}}, g_{\text{conv}}$）的贝叶斯预测均仅依赖 $\hat{v}_T$。  
**(3)** $\mathcal{S}_{\text{seed}} \perp \mathcal{S}_0$ 时 WD 将 $\|W_1\Pi_{\mathcal{S}_0}\|_F^2$ 修剪至各向同性下界 $\frac{r}{d_{\text{in}}}\|W_1(0)\|_F^2$ 以下，造成冻结随机水平与微调鞍点延迟。$\square$

### A.5 定理 3a 证明（双重 $(\kappa_2, \mathcal{A}_{\text{cone}})$ 最优性）
由 $\operatorname{ReLU}(t)^2 + \operatorname{ReLU}(-t)^2 = t^2$ 在 $\operatorname{Unif}(\mathbb{S}^{r-1})$ 上积分得 $\int g(u)\,d\mu(u) = \frac{1}{2r}$，故 $\mathcal{A}_{\text{cone}}(W_1) \le \frac{1}{2r}$。对 $A_{\text{ETF}} = \sqrt{d/r}[Q_f; -Q_f]$（$Q_f^\top Q_f = I_r$）：$A_{\text{ETF}}^\top A_{\text{ETF}} = \frac{2d}{r}I_r$（$\kappa_2 = 1.0000$）；每对贡献 $(q_i^\top u)^2$ 使 $g_{\text{ETF}}(u)\equiv\frac{1}{2r}$；且对几乎处处 $z \in \mathbb{R}^r$ 每对恰有一行激活，得 $A_{\text{act}(z)}^\top A_{\text{act}(z)} = \frac{d}{r}Q_f^\top Q_f = \frac{d}{r}I_r$（$\mu_{\text{dead}} = 0$）及精确线性逆 $z = \sqrt{r/d}\,Q_f^\top(h_1^+ - h_1^-)$。`ZeroPad_RankR` 在 $u = -\frac{1}{\sqrt{r}}\mathbf{1}$ 处孔径为零且仅正象限满秩（$\mu_{\text{dead}} = 1 - 2^{-r}$）；`HalfCone` 在 $-u_0$ 处为零；`HeavyTail`（$\sigma_1/\sigma_r=c$）具 $c^2$ 条件数，需 $\Omega(c^2\log(1/\epsilon))$ 一阶迭代。$\square$

### A.6 定理 3b 证明（概念内协同与三区冲突）
**(1)** 共享 $\mathcal{S}_0$ 且干扰正交（$Kr_{\text{nuis}} \le d_{\text{in}}-r$）的联合梯度 $G = \frac{1}{K}\sum_k(G_{k,\parallel}+G_{k,\perp})$ 在 $\mathcal{S}_0$ 上期望能量为 $\eta_s/(Kr)$（对齐时更高），而在各 $\mathcal{N}_j$ 上为 $\eta_n/(K^2 r_{\text{nuis}})$，故 $\operatorname{SNR}_{\text{eff}}^{\text{synergy}}(K) = \Theta(K\cdot\operatorname{SNR}_1)$。  
**(2)** $K$ 个正交 $r$ 子空间：Zone A（$2Kr \le d$）可分派互斥 $2r$ 行对偶块得零干扰与 $\kappa_2 = d/(Kr)$；Zone B（$d/(2r) < K \le d/r$）迫使共享 ReLU 混合或退化为低孔径锥（Steinitz 正基下界 $r+1$ 行、正 $(r+1)$-单纯形孔径 $\frac{1}{r(r+1)} < \frac{1}{2r}$）；Zone C（$Kr > d$）受弦 Welch 界 $\frac{r(\rho_{\text{lin}}-1)}{K-1}$ 与匹配滤波 SNR 上界 $\frac{1}{\rho_{\text{lin}}-1}$（$\rho_{\text{lin}}=2$ 时 `0 dB`）约束。$\square$

### A.7 定理 3c 证明（多代坍塌与锚定收缩）
**(1)** 新学生 `PureSelfBreed`（`init_w1=None`）在 $P_g$ 周围具 $O(d_{\text{in}}-r)$ 旋转对称性，强制 $\mathbb{E}[P_{g+1}\mid P_g] = \beta_g P_g + (1-\beta_g)\frac{r}{d_{\text{in}}}I_{d_{\text{in}}}$（$\beta_g = 1 - \frac{d_{\text{in}}}{d_{\text{in}}-r}\epsilon_g \in (0,1)$），推出几何衰减 $\mathbb{E}[q_g - r/d_{\text{in}}] = (\prod_{t=0}^{g-1}\beta_t)(q_0 - r/d_{\text{in}}) \to 0$。  
**(2)** 独立行置换 $P_{g,m}\in S_d$ 与 $\gamma>1$ 下，`NaiveAvg` 保持常数干扰信噪比，`SVD_NaiveAvg_Raw` 在 $\gamma>\sqrt{M}$ 时失败。  
**(3)** `ProjMean` 对 $O(d)\times O(r)$ 与 $\gamma$ 不变；在 **(H-Cont)**（$\delta_g \le c_0\varepsilon_g + \delta_{\text{floor}}, c_0 < \Delta_{\text{emp}}-2\delta_{\max}$）下 Davis–Kahan 给出 $\varepsilon_{g+1} \le \rho_{\text{con}}\varepsilon_g + \varepsilon_\infty$（$\rho_{\text{con}}<1$），`CompileETF` 每代重置 $\kappa_2\equiv 1, \mu_{\text{dead}}\equiv 0, \mathcal{A}_{\text{cone}}\equiv \frac{1}{2r}$。$\square$

### A.8 定理 4a 证明（渐近左右回缩与幂等性）
**(1)** 等秩投影算子满足 $\|\Pi_{\widehat{\mathcal{S}}_0}-\Pi_{\mathcal{S}_0}\|_{\text{op}} = \|\sin\Theta(\widehat{\mathcal{S}}_0,\mathcal{S}_0)\|_{\text{op}} \le \frac{\epsilon_{\text{inst}}}{\Delta_{\text{emp}}-2\epsilon_{\text{inst}}} \to 0$。  
**(2)** Procrustes 对齐 $\widetilde{U}_0 = R^*\widehat{U}_0$ 满足 $\|\widetilde{U}_0 - U_0\|_F^2 = 4\sum_j\sin^2(\theta_j/2) \le 2r\delta_{\text{op}}^2$；由对偶逆映射 $\hat{z} = R^*\sqrt{r/d}\,Q_f^\top(h_1^+-h_1^-)$ 构造 $\tilde{h}(h_1) = h_{\text{or}}^*(\operatorname{ReLU}(F_{\text{anti}}\hat{z})) \in \mathcal{H}_{\text{meas}}$，得 1-Lipschitz 风险界 $L_f\sqrt{2r}\,\delta_{\text{op}}$（MSE 为 $2rL_f^2\delta_{\text{op}}^2$，有限高斯表面积二元任务为 $C_{\text{iso}}\Gamma(f)\sqrt{r}\,\delta_{\text{op}}$）。  
**(3)** 由 A.7(3)，$\mathcal{T}=\mathcal{E}\circ\mathcal{I}^M$ 收缩向 $\Pi_{\mathcal{S}_0}$，故 $\|\Pi_{\mathcal{T}^2(W)}-\Pi_{\mathcal{T}(W)}\|_{\text{op}} \to 0$。$\square$

### A.9 定理 4b 证明（往返不可逆缺陷分解）
**(1)** Björck–Golub 标准基给出 $\delta_{\text{sub}} = \frac{1}{\sqrt{r}}\|\Pi_{\widehat{\mathcal{S}}_0}-\Pi_{\mathcal{S}_0}\|_F = \sqrt{\frac{2}{r}\sum_j\sin^2\theta_j}\in[0,\sqrt{2}]$；取最大主夹角方向 $f^*(U_0 x)=v_1^\top x$ 得极小极大下界 $\mathbb{E}|h(\Pi_{\widehat{\mathcal{S}}_0}x)-v_1^\top x| \ge \sqrt{2/\pi}\sin\theta_1 \ge \delta_{\text{sub}}/\sqrt{\pi}$。  
**(2)** $\mu_{\text{dead}}\in[0,1]$ 与 $(\kappa_2-1)/r\in[0,1-1/r]$ 令 $\delta_{\text{cone}}\in[0,2-1/r]$，零矩阵处连续取到 $2-1/r$ 并在 `ETF` 处恒为 0。  
**(3)** 加减 $\mathcal{R}^*_{\text{head}}(W_{\widehat{\mathcal{S}}_0}^{\text{ETF}})$ 与 $\mathcal{R}^*_{\text{head}}(W_{\text{core}})$ 即得 $\delta_{\text{func}}$ 精确三项望远镜恒等式。$\square$

### A.10 引理 A.10（正交双线性任务精确 Joint Bayes）
正交对合 $(z_1, z_2, z_3, z_4) \mapsto (z_1, z_2, -z_3, -z_4)$ 保持 $\mathcal{N}(0, I_4)$ 与 $B_1 = \mathbf{1}[z_1 z_2 + z_3 z_4 > 0]$ 不变而反号 $z_1 z_3 - z_2 z_4$，推出精确 $\mathbb{P}_{\text{Bayes}}(B_{\text{new}} \mid B_1) = 0.5000$。$\square$

### A.11 引理 A.11（原语 III 稳态 Kalman 抖动方差）
Riccati 递推 $P_{t+1} = \frac{\rho_v^2\sigma_s^2 P_t}{P_t+\sigma_s^2}+\sigma_v^2$ 收敛至 $P_\infty^2+(\sigma_s^2(1-\rho_v^2)-\sigma_v^2)P_\infty-\sigma_v^2\sigma_s^2=0$ 的唯一正根，给出 $R^2_{\text{Kalman}}(v_T) = 1 - \frac{(1-\rho_v^2)P_\infty}{\sigma_v^2}$。在 $\rho_v=0.94, \sigma_v=0.28, \sigma_s=0.45$ 下 $\operatorname{Var}(v_T)=0.6735$、$P_\infty=0.1564$、$R^2_{\text{Kalman}}=0.7678$。$\square$

---

## 参考文献（已核验原始来源）

- Abbe, E., Boix-Adserà, E., & Misiakiewicz, T. (2022). *The merged-staircase property.* COLT 2022, [arXiv:2202.08658](https://arxiv.org/abs/2202.08658).
- Abbe, E., Boix-Adserà, E., & Misiakiewicz, T. (2023). *SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics.* COLT 2023, [arXiv:2302.11055](https://arxiv.org/abs/2302.11055).
- Abbe, E., Cornacchia, E., & Lotfi, A. (2023). *Provable advantage of curriculum learning on parity targets with mixed inputs.* NeurIPS 2023, [arXiv:2306.16921](https://arxiv.org/abs/2306.16921).
- Adler, N., & Shavit, N. (2024). *On the complexity of neural computation in superposition.* [arXiv:2409.15318](https://arxiv.org/abs/2409.15318).
- Alemohammad, S., et al. (2024). *Self-consuming generative models go MAD.* ICLR 2024, [arXiv:2307.01850](https://arxiv.org/abs/2307.01850).
- Ash, J. T., & Adams, R. P. (2020). *On warm-starting neural network training.* NeurIPS 2020, [arXiv:1910.08475](https://arxiv.org/abs/1910.08475).
- Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). *Curriculum learning.* ICML 2009.
- Bushnaq, L., et al. (2025). *Stochastic Parameter Decomposition (`SPD`).* [arXiv:2506.20790](https://arxiv.org/abs/2506.20790), [`goodfire-ai/spd`](https://github.com/goodfire-ai/spd).
- Chizat, L., Oyallon, E., & Bach, F. (2019). *On lazy training in differentiable programming.* NeurIPS 2019, [arXiv:1812.07956](https://arxiv.org/abs/1812.07956).
- Cruttwell, G. S. H., et al. (2021). *Categorical foundations of gradient-based learning.* [arXiv:2103.01931](https://arxiv.org/abs/2103.01931).
- Dohmatob, E., Feng, Y., Yang, P., Charton, F., & Kempe, J. (2024). *A tale of tails.* ICML 2024, [arXiv:2402.07043](https://arxiv.org/abs/2402.07043).
- Dohmatob, E., Feng, Y., & Kempe, J. (2024). *Model collapse demystified: The case of regression.* NeurIPS 2024, [arXiv:2402.07712](https://arxiv.org/abs/2402.07712).
- Furlanello, T., et al. (2018). *Born again neural networks.* ICML 2018, [arXiv:1805.04770](https://arxiv.org/abs/1805.04770).
- Galanti, T., György, A., & Hutter, M. (2022). *On the role of neural collapse in transfer learning.* ICLR 2022, [arXiv:2112.15121](https://arxiv.org/abs/2112.15121).
- Gao, L., et al. (2025). *Weight-sparse transformers have interpretable circuits.* [arXiv:2511.13653](https://arxiv.org/abs/2511.13653).
- Gerstgrasser, M., et al. (2024). *Is model collapse inevitable?* [arXiv:2404.01413](https://arxiv.org/abs/2404.01413).
- Gromov, A. (2023). *Grokking modular arithmetic.* [arXiv:2301.02679](https://arxiv.org/abs/2301.02679).
- Hermann, K. L., & Lampinen, A. K. (2020). *What shapes feature representations?* NeurIPS 2020, [arXiv:2006.12433](https://arxiv.org/abs/2006.12433).
- Hodgkinson, L., & Mahoney, M. W. (2021). *Multiplicative noise and heavy tails in stochastic optimization.* ICML 2021, [arXiv:2006.06293](https://arxiv.org/abs/2006.06293).
- Jacot, A., Gabriel, F., & Hongler, C. (2018). *Neural tangent kernel.* NeurIPS 2018, [arXiv:1806.07572](https://arxiv.org/abs/1806.07572).
- Kaushik, P., et al. (2025). *Universal subspaces (`unisub`).* [arXiv:2512.05117](https://arxiv.org/abs/2512.05117), [`toshi2k2/unisub`](https://github.com/toshi2k2/unisub).
- Koh, P. W., et al. (2020). *Concept bottleneck models.* ICML 2020, [arXiv:2007.04612](https://arxiv.org/abs/2007.04612).
- Liu, Z., Michaud, E. J., & Tegmark, M. (2022). *Omnigrok.* [arXiv:2210.01117](https://arxiv.org/abs/2210.01117).
- Lyu, K., et al. (2024). *Dichotomy of early and late phase implicit biases can provably induce grokking.* ICLR 2024, [arXiv:2311.18817](https://arxiv.org/abs/2311.18817).
- Mobahi, H., Farajtabar, M., & Bartlett, P. L. (2020). *Self-distillation amplifies regularization in Hilbert space.* NeurIPS 2020, [arXiv:2002.05715](https://arxiv.org/abs/2002.05715).
- Panigrahi, A., et al. (2025). *Progressive distillation induces an implicit curriculum.* ICLR 2025 (Oral), [arXiv:2410.05464](https://arxiv.org/abs/2410.05464).
- Papyan, V., Han, X. Y., & Donoho, D. L. (2020). *Prevalence of neural collapse.* *PNAS* 117(40), [arXiv:2008.08186](https://arxiv.org/abs/2008.08186).
- Pearce, T., et al. (2024). *Bilinear MLPs.* [arXiv:2410.08417](https://arxiv.org/abs/2410.08417), [`tdooms/bilinear-decomposition`](https://github.com/tdooms/bilinear-decomposition).
- Pezeshki, M., et al. (2021). *Gradient starvation.* NeurIPS 2021, [arXiv:2011.09468](https://arxiv.org/abs/2011.09468).
- Plan, Y., & Vershynin, R. (2011/2013). *One-bit compressed sensing by linear programming.* *CPAM*, [arXiv:1109.4299](https://arxiv.org/abs/1109.4299).
- Plan, Y., & Vershynin, R. (2012). *Robust 1-bit compressed sensing and sparse logistic regression.* [arXiv:1202.1212](https://arxiv.org/abs/1202.1212).
- Plan, Y., & Vershynin, R. (2015/2016). *The generalized Lasso with non-linear observations.* *IEEE Trans. Inf. Theory* 62(3), [arXiv:1502.04071](https://arxiv.org/abs/1502.04071).
- Power, A., et al. (2022). *Grokking.* [arXiv:2201.02177](https://arxiv.org/abs/2201.02177).
- Schiffman, J. (2026). *Algorithmic core extraction (`ACE`).* [arXiv:2602.22600](https://arxiv.org/abs/2602.22600), [`joshseth/cores`](https://github.com/joshseth/cores).
- Shah, H., et al. (2020). *The pitfalls of simplicity bias in neural networks.* NeurIPS 2020, [arXiv:2006.07710](https://arxiv.org/abs/2006.07710).
- Shumailov, I., et al. (2024). *AI models collapse when trained on recursively generated data.* *Nature*, [arXiv:2305.17493](https://arxiv.org/abs/2305.17493).
- Sun, Q., Zhou, W., & Fan, J. (2020). *Adaptive Huber regression.* *JASA* 115(529), [arXiv:1706.06991](https://arxiv.org/abs/1706.06991).
- Tian, Y. (2025). *Provable scaling laws of feature emergence from learning dynamics of grokking ($\mathbf{Li}_2$).* [arXiv:2509.21519](https://arxiv.org/abs/2509.21519).
- Xu, Z., Ni, Z., Wang, Y., & Hu, W. (2025). *Let me grok for you (`GrokTransfer`).* ICLR 2025, [arXiv:2504.13292](https://arxiv.org/abs/2504.13292).
- Yan, C., et al. (2026). *Sparse weight decomposition for efficient circuit extraction (`SWD`).* [arXiv:2608.03913](https://arxiv.org/abs/2608.03913).
- Yang, G., & Hu, E. J. (2021). *Tensor Programs IV ($\mu\text{P}$).* ICML 2021, [arXiv:2011.14522](https://arxiv.org/abs/2011.14522).
- Yang, J., Zhao, Y., & Zhu, Q. (2024). *$\epsilon$-rank and the staircase phenomenon.* [arXiv:2412.05144](https://arxiv.org/abs/2412.05144).
