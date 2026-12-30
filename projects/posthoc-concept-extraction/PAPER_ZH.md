# 事后无数据概念提取、精确可辨识边界、多层深度定位与紧框架权重空间叠加组合

**软件包：** `concept_extraction` v0.1.0（MIT 协议）· **父仓库：** [`small-matrix-weight-physics`](../../README_ZH.md)（`small_matrix_rmt`）
**配套文档：** [中文说明 (`README_ZH.md`)](README_ZH.md) · [English Paper (`PAPER.md`)](PAPER.md) · [预注册审计与证伪台账 (`AUDIT_LOG.md`)](AUDIT_LOG.md)
**研究范围：** 100% 领域中立的数学深度学习物理与权重空间理论。

> **归属与认知声明：** 核心猜想与整体结构设计由人类作者提出；数学证明、代码实现、实验运行与审计台账由 AI 协助生成并原样归档以供复现。全部实证结论严格遵循预注册**双台账机制**：Stage 2a 原始主输出（`results/stage2a/`，`6/6` SHA-256 不可变校验）为 `1 CORROBORATED | 1 PARTIAL | 4 REFUTED`；Stage 2b 修复增补输出（`results/stage2b/`，`4/4` SHA-256 校验）严格分离，并采用精确双侧非参数检验。

---

## 摘要

仅给定 $M \ge 2$ 个由不同随机初始化、不同任务独立训练得到的神经网络检查点 $(\theta^{(1)}, \dots, \theta^{(M)})$，在**零真实数据、零共享预训练锚点（$\theta_{\text{pre}}$）、零联合重训练**的条件下，能否事后提取共享隐概念？本文建立一套四支柱数学理论与开源算子库（`concept_extraction v0.1.0`）：**（1）提取（支柱 1）：** 提出以精确 Voiculescu 自由概率噪声谱上沿 $\lambda_\pm^{\text{free}}(M,\alpha)$ 校准的**引擎 A（`GrassmannCore-ProjMean` / `SpecGram`）**，以及基于纯高斯探针 Kettenring–MAXVAR 多视图 CCA 与权重锚定自适应探针尺度的**引擎 B（`RepCore`）**；**（2）可辨识性（支柱 2）：** 证明模 $\mathcal{G}_{\text{arch}}$ 权重空间子空间交集的充要条件（定理 2a），三条尖锐不可能性定理——混杂因子纠缠（定理 2b）、循环群 $\mathbb{Z}_p$ 频域不相交盆地（定理 2c）、$O(r)$ 与 ReLU 锥 $S_r$ 等价类（定理 2d）——并以非对角中心化零对角线 Gram 拉回彻底消除低秩 Transformer Procrustes 零分布吸收（定理 2e）；**（3）多层深度定位（支柱 3）：** 基于二维菱形护城河的无穷直线 Hessian 二层障碍（定理 3a），构造无捷径纯数学深度阶梯（$D=1,2,3$），并提出活跃 PR 子空间受限 Haar 延续零分布与线性残差化定位器 **`PR-CondRepCore`**（定理 3b）；**（4）组合（支柱 4）：** 推导涵盖机制 I 坐标分离对偶直和（定理 4a）与机制 II Conway–Hardin–Sloane 弦 Welch 块 ETF 紧融合框架（定理 4b–4d）的闭式零重训练编译算子，证明精确线性匹配滤波信噪比相变律，并统一 `small_matrix_rmt` 第一定律（$\kappa_2=1.000$）、`Iso-C` 与 `SVC`。

在 NVIDIA RTX 4080 上以每单元 $N=10$ 独立种子验证（`results/stage2a/` `6,362.3s` + `results/stage2b/` `1,527.6s`，`0` NaN/Inf，全张量范数匹配误差 `≤2.46e-8`），预注册双台账结果为：**Stage 2a 不可变主台账：** `1 CORROBORATED (P3) | 1 PARTIAL (P6, 0 击杀) | 4 REFUTED (P1, P2, P4 字面门控, P5)`；**Stage 2b 严格双侧增补：** `P1b REFUTED（分裂）`、`P2b PARTIAL（0 击杀）`、`P5b REFUTED（真实高秩极限）`。核心亮点包括：`FamA-Nuis (γ=1.86)` 实现 `30/30` 精确 `r̂=4`，相对公平 `SVD(NaiveAvg)-Proj` 提升 **`+37.6%`**（`p₂=0.00195`，同时 `SpecGram` 崩溃 `0/10`）；顿悟后 `T1_Z17 (wd=1.0)` 实现 `null=3.27e-35`、有符号 `AUROC=1.000`、`Z=+9.42 vs +7.53`（`ΔZ=+1.94σ, p₂=0.00195`，距 `+2.0σ` 仅差 `0.06σ`）；`P3` 实现 `10/10` LOSO 严格深度序 `k*=1→2→3`（`p₂≤0.0137`）；`P4` 实现 `95%` D=1 精确 `k=1`、`10/10` D2_ReLU `k=2` 与 `100%`（`160/160`）负对照拒绝（主台账按字面 `(cell, layer)` `p₂=0.6352` 保持 `REFUTED`）；机制 II-A `ETF-Comp` 达到精确 `κ₂=1.000` 与 Welch 等号，在全部 `PW` 与 `ρ=1.0–2.0` 稠密下 `10/10` 种子最差核精度击败 **`Iso-C`**（`p₂=0.00195`；`ρ=3.0` 稠密 `p₂=0.0371`）。同时如实披露真实局限：`64%` 数据比例下的未顿悟 $\mathbb{Z}_{17}$、高秩 8-moat D2 上 `RepCore-Distill` 的谱压缩墙（`0.630/0.591 < PurifyCore_k1 0.673/0.675`）、`D3_AbsFold` 的 Leap-4 停滞、有符号瓶颈 `b_i < 0` 崩溃，以及已在公开版 `concept_extraction v0.1.0` 通过 `ProjectedTrunkMLP` 修复的 Stage 2 `RepCore-Proj_k2` 重置缺陷。

---

## 0. 引言与认知分层架构

父仓库 [`small-matrix-weight-physics`](../../README_ZH.md)（`small_matrix_rmt`）建立了跨现代架构的函数对称商、叠加–HTSR 谱平坦化（$\kappa_2\downarrow$）与联合净化训练（`PurifyCore`），但留下了**四个核心理论缺口**：（1）**事后无数据提取**（`PurifyCore` 需联合重训，而 `AlignCore` 在 $\mathbb{Z}_p$ 上未能击败 `NaiveAvg`）；（2）**权重空间精确可辨识边界**（现有理论均建立在激活/生成空间，且 Transformer 在 $V, d_{\text{in}} \le d_{\text{model}}$ 时遭遇 Procrustes 零分布坍塌）；（3）**多层组合层级**（此前基准均属深度 1，常数 `k=1` 足以抗衡 `Z_core`）；（4）**零重训练紧框架叠加组合**。

本文严格区分四类认知陈述：**（A）严格证明的数学定理**（命题 1、定理 1a–1c、2a–2e、3a–3b、4a–4d，完整证明见**附录 A.1–A.15**）；**（B）解析设计律**；**（C）Stage 1 探索性原型**（用于锁定 Stage 2 前排查陷阱）；**（D）经独立审计的 Stage 2a / Stage 2b 预注册实证检验**（第 6–7 节）。

---

## 1. 支柱 1 — 事后无数据逆向提取算子

### 1.1 `NaiveAvg`、`SVD(NaiveAvg)` 与 `AlignCore` 的结构性失效

设 $M \ge 2$ 个独立随机初始化模型在任务 $B_1, \dots, B_M$ 上共享概念子空间 $\mathcal{S}_0 = \operatorname{row}(U_0)$（$U_0 U_0^\top = I_r$，标签级联合贝叶斯上限 $\le 0.55$）。将经定理 3 规范化的单位 Frobenius 范数首层权重分解为 $\widehat{W}_1^{(m)} = A_m U_0 + E_m$（$E_m U_0^\top = 0$，$\|A_m\|_F^2 = \eta_s$，$\|E_m\|_F^2 = \eta_n = 1-\eta_s$，干扰空间 $\mathcal{N}_m = \operatorname{row}(E_m) \subseteq \mathcal{S}_0^\perp$ 维数 $r_{\text{nuis}}$，算子范数比 $\gamma := \|E_m\|_{\text{op}}/\|A_m\|_{\text{op}}$）。

**命题 1（基线失效机理 — 证明见附录 A.1）。**
1. **`NaiveAvg`：** 对独立零均值 $(A_m, E_m)$，信号与干扰总能量同按 $1/M$ 衰减，Frobenius SNR 恒为 $\eta_s/\eta_n$。
2. **`SVD(NaiveAvg)` 与公平保锥 `SVD(NaiveAvg)-Proj`（$\widehat{W}_1^{(1)} V_{:r} V_{:r}^\top$）：** 在**弱干扰（$\gamma < 1$）**且噪声子空间不相交时，其谱 SNR 确为 $O(M)$（因此是极强的弱干扰基线！），但在两处崩溃：（a）有限 $d$ 下 $\bar{A}^\top \bar{A}$ 的 Wishart 交叉项带来不随 $M$ 消失的 $O(r/d)$ 波动；（b）**强主动干扰（$\gamma > \sqrt{M}$）**下，干扰奇异值平方 $\Theta(\gamma^2/M^2)$ 压过信号 $\Theta(1/M)$（同理 `SpecGram` 在 $\gamma^2 \ge M$ 时崩溃）。而 **`GrassmannCore-ProjMean` 对 $\gamma$ 100% 不变**。
3. **`AlignCore`（匈牙利置换匹配）：** 无法消除连续概念内旋转 $R \in O(r)$，且仅能以 $O(1/M)$ 缓慢衰减干扰而非将其湮灭。

### 1.2 引擎 A — 闭式 Grassmann 流形交集（`GrassmannCore`）

**定义 1（`GrassmannCore` 双算子）。** 对薄 SVD $\widehat{W}_1^{(m)} = U_m \Sigma_m V_m^\top$：
1. **`GrassmannCore-ProjMean`：** 取活跃秩 $r_m$（`PR`、`GD`、`sv15` $[\sigma_i > 0.15\sigma_1]$ 或 `energy95` $[\text{累积}\sigma^2 \ge 0.95]$；Stage 2b 新增后两者），构造正交投影 $P_m := V_{m,:r_m} V_{m,:r_m}^\top$，并求均值 $\bar{P} := \frac{1}{M}\sum_{m=1}^M P_m$。
2. **`GrassmannCore-SpecGram`：** 构造 $G_m^{\text{spec}} := (\widehat{W}_1^{(m)})^\top \widehat{W}_1^{(m)} / \|\widehat{W}_1^{(m)}\|_{\text{op}}^2$ 并求均值 $\bar{G}_{\text{spec}} := \frac{1}{M}\sum_{m=1}^M G_m^{\text{spec}}$。

**定理 1a（左规范不变性与交集刻画 — 证明见附录 A.2）。**
*$\bar{P}$ 与 $\bar{G}_{\text{spec}}$ 对任意左正交变换 $Q_m \in O(d)$ 及正缩放 $\gamma_m > 0$ 严格不变。对概念内右旋转 $A_m \mapsto A_m R_m$（$R_m \in O(r)$），$\bar{P}$ 无条件严格不变，$\bar{G}_{\text{spec}}$ 在 $A_m^\top A_m \propto I_r$ 时不变。单位向量 $v$ 满足 $v^\top \bar{P} v = 1 - \frac{1}{M}\sum_m \sin^2\theta(v, \mathcal{S}_m)$，故 $\bar{P}v = v \iff v \in \bigcap_m \mathcal{S}_m$；$M=2$ 时非平凡特征值精确等于 $\cos^2(\theta_j/2), \sin^2(\theta_j/2)$（Björck–Golub 主角）。*

**定理 1b（自由概率噪声谱体精确上沿 — 证明见附录 A.3）。**
*设 $\mathcal{S}_m = \mathcal{S}_0 \oplus \mathcal{N}_m$，$D := d_{\text{in}} - r$，$\alpha := r_{\text{nuis}}/D \in (0, 1)$。当 $D \to \infty$ 且 $P_{\mathcal{N}_m}$ 渐近自由时，$\bar{P}|_{\mathcal{S}_0^\perp}$ 非原子谱支撑上/下沿精确为*
$$
\lambda_\pm^{\text{free}}(M, \alpha) = \frac{1 + (M - 2)\alpha \pm 2\sqrt{(M - 1)\alpha(1 - \alpha)}}{M},
$$
*在 $0$ 与 $1$ 处分别存在质量 $\max(0, 1 - M\alpha)$ 与 $\max(0, M\alpha - (M-1))$ 的原子。将 $\lambda = 1$ 与噪声谱完全分离的严格谱隙存在当且仅当 $\alpha < 1 - \frac{1}{M}$（即 $M > (1-\alpha)^{-1}$），闭合谱隙为 $\Delta_{\text{gap}}(M, \alpha) = \frac{1}{M}(\sqrt{(M-1)(1-\alpha)} - \sqrt{\alpha})^2 > 0$。有限 $D$ 下采用顺序去通胀零分布 `DeflatedNull` 校准（在 $\Pi_{<k}^\perp$ 内施加 Haar 旋转并按 $\mu_k + 2.5\max(\sigma_k, 0.01)$ 终止）。*

**定理 1c（有限 $D$ Davis–Kahan 恢复与 $\gamma$ 无关干扰湮灭 — 证明见附录 A.4）。**
*记有限 $D$ 经验谱隙 $\Delta_{\text{emp}} = 1 - \lambda_{\max}(\bar{P}|_{\mathcal{S}_0^\perp}) > 0$。若 $\|\widehat{P}_m - P_m\|_{\text{op}} \le \epsilon < \frac{1}{2}\Delta_{\text{emp}}$ 且 $\tau_{\text{null}} \in (1-\Delta_{\text{emp}}+\epsilon, 1-\epsilon)$，则精确恢复 $\hat{r}=r$，$\|\sin\Theta(\widehat{\mathcal{S}}_0, \mathcal{S}_0)\|_{\text{op}} \le \epsilon/(\Delta_{\text{emp}}-2\epsilon)$，且投影编译 $W_{1,\text{core}}^{\text{proj}} = \widehat{W}_1^{(1)} \widehat{U}_0^\top \widehat{U}_0$ 将正交干扰能量压至 $\le \epsilon^2/(\Delta_{\text{emp}}-2\epsilon)^2$（与干扰幅值比 $\gamma$ 无关）。*

### 1.3 引擎 B — 纯高斯探针多视图交集（`RepCore`）

**定义 2（`RepCore` 对偶 Kettenring–MAXVAR CCA）。** 针对权重无共同坐标系的深层 $\ell \ge 2$，抽取 $N$ 个合成高斯探针 $Z \sim \mathcal{N}(0, \sigma_{\text{probe}}^2 I_{d_{\text{in}}})$（零真实数据！），保留 $\sigma_i^2 > 2\times 10^{-3}\sigma_1^2$ 的中心化激活左奇异基 $Q_\ell^{(m)}$，对角化 $\mathbf{C}_\ell = \frac{1}{M}\mathbf{Q}_\ell^\top \mathbf{Q}_\ell$（严格 $GL(d_\ell)$ 不变），得到共享规范函数 $\psi_{\ell,j}(Z)$。**Stage 2b 修复：** 对未残差化的总第 $k$ 层流形 $\Psi_k$，秩检验**必须**采用定理 4 全干输入旋转零分布（$W_1^{(m)} R_b$），不可固定第 1 层。提供两种编译：**`RepCore-Proj`**（以冻结后激活缓冲 `ProjectedTrunkMLP` 施加 $\Pi_{A_1}$）与 **`RepCore-Distill`**（纯高斯探针自蒸馏），并配权重锚定自适应尺度 $\sigma_{\text{probe}} = \max(1.0, 1.5\operatorname{median}_i(|b_{1,i}|/\|(W_1)_{i,:}\|_2))$ 以缓解负偏置死区（不适用于任意非零均值数据偏移 $\mu \neq 0$）。

---

## 2. 支柱 2 — 权重空间精确可辨识性与不可能性定理

**定理 2a（子空间交集充要条件 — 证明见附录 A.5）。** $\bigcap_{m=1}^M \mathcal{S}_m = \mathcal{S}_0$ 成立当且仅当：**（0）全概念支撑** $\mathcal{S}_m \supseteq \mathcal{S}_0$；**（1）秩上限** $r < d_{\text{in}}$ 且 $r_{\text{nuis}} < D$（解释 `small_matrix_rmt` 中 $r=d_{\text{in}}$ 的 `C2` 失效）；**（2）无公共干扰** $\bigcap_m \mathcal{N}_m = \{0\}$；**（3）任务数下界**（Haar 一般位置下）$M \ge \lceil (1-\alpha)^{-1} \rceil$（严格正谱隙需 $M > (1-\alpha)^{-1}$）。

**定理 2b（混杂因子纠缠不可能性 — 证明见附录 A.6）。** 若全部 $M$ 个源任务同时依赖 $\mathcal{S}_0$ 与正交混杂 $\mathcal{S}_{\text{conf}}$ 且分布对交换反射 $R_{\text{swap}}$ 不变，则任何无数据 $O(d_{\text{in}})$ 等变算子的辨识错误率 $\ge 1/2$，必须引入不含 $\mathcal{S}_{\text{conf}}$ 的第 $M+1$ 个任务方可解耦。

**定理 2c（循环群 $\mathbb{Z}_p$ 频域多重性与不相交盆地不可能性 — 证明见附录 A.7）。** 对奇素数 $p$（$F=(p-1)/2$）及条件数 $1.000$ 的 Helmert-Simplex 嵌入，若各顿悟模型支持稀疏傅里叶频集 $S_m \subseteq \{1,\dots,F\}$，则 $\bigcap_m \mathcal{S}_m = \bigoplus_{k\in\bigcap S_m} V_k$（秩 $4|\bigcap S_m|$）；若 $\bigcap S_m = \emptyset$，则 $\bar{P}$ 无特征值 $1$ 且 Transformer 嵌入 Gram 恒正交 $\langle E_A E_A^\top, E_B E_B^\top \rangle_F = 0$。当 $M=2$ 且随机选 $s$ 个主频时，重叠概率为 $1 - \binom{F-s}{s}/\binom{F}{s}$（$2s \le F$），$s > (p-1)/4$ 时必重叠。

**定理 2d（$O(r)$ 子空间与 $S_r$ ReLU 锥等价类 — 证明见附录 A.8）。** 子空间/Gram 算子严格在 $O(r)$ 意义下辨识；要进一步打破至有符号置换 $S_r$，必须跨任务共享非光滑多面体折痕超平面 $\{u_j^\top x + c_j = 0\}_{j=1}^r$。

**定理 2e（低秩 Procrustes 零分布吸收与精确零对角线 Gram 修复 — 证明见附录 A.9）。** 设 $E_A, E_B \in \mathbb{R}^{n \times d_{\text{model}}}$ 满足 $n \le d_{\text{model}}$。**（1）** 若 $\Sigma_A=\Sigma_B=r_E^{-1/2} I_{r_E}$ 且 $L\operatorname{im}(U_B)=\operatorname{im}(U_A)$，无约束 $O(d_{\text{model}})$ Procrustes 100% 吸收 $L$（$\|E_A^\top L E_B\|_* = 1.000$）。**（2）** 对离散词表（$n=V$），对 $G=EE^\top$ 双中心化、对角清零并再减去非对角均值 $\bar{g}_{\text{off}}=-\operatorname{Tr}(\widetilde{G})/(V(V-1))$ 得 $\widetilde{G}^{\text{off}}$；对连续输入（$n=d_{\text{in}}$）取无迹投影 $\widetilde{G}^{\text{tr}} = G - \frac{\operatorname{Tr}G}{d_{\text{in}}}I_{d_{\text{in}}}$；定义注意力拉回 $\mathcal{K}_{QK}=EM_{QK}E^\top, \mathcal{K}_{VO}=EM_{VO}E^\top$。则其严格在 $\mathcal{G}_{\text{res}}\times(GL(d_h)^2)^H$ 下不变，离散置换零分布均值**精确为零**（$\mathbb{E}_\Pi=0$），连续对称 $\widetilde{G}^{\text{tr}}\in\mathcal{V}_0$ 零分布均值为 $0$ 且方差精确为 $\frac{2}{(d_{\text{in}}-1)(d_{\text{in}}+2)}$（非对称拉回用 Haar-$O(d_{\text{in}})$ MC 校准）。

---

## 3. 支柱 3 — 深层组合层级（$D=1,2,3$）与 `PR-CondRepCore`

**定理 3a（二维菱形护城河的无穷直线 Hessian 障碍 — 证明见附录 A.10）。** 任何有限宽单隐层 ReLU 网络的分布拉普拉斯算子仅支撑在无穷直线上，因此**无法**精确表示紧致轮廓函数 $\phi_{\text{moat}}(s_1, s_2) = ||s_1|+|s_2|-c_1| - \mu_2$（$c_1 > 0$）；而双隐层 ReLU 网络仅需 **6 个神经元**（4 个计算 $|s_1|,|s_2|$，2 个计算 $(r-c_1)_+, (c_1-r)_+$）即可精确表示。

*纯数学无捷径基准（$x\sim\mathcal{N}(0,I_{32})$，`JB≤0.55`）：* `D=1`（`Family A`）为 $s_{2j}s_{2j+1}$ 的 Walsh–Hadamard 符号和；`D=2`（`DiamondMoat-D2`）在 4 对坐标上施加菱形护城河（`G10(2)` 如实同时记录 `LinAcc`、`1L_few` 与 `1L_full`）；`D=3`（`HierNet-2Fold-Block`, $\beta=0.10$）为两级正交块折叠阶梯（Leap-$\le 2$），并设纯零线性三折 `D3-AbsFold`（`16→8→4→|v|`）以检验 Leap-4 墙。

**定理 3b（`PR-CondRepCore` 活跃 PR 子空间受限 Haar 零分布与线性残差化 — 证明见附录 A.11）。** 在合成高斯探针 $Z$ 上，第 $\ell \ge 2$ 层先向 $B_{<\ell} = \operatorname{span}(H_{\ell-1}^{(1)}, H_{\ell-1}^{(2)})$ 正交补投影以消除前层线性回声，计算岭正则前 $q=4$ 阶典型相关平方均值 $T_{\text{CCA}}(\ell)$，再固定 $h_{\ell-1}^{(2)}$ 并仅在其活跃 PR 子空间 $V_{\text{eff}}\in\operatorname{St}(r_{\text{eff}}, d_{\ell-1})$（$r_{\text{eff}}=\lceil\operatorname{PR}(\bar{H}_{\ell-1}^{(2)})\rceil$）内施加正交旋转 $Q_{\text{full}}^{(b)} = V_{\text{eff}} Q_b V_{\text{eff}}^\top + (I - V_{\text{eff}} V_{\text{eff}}^\top)$。该变换严格保持活跃子空间 Frobenius 范数，同时消除输入旋转 $L^2$ 污染与死神经元各向异性偏置，无需白化尾噪声。门控规则：$k^*_{\text{pred}} = \max\{k : \forall \ell \le k,\; Z_{\text{cond}}(\ell) > 2.0 \land \Delta C(\ell) > 0.03\}$。

---

## 4. 支柱 4 — 零重训练权重空间组合与紧框架叠加闭合

给定 $M_{\text{core}}$ 个正交概念基 $U_a \in \mathbb{R}^{r \times d_{\text{in}}}$（$U_a U_b^\top = \delta_{ab} I_r$），定义 $\rho_{\text{lin}} := M_{\text{core}} r / d$ 与 $\rho_{\text{ReLU}} := 2\rho_{\text{lin}}$。

**定理 4a（机制 I：对偶坐标分离直和与 ReLU 混合惩罚 — 证明见附录 A.12）。** 当 $\rho_{\text{ReLU}}\le 1$ 时，$W_{\text{comp}}^{\text{DirectSum}} = \bigoplus_a [Q_a U_a; -Q_a U_a]/\sqrt{2}$ 在全部概念同时激活下仍实现**精确零跨概念 ReLU 干扰**并可线性无损重构 $s_a$；任意保持 $Q_a^\top Q_b=0$ 的一般正交旋转 $Q_{\text{mix}}\in O(d)$ 均引入严格正的 ReLU 混合方差；同时零重训练解锁单核仅 `50%` 随机猜的跨概念双线性任务 $B^{(a\otimes b)} = \mathbf{1}[s_a^\top s_b > 0]$。

当 $\rho := \rho_{\text{lin}} > 1$（**机制 II**）时，经交替极大极小弦排斥与紧框架极分解投影构造 $W_{\text{comp}}^{\text{ETF}} = \rho^{-1/2}\sum_{a=1}^M Q_a U_a$（$Q_a \in \operatorname{St}(r, d)$）。

**定理 4b（弦 Welch 紧融合框架下界 — 证明见附录 A.13；Conway–Hardin–Sloane 1996）。** 当 $Mr \ge d$ 时，$\max_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge \frac{1}{M(M-1)}\sum_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge \mathcal{I}_{\text{Welch}}(d,r,M) := \frac{r(Mr-d)}{d(M-1)} = \frac{r(\rho-1)}{M-1}$，等号成立当且仅当构成**等弦紧融合框架**（$\sum_a Q_a Q_a^\top = \rho I_d$ 且两两交叠相等）。

**定理 4c（线性匹配滤波信噪比相变律 — 证明见附录 A.14）。** 在**机制 II-A（线性残差流）**下，$\hat{s}_a = \sqrt{\rho}\,Q_a^\top(W_{\text{comp}}x)$ 在 $k_{\text{act}}$ 概念并发时满足：$\operatorname{SNR}_{\text{lin}}^{\text{ETF}} = +\infty$（$k_{\text{act}}=1$）、$\frac{M-1}{(k_{\text{act}}-1)(\rho-1)}$（$2\le k_{\text{act}}<M$）、$\frac{1}{\rho-1}$（$k_{\text{act}}=M$），相对 Haar 随机框架恒领先 $\frac{1-1/M}{1-1/\rho} > 1$。稠密并发下 $\rho=2.0$ 为精确 0 dB 临界点。需严格区分机制 II-A 与 **II-B（冻结 ReLU 首层）**：负偏置 $b_i < 0$ 仅适用于解码后的非负特征空间（Elhage 等，2022），在有符号瓶颈 $W_{\text{comp}}x$ 中反而摧毁信号。

**定理 4d（叠加–平坦化第一定律闭合 — 证明见附录 A.15）。** 对正交 $U_a$ 与任意紧融合框架，$W_{\text{comp}}^{\text{ETF}}(W_{\text{comp}}^{\text{ETF}})^\top = I_d$，故 $\operatorname{PR}=d$ 且 **$\kappa_2(W_{\text{comp}}^{\text{ETF}}) = 1.000000$**，统一了 `small_matrix_rmt` 第一定律、`Iso-C`（紧性但非等弦）、`SVC`（共享方向谱过累积校准）与 Conway–Hardin–Sloane 堆积。

---

## 5. 相关工作与开源前沿定位

完整英文文献与核验 URL 见 [`PAPER.md`](PAPER.md) 第 5 节与参考文献；核心近邻对比如下：
- **模型合并与谱子空间：** 任务向量/掩码类（Task Arithmetic [`2212.04089`](https://arxiv.org/abs/2212.04089)、TIES [`2306.01708`](https://arxiv.org/abs/2306.01708)、DARE [`2311.03099`](https://arxiv.org/abs/2311.03099)、TALL-masks [`2405.07813`](https://arxiv.org/abs/2405.07813)、[`mergekit`](https://github.com/arcee-ai/mergekit)、[`fusion_bench`](https://github.com/tanganke/fusion_bench)）与谱合并类（TSV-M [`2412.00081`](https://arxiv.org/abs/2412.00081)、KnOTS [`2410.19735`](https://arxiv.org/abs/2410.19735)、[`Iso-C`](https://github.com/danielm1405/iso-merging) [`2502.04959`](https://arxiv.org/abs/2502.04959)、Core Space [`2509.17786`](https://arxiv.org/abs/2509.17786)、[`Subspace-Boosting`](https://github.com/ronskoro/Subspace-Boosting) [`2506.16506`](https://arxiv.org/abs/2506.16506)、[`SVC`](https://github.com/lyymuwu/SVC) [`2602.05536`](https://arxiv.org/abs/2602.05536)、ESM [`2602.20208`](https://arxiv.org/abs/2602.20208)、[`GS3R`](https://github.com/ewsn1593/GS3R) NeurIPS 2026 [`2611.10881`](https://arxiv.org/abs/2611.10881)）均依赖共享基座 $\theta_{\text{pre}}$；最接近的跨初始化实证近邻 [`unisub`](https://github.com/toshi2k2/unisub)（[`2512.05117`](https://arxiv.org/abs/2512.05117)）尚未建立自由概率谱隙、强干扰 $\gamma$ 不变性、残差化深度定位与 Welch 编译。
- **不变算法核与参数分解：** 最接近的概念对手 [`ACE`](https://github.com/joshseth/cores)（[`2602.22600`](https://arxiv.org/abs/2602.22600)）依赖真实激活与因果消融研究同任务种子；[`APD`](https://github.com/ApolloResearch/apd)/[`SPD`](https://github.com/goodfire-ai/spd)（[`2506.20790`](https://arxiv.org/abs/2506.20790)）、[Bilinear MLPs](https://github.com/tdooms/bilinear-decomposition)（[`2410.08417`](https://arxiv.org/abs/2410.08417)）与 [Anthropic Crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html) 均属单模型/需数据或改架构路线。
- **可辨识性、叠加复杂度与 AI4Science：** Adler & Shavit（[`2409.15318`](https://arxiv.org/abs/2409.15318)）从复杂度层面呼应了我们的稠密叠加相变墙；[`pykan`](https://github.com/KindXiaoming/pykan)、[`LieSD`](https://github.com/hulx2002/LieSD)、[`grokking-diagnostics`](https://github.com/lucky-verma/grokking-diagnostics) 与 [`mais-lean`](https://github.com/seinari-ai/mais-lean) 分别构成单模型符号/对称发现与 Lean 4 形式化的未来桥梁。

---

## 6. 经审计的实证验证（Stage 2a 不可变主台账 + Stage 2b 修复增补）

所有实验在 NVIDIA RTX 4080 上执行（$N=10$ 独立种子/单元，float64 运算，`0` NaN/Inf，`cond(E)=1.000`，连续单元 `JB≤0.540`，$\mathbb{Z}_{17}$ 总体 `JB=0.5294`，全张量范数匹配误差 `≤2.46e-8` / `≤2.11e-8`）。全部 SHA-256 摘要见 [`AUDIT_LOG.md`](AUDIT_LOG.md)。

### 6.1 支柱 1 — 引擎 A（`P1 REFUTED`，`P1b REFUTED` 分裂）

![图 1：支柱 1 事后无数据概念提取](figures/fig1_pillar1_extraction.png)

| 单元（`M`，阶段） | 主算子 | `r̂` 精确 | `ov` | 主 `B3_FR` | 公平 `SVD-Proj` | `SpecGram` | `AlignCore` | `NaiveAvg` | `B1_only` | `PurifyCore_L1` | `Scratch` | `p₂` vs `SVD-Proj` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Clean_FamA_M2`** (2a) | `SpecGram-Proj` | `10/10` | `0.9980` | **`0.9408`** | `0.8918` | `0.9408` | `0.8867` | `0.8581` | `0.8768` | `0.8991` | `0.5991` | `0.00195` |
| **`Clean_FamA_M3`** (2a) | `ProjMean(GD)-Proj` | `10/10` | `0.9987` | **`0.9379`** | `0.8691` | `0.9392` | `0.8956` | `0.8405` | `0.8735` | `0.9218` | `0.6040` | `0.00195` |
| **`Clean_FamB_Z17_M3`** (2a, `80%`) | `ProjMean(GD)-Proj` *(击杀)* | `0/10` | `0.6521` | `0.6414` | `0.7000` | **`0.8517`** (`10/10`) | `0.7052` | `0.6552` | `0.6810` | `0.7672` | `0.4431` | *(GD 失效)* |
| **`FamA_Nuis (γ=1.46)`** (2a) | `ProjMean(GD)-Proj` | `8/10` | `0.9918` | **`0.8320`** *(ETF `0.8438`)* | `0.5773` | `0.6100` (`0/10`) | `0.7712` | `0.6971` | `0.7330` | `0.9309` | `0.6100` | `0.00586` |
| **`FamA_Nuis (γ=1.86)`** (2b) | `ProjMean(sv15)-Proj` | **`10/10`** (`30/30`*) | `0.9837` | **`0.8918`** *(ETF `0.9020`)* | **`0.5159`** | **`0.5943`** (`0/10`) | `0.7546` | `0.6514` | `0.7385` | `0.9283` | `0.5943` | **`0.00195`** (`+37.6%`) |
| **`Clean_FamB_Z17_M3`** (2b, `64%`) | `ProjMean(sv15)-Proj` *(G9)* | `0/10` | `0.0000` | `0.4426` | `0.6296` | **`0.6944`** | `0.5796` | `0.5444` | `0.5333` | `0.6074` | `0.4426` | *(未顿悟 `0.699`)* |

*\*Stage 2b 中 `sv15/energy95/GD` 全部实现 `10/10` 精确 `r̂=4`（`30/30`），在全部 6 个基线上均为 `p₂=0.00195`（`89.3%` PC 捕获率；ETF `92.1%`），`SpecGram` 按定理 1/命题 1 崩溃至 `0/10`。`P1b` 因三划分后 `64%` 数据比例导致 $\mathbb{Z}_{17}$ 跌破顿悟阈值及均值 `γ=1.86<2.00` 而保持 `REFUTED`（分裂）。*

### 6.2 支柱 2 — 可辨识性与定理 2e（`P2 REFUTED`，`P2b PARTIAL` [0 击杀]）

![图 2：支柱 2 可辨识相边界与定理 2e Gram 修复](figures/fig2_pillar2_identifiability.png)

- **`(2a)`：** $\lambda_+^{\text{free}}$ `MAE = 0.0421 (D=32), 0.0162 (D=100), 0.0097 (D=200)`；`r=d` $\implies$ `10/10 r̂=0`；`M=2 < M_crit=3` 产生 `10.0` 假维 vs `M=3` 为 `0.0`；部分支撑 `recall_full=0.250, ov_true_2d=1.000`。
- **`(2b)`：** 混杂释放前 `r̂=8.0, AUROC=0.480`；加入 $B_3$ 后 `r̂=4.0, ov_U0=0.9986, ov_Uc=0.0004, AUROC=1.000 (p₂=1.83e-4)`。
- **`(2c)`：** `Z17` p-分类（均值 `0.943`）：`Spearman(|S_i ∩ S_j|, gram_raw) = +0.7119 (p=4.19e-8)`，`power_cos ρ=+0.7920 (p=9.23e-11)`。
- **`(2d)`：** `T2_ContSeq` 零分布 `0.8815 → 0.0000`，`Z_same 7.566 → 8.776 (p₂=0.00195)`，`AUROC=1.000, FP=0.00`；Stage 2a `T1_Z17 (wd=0.1)` 虽消零分布（`-5.94e-34`）但因未衰减初始化噪声致 `Z=-0.066`；Stage 2b 改用 **`wd=1.0, steps=3500`** 后模型顿悟（`0.993–0.997`，`k=1` 功率 `67.7%/67.1%`），**`null=3.27e-35`**，`AUROC=1.000 (p₂=1.20e-5)`，`FP@Z>2=0.05`，**`10/10` 种子击败 Procrustes（中位数 `+9.420 vs +7.533`，均值差 `+1.939σ`，配对中位差 `+1.870σ`，`p₂=0.00195`）**，距 `+2.0σ` 仅差 `0.061σ`。

### 6.3 支柱 3 — 深度阶梯（`P3 CORROBORATED`）与 `PR-CondRepCore`（`P4 REFUTED` 字面门控）

![图 3：支柱 3 无捷径深度阶梯 D=1, 2, 3](figures/fig3_pillar3_depth_ladder.png)

| 单元（`N=10`，宽度如实披露） | `M1/M2` | `Lin` | `1L_few` | `1L_full` | `LOSO k*` (`FR`) | `FR` 曲线 `[k=0..L-1]` | `Δ vs k=1` (`p₂`) | `Δ vs k=2` (`p₂`) | `Δ vs KA` (`p₂`) | `PR-CondRepCore pos_k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`D1_FamA_5L_ReLU`** (`d_hid=32`) | `0.952/0.950` | `0.499` | `0.614` | `0.955` | **`1`** (`10/10`) | `[0.591, 0.825, 0.774, 0.563, 0.504]` | — | — | `+32.1%` (`0.00195`) | `[1×10]`（**`10/10`**） |
| **`D1_FamA_5L_GELU`** (`d_hid=32`) | `0.972/0.969` | `0.499` | `0.614` | `0.955` | **`1`** (`10/10`) | `[0.609, 0.858, 0.785, 0.521, 0.504]` | — | — | `+35.4%` (`0.00195`) | `[1×9, 2]`（**`9/10`**） |
| **`D2_DiamondMoat_5L_ReLU`** (`d_hid=64`) | `0.812/0.820` | `0.501` | `0.574` | `0.776` | **`2`** (`10/10`) | `[0.572, 0.674, 0.785, 0.782, 0.547]` | **`+11.1%`** (`0.00195`) | — | `+23.8%` (`0.00195`) | `[2×10]`（**`10/10`**） |
| **`D2_DiamondMoat_5L_GELU`** (`d_hid=64`) | `0.818/0.814` | `0.501` | `0.574` | `0.776` | **`2`** (`10/10`) | `[0.583, 0.678, 0.717, 0.679, 0.525]` | **`+3.9%`** (`0.0137`) | — | `+19.2%` (`0.00195`) | `[1×5, 2×3, 3×2]` |
| **`D3_HierNet_6L_ReLU`** (`d_hid=64, β=0.10`) | `0.885/0.885` | `0.534` | `0.531` | `0.619` | **`3`** (`10/10`) | `[0.534, 0.649, 0.740, 0.796, 0.710, 0.546]` | **`+14.7%`** (`0.00195`) | **`+5.6%`** (`0.00195`) | `+25.1%` (`0.00195`) | `[2×5, 3×5]` |
| **`D3_AbsFold_6L_ReLU`** (`d_hid=48`, Leap-4) | `0.626/0.618` | `0.504` | `0.515` | — | `0` *(G9)* | `[0.513, 0.508, 0.504, 0.498, 0.498, 0.501]` | — | — | — | `[0×10]`（安全闭锁） |

![图 4：支柱 3 PR-CondRepCore 自适应深度定位](figures/fig4_pillar3_localizer.png)

**`P4` 裁定细则：** 主台账按字面 `(cell, layer)` 双重分层置换保持 **`REFUTED`**（`within-ρ=+0.0474, pooled_perm p₂=0.6352`，`stage2_audit.md` 中 `0.629` 源于 10k 次 MC 置换随机种子差异），因同时固定单元与层会消除全部深度差异。严格双侧检验同时披露：`FR` 去基线 `vs Const_k2`（`0.9191 vs 0.8455`，单侧 `p_gt=0.0327`，**双侧 `p₂=0.0655`**）；`FR` 原始（`0.9794 vs 0.9549, p₂=0.00684`）；**`FT` 去基线（`0.9593 vs k2 0.9118, p₂=0.0031`）与 `FT` 原始（`0.9939 vs 0.9833, p₂=0.0022`）**；全部 5 层 **`LAYER` 分层**（`within-ρ=+0.3362, p₂=0.0005`；**`L1/L2/L3 ρ=+0.629/+0.802/+0.616`, 均 `p<2e-6`**）；**`CELL` 分层**（`within-ρ=+0.7665, p₂=0.0001`）；**`100%`（`160/160`）负对照拒绝**；及 Stage 2b 顿悟 `T1_Z17` 上 **`10/10` 检出、`95%`（`19/20`）拒绝**。

### 6.4 支柱 1B — 引擎 B（`P5 REFUTED`，`P5b REFUTED` 真实极限）

![图 5：支柱 1B 自适应探针拯救与高秩 D2 谱压缩墙](figures/fig5_pillar1b_repcore.png)

`b₁ = -4.0` 时自适应 `σ_probe=6.0` 将活跃神经元从 `0.00004` 救至 `0.2513`，$R^2$ 从 `0.030` 升至 `0.845`，冻结迁移 `FR` 从 `0.5387` 升至 `0.7744 (+23.6%)`。Stage 2b（`n_tr=40,000`，修复定理 4 零分布后）彻底治愈 `r̂=0`（`Clean r̂=8–13, R²=0.948`；`Nuis r̂=2–6, R²=0.960`），但 `RepCore-Distill_k2`（`0.6303/0.5907`）虽击败 `Scratch` 与 `SVD(NaiveAvg)_k2`，仍低于 `PurifyCore_k1`（`0.6734/0.6752, p₂=0.00195`）与 `B1_only_k2`（`0.6817/0.6245, p₂≤0.00391`），揭示高秩 8-moat D2 上单次未残差化 MAXVAR 截断的真实谱压缩墙。

### 6.5 支柱 4 — 零重训练组合（`P6 PARTIAL`，0 击杀）

![图 6：支柱 4 机制 I 直和与机制 II 弦 Welch 叠加](figures/fig6_pillar4_composition.png)

**机制 I（`DirectSum_2r`，`ov=0.999`）全项通过：** `M=2` 达 `B3=0.9017 / Cross=0.8472`（单核 `0.4966`）；`M=4` 达 `0.8026 / 0.7196`，击败半锥 `DSr`（`0.7348/0.6768, +6.8%/+4.3%`）、`Rot_Q`（`0.6906`）、`TA`（`0.6300/0.6262`）与 `Scratch`（均 `p₂=0.00195`）。

**机制 II-A 线性匹配滤波（`d=16, r=4`）与第一定律闭合：**

| 配置（`ρ`） | `κ₂(ETF)`（`RO` / `TA_het`） | Welch 下界 / `max_I` | `Sparse(1)` | `PW(2)` 最差：`ETF` vs `Iso-C(c)`（`p₂=0.00195`） | `Dense(M)` 最差：`ETF` vs `Iso-C(c)` | `Dense` 均值：`ETF`/`Iso-C(c)`/`RO`/`TA_het` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M=4 (ρ=1.0)`** | **`1.0000`** (`1.729/2.068`) | `0.0000 / 3.0e-31` | **`1.0000`** | **`1.0000`** vs `0.8366` | **`1.0000`** vs `0.7371`（`p₂=0.00195`） | `1.000/0.758/0.680/0.670` |
| **`M=6 (ρ=1.5)`** | **`1.0000`** (`1.505/1.702`) | `0.4000 / 0.4028` | **`1.0000`** | **`0.8452`** vs `0.8074`（**`+3.79%`**） | **`0.7020`** vs `0.6513`（**`+5.07%, p₂=0.00195`**） | `0.712/0.674/0.630/0.623` |
| **`M=8 (ρ=2.0)`** | **`1.0000`** (`1.369/1.510`) | `0.5714 / 0.5715` | **`1.0000`** | **`0.8242`** vs `0.7950`（**`+2.92%`**） | **`0.6335`** vs `0.6101`（**`+2.34%, p₂=0.00195`**） | `0.645/0.631/0.603/0.599` |
| **`M=12 (ρ=3.0)`** | **`1.0000`** (`1.245/1.341`) | `0.7273 / 0.7274` | **`1.0000`** | **`0.8034`** vs `0.7861`（`+1.74%`） | **`0.5763`** vs `0.5714`（`+0.49%, p₂=0.0371`） | `0.591/0.586/0.573/0.571` |

实测稠密 SNR 与定理 4c 完全吻合（`2.001 vs 2.000`、`0.999 vs 1.000`、`0.500 vs 0.500`）。因 `ρ=2.0` 稠密差 `+2.34%` 距 `+2.50%` 门控仅差 `0.16%`，以及机制 II-B 重训读头稠密 ReLU（`0.566 vs RO 0.569`，`ρ=3.0: 0.538`），记为 `PARTIAL`（0 击杀）；同时复现 `b=-1` 崩溃（`0.802 → 0.539`）。

---

## 7. 强制取证披露、真实局限与适用边界

1. **`RepCore-Proj_k2` 重置缺陷（[`AUDIT_LOG.md`](AUDIT_LOG.md) §4.3）：** Stage 2a/2b 评估中 `repcore_proj(..., layer_k=2)` 将 `Pi_A1` 折入 `linears[2]`（第 3 层），随即被 `_eval_arm(..., k_keep=2)` 重置，造成与 `B1_only_k2` 逐比特相同（`0.6817 == 0.6817`，`0.6245 == 0.6245`，`p₂=1.000`）。**不可**将其引用为独立胜出结果。公开版 `concept_extraction v0.1.0` 已改为冻结后激活缓冲（`ProjectedTrunkMLP`，单元测试 **#20**）。
2. **`run_p34` 宽度披露：** `D=1` 使用 `d_hid=32`，而 `D=2, 3` 使用 `d_hid=64`（`D3_AbsFold` 使用 `d_hid=48`）。
3. **`P4` 裁定透明度：** 字面 `(cell, layer)` 双重分层维持 `REFUTED`（`p₂=0.6352`）；`FR vs Const_k2` 双侧 `p₂=0.0655`（单侧 `0.0327`），`FT` 双侧 `p₂=0.0031 / 0.0022`，与 `LAYER`/`CELL` 分层结果一并呈现。
4. **其他物理边界：** `SpecGram` 在 $\gamma^2\ge M$ 崩溃；`ProjMean` 依赖秩窗与源模型顿悟（`64%` $\mathbb{Z}_{17}$ 失败）；高秩 8-moat D2 上单截断 `RepCore-Distill` 丢失低方差二层特征；自适应 `σ_probe` 不解决非零均值偏移 $\mu\neq 0$；ResMLP 残差跳连将首层特征分散跨块；`D3_AbsFold` 受限于 Leap-4；机制 II-B 有符号瓶颈 `b_i < 0` 破坏信号；目前实证限于小矩阵纯数学基准（`d ≤ 64`）。

## 8. 未来方向

1. **Lean 4 形式化验证：** 参照 [`seinari-ai/mais-lean`](https://github.com/seinari-ai/mais-lean) 与 [`lucky-verma/grokking-diagnostics`](https://github.com/lucky-verma/grokking-diagnostics)，将定理 1a–1b、2a、2e、4a–4b 与 4d 机械化证明。
2. **迭代残差化 `RepCore`：** 以分阶段残差提取（先提第 1 层并正交剔除线性回声，再独立蒸馏第 2 层）突破高秩 8-moat D2 谱压缩墙。
3. **非正交块 ETF 与大规模适配器：** 结合 Eldar 等（2010）块相干最小化拓展至相关概念核，并在无共享锚点的大型 LoRA/适配器集合上检验 `GrassmannCore-ProjMean`。

---

## 参考文献

完整参考文献列表（含全部已核验会议、期刊与 arXiv 链接）见 [`PAPER.md`](PAPER.md) **References** 一节。

---

## 附录 A. 完整自包含数学证明（A.1–A.15）

### A.1 命题 1 证明
将 $\widehat{W}_1^{(m)} = A_m U_0 + E_m$（$E_m U_0^\top=0$, $\|A_m\|_F^2=\eta_s$, $\|E_m\|_F^2=\eta_n$）代入 $\bar{W}_{\text{naive}} = \frac{1}{M}\sum_m \widehat{W}_1^{(m)}$，独立零均值假设给出 $\mathbb{E}\|\bar{W}_{\text{naive}}\Pi_{\mathcal{S}_0}\|_F^2 = \eta_s/M$ 与 $\mathbb{E}\|\bar{W}_{\text{naive}}\Pi_{\mathcal{S}_0}^\perp\|_F^2 = \eta_n/M$，故总 Frobenius SNR 恒为 $\eta_s/\eta_n$。对 `SVD(NaiveAvg)`，不相交 $r_{\text{nuis}}$ 维噪声使期望奇异值平方在 $\mathcal{S}_0$ 为 $\frac{\eta_s}{Mr}$、在各 $\mathcal{N}_m$ 为 $\frac{\eta_n}{M^2 r_{\text{nuis}}}$，弱干扰下谱 SNR 确按 $O(M)$ 增长；但（a）$\bar{A}^\top\bar{A}$ 含交叉项致有限 $d$ 下存 $O(r/d)$ Wishart 波动；（b）若 $\|E_m\|_{\text{op}}=\gamma\|A_m\|_{\text{op}}$，则 $\gamma>\sqrt{M}$ 时干扰平方 $\frac{\gamma^2}{M^2}\|A_m\|_{\text{op}}^2$ 压过信号 $\frac{1}{M}\|A_m\|_{\text{op}}^2$。`SpecGram` 除以 $\|W_m\|_{\text{op}}^2\approx\gamma^2\|A_m\|_{\text{op}}^2$ 后信号缩至 $\gamma^{-2}$，在 $\gamma^2\ge M$ 时被单个 $\mathcal{N}_m$ 的 $M^{-1}$ 项压垮；而 $P_m$ 与 $\gamma$ 无关。`AlignCore` 在非置换 $R\in O(r)$ 下满足 $\max_{P\in S_d}\langle PA_1R, A_1\rangle_F < \|A_1\|_F^2$，且保留 $\eta_n/M$ 噪声。$\square$

### A.2 定理 1a 证明
对 $Q_m\in O(d), \gamma_m>0$，令 $\widetilde{W}_m=\gamma_m Q_m\widehat{W}_1^{(m)}$，则 $\widetilde{W}_m^\top\widetilde{W}_m = \gamma_m^2 \widehat{W}_1^{(m)\top}\widehat{W}_1^{(m)}$，除以 $\|\widetilde{W}_m\|_{\text{op}}^2$ 消去 $\gamma_m^2$，故 $G_m^{\text{spec}}$ 与右奇异空间 $P_m$ 严格不变。右乘 $R_m\in O(r)$ 不改 $\operatorname{row}(U_0)$，故 $P_m$ 严格不变（$A_m^\top A_m\propto I_r$ 时 $G_m^{\text{spec}}$ 亦不变）。由 $\|P_m v\|_2^2 = 1-\sin^2\theta(v,\mathcal{S}_m)$ 平均得 $v^\top\bar{P}v = 1 \iff v\in\bigcap_m\mathcal{S}_m$。$M=2$ 时在 Björck–Golub 主角基下每个二维主平面矩阵 $\begin{pmatrix}1+\cos^2\theta_j & \cos\theta_j\sin\theta_j\\ \cos\theta_j\sin\theta_j & \sin^2\theta_j\end{pmatrix}$ 迹为 $2$、行列式 $\sin^2\theta_j$，除以 $2$ 得特征值 $\cos^2(\theta_j/2), \sin^2(\theta_j/2)$。$\square$

### A.3 定理 1b 证明
对迹为 $\alpha$ 的 Bernoulli($\alpha$) 投影，柯西变换 $G_1(z)=\frac{1-\alpha}{z}+\frac{\alpha}{z-1}=w$ 解得 $z_1(w)=\frac{1+w+\sqrt{1+2\beta w+w^2}}{2w}$（$\beta=2\alpha-1$），其 Voiculescu $R$-变换为 $R_1(w)=z_1(w)-1/w$。由自由性，$X=\sum_{m=1}^M P_m$ 满足 $z_X(w)=\frac{M}{2}+\frac{2-M}{2w}+\frac{M}{2w}\sqrt{1+2\beta w+w^2}$。令 $z_X'(w)=0$ 得 $(M-2)=M\frac{1+\beta w}{\sqrt{1+2\beta w+w^2}}$。$M=2$ 时 $w=-1/\beta \implies x_\pm = 1\pm 2\sqrt{\alpha(1-\alpha)}$；$M\ge 3$ 时平方并令 $u=1/w$ 得 $u+\beta=\pm\frac{M-2}{\sqrt{M-1}}\sqrt{\alpha(1-\alpha)}$，代回除以 $M$ 即得 $\lambda_\pm^{\text{free}}(M,\alpha)=\frac{1+(M-2)\alpha\pm 2\sqrt{(M-1)\alpha(1-\alpha)}}{M}$。相减得 $1-\lambda_+^{\text{free}} = \frac{(\sqrt{(M-1)(1-\alpha)}-\sqrt{\alpha})^2}{M}>0 \iff \alpha < 1-1/M$。$\square$

### A.4 定理 1c 证明
由 Weyl 不等式，$\|\widehat{\bar{P}}-\bar{P}\|_{\text{op}}\le\epsilon$ 给出 $\lambda_r(\widehat{\bar{P}})\ge 1-\epsilon$ 与 $\lambda_{r+1}(\widehat{\bar{P}})\le 1-\Delta_{\text{emp}}+\epsilon$，故 $\epsilon<\frac{1}{2}\Delta_{\text{emp}}$ 时 $\hat{r}=r$。Davis–Kahan $\sin\Theta$ 定理给出 $\|\sin\Theta(\widehat{\mathcal{S}}_0,\mathcal{S}_0)\|_{\text{op}}\le\epsilon/(\Delta_{\text{emp}}-2\epsilon)$。因 $P_m$ 与 $\gamma$ 无关，故 $\|\widehat{W}_1^{(1)}\Pi_{\widehat{\mathcal{S}}_0}\Pi_{\mathcal{S}_0}^\perp\|_F^2 \le \epsilon^2/(\Delta_{\text{emp}}-2\epsilon)^2$。$\square$

### A.5 定理 2a 证明
若某 $\mathcal{S}_m\not\supseteq\mathcal{S}_0$ 则交集严格小于 $\mathcal{S}_0$。在条件（0）下 $\bigcap_m\mathcal{S}_m = \mathcal{S}_0\oplus\bigcap_m\mathcal{N}_m$，当且仅当 $\bigcap_m\mathcal{N}_m=\{0\}$ 时等于 $\mathcal{S}_0$。在 $D=d_{\text{in}}-r$ 维空间 $\mathcal{S}_0^\perp$ 中各 $\mathcal{N}_m$ 余维为 $D-r_{\text{nuis}}$，一般位置下交集余维为 $\min(D, M(D-r_{\text{nuis}}))$，等于 $D$ 当且仅当 $M\ge\lceil (1-\alpha)^{-1}\rceil$。严格正谱隙由定理 1b 给出 $M>(1-\alpha)^{-1}$。$\square$

### A.6 定理 2b 证明
对合反射 $R_{\text{swap}}\in O(d_{\text{in}})$ 互换 $\mathcal{S}_0$ 与 $\mathcal{S}_{\text{conf}}$。联合分布在该映射下的交换性使总变差距离 $\operatorname{TV}=0$，由 Le Cam 下界任何 $O(d_{\text{in}})$ 等变检验错误率 $\ge\frac{1}{2}(1-\operatorname{TV})=\frac{1}{2}$。一般情形下所有 $\mathcal{S}_m$ 均包含 $\mathcal{S}_0\oplus\mathcal{S}_{\text{conf}}$，故需至少一个不含 $\mathcal{S}_{\text{conf}}$ 的附加任务。$\square$

### A.7 定理 2c 证明
奇素数 $p$ 的零均值空间正交分解为 $F=(p-1)/2$ 个二维实不可约表示，Helmert-Simplex 嵌入 $E^\top E=pI_{p-1}$ 保持跨频正交（每频对双输入张成 4 维 $V_k$）。故 $\bigcap_m\mathcal{S}_m = \bigoplus_{k\in\bigcap S_m} V_k$。当 $S_A\cap S_B=\emptyset$ 时，离散傅里叶正交性直接给出 $\langle E_A E_A^\top, E_B E_B^\top\rangle_F = 0$。组合计数即得随机 $s$ 频子集重叠概率 $1-\binom{F-s}{s}/\binom{F}{s}$。$\square$

### A.8 定理 2d 证明
任意 $R\in O(r)$ 满足 $(RU_0)^\top(RU_0)=U_0^\top U_0=\Pi_{\mathcal{S}_0}$，故子空间算子仅在 $O(r)$ 模意义下辨识。ReLU 神经元二阶分布导数为超平面上的 Dirac 脊 $\delta(\hat{w}_i^\top x+\hat{b}_i)$，跨任务对非退化共享折痕超平面集合求交即可唯一恢复无序单位法向 $\{\pm u_j\}$（非对称偏置确定符号），将 $O(r)$ 缩减至 $S_r$。$\square$

### A.9 定理 2e 证明
（1）由 von Neumann 迹不等式，无约束 Procrustes 等于核范数 $\|E_A^\top L E_B\|_*$；当 $\Sigma_A=\Sigma_B=r_E^{-1/2}I_{r_E}$ 且 $L\operatorname{im}(U_B)=\operatorname{im}(U_A)$ 时，$U_A^\top L U_B\in O(r_E)$ 全部奇异值为 $1$，核范数恒为 $1.000$。（2）$E\mapsto EQ_{\text{res}}^\top$ 下 $EE^\top$ 与 $EM_{QK/VO}E^\top$ 严格不变。对零对角线且非对角和为零的 $A, B$，均匀置换满足 $\mathbb{E}_\Pi\langle A, \Pi B\Pi^\top\rangle_F = \left(\frac{1}{V(V-1)}\sum_{k\neq\ell} B_{k\ell}\right)\sum_{i\neq j} A_{ij} = 0$；显式扣除 $\bar{g}_{\text{off}}=-\operatorname{Tr}(\widetilde{G})/(V(V-1))$ 可消除朴素清零残留的 $O(1/V)$ 正偏。连续对称 $\widetilde{G}^{\text{tr}}\in\mathcal{V}_0$ 由 Schur 引理（`small_matrix_rmt` 定理 3e）得精确零均值与方差 $\frac{2}{(d_{\text{in}}-1)(d_{\text{in}}+2)}$。$\square$

### A.10 定理 3a 证明
单隐层 ReLU 网络 $f(s)=\sum_i a_i\operatorname{ReLU}(w_i^\top s+b_i)+c$ 的分布拉普拉斯 $\Delta f=\sum_i a_i\|w_i\|_2\mathcal{H}^1|_{L_i}$ 支撑在整条无界直线 $L_i$ 上。所有非坐标轴直线均以无界射线穿过开放外域 $\{|s_1|+|s_2|>c_1\}\setminus(\{s_1=0\}\cup\{s_2=0\})$，迫使对应系数 $a_i=0$；余下轴对齐神经元仅能生成可分离函数 $g_1(s_1)+g_2(s_2)$，在菱形边界上 $\Delta=0$，与 $\Delta\phi_{\text{moat}}=2\sqrt{2}\mathcal{H}^1|_{\{|s_1|+|s_2|=c_1\}}>0$ 矛盾。而双隐层用 4 个首层神经元求 $r=|s_1|+|s_2|$、2 个次层神经元求 $(r-c_1)_++(c_1-r)_+-\mu_2$ 即可精确表示。$\square$

### A.11 定理 3b 证明
（1）共享低维 $s=U_0 x\in\mathbb{R}^r$ 的两函数在 $\le 2$ 阶 Hermite 空间重合度为 $\Theta(\min(1, d/p_r))\gg O(d/d_{\text{in}}^2)$。（2）无约束 $Q_b\in O(d_{\ell-1})$ 将 $\|W_\ell^{(2)} Q_b V_{\text{eff}}\|_F^2$ 稀释为 $\frac{r_{\text{eff}}}{d_{\ell-1}}\|W_\ell^{(2)}\|_F^2$ 从而压低零分布；而 $Q_{\text{full}}^{(b)}=V_{\text{eff}}Q_bV_{\text{eff}}^\top+\Pi_{\text{eff}}^\perp$ 严格保持 $\|W_\ell^{(2)}Q_{\text{full}}^{(b)}V_{\text{eff}}\|_F^2=\|W_\ell^{(2)}V_{\text{eff}}\|_F^2$ 与正交补范数不变，无需白化尾噪声。$(I-B_{<\ell}B_{<\ell}^\top)$ 投影彻底清除前层线性回声。$\square$

### A.12 定理 4a 证明
不相交块 $\mathcal{I}_a$ 上 $(W_{\text{comp}}^{\text{DirectSum}}x)_{\mathcal{I}_a}=[Q_as_a;-Q_as_a]/\sqrt{2}$ 仅依赖 $s_a$，由 $\operatorname{ReLU}(t)-\operatorname{ReLU}(-t)=t$ 得 $\sqrt{2}Q_a^\top(h_{\mathcal{I}_a^+}-h_{\mathcal{I}_a^-})=s_a$。一般 $Q_{\text{mix}}\in O(d)$ 下 $\operatorname{ReLU}(u_{a,i}+u_{b,i})-\operatorname{ReLU}(u_{a,i})-\operatorname{ReLU}(u_{b,i})=-\min(|u_{a,i}|,|u_{b,i}|)\mathbf{1}[u_{a,i}u_{b,i}<0]$ 在异号区域产生严格正干扰方差。$\square$

### A.13 定理 4b 证明
记 $S=\sum_{a=1}^M P_a$（$P_a=Q_aQ_a^\top$，$\operatorname{Tr}(S)=Mr$）。由特征值 Cauchy–Schwarz 不等式，$\operatorname{Tr}(S^2)\ge \frac{1}{d}(\operatorname{Tr}S)^2=\frac{M^2r^2}{d}$（当且仅当 $S=\rho I_d$ 取等）。又 $\operatorname{Tr}(S^2)=Mr+\sum_{a\neq b}\|Q_a^\top Q_b\|_F^2$，联立除以 $M(M-1)$ 即得 $\max_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge \frac{1}{M(M-1)}\sum_{a\neq b}\|Q_a^\top Q_b\|_F^2 \ge \frac{r(\rho-1)}{M-1} = \frac{r(Mr-d)}{d(M-1)}$。$\square$

### A.14 定理 4c 证明
线性解码 $\hat{s}_a = \sqrt{\rho}Q_a^\top(W_{\text{comp}}x) = s_a + \sum_{b\in A(x)\setminus\{a\}}(Q_a^\top Q_b)s_b$。独立 $s_c\sim\mathcal{N}(0,I_r)$ 下信号功率为 $r$、干扰功率为 $\sum_{b\neq a}\|Q_a^\top Q_b\|_F^2$。等弦 TFF 下得 $\operatorname{SNR}_{\text{lin}}^{\text{ETF}}=\frac{M-1}{(k_{\text{act}}-1)(\rho-1)}$；独立 Haar 框架满足 $\mathbb{E}[Q_bQ_b^\top]=\frac{r}{d}I_d$，干扰均值 $r^2/d$，得 $\operatorname{SNR}_{\text{lin}}^{\text{Haar}}=\frac{d}{(k_{\text{act}}-1)r}$，比值恒为 $\frac{1-1/M}{1-1/\rho}>1$。$\square$

### A.15 定理 4d 证明
由 $U_a U_b^\top = \delta_{ab} I_r$ 及紧融合框架条件 $\sum_{a=1}^M Q_a Q_a^\top = \rho I_d$，直接展开得 $W_{\text{comp}}^{\text{ETF}}(W_{\text{comp}}^{\text{ETF}})^\top = \frac{1}{\rho}\sum_{a,b} Q_a (U_a U_b^\top) Q_b^\top = \frac{1}{\rho}\sum_a Q_a Q_a^\top = I_d$。故全部 $d$ 个非零特征值均等于 $1$，从而 $\operatorname{PR}=d$ 且 $\kappa_2(W_{\text{comp}}^{\text{ETF}}) = d/\operatorname{PR} = 1.000000$。$\square$
