# 小矩阵权重物理学：规范不变的无数据诊断、LoRA 规范商、训练动力学与静态–动态分层定律

> **配套文档：** [英文完整论文 (`PAPER.md`)](PAPER.md) · [英文仓库主页 (`README.md`)](README.md) · [中文仓库主页 (`README_ZH.md`)](README_ZH.md) · [透明预注册审计与证伪总账 (`AUDIT_LOG.md`)](AUDIT_LOG.md) · [开源 PyTorch 库 (`small_matrix_rmt` v0.2.0)](src/small_matrix_rmt/__init__.py)

---

## 摘要

经典的无数据权重谱诊断方法——最具代表性的是重尾自正则化理论（**HTSR**；Martin & Mahoney, 2021）及其统计力学扩展 **SETOL**（Martin & Hinrichs, 2025）——通过单个权重矩阵的经验谱分布幂律尾指数 $\rho(\lambda) \sim \lambda^{-\alpha}$ 评估神经网络质量。在**小矩阵区（Small-Matrix Regime）**（$d = \min(m, n) \in \{8, 16, 32, 64\}$）中，单层谱诊断不仅面临有限维 $N$ 估计器的统计崩溃，更遭遇两类深层物理障碍：（1）将 $K > d$ 个叠加（Superposition）特征压缩进 $d \times d$ 权重会主动**拉平**单层奇异值谱，使其趋近甚至低于白噪声 Wishart 主体；（2）单层谱在代数构造上对跨层置换/旋转破坏天然不变，却会被任意等价的函数重缩放规范变换（Gauge Symmetry）任意破坏。

本文提出一套完全领域中立（100% Domain-Neutral）的**小矩阵权重物理学六大定律**统一理论与实证框架，配套 MIT 开源 PyTorch 库 `small_matrix_rmt`（**v0.2.0**，`tests/test_suite.py` 共 36 项单元测试，支持 CUDA/CPU 与默认 `weights_only=True` 的安全 CLI），并在阶段二（`P1–P6d`，10 项）、阶段三（`C1–C4, X1–X4, P7`，9 项）及 **`v0.2.0`（`V1–V10`，10 项）**共计 **29 项预注册判据**（每单元 $N = 5\text{--}15$ 随机种子，RTX 4080，`V1–V10` 总计 `4183.0s`；合并严格预注册总账为 **`5 CORROBORATED`、`1 OUTCOME A`、`11 PARTIAL`、`12 REFUTED`** [`v0.1.1`: `2/1/7/9`；`v0.2.0`: `3/0/4/3`]，全文原始记录见 [AUDIT_LOG.md](AUDIT_LOG.md)）上完成严格检验。研究横跨 **8 类现代架构家族**——无偏置/带偏置 ReLU MLP、平滑非齐次 GELU/SiLU MLP、4–5 层深层 MLP、Pre-RMSNorm 残差 MLP、2 层多头 Transformer、微型视觉 Transformer（Micro-ViT；Dosovitskiy et al., 2021）、因果字符级 GPT（Char-GPT）以及 **LoRA 低秩适配器**（Hu et al., 2022）——覆盖合成算法基准以及真实 **Fashion-MNIST**（Xiao et al., 2017）、**CIFAR-10**（Krizhevsky, 2009）与 **Tiny-Shakespeare** 字符语言建模，宽度跨度由 $d = 8$ 延伸至 $d = 1024$。本研究所有 AUROC 均采用**严格预先声明的定向符号**（零事后翻转符号）与每项检验单一预声明主指标（次级伴随指标施加 Holm–Bonferroni 校正）。九项核心贡献与诚实界定的边界如下：

1. **叠加–HTSR 谱平坦化悖论与辛普森悖论消解（定律 1 / 定理 1a–1b）：** 严格证明了等角紧框架（ETF）谱离散度衰减恒等式 $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$（消失当且仅当 $\operatorname{CV}^2(a) = o(K/d)$）与自由压缩 Wachter 定律 $\kappa_2(\tau) = 2 - \tau < 2 = \kappa_2^{\text{MP}}$（对渐近自由紧框架及 $\tau = d/K \in (0, 1)$ 成立，低偏间隙随 $K/d \to 1^+$ 单调增大、随 $K/d \to \infty$ 回落至 $2$）。固定负载 $K=3d$ 下降低特征密度 $p_{\text{active}}: 0.32 \to 0.02$ 单调平坦化 $\kappa_2(W_2)$（$d=32$：`3.66 → 1.90`，$\rho = +0.970, p = 3.3\times 10^{-31}$）且路由 $R^2$ 上升；而早停宽模型与固定 $K=96$ 训练轨迹暴露清晰边界（`C1` `REFUTED`）。在 Transformer 上，小头在 $\mathbb{Z}_{17}$ 上具有更高的归一化 $\operatorname{PR}/d_h$（`1.48× / 1.75×`, $p=1.95\times 10^{-3}$），但在连续序列上为零效应（`1.005× / 1.060×`）且*绝对* $\operatorname{PR}$ 更小（`1.78` vs `2.40`）。
2. **1-bit 决策边界折叠分岔与暗知识带宽（定律 2 / 命题 2a–2b）：** 相同架构的 1-bit 标量输出网络在秩-1 线性坍缩（$\deg_\pm = 1$）与全维非线性折叠（$\deg_\pm \ge 2$）间发生剧烈相变，$r_{\text{bend}}$ 跨 ReLU、带偏置 ReLU、GELU 与 SiLU 跃升 **$11.4\times\text{--}22.0\times$**（`P2`、`X1` `CORROBORATED`，$p \le 1.8\times 10^{-4}$）。与数据处理不等式（DPI）一致，面对 16 配置公平调参的从零训练基线，同数据 1-bit 教师蒸馏仅增 `+0.3–1.1%`（`P3` `REFUTED`），连续暗知识教师增 `+1.7–3.9%`。
3. **跨五大现代架构的函数对称规范商（定律 3 / 定理 3a–3f）：** 在附录 A 中严格证明并验证规范商与不变量，涵盖 ReLU/带偏置 ReLU（$\mathcal{G}_{\text{full}}$ 接地拉普拉斯平衡 $\mathcal{B}$ 含零行活跃偏置折叠）、平滑 GELU/SiLU/Tanh（$\mathcal{G}_{\text{perm}}$）、Pre-RMSNorm/Pre-LN 残差 MLP（Zhang & Sennrich, 2019；全局 $O(d)$ / $\operatorname{Stab}_{O(d)}(\mathbf{1}) \cong O(d-1)$ 对称 + 增益吸收 + 一步闭式块内平衡，纯块内 $D_\ell \le 2.13\times 10^{-14}$）、多头 Transformer（$\mathcal{G}_{\text{res}} \ltimes \prod_\ell[(S_H \ltimes (GL(d_h)\times GL(d_h))^H)\times \mathcal{G}_{\text{FFN},\ell}]$ 双线性电路 $M_{QK}^{(h)}, M_{VO}^{(h)}$；纯 FFN 内 $D_\ell$ `S_trf <= 3.44e-15`、`Z_rot <= 2.13e-14`、`m4_E_bend <= 5.14e-12`）、**LoRA 低秩适配器**（**定理 3f**：$O((m+n)r^2 + r^3)$ 紧凑 QR-SVD 精确商去 $GL(r)$、按构造浮点检验 `<= 9.41e-14`、有限维 $(m, n, r)$ 精确 Wishart 乘积**均值比**零分布 $\kappa_2^{\text{LoRA-null}}$、舒尔引理基座对齐 $Z_{\text{base}}$ 与免匹配多任务概念重合度 $C_{\text{LoRA}}$ / $C_{\text{LoRA}}^{\text{sub}}$），以及有限维舒尔引理 Haar-$O(d)$ 跨电路组合零分布 $Z_{\text{comp}}(B, A)$。
4. **零分布校准连续结构评分 $S_{\text{struct}}$、函数粗糙度 $\mathcal{D}_{\text{WH}}$ 与残差/Transformer 边界（定律 4 / 命题 4 与定理 4b）：** 在纯前馈 MLP 上，5 支柱连乘评分 $S_{\text{struct}} \in [0, 1]$（零评估池拟合、缺失支柱闭环返回 `None`）在留出 P5a 池取得 **`AUROC = 0.9985`（$d=16$）与 `1.0000`（$d=32$，`F1=0.985`，`0/10` 漏检）**（对比单层 HTSR 最高 `0.701`），捕获全部 10/10 深层内部断层 $\Pi_\ell$（`1.000`），并在 $\rho_1 \in \{0.25, 0.45\}$ 下分离记忆器（`0.996–1.000`）。在 **`v0.2.0`（定理 4b 与 `V4` `REFUTED`）** 中，我们将 **Wiener–Hermite Dirichlet 粗糙度** $\mathcal{D}_{\text{WH}} = \mathbb{E}_\gamma[\|\nabla_z f\|_F^2]/\operatorname{Tr}(\operatorname{Cov}_\gamma(f)) \ge 1$（总体界）统一诠释为**函数非线性 / 决策边界粗糙度**：在严格匹配优化配方下，$\mathcal{D}_{\text{WH}}$ 与 $\sum_\ell \rho_{\text{res}}(\ell)$ **彻底修复 `v0.1.1` 在 ResMLP 与 `T2_ContSeq` 上的记忆器符号反转（`0.000 → 1.000`，预声明 `Gen < Mem`）**，而在存在 `17.5×` 权重衰减差的 `T1_Z17` 上反转（`0.130`）；**逐头最薄弱环节**主指标 `attn_qk_E_min` / `attn_vo_E_min` 将 `T1_Z17` 单头检测由 `0.500/0.645` 升至 **`0.870/0.970`**（配对 $p = 0.00195$；伴随 `sharp 0.950`, `s4/out 1.000`），将 `T2_ContSeq` `HeadVO` 升至 **`0.925`**（`HeadQK = 0.820 < 0.85`）；而 **$O(d_{\text{model}})$ 不变 `S_struct_res/trf`** 严格充当**全局非随机性评分**（`vs Rand = 1.000`），在单层 Transformer 手术汇总池（`T1 0.605, T2 0.6275`）与 `ResMLP` 5 群体（`0.8125 < 0.85`）上诚实失利，并显式区分纯 $D_\ell$ 与有限 `n_rot` MC 隐层 $P_\ell$ 抖动（护栏 G10）。
5. **真实视觉、真实文本与真实 LoRA 验证（`V1` `PARTIAL`、`V2` `REFUTED`、`V3` `CORROBORATED`）：** 跨 **6/6 真实视觉单元**（Fashion-MNIST 与 CIFAR-10 × MLP/ResMLP/ViT）在严格匹配 `(steps, lr, wd, bs)` 下，单一主指标 `D_WH (Gen < Mem)` 以精确有符号 **`AUROC = 1.000`** 分离随机标签记忆器，并在完整 60k Fashion-MNIST 上追踪 **0/20/40% 部分标签噪声**（`D_WH 2.51 → 4.02 → 4.05`, `0v40 AUC = 1.000`, $\rho = +0.718, p = 0.0026$）；**100% 类不交** Fashion-MNIST 迁移（`{0,1,2,4} → {3:连衣裙, 6:衬衫}`）上预注册主臂 `PurifyCore_k2` 超越同范数从零训练 **`+3.35%`**（$p = 0.0137$, Bonferroni-3 $p = 0.0410$；洗牌对照 `+0.24%`），同时坦诚暴露 CIFAR-10 手术回落（`0.680–0.703`）与 `S_struct_res/trf` 记忆器失效（`0.94–0.997`）。在真实 Tiny-Shakespeare 2 层因果 `SmallCharGPT`（`val_ppl = 6.75`, `mem_val_ce = 21.37`）上，主指标 `D_WH = 1.000`、`HeadVO_E = 0.880`、`FFN_Pi = 0.940`、`FFN_Q zr_min = 0.960` 通过，但 **`S_struct_trf` 在记忆器反转（`0.120`）且在固定 `d=32` 质量阶梯失利（`ρ = -0.168, holm=1.0`，对比 `attn_head_sharp_mean ρ = -0.762, holm=0.040`）**，因果 `HeadQK_E = 0.665 < 0.75`（`p_pair = 0.0156`）触发 `V2` 否决门槛。在同预算真实视觉与文本 **LoRA 适配器（$r \in \{8, 16, 32\}$，`V3` `CORROBORATED`）** 上，收敛记忆器（视觉 `1.000`、文本 `0.971–0.985`）经 `eta_F = 1.000`（6/6）清晰分离，**同秩频谱替身**（`etaDiff <= 3.9e-9`，Haar 随机奇异向量）经 **`|Z_base| = 1.000`（6/6）** 分离，同任务切分与真实视觉/文本正交任务（`o_ppl = 19.7–25.1`）及记忆器经 **`C_LoRA_subspace = 1.000`（6/6）** 分离（区分 `C_LoRA_global`，最大差 `0.191`，并坦诚记录 65 类文本 `dk2 = 0.000` 反转）。
6. **100% 因果顿悟预警与去趋势训练动力学电影（`V5` `PARTIAL`、`V6` `CORROBORATED`）：** 在 **100% 因果在线平台期检测器**（`test_acc` 自提前量严格为 `0.0`）下，`z_core_l2` 在 $\mathbb{Z}_{17}$ 因果领先 `test_acc` **`+1,536.5` 步（`10/10, p = 0.00195`）**、在 $\mathbb{Z}_{23}$ 领先 **`+1,907.5` 步（`9/10, p = 0.00391`）**（击败 `param_l2` `-10,620 / -3,618`，并在 $\mathbb{Z}_{23}$ 击败 `m1_kappa2` $p = 0.0078$），而单层对照 **`m1_kappa2` 亦因果领先（`+1,745 / +1,356`）**并在 $\mathbb{Z}_{17}$ 与 `z_core_l2` 持平（$p = 0.438$；`m4_E_bend` 滞后 `-1,447 / -2,894`，`D_WH` 上升 `+0.47 / +0.54`）。在真实 Fashion-MNIST ResMLP（电影 #2，匹配配方，加密早期步）上，`D_WH` 于**第 `40` 步**即达 `AUROC >= 0.90`（终值 `1.000`，该步 `gen_te = 0.839`, `mem_tr = 0.438`, `30×` 样本比）；在 Tiny-Shakespeare Char-GPT（电影 #3，`PPL 76.4 → 6.76`，**严格定向 + 一阶差分去趋势 `rho_diff` 门控，禁用 `abs(rho)`**）上，**`attn_qk_E_min`（$\rho = -1.000, \rho_{\text{diff}} = -0.887, p < 10^{-3}$）** 与 **`z_core_l2`（$\rho = -0.986, \rho_{\text{diff}} = -0.517, p = 0.004$）** 通过，而 `step`、`param_l2` 与 `htsr_alpha_hill` 在去趋势后归零（$p_{\text{diff}} \ge 0.57$）。
7. **宽度相图（$d = 8\text{--}256$）与多输出 $O(M d^2)$ 扩展至 $d = 1024$（`V7` `REFUTED`、`V8` `PARTIAL`）：** 跨 $d \in \{8..256\}$ 扫描受控叠加（$K \in \{16, 32, 64\}$）证实 V 形 `d = K` 比值低谷（`0.713 / 0.679 / 0.644`）被形状匹配的 `elem_shuf`（`0.718 / 0.682 / 0.645`）与 `row_shuf`（`0.710 / 0.685 / 0.646`）对照完全复现——确立其主导机制为**方阵纵横比 Marchenko–Pastur 分母曲率**而非纯叠加拐点（`d_c = [8,8,8]`）；在 Fashion-MNIST 上，**`HTSR alpha_Hill Pi_1` 跨全部宽度恒等于 `0.5000`**，近线性 `F_NL < 0.4044` 导致 `S_struct` 反转（`0.292 → 0.000`），而 Char-GPT `S_struct_trf` 升至 `0.386 → 0.990 → 0.934`（`min_D_WH = 1.410 >= 1.0`）。算法上，**毕达哥拉斯 Hutch++** $\kappa_2$ 估计器（Hutchinson, 1990；Meyer et al., 2021；直至 `d = 512` 误差 `<= 2.31%`）与**分批 Stiefel VJP** $\mathcal{M}_4$ 引擎在 RTX 4080 上对多输出 **`d_out = 64, K = 16`（`output_exact = False`）于 `d = 512` 耗时 `31.7 ms (50.9 MB)`、`d = 1024` 耗时 `66.6 ms (116.1 MB)`**（标量 `d_out = 1`：`16.7 / 30.8 ms`；计算受限 CPU 斜率 `1.15–1.21`；全部 6 组 `D_WH` 自助法 95% 置信区间下界 `>= 1.0`），多输出 `D_WH` 误差 `1.22%–2.66%`、`F_NL` 最大平均误差 `8.82%`（`d = 128`，超 `5%` 门槛 $\to$ `PARTIAL`）。
8. **概念抽取、分层重置动力学与层级 $k^* \ge 2$ `Probe-CKA`（定律 5–6 / `P7` 与 `V9` `PARTIAL`）：** 多约束联合提纯（`PurifyCore`，标签级联合贝叶斯 $\le 0.55$）在合成任务取得 **`+7.5%` 至 `+20.8%`**（100% 类不交真实 Fashion-MNIST `+3.35%`）迁移增益及 $\mathbb{Z}_{17}$ `≥ 12×–60×` 截尾加速。在单层任务（`P7`）上，4/7 单元（全部 4 个深层 MLP）具 LOSO 显著内部最优（`+3.45%..+9.77%`, $p \le 5.9\times 10^{-3}$），旧版权重空间 `Z_core` 仅输出 `k ∈ {0, 1}`（`97.1%` 对照拒绝，层内 $\rho = +0.165, p = 0.0079$）。在 **`v0.2.0`（`V9`）** 的 `v0.1.1` 后设计 **2 层层级概念任务**（$u_j = |s_{2j}| - |s_{2j+1}|$，500k-MC `joint_bayes = 0.5333 ± 0.0007`）上，**冻结核心（`FR`）**迁移呈现出真实的内部峰值（`k_emp_FR = 2 / 3`），无数据 **`Probe-CKA`** 预测中位 `k* = 2.0`、以 `100%` 拒绝正交与 `80–100%` 拒绝记忆器（`perm p = 1e-4`），在 `Hier_5L` 上以 **`+10.64%`（$p = 3.91\times 10^{-3}$）** 击败常数 `k = 1`（`Hier_4L` `+6.76%, p = 0.084`）——**而在微调协议（`FT`）下，精度单调上升至 `Keep All`（`k_emp_FT = 3 / 4`，`Probe-CKA` 落后 `Keep All` `-2.06% / -2.01%`）**！同时，零过拟合**双线性拉回 Gram** 将 `T2_ContSeq` `k >= 1` 提至 **`100%`**（`Z1 = 4.83`, `100%/100%` 拒绝），词元探针 CKA 将 `T1_Z17` `Z1` 提至 `2.68`（`50%` `k >= 1`, `100%/90%` 拒绝）。
9. **历史遗留与安全闭环（`V10` `CORROBORATED`）：** 全张量 `match_all_parameter_norms` 将全部 5 类架构的所有可学习张量（`Linear`, `Embedding`, `Conv2d`, `cls_token`, `pos_embed`, 外部 `wi_p`）范数匹配至 `<= 5.19e-9`，并验证纯 CPU 回退与 **5 项安全 `weights_only=True` CLI 检验**（`diagnose`, `compare`, `benchmark --d-out 64`, `resmlp --n-rot 0` 闭环失效, `chargpt --fast`）。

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
- **神经网络对称商、RMSNorm 与 LoRA：** 接地拉普拉斯平衡（定理 3a）将路径范数最小化（Neyshabur et al., 2015, 2017）与**等范数化**（Stock et al., 2019）统一并补齐规范偏置缩放（$\widehat{b}_\ell$）与零行活跃偏置折叠；Pre-RMSNorm（Zhang & Sennrich, 2019）/ Pre-LN 正交残差流规范（定理 3c）直接对应 **SliceGPT**（Ashkboos et al., 2024）所形式化的计算不变性。`v0.2.0` 的定理 3f 将精确规范商拓展至 **LoRA 低秩适配器**（Hu et al., 2022）模 $GL(r)$，并在真实 **Fashion-MNIST**（Xiao et al., 2017）、**CIFAR-10**（Krizhevsky, 2009）、**Micro-ViT**（Dosovitskiy et al., 2021）与 **Tiny-Shakespeare** 字符 Transformer 上实测验证。
- **置换对齐、无数据 Probe-CKA 与表征相似性：** 与在真实数据集上比较激活值的 **CKA**（Kornblith et al., 2019）和 **SVCCA**（Raghu et al., 2017）不同，我们在纯权重空间通过两步自由输出主干对齐与迭代联合残差流 Procrustes 拓展了 **Git Re-Basin** 权重匹配（Ainsworth et al., 2023；Entezari et al., 2022），并在 `v0.2.0` 中引入基于各向同性高斯/均匀词元探针的**无数据规范网络 `Probe-CKA`**，无需任何外部数据即可检出真层级 $k^* \ge 2$ 概念分层。
- **层级可迁移性与后层重置：** 浅层学习通用可迁移特征、深层对源任务过特化的经典现象最早由 **Yosinski et al. (2014)** 在视觉领域确立，后层重初始化亦已在迁移微调（**RIFLE**, Li et al., 2020）与泛化（**Fortuitous Forgetting**, Zhou et al., 2022）中得到研究。我们的定律 6 **绝不宣称**发明了浅层通用/深层特化现象，而是：（i）在精确零标签相关算法概念（`Joint-Bayes <= 0.55`、全张量同范数匹配、配对正交对照 $B_3^\perp$）上跨 5 类小矩阵架构与真实 Fashion-MNIST 超类隔离出*静态全层执行锁定*与*动态内部迁移*的鲜明反差；（ii）在显式常数 $k=1$ 与层索引基线对比下严格检验纯**无数据**可迁移性与层级深度门控（$Z_{\text{core}}$、双线性拉回、`Probe-CKA`）。
- **瓶颈复杂度、顿悟进度度量与可扩展随机 RMT：** 为规避朴素分箱互信息估计的缺陷（Saxe et al., 2019），我们以 Stein–Wiener–Hermite 雅可比弯曲、**Dirichlet 粗糙度** $\mathcal{D}_{\text{WH}}$ 与有效秩（Roy & Vetterli, 2007）刻画非线性折叠，将后层源特化联系至**神经坍缩**（Papyan et al., 2020）与瓶颈秩（Jacot, 2023），借助**顿悟**及其内部进度度量（Power et al., 2022；Nanda et al., 2023）与知识蒸馏（Hinton et al., 2015）评估循环群相变提前预警，并利用 **Hutchinson** / **Hutch++** 迹估计（Hutchinson, 1990；Meyer et al., 2021）将谱与雅可比诊断扩展至 $d = 1024$。

### 严格认知分层（零过度宣称）

我们严格区分 **（a）已证数学定理**（完整证明见附录 A.1–A.14）、**（b）命题 / 解析观察**、**（c）实证支持定律**，以及 **（d）预注册证伪与适用边界**。全部 **29 项预注册判据**（阶段二 10 项 + 阶段三 9 项 + `v0.2.0` 10 项）的精确结论（`5 CORROBORATED, 1 OUTCOME A, 11 PARTIAL, 12 REFUTED`）无粉饰载于 [AUDIT_LOG.md](AUDIT_LOG.md)。

| 定律 | 形式化数学地位 | 主实证支撑（$d = 8\text{--}1024$，RTX 4080） | 诚实报告的证伪与边界 |
| :--- | :--- | :--- | :--- |
| **定律 1** | **定理 1a–1b（已证，附录 A.1–A.2）：** 精确 ETF 离散度恒等式（$\operatorname{CV}^2(a)=o(K/d)$）；Wachter $\kappa_2 = 2 - \tau < 2$（$\tau \in (0, 1)$，低偏间隙随 $K/d \to 1^+$ 增大）。 | 固定 $K=3d$ 稀疏扫描：$\rho(p_{\text{active}}, \kappa_2) = +0.862 / +0.970$（$p=3.3\times 10^{-31}$）且 $R^2$ 上升；**`V7`** `HTSR alpha_Hill Pi_1 == 0.5000` 跨全部宽度恒等；真实 FMNIST 重尾于 $d \ge 64$ 涌现（`1.65 → 12.34`）。 | 跨 $K$ 辛普森悖论；早停宽模型（256）滞留 MP 主体且固定 $K=96$ $\rho(\hat{\alpha}, R^2) = -0.570$（`C1` `REFUTED`）；`T2` `PR/d_h` 零效应与 `T1` 绝对 `PR` 混杂；**`V7` `elem_shuf`/`row_shuf`（`0.710–0.718 / 0.682–0.685 / 0.645–0.646`）经方阵 MP 分母曲率完全复现 Wishart `d=K` 低谷（`0.713 / 0.679 / 0.644`，`V7` `REFUTED`）**。 |
| **定律 2** | **命题 2a–2b（附录 A.3–A.4）：** Wiener–Hermite 折叠下界（$\deg_\pm \ge 2$）与 1-bit 蒸馏 DPI 观察。 | 1-bit $r_{\text{bend}}$ 跨 ReLU、带偏置 ReLU、GELU、SiLU 跃升 $11.4\times\text{--}22.0\times$（`P2`、`X1` `CORROBORATED`）。 | 同数据 1-bit 教师仅增 `+0.3–1.1%`（`P3` `REFUTED`）；连续暗知识仅增 `+1.7–3.9%`。 |
| **定律 3** | **定理 3a–3f（已证，附录 A.5–A.9, A.11）：** 跨五大架构函数对称子群（含 **定理 3f LoRA $GL(r)$** 与精确 Wishart 乘积**均值比**零分布）+ 舒尔引理 $O(d)$ 零分布。 | 纯 FFN 内 $D_\ell$ `ResMLP 2.1e-14`、`T2 <= 2.8e-14`、`T1 S_trf=3.4e-15, Z_rot<=2.1e-14, E_bend=5.14e-12`；`c=1 vo<=8.0e-15`；**`V3` LoRA** 按构造浮点检验 `<= 9.41e-14`（原始比破缺 `12.44`），同预算 `eta_F = 1.000`（6/6），**同秩频谱替身 `|Z_base| = 1.000`（6/6）**，视觉/文本 `C_LoRA_subspace = 1.000`（6/6）；**`V4`** `T1` 主指标 `HeadQK/VO = 0.870 / 0.970`（`p_pair=0.00195`），`T2 HeadVO = 0.925`。 | $d=16 < 2(p-1)$ 傅里叶下限；`V3` 65 类文本 LoRA 即使对比收敛至 `0.971–0.985` 的记忆器 `dk2 = 0.000` 与 `|Z_base| = 0.000–0.083` 仍反转；`V4` `T2 HeadQK = 0.820 < 0.85`、`FFN_Pi = 0.490`、`FFN_Q = 0.580`、`T1 c=2.7 E_bend = 2.88e-6`（`V4` `REFUTED`）；`V2` 因果 Char-GPT `HeadQK = 0.665 < 0.75`（`REFUTED`）；`V1` CIFAR-10 ViT `HeadVO=0.703 / FFN_Pi=0.680`；MC 隐层 $P_\ell$ 抖动（G10）。 |
| **定律 4** | **命题 4 + 定理 4b（附录 A.10, A.12–A.14）：** 输入旋转天花板；总体 **$\mathcal{D}_{\text{WH}} \ge 1$**、全局非随机性 `S_struct_res/trf` 与 **$O(M d^2)$ Hutch++/VJP**。 | 留出 P5a `S_struct`: `0.9985 / 1.0000`；**`V1`/`V2`/`V4`** 主指标 `D_WH (Gen<Mem) = 1.000` 覆盖 **6/6 同配方真实视觉单元**、Char-GPT、ResMLP、`T2_ContSeq` 及 **0/20/40% 部分噪声**（`ρ = +0.718`）；**`V5`** 因果在线 `z_core_l2` 领先 `test_acc`（`+1,536.5 / +1,907.5`, `test_acc = 0.0`）；**`V6`** FMNIST 第 `40` 步分岔、去趋势 Char-GPT `qk_E_min`（`ρ_diff=-0.887`）与 `z_core_l2`（`-0.517`）；**`V8`** 多输出 `d_out=64` `d=1024` 仅 `66.6 ms`，全部 `D_WH` CI `>= 1.0`。 | `S_struct_trf` 在单层手术池（`T1 0.605, T2 0.6275`）、`V2` 记忆器（`0.120`）与固定 `d` 梯队（`-0.168`）失利；`S_struct_res` `5 群体 = 0.8125 < 0.85` 及部分噪声（`0.080`）；近线性 FMNIST MLP `S_struct = 0.000`；`T1 D_WH = 0.130`（`17.5×` WD 差）；`V5` `m1_kappa2` 亦因果领先（`+1,745 / +1,356`, `V5` `PARTIAL`）；`V8` 多输出 `F_NL` 最大平均误差 `8.82%`（`V8` `PARTIAL`）。 |
| **定律 5** | **经验定律 5：** 多约束联合提纯（`PurifyCore`，联合贝叶斯 $\le 0.55$，全张量范数匹配 `<= 5.19e-9`）。 | `PurifyCore` 超越同范数 `Scratch`/`Memorizer` **`+7.5%..+20.8%`**（合成）与 **`+3.35%`**（**100% 类不交真实 Fashion-MNIST** `{0,1,2,4}→{3,6}`, `p=0.0137, Bonf-3=0.041`，洗牌 `+0.24%`；$\mathbb{Z}_{17}$ `≥ 12×–60×`）。 | 事后 `AlignCore` 在循环群上未超越规范化 `NaiveAvg`（`-2.3%..+0.9%`，`P6a` `PARTIAL`）。 |
| **定律 6** | **经验定律 6a + 无数据门控 6b（`Z_core`、双线性拉回、`Probe-CKA`）：** 静态锁定 vs 动态内部最优；层级 $k^* \ge 2$ 与 Transformer 闭环。 | 单层 `P7`：`4/7` MLP 通过 LOSO（`+3.45%..+9.77%`），`97.1%` 对照拒绝，层内 $\rho=+0.165, p=.0079$。**`V9` 层级任务（`FR`）：** `Probe-CKA` 预测中位 `2.0`（旧版 `1.0`），在 `Hier_5L` 上以 **`+10.64%`**（$p=3.91\times 10^{-3}$）击败常数 `k=1`（`Hier_4L` LOSO `+11.22%`, `100%/80–100%` 拒绝）；拉回 Gram 将 `T2` `k>=1` 升至 **`100%`**（`Z1=4.83`）。 | `P7` `3/7` 单元无定论（$P=0.195$）；**`V9` 协议边界：内部峰值仅在冻结核心（`FR`）下成立，微调协议（`FT`）单调达峰于 `Keep All`（`k_emp_FT = 3/4`，`Probe-CKA` 落后 `-2.06%/-2.01%`）**；`Hier_4L` 逐种子 `FR_probe_vs_k1 = +6.76%`（$p=0.084$）且 `T1_Z17` `k>=1 = 50% < 70%`（`V9` `PARTIAL`）。 |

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

### 2.3 定律 3 —— 跨五大现代架构的函数对称规范商（定理 3a–3f）

本节中，每个 $\mathcal{G}_{\text{arch}}$ 均指**已证函数对称群**（保持 $f_\theta$ 或 $\operatorname{sign} f_\theta$ 不变）；**不宣称**代数完备性（不排除偶发或数据依赖的额外对称性）。完整证明见附录 A.5–A.9 与 A.11。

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

6. **定理 3f（精确 LoRA $GL(r)$ 规范商、紧凑 QR-SVD 规范化与精确 Wishart 乘积均值比零分布 —— 证明见附录 A.11）：**
   对附加于冻结基座 $W_0 \in \mathbb{R}^{m \times n}$ 上的低秩适配器 $\Delta W = s B A$（$B \in \mathbb{R}^{m \times r}, A \in \mathbb{R}^{r \times n}, r \ll \min(m, n), s = \alpha/r$；Hu et al., 2022），精确规范群 $GL(r)$ 按 $(B, A) \mapsto (B G^{-1}, G A)$ 作用，恒等保持 $\Delta W$ 却可任意扭曲朴素因子范数比 $\|B\|_F / \|A\|_F$。以 $O((m+n)r^2 + r^3)$ 复杂度计算紧凑 QR 分解 $B = Q_B R_B, A^\top = Q_A R_A$ 及秩-$r$ SVD $s R_B R_A^\top = U_r \Sigma_r V_r^\top$，可得**平衡规范因子** $\overline{B} = Q_B U_r \Sigma_r^{1/2}$ 与 $\overline{A} = \Sigma_r^{1/2} V_r^\top Q_A^\top$（在同步符号翻转与简并奇异值子空间内 $O(r)$ 正交混合下唯一），严格求解 $\min_{G \in GL(r)} \frac{1}{2}(\|s B G^{-1}\|_F^2 + \|G A\|_F^2) = \|\Delta W\|_*$ 且满足 $\|\overline{B}\|_F = \|\overline{A}\|_F = \sqrt{\|\Delta W\|_*}$，非零奇异值 $\sigma_1 \ge \dots \ge \sigma_r$ 精确 $GL(r)$ 不变，并导出**五类精确 $GL(r)$ 不变无数据诊断量**（全部仅是 $\Delta W$ 的函数，因而在构造上精确满足 $GL(r)$ 不变性，误差仅来源于浮点舍入）：
   - **有限维 $r$ 谱离散度对照精确 Wishart 乘积均值比零分布：** 记 $\kappa_2^{(r)}(\Delta W) = r \sum_{i=1}^r \sigma_i^4 / (\sum_{i=1}^r \sigma_i^2)^2$，对独立高斯 $B \sim \mathcal{N}(0,1)^{m\times r}, A \sim \mathcal{N}(0,1)^{r\times n}$，精确有限维 $(m, n, r)$ **均值比**零分布（与 $\mathbb{E}[\kappa_2^{(r)}(BA)]$ 相差 $O(1/(mnr))$ Jensen 间隙，且作为各向同性解析参照而非零初始化 $B$ 训练后 LoRA 更新的生成模型）为
     $$
     \kappa_2^{\text{LoRA-null}}(m, n, r) := \frac{r\,\mathbb{E}\!\left[\operatorname{Tr}\!\big(((BA)^\top BA)^2\big)\right]}{\mathbb{E}\!\left[(\|BA\|_F^2)^2\right]} = \frac{r\big(mn + (m+n)(r+1) + r + 3\big)}{mnr + 2(m + n + r + 1)}, \qquad \Delta\kappa_2^{\text{null}} := \kappa_2^{(r)}(\Delta W) - \kappa_2^{\text{LoRA-null}}.
     $$
   - **基座–适配器子空间对齐（$Z_{\text{base}}$）：** 在输入与输出空间双向应用精确有限维舒尔引理组合零分布（定理 3e），$Z_{\text{base}} = \frac{1}{2}[Z_{\text{comp}}(\Delta W, W_0^\top) + Z_{\text{comp}}(\Delta W^\top, W_0)]$。
   - **跨层适配器组合（$Z_{\text{comp}}(\Delta W_{\ell+1}, \Delta W_\ell)$）** 与 **适配器–基座范数比** $\eta_F := \|\Delta W\|_F / \|W_0\|_F$。
   - **免匹配多任务 LoRA 概念重合度：** 因冻结基座 $W_0$ 同时锚定了输入与输出基，两套适配器 $\Delta W^{(1)}, \Delta W^{(2)}$ **无需任何匈牙利或 Procrustes 搜索**即可计算精确 $GL(r)$ 不变的直接重合度（逐层均值 `C_LoRA_mean` 与 Frobenius 加权拼接 `C_LoRA_global`）及符号翻转不变 Grassmann 子空间重合度：
     $$
     C_{\text{LoRA}} := \langle \widehat{\Delta W}^{(1)}, \widehat{\Delta W}^{(2)} \rangle_F, \qquad C_{\text{LoRA}}^{\text{sub}} := \frac{1}{2}\Big(\cos_F(\widehat{G}_{\text{in}}^{(1)}, \widehat{G}_{\text{in}}^{(2)}) + \cos_F(\widehat{G}_{\text{out}}^{(1)}, \widehat{G}_{\text{out}}^{(2)})\Big).
     $$

**ResMLP 与 Transformer 诊断量的显式不变性划分（护栏 G10）：** 在 Pre-RMSNorm ResMLP 与 Transformer 上，`v0.2.0` 将诊断量清晰划分为（i）**精确确定性不变量**（在 $O(d_{\text{model}}) \times GL(d_h) \times S_H \times P_\ell \times D_\ell \times \gamma_\ell$ 下不变，需注意 `attn_vo_E_min` 与 `attn_vo_s4_min` 在固定残差标量 $c = 1$ 下精确不变并随全局 $c > 0$ 线性缩放，而 `attn_vo_fro_rel_min` 对一切 $c > 0$ 严格不变；同时 $\operatorname{RMSNorm}$ $\varepsilon = 10^{-12}$ 在强权重衰减模型的大全局 $c$ 缩放下引入微小 $O(\varepsilon/\|h\|^2)$ 漂移，与纯 FFN 内 $D_\ell$ 单独分开检验）；（ii）**有限 `n_rot` MC Haar-$O(d_{\text{hid}})$ 估计量**（`m4_Z_rot_joint_*`、`p_rot`、`S_struct_res/trf`），在 $O(d_{\text{model}}) \times GL(d_h) \times S_H \times D_\ell \times \gamma_\ell$ 下精确至机器精度（纯 $D_\ell, P_\ell = I$：`S_trf <= 3.44e-15`, `Z_rot <= 2.13e-14`），在隐层置换 $P_\ell$ 下*依分布不变*（伴随有限 `n_rot` 随机种子抖动）；（iii）旧版 **$S_{d_{\text{model}}}$ 坐标基诊断量**（`m2_K_ent`、`res_Z_align`、`attn_Z_align`）。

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

**前馈记忆器分离律（诚实界定范围）：** 在同权重衰减的**纯前馈 MLP**（ReLU、带偏置 ReLU、GELU、SiLU，深度 $L = 3\text{--}5$）上，随机标签记忆器表现出弱跨层方向对齐（$|Z_{\text{align}}| \approx 1.0$）与更大的规范路径范数（`canon_scale_product`，衔接 Neyshabur et al., 2017），即便在非零线性相关（$\rho_1 \in \{0.25, 0.45\}$）下亦然。但在 **`v0.1.1` 中，跨块 $Z_{\text{comp}}$ 在 Pre-RMSNorm ResMLP（`X3`）与 `T2_ContSeq` Transformer（`X4`）上发生符号反转**（且 5 层 MLP 路径范数在 `X2` 反转），因泛化残差模型会沿跳连高速路主动路由正交/反向对齐更新。

#### 残差与 Transformer 诊断、函数粗糙度 $\mathcal{D}_{\text{WH}}$ 与适用边界（`v0.2.0`：定理 4b）

**定理 4b（总体 Wiener–Hermite Dirichlet 粗糙度 $\mathcal{D}_{\text{WH}}$ —— 证明见附录 A.12）。** *对任意具有 Wiener–Hermite 展开 $f_\theta(z) = \sum_{k=0}^\infty f_k(z)$（$f_k \in \mathcal{H}_k(\gamma)$）的弱可微映射 $f_\theta: \mathbb{R}^{D} \to \mathbb{R}^{d_{\text{out}}}$，无标度 **Wiener–Hermite Dirichlet 粗糙度** 满足精确总体谱阶恒等式：*
$$
\mathcal{D}_{\text{WH}}(f_\theta) := \frac{\mathbb{E}_\gamma\!\left[\|\nabla_z f_\theta(z)\|_F^2\right]}{\operatorname{Tr}\!\big(\operatorname{Cov}_\gamma(f_\theta)\big)} = \frac{\sum_{k=1}^\infty k\,\|f_k\|_{L^2(\gamma)}^2}{\sum_{k=1}^\infty \|f_k\|_{L^2(\gamma)}^2} \ge 1,
$$
*等号 $\mathcal{D}_{\text{WH}} = 1$ 成立当且仅当 $f_\theta$ 为仿射函数。关键地，$\mathcal{D}_{\text{WH}}$ 在输出标量缩放、$\mathcal{G}_{\text{full}}$、$O(d_{\text{model}})$ 以及 $(GL(d_h)\times GL(d_h))^H \rtimes S_H$ 下**严格不变**。需明确 $\mathcal{D}_{\text{WH}} \ge 1$ 是**总体**恒等式；有限样本 $M$ 探针蒙特卡洛估计 $\widehat{\mathcal{D}}_{\text{WH}}$ 带有 $O(M^{-1/2})$ 抽样方差，在低探针单帧上偶尔会略低于 $1.0$（已在 `V8` 中经 95% 自助法置信区间全部 $\ge 1.0$ 验证，并在 `V6-M3` 披露单帧 `n_probes=64` float32 的 `min = 0.859`）。*

**$\mathcal{D}_{\text{WH}}$ 的统一物理解释：** 物理上，$\mathcal{D}_{\text{WH}}$ 度量的是**函数非线性 / 决策边界粗糙度**，*并非*普适健康度评分。这一单一物理原则同时统一了两类看似相反的现象：（a）在严格匹配的优化配方下，随机标签记忆器与 20%/40% 部分标签噪声模型会雕刻出锯齿状高阶边界，驱动 $\mathcal{D}_{\text{WH}}$ 与 $\sum_\ell \rho_{\text{res}}(\ell)$ 显著**高于**泛化器（以严格预声明方向 `Gen < Mem` 彻底修复 `v0.1.1` 在 ResMLP 与 `T2_ContSeq` 上的记忆器反转 `0.000 → 1.000`），并顺带抬高原始 $Z_{\text{comp}}$；反之，（b）当网络从平坦初始化习得真正非线性的模加法傅里叶或句法回路时（`17.5×` WD 差的 `T1_Z17`、`V5` 顿悟 `+0.47/+0.54`、`V6-M3` Char-GPT），$\mathcal{D}_{\text{WH}}$ 自然*上升*，因而被明确**排除**在定向轨迹健康门控之外。基于定理 4b，`v0.2.0` 引入三项针对性机制：
1. **输入锚定 Transformer 探针（附录 A.12）：** 将各向同性高斯探针 $z \sim \mathcal{N}(0, I_{T \times d_{\text{probe}}})$ 经缩放输入映射注入 $H^{(0)} = Z A_{\text{in}}^\top + P_{\text{pos}}$（离散词元取 $A_{\text{in}} = E^\top/\sqrt{V}$，连续序列取 $W_{\text{in}}$，ViT 取图像块投影），确保即便存在 `pos_embed` 时 $H^{(0)} \mapsto H^{(0)} Q_{\text{res}}^\top$ 亦严格**协变变换**，恢复全部函数 $\mathcal{M}_4$ 与注意力诊断量的机器精度 $O(d_{\text{model}})$ 不变性！
2. **逐头最薄弱环节双线性范数坍缩诊断（证明见附录 A.13）：** 在单个头内部施加 Haar 旋转 $Q_h \in O(d_h)$（$W_Q^{(h)} \mapsto Q_h W_Q^{(h)}$ 或 $W_O^{(h)} \mapsto W_O^{(h)} Q_h^\top$）保持单矩阵范数 $\|W_Q^{(h)}\|_F, \|W_K^{(h)}\|_F$ 不变，却在规范平衡对齐头中**在期望意义下严格坍缩**双线性 Schatten 范数（$\mathbb{E}_{Q_h}[\|M_{QK}^{(h)}(Q_h)\|_F^2] = \frac{1}{d_h}\|W_Q^{(h)}\|_F^2 \|W_K^{(h)}\|_F^2 \ll \|M_{QK}^{(h)}\|_F^2$）。据此构建 $GL(d_h)\times O(d_{\text{model}})\times S_H$ 不变的逐头最薄弱环节指标（预声明 `attn_qk_E_min` 与 `attn_vo_E_min` 为单一主指标；注：`attn_vo_E_min` 与 `attn_vo_s4_min` 在固定残差标量 $c = 1$ 下精确不变，而 `attn_vo_fro_rel_min` 对一切 $c > 0$ 严格不变）：
   $$
   E_{QK}^{\min} := \min_{\ell, h} \|M_{QK}^{(\ell,h)}\|_F\,\kappa_2(M_{QK}^{(\ell,h)}), \qquad s_{4,QK}^{\min} := \min_{\ell, h} \left(\sum_{i=1}^{d_h}\sigma_i(M_{QK}^{(\ell,h)})^4\right)^{\!1/4}, \qquad \mathcal{S}_{\text{sharp}}^{\min} := \min_{\ell, h}\big(\ln T_{\text{eff}} - \mathbb{E}[H(\alpha^{(\ell,h)})]\big),
   $$
   配对 $E_{VO}^{\min}, s_{4,VO}^{\min}$、逐头输出能量 $\rho_{\text{out}}^{\min}$、相对 Frobenius 范数 `attn_qk/vo_fro_rel_min` 及三算子舒尔引理头内组合（`attn_qk_in_Z_comp_min`, `attn_vo_path_ffn_Z_comp_min`）。
3. **闭环失效的 $O(d_{\text{model}})$ 不变全局非随机性评分（`S_struct_res` 与 `S_struct_trf`）：** 以精确 $O(d_{\text{model}})$ 不变的 **DAG/电路组合** $Z_{\text{comp}}^{\text{rms}}$、**正交框架相干陷阱** $R_{\text{trap}}^{\text{orth}} := \max \mathcal{K}_{\text{Gram}} / \mu_{\mathcal{K}_{\text{Gram}}}(d_{\text{model}})$、**架构匹配缓存 $\mathcal{F}_{\text{NL}}$ 零分布** $(\mu_{\mathcal{F}}^{\text{arch}}, \sigma_{\mathcal{F}}^{\text{arch}})$ 与隐层 Haar-$O(d_{\text{hid}})$ 旋转破缺 $Z_{\text{rot}}^{\text{joint,max}}$（单独暴露最薄弱环节 `m4_Z_rot_joint_min` 用于单层 `FFN_Q` 检测）替代坐标基量：
   $$
   S_{\text{struct}}^{\text{res/trf}}(\theta) := \Phi\!\big(Z_{\text{comp}}^{\text{rms}} - 2\big)\cdot \Phi\!\big(Z_{\text{rot}}^{\text{joint,max}} - 2\big)\cdot \Phi\!\left(\frac{\mathcal{F}_{\text{NL}} - \mu_{\mathcal{F}}^{\text{arch}}}{\max(\sigma_{\mathcal{F}}^{\text{arch}}, 0.05)} - 2\right)\cdot \max\!\left(0, 1 - \frac{1}{\max(r_{\text{bend}}, 1)}\right)\cdot \Phi\!\big(8 - 2 R_{\text{trap}}^{\text{orth}}\big),
   $$
   在 `compute_m4=False` 或 `n_rot=0` 时严格闭环失效返回 `None`。关键地，正如 `V1`、`V2` 与 `V4` 实证所确认，$S_{\text{struct}}^{\text{res/trf}}$ 属于**全局非随机性评分**（`vs Rand = 1.000`，在 $O(d_{\text{model}})\times GL(d_h)\times S_H\times D_\ell\times \gamma_\ell$ 下精确不变，在有限 `n_rot` MC 隐层 $P_\ell$ 下*依分布*不变），**并非**单层 Transformer 手术检测器或真实视觉记忆器检测器！

---

### 2.5 定律 5 与定律 6 —— 概念实例化 $\leftrightarrow$ 抽取、分层重置动力学与层级 $k^* \ge 2$ `Probe-CKA`

设原初概念 $C_0$（家族 A：正交隐基 $U_0 \in \mathbb{R}^{r \times d}$；家族 B：循环群 $\mathbb{Z}_p$ 配合精确 $\operatorname{cond}(E) = 1.000$ 随机旋转 Helmert-Simplex 嵌入）由 $M \ge 2$ 个零相关非线性约束 $\{B_1, \dots, B_M\}$ 实例化，并在满足**标签级联合贝叶斯防泄漏** $\mathbb{P}_{\text{Bayes}}(B_3 \mid B_1, \dots, B_M) \le 0.55$（严格度量由二值化源标签预测 $B_3$ 的上限，而非由输入或中间表征）的未见同源任务 $B_3$ 与正交负控 $B_3^\perp$ 上评估。

- **经验定律 5（联合提纯 vs 事后平均）：** 在权重衰减下让单一微型主干跨 $M$ 个零相关约束共享训练（`PurifyCore`）可对齐内部基并压制噪声轴 $U_0^\perp$。事后两步自由输出主干对齐（`AlignCore`）在规范等价孪生体上精确恢复 `cos = 1.000000000000`，但在循环群上平均独立检查点时未能超越规范化 `NaiveAvg`，因后段网络对 $B_1$ 与 $B_2$ 发生分歧特化。
- **经验定律 6a（静态执行锁定 vs 动态复用分层）：** 定义 **Layer-$k$ 重置算子** $\mathcal{R}_k(\theta_{\text{core}})$（保留主干前缀 $1\dots k$，重新初始化 $k+1\dots K$ 及读出头）。前馈 MLP 对任意 $k < K$ 均遭遇静态源任务精度完全坍缩，却在内部深度 $k^*_{\text{emp}} < K$ 取得未见 $B_3$ 迁移峰值（与 Yosinski et al., 2014；Li et al., 2020；Zhou et al., 2022 及神经坍缩末层特化 Papyan et al., 2020 呼应）。
- **经验定律 6b（无数据可迁移性与层级深度门控 —— `v0.1.1` → `v0.2.0`）：**
  1. *旧版权重空间 `Z_core`（`v0.1.1`）：* 通过两步自由输出主干对齐（MLP）或迭代联合残差流 Procrustes + 头/FFN 匈牙利匹配（ResMLP/Transformer）对齐 $(\theta^{(B_1)}, \theta^{(B_2)})$，以 $B_{\text{null}} = 16$ 个自包含命题 4 替身（$W_1^{(B_2)} R_b$ 或 $\Pi_b E^{(B_2)}$）标准化得到 $\Delta C(\ell) = C_{\text{core}}(\ell) - \mu_{\text{null}}(\ell)$、$Z_{\text{core}}(\ell) = \Delta C(\ell)/\max(\sigma_{\text{null}}(\ell), 0.02)$ 与
     $$
     k^*_{\text{pred}} := \begin{cases} 0, & Z_{\text{core}}(1) \le 2.0, \\ \max\Big\{k \in \{1, \dots, K\} : \forall \ell \le k,\; Z_{\text{core}}(\ell) > 2.0 \;\land\; \Delta C(\ell) > \rho_{\text{ret}} \max_{j \le \ell} \Delta C(j)\Big\}, & Z_{\text{core}}(1) > 2.0, \end{cases}
     $$
     其中余弦重合度取 $\rho_{\text{ret}} = 0.25$。在单层任务（`P7`）上旧版 `Z_core` 充当高特异性第 1 层门控（`k ∈ {0, 1}`，`97.1%` 对照拒绝），但存在两类已知障碍：（i）无约束 $O(d_{\text{model}})$ Procrustes 在秩亏 $V, d_{\text{in}} < d_{\text{model}}$ Transformer 零分布上过拟合；（ii）$\ell \ge 2$ 层自由隐层置换 $P_\ell$ 抬高权重空间零分布。
  2. *`v0.2.0` 零过拟合 Transformer 双线性拉回与精确 $S_V$-QAP $Z_{\text{emb}}$：* 彻底去除全部 $O(d_{\text{model}})$ Procrustes 自由度，经 $\widehat{E} = E/\|E\|_F$ 将全部双线性电路拉回输入空间——比较双中心零对角 Gram 矩阵 $\widetilde{G}_E = \mathcal{C}_0(\widehat{E}\widehat{E}^\top)$、$\widetilde{P}_{QK}^{(h)} = \mathcal{C}_0(\widehat{E}\widehat{M}_{QK}^{(h)}\widehat{E}^\top)$、$\widetilde{P}_{VO}^{(h)} = \mathcal{C}_0(\widehat{E}\widehat{M}_{VO}^{(h)}\widehat{E}^\top)$ 与 $\widetilde{P}_{\text{FFN}}$（严格 $O(d_{\text{model}})\times GL(d_h)\times S_H$ 不变且**零拟合旋转参数**，配对精确闭式 $S_V$-QAP 嵌入统计量 $Z_{\text{emb}}$ 及活跃子空间 $O(r_{\text{act}})$ Procrustes）。
  3. *`v0.2.0` 无数据规范网络 `Probe-CKA`（解锁真层级 $k^* \ge 2$）：* 将共享对偶各向同性高斯探针 $Z \sim \mathcal{N}(0, I)$（离散 Transformer 用均匀词元 ID）前向通过规范化模型 $(\hat{\theta}^{(B_1)}, \hat{\theta}^{(B_2)})$，在每一隐层 $\ell$ 计算精确**线性 CKA**（Kornblith et al., 2019）并以 $B_{\text{null}} = 32$ 个输入旋转/词元置换替身及 $\rho_{\text{ret}} = 0.50$（匹配平方余弦方差保留）标准化——其**严格无数据、严格满足 $\mathcal{G}_{\text{full}} / \mathcal{G}_{\text{Res}} / \mathcal{G}_{\text{Trans}}$ 规范不变性**，且彻底免疫 $\ell \ge 2$ 置换零分布膨胀！
  4. *真 2 层层级概念任务（$C_0 \to C_1(C_0) \to B_m$，设计于 `v0.1.1` 之后，500k-MC 联合贝叶斯 $= 0.5333 \pm 0.0007 < 0.55$）：* 对 $x \sim \mathcal{N}(0, I_{32})$，第 1 层须提取 8 维原初基 $s = U_0 x \in \mathbb{R}^8$（$C_0$），第 2 层先构造四组分段线性特征 $u_j = |s_{2j}| - |s_{2j+1}|$（$j \in \{0,1,2,3\}$），再构造四个共享二次复合特征 $q_1 = u_0 u_1$、$q_2 = u_2 u_3$、$q_3 = \frac{1}{2}(u_0^2 - u_1^2)$、$q_4 = \frac{1}{2}(u_2^2 - u_3^2)$（$C_1(C_0)$），而任务 $B_1 = \mathbf{1}[q_1+q_2+q_3+q_4 > 0]$、$B_2 = \mathbf{1}[q_1-q_2+q_3-q_4 > 0]$、$B_3 = \mathbf{1}[q_1-q_2-q_3+q_4 > 0]$ 对 $(q_1,\dots,q_4)$ 施加正交符号组合（经 500,000 次蒙特卡洛抽样验证：`joint_bayes_500k = 0.5333 ± 0.0007`, $\mathbb{P}(B_3=1 \mid B_1, B_2) \in [0.464, 0.534]$；单次实测 $\le 0.540$），从而在冻结核心迁移下迫使共享表征横跨**第 1 层与第 2 层以上**（$k^*_{\text{emp,FR}} \ge 2$）。

---

### 2.6 中等宽度网络的 $O(M d^2)$ 可扩展诊断（$d = 64 \to 1024$）

精确 SVD 与全雅可比 $\mathcal{M}_4$ 的复杂度分别为 $O(d^3)$ 与 $O(M d_{\text{out}} L d^2)$。为使 `small_matrix_rmt` 无损扩展至中等宽度（$d = 512\text{--}1024$），`v0.2.0` 引入两套有严格理论保证的 $O(M d^2)$ 算法（`src/small_matrix_rmt/scalability.py`）：

1. **毕达哥拉斯 Hutch++ 谱离散度（`fast_hutchinson_kappa2` —— 证明见附录 A.14）：** 当 $d = \min(m, n) \le 64$ 时免 SVD 直接计算 $\operatorname{Tr}(G^2) = \|G\|_F^2$；当 $d > 64$ 时记 $A = W W^\top$（若 $n < m$ 则 $W^\top W$），以 $k_s = \lfloor p/3 \rfloor$ 个 Rademacher 素描向量 $S$ 构造标准正交值域基 $Q = \operatorname{orth}(AS)$（Meyer et al., 2021），再以 $k_g = p - k_s$ 个独立 Rademacher 探针 $g_j$（Hutchinson, 1990）估计正交补空间，得到**精确毕达哥拉斯分解**：
   $$
   \widehat{\operatorname{Tr}}(A^2) := \|AQ\|_F^2 + \frac{1}{k_g}\sum_{j=1}^{k_g} \left\|A(I - Q Q^\top) g_j\right\|_2^2 \qquad \Longrightarrow \qquad \mathbb{E}\!\left[\widehat{\operatorname{Tr}}(A^2)\right] = \operatorname{Tr}(A^2),
   $$
   全程零 $d \times d$ Gram 矩阵与 SVD（复杂度 $O(p m n)$），方差按 $O(\|A_{\text{res}}\|_F^4 / k_g)$ 衰减。
2. **分批 Stiefel VJP 折叠引擎（`fast_vjp_m4_bending`）：** 抽取 $K$ 个缩放标准正交输出探针 $U \in \mathbb{R}^{K \times d_{\text{out}}}$（$U^\top U$ 无偏估计 $I_{d_{\text{out}}}$；$d_{\text{out}} \le K$ 时精确取单位阵）并计算分批反向 VJP $g_k(z_m) = \nabla_z (u_k^\top f_\theta(z_m))$，以 $O(K M L d^2)$ 计算 $\mathcal{F}_{\text{NL}}, \mathcal{D}_{\text{WH}}, E_{\text{bend}}$。为杜绝宽模型下的低秩截断失真，在 $D \le 1024$ 范围内以 $O(M D + D^2)$ 流式内存执行**精确 `eigvalsh`**，仅当 $D > 1024$ 时自动切换至隐式 Hutch++ 参与率 `r_bend_pr`。

---

## 3. 实验方法论、严格定向评估准则与工程护栏

所有实验均在单卡 NVIDIA GeForce RTX 4080 上顺序运行（归档阶段三 JSON 产自审稿前 `small_matrix_rmt v0.1.0`；**`v0.2.0` 套件 `V1–V10`** 在 `small_matrix_rmt v0.2.0` 下通过 `python experiments/v2/run_v2_all.py --run` 端到端运行 `4183.0s`，float64 规范/QAP/M4 精度，`allow_nan=False`，每单元 $N = 5\text{--}15$ 随机种子；需注明 `v0.2.0` 预注册在执行前自证记录于仓库历史中，未经外部第三方时间戳登记）。全部结果受六项显式护栏与范围说明约束（完整 10 项护栏见 [AUDIT_LOG.md](AUDIT_LOG.md)）：
1. **严格预声明定向 AUROC、单一主指标与精确配对检验（零符号翻转）：** 所有 AUROC 均按预声明期望方向打分（`|Z_align|, Z_comp, S_struct, F_NL` 为 `Gen > Mem`；`canon_scale_product`、`m4_dirichlet_wh`、`res_rho_*`、`res_stream_energy_ratio`、`res_jac_stream_amp`、`attn_qk_s4_min` 与 LoRA `eta_F` 为 `Gen < Mem`；所有手术扰动为 `Intact > Perturbed`）并施加 `tol = 1e-12` 浮点平局容差。当原始数据与期望方向相反时，原样报告 `< 0.50` 的原始 AUROC 并显式标注 `(inv)`，严禁使用 `max(A, 1-A)` 事后翻盘。每项 `v0.2.0` 检验仅预声明**一个单一主指标**（杜绝 best-of-$k$ 挑拣）；次级伴随指标统一施加 Holm–Bonferroni 校正（`holm_p_secondary`），配对手术扰动并同步报告精确配对 Wilcoxon 符号秩 `p_paired`。
2. **公平从零训练调参与严格匹配记忆器配方：** 阶段二 P3 的从零训练基线经 16 配置 $\text{LR} \times \text{WD}$ 验证网格寻优（`wd = 0.1`），证伪了过度乐观的蒸馏宣称。在 `v0.2.0` 中，全部 `V1`、`V2`、`V3` 与 `V6` 泛化器及随机标签记忆器均采用**严格相同的 `(steps, lr, wd, batch_size)`** 优化配方（显式标注 `V4` 中 `T1_Z17` 顿悟 `wd = 0.35` vs 记忆器 `wd = 0.02` 的 `17.5×` 权重衰减差）。
3. **全张量范数匹配与配对读出头（`v0.2.0` `V10` 升级闭环）：** 阶段二/三匹配了全部 `nn.Linear` 主干与读出层（`rel_err < 1e-6`，未匹配 `nn.Embedding` 与外部 `wi_p`）。在 **`v0.2.0`（`V1`, `V9`, `V10`）** 中，`match_all_parameter_norms` 将跨 5 类架构的**全部**可学习张量（`nn.Linear`, `nn.Embedding`, `nn.Conv2d`, `cls_token`, `pos_embed`, 自定义 `wi_p`）精确匹配至 `max_rel_diff <= 5.19e-9`。
4. **标签级联合贝叶斯防泄漏、真实类不交与洗牌对照、精确 Helmert-Simplex 嵌入：** 全部合成家族（含 `v0.2.0` `Hier_4L = 0.5400`, `Hier_5L = 0.5391`, 500k-MC `0.5333 ± 0.0007`）满足经验标签级 $\mathbb{P}_{\text{Bayes}}(B_3 \mid B_1\dots B_M) \le 0.55$ 与精确 $\operatorname{cond}(E) = 1.000$（$\text{cov\_err} \le 1.33\times 10^{-15}$）；真实 Fashion-MNIST 迁移（`V1-C`）采用**100% 类别与图像严格不交**的源/目标划分（`{0,1,2,4}` $\to$ `{3:连衣裙, 6:衬衫}`）并配对随机洗牌标签对照（`0.5024`，相对随机 `+0.24%`）。
5. **非稻草人 HTSR 与同预算对照基线：** 单层 HTSR 在代数构造上对手术置换 $\Pi_\ell$ 与旋转 $Q_\ell$ 天然不变（已在 `V7-B` 跨全宽度精确验证为 `0.5000`）；对抗 HTSR 的公平实证基准是多群体留出 P5a 池（`0.701` vs `S_struct` `0.9985–1.0000`）、12 检查点固定 `d=32` Tiny-Shakespeare 质量阶梯（`htsr_alpha_hill = -0.035` vs `attn_head_sharp_mean = -0.762`、`S_struct_trf = -0.168`）以及去趋势后的 30 帧 Char-GPT 轨迹（`rho_diff = +0.025` vs `attn_qk_E_min = -0.887`）。
6. **纯 $D_\ell$ 与有限 `n_rot` MC 规范划分（护栏 G10）：** 精确确定性全群不变量与纯 FFN 内 $D_\ell$（$P_\ell = I, c = 1$）检验严格独立于固定 $c$ VO 范数、全局 $c$ $\varepsilon = 10^{-12}$ 漂移及有限 `n_rot` MC Haar-$O(d_{\text{hid}})$ 隐层 $P_\ell$ 抖动（`2.10–8.33`），全部在 `V2` 与 `V4` 中原样记录。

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
3. **Transformer 输出 `k*_pred = 0` 的精确零分布机理（`v0.1.1` → 见 §4.7 `V9` 修复）：** 在 `exp3_layer_split_law.py` 中，**`T1_Z17`** 使用离散 `vocab_size = 17 < d_model = 32` 词元置换零分布，而 **`T2_ContSeq`** 使用连续 `d_in = 16 < d_model = 32` Haar-$O(16)$ 输入旋转零分布。两者均在秩亏输入矩阵（`17` 或 `16 < 32`）上拟合无约束 $32\times 32$ 正交 Procrustes 矩阵 $Q_{\text{res}} \in O(32)$，从而吸收了零分布方差，将 $Z_{\text{core}}(1)$ 压缩至 `0.76`（`T1`）与 `0.36`（`T2`）（均低于 `2.0`）。§4.7（`V9`）直接验证了我们的零过拟合双线性拉回 Gram 与词元探针 CKA 修复方案。

---

### 4.6 真实视觉、真实文本与真实 LoRA 适配器（`v0.2.0`：`V1`、`V2`、`V3`）

![真实视觉（Fashion-MNIST、CIFAR-10）、真实文本（Tiny-Shakespeare Char-GPT）与 LoRA GL(r) 验证](figures/fig7_real_data_and_lora.png)
*图 7：真实数据与 LoRA 适配器验证（`v0.2.0` `V1` `PARTIAL`、`V2` `REFUTED`、`V3` `CORROBORATED`；单一预声明主指标，严格预声明定向 AUROC）。（A）全部 6/6 同配方真实 Fashion-MNIST 与 CIFAR-10 单元通过主指标 `D_WH (Gen < Mem)` 取得精确 `1.000` 随机标签记忆器分离，同步展示全量 60k 0/20/40% 部分标签噪声扫描（`D_WH 2.51 → 4.02 → 4.05`, $\rho = +0.718$）及 CIFAR-10 诚实手术失利（`0.680–0.703`）与 `S_struct` 反转。（B）**100% 类不交** Fashion-MNIST 迁移（`{0,1,2,4} → {3:连衣裙, 6:衬衫}`，主臂 `PurifyCore_k2 = 0.865` vs 同范数 `Scratch = 0.832`, `+3.35%, p = 0.0137, Bonf-3 = 0.0410`；洗牌对照 `+0.24%`）与 `Probe-CKA` 负对照拒绝（`10/10` 鞋类、`10/10` 记忆器）。（C）Tiny-Shakespeare 2 层因果 `SmallCharGPT` 固定 `d=32` 质量阶梯（`steps ρ = -0.911`, `attn_head_sharp_mean ρ = -0.762 [holm=0.040]`, `S_struct_trf ρ = -0.168`, HTSR `-0.035`）、记忆器分离（`D_WH = 1.000`, `S_struct_trf = 0.120`）与 `HeadQK_E = 0.665 < 0.75` 否决项。（D）同预算真实视觉与文本 LoRA 适配器（$r \in \{8, 16, 32\}$）：按构造 $GL(r)$ 检验（`<= 9.41e-14`）、`1.000` `eta_F`、同秩频谱替身（`|Z_base| = 1.000`, 6/6）、视觉/文本正交 `C_LoRA_subspace = 1.000`（6/6），以及对比收敛记忆器（`0.971–0.985`）的诚实 65 类文本 `dk2 = 0.000` 反转。*

#### 真实视觉基准（`V1`，`PARTIAL`，`1014.0s`，`exp_v2_1_vision_lora.json`）

我们在标准化 PCA-32 Fashion-MNIST（`82.61%` 方差解释率）与 PCA-64 CIFAR-10（`86.46%` 方差解释率）上训练微型 MLP 与 Pre-RMSNorm ResMLP，并在原始图像 4×4 切块上训练 Micro-ViT（`d=32, H=2, d_h=16`，49/64 图像块；注 CIFAR-10 ViT `n_probes = 128 < D = 3072`），配对**严格匹配 `(steps, lr, wd, batch_size)`** 的随机标签记忆器（`mem_tr = 1.000, mem_te ≈ 0.100`：MLP `2800@4e-3 bs=512`，ResMLP `2000@4e-3 bs=512`，FMNIST ViT `2200@3e-3 bs=256`，CIFAR-10 ViT `2400@3e-3 bs=256`）：

| 真实视觉单元（$n$ 种子，同配方） | 泛化测试精度 | 主指标 `D_WH`（`Gen < Mem`）与伴随指标 | 主指标手术破缺：严格定向 AUROC（`p_paired`） | 诚实反转 / 局部缺口 |
| :--- | :---: | :--- | :--- | :--- |
| **FMNIST MLP ($d=32, n=10$)** | `85.96%` | **`D_WH = 1.000`**（`1.40 vs 3.57`）, `Z_min/canon = 1.000` | `Pi_1 Z_min = 1.000 (.0020)`；`Q_1 l1 = 0.920 / zr_min = 1.000 (.0020)` | 近线性 `S_struct = 0.000 (inv)`（`0.0 vs 0.367`），`Pi_1 S = 0.060`，`Q_1 S = 0.175` |
| **FMNIST ResMLP ($d=32, n=10$)** | `87.38%` | **`D_WH = 1.000`**（`2.59 vs 8.08`）, `rho_sum = 1.000`, `jac = 0.910` | `BlkQ zr_min/S_res = 1.000 (.0020)`；`ResPerm S_res = 0.910 / Z_min = 1.000 (.0020)` | `res_stream_energy_ratio = 0.000 (inv)`（`2.82 vs 1.02`）；`S_struct_res = 0.070 (inv)`（`0.911 vs 0.944`） |
| **FMNIST ViT ($d=32, n=8$)** | `87.00%` | **`D_WH = 1.000`**（`2.66 vs 8.83`）, `rho_tot/qk_s4 = 1.000` | `HeadQK_E = 1.000 (.0078)`, `HeadVO_E = 0.898 (.0156)`, `FFN_Pi = 1.000`, `FFN_Q zr_min/l1 = 1.000` | `S_struct_trf` Mem `= 0.562`（`0.995 vs 0.993`）；`stream = 0.641` |
| **CIFAR-10 MLP ($d=64, n=10$)** | `50.58%` | **`D_WH = 1.000`**（`2.04 vs 3.06`）, `Z_min/canon = 1.000` | `Pi_1 Z_min = 0.980 (.0020)`；**`Q_1 l1 = 0.320, zr_min = 0.120, S = 0.640`** | `S_struct` Mem `= 0.370 (inv)`；`Q_1` 失利（`PARTIAL`） |
| **CIFAR-10 ResMLP ($d=64, n=10$)** | `51.99%` | **`D_WH = 1.000`**（`2.95 vs 4.24`）, `rho/stream/jac = 1.000` | `BlkQ zr_min/S_res = 1.000 (.0020)`；`ResPerm S_res = 0.990 / Z_min = 1.000 (.0020)` | `S_struct_res` Mem `= 0.780`（`0.969 vs 0.956`） |
| **CIFAR-10 ViT ($d=32, n=8$)** | `64.06%` | **`D_WH = 1.000`**（`2.82 vs 6.32`）, `rho/stream/qk_s4 = 1.000` | `HeadQK_E = 0.922 (.0313)`, `FFN_Q zr_min = 0.898 (.0156, l1 = 0.969)` | **`HeadVO_E = 0.703 (.0313)`, `FFN_Pi = 0.680`, `FFN_Q S_trf = 0.500`**；`S_struct_trf` Mem `= 0.188 (inv)`（`0.997 vs 0.997`） |

- **全量 60k 部分标签噪声扫描（`FMNIST_ResMLP_d32`, $n = 5$，同配方 `2000@4e-3, wd=0.02, bs=512`）：** 在完整 60,000 张训练集上超越 100% 随机标签测试 `0% / 20% / 40%` 对称标签噪声（`test_acc: 87.33% → 86.40% → 85.17%`），主指标 **`m4_dirichlet_wh` 由 `2.512 ± 0.135`（`0%`）稳健攀升至 `4.017 ± 0.189`（`20%`）与 `4.049 ± 0.144`（`40%`）**（`0% vs 20%` 与 `0% vs 40%` 定向 **`AUROC = 1.000`**，`mwu_p = 0.0079`, `p_paired = 0.0625`；全部 15 次运行 `Spearman(D_WH, noise) = +0.718, p = 0.0026`），而 **`S_struct_res` 发生反转**（`0.895 → 0.924 → 0.931`，`0% vs 40%` 定向 `AUROC = 0.080`），再次印证 `S_struct_res` 是全局非随机性评分而非记忆化检测器！
- **100% 类不交真实 Fashion-MNIST 概念迁移（`V1-C`, $n = 10$，`match_all_parameter_norms` `max_rel_diff = 3.05e-8`）：** 源任务 $B_1$（`{0:T恤, 2:套衫} vs {1:裤子, 4:外套}`）与 $B_2$（`{0, 1} vs {2, 4}`）严格训练于类别 `{0,1,2,4}` 的 24,000 张图像，而未见目标 $B_3$（`{6:衬衫} vs {3:连衣裙}`）严格训练与评估于 12,000 张 **100% 类别与图像不交**的服饰（`classes_strictly_disjoint = True`, `train_images_strictly_disjoint = True`）。跨越 5 组同范数臂（`Scratch = 0.8319 ± 0.0262`、`Memorizer = 0.8305 ± 0.0320`、`Layer1_Only = 0.8417 ± 0.0465`、**`PurifyCore_k2 = 0.8654 ± 0.0342`**、`PurifyCore_All = 0.8666 ± 0.0338`），预注册主臂 **`PurifyCore_k2` 超越 Scratch `+3.35%`（$p = 0.0137$, Bonferroni-3 $p = 0.0410$, Holm $p = 0.0273$）**、超越 Memorizer **`+3.49%`**（$p = 0.0059$, Bonferroni-3 $p = 0.0176$），而随机洗牌标签对照停留在随机水平（`0.5024`, `+0.24%`）。无数据 `Probe-CKA` 清晰区分同概念（`Z1 = 3.78`, `k* = [2,2,0,3,2,3,2,2,2,2]`）与未见鞋类（`{5:凉鞋, 7:运动鞋}`, `Z1 = 0.84`, **`10/10` 拒绝 `k* = 0`**）及记忆器（`Z1 = 0.003`, **`10/10` 拒绝**）。

#### 真实文本 —— Tiny-Shakespeare 2 层因果 `SmallCharGPT`（`V2`，`REFUTED`，`616.4s`，$n = 10$）

以严格匹配的 `4500@3e-3, wd=0.02, bs=64` 在真实字符级 Tiny-Shakespeare 语料上训练（`vocab = 65, d = 32, H = 2, d_h = 16`，`gen_val_ppl = 6.749 ± 0.256`，`mem_train_acc = 0.9876`，未截断 **`mem_val_ce = 21.37 ± 0.39`** [`mem_val_ppl` 截断于 $e^{20} = 4.85\times 10^8$]，`min_D_WH = 2.494 >= 1.0`；JSON 实录规范检验：固定 $c=1$ `vo_E/s4 <= 3.55e-15 / 1.11e-15`，全局 $c=2.7$ `m4_E_bend = 1.42e-11`，有限 `n_rot` MC `p_ff` 抖动 `2.105`）：
- **记忆器分离与固定 `d=32` 质量阶梯：** 单一主指标 **`D_WH = 1.000`**（`2.83 vs 7.55`, $p = 1.8\times 10^{-4}$）稳健分离泛化语言模型与洗牌词元记忆器，而 **`S_struct_trf` 发生反转（`0.120`, `0.809 vs 0.967`）**，伴随 `res_rho_tot_sum = 0.070 (inv)`、`stream = 0.000 (inv)` 与 `attn_qk_s4_min = 0.200 (inv)` 在因果自回归预测上如实反转。在 12 个独立检查点的**固定 `d=32` 质量阶梯**（变化步数 `200..4500` 与 `wd ∈ {0.02, 0.2}`，消除宽度混杂）上，**`steps` 与验证困惑度呈 `ρ = -0.911`（`holm = 0.0004`）**、**`attn_head_sharp_mean` 达 `ρ = -0.762`（`p = 0.0040, holm = 0.0395`）**、`D_WH = -0.713`（`holm = 0.0828`），而 **`S_struct_trf = -0.168`（`holm = 1.0`）** 与 **`htsr_alpha_hill_mean = -0.035`（`holm = 1.0`）** 均未能排序固定宽度检查点！
- **手术检测与诚实否决项（`REFUTED`）：** 单一主指标 **`HeadVO vo_E = 0.880`**（`p_paired = 0.00195`）、**`FFN_Pi = 0.940`**（`0.00195`）与 **`FFN_Q m4_Z_rot_joint_min = 0.960`**（`0.00195`；伴随 `l1 = 0.990`, `S_trf = 0.670`）均强劲通过，但因果 **`HeadQK` 仅达 `attn_qk_E_min = 0.665 < 0.75`**（`p_paired = 0.0156`），触发 `V2` 预注册否决阈值——严格下三角因果掩码使两头高度共享局部近距位置模式。

#### 真实 LoRA 适配器 —— 定理 3f（`V3`，`CORROBORATED`，`649.7s`，$r \in \{8, 16, 32\}$）

冻结预训练的真实 Fashion-MNIST ResMLP（`d=64`, `88.4%` 精度，$n=8$/秩；严格匹配 `550@3.5e-3, wd=0.02, bs=256`, `mem_tr = 1.000`）与 Tiny-Shakespeare Char-GPT（`d=64`, `backbone_val_ppl = 7.58`, `backbone_orth_val_ppl = 5787.4`, $n=6$/秩；严格匹配 `600@3e-3, wd=0.02, bs=16, seq_len=16, n_mem=16`，达到收敛 **`mem_train_acc = 0.975 / 0.971 / 0.985`** 以及真实反转/双射词元正交任务适配 `orth_val_ppl = 25.07 / 22.76 / 19.67`）主干，附加 $r \in \{8, 16, 32\}$ `LoRALinear` 适配器：
- **按构造 $GL(r)$ 浮点检验：** 跨全部 6 个模态 $\times$ 秩单元，定理 3f 诊断量最大漂移 **`<= 9.41e-14`**（视觉 `7.11e-15 / 2.66e-14 / 9.41e-14`；文本 `2.71e-14 / 1.62e-14 / 1.40e-14`），而朴素因子范数比 $\|B\|_F/\|A\|_F$ 破缺高达 **`3.39`（视觉）** 与 **`12.44`（文本）**。
- **同预算 `H vs M`、同秩频谱替身与视觉/文本正交重合度：**
  1. *健康 vs 收敛记忆器 LoRA：* 主指标 **`eta_F = 1.000` 跨全部 6/6 模态 $\times$ 秩单元成立**！在视觉上，`dk2 = 1.000` 且 `|Z_base| = 0.984 / 1.000 / 0.859`；在 65 类文本上，即便对比**收敛至 `0.971–0.985` 的记忆器**，`delta_kappa2_null = 0.000` 与 `|Z_base| = 0.083 / 0.000 / 0.000` 仍如实反转，因 65 路字符预测适配占据比 10 类视觉更高的有效秩。
  2. *同秩频谱替身（非稻草人零对照）：* 以独立 Haar 随机基替换每个训练后适配器的左右奇异向量 $(U, V)$，同时**精确保持**其秩-$r$ 奇异值（`max eta_F diff <= 3.90e-9`, `max kappa2 diff <= 7.81e-8`，使 `eta_F` 与 `dk2` 均盲视在 `0.44–0.56`），证明基座对齐 **`|Z_base| = 1.000`（6/6）** 真正隔离了基座子空间几何（视觉 `lora_cross_Z_comp = 1.000`，文本 `0.528 / 0.417 / 0.833`；高斯零分布 `dk2 = 1.000` [6/6] 单独作为解析零点健全性检验记录）。
  3. *多任务重合度（同任务切分 vs 真实视觉与文本正交任务及记忆器）：* 主指标 **`C_LoRA_subspace`** 在全部 **6/6 视觉与文本单元的 `same_vs_orth` 与 `same_vs_mem` 上均达精确 `1.000`**（视觉 `0.58–0.61 vs 正交 0.20–0.23 vs 记忆 0.23–0.27`；文本 `0.118–0.193 vs 正交 0.050–0.099 vs 记忆 0.078–0.139`）。Frobenius 加权 **`C_LoRA_global`** 与未加权 `C_LoRA_mean` 显著区分（`max |global - mean| = 0.1909`：视觉 `same 0.58–0.63` vs `mean 0.44–0.48`, `orth 0.09–0.12`, `mem -0.055..-0.046`；文本 `same 0.061–0.113` vs `orth 0.001–0.005` vs `mem -0.005..0.001`）。

---

### 4.7 残差/Transformer 诊断与层级 $k^* \ge 2$ `Probe-CKA`（`v0.2.0`：`V4`、`V9`）

![残差与 Transformer 诊断（V4）及层级 k* >= 2 分层定律（V9）](figures/fig8_res_trf_closure.png)
*图 8：残差/Transformer 诊断（`V4` `REFUTED`）与层级 $k^* \ge 2$ / Transformer `Z_core` 修复（`V9` `PARTIAL`）。（A）中性对比旧版 `Z_comp`（ResMLP 与 `T2_ContSeq` 为 `0.00`；`T1_Z17` 为 `1.00`）与定理 4b 的 `D_WH`、`res_rho_*`、`attn_qk_s4_min`（ResMLP 与 `T2` 为 `1.00`；`*T1` `17.5×` WD 差清晰标注）。（B）单一主指标逐头最薄弱环节 `attn_qk_E_min` / `attn_vo_E_min`（`T1 0.870/0.970`, `T2 0.820 [REFUTED < 0.85] / 0.925`）并标注伴随指标（`sharp 0.95`, `vo_s4 1.00`, `qk_s4 0.76`, `vo_s4 0.92`）。（C）层级概念任务（`Hier_4L/5L`, 500k-MC `JB = 0.533`）：同时展示**冻结核心（`FR`）**内部峰值（`k_emp_FR = 2, 3`，`Probe-CKA` 在 `Hier_5L` 击败常数 `k=1` 达 `+10.64%`）与**微调协议（`FT`）**单调达峰于 `Keep All`（`k_emp_FT = 3, 4`）。（D）修复后的 Transformer `Z_core` 将 `T2_ContSeq` 升至 `Z=4.83 (100%, 100%/100% 拒绝)`，将 `T1_Z17` 升至 `2.68 (50%, 100%/90% 拒绝)`。*

- **残差与 Transformer 诊断（`V4`，`REFUTED`，`267.7s`，$n = 10$）：**
  - *纯 $D_\ell$ vs 全局 $c$ 与有限 `n_rot` MC 规范划分（G10）：* 全部 3 架构验证闭环失效 `S_struct = None`。在**纯 FFN/块内对角缩放 $D_\ell$（$P_\ell = I, c = 1$）**下，`ResMLP` 达 `2.13e-14`，`T2_ContSeq` `<= 2.84e-14`，`T1_Z17` `S_trf = 3.44e-15`、`cs_p_rot = 0.0`、`Z_rot <= 2.13e-14`、`m4_E_bend = 5.14e-12`（相对约 `~1e-14`，略超 `1e-12` 绝对阈值）。固定 $c = 1.0$ 下 `attn_vo_E/s4_min` 漂移 `8.88e-16 / 6.25e-17`（`T1`）与 `7.99e-15 / 2.22e-15`（`T2`）；全局 $c = 2.7$ 下 `m4_E_bend` 漂移 `1.00e-10`（`ResMLP`）、`7.99e-11`（`T2`）与 `2.88e-6`（`T1`，源于高 `wd = 0.35` 小范数下的 RMSNorm $\varepsilon = 10^{-12}$）；有限 `n_rot` MC 隐层 $P_\ell$ 抖动（`2.51 / 8.33 / 2.64`）原样记录。
  - *`S_struct_res/trf` 的诚实适用边界与记忆器符号闭环：* 在 `ResMLP_4Blk`（`88.49%`）上，`S_struct_res` 相对 `Rand` 与 `Lin` 均达 **`1.000`**，但在 `BlkQ` 跌至 `0.550`（主指标 `m4_Z_rot_joint_min = 0.910, p_paired = 0.00195`）、在 `ResPerm` 跌至 `0.700`（伴随 `m3_res_Z_align_min = 0.840, p_paired = 0.0098`），导致 **`5 群体 = 0.8125 < 0.85`**（触发 `V4` 否决！）。记忆器上，主指标 **`D_WH`** 与伴随 `res_rho_sum / stream / jac` **全部命中 `1.000`**（`D_WH 4.30 vs 19.67`, `rho 1.59 vs 8.68`, `jac 5.33 vs 49.16`），终结 `v0.1.1` 旧版 `Z_comp = 0.000` 反转。在 **`T2_ContSeq`**（`86.64%`, 匹配 `wd = 0.02`）上，`S_struct_trf vs Rand = 1.000`（`0.923 vs 0.0026`），**`D_WH / rho_tot / stream / qk_s4 = 1.000`**，而单层手术汇总池仅为 **`0.6275`（$p = 0.221$）**。在 **`T1_Z17`**（`84.70%`, `train_wd = 0.35 vs mem_wd = 0.02`，**`17.5×` WD 差**）上，`S_struct_trf vs Rand = 1.000`（`0.820 vs 0.0006`），主指标 Mem `qk_s4 = 1.000`（高 WD 顿悟下 `D_WH = 0.130` 反转），而单层手术汇总池仅为 **`0.605`（$p = 0.314$）**——清晰证明 `S_struct_res/trf` 是**全局非随机性评分**，而非单层手术检测器！
  - *单一主指标逐头最薄弱环节结果：* 预声明主指标 `attn_qk_E_min` 与 `attn_vo_E_min` 将 `T1_Z17` 升至 **`0.870` 与 `0.970`**（配对均为 `p_paired = 0.00195`；Holm 校正伴随 `sharp 0.950`, `fro_rel 1.000`, `vo_s4/out 1.000`；`FFN_Pi = 0.990`, `FFN_Q zr_min = 0.970 [l1 = 0.980]`, `ResAttnFFN = 0.810`），并将 `T2_ContSeq` `HeadVO` 升至 **`0.925`**（`p_paired = 0.00391`; `vo_s4 = 0.920`）；但 **`T2 HeadQK_E = 0.820 < 0.85`**（`p_paired = 0.0078`）、`T2 FFN_Pi = 0.490`、`T2 FFN_Q zr_min = 0.580` 与 `T2 ResAttnFFN = 0.600`（`p_paired = 0.0059`）严格触发 `V4: REFUTED`。
- **层级概念任务（$k^* \ge 2$）与修复后 Transformer `Z_core`（`V9`，`PARTIAL`，`564.8s`，$n = 10$）：**
  - *协议边界（`FR` vs `FT Keep All`）：* 在 `v0.1.1` 后设计的二次任务（`u_j = |s_{2j}| - |s_{2j+1}|`，500k-MC **`joint_bayes_500k = 0.5333 ± 0.0007 < 0.55`**）上，**内部层级峰值仅在冻结核心（`FR`）协议下成立**——在**微调协议（`FT`）**下，测试精度一路单调上升至 **`Keep All`**（`Hier_4L` `k_emp_FT = 3`: `[0.516, 0.590, 0.603, 0.628]`；`Hier_5L` `k_emp_FT = 4`: `[0.519, 0.589, 0.629, 0.647, 0.657]`，其中 `Probe-CKA` 落后 `Keep All` **`-2.06%`** [$p=0.039$] 与 **`-2.01%`** [$p=0.00195$]！）。
  - *冻结核心（`FR`）层级任务击败常数 `k = 1`：* 在 `FR` 下，**`Hier_4L_ReLU`**（`src = 93.45%`, `norm_diff = 3.04e-8`）明确达峰于 **`k_emp_FR = 2`**（`[0.516, 0.670, 0.782, 0.581]`, `B3_perp ≈ 0.500`, `FR_LOSO_vs_k1 = +11.22%`, $p = 1.95\times 10^{-3}$）；`Probe-CKA`（`Z = [18.50, 14.68, 8.92]`，中位 **`k* = 2.0`**，`100%` 正交与 `100%` 记忆拒绝，`perm p = 1e-4`）超越 `Keep All` 达 `+15.57%`（$p = 7.81\times 10^{-3}$），而逐种子 `FR_probe_vs_k1 = +6.76%` 未显著（$p = 0.084$，2/10 种子取 `k=3`）。在 **`Hier_5L_ReLU`**（`src = 92.45%`, `norm_diff = 3.27e-8`）上，`FR` 达峰于 **`k_emp_FR = 3`**（`[0.519, 0.640, 0.752, 0.762, 0.570]`）；`Probe-CKA`（`Z = [9.81, 8.44, 4.59, 1.83]`，中位 **`k* = 2.0`**，`100%` 正交 / **`80%`** 记忆拒绝，`perm p = 1e-4`）以 **`+10.64%`（$p = 3.91\times 10^{-3}$）击败常数 `k = 1`**、以 `+11.83%`（$p = 3.91\times 10^{-3}$）击败旧版权重 `Z_core`、以 `+17.67%`（$p = 1.95\times 10^{-3}$）击败 `Keep All`。
  - *修复后 Transformer `Z_core`（`norm_diff <= 4.93e-9`）：* 零过拟合**拉回 Gram** 将 `T2_ContSeq` 升至 **`Z = 4.83, 100% k >= 1, 100%/100% 正交/记忆拒绝`**；词元探针 CKA 将 `T1_Z17` 升至 `Z = 2.68`（`100%/90%` 拒绝；精确 `S_V`-QAP `Z_emb = 2.87 vs 正交 -0.03 vs 记忆 0.22`），逐种子 `k >= 1` 率 `50%`（`< 70%` 严格门槛 $\to$ `V9: PARTIAL`）。

---

### 4.8 训练动力学电影：100% 因果顿悟检测、视觉分岔与去趋势 Char-GPT 涌现（`v0.2.0`：`V5`、`V6`）

![训练动力学电影：100% 因果顿悟检测（V5）、同配方 FMNIST 分岔与严格定向+去趋势 Char-GPT 涌现（V6）](figures/fig9_training_dynamics_movies.png)
*图 9：密集训练动力学电影（`V5` `PARTIAL`、`V6` `CORROBORATED`）。（A–B）电影 #1 $\mathbb{Z}_{17}$ 与 $\mathbb{Z}_{23}$ 顿悟轨迹（`40` 帧，$n=10$ 对）在 **100% 因果在线平台期检测器**（`test_acc` 自提前量严格为 `0.0`）下：`z_core_l2` 因果领先 `test_acc` 达 `+1,536.5`（`10/10`）与 `+1,907.5`（`9/10`）步并击败 `param_l2`（`-10,620 / -3,618`），同时单层对照 `m1_kappa2` 亦因果领先（`+1,745 / +1,356`）而 `m4_E_bend` 滞后（`-1,447 / -2,894`）。（C）电影 #2 同配方真实 Fashion-MNIST ResMLP（`30` 帧含加密早期步 `[0,2,5,10,20,40...]`, $n=5$）：`D_WH` 于第 `40` 步达 `AUROC >= 0.90`（`rho_sum` 第 `120` 步，终值 `1.000`）。（D）电影 #3 Tiny-Shakespeare 2L Char-GPT（`30` 帧，$n=5$，`PPL 76.4 → 6.76`，**严格定向 + 去趋势 `rho_diff` 门控，禁用 `abs(rho)`**）：`attn_qk_E_min`（`ρ = -1.000, ρ_diff = -0.887`）与 `z_core_l2`（`-0.986, -0.517`）经受住去趋势检验，而 `step`、`param_l2` 与 `htsr_alpha_hill` 归零（`D_WH` 作为诊断排除，低探针单帧 `min = 0.859` 如实披露）。*

| 动力学电影（`V5` / `V6`） | 主指标与对照基线 | 严格因果 / 去趋势结果 | 统计显著性与诚实边界 |
| :--- | :--- | :--- | :--- |
| **电影 #1a：$\mathbb{Z}_{17}$ 顿悟**（`[32,64,64,17]`, `wd=1.0`, `10/10` 顿悟 `91.38%`） | **100% 因果在线检测器：** `z_core_l2` vs `test_acc` / `param_l2` / `m1_kappa2` | `test_acc` 自提前量 = **`0.0`**；**`z_core_l2 = +1,536.5`**（`10/10, p = 0.00195`）, `S_struct = +632.5`（`p = 0.016`）；对照：`param_l2 = -10,620`, **`m1_kappa2 = +1,745.0`**（`10/10, p = 0.00195`） | **`z_core_l2` 在 $\mathbb{Z}_{17}$ 与 `m1_kappa2` 持平（`p = 0.438`）**；`m4_E_bend` 滞后（`-1,447`），`Z_align_min` `0/10`，`D_WH` 上升（`+0.472`）；匹配回顾 `q25/q50` `z_core_l2`：`+2,710.5 / +2,803.0`。 |
| **电影 #1b：$\mathbb{Z}_{23}$ 顿悟**（`[44,64,64,23]`, `wd=1.0`, `10/10` 顿悟 `92.64%`） | **100% 因果在线检测器：** `z_core_l2` vs `test_acc` / `param_l2` / `m1_kappa2` | `test_acc` 自提前量 = **`0.0`**；**`z_core_l2 = +1,907.5`**（`9/10, p = 0.00391`，领先 `m1_kappa2` `+403`, **`p = 0.0078`**）；对照：`param_l2 = -3,618`, **`m1_kappa2 = +1,356.0`**（`9/10, p = 0.00391`） | `S_struct = +482.0`（NS），`m4_E_bend = -2,894`，`Z_align_min = -2,412`，`D_WH` 上升（`+0.538`）；匹配回顾 `q25/q50` `z_core_l2`：`+4,078.0 / +3,766.5`（`V5: PARTIAL`）。 |
| **电影 #2：FMNIST ResMLP 分岔**（`30` 帧 `[0,2,5,10,20,40..]`, 匹配 `1800@4e-3`, $n=5$） | `m4_dirichlet_wh` / `res_rho_sum` | **`t_sep(AUROC >= 0.90) = 第 40 步`** / **`第 120 步`**；终值 **`AUROC = 1.000`** | 第 `40` 步时已有 `gen_te = 0.839`（60k 上 `0.34` 轮）与 `mem_tr = 0.438`（2k 上 `10.24` 轮——显式 `30×` 样本/轮次比）。 |
| **电影 #3：Shakespeare Char-GPT 涌现**（`30` 帧，$n=5$，`PPL 76.41 → 6.76`） | **严格定向 + 去趋势（`rho_diff`）门控**（`6` 项定向指标；排除 `D_WH`/`qk_s4`） | **`attn_qk_E_min`**（`ρ = -1.000, ρ_diff = -0.887, p_diff = 1.45e-10`）与 **`z_core_l2`**（`ρ = -0.986, ρ_diff = -0.517, p_diff = 0.0041`）通过！ | 去趋势后对照归零：`step`（`ρ_diff = -0.098, p = 0.612`）、`param_l2`（`+0.109, p = 0.574`）、`htsr_alpha_hill`（`+0.025, p = 0.897`）；4/6 定向指标未过（`S_trf -0.479 [p_diff=0.413]`, `VO_E +0.582`, `FFN_Pi +0.184`, `FFN_Q +0.264`）；单帧 `n_probes=64` float32 `min_D_WH = 0.859`（均值 `>= 1.0`）。 |

*关于 `V5`（`PARTIAL`, `113.8s`）的方法学说明：* 以 **100% 因果在线平台期检测器**（仅使用前 4 个满足 `train >= 0.99, test < 0.25` 的历史连续帧估计平台均值与标准差，并在其后首次连续 2 帧按预声明方向越过 $3\sigma_{\text{eff}}$ 时触发——确保 `test_acc` 自提前量严格为 `0.0`）替代回顾性 `m_final` 阈值后，真实的物理图景远较回顾阈值敏锐：多实例 `z_core_l2` 在两任务上均真正因果领先 `test_acc`（`10/10` 与 `9/10`），但单层 `m1_kappa2` *同样*因果领先（`+1,745 / +1,356`），而 `m4_E_bend` 与 `m3_Z_align_min` 在因果检测下反而滞后（`m3_Z_align_min` 在匹配回顾 `q50/q50` 下亦不显著，$p = 0.242$）。

---

### 4.9 超小到中等宽度相图、多输出 $O(M d^2)$ 可扩展性与安全闭环（`v0.2.0`：`V7`、`V8`、`V10`）

![宽度相图（d = 8..256）与多输出 O(M d^2) Hutch++ / 分批 VJP 可扩展性（d = 32..1024）](figures/fig10_width_phase_diagram_and_scalability.png)
*图 10：宽度相图（`V7` `REFUTED`）与多输出 $O(M d^2)$ 可扩展性（`V8` `PARTIAL`）。（A）受控叠加（$K \in \{16, 32, 64\}, d \in \{8..256\}$）：形状匹配的 `elem_shuf`（`0.718 / 0.682 / 0.645`）与 `row_shuf`（`0.710 / 0.685 / 0.646`）对照精准复现与 `kappa2 / wishart_null`（`0.713 / 0.679 / 0.644`）完全一致的 `d = K` V 形低谷，证得方阵 MP 分母曲率机制。（B）真实 Fashion-MNIST MLP 宽度扫描（$d=8..256$）：第 2 层 $\kappa_2$ 升至 `12.34`，**`HTSR alpha_Hill Pi_1` 恒等于 `0.5000`**，近线性 `F_NL < 0.4044` 驱动 `S_struct` `Pi_1` 反转（`0.292 → 0.000`；完好 `9.5e-9 → 5.8e-11`；`m3_Z_align_min = 1.000`）。（C）真实 Tiny-Shakespeare Char-GPT 宽度扫描（$d=16..128$）：`S_struct_trf` 随 `val_ppl` 下降（`10.03 → 5.51`）攀升至 `0.386 → 0.990 → 0.934`（`min_D_WH = 1.410 >= 1.0`）。（D）RTX 4080 与 CPU 多输出（`d_out = 64, K = 16`）与标量（`d_out = 1`）基准（$d = 32..1024$）：`d = 512` `31.7 ms (50.9 MB)`、`d = 1024` `66.6 ms (116.1 MB)`，直至 `d = 512` 的 Hutch++ 误差 `<= 2.31%`，多输出 VJP 最大平均误差 `8.82%`（`F_NL`），CPU 斜率 `1.15–1.21`，全部 6 组 `D_WH` 自助法 95% 置信区间下界 `>= 1.0`。*

1. **宽度相图（`V7`，`REFUTED`，`350.3s`）：**
   - *受控叠加与分母曲率对照（`V7-A`, $K \in \{16, 32, 64\}, d \in \{8..256\}$）：* 由于训练后的解码器 $W_{\text{dec}} \in \mathbb{R}^{K \times d}$ 维持近乎平坦的各向同性谱（`kappa2_mean ≈ 1.26–1.46`，仅在 $d = K$ 处微幅达峰：`1.460 / 1.376 / 1.297`），而方阵纵横比 Marchenko–Pastur 分母在**全部三种零分布**中均于 $d = K$ 剧烈尖峰至 `~2.0`——解析 Wishart（`2.047 / 2.027 / 2.015`）、元素级洗牌 `W_dec`（`2.035 / 2.018 / 2.012`）与行级洗牌 `W_dec`（`2.057 / 2.008 / 2.006`）——将 `kappa2` 除以这三者中的任意一个均产生**完全相同的 $d = K$ V 形比值低谷**（`Wishart: 0.713 / 0.679 / 0.644`，`elem_shuf: 0.718 / 0.682 / 0.645`，`row_shuf: 0.710 / 0.685 / 0.646`，且 `d_c = [8, 8, 8]`、`K=64` `elem_shuf` 在 `d < K vs d > K` 处反转至 `AUROC = 0.245`）！这诚实证实了 V 形 `d = K` 比值凹谷由**方阵 MP 分母曲率**主导，而非独立的单调叠加相界。
   - *真实数据宽度相变与精确 HTSR 盲视（`V7-B/C`）：* 在真实 Fashion-MNIST MLP（$d = 8..256$）上，测试精度由 `82.2% → 88.5%`，第 2 层 $\kappa_2$ 单调扩张 **`1.654 → 2.452 → 3.523 → 5.246 → 8.443 → 12.339`**，且 **`HTSR alpha_Hill Pi_1` 跨全部 6 个宽度恒等于 `0.5000`**（数值精确验证其置换不变性）。同时，因 Fashion-MNIST 主体近线性（$\mathcal{D}_{\text{WH}} = 1.40$，完好 $\mathcal{F}_{\text{NL}} < 0.4044$），完好 `S_struct` 为 `9.5e-9..5.8e-11` 且 `Pi_1` 上 `S_struct` **反转**（`0.292 → 0.000`），而 `m3_Z_align_min = 1.000`，再次确立凡遇 $\mathcal{F}_{\text{NL}} \le \mu_{\mathcal{F}}^{\text{null}}$ 应改用 `m3_Z_align_min` 的实践准则。在非线性 Tiny-Shakespeare Char-GPT（$d = 16, 32, 64, 128$）上，`val_ppl` 降至 `10.03 → 7.67 → 6.06 → 5.51`，`S_struct_trf` 攀升 `0.386 → 0.958 → 0.990 → 0.934`，`head_sharp` 攀升 `0.286 → 0.632`，且每次运行均满足 **`min_D_WH = 1.410 >= 1.0`**（HTSR $\hat{\alpha}_{\text{Hill}}$ 滞留 `1.99 → 1.88`）。
2. **多输出 $O(M d^2)$ 可扩展性（`V8`，`PARTIAL`，`3.2s`）：**
   - *诚实多输出近似误差（`d_out = 64, K = 16`, `output_exact = False`, 5 种子对照精确 `compute_m4_module`）：* 标量 `d_out = 1`（`output_exact = True`）的 `0.0000%` 仅属精确自动微分健全性检验；在真实多输出随机 Stiefel VJP（`K = 16 < d_out = 64`）下，平均相对误差分别为 **`D_WH` `1.22%–2.66%`**、**`E_bend` `2.16%–5.48%`**、**`r_bend` `3.38%–5.03%`** 与 **`F_NL` `5.03%–8.82%`**（在 `d = 128` 处达 `8.82%`，超过 `< 5%` 严格门槛 $\to$ `V8: PARTIAL`）。直至 `d = 512` 对照精确 Gram $\kappa_2$ 的毕达哥拉斯 Hutch++ 相对误差保持在 **`0.12%`（`d=32`）、`0.07%`（`64`）、`1.22%`（`128`）、`2.31%`（`256`）与 `1.29%`（`512`）**（最大 `2.31% < 5%`）。
   - *真实耗时、双对数斜率与自助法置信区间：* 在 RTX 4080（`float32`, `n_probes = 256, K = 16`）上，多输出 `d_out = 64` 耗时为 `16.6 ms`（`d=32`）、`20.0 ms`（`128`）、**`19.5 ms (32.2 MB)`（`256`）**、**`31.7 ms (50.9 MB)`（`512`）** 与 **`66.6 ms (116.1 MB)`（`1024`）**（标量 `d_out = 1`：`256/512/1024` 对应 `10.5 / 16.7 / 30.8 ms`）。GPU 双对数斜率（`128 → 1024`: 标量 `0.72` / 多输出 `0.59`）受固定 CUDA 核函数启动延迟主导，而**计算受限的 CPU 基准（`d = 32..512`, `2.9–20.5 ms`）斜率为 `1.15`（标量）与 `1.21`（多输出）**。跨全部 6 宽度（`d = 32..1024`），**全部 6 组多输出 `D_WH` 95% 自助法置信区间下界严格 `>= 1.0`**（`d = 1024`：`mean = 1.271, 95% CI = [1.251, 1.294]`）。
3. **历史遗留与安全闭环（`V10`，`CORROBORATED`，`14.3s`）：** `match_all_parameter_norms` 跨全部 5 架构验证 `max_rel_diff <= 5.19e-9`（`SmallMLP 1.43e-9`, `SmallResMLP 5.19e-9`, `SmallTransformer 2.69e-9`, `SmallViT 1.60e-9`, `SmallCharGPT 2.05e-9`），纯 CPU 冒烟测试（`CUDA_VISIBLE_DEVICES=-1`）`ok = True`，且 **全部 5 项安全 `weights_only=True` CLI 检验**（`diagnose`, `compare`, `benchmark --d-out 64`, `resmlp --n-rot 0` 闭环失效返回 `S_struct = None`, `chargpt --fast`）均返回 `rc = 0` 且输出合法 JSON。

---

## 5. 局限性与开放问题

1. **命题 4 天花板：** 缺乏数据或多实例锚定时，单检查点诊断无法突破 $W_1 \mapsto W_1 R$ 输入基旋转不变性。
2. **`S_struct`、`S_struct_res` 与 `S_struct_trf` 的清晰适用边界（`V1`、`V2`、`V4`、`V7`）：**（i）在近线性 MLP 任务（$\mathcal{F}_{\text{NL}} \le \mu_{\mathcal{F}}^{\text{null}}$，如 Fashion-MNIST PCA-32 $\mathcal{D}_{\text{WH}} = 1.40$）上，`S_struct` 的折叠支柱 `p_fold` 将完好模型评为 $\approx 0$ 并在 `Pi_1` 反转（`0.292 → 0.000`；须改用 `m3_Z_align_min = 1.000` 与 `D_WH = 1.000`！）；（ii）`S_struct_res` 与 `S_struct_trf` 严格属于**全局非随机性评分**（`vs Rand = 1.000`），并非单层 Transformer 手术检测器（`T1/T2` 汇总池 `0.605 / 0.6275`）、真实视觉记忆器检测器（`0.94–0.997`，部分噪声 `0.080`）或固定宽度 Char-GPT 排序器（`ρ = -0.168`）。
3. **残差与因果单头边界（`V1`、`V2`、`V4`）：** 尽管定理 4b 闭环了 ResMLP 与 `T2_ContSeq` 记忆器反转（`1.000`）并显著抬升 `T1_Z17` 主指标（`0.870 / 0.970`），因果掩码与多头冗余仍限制了 Tiny-Shakespeare Char-GPT（`HeadQK = 0.665 < 0.75`）与 `T2_ContSeq`（`0.820 < 0.85`）、CIFAR-10 ViT `HeadVO / FFN_Pi`（`0.703 / 0.680`）、`T2` `FFN_Pi/Q`（`0.490 / 0.580`），以及 `17.5×` WD 差下的 `T1` `D_WH = 0.130`。
4. **高类别文本 LoRA 的领域依赖谱离散度（`V3`）：** 在 65 类字符级文本 LoRA 上，即便面对收敛至 `0.971–0.985` 的记忆器，`delta_kappa2_null`（`0.000`）与 `|Z_base|`（`0.000–0.083`）仍在健康 vs 记忆器上反转，而 `eta_F`（`1.000`）、同秩频谱替身 `|Z_base|`（`1.000`）与视觉/文本正交 `C_LoRA_subspace`（`1.000`）跨全部 6 单元成立。
5. **动力学与分层重置的协议与基线边界（`V5`、`V8`、`V9`）：** 在 100% 因果在线顿悟检测器（`V5`）下，单层 `m1_kappa2` 亦因果领先 `test_acc`（`+1,745 / +1,356`）并在 $\mathbb{Z}_{17}$ 与 `z_core_l2` 持平；在 `V9` 中，层级内部 $k^*$ 峰值**仅在冻结核心（`FR`）下成立**，**微调协议（`FT`）单调达峰于 `Keep All`**，且 `T1_Z17` `k >= 1` 仍为 `50%`；在 `V8` 中，随机多输出 `F_NL` 误差在 `K = 16 < d_out = 64` 时达 `8.82%`（追求 `< 5%` 需增大 $K$）；有限 `n_rot` MC `p_rot` 在隐层 $P_\ell$ 下伴随种子抖动（G10）。
6. **子空间条件与十亿参数尺度：** 纯权重 `C_core_layer1` 仍需 $U_0^\perp \neq \emptyset$（`C2`）；尽管 `V8` 已将多输出诊断扩展至 $d = 1024$（`66.6 ms`），将无数据诊断延伸至十亿参数级大语言模型与基础模型 LoRA 生态仍有待探索。

---

## 6. 复现性与开源软件可用性

全部算子、诊断工具、LoRA 规范商、$O(M d^2)$ 可扩展估计器、手术扰动、重置工具与 CLI 入口均随 `small_matrix_rmt` **v0.2.0** 发布（`src/small_matrix_rmt/`，`tests/test_suite.py` 共 **36 项单元测试全部通过**；默认 `weights_only=True` 的安全 CLI `small-matrix-rmt diagnose | compare | benchmark`，默认通过 `state_dict` + `--config` 加载检查点，仅对受信任 pickle `nn.Module` 需显式传入 `--unsafe-pickle`）。
- **阶段三（`9/9` 判据与严格定向/基线重分析）：** 由 `python experiments/run_all.py` 与 `python experiments/reanalyze_signed_and_baselines.py` 端到端复现（`figures/fig1–6` 由 `python scripts/generate_figures.py` 生成；归档阶段三 JSON 记录自 `v0.1.0`）。
- **`v0.2.0` 真实数据、LoRA、动力学、宽度相图与闭环（`V1–V10`）：** 由 `python experiments/v2/run_v2_all.py --run` 端到端复现（RTX 4080 耗时 `4183.0s`；省略 `--run` 仅重新汇总 `results/v2/*.json`），`figures/fig7–10` 由 `python scripts/generate_v2_figures.py` 重绘。
- **阶段二（`P1–P6d`）：** 移植脚本随附于 `experiments/stage2/`（已通过 `python experiments/stage2/run_stage2.py --check` 编译/导入验证）并附归档基线总账 `results/stage2_baseline_scorecard.json`。
- **审计与预注册范围说明：** `v0.2.0`（`V1–V10`）全部预注册均在执行前自证记录于仓库历史中（非外部第三方时间戳登记），[AUDIT_LOG.md](AUDIT_LOG.md) 中记录的全部发布前检验均为**AI 辅助的独立对抗式审计**（非传统人工同行评审），并配套完整可复现原始 JSON 与自动化单元测试/CLI 验证。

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

### A.11 定理 3f 证明（LoRA $GL(r)$ 变分最优性与精确 Wishart 乘积均值比零分布）
1. *变分最优性、简并奇异值模正交唯一性与 QR-SVD 精确性：* 对任意分解 $\Delta W = \widetilde{B}\widetilde{A}$（$\widetilde{B} = s B G^{-1} \in \mathbb{R}^{m\times r}, \widetilde{A} = G A \in \mathbb{R}^{r\times n}$），由 von Neumann 迹不等式与均值不等式得
   $$
   \frac{1}{2}\big(\|\widetilde{B}\|_F^2 + \|\widetilde{A}\|_F^2\big) \ge \|\widetilde{B}\|_F \|\widetilde{A}\|_F \ge \sum_{i=1}^r \sigma_i(\widetilde{B})\sigma_i(\widetilde{A}) \ge \sum_{i=1}^r \sigma_i(\widetilde{B}\widetilde{A}) = \|\Delta W\|_*.
   $$
   取紧凑 QR 分解 $B = Q_B R_B, A^\top = Q_A R_A$ 及秩-$r$ SVD $s R_B R_A^\top = U_r \Sigma_r V_r^\top$，则 $\Delta W = (Q_B U_r)\Sigma_r(Q_A V_r)^\top$，故 $\overline{B} = Q_B U_r \Sigma_r^{1/2}, \overline{A} = \Sigma_r^{1/2} V_r^\top Q_A^\top$ 精确取等 $\frac{1}{2}(\|\overline{B}\|_F^2 + \|\overline{A}\|_F^2) = \|\Delta W\|_*$，满足 $\|\overline{B}\|_F = \|\overline{A}\|_F = \sqrt{\|\Delta W\|_*}$，奇异值 $\sqrt{\sigma_i(\Delta W)}$ 对全部 $G \in GL(r)$ 严格不变。与标准 SVD 相同，平衡因子对 $(\overline{B}, \overline{A})$ 在同步符号翻转与简并（相等）奇异值特征子空间内的块正交 $O(r)$ 混合下唯一，而 $\Delta W$ 的全部谱与 Grassmann 不变量严格唯一且按构造满足 $GL(r)$ 不变性。
2. *精确有限维 $(m, n, r)$ Wishart 乘积均值比零分布与 Jensen 间隙：* 设 $B_{ik}, A_{kj} \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1)$，独立地 $W_B = B^\top B \sim \mathcal{W}_r(m, I_r), W_A = A A^\top \sim \mathcal{W}_r(n, I_r)$。记 $W_B = \sum_{s=1}^m x_s x_s^\top$（$x_s \stackrel{\text{iid}}{\sim} \mathcal{N}(0, I_r)$），对任意确定性对称矩阵 $M \in \mathbb{R}^{r\times r}$，高斯四阶矩恒等式给出 $\mathbb{E}[\operatorname{Tr}((W_B M)^2)] = m(m+1)\operatorname{Tr}(M^2) + m(\operatorname{Tr} M)^2$ 与 $\mathbb{E}[(\operatorname{Tr}(W_B M))^2] = m^2(\operatorname{Tr} M)^2 + 2m\operatorname{Tr}(M^2)$。条件于 $M = W_A$ 并对 $W_A \sim \mathcal{W}_r(n, I_r)$ 取期望（利用 $\mathbb{E}[\operatorname{Tr}(W_A^2)] = nr(n+r+1)$ 与 $\mathbb{E}[(\operatorname{Tr} W_A)^2] = nr(nr+2)$）得
   $$
   \mathbb{E}\!\left[\operatorname{Tr}\!\big(((BA)^\top BA)^2\big)\right] = \mathbb{E}\!\left[\operatorname{Tr}\!\big((W_B W_A)^2\big)\right] = mnr\big[mn + (m+n)(r+1) + r + 3\big], \qquad \mathbb{E}\!\left[(\|BA\|_F^2)^2\right] = mnr\big[mnr + 2(m+n+r+1)\big].
   $$
   将 $r\cdot \mathbb{E}[\operatorname{Tr}(((BA)^\top BA)^2)]$ 除以 $\mathbb{E}[(\|BA\|_F^2)^2]$ 精确消去 $mnr$，即得精确**均值比**零分布 $\kappa_2^{\text{LoRA-null}}(m, n, r)$。因 $\operatorname{Var}(\|BA\|_F^2) / (\mathbb{E}[\|BA\|_F^2])^2 = 2(m+n+r+1)/(mnr) = O(1/(mnr))$，均值比与比值期望 $\mathbb{E}[\kappa_2^{(r)}(BA)]$ 之间存在 $O(1/(mnr))$ 的 Jensen 间隙；此外，该独立同分布高斯基线仅作各向同性解析参照，并不刻画零初始化 $B$ 训练后 LoRA 更新的动力学分布（这正是 `V3` 引入同秩频谱替身检验的动机）。$\square$

### A.12 定理 4b 证明（总体 Wiener–Hermite Dirichlet 粗糙度与输入锚定协变性）
1. *总体 Dirichlet 粗糙度恒等式与有限样本 $M$ 抽样方差：* 设 $f_\theta(z) = \sum_{k=0}^\infty f_k(z)$ 为 $f_\theta \in W^{1,2}(\gamma; \mathbb{R}^{d_{\text{out}}})$ 的正交 Wiener–Hermite 分解，其中 $f_k$ 为 Ornstein–Uhlenbeck 生成元 $\mathcal{L} = \Delta - z\cdot \nabla$ 的本征函数（$\mathcal{L} f_k = -k f_k$）。由高斯分部积分（$\mathcal{L}$ 的 Dirichlet 型）得
   $$
   \mathbb{E}_\gamma\!\left[\|\nabla_z f_\theta(z)\|_F^2\right] = \langle -\mathcal{L} f_\theta, f_\theta \rangle_{L^2(\gamma)} = \sum_{k=1}^\infty k\,\|f_k\|_{L^2(\gamma)}^2, \qquad \operatorname{Tr}\!\big(\operatorname{Cov}_\gamma(f_\theta)\big) = \sum_{k=1}^\infty \|f_k\|_{L^2(\gamma)}^2,
   $$
   故得精确**总体**下界 $\mathcal{D}_{\text{WH}}(f_\theta) = \sum_{k\ge 1} k\|f_k\|^2 / \sum_{k\ge 1}\|f_k\|^2 \ge 1$，取等当且仅当对所有 $k \ge 2$ 有 $\|f_k\| = 0$。缩放 $f_\theta \mapsto c f_\theta$ 精确消去 $c^2$，所有保持 $f_\theta$ 不变的函数规范群均保持 $\mathcal{D}_{\text{WH}}$ 严格不变。在 $M$ 个高斯探针的有限样本蒙特卡洛估计中，比值 $\widehat{\mathcal{D}}_{\text{WH}}$ 带有 $O(M^{-1/2})$ 抽样波动，在孤立低 $M$ 单帧上可能略低于 $1.0$（如 `V6-M3` 某 `M = 64` float32 单帧为 `0.859`），而自助法 95% 置信区间下界严格保持 $\ge 1.0$（`V8`）。
2. *输入锚定 $O(d_{\text{model}})$ 协变性：* 在 $Q_{\text{res}} \in O(d_{\text{model}})$ 下，$\widetilde{A}_{\text{in}} = Q_{\text{res}} A_{\text{in}}$ 且 $\widetilde{P}_{\text{pos}} = P_{\text{pos}} Q_{\text{res}}^\top$，故对任意探针 $Z \in \mathbb{R}^{T\times d_{\text{probe}}}$ 有 $\widetilde{H}^{(0)}(Z) = Z\widetilde{A}_{\text{in}}^\top + \widetilde{P}_{\text{pos}} = H^{(0)}(Z) Q_{\text{res}}^\top$。由定理 3d 归纳，全部中间残差状态协变变换 $\widetilde{H}^{(\ell)}(Z) = H^{(\ell)}(Z) Q_{\text{res}}^\top$，从而全部输出 $y(Z)$、雅可比 $\nabla_Z y(Z)$、注意力权重 $\alpha^{(\ell,h)}(Z)$ 与残差能量比 $\rho(\ell)$ 严格不变。$\square$

### A.13 单头双线性范数坍缩恒等式证明（期望意义，规范平衡坐标）
固定处于**规范平衡坐标**（定理 3d：$G_Q = W_Q W_Q^\top \approx G_K = W_K W_K^\top$；需注意任意 $GL(d_h)$ 重缩放可在不改变 $M_{QK}$ 的前提下任意改变 $\|W_Q\|_F \|W_K\|_F$）下的头矩阵 $W_Q, W_K \in \mathbb{R}^{d_h \times d_{\text{model}}}$，令 $Q_h \sim \operatorname{Haar}(O(d_h))$ 旋转 $W_Q \mapsto Q_h W_Q$。则 $\|M_{QK}(Q_h)\|_F^2 = \operatorname{Tr}(Q_h^\top G_K Q_h G_Q)$。由定理 3e 一阶 Haar 矩恒等式 $\mathbb{E}_{Q_h}[Q_h^\top G_K Q_h] = \frac{\operatorname{Tr}(G_K)}{d_h} I_{d_h}$ 得
$$
\mathbb{E}_{Q_h}\!\left[\|M_{QK}(Q_h)\|_F^2\right] = \frac{\operatorname{Tr}(G_Q)\operatorname{Tr}(G_K)}{d_h} = \frac{\|W_Q\|_F^2 \|W_K\|_F^2}{d_h},
$$
而对已训练且规范平衡、有效秩 $r_{\text{eff}} \ll d_h$ 的对齐头（$G_Q \approx G_K$），$\|M_{QK}\|_F^2 = \operatorname{Tr}(G_Q G_K) \approx \frac{1}{r_{\text{eff}}}\|W_Q\|_F^2 \|W_K\|_F^2 \gg \frac{1}{d_h}\|W_Q\|_F^2 \|W_K\|_F^2$。因此单头 Haar 旋转在保持单矩阵范数 $\|W_Q\|_F, \|W_K\|_F$ 不变的同时，**在期望意义下**令 $\|M_{QK}\|_F^2$ 坍缩约 $d_h / r_{\text{eff}}$ 倍（$\sum \sigma_i^4$ 衰减更剧烈）；对偶恒等式对 $M_{VO}(Q_h) = W_O Q_h^\top W_V$ 同样精确成立。$\square$

### A.14 毕达哥拉斯 Hutch++ 对 $\operatorname{Tr}(A^2)$ 的无偏性与同预算方差标度证明
设 $A = A^\top \in \mathbb{R}^{d\times d}$，由独立素描 $S$ 构造的标准正交矩阵 $Q \in \mathbb{R}^{d\times k_s}$（$Q^\top Q = I_{k_s}$）独立于满足 $\mathbb{E}[g_j g_j^\top] = I_d$ 的残差探针 $g_1, \dots, g_{k_g}$。令 $P = Q Q^\top, P_\perp = I_d - P$，由正交性 $P P_\perp = 0$ 与 $P + P_\perp = I_d$ 得
$$
\operatorname{Tr}(A^2) = \operatorname{Tr}\!\big(A(P + P_\perp)A\big) = \|AQ\|_F^2 + \operatorname{Tr}\!\big((A P_\perp)^\top (A P_\perp)\big).
$$
条件于 $Q$（即 $P_\perp$），每个残差探针满足 $\mathbb{E}[\|A P_\perp g_j\|_2^2 \mid Q] = \operatorname{Tr}((A P_\perp)^\top (A P_\perp)\mathbb{E}[g_j g_j^\top]) = \|A P_\perp\|_F^2$。对 $j = 1\dots k_g$ 取平均再取全期望即得 $\mathbb{E}[\widehat{\operatorname{Tr}}(A^2)] = \operatorname{Tr}(A^2)$ 严格无偏。在**相同矩阵–向量乘法查询预算** $m = O(k_s + k_g)$（如 $k_s = \lfloor m/3 \rfloor, k_g = m - k_s$）下，朴素 Hutchinson 估计半正定迹 $\operatorname{Tr}(B)$（$B = A^2$）的方差为 $O(1/m)$（相对误差 $O(1/\sqrt{m})$），而 Hutch++ 方差缩减分解达到 $O(1/m^2)$ 方差（相对误差 $O(1/m)$；Meyer et al., 2021）——本文将其具体实现为面向 $\operatorname{Tr}(A^2) = \|A\|_F^2$ 的单遍毕达哥拉斯分解，条件方差随 $\|A P_\perp\|_F^4 / k_g$ 标度，只要 $Q$ 捕获 $A$ 的主导奇异子空间即严格优于朴素 Hutchinson。$\square$

---

## 7. 参考文献

*（全部 49 篇文献均在正文中实际引用，与英文版 `PAPER.md` 一一对应，零未验证引用。）*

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
42. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT).* ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
43. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
44. Hutchinson, M. F. (1990). *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines.* Communications in Statistics — Simulation and Computation, 19(2):433–450.
45. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images (CIFAR-10).* Technical Report, University of Toronto.
46. Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). *Hutch++: Optimal Stochastic Trace Estimation.* SOSA 2021, pp. 142–155. [arXiv:2010.09649](https://arxiv.org/abs/2010.09649)
47. Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability.* ICLR 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
48. Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
49. Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization (RMSNorm).* NeurIPS 2019. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
