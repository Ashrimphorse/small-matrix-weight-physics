# 小矩阵权重物理学（`small_matrix_rmt`）

[![Version: 0.2.0](https://img.shields.io/badge/version-0.2.0-teal.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-green.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](pyproject.toml)
[![Domain-Neutral](https://img.shields.io/badge/Scope-100%25%20Domain--Neutral%20Deep%20Learning%20Physics-purple.svg)](PAPER_ZH.md)

**为什么微小神经网络压得越聪明，传统权重体检反而越觉得它是白噪声？——以及如何在完全不用数据的情况下，检测权重、LoRA 适配器、顿悟轨迹与多层迁移边界。**

> **文档导航：** [英文论文 (`PAPER.md`)](PAPER.md) · [中文完整论文 (`PAPER_ZH.md`)](PAPER_ZH.md) · [英文主页 (`README.md`)](README.md) · [透明预注册审计与证伪总账 (`AUDIT_LOG.md`)](AUDIT_LOG.md)
> **配套子项目：** [事后概念提取与权重空间叠加组合（`projects/posthoc-concept-extraction/`，`concept-extraction-v0.1.0`）](projects/posthoc-concept-extraction/README_ZH.md) · [概念实例化与可逆闭环理论（`projects/concept-instantiation-theory/`，`concept-instantiation-v0.1.0`）](projects/concept-instantiation-theory/README_ZH.md) — 独立 MIT 包、经审计证明与透明证伪总账（无 `small_matrix_rmt` 运行时依赖）。

> [!NOTE]
> **署名与范围声明（Attribution / Scope）：** 本项目的核心猜想与结构设计由人类作者提出；数学证明、实验代码与审计日志在 AI 辅助下生成，并全部公开以供独立复现。作者无法独立逐行解释每一条证明步骤，欢迎读者通过本仓库提供的脚本与 [`AUDIT_LOG.md`](AUDIT_LOG.md) 自行检验。本仓库是对一次“AI 辅助：猜想 → 证明 → 实验 → 对抗审计”研究流程的公开记录，不代表经过传统同行评议的正确性背书。

---

## 5 秒看懂：这个项目和你有什么关系？

经典的单层权重体检指标（如 HTSR / WeightWatcher）默认网络层足够宽、每个方向只存一个特征，因而期待看到重尾奇异值尖峰。但在微型权重矩阵（`16×16`、`32×32` 或低秩 LoRA 适配器 `r ∈ {8, 16, 32}`）里，把更多特征塞进更少的维度反而会把奇异值**压平**成类似随机白噪声的分布——与此同时，打乱跨层连线或破坏单个注意力头会让准确率直接崩塌，而单层谱却纹丝不动。

**`small_matrix_rmt v0.2.0` 能直接帮你做什么：**

| 适用人群 / 场景 | 你能直接获得什么 |
| :--- | :--- |
| **无数据模型与 LoRA 适配器体检（`diagnose`, `lora`）** | 经 $O(M d^2)$ Hutch++ 与批量 VJP 引擎，在 **`d = 1024` 上仅需 `30.8 ms`（标量）/ `66.6 ms`（多输出 `d_out=64, K=16`）**即可零数据检测 PyTorch MLP、Pre-RMSNorm ResMLP、`SmallViT`、`SmallCharGPT`、`nn.TransformerEncoder` 及 PEFT/自定义 **LoRA 适配器**（按构造 $GL(r)$ 检验 `<= 9.41e-14`；同秩频谱替身 `|Z_base| = 1.000`）——分离同配方随机标签记忆器（全部 6/6 Fashion-MNIST & CIFAR-10 单元 + Tiny-Shakespeare Char-GPT 上 `D_WH = 1.000`）与部分标签噪声（`0/20/40%`，`D_WH` Spearman `+0.718`）。 |
| **因果顿悟预警与多层重置门控（`compare`）** | 模加法顿悟上的 **100% 因果**在线平台期检测（`z_core_l2` 在 $\mathbb{Z}_{17}$ / $\mathbb{Z}_{23}$ 上因果领先 `test_acc` 达 `+1,536.5` / `+1,907.5` 步，`test_acc` 自提前量严格为 `0.0`；需注意单层 `m1_kappa2` 亦因果领先 `+1,745` / `+1,356` 步）、真实视觉记忆器在第 `40` 步分叉（`D_WH = 1.000`），以及无数据 `Probe-CKA` 门控（在**冻结核心** `Hier_5L` 迁移上超越常数 `k=1` 达 `+10.6%` 并拒绝 **`80–100%`** 负对照；微调协议 `FT` 单调达峰于 `Keep All`）。 |
| **零粉饰、预注册的深度学习物理（`V1–V10` + CLI）** | 跨越合成基准与真实视觉/文本/LoRA 的 **29 项预注册判据**严格按预声明定向符号计分（**`5 CORROBORATED`、`1 OUTCOME A`、`11 PARTIAL`、`12 REFUTED`**——每一处否决触发与适用边界均如实载于 [`AUDIT_LOG.md`](AUDIT_LOG.md)），配套支持 CUDA 与 CPU 且默认 `weights_only=True` 的安全 `small-matrix-rmt` 命令行工具。 |

![v0.2.0 真实视觉、真实文本与真实 LoRA 诊断结果](figures/fig7_real_data_and_lora.png)

*在真实 Fashion-MNIST、CIFAR-10、Tiny-Shakespeare 2 层 Char-GPT 与秩 `8/16/32` LoRA 适配器（`V1–V3`）上，严格匹配配方的单一主指标分离随机标签记忆器（全部 6 个视觉单元与 Char-GPT 上 `D_WH = 1.000`），追踪 0/20/40% 部分标签噪声（`D_WH 2.51 → 4.02 → 4.05`，$\rho = +0.718$），在 100% 类不交 Fashion-MNIST 类别间实现概念迁移（`+3.4%`，Bonferroni-3 $p = 0.041$），分离同秩频谱替身（`|Z_base| = 1.000`，6/6）与视觉/文本正交 LoRA 适配器（`C_LoRA_subspace = 1.000`，6/6），同时坦诚呈现失败项（`Char-GPT HeadQK = 0.665`、`CIFAR-10 ViT VO = 0.703`、`V2` 梯队 `S_struct_trf ρ = -0.168`、`Text LoRA dk2 = 0.000`）。*

---

## 30 秒安装与上手

需 Python `3.9+` 与 `setuptools>=77.0.3`（PEP 639 许可证元数据），原生支持 **CUDA 与 CPU**：

```bash
pip install -e .
# 可选：安装 matplotlib 以运行 scripts/generate_figures.py 与 scripts/generate_v2_figures.py
pip install -e ".[figures]"
```

```python
import torch
import torch.nn as nn
import small_matrix_rmt as smr

torch.manual_seed(0)

# 1. 面向 MLP、ResMLP 与 Transformer 的 O(d) 不变诊断（v0.2.0）
resmlp = smr.SmallResMLP(d_in=32, d_model=32, d_out=10, n_blocks=3, use_final_norm=True)
rdiag = smr.diagnose_model(resmlp, n_probes=256)
print("ResMLP:", {k: round(rdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "res_rho_sum", "m3_dag_Z_comp_rms"]})
# -> ResMLP: {'S_struct': 0.0, 'm4_dirichlet_wh': 1.3019, 'res_rho_sum': 0.3982, 'm3_dag_Z_comp_rms': 1.3691}

gpt = smr.SmallCharGPT(vocab_size=65, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_seq_len=64)
gdiag = smr.diagnose_transformer(gpt, seq_len=8, n_probes=128, n_rot=6, compute_m4=True)
print("CharGPT:", {k: round(gdiag[k], 4) for k in ["S_struct", "m4_dirichlet_wh", "attn_qk_E_min", "attn_vo_E_min"]})
# -> CharGPT: {'S_struct': 0.0002, 'm4_dirichlet_wh': 1.0797, 'attn_qk_E_min': 2.2145, 'attn_vo_E_min': 2.3362}

# 2. 精确 GL(r) 不变的 LoRA 适配器诊断（定理 3f）
lora_layer = smr.LoRALinear(nn.Linear(64, 64, bias=False), rank=8, alpha=16.0)
nn.init.normal_(lora_layer.lora_B, std=0.05)  # 模拟训练后适配器（初始化时 B 为零）
ldiag = smr.diagnose_lora_adapter(lora_layer.lora_B, lora_layer.lora_A, W_base=lora_layer.weight, scaling=lora_layer.scaling)
print("LoRA:", {k: round(ldiag[k], 4) for k in ["kappa2", "kappa2_wishart_null", "norm_ratio", "Z_base_mean"]})
# -> LoRA: {'kappa2': 1.2358, 'kappa2_wishart_null': 1.2733, 'norm_ratio': 0.2851, 'Z_base_mean': 0.5869}
```

**无数据多层可迁移性门控（`Probe-CKA`）与安全 `small-matrix-rmt` 命令行工具**（CUDA / CPU 均可运行；默认 **`torch.load(..., weights_only=True)`** 搭配 `--config` 读取 `state_dict` 检查点——仅对完全受信任的 pickle `nn.Module` 文件显式传入 `--unsafe-pickle`）：

```python
import small_matrix_rmt as smr

m_b1 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
m_b2 = smr.SmallMLP([32, 32, 32, 32, 1], activation="relu", bias=False)
pred = smr.compute_probe_cka_overlap(m_b1, m_b2, n_probes=512, n_null=16)
print({"k_star_pred": pred["k_star_pred"], "z_core": [round(z, 2) for z in pred["z_core_per_layer"]]})
```

```bash
# 内置 CLI（默认 weights_only=True 安全加载；仅对受信任 pickle nn.Module 显式使用 --unsafe-pickle）
small-matrix-rmt benchmark --widths 32 64 128 256 --d-out 64 --device cpu --n-probes 64
small-matrix-rmt diagnose --ckpt state_dict.pt --arch resmlp --config '{"d_in":32,"d_model":32,"d_out":10,"n_blocks":3}' --device auto --json
small-matrix-rmt compare --ckpt-a src_b1.pt --ckpt-b src_b2.pt --arch mlp --config '{"dims":[32,32,32,1]}' --method probe-cka --json
```

---

## 技术细节与完整证据（点击展开）

<details>
<summary><strong>六大定律与 v0.2.0 理论拓展——已证定理、实证定律与证伪边界（点击展开）</strong></summary>

### 为什么需要小矩阵权重物理学？

经典单层权重谱诊断（**HTSR** / **SETOL**）假设宽矩阵（$d \gg 100$）与正交单义特征。在小矩阵区（$d \in \{16, 32\}$）及低秩适配器（$r \in \{8, 16, 32\}$）中，单层谱面临三重失效：（1）多义叠加主动拉平单层奇异值谱；（2）单层谱会被 ReLU $D_\ell$、Transformer $GL(d_h)$ 及 LoRA $GL(r)$ 等价变换任意破坏；（3）跨层置换 $\Pi_\ell$、正交旋转 $Q_\ell$ 与单头打乱摧毁精度却在代数上令单层谱纹丝不动。

`small_matrix_rmt v0.2.0` 提供**架构匹配的精确函数对称商（定理 3a–3f）**、**精确有限维解析零分布**（Wishart、Wishart 乘积均值比、$S_d$-QAP、舒尔引理 Haar-$O(d)$ 组合、Cho–Saul）、**闭环失效的 $O(d_{\text{model}})$ 不变全局非随机性 `S_struct_res/trf` 评分**（在 $O(d)\times GL(d_h)\times S_H\times D_\ell\times \gamma_\ell$ 下精确不变，在有限 `n_rot` 蒙特卡洛隐层 $P_\ell$ 下*按分布*不变）、**Wiener–Hermite 狄利克雷粗糙度 $\mathcal{D}_{\text{WH}}$（定理 4b）**、**逐头最薄弱环节回路诊断**、**无数据 `Probe-CKA` / 拉回 `Z_core` 门控**，以及支持至 $d = 1024$ 的 **$O(M d^2)$ Hutch++ 与批量 VJP 引擎**。

### 六大定律与 v0.2.0 核心进展（严格预声明定向计分）

全部 **29 项预注册判据**（阶段二 10 项 + 阶段三 9 项 + v0.2.0 `V1–V10` 10 项）的精确无粉饰总账为 **`5 CORROBORATED`、`1 OUTCOME A`、`11 PARTIAL`、`12 REFUTED`**（[`AUDIT_LOG.md`](AUDIT_LOG.md)）：

1. **定律 1 —— 叠加–HTSR 平坦化与宽度相图（定理 1a–1b；`P1`, `C1`, `V7`）：** 精确 ETF 衰减 $\operatorname{CV}^2(\eta) = \frac{d-1}{K-1}\operatorname{CV}^2(a)$（当且仅当 $\operatorname{CV}^2(a) = o(K/d)$ 时趋零）与 Wachter 压缩 $\kappa_2(\tau)=2-\tau < 2$。固定 $K=3d$ 稀疏扫描使 $\kappa_2(W_2)$ 单调平坦化（`3.66 → 1.90`, $\rho = +0.970$）而 $R^2$ 上升。`V7`（$d=8\to 256$）中，受控叠加证实 `d = K` 处的亚 Wishart 低谷（`0.713 / 0.679 / 0.644`）被元素级与行级洗牌对照完全复现（`0.710–0.718 / 0.682–0.685 / 0.645–0.646`——方阵 MP 分母曲率效应），`HTSR alpha_Hill Pi_1` 在全部宽度上恒等于 `0.5000`，而近线性真实 Fashion-MNIST MLP（`D_WH = 1.40`, `F_NL < 0.4044`）落于非线性折叠零点 `p_fold` 之下，导致 `S_struct` 在 `Pi_1` 上反转而 `m3_Z_align_min` 仍稳健命中 `1.000`（`V7` `REFUTED`）。
2. **定律 2 —— 1-bit 折叠分岔与暗知识带宽（命题 2a–2b；`P2`, `P3`, `X1`）：** 跨 ReLU、带偏置 ReLU、GELU 与 SiLU，$r_{\text{bend}}$ 从线性到非线性跃升 **$11.4\times\text{--}22.0\times$**（`P2`, `X1` `CORROBORATED`）；同数据 1-bit 蒸馏相对公平调参从零训练仅增 `+0.3–1.1%`（`P3` `REFUTED`）。
3. **定律 3 —— 跨现代架构与 LoRA $GL(r)$ 的函数对称商（定理 3a–3f；`P4`, `X1–X4`, `V3`, `V4`）：** 机器精度规范商覆盖 ReLU/带偏置 ReLU（`< 2.5e-14`）、GELU/SiLU/Tanh（`2.5e-14`）、Pre-RMSNorm/Pre-LN ResMLP（全局 $c$ `< 1e-10`；纯块内 $D_\ell = 2.13\times 10^{-14}$）、多头 Transformer / ViT / Char-GPT（纯 FFN 内 $D_\ell$：`S_trf = 3.44e-15`, `Z_rot <= 2.13e-14`, `m4_E_bend <= 5.14e-12`），以及 **定理 3f LoRA 适配器 $\Delta W = s B A$**（按构造 $GL(r)$ 浮点检验 `9.41e-14`，精确有限维 $(m,n,r)$ Wishart 乘积均值比零分布 $\kappa_2^{\text{LoRA-null}} = \frac{r(mn + (m+n)(r+1) + r + 3)}{mnr + 2(m+n+r+1)}$，同秩频谱替身 `|Z_base| = 1.000` [6/6]，以及跨视觉与文本的 `C_LoRA_subspace = 1.000`；`V3` `CORROBORATED`）。
4. **定律 4 —— 函数粗糙度（$\mathcal{D}_{\text{WH}}$，定理 4b）、逐头最薄弱环节、训练动力学与 $O(M d^2)$ 可扩展性（`C2`, `C3`, `V1`, `V2`, `V4–V6`, `V8`）：**
   - **Wiener–Hermite 狄利克雷粗糙度 $\mathcal{D}_{\text{WH}} \ge 1$（总体界）：** 物理上度量**函数非线性 / 决策边界粗糙度**。在严格匹配的 `(steps, lr, wd, bs)` 下，随机标签记忆器与 20%/40% 部分标签噪声模型形成锯齿状高阶边界（**全部 6/6 真实视觉单元**、**Tiny-Shakespeare Char-GPT**、**ResMLP** 与 **`T2_ContSeq`** 上 `D_WH = 1.000`；部分噪声扫描 `2.51 → 4.02 → 4.05`，$\rho = +0.718$）。反之，从平坦初始化习得丰富非线性傅里叶/句法回路时（`T1_Z17` `0.130`、`V5` 顿悟 `+0.47/+0.54`、`V6-M3`），`D_WH` 会自然上升，因而被**排除**在定向结构健康门控之外。`S_struct_res/trf` 属于全局非随机性评分（`vs Rand = 1.000`），并非单层 Transformer 手术检测器（`T1/T2` 手术池 `0.605 / 0.6275`，`V4` `REFUTED`）或真实视觉记忆器检测器（`0.94–0.997`）。
   - **逐头最薄弱环节诊断：** 预声明主指标 `attn_qk_E_min` 与 `attn_vo_E_min` 将 `T1_Z17`（`0.870 / 0.970`, 配对 $p = 0.00195$；`sharp 0.950`, `s4/out 1.000`）、`T2_ContSeq`（`HeadVO = 0.925`, `HeadQK = 0.820 < 0.85`）与 `Char-GPT HeadVO = 0.880` 显著提升（`V2` 因诚实否决点 `Char-GPT HeadQK = 0.665 < 0.75` 判 `REFUTED`）。
   - **训练动力学电影（`V5` `PARTIAL`, `V6` `CORROBORATED`）：** 在 **100% 因果在线平台期检测器**（`test_acc` 自提前量严格为 `0.0`）下，`z_core_l2` 在 $\mathbb{Z}_{17}$（`+1,536.5`, `10/10`, $p = 0.00195$）与 $\mathbb{Z}_{23}$（`+1,907.5`, `9/10`, $p = 0.00391$）上因果领先 `test_acc` 并在 $\mathbb{Z}_{23}$ 上超越 `m1_kappa2`（$p = 0.0078$），而单层 `m1_kappa2` 亦因果领先（`+1,745 / +1,356`，在 $\mathbb{Z}_{17}$ 上与 `z_core_l2` 持平）。电影 #2（`FMNIST ResMLP`，匹配配方）在第 `40` 步即触达 `D_WH >= 0.90`（`gen_te = 0.839`, `mem_tr = 0.438`, `30×` 样本比）；电影 #3（`Char-GPT`，严格定向 + 一阶差分去趋势门控）中 `attn_qk_E_min`（`rho = -1.000`, `rho_diff = -0.887`, $p < 10^{-3}$）与 `z_core_l2`（`rho = -0.986`, `rho_diff = -0.517`, $p = 0.004$）通过检验，而 `step`/`param_l2`/`alpha_Hill` 在去趋势后全部归零。
   - **$O(M d^2)$ 可扩展性（`V8` `PARTIAL`）：** 多输出 `d_out = 64, K = 16` 在 RTX 4080 上 `d = 512` 耗时 **`31.7 ms (50.9 MB)`**、`d = 1024` 耗时 **`66.6 ms (116.1 MB)`**（标量 `d_out = 1`：`16.7 / 30.8 ms`）；直至 `d = 512` 的 Hutch++ 误差 `<= 2.31%`，多输出 `D_WH` 误差 `1.22%–2.66%`（`F_NL` 在 `d = 128` 处最大平均误差 `8.82%` $\to$ `PARTIAL`），CPU 双对数斜率 `1.15–1.21`，全部 6 组 `D_WH` 自助法 95% 置信区间下界均 `>= 1.0`。
5. **定律 5 与 6 —— 概念提纯、层次 $k^* \ge 2$ 与无数据 `Probe-CKA` 门控（`P6–P7`, `V1`, `V9`, `V10`）：** 在全张量范数匹配（`match_all_parameter_norms <= 5.19e-9`, `V10` `CORROBORATED`）下，`PurifyCore` 在合成基准提升 `+7.5%..+20.8%`，并在**100% 类不交真实 Fashion-MNIST 类别（`{0,1,2,4} → {3:连衣裙, 6:衬衫}`）上实现 `+3.4%`（$p = 0.0137$, Bonferroni-3 $p = 0.0410$，打乱标签 `+0.2%`）**（`V1`）。以**无数据规范网络 `Probe-CKA`**（`< 1e-12` 规范不变）替代原始权重匹配解锁了**冻结核心（`FR`）**下的真正多层 $k^* \ge 2$ 检测：在 `Hier_5L`（`k_emp_FR = 3`）上，`Probe-CKA` 超越常数 `k = 1` 达 **`+10.6%`（$p = 3.91\times 10^{-3}$）**、超越 `Keep All` 达 **`+17.7%`（$p = 1.95\times 10^{-3}$）** 并拒绝 **`80–100%`** 负对照（`100%` 正交、`80%` 记忆；注：**微调协议 `FT` 单调达峰于 `Keep All` `k_emp_FT = 3/4`**，`V9` `PARTIAL`）；修复后的 Transformer 拉回/词元探针 CKA 将 `T2_ContSeq` `Z(1)` 提升至 `4.83`（`100%` 拒绝）并将 `T1_Z17` `Z(1)` 提升至 `2.68`（`100%/90%` 拒绝）。

</details>

<details>
<summary><strong>v0.2.0 预注册总账（V1–V10）与 v0.1.1 归档基准汇总（点击展开）</strong></summary>

### `v0.2.0` 预注册验证总账（`results/v2/v2_master_summary.json` —— `3 CORROBORATED, 4 PARTIAL, 3 REFUTED`）

| 编号 | 基准与预注册检验项 | 严格定向裁决 | 核心实证数值（单一主指标，仅预声明定向符号） | 诚实失败触发与边界 |
| :--- | :--- | :---: | :--- | :--- |
| **`V1`** | 真实视觉（`Fashion-MNIST` & `CIFAR-10` × MLP/ResMLP/ViT、部分噪声、类不交迁移） | **`PARTIAL`** | **6/6 单元 `1.000`** 同配方随机标签记忆主指标 `D_WH (Gen<Mem)`；**60k 部分噪声 `0/20/40%`**：`D_WH 2.51 → 4.02 → 4.05`（`0v40 AUC=1.000`, `ρ=+0.718, p=0.003`）；**100% 类不交 `FMNIST` 迁移（`{0,1,2,4}→{3,6}`）**：主臂 `PurifyCore_k2 = 0.865` vs `Scratch = 0.832`（`+3.4%, p=0.0137, Bonf-3=0.041`，打乱 `+0.2%`）；`Probe-CKA` 拒绝 `10/10` 鞋类与 `10/10` 记忆。 | `CIFAR-10 ViT`（`n_probes=128<3072`）`VO=0.703, FFN_Pi=0.680, FFN_Q S_trf=0.500`；`CIFAR-10 MLP Q1 l1=0.320/zr_min=0.120`；`FMNIST MLP S_struct=0.000`（`Pi_1=0.060`）；`S_struct_res/trf` 对真实视觉记忆器打分 `0.94–0.997`（部分噪声 `S_res=0.080`）；`FMNIST ResMLP stream=0.000`。 |
| **`V2`** | 真实文本（`Tiny-Shakespeare` 2 层因果 `SmallCharGPT`, `d=32, H=2`, `N=10`） | **`REFUTED`** | 验证 `PPL = 6.75`，`mem_val_ce = 21.37`（`ppl` 截断于 `e^20`），`min_D_WH = 2.494`，`c=1 vo_E/s4 <= 3.55e-15`，`c=2.7 E_bend = 1.42e-11`，主指标 `Mem D_WH = 1.000`、`HeadVO_E = 0.880`、`FFN_Pi = 0.940`、`FFN_Q zr_min = 0.960`；固定 `d=32` 梯队（`n=12`）：`steps ρ=-0.911`, `head_sharp=-0.762 (holm=0.040)`, `D_WH=-0.713` vs `alpha_Hill=-0.035`。 | **否决触发：** `HeadQK_E = 0.665 < 0.75`（`p_pair=0.0156`）；因果 LM 记忆器反转：`res_rho_tot_sum = 0.070`, `stream = 0.000`, `attn_qk_s4_min = 0.200`, **`S_struct_trf = 0.120`**（梯队 `S_struct_trf = -0.168, holm=1.0`）。 |
| **`V3`** | 真实 LoRA 适配器（`r ∈ {8, 16, 32}`，同预算视觉 `ResMLP` & 文本 `Char-GPT`） | **`CORROBORATED`** | 按构造 $GL(r)$ 浮点检验 `9.41e-14`（原始因子比破缺 `12.44`）；同预算收敛 `H vs M`（视觉 `m_tr=1.000`、文本 `m_tr=0.971–0.985`）：**`eta_F = 1.000`（6/6）**；同秩**频谱替身（`etaDiff<=3.9e-9`）**：**`|Z_base| = 1.000`（6/6）**；同任务切分 vs 真实视觉与文本正交任务（`o_ppl=19.7–25.1`）& 记忆：**`C_LoRA_subspace = 1.000`（6/6）**；区分 `C_LoRA_global`（最大差值 `0.191`）。 | 诚实边界：65 类文本 `H vs M` 即使对比收敛至 `0.971–0.985` 的记忆器，`delta_kappa2_null = 0.000` 与 `|Z_base| = 0.000–0.083` 仍反转；高斯零分布 `dk2 = 1.000` 属解析零点健全性检验。 |
| **`V4`** | 残差与 Transformer 诊断（`ResMLP_4Blk`, `T1_Z17` [`wd 0.35v0.02`], `T2_ContSeq`, `N=10`） | **`REFUTED`** | 闭环失效通过；纯 FFN 内 $D_\ell$（$P_\ell=I$）：`ResMLP 2.1e-14`, `T2 <= 2.8e-14`, `T1 S_trf=3.4e-15, Z_rot<=2.1e-14, E_bend=5.14e-12`；`c=1 vo<=8.0e-15`；`ResMLP/T2` `D_WH/rho/stream = 1.000`（修复 v0.1.1 `0.000`）；`T1 qk_s4=1.000`, `HeadQK_E=0.870`（`sharp 0.950`）, `HeadVO_E=0.970`, `FFN_Pi=0.990`, `FFN_Q zr_min=0.970`；`T2 HeadVO_E=0.925`；`S_struct` vs Rand `1.000`。 | **否决触发：** `S_struct_trf` 在单层手术汇总池失利（**`T1 0.605, T2 0.6275`**）且 `ResMLP 5 群体 = 0.8125 < 0.85`；`T2 HeadQK_E = 0.820 < 0.85`, `FFN_Pi = 0.490`, `FFN_Q = 0.580`；**`T1 D_WH = 0.130`**（`17.5×` WD 差）；`T1 c=2.7 E_bend = 2.88e-6`（`eps=1e-12`）；MC 隐层 $P_\ell$ 抖动（`2.51–8.33`, G10）。 |
| **`V5`** | 训练动力学电影 #1 —— **100% 因果**顿悟检测（`Z_17`, `Z_23`, 40 帧, `N=10`） | **`PARTIAL`** | 两任务均 `10/10` 顿悟（`91.4% / 92.6%`）；`test_acc` 因果自提前量严格为 **`0.0`**；**`z_core_l2`** 在 $\mathbb{Z}_{17}$ 因果领先 `test_acc` **`+1,536.5`（`10/10, p=0.00195`）**、在 $\mathbb{Z}_{23}$ 领先 **`+1,907.5`（`9/10, p=0.00391`）**（击败 `param_l2` `-10,620/-3,618`，并在 $\mathbb{Z}_{23}$ 击败 `m1_kappa2` `p=0.0078`）；匹配 `q25/q50` `z_core_l2`：`+2,711/+2,803` & `+4,078/+3,767`。 | 单层对照 **`m1_kappa2` 亦因果领先（`+1,745 / +1,356`）**，在 $\mathbb{Z}_{17}$ 上与 `z_core_l2` 持平（`p = 0.438`）；因果下 `m4_E_bend` 滞后（`-1,447/-2,894`），`Z_align_min` 漏检（`0/10` & `-2,412`），`D_WH` 上升（`+0.47/+0.54`）。 |
| **`V6`** | 训练动力学电影 #2 & #3（同配方 `FMNIST` 分叉 & 定向/去趋势 `Char-GPT`） | **`CORROBORATED`** | 电影 #2（匹配 `1800@4e-3`，加密早期步）：`D_WH` `t_sep = step 40`（终态 `1.000`；`rho_sum` 第 `120` 步）；电影 #3（`PPL 76.4→6.76`，**严格定向 + 去趋势 `rho_diff` 门控，禁用 `abs(rho)`**）：**`attn_qk_E_min`（`ρ=-1.000, ρ_diff=-0.887, p<1e-3`）**与 **`z_core_l2`（`ρ=-0.986, ρ_diff=-0.517, p=0.004`）**通过，而 `step`/`param_l2`/`alpha_Hill` 归零（`p_diff >= 0.57`）。 | 电影 #2 第 40 步时已有 `gen_te=0.839, mem_tr=0.438`（`60k vs 2k` 的 `30×` 样本/轮次比）；电影 #3 4/6 定向指标未过（`S_trf -0.479, VO_E +0.582, FFN_Pi +0.184, FFN_Q +0.264`）；单帧 `n_probes=64` float32 `min_D_WH = 0.859`（均值 `>= 1.0`）。 |
| **`V7`** | 超微 → 中等宽度相图（`d = 8..256`） | **`REFUTED`** | `V7-A`：元素/行洗牌对照（`0.710–0.718 / 0.682–0.685 / 0.645–0.646`）精准复现 Wishart 的 `d = K` 凹谷（`0.713 / 0.679 / 0.644`）；`V7-B`：`FMNIST` `kappa2` 升至 `1.65 → 12.34` 且 **`HTSR alpha_Hill Pi_1 == 0.5000` 恒等**；`V7-C`：`Char-GPT` `PPL 10.03 → 5.51`, `S_struct_trf 0.39 → 0.99`, **`min_D_WH = 1.410 >= 1.0`**。 | **否决触发：** `d = K` 比值凹谷为方阵 MP 分母曲率效应（`d_c = [8,8,8]`）；近线性 `FMNIST`（`D_WH = 1.40`）使 `p_fold` 低于 `0.4044`，导致 `S_struct` 在 `Pi_1` 上反转（`0.292 → 0.000`），而 `Z_align_min = 1.000`。 |
| **`V8`** | $O(M d^2)$ Hutch++ 与批量 VJP 可扩展性（`CUDA d=32..1024 + CPU d=32..512`, `d_out ∈ {1, 64}`） | **`PARTIAL`** | **多输出 `d_out=64, K=16`（`output_exact=False`）：** RTX 4080 `d=256: 19.5 ms`、**`d=512: 31.7 ms (50.9 MB)`**、**`d=1024: 66.6 ms (116.1 MB)`**（标量：`16.7 / 30.8 ms`）；直至 `d=512` 的 Hutch++ 误差 **`<= 2.31%`**；多输出 `D_WH` 误差 `1.22%–2.66%`；CPU 斜率 `1.15–1.21`（CUDA `0.59–0.72` 受延迟主导）；**全部 6 组 `D_WH` 95% CI 下界 `>= 1.0`**（`d=1024: [1.25, 1.29]`）。 | 多输出 `d_out=64, K=16` 的 `F_NL` 平均相对误差在 `d=128` 达 **`8.82%`**（超 `5%` 严格门槛）；标量 `d_out=1` `0.0000%` 属精确自动微分健全性检验。 |
| **`V9`** | 层次 $k^* \ge 2$（`Hier_4L/5L`, `u_j=|s_{2j}|-|s_{2j+1}|`, `JB_500k=0.5333`）与修复 Transformer `Z_core` | **`PARTIAL`** | **冻结核心（`FR`）：** `Hier_4L k_emp_FR=2`（`Probe-CKA 中位=2.0`, `vs KeepAll +15.6% p=7.8e-3`, `100%/100%` 拒绝）；**`Hier_5L k_emp_FR=3`（`Probe-CKA` 超越常数 `k=1` 达 `+10.6% p=3.91e-3`, `vs KeepAll +17.7%`, `perm p=1e-4`, `100%` 正交 / `80%` 记忆拒绝）**；`T2` 拉回 `Z(1)=4.83`（`100%` 拒绝）、`T1` 词元 CKA `Z(1)=2.68`（`100%/90%` 拒绝）。 | **协议边界：** 内部峰值**仅在冻结核心（`FR`）下成立**——**微调协议（`FT`）单调达峰于 `Keep All`（`k_emp_FT = 3/4`）**！`Hier_4L` `FR Probe vs k=1` `+6.8%` 不显著（`p = 0.084`，2/10 种子 `k=3`）；`T1_Z17` `k>=1 = 50% < 70%`；任务设计于 v0.1.1 之后。 |
| **`V10`** | 历史遗留与安全闭环（全张量范数、CPU、安全 `weights_only=True` CLI） | **`CORROBORATED`** | 全部 5 类架构 `match_all_parameter_norms <= 5.19e-9`；CPU 冒烟 PASS；**全部 5 项安全 CLI 检验**（`diagnose`, `compare`, `benchmark --d-out 64`, `resmlp --n-rot 0` 闭环失效, `chargpt --fast`）`rc=0, valid_json=True`。 | — |

### `v0.1.1` 归档总账速览（`19` 项判据：`2 CORROBORATED, 1 OUTCOME A, 7 PARTIAL, 9 REFUTED`）
- 留出合成 7 群体 P5a `S_struct`：**`0.9985`（$d=16$） / `1.0000`（$d=32$）**（对比 HTSR `0.701`）；4/5 层内部 $\Pi_\ell$ `Z_align_min`：**`1.000`**；1-bit $r_{\text{bend}}$ 跃升 **`11.4×–22.0×`**（`P2`, `X1` `CORROBORATED`）；4/7 深层 MLP 通过 LOSO 内部最优（`+3.3%..+9.8%`, $p \le 5.9\times 10^{-3}$），纯权重 `Z_core` 拒绝 `97.1%` 负对照（常数 `k=1` 为 `0.0%`）（完整数据见 [`PAPER_ZH.md`](PAPER_ZH.md) §4.1–4.5 与 [`AUDIT_LOG.md`](AUDIT_LOG.md) §2–4）。

</details>

<details>
<summary><strong>全部 10 张论文核心配图一览（`fig1..10`）（点击展开）</strong></summary>

| 配图 | 核心内容 |
| :--- | :--- |
| ![图 1](figures/fig1_theory_and_1bit_bifurcation.png) | **图 1：** 跨 ReLU、带偏置 ReLU、GELU、SiLU 的 1-bit 瓶颈相变分岔（$r_{\text{bend}}$ 跃升 `11.4×–22.0×`）。 |
| ![图 2](figures/fig2_superposition_and_simpson_fix.png) | **图 2：** 叠加–HTSR 悖论：固定 $K=3d$ 稀疏平坦化（$\rho=+0.970$）、Wachter 曲线与 `C1` 否决点，以及 Transformer `PR/d_h` 与绝对 `PR` 对比。 |
| ![图 3](figures/fig3_continuous_fusion_and_memorizer.png) | **图 3：** 零分布校准 `S_struct`（`0.9985 / 1.0000`）、完整 14 接口 `Z_align_min`（`1.000`）与严格定向 $\rho_1 \in \{0.25, 0.45\}$ 记忆器压力测试。 |
| ![图 4](figures/fig4_cross_architecture_matrix.png) | **图 4：** 跨四大架构对称不变性（`10^-15..10^-13`）、严格定向检测/记忆器矩阵（零符号翻转）、`PurifyCore` 迁移与右截尾 `≥` $\mathbb{Z}_{17}$ 加速。 |
| ![图 5](figures/fig5_layer_split_depth_law.png) | **图 5：** 分层重置动力学（4/7 个深层 MLP 通过 LOSO 显著性，3/7 无定论，0/7 达峰于 `Keep All`，$P_{\text{null}}=0.195$）。 |
| ![图 6](figures/fig6_datafree_kstar_prediction.png) | **图 6：** 无数据 `Z_core` 可迁移性门控对比常数 `k=1` 与层索引基线（对照拒绝 `97.1%` vs `0.0%`；10k 次分层置换 `层内 ρ=+0.165, p_two=0.0079`）。 |
| ![图 7](figures/fig7_real_data_and_lora.png) | **图 7（`v0.2.0`）：** 真实视觉（`Fashion-MNIST`、`CIFAR-10` 同配方随机标签记忆 + 60k 部分噪声 + 100% 类不交迁移）、真实文本（`Tiny-Shakespeare` 2 层 Char-GPT）与真实 LoRA（`r ∈ {8, 16, 32}`，同秩频谱替身 & 视觉/文本正交重合）（`V1–V3`）。 |
| ![图 8](figures/fig8_res_trf_closure.png) | **图 8（`v0.2.0`）：** 残差/Transformer 诊断（`v0.1.1` vs `v0.2.0` 记忆器方向修复与逐头最薄弱环节 `HeadQK/VO`）、层次 $k^* \ge 2$ `Probe-CKA`（`FR` 内部峰值 vs `FT Keep All`）与修复 Transformer `Z_core`（`V4`, `V9`）。 |
| ![图 9](figures/fig9_training_dynamics_movies.png) | **图 9（`v0.2.0`）：** 训练动力学电影——**100% 因果** $\mathbb{Z}_{17}$ 与 $\mathbb{Z}_{23}$ 顿悟在线平台期检测器（`z_core_l2` vs `m1_kappa2` / `test_acc = 0`）、同配方 `FMNIST` 分叉（第 `40` 步）与严格定向 + 去趋势（`rho_diff`）`Char-GPT` 涌现（`V5–V6`）。 |
| ![图 10](figures/fig10_width_phase_diagram_and_scalability.png) | **图 10（`v0.2.0`）：** 宽度相图（`d = 8..256`）附 `elem_shuf`/`row_shuf` 对照、精确 `HTSR Pi_1 == 0.500` 水平线、真实数据 `p_fold` 边界，以及多输出 `d_out=64, K=16` 高达 `d = 1024`（`66.6 ms`, `D_WH` 95% 置信区间均 `>= 1.0`）的 $O(M d^2)$ 可扩展性（`V7–V8`）。 |

</details>

---

## 一键复现与开源协议

核心库、安全 `weights_only=True` CLI 与全部 **`36` 项单元测试**（`tests/test_suite.py`）原生支持 **CUDA 与 CPU**；完整 GPU 实验套件已在单卡 NVIDIA RTX 4080 上顺序验证（`V1–V10` 总计 `4183.0s`；可通过环境变量 `SMR_DATA_DIR` 指定 Fashion-MNIST / CIFAR-10 / Tiny-Shakespeare 原始数据的仓库外缓存目录）。

```bash
# 1. 可编辑安装（附带绘图依赖 matplotlib）并运行全部 36 项单元测试（~20 秒）
pip install -e ".[figures]"
python -m unittest discover -s tests -p "test_*.py" -v

# 2. 端到端复现 v0.2.0 全部 GPU 实验套件 V1-V10（--run 执行完整训练；省略 --run 仅重汇总 JSON）
python experiments/v2/run_v2_all.py --run

# 3. 重绘 v0.2.0 新增配图（fig7..10）与 v0.1.1 归档配图（fig1..6）
python scripts/generate_v2_figures.py
python scripts/generate_figures.py

# 4. （可选）复现归档阶段三（C1-C4, X1-X4, P7）与检查移植阶段二脚本
python experiments/stage2/run_stage2.py --check
python experiments/run_all.py
python experiments/reanalyze_signed_and_baselines.py
```

本项目采用 [MIT 开源协议](LICENSE) 发布，BibTeX 引用格式见 [`README.md`](README.md#citation--license)。
