# Biocircuit-Regimes-Bench

[English](README.md) | **简体中文**

[![Dataset: Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E.svg)](https://huggingface.co/datasets/sun-equinox/biocircuit-regimes-bench)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/Code%20License-PolyForm%20NC%201.0-B91C1C.svg)](LICENSE)
[![Data License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Data%20License-CC%20BY--NC--SA%204.0-D97706.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Precision: float64](https://img.shields.io/badge/Precision-IEEE%20float64-0284C7)](#4-求解器配置)

**Biocircuit-Regimes-Bench** 是一个面向合成生物基因电路的科学机器学习（SciML）基准数据集，涵盖动力学相图绘制、分岔相态分类、神经网络轨迹代理建模、宿主资源负担崩溃分析，以及基于常微分方程（ODE）重仿真验证的逆向参数设计。

数据集包含 **560,000 组双精度（`float64`）多初值确定性 ODE 参数样本**（7 类典型基因电路 $\times$ 80,000 组置乱 Sobol 准随机采样），配套 64 点 `float32` 压缩轨迹；同时提供 **35,000 组随机噪声鲁棒性仿真样本**（基于伊藤型化学朗之万方程 / Itô CLE，7 类电路 $\times$ 5,000 样本 $\times$ 8 条布朗路径 = 280,000 条轨迹，**100.0% 无数值溢出**），并附带解析分岔边界验证用例与轻量级 SciML 参考基线。参数采样区间参考 Liu, Ren & Xiao（*bioRxiv*, Jan 2026, *Evaluating valid parameter regimes for biocircuits*）提出的对数参数有效运行域框架。

---

## 1. 数据集概览 (v0.2.0)

每个电路分片（`80,000` 条样本）包含生物学参数、互斥的动力学相态标签 `regime_label`、物理观测量（振荡周期/振幅、双稳态间距、脉冲适应指标、宿主相对生长率 $\mu/\mu_0$、终端 Jacobian 特征值）、分层分布内划分（`split_id`，80/10/10）与高参数尾部分布外划分（`split_ood`，前 15%），以及 64 点 `float32` 降采样主观测变量轨迹。

| 电路 ID | 维度 / 参数量 | A100 耗时 | 单稳态 | 双稳态 | 持续振荡 | 阻尼振荡 | 脉冲适应 | 负担崩溃 | 未收敛 / 发散 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 2D / 6p | 0.9 min | 73.92% | 26.08% | — | — | — | — | 0.00% |
| `repressilator` | 6D / 5p | 23.3 min | 8.77% | — | 69.54% | 21.15% | — | — | 0.54% |
| `i1_ffl` | 2D / 10p | 1.4 min | 78.52% | 0.00% | 0.00% | — | 21.48% | — | 0.00% |
| `auto_activator` | 1D / 4p | 3.0 min | 69.08% | 30.92% | — | — | — | — | 0.001% |
| `activator_repressor` | 2D / 9p | 28.9 min | 71.48% | 15.74% | 3.79% | 8.23% | — | — | 0.77% |
| `burden_toggle` | 2D / 7p | 3.8 min | 66.80% | 20.48% | — | 0.17% | — | 12.56% | 0.001% |
| `burden_repressilator` | 6D / 6p | 22.3 min | 22.93% | — | 40.23% | 13.44% | — | 23.36% | 0.04% |

*ODE 总耗时：单张 NVIDIA A100 GPU 约 83.7 分钟（`diffrax.Kvaerno5`，`jax_enable_x64=True`）。求解器收敛率：99.999%（560,000 次仿真中仅 7 例发散，全部出现在 `activator_repressor`）。*

### 同域宿主负担侵蚀分析（`results/burden_erosion_matched.json`）

由于 `burden_toggle` 与 `burden_repressilator` 省略了非对称参数（`gamma2`、`delta`）并引入了基础降解与生长稀释耦合项（`0.1 + mu` / `0.1*beta + mu`），直接跨电路比较总体占比会混淆模型结构与负担效应。在各自 80,000 样本的负担电路内部，以近零负载切片（$\kappa_b, c_r < 0.005$）作为对照基线按 $\kappa_b$ 分层，可严格分离纯粹的宿主资源侵蚀效应：

| 电路（目标相态） | 负载分层（$\kappa_b$） | 样本量 $N$ | 目标相态占比 | 负担崩溃占比 | 相对近零负载的侵蚀幅度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `burden_toggle` (`bistable`) | 近零负载对照（$\kappa_b, c_r < 0.005$） | 5,362 | 27.64% | 0.00% | 0.00% |
| `burden_toggle` (`bistable`) | 低负载（$<0.005$） | 20,717 | 23.42% | 0.00% | -15.26% |
| `burden_toggle` (`bistable`) | 轻度负载（$0.005\text{–}0.02$） | 17,847 | 23.91% | 0.00% | -13.48% |
| `burden_toggle` (`bistable`) | 中度负载（$0.02\text{–}0.1$） | 20,717 | 22.71% | 5.78% | -17.83% |
| `burden_toggle` (`bistable`) | **高负载（$\ge 0.1$）** | 20,719 | **12.34%** | **42.70%** | **-55.37%** |
| `burden_repressilator` (`sustained_oscillation`) | 近零负载对照（$\kappa_b, c_r < 0.005$） | 5,368 | 66.30% | 1.45% | 0.00% |
| `burden_repressilator` (`sustained_oscillation`) | 低负载（$<0.005$） | 20,718 | 57.49% | 0.46% | -13.29% |
| `burden_repressilator` (`sustained_oscillation`) | 轻度负载（$0.005\text{–}0.02$） | 17,846 | 53.02% | 5.49% | -20.03% |
| `burden_repressilator` (`sustained_oscillation`) | 中度负载（$0.02\text{–}0.1$） | 20,717 | 38.55% | 22.07% | -41.85% |
| `burden_repressilator` (`sustained_oscillation`) | **高负载（$\ge 0.1$）** | 20,719 | **13.64%** | **62.94%** | **-79.43%** |

*全负担参数空间内的总体同域功能体积侵蚀：`burden_toggle` 为 **-25.92%**，`burden_repressilator` 为 **-39.32%**。*

---

## 2. 参考基线

### 基线 1：物理相态分类（分布内 ID vs. 参数外推 OOD）

默认启用 `exclude_artifacts=True`（过滤极少数 `diverged` / `unconverged_transient` 数值异常标签），并基于 `val` / `ood_val` 验证集早停选择最优模型（指标为 Macro-F1，数据见 `results/baselines_v02_summary.json`；v0.1 全标签原始结果仍保留于 `results/baselines_summary.json`）：

| 电路 ID | OOD 外推轴（前 15%） | XGBoost ID | XGBoost OOD | ResMLP ID | ResMLP OOD | OOD 变化 $\Delta$ (XGB / MLP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | `n1` | 0.9592 | 0.9613 | 0.9803 | 0.9729 | +0.0021 / -0.0074 |
| `repressilator` | `n` | 0.9701 | 0.9190 | 0.9736 | 0.9123 | -0.0511 / -0.0613 |
| `i1_ffl` | `fold_X` | 0.8635 | 0.8764 | 0.9585 | 0.9613 | +0.0129 / +0.0028 |
| `auto_activator` | `n` | 0.9765 | 0.9780 | 0.9928 | 0.9928 | +0.0015 / +0.0000 |
| `activator_repressor` | `alpha_A` | 0.8396 | 0.7827 | 0.9202 | 0.9207 | -0.0569 / +0.0005 |
| `burden_toggle` | `kappa_b` | 0.8159 | 0.6667 | 0.8295 | 0.7678 | **-0.1492 / -0.0617** |
| `burden_repressilator` | `kappa_b` | 0.9262 | 0.5887 | 0.9606 | 0.8159 | **-0.3375 / -0.1447** |

*核心发现*：在纯物理相态上，高负担区间的 OOD 外推清晰暴露了轴对齐决策树与平滑神经网络之间的泛化鸿沟——在 `burden_repressilator` 上，XGBoost 骤降 **-33.75 个 Macro-F1 点**（`0.9262 -> 0.5887`），而 ResMLP 仅下降 **-14.47 点**（`0.9606 -> 0.8159`）。

### 基线 2：条件 VAE 逆向参数设计（ODE 重仿真闭环验证）

对每个电路，在测试集目标观测量条件下生成 256 组候选参数，并通过 `diffrax.Kvaerno5`（`float64`）重新积分，评测真实 ODE 验证成功率与观测量中位相对误差（`results/baselines_summary.json`）：

| 电路 ID | 目标相态 | 目标观测量 | 训练样本池 | ODE 验证成功率 | 观测量中位相对误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | `bistable` | `ss_separation` | 16,691 | 99.22% | 11.35% |
| `repressilator` | `sustained_oscillation` | `osc_period` | 44,506 | 99.61% | 3.20% |
| `i1_ffl` | `adaptation_pulse` | `peak_amplitude` | 13,745 | 97.66% | 46.10% |
| `auto_activator` | `bistable` | `ss_separation` | 19,789 | 99.61% | 2.76% |
| `activator_repressor` | `sustained_oscillation` | `osc_period` | 2,422 | 93.75% | 8.47% |
| `burden_toggle` | `bistable` | `ss_separation` | 13,105 | 99.22% | 13.76% |
| `burden_repressilator` | `sustained_oscillation` | `osc_period` | 25,748 | 94.53% | 4.35% |

### 基线 3：64 点神经网络轨迹代理模型（ID vs. OOD）

轻量级 ResMLP + Conv1D 神经算子直接由电路参数在 `log1p` 空间预测 64 点主观测变量时序轨迹（`results/baselines_v02_summary.json`，基于 `val` / `ood_val` 验证集早停）：

| 电路 ID | ID `log1p` RMSE | OOD `log1p` RMSE | ID 中位相对 $L_2$ | OOD 中位相对 $L_2$ | ID Pearson $r$ | OOD Pearson $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 0.1012 | 0.1455 | 0.0666 | 0.0970 | 0.6858 | 0.2700 |
| `repressilator` | 0.7307 | 0.8926 | **0.5332** | **0.6466** | 0.4586 | 0.3762 |
| `i1_ffl` | 0.0286 | 0.0389 | 0.1158 | 0.1540 | 0.7333 | 0.7045 |
| `auto_activator` | 0.1203 | 0.1410 | 0.1966 | 0.5084 | 0.6496 | 0.3985 |
| `activator_repressor` | 0.1130 | 0.1939 | **0.5000** | **0.4558** | 0.6007 | 0.6156 |
| `burden_toggle` | 0.1269 | 0.2467 | 0.0916 | 0.1447 | 0.7635 | 0.8576 |
| `burden_repressilator` | 0.7401 | 0.8672 | **0.5237** | **0.6029** | 0.4282 | 0.6525 |

*核心发现*：单调稳态与脉冲适应电路的 ID 中位相对 $L_2$ 误差低至 `0.067–0.116`，而极限环振荡电路（`repressilator`、`burden_repressilator`、`activator_repressor`）受相位漂移影响显著恶化至 `0.50–0.53`（ID）和 `0.60–0.65`（OOD），为相位感知神经算子与 Neural ODE 提供了高区分度的评测基准。

### 随机噪声鲁棒性子基准（35,000 组随机仿真，v0.2）

每个电路分层抽取 5,000 组参数，在化学朗之万方程（Itô CLE）框架下加入乘性内在噪声（$\sigma = 0.08$，每组 8 条布朗路径），采用 `float64` 精度欧拉-丸山法（`VirtualBrownianTree` + `diffrax.Euler()`）积分，结果见 `results/sde_v02_summary.json`：

| 电路 ID | 步长 `dt` | 无溢出比例 | 尾部分散率 | 双稳态跨盆切换率 | 轨迹间中位 CV | 轨迹间均值 CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 0.010 | **100.0%** | 0.94% | 2.54% | 0.0049 | 0.0303 |
| `repressilator` | 0.005 | **100.0%** | 0.22% | — *（相位扩散）* | 0.0160 | 0.0283 |
| `i1_ffl` | 0.010 | **100.0%** | 1.72% | **0.00%** | 0.0369 | 0.0593 |
| `auto_activator` | 0.010 | **100.0%** | 4.51% | 2.34% | 0.0407 | 0.1114 |
| `activator_repressor` | 0.005 | **100.0%** | 5.26% | **7.40%** | 0.0678 | 0.1244 |
| `burden_toggle` | 0.010 | **100.0%** | 2.15% | 2.92% | 0.0116 | 0.0481 |
| `burden_repressilator` | 0.005 | **100.0%** | **8.18%** | — *（相位扩散）* | 0.0206 | 0.1249 |

*核心发现与 v0.2 求解器说明*：
- 将 v0.1 中的 `diffrax.ReversibleHeun()`（在耗散型生物 ODE 上存在按 $e^{\lambda T/2}$ 指数放大的数值寄生根 $r_2 = -(1 + \frac{1}{2} h\lambda)$）替换为欧拉-丸山法（`diffrax.Euler()`）后，全部 280,000 条布朗路径实现 **100.0% 无数值溢出**。
- 宿主负担显著放大内在噪声敏感性：`burden_toggle` 的轨迹间中位 CV 升高 **2.4$\times$**（`0.0049 -> 0.0116`）且双稳态切换率上升（`2.54% -> 2.92%`）；`burden_repressilator` 的尾部分散率跃升 **37$\times$**（`0.22% -> 8.18%`）。
- 在 `bistable` 子集上，`sde_basin_switching_rate` 反映真实的双稳态跨吸引盆切换（单稳态 `i1_ffl` 精确为 `0.00%`，双稳态开关为 `2.34%–7.40%`）；而在极限环振荡电路（`repressilator`、`burden_repressilator`）上，末端窗口聚类反映的是布朗相位扩散（相移退相干），而非多稳态切换（`mean_basin_switching_rate_all` 分别为 0.2308 与 0.1300）。

---

## 3. 仓库结构与使用方式

```text
biocircuit_regimes_bench/
├── circuits.py          # 可扩展电路注册表 + 7 个内置 ODE 方程与解析公式
├── sampler.py           # 置乱 Sobol 准随机采样（SciPy）+ 纯 Python Halton 兜底
├── solver.py            # JAX + Diffrax float64 ODE (Kvaerno5) 与 SDE (Euler) 求解器
├── classifier.py        # 动力学相态分类器、FFT 振荡检测、Jacobian 稳定性分析
├── splits.py            # 分层 ID (80/10/10) 与高参数尾部 15% OOD 划分
├── baselines.py         # XGBoost、ResMLP、cVAE 逆向设计、64 点轨迹代理模型
├── analysis.py          # 严格同域宿主负担侵蚀分析
└── reference_sim.py     # 用于本地验证的纯 Python RK45 求解器
tests/
├── verify_bifurcations.py  # 6 项解析分岔基准检查点 + 本地冒烟测试
└── test_v02_upgrades.py    # 自定义电路注册表与负担侵蚀单元测试
notebooks/
├── colab_a100_run.ipynb    # 从零生成 560k ODE + 35k SDE + 基线的完整 Notebook
└── colab_v02_eval.ipynb    # 复用已有分片的快速（~1-3 CU，支持断点跳过）v0.2 评测 Notebook
scripts/
├── build_colab_notebook.py     # 重新生成 colab_a100_run.ipynb
├── build_v02_eval_notebook.py  # 重新生成 colab_v02_eval.ipynb
└── plot_phase_diagrams.py      # 根据 results/ 与 Parquet 分片导出 PNG + PDF 论文图表
results/
├── dataset_summary.json
├── baselines_summary.json        # v0.1 全标签基线 1 + cVAE 基线 2
├── baselines_v02_summary.json    # v0.2 物理相态基线 1 + 64 点轨迹代理基线 3
├── burden_erosion_matched.json   # v0.2 严格同域负担侵蚀结果
├── sde_v02_summary.json          # v0.2 无溢出欧拉-丸山法 SDE 汇总
└── sde_summary.json              # v0.1 旧版 SDE 汇总（已被 sde_v02_summary.json 取代）
README.md / README_ZH.md          # 英文与简体中文说明文档
DATASET_CARD.md / DATASET_CARD_ZH.md  # Hugging Face 英文与简体中文数据集卡片
```

### 安装与本地验证

```bash
git clone https://github.com/sun-equinox/Biocircuit-Regimes-Bench.git
cd Biocircuit-Regimes-Bench
pip install -e ".[data]"
python3 tests/verify_bifurcations.py
python3 -m unittest tests/test_v02_upgrades.py
```

### 注册自定义电路

```python
from biocircuit_regimes_bench import CircuitSpec, ParamSpec, register_circuit

register_circuit(
    spec=CircuitSpec(
        circuit_id="linear_decay",
        family_name="Custom",
        display_name="Linear Decay",
        state_names=("x",),
        observable_idx=0,
        params=(
            ParamSpec("alpha", 1.0, 10.0, "log", "Production rate"),
            ParamSpec("gamma", 0.5, 2.0, "log", "Degradation rate"),
        ),
        t_max=40.0, n_eval=120, n_ics=2, ood_param="alpha",
        has_burden=False, is_step_response=False,
        equations_latex=("dx/dt = alpha - gamma * x",),
        analytical_note="Unique steady state x* = alpha / gamma.",
    ),
    ic_fn=lambda p: [[0.1], [2.0 * p[0] / p[1]]],
    python_rhs_fn=lambda y, p: [p[0] - p[1] * y[0]],
    jax_rhs_factory=lambda: (lambda t, y, p: p[0] - p[1] * y),
)
```

### 加载数据集与评估预测

```python
from datasets import load_dataset
from biocircuit_regimes_bench.baselines import evaluate_regime_predictions
from biocircuit_regimes_bench.analysis import compute_matched_domain_burden_erosion

ds = load_dataset("sun-equinox/biocircuit-regimes-bench", "burden_repressilator")
df = ds["train"].to_pandas()
erosion = compute_matched_domain_burden_erosion(df, target_regime="sustained_oscillation")
```

### 导出论文级图表

```bash
# 使用仓库自带 results/ 生成汇总图表（Fig 2–6）
python3 scripts/plot_phase_diagrams.py --results-dir ./results --out-dir ./figures

# 当本地存在 Parquet 分片时，额外生成二维相图网格（Fig 1）
python3 scripts/plot_phase_diagrams.py --results-dir ./results --data-dir ./data --out-dir ./figures
```

---

## 4. 求解器配置

- **ODE 求解器**：IEEE `float64` 精度（`jax_enable_x64=True`）下的 `diffrax.Kvaerno5`，`PIDController(pcoeff=0.3, icoeff=0.3, rtol=1e-6, atol=1e-8, dtmin=1e-7)`，`max_steps=32768`，终端 Jacobian 矩阵通过 `jax.jacfwd` 精确计算。
- **SDE 求解器（v0.2）**：IEEE `float64` 精度下的欧拉-丸山法（Itô Euler–Maruyama，`diffrax.Euler()`）配合 `VirtualBrownianTree`，振荡电路步长 `dt = 0.005`（`repressilator`、`burden_repressilator`、`activator_repressor`），其余电路 `dt = 0.01`，280,000 条路径 **100.0% 无数值溢出**。
- **解析分岔验证**：通过全部 6/6 解析分岔检查点（`tests/verify_bifurcations.py`）：基因拨动开关（Toggle Switch）叉式分岔、Elowitz–Leibler 阻遏振荡器（Repressilator）Hopf 分岔、I 型非相干前馈环（I1-FFL）闭式稳态（相对误差 $1.34 \times 10^{-8}$）与脉冲适应、正向自激活回路（Auto-Activator）鞍结与 $n=2$ 尖点分岔、激活-阻遏振荡器二维迹/行列式 Hopf 条件，以及宿主负担生长停滞崩溃极限。

## 开源协议

- **代码**：采用 [PolyForm Noncommercial License 1.0.0](LICENSE)（`PolyForm-Noncommercial-1.0.0`）——仅限学术研究、教育、个人与非商业用途（法律效力以英文 `LICENSE` 原文为准）。
- **数据集 Parquet 分片、汇总 JSON 与图表**：采用 **CC-BY-NC-SA-4.0**（知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议）。
- *说明：版权人（`sun-equinox`）保留在后续修订完成后，将未来版本重新授权为更宽松协议（如 MIT / CC-BY-4.0）的权利。*
