# Biocircuit-Regimes-Bench 数据集卡片

[English](DATASET_CARD.md) | **简体中文**

## 数据集简介

**Biocircuit-Regimes-Bench** 提供 **560,000 组双精度（`float64`）确定性常微分方程（ODE）参数样本**（7 类合成基因电路 $\times$ 80,000 组置乱 Sobol 准随机采样）、配套的 64 点 `float32` 主观测变量轨迹，以及 **35,000 组随机噪声鲁棒性仿真样本**（基于伊藤型化学朗之万方程 / Itô CLE，7 类电路 $\times$ 5,000 样本 $\times$ 8 条布朗路径 = 280,000 条轨迹，**100.0% 无数值溢出**）。

所有轨迹均在 NVIDIA A100 GPU 上以原生 IEEE-754 `float64`（`jax_enable_x64=True`）积分生成，ODE 采用 `diffrax.Kvaerno5`，随机微分方程（SDE）采用欧拉-丸山法（Itô Euler–Maruyama，`diffrax.Euler`），并结合多初值吸引盆探测与 `jax.jacfwd` 平衡态 Jacobian 计算。每条样本均包含互斥动力学相态标签、物理观测量，以及分布内（`split_id`）与高参数尾部分布外（`split_ood`，前 15%）划分。

## 支持的任务

1. **分岔与动力学相态分类（`split_id` / `split_ood`）**：由电路速率与协同系数预测动力学相态标签，同时评测分布内插值与高参数尾部外推能力。
2. **闭环逆向参数设计**：给定目标相态及物理观测量（`osc_period`、`ss_separation`、`peak_amplitude`）生成参数，并通过真实 ODE 重仿真验证。
3. **神经网络轨迹代理建模（`traj_64`）**：由电路参数直接预测 64 点时序轨迹，重点检验极限环振荡器的相位保真度。
4. **同域宿主资源负担分析**：在相同参数域内定量刻画转录资源竞争（$c_r$）与蛋白生长负担（$\kappa_b$）对功能相态体积的侵蚀与宿主生长停滞（$\mu/\mu_0 < 0.15$）。
5. **随机噪声鲁棒性（`*_sde` 配置）**：评估乘性内在噪声（$\sigma = 0.08$）下的轨迹尾部分散率与噪声诱导双稳态跨盆切换。

## 数据集结构

### 数据子集（每电路 80,000 条 ODE + 5,000 条 SDE 样本）

| 配置名（Config） | ODE 维度 | 参数列表 | OOD 外推轴（前 15%） | 主要功能相态占比 | 负担崩溃占比 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `toggle_switch` | 2 | `alpha1, alpha2, n1, n2, gamma2, beta0` | `n1` | `bistable`：26.08% | — |
| `repressilator` | 6 | `alpha, beta, n, beta0, delta` | `n` | `sustained_oscillation`：69.54% | — |
| `i1_ffl` | 2 | `beta_Y, beta_Z, gamma_Y, K_xy, K_xz, K_yz, n_x, n_y, beta0, fold_X` | `fold_X` | `adaptation_pulse`：21.48% | — |
| `auto_activator` | 1 | `alpha, K, n, beta0` | `n` | `bistable`：30.92% | — |
| `activator_repressor` | 2 | `alpha_A, alpha_R, gamma_R, K_R, K_AR, n_A, n_R, beta_A, beta_R` | `alpha_A` | `bistable`：15.74%，`sustained_oscillation`：3.79% | — |
| `burden_toggle` | 2 | `alpha1, alpha2, n1, n2, beta0, c_r, kappa_b` | `kappa_b` | `bistable`：20.48%（近零对照 27.64% $\to$ 高负载 12.34%，**-55.37%**） | 12.56%（高负载 42.70%） |
| `burden_repressilator` | 6 | `alpha, beta, n, beta0, c_r, kappa_b` | `kappa_b` | `sustained_oscillation`：40.23%（近零对照 66.30% $\to$ 高负载 13.64%，**-79.43%**） | 23.36%（高负载 62.94%） |

### Parquet 字段说明

每个 `data/<circuit_id>.parquet` 文件包含以下字段：
- `sample_id`（`int64`）：确定性 Sobol 样本索引（`0..79999`）。
- `circuit_id`（`string`）：电路标识符。
- 电路参数列（`float64`）：置乱 Sobol 准随机采样（速率、亲和力与负担参数为 `log10` 均匀分布，Hill 协同系数 $n$ 为线性均匀分布）。
- `regime_label`（`string`）：取值于 `{monostable, bistable, sustained_oscillation, damped_oscillation, adaptation_pulse, burden_collapse, diverged, unconverged_transient}`。
- 物理观测量（`float64` / `int64`）：`num_steady_states`、`ss_separation`、`basin_fraction`、`osc_period`、`osc_amplitude`、`dominant_freq`、`amp_decay_ratio`、`peak_time`、`peak_amplitude`、`adaptation_sensitivity`、`adaptation_precision`、`adaptation_error`、`final_growth_ratio`、`jac_max_real_eig`、`jac_imag_at_max_real`、`jacobian_eig_sign`。
- 数据集划分（`string`）：
  - `split_id`：按标签分层的 80% `train` / 10% `val` / 10% `test`。
  - `split_ood`：指定 OOD 参数高尾部 15% 作为 `ood_test`；其余 85% 按 88% `ood_train` / 12% `ood_val` 划分。

配套的 `*_sde.parquet` 文件（v0.2，欧拉-丸山法，100.0% 无数值溢出）额外包含 `sde_finite_fraction`、`sde_between_rep_cv`、`sde_within_rep_amp`、`sde_tail_dispersion_fraction`（兼容别名 `sde_switching_fraction`）、`sde_basin_switching_rate` 与 `sde_mean_tail_std`。压缩轨迹分片（`trajectories/<circuit_id>/traj_*.parquet`）存储 64 点 `float32` 主观测变量轨迹（`traj_64`）。

## 解析分岔验证

求解器与分类器全部通过 6 项解析分岔检查点（`tests/verify_bifurcations.py`）：
1. **基因拨动开关（Toggle Switch）叉式分岔**：$\alpha_c(n) = n / (n-1)^{1+1/n}$（$\alpha_c(2) = 2.0$，$\alpha_c(3) = 1.1906$，$n \le 1$ 无双稳态）。
2. **阻遏振荡器（Repressilator）Hopf 分岔**：$X_c(\beta) = \frac{(1+\beta)^2}{3\beta}(\sqrt{1 + \frac{12\beta}{(1+\beta)^2}} - 1)$（$n=2, \beta=1 \Rightarrow \alpha_c = 3\sqrt{2} \approx 4.2426$）。
3. **I 型非相干前馈环（I1-FFL）闭式稳态与脉冲适应**：数值稳态相对误差 $1.34 \times 10^{-8}$；80,000 组样本中双稳态与振荡假阳性均为 0.000%。
4. **正向自激活回路（Auto-Activator）鞍结与尖点分岔**：$\alpha_c(2) = 2.0$（$\beta_0=0$）以及精确 $n=2$ 尖点 $(8/(3\sqrt{3}), 1/(3\sqrt{3}))$。
5. **激活-阻遏振荡器二维 Hopf 分岔**：验证 $\text{Tr}(J) = J_{AA} - \gamma_R = 0$ 且 $\det(J) > 0$。
6. **宿主负担极限**：验证零负载下恢复双稳态/振荡，高 $\kappa_b$ 下触发宿主生长停滞崩溃（$\mu/\mu_0 < 0.15$）。

## 参考基线与随机仿真汇总（v0.2.0）

物理相态分类（`exclude_artifacts=True`、验证集早停）、ODE 验证 cVAE 逆向设计、64 点轨迹代理模型（ResMLP + Conv1D）及 35,000 组随机噪声鲁棒性评测：

| 电路 | XGB ID / OOD F1 | ResMLP ID / OOD F1 | cVAE ODE 成功率（中位误差） | 轨迹代理 ID / OOD 中位相对 $L_2$ | SDE 尾部分散 / 双稳切换（中位 CV） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `toggle_switch` | 0.9592 / 0.9613 | 0.9803 / 0.9729 | 99.22% (11.35%) | 0.0666 / 0.0970 | 0.94% / 2.54% (0.0049) |
| `repressilator` | 0.9701 / 0.9190 | 0.9736 / 0.9123 | 99.61% (3.20%) | 0.5332 / 0.6466 | 0.22% / — (0.0160) |
| `i1_ffl` | 0.8635 / 0.8764 | 0.9585 / 0.9613 | 97.66% (46.10%) | 0.1158 / 0.1540 | 1.72% / 0.00% (0.0369) |
| `auto_activator` | 0.9765 / 0.9780 | 0.9928 / 0.9928 | 99.61% (2.76%) | 0.1966 / 0.5084 | 4.51% / 2.34% (0.0407) |
| `activator_repressor` | 0.8396 / 0.7827 | 0.9202 / 0.9207 | 93.75% (8.47%) | 0.5000 / 0.4558 | 5.26% / 7.40% (0.0678) |
| `burden_toggle` | 0.8159 / 0.6667 | 0.8295 / 0.7678 | 99.22% (13.76%) | 0.0916 / 0.1447 | 2.15% / 2.92% (0.0116) |
| `burden_repressilator` | 0.9262 / 0.5887 | 0.9606 / 0.8159 | 94.53% (4.35%) | 0.5237 / 0.6029 | 8.18% / — (0.0206) |

## 局限性与使用说明

- **无量纲化建模**：方程采用无量纲 Hill 动力学时间尺度；映射至湿实验体系需按宿主倍增时间与启动子强度重新标度。
- **负担电路与经典电路参数域差异**：`burden_toggle` 与 `burden_repressilator` 省略了非对称参数（`gamma2`、`delta`）并采用 `0.1 + mu` / `0.1*beta + mu` 衰减项（零负载下 `burden_repressilator` 仅在 `beta = 1` 时严格等价于重标度的 Elowitz–Leibler 模型）。同域负担分析请使用 `compute_matched_domain_burden_erosion` 在同一负担分片内按 `kappa_b` 与 `c_r` 切片。
- **数值异常标签**：极少数数值异常样本（`unconverged_transient`：0.001%–0.76%；`diverged`：`activator_repressor` 中 0.009%）均在 Parquet 文件中显式保留；评估物理相态分类 Macro-F1 时建议先过滤。
- **随机仿真指标说明**：v0.2 `*_sde.parquet` 采用欧拉-丸山法（Itô Euler–Maruyama，`diffrax.Euler()`，`dt = 0.005 / 0.01`）实现 **100.0% 无数值溢出**（取代了 v0.1 的 `ReversibleHeun`）。在 `bistable` 样本上，`sde_basin_switching_rate` 度量真实的双稳态跨盆切换；在 `sustained_oscillation` 样本上，末端窗口聚类反映的是极限环上的布朗相位扩散（相移退相干），而非多稳态切换。

## 使用示例

```python
from datasets import load_dataset

# 源码与基线仓库：https://github.com/sun-equinox/Biocircuit-Regimes-Bench
ds = load_dataset("sun-equinox/biocircuit-regimes-bench", "burden_repressilator")
df = ds["train"].to_pandas()
phys_df = df[~df["regime_label"].isin(["diverged", "unconverged_transient"])]
ood_test = phys_df[phys_df["split_ood"] == "ood_test"]
```

## 许可协议

数据集采用 **CC-BY-NC-SA-4.0**（知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议）发布。配套仓库代码采用 **PolyForm Noncommercial License 1.0.0**（`PolyForm-Noncommercial-1.0.0`）。版权人（`sun-equinox`）保留在后续版本中放宽协议的权利。
