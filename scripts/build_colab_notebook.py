"""Generator for the self-contained Colab A100 notebook (`notebooks/colab_a100_run.ipynb`).

Embeds `biocircuit_regimes_bench/` modules directly into the notebook so it can be run
standalone on Google Colab (A100 GPU) with incremental Google Drive Parquet checkpointing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "biocircuit_regimes_bench"


def _md_cell(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code_cell(code: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def build_notebook() -> Path:
    module_files = [
        "__init__.py",
        "circuits.py",
        "sampler.py",
        "classifier.py",
        "solver.py",
        "splits.py",
        "baselines.py",
        "analysis.py",
    ]
    embedded_sources: Dict[str, str] = {}
    for fname in module_files:
        embedded_sources[fname] = (PKG_DIR / fname).read_text(encoding="utf-8")

    embed_code_lines = [
        "from pathlib import Path",
        "import json",
        "",
        "PKG_ROOT = Path('/content/biocircuit_regimes_bench')",
        "PKG_ROOT.mkdir(parents=True, exist_ok=True)",
        f"EMBEDDED_MODULES = {json.dumps(embedded_sources, ensure_ascii=True)}",
        "for filename, content in EMBEDDED_MODULES.items():",
        "    (PKG_ROOT / filename).write_text(content, encoding='utf-8')",
        "import sys",
        "if '/content' not in sys.path:",
        "    sys.path.insert(0, '/content')",
        "import biocircuit_regimes_bench as brb",
        "print('Materialized biocircuit_regimes_bench v' + brb.__version__, 'with circuits:', brb.CIRCUIT_IDS)",
    ]

    cells: List[Dict[str, Any]] = [
        _md_cell(
            """# Biocircuit-Regimes-Bench — Colab A100 Generation & Baseline Notebook
### 合成生物电路动力学基准 — Colab A100 全量生成与基线评测 Notebook

**English**
- **Runtime**: Select **Runtime -> Change runtime type -> A100 GPU** (High-RAM). Avoid TPU runtimes that emulate `float64`.
- **Pipeline**:
  - **560,000 deterministic ODE parameterizations** (7 circuits x 80,000 Sobol samples, `diffrax.Kvaerno5`, native `float64`)
  - **35,000 Itô Chemical Langevin SDE evaluations** (7 circuits x 5,000 samples x 8 Brownian replicates, `diffrax.Euler`)
  - **Reference baselines** (XGBoost + Residual MLP on ID/OOD splits; cVAE inverse design with ODE re-simulation)
  - **300 DPI figures** (PNG + PDF)
- **Checkpointing**: Flushes every 10,000 rows to Google Drive Parquet shards with resume support, and calls `runtime.unassign()` upon completion.

**简体中文**
- **运行时设置**：请选择 **代码执行程序 -> 更改运行时类型 -> A100 GPU**（高内存）；请勿使用模拟 `float64` 的 TPU 运行时。
- **执行流程**：生成 560,000 组双精度确定性 ODE 样本（`diffrax.Kvaerno5`）、35,000 组随机噪声鲁棒性样本（欧拉-丸山法 `diffrax.Euler`）、运行参考基线并导出 300 DPI 论文级图表。
- **断点续传与防扣费**：每 10,000 条自动落盘至 Google Drive Parquet 分片（支持重跑跳过），末尾自动调用 `runtime.unassign()` 释放 A100。"""
        ),
        _code_cell(
            """# Cell 1: Hardware Verification, Package Installation & Strict float64 Activation
import subprocess, sys

print("=== GPU Check ===")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)

# Install required packages cleanly without downgrading Colab's CUDA JAX
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "diffrax>=0.6.0", "equinox>=0.11.4", "pyarrow>=16.0.0",
    "xgboost>=2.1.0", "scikit-learn>=1.5.0", "scipy>=1.13.0",
    "matplotlib>=3.9.0", "huggingface_hub>=0.24.0"
])

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
x_test = jnp.ones((2,), dtype=jnp.float64)
assert x_test.dtype == jnp.float64, "FATAL: float64 is NOT active!"
print("JAX devices:", jax.devices(), "| Active dtype:", x_test.dtype)"""
        ),
        _code_cell(
            """# Cell 2: Mount Google Drive & Configure Dataset Scale
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')

DRIVE_OUT_DIR = Path('/content/drive/MyDrive/Biocircuit-Regimes-Bench')
SHARD_DIR = DRIVE_OUT_DIR / 'shards'
TRAJ_DIR = DRIVE_OUT_DIR / 'trajectories'
FINAL_DIR = DRIVE_OUT_DIR / 'final_parquet'
FIG_DIR = DRIVE_OUT_DIR / 'figures'
RESULTS_DIR = DRIVE_OUT_DIR / 'results'

for d in (SHARD_DIR, TRAJ_DIR, FINAL_DIR, FIG_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_CIRCUIT = 80_000    # 7 circuits x 80,000 = 560,000 ODE samples
SHARD_SIZE = 10_000             # Flush Parquet shard every 10,000 samples
JAX_BATCH_SIZE = 4_096          # A100 FP64 vmap batch size
SDE_SAMPLES_PER_CIRCUIT = 5_000 # 7 circuits x 5,000 = 35,000 SDE samples
SDE_REPLICATES = 8              # Brownian replicates per SDE sample
SDE_BATCH_SIZE = 1_024
GLOBAL_SEED = 42

# Optional: Set PUSH_TO_HF = True and add HF_TOKEN in Colab Secrets
PUSH_TO_HF = False
HF_REPO_ID = "sun-equinox/biocircuit-regimes-bench"

print(f"Output directory: {DRIVE_OUT_DIR}")
print(f"Plan: {SAMPLES_PER_CIRCUIT * 7:,} ODE samples + {SDE_SAMPLES_PER_CIRCUIT * 7:,} SDE samples")"""
        ),
        _code_cell("\n".join(embed_code_lines)),
        _code_cell(
            """# Cell 4: Fast Pre-Flight Analytical Bifurcation Verification on A100 (float64)
import math
from biocircuit_regimes_bench.circuits import (
    analytical_toggle_pitchfork_alpha_c,
    analytical_repressilator_hopf_alpha_c,
    analytical_auto_activator_sn_alpha_c,
)
from biocircuit_regimes_bench.solver import solve_batch_ode_jax
from biocircuit_regimes_bench.classifier import classify_circuit_run

def _verify_pair(cid, p_low, p_high):
    ts, trajs, div, eigs, steps = solve_batch_ode_jax(cid, [p_low, p_high], return_steps=True)
    r0 = classify_circuit_run(cid, p_low, ts.tolist(), trajs[0].tolist(), div[0].tolist(), eigs[0].tolist())
    r1 = classify_circuit_run(cid, p_high, ts.tolist(), trajs[1].tolist(), div[1].tolist(), eigs[1].tolist())
    print(f"  {cid:18s} | low={r0.regime_label:22s} (max_steps={int(steps[0].max()):4d}) | high={r1.regime_label:22s} (max_steps={int(steps[1].max()):4d})")
    return r0, r1

r0, r1 = _verify_pair("toggle_switch", [1.7, 1.7, 2.0, 2.0, 1.0, 0.0], [2.5, 2.5, 2.0, 2.0, 1.0, 0.0])
assert r0.regime_label == "monostable" and r1.regime_label == "bistable", (r0, r1)

r0, r1 = _verify_pair("repressilator", [3.0, 1.0, 2.0, 0.0, 1.0], [8.0, 1.0, 2.0, 0.0, 1.0])
assert r0.regime_label in ("monostable", "damped_oscillation") and r1.regime_label == "sustained_oscillation", (r0, r1)

r0, r1 = _verify_pair("auto_activator", [1.7, 1.0, 2.0, 0.0], [2.6, 1.0, 2.0, 0.0])
assert r0.regime_label == "monostable" and r1.regime_label == "bistable", (r0, r1)

r0, r1 = _verify_pair("burden_toggle", [4.0, 4.0, 3.0, 3.0, 0.01, 0.0, 0.0], [40.0, 40.0, 3.0, 3.0, 0.05, 0.005, 0.4])
assert r0.regime_label == "bistable" and r1.regime_label == "burden_collapse", (r0, r1)

print("ALL A100 float64 Diffrax analytical bifurcation checkpoints PASSED!")"""
        ),
        _code_cell(
            """# Cell 5: Full 560,000-Sample Deterministic ODE Sweep (Incremental Parquet Checkpointing)
import gc, json, time
import numpy as np
import pandas as pd

from biocircuit_regimes_bench import CIRCUIT_IDS
from biocircuit_regimes_bench.circuits import CIRCUIT_SPECS
from biocircuit_regimes_bench.sampler import sample_parameters
from biocircuit_regimes_bench.solver import solve_batch_ode_jax, compress_trajectory
from biocircuit_regimes_bench.classifier import classify_circuit_run, compute_empirical_r_index
from biocircuit_regimes_bench.splits import assign_splits

assert SAMPLES_PER_CIRCUIT % SHARD_SIZE == 0
n_shards = SAMPLES_PER_CIRCUIT // SHARD_SIZE
dataset_summary = {}

t_global = time.time()
for cid in CIRCUIT_IDS:
    spec = CIRCUIT_SPECS[cid]
    param_names = [p.name for p in spec.params]
    c_shard_dir = SHARD_DIR / cid
    c_traj_dir = TRAJ_DIR / cid
    c_shard_dir.mkdir(parents=True, exist_ok=True)
    c_traj_dir.mkdir(parents=True, exist_ok=True)
    final_path = FINAL_DIR / f"{cid}.parquet"

    print(f"\\n========== Circuit: {cid} ({SAMPLES_PER_CIRCUIT:,} samples, {n_shards} shards) ==========")
    c_t0 = time.time()

    for shard_idx in range(n_shards):
        shard_path = c_shard_dir / f"shard_{shard_idx:03d}.parquet"
        traj_path = c_traj_dir / f"traj_{shard_idx:03d}.parquet"
        if shard_path.exists() and traj_path.exists():
            print(f"  [Resume] Skipping existing {shard_path.name}")
            continue

        s_t0 = time.time()
        offset = shard_idx * SHARD_SIZE
        params_shard = sample_parameters(cid, SHARD_SIZE, seed=GLOBAL_SEED, offset=offset, prefer_scipy=True)

        rows = []
        traj_rows = []
        for b_start in range(0, SHARD_SIZE, JAX_BATCH_SIZE):
            b_end = min(b_start + JAX_BATCH_SIZE, SHARD_SIZE)
            p_batch = params_shard[b_start:b_end]
            ts, trajs, div, eigs = solve_batch_ode_jax(cid, p_batch)
            ts_list = ts.tolist()

            for i in range(len(p_batch)):
                res = classify_circuit_run(
                    cid,
                    p_batch[i],
                    ts_list,
                    trajs[i].tolist(),
                    div[i].tolist(),
                    eigs[i].tolist(),
                )
                row = {"sample_id": offset + b_start + i, "circuit_id": cid}
                for pname, pval in zip(param_names, p_batch[i]):
                    row[pname] = float(pval)
                row.update(res.to_dict())
                rows.append(row)

                # Store 64-pt float32 compressed primary observable trajectory (IC 0)
                obs_series = trajs[i, 0, :, spec.observable_idx]
                comp = compress_trajectory(obs_series.tolist(), target_len=64) if not div[i, 0] else [float("nan")] * 64
                traj_rows.append({
                    "sample_id": offset + b_start + i,
                    "regime_label": res.regime_label,
                    "traj_64": np.asarray(comp, dtype=np.float32).tolist(),
                })

        df_shard = pd.DataFrame(rows)
        df_shard.to_parquet(shard_path, index=False, compression="zstd")
        pd.DataFrame(traj_rows).to_parquet(traj_path, index=False, compression="zstd")
        dt_s = time.time() - s_t0
        r_part = compute_empirical_r_index(df_shard["regime_label"].tolist())
        top_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in r_part.items())
        print(f"  [Saved] {shard_path.name} ({SHARD_SIZE:,} runs in {dt_s:.1f}s) | {top_str}")
        del rows, traj_rows, df_shard
        gc.collect()

    # Merge all shards for this circuit and assign deterministic ID & OOD splits
    shard_files = sorted(c_shard_dir.glob("shard_*.parquet"))
    df_full = pd.concat([pd.read_parquet(p) for p in shard_files], ignore_index=True)
    params_mat = df_full[param_names].to_numpy().tolist()
    labels_list = df_full["regime_label"].tolist()
    split_id, split_ood = assign_splits(cid, params_mat, labels_list, seed=GLOBAL_SEED)
    df_full["split_id"] = split_id
    df_full["split_ood"] = split_ood
    df_full.to_parquet(final_path, index=False, compression="zstd")

    r_full = compute_empirical_r_index(labels_list)
    dataset_summary[cid] = {
        "n_samples": int(len(df_full)),
        "elapsed_sec": round(time.time() - c_t0, 1),
        "empirical_r_index": {k: round(v, 5) for k, v in r_full.items()},
        "split_id_counts": df_full["split_id"].value_counts().to_dict(),
        "split_ood_counts": df_full["split_ood"].value_counts().to_dict(),
    }
    print(f"  ==> Merged {final_path.name} ({len(df_full):,} rows) | R-index: {dataset_summary[cid]['empirical_r_index']}")

(RESULTS_DIR / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2))
print(f"\\nCompleted 560k ODE sweep in {(time.time() - t_global)/60.0:.1f} min!")"""
        ),
        _code_cell(
            """# Cell 6: 35,000-Sample Chemical Langevin SDE Noise-Robustness Sub-Benchmark
import time, json
import numpy as np
import pandas as pd
from biocircuit_regimes_bench import CIRCUIT_IDS
from biocircuit_regimes_bench.circuits import CIRCUIT_SPECS
from biocircuit_regimes_bench.solver import solve_batch_sde_boundary_jax

sde_summary = {}
t_sde = time.time()

for cid in CIRCUIT_IDS:
    sde_out = FINAL_DIR / f"{cid}_sde.parquet"
    if sde_out.exists():
        print(f"[Resume] Skipping existing {sde_out.name}")
        continue

    spec = CIRCUIT_SPECS[cid]
    param_names = [p.name for p in spec.params]
    df_ode = pd.read_parquet(FINAL_DIR / f"{cid}.parquet")

    # Stratified sample prioritizing non-trivial boundary regimes + monostable baseline
    rng = np.random.default_rng(GLOBAL_SEED + len(cid))
    picked_idx = []
    groups = df_ode.groupby("regime_label").indices
    per_group = max(200, SDE_SAMPLES_PER_CIRCUIT // max(len(groups), 1))
    for lab, idxs in groups.items():
        if lab == "diverged":
            continue
        take = min(len(idxs), per_group)
        picked_idx.extend(rng.choice(idxs, size=take, replace=False).tolist())
    # Top up to exact SDE_SAMPLES_PER_CIRCUIT
    if len(picked_idx) < SDE_SAMPLES_PER_CIRCUIT:
        rem = list(set(range(len(df_ode))) - set(picked_idx))
        extra = rng.choice(rem, size=SDE_SAMPLES_PER_CIRCUIT - len(picked_idx), replace=False).tolist()
        picked_idx.extend(extra)
    picked_idx = picked_idx[:SDE_SAMPLES_PER_CIRCUIT]

    sub = df_ode.iloc[picked_idx].reset_index(drop=True)
    params_mat = sub[param_names].to_numpy().tolist()
    labels_sub = sub["regime_label"].tolist()

    all_fin, all_cv, all_amp, all_disp, all_basin, all_std = [], [], [], [], [], []
    for b0 in range(0, len(params_mat), SDE_BATCH_SIZE):
        b1 = min(b0 + SDE_BATCH_SIZE, len(params_mat))
        res_sde = solve_batch_sde_boundary_jax(
            cid,
            params_mat[b0:b1],
            noise_sigma=0.08,
            n_replicates=SDE_REPLICATES,
            seed=GLOBAL_SEED + b0,
            dt=None,
            regime_labels=labels_sub[b0:b1],
        )
        all_fin.extend(res_sde["sde_finite_fraction"])
        all_cv.extend(res_sde["sde_between_rep_cv"])
        all_amp.extend(res_sde["sde_within_rep_amp"])
        all_disp.extend(res_sde["sde_tail_dispersion_fraction"])
        all_basin.extend(res_sde["sde_basin_switching_rate"])
        all_std.extend(res_sde["sde_mean_tail_std"])

    sub["sde_finite_fraction"] = all_fin
    sub["sde_between_rep_cv"] = all_cv
    sub["sde_within_rep_amp"] = all_amp
    sub["sde_tail_dispersion_fraction"] = all_disp
    sub["sde_basin_switching_rate"] = all_basin
    sub["sde_switching_fraction"] = all_disp
    sub["sde_mean_tail_std"] = all_std
    sub.to_parquet(sde_out, index=False, compression="zstd")

    cv_arr = np.asarray(all_cv, dtype=np.float64)
    disp_arr = np.asarray(all_disp, dtype=np.float64)
    basin_arr = np.asarray(all_basin, dtype=np.float64)
    cv_fin = cv_arr[np.isfinite(cv_arr)]
    disp_fin = disp_arr[np.isfinite(disp_arr)]
    basin_fin = basin_arr[np.isfinite(basin_arr)]
    sde_summary[cid] = {
        "n_sde_samples": int(len(sub)),
        "mean_finite_fraction": round(float(np.mean(all_fin)), 4),
        "mean_tail_dispersion_fraction": round(float(np.mean(disp_fin)), 4) if len(disp_fin) else None,
        "mean_basin_switching_rate": round(float(np.mean(basin_fin)), 4) if len(basin_fin) else None,
        "mean_between_rep_cv": round(float(np.mean(cv_fin)), 4) if len(cv_fin) else None,
        "median_between_rep_cv": round(float(np.median(cv_fin)), 4) if len(cv_fin) else None,
    }
    print(f"  [SDE Saved] {sde_out.name} | finite={sde_summary[cid]['mean_finite_fraction']:.4f}, basin_sw={sde_summary[cid]['mean_basin_switching_rate']}, med_cv={sde_summary[cid]['median_between_rep_cv']}")

(RESULTS_DIR / "sde_summary.json").write_text(json.dumps(sde_summary, indent=2))
print(f"Completed 35k SDE benchmark in {(time.time() - t_sde)/60.0:.1f} min!")"""
        ),
        _code_cell(
            """# Cell 7: Run Lightweight SciML Baselines (1: XGBoost & ResMLP; 2: cVAE Inverse Design + ODE Verify)
import json, time
import pandas as pd
from biocircuit_regimes_bench import CIRCUIT_IDS
from biocircuit_regimes_bench.baselines import (
    run_classification_baselines,
    run_inverse_design_cvae_baseline,
)

TARGET_DESIGN_REGIME = {
    "toggle_switch": "bistable",
    "repressilator": "sustained_oscillation",
    "i1_ffl": "adaptation_pulse",
    "auto_activator": "bistable",
    "activator_repressor": "sustained_oscillation",
    "burden_toggle": "bistable",
    "burden_repressilator": "sustained_oscillation",
}

baselines_report = {}
t_b = time.time()

for cid in CIRCUIT_IDS:
    df = pd.read_parquet(FINAL_DIR / f"{cid}.parquet")
    print(f"\\n--- Baselines for {cid} ---")
    cls_res = run_classification_baselines(cid, df, seed=GLOBAL_SEED)
    inv_res = run_inverse_design_cvae_baseline(
        cid, df, target_regime=TARGET_DESIGN_REGIME[cid], n_design_samples=256, seed=GLOBAL_SEED
    )
    baselines_report[cid] = {
        "classification": cls_res,
        "inverse_design": inv_res,
    }
    print("  Classification:", cls_res)
    print("  Inverse Design:", inv_res)

(RESULTS_DIR / "baselines_summary.json").write_text(json.dumps(baselines_report, indent=2))
print(f"\\nBaselines completed in {(time.time() - t_b)/60.0:.1f} min!")"""
        ),
        _code_cell(
            """# Cell 8: Generate Publication-Grade All-English Matplotlib Figures (300 DPI PNG + PDF)
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from biocircuit_regimes_bench import CIRCUIT_IDS
from biocircuit_regimes_bench.circuits import CIRCUIT_SPECS

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe Okabe-Ito inspired scientific palette
REGIME_COLORS = {
    "monostable": "#94A3B8",
    "bistable": "#0284C7",
    "sustained_oscillation": "#EA580C",
    "damped_oscillation": "#D97706",
    "adaptation_pulse": "#059669",
    "burden_collapse": "#DC2626",
    "diverged": "#1E293B",
    "unconverged_transient": "#CBD5E1",
}

AXIS_PAIRS = {
    "toggle_switch": ("alpha1", "n1"),
    "repressilator": ("alpha", "n"),
    "i1_ffl": ("gamma_Y", "fold_X"),
    "auto_activator": ("alpha", "n"),
    "activator_repressor": ("alpha_A", "gamma_R"),
    "burden_toggle": ("alpha1", "kappa_b"),
    "burden_repressilator": ("alpha", "kappa_b"),
}

# Figure 1: 7-Circuit 2D Phase-Diagram Projection Grid
fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), dpi=300)
axes_flat = axes.ravel()
for idx, cid in enumerate(CIRCUIT_IDS):
    ax = axes_flat[idx]
    spec = CIRCUIT_SPECS[cid]
    df = pd.read_parquet(FINAL_DIR / f"{cid}.parquet").sample(n=6000, random_state=GLOBAL_SEED)
    px, py = AXIS_PAIRS[cid]
    px_spec = next(p for p in spec.params if p.name == px)
    py_spec = next(p for p in spec.params if p.name == py)

    for lab, sub in df.groupby("regime_label"):
        ax.scatter(
            sub[px], sub[py], s=4.5, alpha=0.65, linewidths=0,
            color=REGIME_COLORS.get(lab, "#64748B"), label=lab.replace("_", " ")
        )
    if px_spec.scale == "log":
        ax.set_xscale("log")
    if py_spec.scale == "log":
        ax.set_yscale("log")
    ax.set_xlabel(px)
    ax.set_ylabel(py)
    ax.set_title(spec.display_name, fontsize=10, fontweight="bold")

# Legend in 8th subplot
axes_flat[7].axis("off")
handles = [
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=7, label=lab.replace("_", " "))
    for lab, col in REGIME_COLORS.items() if lab != "unconverged_transient"
]
axes_flat[7].legend(handles=handles, loc="center", frameon=False, title="Dynamical Regime", fontsize=9)
fig.suptitle("Biocircuit-Regimes-Bench: 2D Parameter Phase Diagrams (float64 Diffrax)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_phase_diagrams_grid.png", dpi=300)
fig.savefig(FIG_DIR / "fig1_phase_diagrams_grid.pdf")
plt.close(fig)

# Figure 2: Empirical Realizability Index (R-index) Comparison
ds_summary = json.loads((RESULTS_DIR / "dataset_summary.json").read_text())
regimes_order = ["monostable", "bistable", "sustained_oscillation", "damped_oscillation", "adaptation_pulse", "burden_collapse"]
fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
x_pos = np.arange(len(CIRCUIT_IDS))
bottom = np.zeros(len(CIRCUIT_IDS))
for reg in regimes_order:
    vals = np.array([ds_summary[c]["empirical_r_index"].get(reg, 0.0) for c in CIRCUIT_IDS])
    ax.bar(x_pos, vals, bottom=bottom, color=REGIME_COLORS[reg], label=reg.replace("_", " "), width=0.62)
    bottom += vals
ax.set_xticks(x_pos)
ax.set_xticklabels([CIRCUIT_SPECS[c].display_name for c in CIRCUIT_IDS], rotation=20, ha="right")
ax.set_ylabel("Empirical Regime Volume Fraction (R-index Proxy)")
ax.set_ylim(0, 1.05)
ax.set_title("Log-Parameter Regime Volume & Host-Burden Erosion Across 7 Biocircuits", fontweight="bold")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_empirical_r_index.png", dpi=300)
fig.savefig(FIG_DIR / "fig2_empirical_r_index.pdf")
plt.close(fig)

# Figure 3: Baselines Overview (ID vs OOD Macro-F1 + Inverse Design ODE-Verified Success Rate)
b_summary = json.loads((RESULTS_DIR / "baselines_summary.json").read_text())
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=300)
w = 0.22
xgb_id = [b_summary[c]["classification"]["in_distribution"]["xgb_macro_f1"] for c in CIRCUIT_IDS]
xgb_ood = [b_summary[c]["classification"]["ood_parameter"]["xgb_macro_f1"] for c in CIRCUIT_IDS]
mlp_id = [b_summary[c]["classification"]["in_distribution"]["mlp_macro_f1"] for c in CIRCUIT_IDS]
mlp_ood = [b_summary[c]["classification"]["ood_parameter"]["mlp_macro_f1"] for c in CIRCUIT_IDS]

ax1.bar(x_pos - 1.5*w, xgb_id, w, label="XGBoost (ID)", color="#0284C7")
ax1.bar(x_pos - 0.5*w, xgb_ood, w, label="XGBoost (OOD)", color="#7DD3FC")
ax1.bar(x_pos + 0.5*w, mlp_id, w, label="ResMLP (ID)", color="#EA580C")
ax1.bar(x_pos + 1.5*w, mlp_ood, w, label="ResMLP (OOD)", color="#FDBA74")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([c.replace("_", "\\n") for c in CIRCUIT_IDS], fontsize=8)
ax1.set_ylabel("Macro-F1 Score")
ax1.set_ylim(0, 1.05)
ax1.set_title("Baseline 1: Regime Classification (ID vs OOD)", fontweight="bold")
ax1.legend(frameon=False, fontsize=8)

inv_sr = [b_summary[c]["inverse_design"].get("ode_verified_success_rate", 0.0) for c in CIRCUIT_IDS]
ax2.bar(x_pos, inv_sr, width=0.55, color="#059669")
ax2.set_xticks(x_pos)
ax2.set_xticklabels([c.replace("_", "\\n") for c in CIRCUIT_IDS], fontsize=8)
ax2.set_ylabel("ODE-Verified Design Success Rate")
ax2.set_ylim(0, 1.05)
ax2.set_title("Baseline 2: cVAE Inverse Design (Diffrax Re-Simulation)", fontweight="bold")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_baselines_summary.png", dpi=300)
fig.savefig(FIG_DIR / "fig3_baselines_summary.pdf")
plt.close(fig)

print("All publication figures saved to:", FIG_DIR)"""
        ),
        _code_cell(
            """# Cell 9 (OPTIONAL): Direct Upload to Hugging Face Hub if PUSH_TO_HF=True
if PUSH_TO_HF:
    from google.colab import userdata
    from huggingface_hub import HfApi
    hf_token = userdata.get("HF_TOKEN")
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=HF_REPO_ID, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(FINAL_DIR),
        path_in_repo="data",
        repo_id=HF_REPO_ID,
        repo_type="dataset",
    )
    api.upload_folder(
        folder_path=str(RESULTS_DIR),
        path_in_repo="results",
        repo_id=HF_REPO_ID,
        repo_type="dataset",
    )
    print(f"Uploaded Parquet shards and summaries to https://huggingface.co/datasets/{HF_REPO_ID}")
else:
    print("PUSH_TO_HF is False. All Parquet files & figures are stored safely in Google Drive.")"""
        ),
        _code_cell(
            """# Cell 10 (MANDATORY CU GUARDRAIL): Flush Drive & Auto-Release A100 Runtime
import time
print("Sprint finished! Syncing Google Drive buffers for 5 seconds before releasing A100 GPU...")
time.sleep(5)
from google.colab import runtime
runtime.unassign()"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "A100",
                "machine_shape": "hm",
            },
        },
        "cells": cells,
    }

    nb_path = ROOT / "notebooks" / "colab_a100_run.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    print(f"Generated Colab A100 notebook -> {nb_path} ({nb_path.stat().st_size:,} bytes)")
    return nb_path


if __name__ == "__main__":
    build_notebook()
