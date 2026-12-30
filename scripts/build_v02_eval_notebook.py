"""Generator for the fast Colab A100 v0.2 evaluation notebook (`notebooks/colab_v02_eval.ipynb`).

Reuses existing 560k ODE Parquet shards and 64-pt trajectories in Google Drive (~5-10 min,
~2-3 CU on A100) to compute:
  1. Matched-domain host-burden erosion (`results/burden_erosion_matched.json`)
  2. Clean Baseline 1 (val-selected, artifact-filtered) + Baseline 3 (64-pt Trajectory Surrogate)
     (`results/baselines_v02_summary.json`)
  3. Clean SDE v0.2 re-evaluation with stiff-safe dt & decoupled basin-switching vs tail-dispersion
     metrics (`final_parquet/*_sde.parquet` + `results/sde_v02_summary.json`)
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


def build_v02_notebook() -> Path:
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
    embedded_sources = {
        fname: (PKG_DIR / fname).read_text(encoding="utf-8") for fname in module_files
    }

    embed_code = "\n".join(
        [
            "from pathlib import Path",
            "import json, sys",
            "",
            "PKG_ROOT = Path('/content/biocircuit_regimes_bench')",
            "PKG_ROOT.mkdir(parents=True, exist_ok=True)",
            f"EMBEDDED_MODULES = {json.dumps(embedded_sources, ensure_ascii=True)}",
            "for filename, content in EMBEDDED_MODULES.items():",
            "    (PKG_ROOT / filename).write_text(content, encoding='utf-8')",
            "if '/content' not in sys.path:",
            "    sys.path.insert(0, '/content')",
            "import biocircuit_regimes_bench as brb",
            "print('Loaded biocircuit_regimes_bench v' + brb.__version__)",
        ]
    )

    cells: List[Dict[str, Any]] = [
        _md_cell(
            """# Biocircuit-Regimes-Bench v0.2 — Fast Evaluation & SDE Upgrade Notebook
### 合成生物电路动力学基准 v0.2 — 快速评测与 Itô SDE 升级 Notebook

**English**
Reuses the existing 560,000 ODE Parquet shards and 64-point trajectories in Google Drive
(`/content/drive/MyDrive/Biocircuit-Regimes-Bench/`). Estimated runtime on A100: **~6–10 minutes (~2–3 CU)** (or **~1–2 minutes** when Cells 4–5 are already saved on Drive).

Outputs written to Drive `results/`:
1. `burden_erosion_matched.json` — strictly matched-domain host-burden erosion by `kappa_b` strata
2. `baselines_v02_summary.json` — val-selected physical-regime Baseline 1 + 64-pt Trajectory Surrogate (Baseline 3)
3. `sde_v02_summary.json` & refreshed `final_parquet/*_sde.parquet` — Itô Euler-Maruyama (`diffrax.Euler`, `dt = 0.005 / 0.01`) with decoupled `sde_basin_switching_rate` vs `sde_tail_dispersion_fraction`

**简体中文**
复用 Google Drive 中已生成的 560,000 组 ODE Parquet 分片与 64 点轨迹（A100 约需 **6–10 分钟**；若 Cell 4–5 结果已存在且 `OVERWRITE_EXISTING = False`，仅刷新 SDE 约需 **1–2 分钟**）：
1. `burden_erosion_matched.json` — 按 `kappa_b` 分层的严格同域宿主负担侵蚀分析
2. `baselines_v02_summary.json` — 验证集早停选模的物理相态基线 1 与 64 点轨迹代理模型（基线 3）
3. `sde_v02_summary.json` 与刷新后的 `final_parquet/*_sde.parquet` — Itô Euler-Maruyama（`diffrax.Euler`）解耦跨盆切换与尾部离散指标"""
        ),
        _code_cell(
            """# Cell 1: GPU Check, Dependencies & float64 Activation
import subprocess, sys

subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "diffrax>=0.6.0", "equinox>=0.11.4", "pyarrow>=16.0.0",
    "xgboost>=2.1.0", "scikit-learn>=1.5.0", "scipy>=1.13.0"
])

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
assert jnp.ones((2,), dtype=jnp.float64).dtype == jnp.float64
print("JAX devices:", jax.devices())"""
        ),
        _code_cell(
            """# Cell 2: Mount Google Drive & Verify Existing 560k Parquet Shards
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')

DRIVE_OUT_DIR = Path('/content/drive/MyDrive/Biocircuit-Regimes-Bench')
TRAJ_DIR = DRIVE_OUT_DIR / 'trajectories'
FINAL_DIR = DRIVE_OUT_DIR / 'final_parquet'
RESULTS_DIR = DRIVE_OUT_DIR / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42
SDE_SAMPLES_PER_CIRCUIT = 5_000
SDE_REPLICATES = 8
SDE_BATCH_SIZE = 512
OVERWRITE_EXISTING = False  # Skips Cells 4 & 5 if their JSONs already exist on Drive

found = sorted(p.name for p in FINAL_DIR.glob('*.parquet') if not p.name.endswith('_sde.parquet'))
print("Found ODE Parquet files:", found)
assert len(found) == 7, f"Expected 7 ODE parquet files in {FINAL_DIR}, found {found}" """
        ),
        _code_cell(embed_code),
        _code_cell(
            """# Cell 4: Strictly Matched-Domain Host-Burden Erosion Analysis
import json
import pandas as pd
from biocircuit_regimes_bench.analysis import compute_matched_domain_burden_erosion

burden_path = RESULTS_DIR / "burden_erosion_matched.json"
if burden_path.exists() and not OVERWRITE_EXISTING:
    print(f"[Resume] {burden_path.name} already exists (set OVERWRITE_EXISTING=True to recompute).")
else:
    burden_report = {}
    for cid, target_reg in (
        ("burden_toggle", "bistable"),
        ("burden_repressilator", "sustained_oscillation"),
    ):
        df = pd.read_parquet(FINAL_DIR / f"{cid}.parquet")
        res = compute_matched_domain_burden_erosion(df, target_regime=target_reg)
        burden_report[cid] = res
        ref = res["near_zero_reference"]
        ov = res["overall"]
        print(f"\\n=== {cid} (target={target_reg}) ===")
        print(f"  Near-zero ref (kappa_b,c_r < {ref['threshold']}): n={ref['n_samples']:,}, target={ref['target_regime_fraction']*100:.2f}%, collapse={ref['burden_collapse_fraction']*100:.2f}%")
        print(f"  Overall: target={ov['target_regime_fraction']*100:.2f}%, rel_erosion={ov['relative_erosion_vs_near_zero_pct']:.2f}%")
        for s in res["kappa_b_strata"]:
            print(f"    {s['stratum']:24s} | n={s['n_samples']:6,d} | target={s['target_regime_fraction']*100:6.2f}% | collapse={s['burden_collapse_fraction']*100:6.2f}% | erosion={s['relative_erosion_vs_near_zero_pct']:6.2f}%")

    burden_path.write_text(json.dumps(burden_report, indent=2) + "\\n")
    print("\\nSaved results/burden_erosion_matched.json")"""
        ),
        _code_cell(
            """# Cell 5: v0.2 Baselines (Clean Physical-Regime Baseline 1 + 64-pt Trajectory Surrogate Baseline 3)
import json, time
import pandas as pd
from biocircuit_regimes_bench import CIRCUIT_IDS
from biocircuit_regimes_bench.baselines import (
    run_classification_baselines,
    run_trajectory_surrogate_baseline,
)

v02_path = RESULTS_DIR / "baselines_v02_summary.json"
if v02_path.exists() and not OVERWRITE_EXISTING:
    print(f"[Resume] {v02_path.name} already exists (set OVERWRITE_EXISTING=True to recompute).")
else:
    v02_baselines = {}
    t0 = time.time()

    for cid in CIRCUIT_IDS:
        c_t0 = time.time()
        df = pd.read_parquet(FINAL_DIR / f"{cid}.parquet")
        traj_files = sorted((TRAJ_DIR / cid).glob("traj_*.parquet"))
        traj_df = pd.concat([pd.read_parquet(p) for p in traj_files], ignore_index=True)

        cls_phys = run_classification_baselines(cid, df, seed=GLOBAL_SEED, exclude_artifacts=True)
        traj_res = run_trajectory_surrogate_baseline(cid, df, traj_df, seed=GLOBAL_SEED, epochs=25)

        v02_baselines[cid] = {
            "classification_physical_only": cls_phys,
            "trajectory_surrogate": traj_res,
        }
        print(f"\\n--- {cid} ({time.time() - c_t0:.1f}s) ---")
        print("  Physical-Only Cls:", cls_phys)
        print("  Trajectory Surr. :", traj_res)

    v02_path.write_text(json.dumps(v02_baselines, indent=2) + "\\n")
    print(f"\\nCompleted v0.2 baselines in {(time.time() - t0)/60.0:.1f} min!")"""
        ),
        _code_cell(
            """# Cell 6: Clean SDE v0.2 Re-Evaluation (Itô Euler-Maruyama + Decoupled Basin Switching & Dispersion)
import json, time
import numpy as np
import pandas as pd
from biocircuit_regimes_bench import CIRCUIT_IDS
from biocircuit_regimes_bench.circuits import CIRCUIT_SPECS
from biocircuit_regimes_bench.solver import solve_batch_sde_boundary_jax

sde_v02_summary = {}
t_sde = time.time()

for cid in CIRCUIT_IDS:
    spec = CIRCUIT_SPECS[cid]
    param_names = [p.name for p in spec.params]
    df_ode = pd.read_parquet(FINAL_DIR / f"{cid}.parquet")

    rng = np.random.default_rng(GLOBAL_SEED + len(cid))
    picked_idx = []
    groups = df_ode.groupby("regime_label").indices
    per_group = max(200, SDE_SAMPLES_PER_CIRCUIT // max(len(groups), 1))
    for lab, idxs in groups.items():
        if lab in ("diverged", "unconverged_transient"):
            continue
        take = min(len(idxs), per_group)
        picked_idx.extend(rng.choice(idxs, size=take, replace=False).tolist())
    if len(picked_idx) < SDE_SAMPLES_PER_CIRCUIT:
        rem = list(set(range(len(df_ode))) - set(picked_idx))
        extra = rng.choice(rem, size=SDE_SAMPLES_PER_CIRCUIT - len(picked_idx), replace=False).tolist()
        picked_idx.extend(extra)
    picked_idx = picked_idx[:SDE_SAMPLES_PER_CIRCUIT]

    sub = df_ode.iloc[picked_idx].reset_index(drop=True)
    params_mat = sub[param_names].to_numpy().tolist()
    labels_sub = sub["regime_label"].tolist()

    cols = {
        "sde_finite_fraction": [],
        "sde_between_rep_cv": [],
        "sde_within_rep_amp": [],
        "sde_tail_dispersion_fraction": [],
        "sde_basin_switching_rate": [],
        "sde_mean_tail_std": [],
    }
    used_dt = None
    for b0 in range(0, len(params_mat), SDE_BATCH_SIZE):
        b1 = min(b0 + SDE_BATCH_SIZE, len(params_mat))
        res_sde = solve_batch_sde_boundary_jax(
            cid,
            params_mat[b0:b1],
            noise_sigma=0.08,
            n_replicates=SDE_REPLICATES,
            seed=GLOBAL_SEED + b0,
            dt=None,  # automatic Itô Euler-Maruyama dt: 0.005 for stiff oscillators, 0.01 otherwise
            regime_labels=labels_sub[b0:b1],
        )
        used_dt = res_sde["sde_dt"]
        for k in cols:
            cols[k].extend(res_sde[k])

    for k, v in cols.items():
        sub[k] = v
    sub["sde_switching_fraction"] = cols["sde_tail_dispersion_fraction"]
    sde_out = FINAL_DIR / f"{cid}_sde.parquet"
    sub.to_parquet(sde_out, index=False, compression="zstd")

    def _safe_stat(arr, fn):
        a = np.asarray(arr, dtype=np.float64)
        fin = a[np.isfinite(a)]
        return round(float(fn(fin)), 4) if len(fin) else None

    bistable_mask = [lab == "bistable" for lab in labels_sub]
    bistable_sw = [v for v, m in zip(cols["sde_basin_switching_rate"], bistable_mask) if m]

    sde_v02_summary[cid] = {
        "n_sde_samples": int(len(sub)),
        "sde_dt": float(used_dt),
        "mean_finite_fraction": _safe_stat(cols["sde_finite_fraction"], np.mean),
        "mean_tail_dispersion_fraction": _safe_stat(cols["sde_tail_dispersion_fraction"], np.mean),
        "mean_basin_switching_rate_all": _safe_stat(cols["sde_basin_switching_rate"], np.mean),
        "mean_basin_switching_rate_bistable": _safe_stat(bistable_sw, np.mean) if bistable_sw else None,
        "median_between_rep_cv": _safe_stat(cols["sde_between_rep_cv"], np.median),
        "mean_between_rep_cv": _safe_stat(cols["sde_between_rep_cv"], np.mean),
    }
    print(f"  [SDE v0.2] {cid:20s} | dt={used_dt} | finite={sde_v02_summary[cid]['mean_finite_fraction']} | basin_sw(bistable)={sde_v02_summary[cid]['mean_basin_switching_rate_bistable']} | med_cv={sde_v02_summary[cid]['median_between_rep_cv']}")

(RESULTS_DIR / "sde_v02_summary.json").write_text(json.dumps(sde_v02_summary, indent=2) + "\\n")
print(f"\\nCompleted SDE v0.2 re-evaluation in {(time.time() - t_sde)/60.0:.1f} min!")"""
        ),
        _code_cell(
            """# Cell 7: Sync Drive Buffers & Release A100 Runtime Automatically
import time
print("v0.2 evaluation complete! Syncing Drive for 5s before releasing A100...")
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
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
        },
        "cells": cells,
    }

    out_path = ROOT / "notebooks" / "colab_v02_eval.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated v0.2 fast eval notebook -> {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    build_v02_notebook()
