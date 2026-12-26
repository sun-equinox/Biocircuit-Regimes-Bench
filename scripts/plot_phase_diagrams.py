"""Generate 300 DPI PNG and vector PDF figures from benchmark outputs.

Figures produced:
  - fig1_phase_diagrams_grid.{png,pdf}  (generated when --data-dir with Parquet shards is provided)
  - fig2_empirical_r_index.{png,pdf}
  - fig3_baselines_id_vs_ood.{png,pdf}
  - fig4_sde_noise_robustness.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

CIRCUIT_ORDER = [
    "toggle_switch",
    "repressilator",
    "i1_ffl",
    "auto_activator",
    "activator_repressor",
    "burden_toggle",
    "burden_repressilator",
]

CIRCUIT_LABELS = {
    "toggle_switch": "Toggle Switch",
    "repressilator": "Repressilator",
    "i1_ffl": "I1-FFL",
    "auto_activator": "Auto-Activator",
    "activator_repressor": "Act-Rep Osc.",
    "burden_toggle": "Burden Toggle",
    "burden_repressilator": "Burden Repress.",
}

AXIS_PAIRS = {
    "toggle_switch": ("alpha1", "n1", True, False),
    "repressilator": ("alpha", "n", True, False),
    "i1_ffl": ("gamma_Y", "fold_X", True, True),
    "auto_activator": ("alpha", "n", True, False),
    "activator_repressor": ("alpha_A", "gamma_R", True, True),
    "burden_toggle": ("alpha1", "kappa_b", True, True),
    "burden_repressilator": ("alpha", "kappa_b", True, True),
}

REGIME_COLORS = {
    "monostable": "#94A3B8",
    "bistable": "#0284C7",
    "sustained_oscillation": "#EA580C",
    "damped_oscillation": "#D97706",
    "adaptation_pulse": "#059669",
    "burden_collapse": "#DC2626",
    "unconverged_transient": "#CBD5E1",
    "diverged": "#1E293B",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
        }
    )


def plot_phase_diagrams_grid(data_dir: Path, out_dir: Path, max_points: int = 6000, seed: int = 42) -> None:
    import pandas as pd

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), dpi=300)
    axes_flat = axes.ravel()

    for idx, cid in enumerate(CIRCUIT_ORDER):
        ax = axes_flat[idx]
        parquet_path = data_dir / f"{cid}.parquet"
        if not parquet_path.exists():
            ax.set_title(f"{CIRCUIT_LABELS[cid]} (missing parquet)")
            ax.axis("off")
            continue

        df = pd.read_parquet(parquet_path)
        if len(df) > max_points:
            df = df.sample(n=max_points, random_state=seed)
        px, py, log_x, log_y = AXIS_PAIRS[cid]
        for lab, sub in df.groupby("regime_label"):
            ax.scatter(
                sub[px],
                sub[py],
                s=4.5,
                alpha=0.65,
                linewidths=0,
                color=REGIME_COLORS.get(lab, "#64748B"),
                label=lab.replace("_", " "),
            )
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel(px)
        ax.set_ylabel(py)
        ax.set_title(CIRCUIT_LABELS[cid], fontsize=10, fontweight="bold")

    axes_flat[7].axis("off")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=7, label=lab.replace("_", " "))
        for lab, col in REGIME_COLORS.items()
        if lab != "unconverged_transient"
    ]
    axes_flat[7].legend(handles=handles, loc="center", frameon=False, title="Dynamical Regime", fontsize=9)
    fig.suptitle("Biocircuit-Regimes-Bench: 2D Parameter Phase Diagrams (float64)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_phase_diagrams_grid.png", dpi=300)
    fig.savefig(out_dir / "fig1_phase_diagrams_grid.pdf")
    plt.close(fig)


def plot_r_index(dataset_summary: Dict, out_dir: Path) -> None:
    regimes = [
        "monostable",
        "bistable",
        "sustained_oscillation",
        "damped_oscillation",
        "adaptation_pulse",
        "burden_collapse",
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    x = np.arange(len(CIRCUIT_ORDER))
    bottom = np.zeros(len(CIRCUIT_ORDER))
    for reg in regimes:
        vals = np.array(
            [dataset_summary[c]["empirical_r_index"].get(reg, 0.0) for c in CIRCUIT_ORDER]
        )
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.6,
            color=REGIME_COLORS[reg],
            label=reg.replace("_", " ").title(),
        )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=18, ha="right")
    ax.set_ylabel("Empirical Regime Volume Fraction")
    ax.set_ylim(0, 1.06)
    ax.set_title(
        "Empirical Regime Fractions Across 7 Synthetic Biocircuits (560,000 float64 ODE Runs)",
        fontweight="bold",
    )
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
    fig.savefig(out_dir / "fig2_empirical_r_index.png", dpi=300)
    fig.savefig(out_dir / "fig2_empirical_r_index.pdf")
    plt.close(fig)


def plot_baselines(baselines_summary: Dict, out_dir: Path) -> None:
    x = np.arange(len(CIRCUIT_ORDER))
    w = 0.2
    xgb_id = [baselines_summary[c]["classification"]["in_distribution"]["xgb_macro_f1"] for c in CIRCUIT_ORDER]
    xgb_ood = [baselines_summary[c]["classification"]["ood_parameter"]["xgb_macro_f1"] for c in CIRCUIT_ORDER]
    mlp_id = [baselines_summary[c]["classification"]["in_distribution"]["mlp_macro_f1"] for c in CIRCUIT_ORDER]
    mlp_ood = [baselines_summary[c]["classification"]["ood_parameter"]["mlp_macro_f1"] for c in CIRCUIT_ORDER]
    inv_sr = [baselines_summary[c]["inverse_design"]["ode_verified_success_rate"] for c in CIRCUIT_ORDER]
    inv_err = [baselines_summary[c]["inverse_design"]["median_observable_rel_error"] for c in CIRCUIT_ORDER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)

    ax1.bar(x - 1.5 * w, xgb_id, w, label="XGBoost (ID)", color="#0284C7")
    ax1.bar(x - 0.5 * w, xgb_ood, w, label="XGBoost (OOD)", color="#7DD3FC")
    ax1.bar(x + 0.5 * w, mlp_id, w, label="ResMLP (ID)", color="#EA580C")
    ax1.bar(x + 1.5 * w, mlp_ood, w, label="ResMLP (OOD)", color="#FDBA74")
    ax1.set_xticks(x)
    ax1.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=20, ha="right")
    ax1.set_ylabel("Macro-F1 Score")
    ax1.set_ylim(0, 1.08)
    ax1.set_title("Baseline 1: Regime Classification (ID vs. OOD)", fontweight="bold")
    ax1.legend(frameon=False, ncol=2, fontsize=8)

    bars = ax2.bar(x, inv_sr, width=0.55, color="#059669", label="ODE-Verified Success Rate")
    for bar, err in zip(bars, inv_err):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"err {err * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#334155",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=20, ha="right")
    ax2.set_ylabel("ODE-Verified Design Success Rate")
    ax2.set_ylim(0, 1.12)
    ax2.set_title("Baseline 2: cVAE Inverse Design (ODE Re-Simulation)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_baselines_id_vs_ood.png", dpi=300)
    fig.savefig(out_dir / "fig3_baselines_id_vs_ood.pdf")
    plt.close(fig)


def plot_sde(sde_summary: Dict, out_dir: Path) -> None:
    x = np.arange(len(CIRCUIT_ORDER))
    sw = [sde_summary[c]["mean_switching_fraction"] for c in CIRCUIT_ORDER]
    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=300)
    ax.bar(x, sw, width=0.55, color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=18, ha="right")
    ax.set_ylabel("Mean Replicate Tail-Dispersion Fraction (sigma = 0.08)")
    ax.set_ylim(0, 0.72)
    ax.set_title("Chemical Langevin SDE Replicate Dispersion (35,000 Runs, 8 Paths)", fontweight="bold")
    for xi, val in zip(x, sw):
        ax.text(xi, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    fig.savefig(out_dir / "fig4_sde_noise_robustness.png", dpi=300)
    fig.savefig(out_dir / "fig4_sde_noise_robustness.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Biocircuit-Regimes-Bench figures.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory with summary JSON files")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional directory with Parquet shards for Fig 1")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"), help="Output directory for PNG/PDF figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    ds = json.loads((args.results_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    bl = json.loads((args.results_dir / "baselines_summary.json").read_text(encoding="utf-8"))
    sde = json.loads((args.results_dir / "sde_summary.json").read_text(encoding="utf-8"))

    if args.data_dir is not None:
        plot_phase_diagrams_grid(args.data_dir, args.out_dir)
    plot_r_index(ds, args.out_dir)
    plot_baselines(bl, args.out_dir)
    plot_sde(sde, args.out_dir)
    print(f"Saved figures to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
