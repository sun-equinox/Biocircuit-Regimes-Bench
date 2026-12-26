"""Generate 300 DPI PNG and vector PDF figures from benchmark outputs.

Figures produced:
  - fig1_phase_diagrams_grid.{png,pdf}     (when --data-dir with Parquet shards is provided)
  - fig2_empirical_r_index.{png,pdf}
  - fig3_baselines_id_vs_ood.{png,pdf}     (uses v0.2 physical-regime F1 when available)
  - fig4_sde_noise_robustness.{png,pdf}    (uses sde_v02_summary.json if present, else v0.1)
  - fig5_burden_erosion_matched.{png,pdf}  (when burden_erosion_matched.json is present)
  - fig6_trajectory_surrogate.{png,pdf}    (when baselines_v02_summary.json is present)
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


def plot_baselines(
    baselines_summary: Dict,
    out_dir: Path,
    baselines_v02: Optional[Dict] = None,
) -> None:
    x = np.arange(len(CIRCUIT_ORDER))
    w = 0.2
    if baselines_v02 is not None:
        cls_src = {c: baselines_v02[c]["classification_physical_only"] for c in CIRCUIT_ORDER}
        cls_title = "Baseline 1: Physical-Regime Classification (ID vs. OOD)"
    else:
        cls_src = {c: baselines_summary[c]["classification"] for c in CIRCUIT_ORDER}
        cls_title = "Baseline 1: Regime Classification (ID vs. OOD)"

    xgb_id = [cls_src[c]["in_distribution"]["xgb_macro_f1"] for c in CIRCUIT_ORDER]
    xgb_ood = [cls_src[c]["ood_parameter"]["xgb_macro_f1"] for c in CIRCUIT_ORDER]
    mlp_id = [cls_src[c]["in_distribution"]["mlp_macro_f1"] for c in CIRCUIT_ORDER]
    mlp_ood = [cls_src[c]["ood_parameter"]["mlp_macro_f1"] for c in CIRCUIT_ORDER]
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
    ax1.set_title(cls_title, fontweight="bold")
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
    is_v02 = "mean_tail_dispersion_fraction" in sde_summary[CIRCUIT_ORDER[0]]
    if is_v02:
        disp = [float(sde_summary[c].get("mean_tail_dispersion_fraction") or 0.0) for c in CIRCUIT_ORDER]
        bist = [float(sde_summary[c].get("mean_basin_switching_rate_bistable") or 0.0) for c in CIRCUIT_ORDER]
        med_cv = [float(sde_summary[c].get("median_between_rep_cv") or 0.0) for c in CIRCUIT_ORDER]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5), dpi=300)
        w = 0.36
        ax1.bar(x - w / 2, disp, w, color="#0F766E", label="Tail Dispersion Frac.")
        ax1.bar(x + w / 2, bist, w, color="#EA580C", label="Bistable Basin Switching")
        ax1.set_xticks(x)
        ax1.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=20, ha="right")
        ax1.set_ylabel("Fraction of Replicates (sigma = 0.08)")
        ax1.set_ylim(0, max(0.11, max(disp + bist) + 0.02))
        ax1.set_title("Itô SDE Dispersion & Bistable Switching (100% Finite)", fontweight="bold")
        ax1.legend(frameon=False, fontsize=8)

        ax2.bar(x, med_cv, width=0.55, color="#0284C7")
        for xi, val in zip(x, med_cv):
            ax2.text(xi, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=20, ha="right")
        ax2.set_ylabel("Median Between-Replicate CV")
        ax2.set_ylim(0, max(0.085, max(med_cv) + 0.015))
        ax2.set_title("Demographic Noise Sensitivity (35,000 SDE Runs)", fontweight="bold")

        fig.tight_layout()
        fig.savefig(out_dir / "fig4_sde_noise_robustness.png", dpi=300)
        fig.savefig(out_dir / "fig4_sde_noise_robustness.pdf")
        plt.close(fig)
        return

    sw = [float(sde_summary[c].get("mean_switching_fraction") or 0.0) for c in CIRCUIT_ORDER]
    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=300)
    ax.bar(x, sw, width=0.55, color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=18, ha="right")
    ax.set_ylabel("Mean Replicate Tail-Dispersion Fraction (sigma = 0.08)")
    ax.set_ylim(0, max(0.72, max(sw) + 0.1))
    ax.set_title("Chemical Langevin SDE Replicate Dispersion (35,000 Runs, 8 Paths)", fontweight="bold")
    for xi, val in zip(x, sw):
        ax.text(xi, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    fig.savefig(out_dir / "fig4_sde_noise_robustness.png", dpi=300)
    fig.savefig(out_dir / "fig4_sde_noise_robustness.pdf")
    plt.close(fig)


def plot_burden_erosion(burden_summary: Dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    panels = [
        ("burden_toggle", "Burden-Coupled Toggle Switch", "Bistable Fraction", "#0284C7"),
        ("burden_repressilator", "Burden-Coupled Repressilator", "Sustained Osc. Fraction", "#EA580C"),
    ]
    for ax, (cid, title, target_label, target_col) in zip(axes, panels):
        data = burden_summary[cid]
        ref = data["near_zero_reference"]
        strata = data["kappa_b_strata"]
        labels = ["Near-Zero\n(<0.005 both)", "Low\n(<0.005)", "Mild\n(0.005-0.02)", "Moderate\n(0.02-0.1)", "High\n(>=0.1)"]
        target_vals = [ref["target_regime_fraction"]] + [s["target_regime_fraction"] for s in strata]
        collapse_vals = [ref["burden_collapse_fraction"]] + [s["burden_collapse_fraction"] for s in strata]

        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, target_vals, w, color=target_col, label=target_label)
        ax.bar(x + w / 2, collapse_vals, w, color="#DC2626", label="Burden Collapse")
        for xi, val in zip(x - w / 2, target_vals):
            ax.text(xi, val + 0.015, f"{val * 100:.1f}%", ha="center", va="bottom", fontsize=7.5)
        for xi, val in zip(x + w / 2, collapse_vals):
            if val >= 0.005:
                ax.text(xi, val + 0.015, f"{val * 100:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#991B1B")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Regime Volume Fraction")
        ax.set_ylim(0, 0.80)
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Matched-Domain Host-Resource Burden Erosion by Protein Load Stratum (kappa_b)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_burden_erosion_matched.png", dpi=300)
    fig.savefig(out_dir / "fig5_burden_erosion_matched.pdf")
    plt.close(fig)


def plot_trajectory_surrogate(baselines_v02: Dict, out_dir: Path) -> None:
    x = np.arange(len(CIRCUIT_ORDER))
    w = 0.36
    id_l2 = [baselines_v02[c]["trajectory_surrogate"]["in_distribution"]["median_rel_l2"] for c in CIRCUIT_ORDER]
    ood_l2 = [baselines_v02[c]["trajectory_surrogate"]["ood_parameter"]["median_rel_l2"] for c in CIRCUIT_ORDER]
    id_rmse = [baselines_v02[c]["trajectory_surrogate"]["in_distribution"]["log1p_rmse"] for c in CIRCUIT_ORDER]
    ood_rmse = [baselines_v02[c]["trajectory_surrogate"]["ood_parameter"]["log1p_rmse"] for c in CIRCUIT_ORDER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=300)

    ax1.bar(x - w / 2, id_l2, w, color="#0284C7", label="ID Test")
    ax1.bar(x + w / 2, ood_l2, w, color="#EA580C", label="OOD Parameter Test")
    ax1.set_xticks(x)
    ax1.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=20, ha="right")
    ax1.set_ylabel("Median Relative L2 Error (Lower is Better)")
    ax1.set_ylim(0, 0.78)
    ax1.set_title("Baseline 3: 64-pt Trajectory Surrogate (Median Rel. L2)", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8)

    ax2.bar(x - w / 2, id_rmse, w, color="#0F766E", label="ID Test")
    ax2.bar(x + w / 2, ood_rmse, w, color="#D97706", label="OOD Parameter Test")
    ax2.set_xticks(x)
    ax2.set_xticklabels([CIRCUIT_LABELS[c] for c in CIRCUIT_ORDER], rotation=20, ha="right")
    ax2.set_ylabel("log1p Trajectory RMSE (Lower is Better)")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Baseline 3: 64-pt Trajectory Surrogate (log1p RMSE)", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_trajectory_surrogate.png", dpi=300)
    fig.savefig(out_dir / "fig6_trajectory_surrogate.pdf")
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

    v02_path = args.results_dir / "baselines_v02_summary.json"
    bl_v02 = json.loads(v02_path.read_text(encoding="utf-8")) if v02_path.exists() else None

    sde_v02_path = args.results_dir / "sde_v02_summary.json"
    sde_path = sde_v02_path if sde_v02_path.exists() else (args.results_dir / "sde_summary.json")
    sde = json.loads(sde_path.read_text(encoding="utf-8"))

    if args.data_dir is not None:
        plot_phase_diagrams_grid(args.data_dir, args.out_dir)
    plot_r_index(ds, args.out_dir)
    plot_baselines(bl, args.out_dir, baselines_v02=bl_v02)
    plot_sde(sde, args.out_dir)

    burden_path = args.results_dir / "burden_erosion_matched.json"
    if burden_path.exists():
        plot_burden_erosion(json.loads(burden_path.read_text(encoding="utf-8")), args.out_dir)
    if bl_v02 is not None:
        plot_trajectory_surrogate(bl_v02, args.out_dir)

    print(f"Saved figures to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
