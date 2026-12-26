"""Biocircuit-Regimes-Bench: Synthetic Biology Dynamical Phase-Diagram & Inverse Design Benchmark."""

__version__ = "0.1.0"

CIRCUIT_IDS = (
    "toggle_switch",
    "repressilator",
    "i1_ffl",
    "auto_activator",
    "activator_repressor",
    "burden_toggle",
    "burden_repressilator",
)

REGIME_LABELS = (
    "monostable",
    "bistable",
    "sustained_oscillation",
    "damped_oscillation",
    "adaptation_pulse",
    "burden_collapse",
    "diverged",
    "unconverged_transient",
)
