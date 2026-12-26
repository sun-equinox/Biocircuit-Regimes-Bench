"""Biocircuit-Regimes-Bench: Synthetic Biology Dynamical Phase-Diagram & Inverse Design Benchmark."""

from .circuits import (
    CIRCUIT_REGISTRY,
    CIRCUIT_SPECS,
    CircuitSpec,
    ParamSpec,
    list_circuits,
    register_circuit,
)

__version__ = "0.2.0"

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

__all__ = [
    "__version__",
    "CIRCUIT_IDS",
    "CIRCUIT_REGISTRY",
    "CIRCUIT_SPECS",
    "REGIME_LABELS",
    "CircuitSpec",
    "ParamSpec",
    "list_circuits",
    "register_circuit",
]
