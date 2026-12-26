"""Unit tests for v0.2 upgrades: extensible circuit registry and matched-domain burden analysis.

Runs with Python 3.10+ stdlib only (`python3 -m unittest tests/test_v02_upgrades.py`).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biocircuit_regimes_bench import (
    CIRCUIT_IDS,
    CIRCUIT_SPECS,
    CircuitSpec,
    ParamSpec,
    list_circuits,
    register_circuit,
)
from biocircuit_regimes_bench.analysis import compute_matched_domain_burden_erosion
from biocircuit_regimes_bench.circuits import unregister_circuit
from biocircuit_regimes_bench.classifier import classify_circuit_run
from biocircuit_regimes_bench.reference_sim import solve_single_param_python
from biocircuit_regimes_bench.sampler import sample_parameters
from biocircuit_regimes_bench.splits import assign_splits


class TestCircuitRegistry(unittest.TestCase):
    def test_builtin_circuits_registered(self) -> None:
        registered = list_circuits()
        for cid in CIRCUIT_IDS:
            self.assertIn(cid, registered)
            self.assertIn(cid, CIRCUIT_SPECS)

    def test_register_and_run_custom_circuit(self) -> None:
        custom_id = "test_linear_decay"
        spec = CircuitSpec(
            circuit_id=custom_id,
            family_name="Unit Test",
            display_name="Linear Decay",
            state_names=("x",),
            observable_idx=0,
            params=(
                ParamSpec("alpha", 1.0, 10.0, "log", "Production rate"),
                ParamSpec("gamma", 0.5, 2.0, "log", "Degradation rate"),
            ),
            t_max=40.0,
            n_eval=120,
            n_ics=2,
            ood_param="alpha",
            has_burden=False,
            is_step_response=False,
            equations_latex=("dx/dt = alpha - gamma * x",),
            analytical_note="Unique steady state x* = alpha / gamma.",
            default_plot_axes=("alpha", "gamma"),
        )

        try:
            register_circuit(
                spec=spec,
                ic_fn=lambda p: [[0.1], [2.0 * p[0] / p[1]]],
                python_rhs_fn=lambda y, p: [p[0] - p[1] * y[0]],
                jax_rhs_factory=lambda: (lambda t, y, p: p[0] - p[1] * y),
            )
            self.assertIn(custom_id, list_circuits())
            params = sample_parameters(custom_id, 6, seed=7, prefer_scipy=False)
            self.assertEqual(len(params), 6)

            labels = []
            for p in params:
                ts, trajs, divs, eigs = solve_single_param_python(custom_id, p, n_eval_override=120)
                res = classify_circuit_run(custom_id, p, ts, trajs, divs, eigs)
                self.assertEqual(res.regime_label, "monostable")
                expected_x = p[0] / p[1]
                self.assertAlmostEqual(trajs[0][-1][0], expected_x, delta=1e-3)
                labels.append(res.regime_label)

            split_id, split_ood = assign_splits(custom_id, params, labels, seed=7)
            self.assertEqual(len(split_id), 6)
            self.assertEqual(len(split_ood), 6)
        finally:
            unregister_circuit(custom_id)

        self.assertNotIn(custom_id, list_circuits())


class TestMatchedDomainBurdenErosion(unittest.TestCase):
    def test_erosion_monotonic_across_kappa_strata(self) -> None:
        rows = [
            # Near-zero reference: 3/4 sustained_oscillation (75%)
            {"kappa_b": 0.002, "c_r": 0.002, "regime_label": "sustained_oscillation"},
            {"kappa_b": 0.003, "c_r": 0.003, "regime_label": "sustained_oscillation"},
            {"kappa_b": 0.004, "c_r": 0.002, "regime_label": "sustained_oscillation"},
            {"kappa_b": 0.004, "c_r": 0.004, "regime_label": "monostable"},
            # Moderate load: 1/2 sustained_oscillation (50%)
            {"kappa_b": 0.05, "c_r": 0.01, "regime_label": "sustained_oscillation"},
            {"kappa_b": 0.06, "c_r": 0.02, "regime_label": "monostable"},
            # High load: 0/2 sustained_oscillation, 2/2 burden_collapse (100% erosion)
            {"kappa_b": 0.25, "c_r": 0.05, "regime_label": "burden_collapse"},
            {"kappa_b": 0.40, "c_r": 0.10, "regime_label": "burden_collapse"},
        ]
        res = compute_matched_domain_burden_erosion(rows, target_regime="sustained_oscillation")
        self.assertAlmostEqual(res["near_zero_reference"]["target_regime_fraction"], 0.75)
        high_bin = res["kappa_b_strata"][-1]
        self.assertEqual(high_bin["n_samples"], 2)
        self.assertAlmostEqual(high_bin["burden_collapse_fraction"], 1.0)
        self.assertAlmostEqual(high_bin["relative_erosion_vs_near_zero_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
