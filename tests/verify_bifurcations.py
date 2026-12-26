"""Step 1 Local $0 End-to-End Verification & Analytical Bifurcation Checkpoint Suite.

Runs:
  1. 6 rigorous analytical bifurcation ground-truth checks (Pitchfork, Hopf,
     Closed-form I1-FFL adaptation, Saddle-Node + Cusp, 2D Trace/Det Hopf,
     and Host-Burden exact zero-load reduction + collapse threshold).
  2. 200 samples per circuit x 7 circuits = 1,400 quasi-Monte Carlo local ODE runs,
     computing Empirical Regime Fractions (Monte Carlo R-index proxy), ID/OOD splits,
     and 64-point compressed representative trajectories.
  3. Exports verified JSON summary to `src/data/step1_verification.json`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biocircuit_regimes_bench import CIRCUIT_IDS
from biocircuit_regimes_bench.circuits import (
    CIRCUIT_SPECS,
    I1_FFL_X0,
    analytical_auto_activator_cusp_n2,
    analytical_auto_activator_sn_alpha_c,
    analytical_repressilator_hopf_alpha_c,
    analytical_toggle_pitchfork_alpha_c,
    i1_ffl_steady_state,
)
from biocircuit_regimes_bench.classifier import (
    classify_circuit_run,
    compute_empirical_r_index,
)
from biocircuit_regimes_bench.reference_sim import (
    eigenvalues_small_matrix,
    numerical_jacobian,
    solve_single_param_python,
)
from biocircuit_regimes_bench.sampler import sample_parameters
from biocircuit_regimes_bench.solver import compress_trajectory
from biocircuit_regimes_bench.splits import assign_splits


def _classify_one(circuit_id: str, params: List[float], t_max_override: float | None = None):
    ts, trajs, divs, eigs = solve_single_param_python(
        circuit_id, params, t_max_override=t_max_override, n_eval_override=260
    )
    res = classify_circuit_run(circuit_id, params, ts, trajs, divs, eigs)
    return ts, trajs, res


def run_analytical_checkpoints() -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    # 1. Toggle Switch Pitchfork Bifurcation (n=2 -> alpha_c = 2.0; n=3 -> alpha_c = 1.19055)
    ac_n2 = analytical_toggle_pitchfork_alpha_c(2.0)
    ac_n3 = analytical_toggle_pitchfork_alpha_c(3.0)
    _, _, r_below = _classify_one("toggle_switch", [1.7, 1.7, 2.0, 2.0, 1.0, 0.0])
    _, _, r_above = _classify_one("toggle_switch", [2.5, 2.5, 2.0, 2.0, 1.0, 0.0])
    _, _, r_n3_above = _classify_one("toggle_switch", [1.5, 1.5, 3.0, 3.0, 1.0, 0.0])
    _, _, r_n_low = _classify_one("toggle_switch", [25.0, 25.0, 0.9, 0.9, 1.0, 0.0])
    ok1 = (
        abs(ac_n2 - 2.0) < 1e-9
        and r_below.regime_label == "monostable"
        and r_above.regime_label == "bistable"
        and r_n3_above.regime_label == "bistable"
        and r_n_low.regime_label == "monostable"
    )
    checks.append({
        "id": "toggle_pitchfork",
        "circuit_id": "toggle_switch",
        "title": "Toggle Switch Pitchfork Bifurcation",
        "formula": "alpha_c(n) = n / (n-1)^(1+1/n); alpha_c(2) = 2.0000, alpha_c(3) = 1.1906",
        "passed": ok1,
        "details": (
            f"alpha=1.7 -> {r_below.regime_label}; alpha=2.5 -> {r_above.regime_label} "
            f"(sep={r_above.ss_separation:.3f}); n=3, alpha=1.5 -> {r_n3_above.regime_label}; "
            f"n=0.9, alpha=25 -> {r_n_low.regime_label}"
        ),
    })

    # 2. Repressilator Elowitz-Leibler Hopf Bifurcation (n=2, beta=1 -> alpha_c = 3*sqrt(2) ~= 4.2426)
    ac_hopf = analytical_repressilator_hopf_alpha_c(2.0, 1.0)
    _, _, rep_below = _classify_one("repressilator", [3.0, 1.0, 2.0, 0.0, 1.0], t_max_override=240.0)
    _, _, rep_above = _classify_one("repressilator", [8.0, 1.0, 2.0, 0.0, 1.0], t_max_override=240.0)
    ok2 = (
        abs(ac_hopf - 3.0 * math.sqrt(2.0)) < 1e-9
        and rep_below.regime_label in ("monostable", "damped_oscillation")
        and rep_above.regime_label == "sustained_oscillation"
        and rep_above.osc_period > 1.0
    )
    checks.append({
        "id": "repressilator_hopf",
        "circuit_id": "repressilator",
        "title": "Repressilator Elowitz-Leibler Hopf Boundary",
        "formula": "n=2, beta=1, beta0=0 -> alpha_c = 3*sqrt(2) = 4.2426",
        "passed": ok2,
        "details": (
            f"alpha=3.0 -> {rep_below.regime_label}; alpha=8.0 -> {rep_above.regime_label} "
            f"(T={rep_above.osc_period:.2f}, amp={rep_above.osc_amplitude:.2f}, decay={rep_above.amp_decay_ratio:.3f})"
        ),
    })

    # 3. I1-FFL Closed-Form Steady State & Exact Adaptation Pulse Limit
    # Linear activation (X << K_xy, K_xz), saturated repression (Y >> K_yz), slow Y (gamma_Y=0.15)
    ffl_params = [30.0, 30.0, 0.15, 8.0, 8.0, 0.15, 1.0, 1.0, 0.005, 10.0]
    ts_f, trajs_f, r_ffl = _classify_one("i1_ffl", ffl_params, t_max_override=120.0)
    y_exact, z_exact = i1_ffl_steady_state(ffl_params, I1_FFL_X0 * ffl_params[-1])
    y_num, z_num = trajs_f[0][-1]
    rel_ss_err = max(abs(y_num - y_exact) / max(y_exact, 1e-9), abs(z_num - z_exact) / max(z_exact, 1e-9))
    ok3 = rel_ss_err < 1e-4 and r_ffl.regime_label == "adaptation_pulse"
    checks.append({
        "id": "i1_ffl_adaptation",
        "circuit_id": "i1_ffl",
        "title": "I1-FFL Analytical Steady State & Pulse Adaptation",
        "formula": "Exact Z*(X1) verification & perfect-adaptation regime (X<<K, Y>>K_yz, slow gamma_Y)",
        "passed": ok3,
        "details": (
            f"Steady-state rel err = {rel_ss_err:.2e}; regime = {r_ffl.regime_label} "
            f"(t_peak={r_ffl.peak_time:.2f}, adapt_err={r_ffl.adaptation_error:.3f}, "
            f"precision={r_ffl.adaptation_precision:.1f})"
        ),
    })

    # 4. Auto-Activator Saddle-Node (alpha_c=2.0) & Exact Cusp Point (n=2)
    ac_aa = analytical_auto_activator_sn_alpha_c(2.0, K=1.0)
    a_cusp, b_cusp = analytical_auto_activator_cusp_n2(K=1.0)
    _, _, aa_below = _classify_one("auto_activator", [1.7, 1.0, 2.0, 0.0])
    _, _, aa_above = _classify_one("auto_activator", [2.6, 1.0, 2.0, 0.0])
    _, _, aa_cusp_lo = _classify_one("auto_activator", [a_cusp * 0.9, 1.0, 2.0, b_cusp])
    _, _, aa_cusp_hi = _classify_one("auto_activator", [a_cusp * 1.4, 1.0, 2.0, 0.04])
    ok4 = (
        abs(ac_aa - 2.0) < 1e-9
        and aa_below.regime_label == "monostable"
        and aa_above.regime_label == "bistable"
        and aa_cusp_lo.regime_label == "monostable"
        and aa_cusp_hi.regime_label == "bistable"
    )
    checks.append({
        "id": "auto_activator_cusp",
        "circuit_id": "auto_activator",
        "title": "Auto-Activator Saddle-Node & Cusp Bifurcation",
        "formula": "alpha_c(2)=2.0000 (beta0=0); Cusp(n=2) = (1.5396, 0.1925)",
        "passed": ok4,
        "details": (
            f"beta0=0: alpha=1.7 -> {aa_below.regime_label}, alpha=2.6 -> {aa_above.regime_label}; "
            f"near cusp: 0.9*a_cusp -> {aa_cusp_lo.regime_label}, 1.4*a_cusp -> {aa_cusp_hi.regime_label}"
        ),
    })

    # 5. Activator-Repressor 2D Trace-Det Hopf Transition (gamma_R fast vs slow)
    # Slow repressor (gamma_R=0.25) -> sustained relaxation oscillation; fast repressor (gamma_R=2.5) -> monostable/damped
    ar_osc_p = [25.0, 15.0, 0.25, 1.5, 2.0, 2.5, 2.5, 0.05, 0.05]
    ar_stab_p = [25.0, 15.0, 2.5, 1.5, 2.0, 2.5, 2.5, 0.05, 0.05]
    _, _, ar_osc = _classify_one("activator_repressor", ar_osc_p, t_max_override=260.0)
    _, trajs_stab, ar_stab = _classify_one("activator_repressor", ar_stab_p, t_max_override=200.0)
    jac_stab = numerical_jacobian("activator_repressor", trajs_stab[0][-1], ar_stab_p)
    eigs_stab = eigenvalues_small_matrix(jac_stab)
    tr_stab = jac_stab[0][0] + jac_stab[1][1]
    det_stab = jac_stab[0][0] * jac_stab[1][1] - jac_stab[0][1] * jac_stab[1][0]
    ok5 = (
        ar_osc.regime_label == "sustained_oscillation"
        and ar_stab.regime_label in ("monostable", "damped_oscillation")
        and tr_stab < 0.0
        and det_stab > 0.0
        and max(z.real for z in eigs_stab) < 0.0
    )
    checks.append({
        "id": "activator_repressor_hopf",
        "circuit_id": "activator_repressor",
        "title": "Activator-Repressor 2D Hopf & Timescale Separation",
        "formula": "Hopf where Tr(J) = J_AA - gamma_R = 0 and det(J) > 0",
        "passed": ok5,
        "details": (
            f"gamma_R=0.25 -> {ar_osc.regime_label} (T={ar_osc.osc_period:.2f}, amp={ar_osc.osc_amplitude:.2f}); "
            f"gamma_R=2.5 -> {ar_stab.regime_label} (Tr(J)={tr_stab:.3f}, det(J)={det_stab:.3f})"
        ),
    })

    # 6. Host-Burden Zero-Load Reduction & Growth-Arrest Collapse Verification
    # At c_r=0, kappa_b=0, burden_toggle has effective gamma = 0.1 + 1.0 = 1.1;
    # alpha1=alpha2=4.0, n=3 -> bistable; at kappa_b=0.4, alpha=40 -> burden_collapse.
    _, _, bt_zero = _classify_one("burden_toggle", [4.0, 4.0, 3.0, 3.0, 0.01, 0.0, 0.0])
    _, _, bt_collapse = _classify_one("burden_toggle", [40.0, 40.0, 3.0, 3.0, 0.05, 0.005, 0.4])
    _, _, br_osc = _classify_one("burden_repressilator", [25.0, 1.5, 3.0, 0.01, 0.0, 0.0], t_max_override=240.0)
    _, _, br_collapse = _classify_one("burden_repressilator", [150.0, 2.0, 3.0, 0.05, 0.002, 0.35], t_max_override=200.0)
    ok6 = (
        bt_zero.regime_label == "bistable"
        and abs(bt_zero.final_growth_ratio - 1.0) < 1e-9
        and bt_collapse.regime_label == "burden_collapse"
        and bt_collapse.final_growth_ratio < 0.15
        and br_osc.regime_label == "sustained_oscillation"
        and br_collapse.regime_label == "burden_collapse"
    )
    checks.append({
        "id": "host_burden_limits",
        "circuit_id": "burden_toggle",
        "title": "Host-Burden Zero-Load Reduction & Growth Collapse",
        "formula": "(c_r=0, kappa_b=0) -> exact classic circuit; high kappa_b*alpha -> mu/mu_0 < 0.15",
        "passed": ok6,
        "details": (
            f"Toggle(0,0) -> {bt_zero.regime_label} (mu/mu0={bt_zero.final_growth_ratio:.2f}), "
            f"high load -> {bt_collapse.regime_label} (mu/mu0={bt_collapse.final_growth_ratio:.3f}); "
            f"Repressilator(0,0) -> {br_osc.regime_label}, high load -> {br_collapse.regime_label} "
            f"(mu/mu0={br_collapse.final_growth_ratio:.3f})"
        ),
    })

    return checks


def run_local_smoke_benchmark(samples_per_circuit: int = 200) -> Dict[str, Any]:
    """Run local $0 smoke benchmark across all 7 circuits and build JSON summary."""
    t_start = time.time()
    print(f"=== Running Step 1 Analytical Bifurcation Checkpoints ===")
    checks = run_analytical_checkpoints()
    for chk in checks:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['title']}: {chk['details']}")
    all_passed = all(c["passed"] for c in checks)

    print(f"\n=== Running Local Smoke Test ({samples_per_circuit} samples x {len(CIRCUIT_IDS)} circuits) ===")
    circuit_summaries: Dict[str, Any] = {}

    for cid in CIRCUIT_IDS:
        c_t0 = time.time()
        spec = CIRCUIT_SPECS[cid]
        params_list = sample_parameters(cid, samples_per_circuit, seed=42, prefer_scipy=False)
        labels: List[str] = []
        scatter_points: List[Dict[str, Any]] = []
        exemplars: Dict[str, Dict[str, Any]] = {}

        # Choose two informative axes for 2D phase-diagram projection
        axis_map = {
            "toggle_switch": (0, 2),          # alpha1 vs n1
            "repressilator": (0, 2),          # alpha vs n
            "i1_ffl": (2, 9),                 # gamma_Y vs fold_X
            "auto_activator": (0, 2),         # alpha vs n
            "activator_repressor": (0, 2),    # alpha_A vs gamma_R
            "burden_toggle": (0, 6),          # alpha1 vs kappa_b
            "burden_repressilator": (0, 5),   # alpha vs kappa_b
        }
        ax_x, ax_y = axis_map[cid]

        # Slightly shorter local horizon only for speed while preserving classification accuracy
        local_tmax = 240.0 if cid in ("repressilator", "burden_repressilator", "activator_repressor") else 140.0

        for idx, p in enumerate(params_list):
            ts, trajs, divs, eigs = solve_single_param_python(
                cid, p, t_max_override=local_tmax, n_eval_override=220
            )
            res = classify_circuit_run(cid, p, ts, trajs, divs, eigs)
            labels.append(res.regime_label)

            scatter_points.append({
                "x": round(p[ax_x], 5),
                "y": round(p[ax_y], 5),
                "regime": res.regime_label,
                "osc_period": round(res.osc_period, 3),
                "ss_sep": round(res.ss_separation, 3),
                "growth_ratio": round(res.final_growth_ratio, 3),
                "adapt_err": round(res.adaptation_error, 3),
            })

            # Keep 1 clean exemplar compressed trajectory per observed regime
            if res.regime_label not in exemplars and not divs[0]:
                obs_idx = spec.observable_idx
                # Store up to 2 IC traces (to visualize bistable separation cleanly!)
                ic_traces = []
                for k_i in range(min(2, len(trajs))):
                    series_1d = [trajs[k_i][t_i][obs_idx] for t_i in range(len(ts))]
                    ic_traces.append(compress_trajectory(series_1d, target_len=64))
                exemplars[res.regime_label] = {
                    "regime": res.regime_label,
                    "sample_idx": idx,
                    "params": {spec.params[j].name: round(p[j], 4) for j in range(len(p))},
                    "t_grid": [round(i * local_tmax / 63.0, 2) for i in range(64)],
                    "traces": ic_traces,
                    "metrics": {
                        "osc_period": round(res.osc_period, 3),
                        "osc_amplitude": round(res.osc_amplitude, 3),
                        "ss_separation": round(res.ss_separation, 3),
                        "final_growth_ratio": round(res.final_growth_ratio, 3),
                        "peak_time": round(res.peak_time, 3),
                        "adaptation_error": round(res.adaptation_error, 3),
                        "jac_max_real_eig": None if math.isnan(res.jac_max_real_eig) else round(res.jac_max_real_eig, 4),
                    },
                }

        split_id, split_ood = assign_splits(cid, params_list, labels, seed=42)
        r_index = compute_empirical_r_index(labels)
        elapsed = time.time() - c_t0

        # Sanity invariant: I1-FFL must have 0% bistable and 0% sustained_oscillation
        if cid == "i1_ffl":
            assert r_index.get("bistable", 0.0) == 0.0, "I1-FFL cannot be bistable!"
            assert r_index.get("sustained_oscillation", 0.0) == 0.0, "I1-FFL cannot oscillate!"

        print(
            f"  {cid:22s} | {samples_per_circuit} runs in {elapsed:5.2f}s | "
            + ", ".join(f"{k}:{v*100:.1f}%" for k, v in r_index.items())
        )

        circuit_summaries[cid] = {
            "circuit_id": cid,
            "family_name": spec.family_name,
            "display_name": spec.display_name,
            "state_names": list(spec.state_names),
            "observable": spec.state_names[spec.observable_idx],
            "n_params": len(spec.params),
            "n_ics": spec.n_ics,
            "t_max": spec.t_max,
            "ood_param": spec.ood_param,
            "has_burden": spec.has_burden,
            "equations": list(spec.equations_latex),
            "analytical_note": spec.analytical_note,
            "params_meta": [
                {
                    "name": pm.name,
                    "low": pm.low,
                    "high": pm.high,
                    "scale": pm.scale,
                    "description": pm.description,
                }
                for pm in spec.params
            ],
            "x_axis": {
                "name": spec.params[ax_x].name,
                "low": spec.params[ax_x].low,
                "high": spec.params[ax_x].high,
                "scale": spec.params[ax_x].scale,
            },
            "y_axis": {
                "name": spec.params[ax_y].name,
                "low": spec.params[ax_y].low,
                "high": spec.params[ax_y].high,
                "scale": spec.params[ax_y].scale,
            },
            "n_samples": samples_per_circuit,
            "elapsed_sec": round(elapsed, 2),
            "empirical_r_index": {k: round(v, 4) for k, v in r_index.items()},
            "split_counts": {
                "id_train": split_id.count("train"),
                "id_val": split_id.count("val"),
                "id_test": split_id.count("test"),
                "ood_train": split_ood.count("ood_train"),
                "ood_val": split_ood.count("ood_val"),
                "ood_test": split_ood.count("ood_test"),
            },
            "scatter": scatter_points,
            "exemplars": exemplars,
        }

    total_elapsed = round(time.time() - t_start, 2)
    report = {
        "project": "Biocircuit-Regimes-Bench",
        "version": "0.1.0",
        "generated_at_epoch": int(time.time()),
        "total_local_samples": samples_per_circuit * len(CIRCUIT_IDS),
        "samples_per_circuit": samples_per_circuit,
        "total_elapsed_sec": total_elapsed,
        "all_analytical_checks_passed": all_passed,
        "analytical_checks": checks,
        "circuits": circuit_summaries,
    }

    out_path = ROOT / "results" / "local_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved local verification report -> {out_path} ({total_elapsed}s total)")
    if not all_passed:
        sys.exit(1)
    return report


if __name__ == "__main__":
    run_local_smoke_benchmark(samples_per_circuit=200)
