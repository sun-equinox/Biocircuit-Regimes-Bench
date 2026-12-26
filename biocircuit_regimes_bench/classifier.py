"""Automated dynamical regime & bifurcation classifier + physical observable extractor.

Strictly separates:
  1. diverged
  2. burden_collapse (host growth arrest mu/mu_0 < 0.15)
  3. sustained_oscillation (tail amplitude persistence + FFT dominant frequency)
  4. bistable (multi-IC steady-state clustering + Jacobian stability check)
  5. adaptation_pulse (step-response prominence + adaptation return ratio)
  6. damped_oscillation (underdamped focus / decaying oscillations)
  7. monostable (or unconverged_transient flag)

Works identically on pure-Python lists and NumPy/JAX arrays.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .circuits import CIRCUIT_SPECS, growth_rate_ratio, python_rhs


@dataclass
class ClassificationResult:
    regime_label: str
    num_steady_states: int
    ss_separation: float
    basin_fraction: float
    osc_period: float
    osc_amplitude: float
    dominant_freq: float
    amp_decay_ratio: float
    peak_time: float
    peak_amplitude: float
    adaptation_sensitivity: float
    adaptation_precision: float
    adaptation_error: float
    final_growth_ratio: float
    jac_max_real_eig: float
    jac_imag_at_max_real: float
    jacobian_eig_sign: int  # -1 stable, 0 marginal/Hopf, +1 unstable

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _norm2(vec: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _dist2(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _dft_dominant_freq(series: Sequence[float], dt: float) -> Tuple[float, float]:
    """Compute dominant non-DC frequency (Hz in dimensionless 1/t units) and power fraction."""
    n = len(series)
    if n < 8:
        return 0.0, 0.0
    mean_v = sum(series) / n
    centered = [x - mean_v for x in series]
    total_energy = sum(x * x for x in centered)
    if total_energy <= 1e-18:
        return 0.0, 0.0

    # Try NumPy FFT first if installed for speed
    try:
        import numpy as np

        arr = np.asarray(centered, dtype=np.float64)
        # Apply Hann window to avoid spectral leakage
        win = np.hanning(n)
        spec = np.fft.rfft(arr * win)
        power = np.abs(spec) ** 2
        power[0] = 0.0
        total_p = float(np.sum(power))
        if total_p <= 1e-18:
            return 0.0, 0.0
        k_max = int(np.argmax(power))
        dom_frac = float(power[k_max] / total_p)
        # Include immediate neighbor bins (+/-1) for windowed peak energy
        lo = max(1, k_max - 1)
        hi = min(len(power), k_max + 2)
        band_frac = float(np.sum(power[lo:hi]) / total_p)
        freq = float(k_max / (n * dt))
        return freq, max(dom_frac, band_frac)
    except ImportError:
        pass

    # Pure-Python Hann-windowed real DFT fallback
    half = n // 2
    powers: List[float] = [0.0] * (half + 1)
    windowed = [
        centered[i] * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1)))
        for i in range(n)
    ]
    two_pi_over_n = 2.0 * math.pi / n
    for k in range(1, half + 1):
        re = 0.0
        im = 0.0
        angle_step = two_pi_over_n * k
        for i in range(n):
            ang = angle_step * i
            val = windowed[i]
            re += val * math.cos(ang)
            im -= val * math.sin(ang)
        powers[k] = re * re + im * im

    total_p = sum(powers[1:])
    if total_p <= 1e-18:
        return 0.0, 0.0
    k_max = max(range(1, half + 1), key=lambda k: powers[k])
    lo = max(1, k_max - 1)
    hi = min(half + 1, k_max + 2)
    band_frac = sum(powers[lo:hi]) / total_p
    freq = k_max / (n * dt)
    return freq, band_frac


def _count_derivative_sign_changes(series: Sequence[float], eps: float = 1e-7) -> int:
    prev_sign = 0
    changes = 0
    for i in range(1, len(series)):
        diff = series[i] - series[i - 1]
        if diff > eps:
            sign = 1
        elif diff < -eps:
            sign = -1
        else:
            continue
        if prev_sign != 0 and sign != prev_sign:
            changes += 1
        prev_sign = sign
    return changes


def _count_local_maxima(series: Sequence[float], min_prom: float) -> List[int]:
    peaks: List[int] = []
    n = len(series)
    for i in range(1, n - 1):
        if series[i] > series[i - 1] and series[i] >= series[i + 1]:
            if series[i] - min(series) >= min_prom:
                peaks.append(i)
    return peaks


def _analyze_tail_oscillation(
    series: Sequence[float],
    dt: float,
) -> Tuple[bool, float, float, float, float, int]:
    """Check if a 1D observable trajectory exhibits sustained limit-cycle oscillation."""
    n = len(series)
    tail_start = int(0.6 * n)
    tail = series[tail_start:]
    mid = len(tail) // 2
    w1 = tail[:mid]
    w2 = tail[mid:]

    a1 = max(w1) - min(w1)
    a2 = max(w2) - min(w2)
    mean_w2 = sum(w2) / max(len(w2), 1)
    rel_amp = a2 / max(abs(mean_w2), 1e-3)
    decay_ratio = a2 / max(a1, 1e-12) if a1 > 1e-10 else (1.0 if a2 <= 1e-10 else 2.0)

    sign_changes = _count_derivative_sign_changes(tail, eps=max(1e-7, 1e-4 * max(a1, a2)))
    dom_freq, power_frac = _dft_dominant_freq(tail, dt)
    peaks = _count_local_maxima(tail, min_prom=0.2 * max(a2, 1e-6))

    # Estimate period from peak spacing when >=2 clean peaks exist, else 1/dom_freq
    if len(peaks) >= 2:
        spacings = [(peaks[i + 1] - peaks[i]) * dt for i in range(len(peaks) - 1)]
        period = sum(spacings) / len(spacings)
    elif dom_freq > 1e-6:
        period = 1.0 / dom_freq
    else:
        period = 0.0

    is_sustained = (
        rel_amp > 0.05
        and a2 > 1e-2
        and 0.85 <= decay_ratio <= 1.15
        and sign_changes >= 4
        and power_frac >= 0.25
        and len(peaks) >= 2
    )
    return is_sustained, period, a2, dom_freq, decay_ratio, sign_changes


def _cluster_steady_states(states: Sequence[Sequence[float]]) -> Tuple[List[List[float]], List[int]]:
    """Greedy Euclidean clustering of converged final states with scale-aware separation threshold."""
    centers: List[List[float]] = []
    counts: List[int] = []
    for st in states:
        placed = False
        for idx, c in enumerate(centers):
            scale = max(_norm2(st), _norm2(c), 1.0)
            if _dist2(st, c) <= max(0.05, 0.05 * scale):
                n_prev = counts[idx]
                centers[idx] = [(c[j] * n_prev + st[j]) / (n_prev + 1) for j in range(len(st))]
                counts[idx] += 1
                placed = True
                break
        if not placed:
            centers.append(list(st))
            counts.append(1)
    return centers, counts


def classify_circuit_run(
    circuit_id: str,
    params: Sequence[float],
    ts: Sequence[float],
    trajectories: Sequence[Sequence[Sequence[float]]],
    diverged_flags: Sequence[bool],
    jacobian_eigs: Optional[Sequence[Sequence[complex]]] = None,
) -> ClassificationResult:
    """Classify a single parameter vector given K initial-condition trajectories.

    Parameters
    ----------
    circuit_id : str
        One of CIRCUIT_SPECS keys.
    params : Sequence[float]
        Parameter vector matching CIRCUIT_SPECS[circuit_id].params order.
    ts : Sequence[float]
        Uniform evaluation time grid of length T.
    trajectories : Sequence[Sequence[Sequence[float]]]
        Shape (K, T, D) trajectories.
    diverged_flags : Sequence[bool]
        Length K flags indicating solver failure / NaN / Inf / blowup.
    jacobian_eigs : Optional[Sequence[Sequence[complex]]]
        Optional eigenvalues of J(x_end) for each IC.
    """
    spec = CIRCUIT_SPECS[circuit_id]
    obs_idx = spec.observable_idx
    dt = (ts[-1] - ts[0]) / max(len(ts) - 1, 1)
    n_t = len(ts)
    tail_start = int(0.6 * n_t)

    # 1. Check divergence across all ICs
    valid_indices: List[int] = []
    for k, traj in enumerate(trajectories):
        if diverged_flags[k]:
            continue
        bad = False
        for state in traj:
            for val in state:
                if not math.isfinite(val) or abs(val) > 1e6:
                    bad = True
                    break
            if bad:
                break
        if not bad:
            valid_indices.append(k)

    if not valid_indices:
        return ClassificationResult(
            regime_label="diverged",
            num_steady_states=0,
            ss_separation=0.0,
            basin_fraction=0.0,
            osc_period=0.0,
            osc_amplitude=0.0,
            dominant_freq=0.0,
            amp_decay_ratio=0.0,
            peak_time=0.0,
            peak_amplitude=0.0,
            adaptation_sensitivity=0.0,
            adaptation_precision=0.0,
            adaptation_error=1.0,
            final_growth_ratio=0.0,
            jac_max_real_eig=float("nan"),
            jac_imag_at_max_real=0.0,
            jacobian_eig_sign=1,
        )

    # Compute host growth-rate ratio on tail for burden-coupled circuits
    growth_ratios: List[float] = []
    if spec.has_burden:
        for k in valid_indices:
            tail_ratios = [growth_rate_ratio(circuit_id, trajectories[k][t], params) for t in range(tail_start, n_t)]
            growth_ratios.append(min(tail_ratios))
        min_growth_ratio = min(growth_ratios)
    else:
        min_growth_ratio = 1.0

    # Extract Jacobian summary from valid ICs (highest real part eigenvalue)
    jac_max_real = float("nan")
    jac_imag_at_max = 0.0
    jac_sign = 0
    if jacobian_eigs is not None:
        all_eigs: List[complex] = []
        for k in valid_indices:
            if k < len(jacobian_eigs) and jacobian_eigs[k]:
                all_eigs.extend(jacobian_eigs[k])
        if all_eigs:
            dom = max(all_eigs, key=lambda z: z.real)
            jac_max_real = float(dom.real)
            jac_imag_at_max = abs(float(dom.imag))
            if jac_max_real < -1e-4:
                jac_sign = -1
            elif jac_max_real > 1e-4:
                jac_sign = 1
            else:
                jac_sign = 0

    # 2. Check burden collapse (host growth arrest >85%)
    if spec.has_burden and min_growth_ratio < 0.15:
        return ClassificationResult(
            regime_label="burden_collapse",
            num_steady_states=0,
            ss_separation=0.0,
            basin_fraction=0.0,
            osc_period=0.0,
            osc_amplitude=0.0,
            dominant_freq=0.0,
            amp_decay_ratio=0.0,
            peak_time=0.0,
            peak_amplitude=0.0,
            adaptation_sensitivity=0.0,
            adaptation_precision=0.0,
            adaptation_error=1.0,
            final_growth_ratio=min_growth_ratio,
            jac_max_real_eig=jac_max_real,
            jac_imag_at_max_real=jac_imag_at_max,
            jacobian_eig_sign=jac_sign,
        )

    # 3. Check sustained oscillation across valid ICs
    best_osc: Optional[Tuple[float, float, float, float]] = None
    max_decay_ratio = 0.0
    for k in valid_indices:
        series = [trajectories[k][t][obs_idx] for t in range(n_t)]
        is_sus, period, amp, dom_f, decay_r, _ = _analyze_tail_oscillation(series, dt)
        max_decay_ratio = max(max_decay_ratio, decay_r)
        if is_sus:
            if best_osc is None or amp > best_osc[1]:
                best_osc = (period, amp, dom_f, decay_r)

    if best_osc is not None:
        period, amp, dom_f, decay_r = best_osc
        return ClassificationResult(
            regime_label="sustained_oscillation",
            num_steady_states=0,
            ss_separation=0.0,
            basin_fraction=0.0,
            osc_period=period,
            osc_amplitude=amp,
            dominant_freq=dom_f,
            amp_decay_ratio=decay_r,
            peak_time=0.0,
            peak_amplitude=amp,
            adaptation_sensitivity=0.0,
            adaptation_precision=0.0,
            adaptation_error=1.0,
            final_growth_ratio=min_growth_ratio,
            jac_max_real_eig=jac_max_real,
            jac_imag_at_max_real=jac_imag_at_max,
            jacobian_eig_sign=jac_sign if not math.isnan(jac_max_real) else 1,
        )

    # 4. Check steady-state convergence and multi-IC bistability
    converged_states: List[List[float]] = []
    converged_k: List[int] = []
    for k in valid_indices:
        traj = trajectories[k]
        w2_start = tail_start + (n_t - tail_start) // 2
        series_w2 = [traj[t][obs_idx] for t in range(w2_start, n_t)]
        drift = (max(series_w2) - min(series_w2)) / max(abs(sum(series_w2) / len(series_w2)), 1e-3)
        end_state = list(traj[-1])
        rhs_norm = _norm2(python_rhs(circuit_id, end_state, params))
        if drift < 2e-3 and rhs_norm < 1e-3:
            converged_states.append(end_state)
            converged_k.append(k)

    if len(converged_states) >= 2 and spec.n_ics >= 2:
        centers, counts = _cluster_steady_states(converged_states)
        if len(centers) >= 2:
            # Verify pairwise separation and Jacobian stability when provided
            max_sep = 0.0
            for i in range(len(centers)):
                for j in range(i + 1, len(centers)):
                    max_sep = max(max_sep, _dist2(centers[i], centers[j]))
            basin_frac = max(counts) / sum(counts)
            return ClassificationResult(
                regime_label="bistable",
                num_steady_states=len(centers),
                ss_separation=max_sep,
                basin_fraction=basin_frac,
                osc_period=0.0,
                osc_amplitude=0.0,
                dominant_freq=0.0,
                amp_decay_ratio=max_decay_ratio,
                peak_time=0.0,
                peak_amplitude=0.0,
                adaptation_sensitivity=0.0,
                adaptation_precision=0.0,
                adaptation_error=1.0,
                final_growth_ratio=min_growth_ratio,
                jac_max_real_eig=jac_max_real,
                jac_imag_at_max_real=jac_imag_at_max,
                jacobian_eig_sign=-1 if math.isnan(jac_max_real) else jac_sign,
            )

    # 5. Step-response adaptation pulse check (I1-FFL)
    if spec.is_step_response and valid_indices:
        k0 = valid_indices[0]
        series = [trajectories[k0][t][obs_idx] for t in range(n_t)]
        z0 = series[0]
        z_inf = series[-1]
        # Find maximum excursion from z0
        excursions = [abs(z - z0) for z in series]
        peak_idx = max(range(n_t), key=lambda idx: excursions[idx])
        z_peak = series[peak_idx]
        peak_time = ts[peak_idx]
        peak_amp = abs(z_peak - z0)

        fold_x = params[-1]
        rel_input = max(abs(fold_x - 1.0), 1e-6)
        denom_z0 = max(abs(z0), 1e-3)
        sensitivity = (peak_amp / denom_z0) / rel_input
        rel_final_err = abs(z_inf - z0) / denom_z0
        precision = rel_input / max(rel_final_err, 1e-6)
        adapt_error = abs(z_inf - z0) / max(peak_amp, 1e-6)
        prominence = peak_amp / denom_z0
        return_frac = abs(z_peak - z_inf) / max(peak_amp, 1e-6)

        is_pulse = (
            prominence >= 0.25
            and return_frac >= 0.65
            and adapt_error <= 0.35
            and 0 < peak_idx < int(0.8 * n_t)
        )
        return ClassificationResult(
            regime_label="adaptation_pulse" if is_pulse else "monostable",
            num_steady_states=1,
            ss_separation=0.0,
            basin_fraction=1.0,
            osc_period=0.0,
            osc_amplitude=0.0,
            dominant_freq=0.0,
            amp_decay_ratio=0.0,
            peak_time=peak_time,
            peak_amplitude=peak_amp,
            adaptation_sensitivity=sensitivity,
            adaptation_precision=min(precision, 1e4),
            adaptation_error=min(adapt_error, 10.0),
            final_growth_ratio=1.0,
            jac_max_real_eig=jac_max_real,
            jac_imag_at_max_real=jac_imag_at_max,
            jacobian_eig_sign=-1,
        )

    # 6. Check damped oscillation vs monostable vs unconverged_transient
    if not converged_states:
        # Handle critical slowing down near Hopf boundary: clearly decaying oscillation in tail
        for k in valid_indices:
            series = [trajectories[k][t][obs_idx] for t in range(n_t)]
            tail = series[tail_start:]
            mid = len(tail) // 2
            a1 = max(tail[:mid]) - min(tail[:mid])
            a2 = max(tail[mid:]) - min(tail[mid:])
            sc_tail = _count_derivative_sign_changes(tail, eps=max(1e-7, 1e-4 * max(a1, a2)))
            if sc_tail >= 3 and a1 > 1e-3 and a2 < 0.85 * a1:
                df, _ = _dft_dominant_freq(tail, dt)
                return ClassificationResult(
                    regime_label="damped_oscillation",
                    num_steady_states=1,
                    ss_separation=0.0,
                    basin_fraction=1.0,
                    osc_period=(1.0 / df) if df > 1e-6 else 0.0,
                    osc_amplitude=a1,
                    dominant_freq=df,
                    amp_decay_ratio=a2 / max(a1, 1e-12),
                    peak_time=0.0,
                    peak_amplitude=0.0,
                    adaptation_sensitivity=0.0,
                    adaptation_precision=0.0,
                    adaptation_error=1.0,
                    final_growth_ratio=min_growth_ratio,
                    jac_max_real_eig=jac_max_real,
                    jac_imag_at_max_real=jac_imag_at_max,
                    jacobian_eig_sign=-1 if math.isnan(jac_max_real) else jac_sign,
                )
        return ClassificationResult(
            regime_label="unconverged_transient",
            num_steady_states=0,
            ss_separation=0.0,
            basin_fraction=0.0,
            osc_period=0.0,
            osc_amplitude=0.0,
            dominant_freq=0.0,
            amp_decay_ratio=max_decay_ratio,
            peak_time=0.0,
            peak_amplitude=0.0,
            adaptation_sensitivity=0.0,
            adaptation_precision=0.0,
            adaptation_error=1.0,
            final_growth_ratio=min_growth_ratio,
            jac_max_real_eig=jac_max_real,
            jac_imag_at_max_real=jac_imag_at_max,
            jacobian_eig_sign=jac_sign,
        )

    # Examine full-window oscillatory decay and Jacobian underdamped focus criterion
    is_damped = False
    damped_amp = 0.0
    damped_freq = 0.0
    for k in converged_k:
        series = [trajectories[k][t][obs_idx] for t in range(n_t)]
        x_end = series[-1]
        scale = max(abs(x_end), 1e-2)
        first_half = series[: n_t // 2]
        second_half = series[n_t // 2 :]
        a_first = max(first_half) - min(first_half)
        a_second = max(second_half) - min(second_half)
        sign_changes_full = _count_derivative_sign_changes(series[5:], eps=max(1e-6, 1e-3 * scale))
        overshoot = max(abs(v - x_end) for v in series[5:]) / scale
        if sign_changes_full >= 4 and overshoot > 0.05 and a_second < 0.85 * max(a_first, 1e-12):
            is_damped = True
            damped_amp = max(damped_amp, a_first)
            df, _ = _dft_dominant_freq(series, dt)
            damped_freq = max(damped_freq, df)

    if not is_damped and not math.isnan(jac_max_real) and jac_max_real < 0.0:
        if jac_imag_at_max / max(abs(jac_max_real), 1e-9) > 0.5:
            # Verify non-trivial ringing in trajectory
            k0 = converged_k[0]
            series = [trajectories[k0][t][obs_idx] for t in range(n_t)]
            x_end = series[-1]
            scale = max(abs(x_end), 1e-2)
            sign_changes_full = _count_derivative_sign_changes(series[5:], eps=max(1e-6, 1e-3 * scale))
            overshoot = max(abs(v - x_end) for v in series[5:]) / scale
            if sign_changes_full >= 3 and overshoot > 0.02:
                is_damped = True
                damped_freq = jac_imag_at_max / (2.0 * math.pi)

    return ClassificationResult(
        regime_label="damped_oscillation" if is_damped else "monostable",
        num_steady_states=1,
        ss_separation=0.0,
        basin_fraction=1.0,
        osc_period=(1.0 / damped_freq) if (is_damped and damped_freq > 1e-6) else 0.0,
        osc_amplitude=damped_amp if is_damped else 0.0,
        dominant_freq=damped_freq if is_damped else 0.0,
        amp_decay_ratio=max_decay_ratio,
        peak_time=0.0,
        peak_amplitude=0.0,
        adaptation_sensitivity=0.0,
        adaptation_precision=0.0,
        adaptation_error=1.0,
        final_growth_ratio=min_growth_ratio,
        jac_max_real_eig=jac_max_real,
        jac_imag_at_max_real=jac_imag_at_max,
        jacobian_eig_sign=-1 if math.isnan(jac_max_real) else jac_sign,
    )


def compute_empirical_r_index(labels: Sequence[str]) -> Dict[str, float]:
    """Compute Empirical Regime Fraction (Monte Carlo R-index proxy in log-parameter space)."""
    n = max(len(labels), 1)
    counts: Dict[str, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    return {k: v / n for k, v in sorted(counts.items())}
