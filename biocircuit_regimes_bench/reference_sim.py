"""Zero-dependency pure-Python 3.11 adaptive Dormand-Prince (RK45) + numerical Jacobian solver.

Used strictly for Step 1 local $0 end-to-end verification (200 samples/circuit &
exact analytical bifurcation checkpoints) when JAX/Diffrax are not installed locally.
Equations, ICs, and classifier calls are 100% shared with the JAX production pipeline.
"""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple

from .circuits import CIRCUIT_SPECS, generate_initial_conditions, python_rhs


def _rk45_step(
    circuit_id: str,
    y: List[float],
    params: Sequence[float],
    h: float,
) -> Tuple[List[float], List[float]]:
    """Single Dormand-Prince 5(4) step returning (y_5th, error_vector)."""
    d = len(y)
    k1 = python_rhs(circuit_id, y, params)

    y2 = [y[i] + h * (1.0 / 5.0) * k1[i] for i in range(d)]
    k2 = python_rhs(circuit_id, y2, params)

    y3 = [y[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i]) for i in range(d)]
    k3 = python_rhs(circuit_id, y3, params)

    y4 = [
        y[i] + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i])
        for i in range(d)
    ]
    k4 = python_rhs(circuit_id, y4, params)

    y5 = [
        y[i]
        + h
        * (
            (19372.0 / 6561.0) * k1[i]
            - (25360.0 / 2187.0) * k2[i]
            + (64448.0 / 6561.0) * k3[i]
            - (212.0 / 729.0) * k4[i]
        )
        for i in range(d)
    ]
    k5 = python_rhs(circuit_id, y5, params)

    y6 = [
        y[i]
        + h
        * (
            (9017.0 / 3168.0) * k1[i]
            - (355.0 / 33.0) * k2[i]
            + (46732.0 / 5247.0) * k3[i]
            + (49.0 / 176.0) * k4[i]
            - (5103.0 / 18656.0) * k5[i]
        )
        for i in range(d)
    ]
    k6 = python_rhs(circuit_id, y6, params)

    y_next = [
        y[i]
        + h
        * (
            (35.0 / 384.0) * k1[i]
            + (500.0 / 1113.0) * k3[i]
            + (125.0 / 192.0) * k4[i]
            - (2187.0 / 6784.0) * k5[i]
            + (11.0 / 84.0) * k6[i]
        )
        for i in range(d)
    ]
    k7 = python_rhs(circuit_id, y_next, params)

    err = [
        h
        * (
            (71.0 / 57600.0) * k1[i]
            - (71.0 / 16695.0) * k3[i]
            + (71.0 / 1920.0) * k4[i]
            - (17253.0 / 339200.0) * k5[i]
            + (22.0 / 525.0) * k6[i]
            - (1.0 / 40.0) * k7[i]
        )
        for i in range(d)
    ]
    return y_next, err


def integrate_ode_python(
    circuit_id: str,
    y0: Sequence[float],
    params: Sequence[float],
    t_max: float,
    n_eval: int,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 20000,
) -> Tuple[List[float], List[List[float]], bool]:
    """Integrate a single ODE trajectory on uniform grid [0, t_max] using adaptive RK45."""
    dt_out = t_max / max(n_eval - 1, 1)
    ts = [i * dt_out for i in range(n_eval)]
    d = len(y0)
    y = [float(v) for v in y0]
    traj: List[List[float]] = [list(y)]

    t = 0.0
    h = min(0.05, dt_out)
    steps = 0
    next_idx = 1

    while next_idx < n_eval:
        t_target = ts[next_idx]
        while t < t_target - 1e-12:
            if steps >= max_steps:
                return ts, traj + [list(y)] * (n_eval - len(traj)), True
            step_h = min(h, t_target - t)
            y_new, err = _rk45_step(circuit_id, y, params, step_h)
            steps += 1

            # Check blowup / NaN
            if any((not math.isfinite(v)) or abs(v) > 1e6 for v in y_new):
                return ts, traj + [list(y)] * (n_eval - len(traj)), True

            # Scaled RMS error norm
            err_norm_sq = 0.0
            for i in range(d):
                sc = atol + rtol * max(abs(y[i]), abs(y_new[i]))
                r = err[i] / sc
                err_norm_sq += r * r
            err_norm = math.sqrt(err_norm_sq / d)

            if err_norm <= 1.0 or step_h <= 1e-7:
                t += step_h
                y = [max(v, 0.0) if v > -1e-6 else v for v in y_new]
                if err_norm == 0.0:
                    factor = 4.0
                else:
                    factor = min(4.0, max(0.2, 0.9 * (err_norm ** -0.2)))
                if step_h == h:
                    h = min(max(h * factor, 1e-6), dt_out * 2.0)
            else:
                factor = max(0.15, 0.9 * (err_norm ** -0.25))
                h = max(step_h * factor, 1e-7)

        traj.append(list(y))
        next_idx += 1

    return ts, traj, False


def numerical_jacobian(
    circuit_id: str,
    y: Sequence[float],
    params: Sequence[float],
    eps: float = 1e-6,
) -> List[List[float]]:
    """Central-difference Jacobian J = df/dy at state y."""
    d = len(y)
    y_base = [max(float(v), 1e-9) for v in y]
    jac = [[0.0] * d for _ in range(d)]
    for j in range(d):
        step = eps * max(1.0, abs(y_base[j]))
        y_plus = list(y_base)
        y_minus = list(y_base)
        y_plus[j] += step
        y_minus[j] = max(y_minus[j] - step, 0.0)
        h_eff = y_plus[j] - y_minus[j]
        f_plus = python_rhs(circuit_id, y_plus, params)
        f_minus = python_rhs(circuit_id, y_minus, params)
        for i in range(d):
            jac[i][j] = (f_plus[i] - f_minus[i]) / max(h_eff, 1e-12)
    return jac


def eigenvalues_small_matrix(mat: Sequence[Sequence[float]]) -> List[complex]:
    """Compute eigenvalues for 1x1, 2x2 (exact), or general DxD real matrix (shifted QR)."""
    d = len(mat)
    if d == 1:
        return [complex(mat[0][0], 0.0)]
    if d == 2:
        a, b = mat[0][0], mat[0][1]
        c, e = mat[1][0], mat[1][1]
        tr = a + e
        det = a * e - b * c
        disc = tr * tr - 4.0 * det
        sq = cmath.sqrt(disc)
        return [0.5 * (tr + sq), 0.5 * (tr - sq)]

    # General real DxD via Householder-less unshifted/Francis-style QR iteration (fast for D=6)
    A = [[float(mat[i][j]) for j in range(d)] for i in range(d)]
    for it in range(180):
        # Wilkinson shift from bottom-right 2x2 when real, else small shift
        mu = A[d - 1][d - 1]
        if it % 7 == 0:
            mu += 0.013
        # Shift A - mu*I
        for i in range(d):
            A[i][i] -= mu
        # Modified Gram-Schmidt QR
        Q = [[0.0] * d for _ in range(d)]
        R = [[0.0] * d for _ in range(d)]
        cols = [[A[i][j] for i in range(d)] for j in range(d)]
        for j in range(d):
            v = list(cols[j])
            for i in range(j):
                dot = sum(Q[r][i] * v[r] for r in range(d))
                R[i][j] = dot
                for r in range(d):
                    v[r] -= dot * Q[r][i]
            nrm = math.sqrt(sum(x * x for x in v))
            R[j][j] = nrm
            if nrm > 1e-14:
                for r in range(d):
                    Q[r][j] = v[r] / nrm
            else:
                Q[j][j] = 1.0
        # A = R @ Q + mu*I
        new_A = [[0.0] * d for _ in range(d)]
        for i in range(d):
            for j in range(d):
                s = 0.0
                for k in range(i, d):
                    s += R[i][k] * Q[k][j]
                new_A[i][j] = s
        for i in range(d):
            new_A[i][i] += mu
        A = new_A

    # Extract 1x1 and 2x2 diagonal blocks from quasi-upper-triangular Schur form
    eigs: List[complex] = []
    i = 0
    while i < d:
        if i + 1 < d and abs(A[i + 1][i]) > 1e-4:
            a, b = A[i][i], A[i][i + 1]
            c, e = A[i + 1][i], A[i + 1][i + 1]
            tr = a + e
            det = a * e - b * c
            sq = cmath.sqrt(tr * tr - 4.0 * det)
            eigs.append(0.5 * (tr + sq))
            eigs.append(0.5 * (tr - sq))
            i += 2
        else:
            eigs.append(complex(A[i][i], 0.0))
            i += 1
    return eigs


def solve_single_param_python(
    circuit_id: str,
    params: Sequence[float],
    t_max_override: float | None = None,
    n_eval_override: int | None = None,
) -> Tuple[List[float], List[List[List[float]]], List[bool], List[List[complex]]]:
    """Run all K ICs for one parameter vector in pure Python and compute endpoint Jacobians."""
    spec = CIRCUIT_SPECS[circuit_id]
    t_max = t_max_override if t_max_override is not None else spec.t_max
    n_eval = n_eval_override if n_eval_override is not None else spec.n_eval
    ics = generate_initial_conditions(circuit_id, params)

    ts: List[float] = []
    trajs: List[List[List[float]]] = []
    divs: List[bool] = []
    eigs_list: List[List[complex]] = []

    for y0 in ics:
        ts, tr, div = integrate_ode_python(circuit_id, y0, params, t_max, n_eval)
        trajs.append(tr)
        divs.append(div)
        if not div:
            jac = numerical_jacobian(circuit_id, tr[-1], params)
            eigs_list.append(eigenvalues_small_matrix(jac))
        else:
            eigs_list.append([])

    return ts, trajs, divs, eigs_list
