"""Production JAX + Diffrax (native float64) vectorized ODE & SDE solvers for Colab Pro A100.

Enforces `jax_enable_x64=True` to eliminate float32 stiffness/bifurcation drift.
Uses `diffrax.Kvaerno5()` (implicit ESDIRK stiff solver) + `jax.vmap`/`jax.jit`
and computes exact equilibrium Jacobians via `jax.jacfwd`.
Also includes a Chemical Langevin / demographic-noise SDE boundary robustness solver
for evaluating stochastic switching and noise resilience near bifurcation boundaries.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .circuits import CIRCUIT_SPECS, generate_initial_conditions, make_jax_rhs


def _ensure_x64() -> None:
    import jax

    jax.config.update("jax_enable_x64", True)


_COMPILED_ODE_SOLVERS: Dict[Tuple[str, float, float, int], object] = {}


def _get_compiled_ode_runner(
    circuit_id: str,
    rtol: float,
    atol: float,
    max_steps: int,
):
    key = (circuit_id, rtol, atol, max_steps)
    if key in _COMPILED_ODE_SOLVERS:
        return _COMPILED_ODE_SOLVERS[key]

    import diffrax
    import jax
    import jax.numpy as jnp

    spec = CIRCUIT_SPECS[circuit_id]
    rhs_fn = make_jax_rhs(circuit_id)
    ts_jnp = jnp.linspace(0.0, spec.t_max, spec.n_eval, dtype=jnp.float64)

    term = diffrax.ODETerm(rhs_fn)
    solver = diffrax.Kvaerno5()
    # Diffrax-recommended PID gains for implicit ESDIRK solvers (prevents step-size chattering)
    stepsize_controller = diffrax.PIDController(
        pcoeff=0.3, icoeff=0.3, dcoeff=0.0, rtol=rtol, atol=atol, dtmin=1e-7
    )
    saveat = diffrax.SaveAt(ts=ts_jnp)

    def _solve_single(y0, p):
        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=0.0,
            t1=spec.t_max,
            dt0=None,
            y0=y0,
            args=p,
            saveat=saveat,
            stepsize_controller=stepsize_controller,
            max_steps=max_steps,
            throw=False,
        )
        ok = sol.result == diffrax.RESULTS.successful
        ys = jnp.where(ok, jnp.maximum(sol.ys, 0.0), jnp.nan)
        n_steps = sol.stats["num_steps"]
        return ys, jnp.logical_not(ok), n_steps

    def _solve_param_ics(y0_k, p):
        return jax.vmap(_solve_single, in_axes=(0, None))(y0_k, p)

    @jax.jit
    def _run_batch(y0_b, p_b):
        ys_b, div_b, steps_b = jax.vmap(_solve_param_ics, in_axes=(0, 0))(y0_b, p_b)

        def _jac_at_end(y_end, p):
            y_safe = jnp.where(jnp.isfinite(y_end), jnp.maximum(y_end, 1e-12), 1.0)
            return jax.jacfwd(lambda y_: rhs_fn(0.0, y_, p))(y_safe)

        def _jac_k(ys_k, p):
            return jax.vmap(_jac_at_end, in_axes=(0, None))(ys_k[:, -1, :], p)

        jacs_b = jax.vmap(_jac_k, in_axes=(0, 0))(ys_b, p_b)
        return ys_b, div_b, jacs_b, steps_b

    _COMPILED_ODE_SOLVERS[key] = (ts_jnp, _run_batch)
    return ts_jnp, _run_batch


def solve_batch_ode_jax(
    circuit_id: str,
    params_batch: Sequence[Sequence[float]],
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 32768,
    return_steps: bool = False,
):
    """Solve a batch of B parameter vectors across K ICs in float64 on GPU/CPU.

    Returns
    -------
    ts : np.ndarray, shape (T,)
    trajectories : np.ndarray, shape (B, K, T, D)
    diverged : np.ndarray[bool], shape (B, K)
    jac_eigs : np.ndarray[complex128], shape (B, K, D)
    (optional) steps : np.ndarray[int], shape (B, K) when `return_steps=True`
    """
    _ensure_x64()
    import jax.numpy as jnp
    import numpy as np

    ts_jnp, _run_batch = _get_compiled_ode_runner(circuit_id, rtol, atol, max_steps)

    params_arr = jnp.asarray(params_batch, dtype=jnp.float64)
    ics_list = [generate_initial_conditions(circuit_id, p) for p in params_batch]
    y0_arr = jnp.asarray(ics_list, dtype=jnp.float64)  # (B, K, D)

    ys_b, div_b, jacs_b, steps_b = _run_batch(y0_arr, params_arr)
    ys_np = np.asarray(ys_b, dtype=np.float64)
    div_np = np.asarray(div_b, dtype=bool)
    jacs_np = np.asarray(jacs_b, dtype=np.float64)
    steps_np = np.asarray(steps_b, dtype=np.int32)

    # Compute complex eigenvalues in NumPy (CPU LAPACK supports arbitrary non-symmetric float64 matrices cleanly)
    b_size, k_size, d_size, _ = jacs_np.shape
    eigs_np = np.full((b_size, k_size, d_size), np.nan + 0.0j, dtype=np.complex128)
    for b in range(b_size):
        for k in range(k_size):
            if not div_np[b, k] and np.all(np.isfinite(jacs_np[b, k])):
                eigs_np[b, k] = np.linalg.eigvals(jacs_np[b, k])

    if return_steps:
        return np.asarray(ts_jnp, dtype=np.float64), ys_np, div_np, eigs_np, steps_np
    return np.asarray(ts_jnp, dtype=np.float64), ys_np, div_np, eigs_np


def _default_sde_dt(circuit_id: str) -> float:
    """Select stiff-safe fixed Itô Euler-Maruyama step size for CLE SDE integration."""
    if circuit_id in ("repressilator", "burden_repressilator", "activator_repressor"):
        return 0.005
    return 0.01


def compute_sde_ensemble_metrics(
    ys_sde,
    observable_idx: int,
    regime_labels: Sequence[str] | None = None,
) -> Dict[str, List[float]]:
    """Compute decoupled stochastic metrics from an SDE ensemble of shape (B, R, T, D).

    Separates:
    - `sde_tail_dispersion_fraction`: fraction of finite replicates whose tail mean
      deviates >30% from the ensemble median (measures demographic noise spread on
      all circuits, including low-baseline monostable systems).
    - `sde_basin_switching_rate`: fraction of finite replicates landing in a secondary
      steady-state cluster (via scale-aware Euclidean clustering of replicate end states;
      explicitly 0.0 for single-attractor circuits unless >=2 well-separated clusters form).
    - `sde_finite_fraction`: fraction of replicates that integrated cleanly without overflow.
    """
    import numpy as np
    from .classifier import _cluster_steady_states

    ys_arr = np.asarray(ys_sde, dtype=np.float64)
    b_size, n_rep, n_t, _ = ys_arr.shape
    obs = ys_arr[:, :, :, observable_idx]
    tail_start = int(0.6 * n_t)
    tail = obs[:, :, tail_start:]

    with np.errstate(invalid="ignore", divide="ignore"):
        rep_finite = np.all(np.isfinite(tail), axis=2)  # (B, R)
        finite_frac = np.mean(rep_finite, axis=1)
        rep_means = np.nanmean(tail, axis=2)
        rep_stds = np.nanstd(tail, axis=2)
        between_rep_std = np.nanstd(rep_means, axis=1)
        within_rep_amp = np.nanmean(np.nanmax(tail, axis=2) - np.nanmin(tail, axis=2), axis=1)
        mean_level = np.maximum(np.nanmean(rep_means, axis=1), 1e-3)
        noise_cv = np.where(np.isfinite(between_rep_std), between_rep_std / mean_level, np.nan)
        med = np.nanmedian(rep_means, axis=1, keepdims=True)
        dispersed = rep_finite & (np.abs(rep_means - med) > 0.3 * mean_level[:, None])
        n_valid = np.sum(rep_finite, axis=1)
        tail_disp_frac = np.where(n_valid > 0, np.sum(dispersed, axis=1) / np.maximum(n_valid, 1), np.nan)
        mean_tail_std = np.nanmean(rep_stds, axis=1)

    # Cluster replicate end-window means in full D-dimensional state space to detect true basin switching
    tail_full = ys_arr[:, :, int(0.85 * n_t) :, :]  # (B, R, T_end, D)
    basin_switch = np.full(b_size, np.nan, dtype=np.float64)
    for b in range(b_size):
        if regime_labels is not None and regime_labels[b] in ("monostable", "adaptation_pulse", "burden_collapse"):
            basin_switch[b] = 0.0 if n_valid[b] > 0 else np.nan
            continue
        valid_states = []
        for r in range(n_rep):
            if rep_finite[b, r]:
                end_mean = np.nanmean(tail_full[b, r], axis=0)
                if np.all(np.isfinite(end_mean)):
                    valid_states.append(end_mean.tolist())
        if len(valid_states) < 2:
            basin_switch[b] = 0.0 if len(valid_states) == 1 else np.nan
            continue
        centers, counts = _cluster_steady_states(valid_states)
        if len(centers) >= 2:
            basin_switch[b] = 1.0 - (max(counts) / sum(counts))
        else:
            basin_switch[b] = 0.0

    return {
        "sde_finite_fraction": finite_frac.tolist(),
        "sde_between_rep_cv": noise_cv.tolist(),
        "sde_within_rep_amp": within_rep_amp.tolist(),
        "sde_tail_dispersion_fraction": tail_disp_frac.tolist(),
        "sde_basin_switching_rate": basin_switch.tolist(),
        "sde_switching_fraction": tail_disp_frac.tolist(),  # v0.1 backwards-compatible alias
        "sde_mean_tail_std": mean_tail_std.tolist(),
    }


def solve_batch_sde_boundary_jax(
    circuit_id: str,
    params_batch: Sequence[Sequence[float]],
    noise_sigma: float = 0.08,
    n_replicates: int = 8,
    seed: int = 2026,
    dt: float | None = None,
    regime_labels: Sequence[str] | None = None,
) -> Dict[str, object]:
    """Evaluate stochastic noise robustness (Itô Chemical Langevin multiplicative noise).

    Integrates dY = f(Y; theta) dt + sigma * sqrt(max(Y, 1e-4)) dW using Diffrax
    VirtualBrownianTree and `diffrax.Euler()` (Itô Euler-Maruyama) in float64 across
    `n_replicates` independent Brownian paths per parameter vector.

    Note: `diffrax.Euler()` is deliberately used instead of `diffrax.ReversibleHeun()`
    because (1) the Chemical Langevin Equation is an Itô SDE, and (2) ReversibleHeun
    has a parasitic root r = -(1 + h*lambda/2) that grows exponentially (~exp(lambda*T/2))
    on dissipative biological ODEs over long horizons (T=150).
    """
    _ensure_x64()
    import diffrax
    import jax
    import jax.numpy as jnp
    import numpy as np

    spec = CIRCUIT_SPECS[circuit_id]
    rhs_fn = make_jax_rhs(circuit_id)
    d_state = len(spec.state_names)
    step_dt = _default_sde_dt(circuit_id) if dt is None else float(dt)
    t_max = min(spec.t_max, 150.0)
    ts_jnp = jnp.linspace(0.0, t_max, 200, dtype=jnp.float64)

    params_arr = jnp.asarray(params_batch, dtype=jnp.float64)
    y0_first = jnp.asarray(
        [generate_initial_conditions(circuit_id, p)[0] for p in params_batch],
        dtype=jnp.float64,
    )

    def _diffusion(t, y, args):
        y_pos = jnp.maximum(y, 1e-4)
        return jnp.diag(noise_sigma * jnp.sqrt(y_pos))

    def _solve_one_path(y0, p, key):
        bm = diffrax.VirtualBrownianTree(
            t0=0.0, t1=t_max, tol=step_dt / 2.0, shape=(d_state,), key=key
        )
        terms = diffrax.MultiTerm(
            diffrax.ODETerm(rhs_fn),
            diffrax.ControlTerm(_diffusion, bm),
        )
        sol = diffrax.diffeqsolve(
            terms,
            diffrax.Euler(),
            t0=0.0,
            t1=t_max,
            dt0=step_dt,
            y0=y0,
            args=p,
            saveat=diffrax.SaveAt(ts=ts_jnp),
            max_steps=int(t_max / step_dt) + 512,
            throw=False,
        )
        ok = (sol.result == diffrax.RESULTS.successful) & jnp.all(
            jnp.isfinite(sol.ys) & (jnp.abs(sol.ys) < 1e6)
        )
        return jnp.where(ok, jnp.maximum(sol.ys, 0.0), jnp.nan)

    def _solve_replicates(y0, p, keys):
        return jax.vmap(_solve_one_path, in_axes=(None, None, 0))(y0, p, keys)

    b_size = len(params_batch)
    master_key = jax.random.PRNGKey(seed)
    keys = jax.random.split(master_key, b_size * n_replicates).reshape(b_size, n_replicates, 2)

    @jax.jit
    def _run_sde(y0_b, p_b, k_b):
        return jax.vmap(_solve_replicates, in_axes=(0, 0, 0))(y0_b, p_b, k_b)

    ys_sde = np.asarray(_run_sde(y0_first, params_arr, keys), dtype=np.float64)  # (B, R, T, D)
    metrics = compute_sde_ensemble_metrics(
        ys_sde, observable_idx=spec.observable_idx, regime_labels=regime_labels
    )
    return {
        "sde_noise_sigma": float(noise_sigma),
        "sde_dt": float(step_dt),
        **metrics,
    }


def compress_trajectory(traj_1d: Sequence[float], target_len: int = 64) -> List[float]:
    """Uniformly downsample a 1D trajectory to `target_len` float32-compatible values."""
    n = len(traj_1d)
    if n == 0:
        return [0.0] * target_len
    if n == target_len:
        return [float(x) for x in traj_1d]
    out: List[float] = []
    for i in range(target_len):
        pos = i * (n - 1) / max(target_len - 1, 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        val = float(traj_1d[lo]) * (1.0 - frac) + float(traj_1d[hi]) * frac
        out.append(round(val, 5))
    return out
