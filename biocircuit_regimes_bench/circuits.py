"""Canonical synthetic biocircuit ODE specifications, registry, ICs, and analytical formulas.

Supports registering custom circuits via `register_circuit(...)` without modifying core
solver, sampler, classifier, or split modules.

Dual execution:
- GPU execution: JAX + Diffrax in native float64 (`jax_enable_x64=True`).
- Local verification: pure-Python math vector fields with identical equations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ParamSpec:
    name: str
    low: float
    high: float
    scale: str  # "log" or "linear"
    description: str


@dataclass(frozen=True)
class CircuitSpec:
    circuit_id: str
    family_name: str
    display_name: str
    state_names: Tuple[str, ...]
    observable_idx: int  # Primary state index for 1D summaries / FFT / pulse
    params: Tuple[ParamSpec, ...]
    t_max: float
    n_eval: int
    n_ics: int
    ood_param: str  # Parameter used for OOD upper-tail extrapolation split
    has_burden: bool
    is_step_response: bool
    equations_latex: Tuple[str, ...]
    analytical_note: str
    default_plot_axes: Tuple[str, str] = ("", "")


@dataclass(frozen=True)
class CircuitEntry:
    """Self-contained registration record for a biocircuit ODE system."""

    spec: CircuitSpec
    ic_fn: Callable[[Sequence[float]], List[List[float]]]
    python_rhs_fn: Callable[[Sequence[float], Sequence[float]], List[float]]
    jax_rhs_factory: Callable[[], Callable[[float, Any, Any], Any]]
    growth_ratio_fn: Optional[Callable[[Sequence[float], Sequence[float]], float]] = None


# Constants for burden-coupled models & I1-FFL baseline input
BURDEN_GAMMA0 = 0.1
BURDEN_MU0 = 1.0
I1_FFL_X0 = 0.2

# Global registries (kept synchronized via `register_circuit`)
CIRCUIT_REGISTRY: Dict[str, CircuitEntry] = {}
CIRCUIT_SPECS: Dict[str, CircuitSpec] = {}
DEFAULT_PLOT_AXES: Dict[str, Tuple[str, str]] = {}


def register_circuit(
    spec: CircuitSpec,
    ic_fn: Callable[[Sequence[float]], List[List[float]]],
    python_rhs_fn: Callable[[Sequence[float], Sequence[float]], List[float]],
    jax_rhs_factory: Callable[[], Callable[[float, Any, Any], Any]],
    growth_ratio_fn: Optional[Callable[[Sequence[float], Sequence[float]], float]] = None,
    overwrite: bool = False,
) -> CircuitEntry:
    """Register a biocircuit ODE system into the benchmark registry."""
    cid = spec.circuit_id
    if cid in CIRCUIT_REGISTRY and not overwrite:
        raise ValueError(f"Circuit '{cid}' is already registered (pass overwrite=True to replace).")
    entry = CircuitEntry(
        spec=spec,
        ic_fn=ic_fn,
        python_rhs_fn=python_rhs_fn,
        jax_rhs_factory=jax_rhs_factory,
        growth_ratio_fn=growth_ratio_fn,
    )
    CIRCUIT_REGISTRY[cid] = entry
    CIRCUIT_SPECS[cid] = spec
    if spec.default_plot_axes[0] and spec.default_plot_axes[1]:
        DEFAULT_PLOT_AXES[cid] = spec.default_plot_axes
    elif len(spec.params) >= 2:
        DEFAULT_PLOT_AXES[cid] = (spec.params[0].name, spec.params[1].name)
    return entry


def unregister_circuit(circuit_id: str) -> None:
    """Remove a circuit from the registry (useful in tests)."""
    CIRCUIT_REGISTRY.pop(circuit_id, None)
    CIRCUIT_SPECS.pop(circuit_id, None)
    DEFAULT_PLOT_AXES.pop(circuit_id, None)


def list_circuits() -> Tuple[str, ...]:
    """Return registered circuit IDs in registration order."""
    return tuple(CIRCUIT_REGISTRY.keys())


def get_circuit(circuit_id: str) -> CircuitEntry:
    if circuit_id not in CIRCUIT_REGISTRY:
        raise ValueError(f"Unknown circuit_id: {circuit_id}")
    return CIRCUIT_REGISTRY[circuit_id]


# --- Analytical Bifurcation Reference Formulas (Ground-Truth Verification) ---

def i1_ffl_steady_state(params: Sequence[float], x_val: float) -> Tuple[float, float]:
    """Closed-form analytical steady state (Y*, Z*) for I1-FFL at constant input X."""
    beta_Y, beta_Z, gamma_Y, K_xy, K_xz, K_yz, n_x, n_y, beta0, _ = params
    x_pos = max(x_val, 0.0)
    act_y = (x_pos ** n_x) / (K_xy ** n_x + x_pos ** n_x)
    y_star = (beta_Y / gamma_Y) * act_y
    act_z = (x_pos ** n_x) / (K_xz ** n_x + x_pos ** n_x)
    rep_z = (K_yz ** n_y) / (K_yz ** n_y + max(y_star, 0.0) ** n_y)
    z_star = beta0 + beta_Z * act_z * rep_z
    return (y_star, z_star)


def analytical_toggle_pitchfork_alpha_c(n: float) -> float:
    """Exact symmetric Toggle Switch pitchfork critical alpha_c(n) for beta0=0, gamma2=1, n>1."""
    if n <= 1.0:
        return math.inf
    return n / ((n - 1.0) ** (1.0 + 1.0 / n))


def analytical_repressilator_hopf_xc(beta: float) -> float:
    """Exact symmetric Elowitz-Leibler Repressilator Hopf threshold X_c(beta)."""
    term = (1.0 + beta) ** 2 / beta
    return (term / 3.0) * (math.sqrt(1.0 + 12.0 / term) - 1.0)


def analytical_repressilator_hopf_alpha_c(n: float, beta: float) -> float:
    """Exact symmetric Repressilator Hopf critical alpha_c(n, beta) for beta0=0, delta=1."""
    xc = analytical_repressilator_hopf_xc(beta)
    if n <= xc:
        return math.inf
    x_pow_n = xc / (n - xc)
    x_star = x_pow_n ** (1.0 / n)
    return x_star * (1.0 + x_pow_n)


def analytical_auto_activator_sn_alpha_c(n: float, K: float = 1.0) -> float:
    """Exact saddle-node critical alpha_c(n) for Auto-Activator at beta0=0, n>1."""
    if n <= 1.0:
        return math.inf
    return K * n / ((n - 1.0) ** (1.0 - 1.0 / n))


def analytical_auto_activator_cusp_n2(K: float = 1.0) -> Tuple[float, float]:
    """Exact cusp point (alpha_cusp, beta0_cusp) for Auto-Activator at n=2."""
    return (K * 8.0 / (3.0 * math.sqrt(3.0)), K * 1.0 / (3.0 * math.sqrt(3.0)))


# --- Smooth Positivity Guard for Implicit JAX/Diffrax Solvers ---

def _make_smooth_pos():
    import jax.numpy as jnp

    def _smooth_pos(x):
        eps2 = 1e-14
        root = jnp.sqrt(x * x + eps2)
        pos_branch = 0.5 * (root + jnp.maximum(x, 0.0))
        neg_branch = 0.5 * eps2 / (root + jnp.maximum(-x, 0.0))
        return jnp.where(x >= 0.0, pos_branch, neg_branch)

    return jnp, _smooth_pos


# --- Canonical 7 Biocircuit Registrations ---

def _register_builtin_circuits() -> None:
    # 1. Toggle Switch
    def _ic_toggle(params: Sequence[float]) -> List[List[float]]:
        alpha1, alpha2, _, _, gamma2, beta0 = params
        u_hi = beta0 + alpha1
        v_hi = (beta0 + alpha2) / gamma2
        return [[u_hi, 0.01], [0.01, v_hi], [u_hi, v_hi], [0.01, 0.01]]

    def _rhs_toggle_py(y: Sequence[float], params: Sequence[float]) -> List[float]:
        u, v = max(y[0], 0.0), max(y[1], 0.0)
        alpha1, alpha2, n1, n2, gamma2, beta0 = params
        return [
            beta0 + alpha1 / (1.0 + v ** n1) - u,
            beta0 + alpha2 / (1.0 + u ** n2) - gamma2 * v,
        ]

    def _rhs_toggle_jax():
        jnp, _smooth_pos = _make_smooth_pos()

        def rhs(t, y, params):
            u_raw, v_raw = y[0], y[1]
            u_p, v_p = _smooth_pos(u_raw), _smooth_pos(v_raw)
            alpha1, alpha2, n1, n2, gamma2, beta0 = params
            du = beta0 + alpha1 / (1.0 + jnp.power(v_p, n1)) - u_raw
            dv = beta0 + alpha2 / (1.0 + jnp.power(u_p, n2)) - gamma2 * v_raw
            return jnp.stack([du, dv])

        return rhs

    register_circuit(
        spec=CircuitSpec(
            circuit_id="toggle_switch",
            family_name="Mutual Repression",
            display_name="Genetic Toggle Switch",
            state_names=("u", "v"),
            observable_idx=0,
            params=(
                ParamSpec("alpha1", 0.5, 50.0, "log", "Gene u maximal transcription rate"),
                ParamSpec("alpha2", 0.5, 50.0, "log", "Gene v maximal transcription rate"),
                ParamSpec("n1", 0.8, 5.0, "linear", "Hill cooperativity of v repressing u"),
                ParamSpec("n2", 0.8, 5.0, "linear", "Hill cooperativity of u repressing v"),
                ParamSpec("gamma2", 0.3, 3.0, "log", "Relative degradation rate of v (gamma1=1)"),
                ParamSpec("beta0", 1e-3, 1.0, "log", "Basal promoter leakage"),
            ),
            t_max=200.0,
            n_eval=400,
            n_ics=4,
            ood_param="n1",
            has_burden=False,
            is_step_response=False,
            equations_latex=(
                "du/dt = beta_0 + alpha_1 / (1 + v^{n_1}) - u",
                "dv/dt = beta_0 + alpha_2 / (1 + u^{n_2}) - gamma_2 * v",
            ),
            analytical_note="Symmetric (alpha1=alpha2=alpha, n1=n2=n>1, gamma2=1, beta0=0) pitchfork bifurcation at alpha_c(n) = n / (n-1)^(1+1/n); n=2 -> alpha_c = 2.0.",
            default_plot_axes=("alpha1", "n1"),
        ),
        ic_fn=_ic_toggle,
        python_rhs_fn=_rhs_toggle_py,
        jax_rhs_factory=_rhs_toggle_jax,
    )

    # 2. Repressilator
    def _ic_repressilator(params: Sequence[float]) -> List[List[float]]:
        alpha, _, _, beta0, _ = params
        s = max(1.0, min(alpha + beta0, 20.0))
        return [
            [0.2 * s, 1.5 * s, 0.05 * s, 0.2 * s, 1.5 * s, 0.05 * s],
            [2.0 * s, 0.1 * s, 0.8 * s, 1.6 * s, 0.15 * s, 0.7 * s],
        ]

    def _rhs_repressilator_py(y: Sequence[float], params: Sequence[float]) -> List[float]:
        m1, m2, m3, p1, p2, p3 = (max(val, 0.0) for val in y)
        alpha, beta, n, beta0, delta = params
        a1, a2, a3 = alpha, alpha * delta, alpha / delta
        return [
            beta0 + a1 / (1.0 + p3 ** n) - m1,
            beta0 + a2 / (1.0 + p1 ** n) - m2,
            beta0 + a3 / (1.0 + p2 ** n) - m3,
            beta * (m1 - p1),
            beta * (m2 - p2),
            beta * (m3 - p3),
        ]

    def _rhs_repressilator_jax():
        jnp, _smooth_pos = _make_smooth_pos()

        def rhs(t, y, params):
            m1, m2, m3, p1, p2, p3 = y[0], y[1], y[2], y[3], y[4], y[5]
            p1_p, p2_p, p3_p = _smooth_pos(p1), _smooth_pos(p2), _smooth_pos(p3)
            alpha, beta, n, beta0, delta = params
            a1, a2, a3 = alpha, alpha * delta, alpha / delta
            dm1 = beta0 + a1 / (1.0 + jnp.power(p3_p, n)) - m1
            dm2 = beta0 + a2 / (1.0 + jnp.power(p1_p, n)) - m2
            dm3 = beta0 + a3 / (1.0 + jnp.power(p2_p, n)) - m3
            dp1 = beta * (m1 - p1)
            dp2 = beta * (m2 - p2)
            dp3 = beta * (m3 - p3)
            return jnp.stack([dm1, dm2, dm3, dp1, dp2, dp3])

        return rhs

    register_circuit(
        spec=CircuitSpec(
            circuit_id="repressilator",
            family_name="Cyclic Repression Ring",
            display_name="Elowitz-Leibler Repressilator",
            state_names=("m1", "m2", "m3", "p1", "p2", "p3"),
            observable_idx=3,
            params=(
                ParamSpec("alpha", 1.0, 200.0, "log", "Baseline maximal transcription rate"),
                ParamSpec("beta", 0.1, 10.0, "log", "Protein-to-mRNA degradation ratio"),
                ParamSpec("n", 1.2, 5.0, "linear", "Repression Hill cooperativity"),
                ParamSpec("beta0", 1e-3, 1.0, "log", "Basal transcriptional leakage"),
                ParamSpec("delta", 0.5, 2.0, "log", "Ring expression asymmetry factor"),
            ),
            t_max=400.0,
            n_eval=500,
            n_ics=2,
            ood_param="n",
            has_burden=False,
            is_step_response=False,
            equations_latex=(
                "dm_i/dt = beta_0 + alpha_i / (1 + p_{i-1}^n) - m_i,  i=1,2,3 (cyclic)",
                "dp_i/dt = beta * (m_i - p_i),  alpha_1=alpha, alpha_2=alpha*delta, alpha_3=alpha/delta",
            ),
            analytical_note="Symmetric (delta=1, beta0=0) Hopf boundary X_c(beta) = ((1+beta)^2/(3*beta))*(sqrt(1+12*beta/(1+beta)^2)-1); n=2, beta=1 -> alpha_c = 3*sqrt(2) ~= 4.2426.",
            default_plot_axes=("alpha", "n"),
        ),
        ic_fn=_ic_repressilator,
        python_rhs_fn=_rhs_repressilator_py,
        jax_rhs_factory=_rhs_repressilator_jax,
    )

    # 3. I1-FFL
    def _ic_i1_ffl(params: Sequence[float]) -> List[List[float]]:
        y0, z0 = i1_ffl_steady_state(params, I1_FFL_X0)
        return [[y0, z0]]

    def _rhs_i1_ffl_py(y: Sequence[float], params: Sequence[float]) -> List[float]:
        Y, Z = max(y[0], 0.0), max(y[1], 0.0)
        beta_Y, beta_Z, gamma_Y, K_xy, K_xz, K_yz, n_x, n_y, beta0, fold_X = params
        X = I1_FFL_X0 * fold_X
        dY = beta_Y * (X ** n_x) / (K_xy ** n_x + X ** n_x) - gamma_Y * Y
        dZ = (
            beta0
            + beta_Z
            * ((X ** n_x) / (K_xz ** n_x + X ** n_x))
            * ((K_yz ** n_y) / (K_yz ** n_y + Y ** n_y))
            - Z
        )
        return [dY, dZ]

    def _rhs_i1_ffl_jax():
        jnp, _smooth_pos = _make_smooth_pos()

        def rhs(t, y, params):
            Y_raw, Z_raw = y[0], y[1]
            Y_p = _smooth_pos(Y_raw)
            beta_Y, beta_Z, gamma_Y, K_xy, K_xz, K_yz, n_x, n_y, beta0, fold_X = params
            X = I1_FFL_X0 * fold_X
            x_nx = jnp.power(X, n_x)
            dY = beta_Y * x_nx / (jnp.power(K_xy, n_x) + x_nx) - gamma_Y * Y_raw
            dZ = (
                beta0
                + beta_Z
                * (x_nx / (jnp.power(K_xz, n_x) + x_nx))
                * (jnp.power(K_yz, n_y) / (jnp.power(K_yz, n_y) + jnp.power(Y_p, n_y)))
                - Z_raw
            )
            return jnp.stack([dY, dZ])

        return rhs

    register_circuit(
        spec=CircuitSpec(
            circuit_id="i1_ffl",
            family_name="Feed-Forward Pulse Adaptation",
            display_name="Type-1 Incoherent Feed-Forward Loop",
            state_names=("Y", "Z"),
            observable_idx=1,
            params=(
                ParamSpec("beta_Y", 0.5, 50.0, "log", "Repressor Y maximal synthesis rate"),
                ParamSpec("beta_Z", 0.5, 50.0, "log", "Output Z maximal synthesis rate"),
                ParamSpec("gamma_Y", 0.05, 2.0, "log", "Repressor Y degradation ratio (gamma_Z=1)"),
                ParamSpec("K_xy", 0.1, 10.0, "log", "X->Y activation half-saturation"),
                ParamSpec("K_xz", 0.1, 10.0, "log", "X->Z activation half-saturation"),
                ParamSpec("K_yz", 0.1, 10.0, "log", "Y-|Z repression half-saturation"),
                ParamSpec("n_x", 1.0, 4.0, "linear", "Activation Hill coefficient"),
                ParamSpec("n_y", 1.0, 4.0, "linear", "Repression Hill coefficient"),
                ParamSpec("beta0", 1e-3, 0.5, "log", "Basal Z expression"),
                ParamSpec("fold_X", 3.0, 25.0, "log", "Step-input fold change X1/X0 (X0=0.2)"),
            ),
            t_max=150.0,
            n_eval=400,
            n_ics=1,
            ood_param="fold_X",
            has_burden=False,
            is_step_response=True,
            equations_latex=(
                "dY/dt = beta_Y * X^{n_x} / (K_{xy}^{n_x} + X^{n_x}) - gamma_Y * Y",
                "dZ/dt = beta_0 + beta_Z * (X^{n_x}/(K_{xz}^{n_x}+X^{n_x})) * (K_{yz}^{n_y}/(K_{yz}^{n_y}+Y^{n_y})) - Z",
            ),
            analytical_note="Closed-form steady states Y*(X), Z*(X); lower-triangular Jacobian guarantees eigenvalues {-gamma_Y, -1} < 0 (zero bistability/oscillation possible).",
            default_plot_axes=("gamma_Y", "fold_X"),
        ),
        ic_fn=_ic_i1_ffl,
        python_rhs_fn=_rhs_i1_ffl_py,
        jax_rhs_factory=_rhs_i1_ffl_jax,
    )

    # 4. Auto-Activator
    def _ic_auto_activator(params: Sequence[float]) -> List[List[float]]:
        alpha, K, _, beta0 = params
        x_hi = beta0 + alpha
        return [[0.01 * K], [0.5 * K], [1.2 * x_hi], [2.5 * x_hi]]

    def _rhs_auto_activator_py(y: Sequence[float], params: Sequence[float]) -> List[float]:
        x = max(y[0], 0.0)
        alpha, K, n, beta0 = params
        return [beta0 + alpha * (x ** n) / (K ** n + x ** n) - x]

    def _rhs_auto_activator_jax():
        jnp, _smooth_pos = _make_smooth_pos()

        def rhs(t, y, params):
            x_raw = y[0]
            x_p = _smooth_pos(x_raw)
            alpha, K, n, beta0 = params
            x_n = jnp.power(x_p, n)
            dx = beta0 + alpha * x_n / (jnp.power(K, n) + x_n) - x_raw
            return jnp.stack([dx])

        return rhs

    register_circuit(
        spec=CircuitSpec(
            circuit_id="auto_activator",
            family_name="Positive Autoregulation",
            display_name="Positive-Feedback Auto-Activator",
            state_names=("x",),
            observable_idx=0,
            params=(
                ParamSpec("alpha", 0.3, 40.0, "log", "Maximal self-activation rate"),
                ParamSpec("K", 0.2, 5.0, "log", "Promoter binding half-saturation"),
                ParamSpec("n", 0.8, 5.0, "linear", "Self-activation Hill cooperativity"),
                ParamSpec("beta0", 1e-3, 2.0, "log", "Basal transcriptional leakage"),
            ),
            t_max=200.0,
            n_eval=400,
            n_ics=4,
            ood_param="n",
            has_burden=False,
            is_step_response=False,
            equations_latex=("dx/dt = beta_0 + alpha * x^n / (K^n + x^n) - x",),
            analytical_note="At K=1, beta0=0: saddle-node alpha_c(n) = n/(n-1)^(1-1/n) (n=2 -> alpha_c=2.0). Exact n=2 cusp at (alpha=8/(3*sqrt(3)), beta0=1/(3*sqrt(3))).",
            default_plot_axes=("alpha", "n"),
        ),
        ic_fn=_ic_auto_activator,
        python_rhs_fn=_rhs_auto_activator_py,
        jax_rhs_factory=_rhs_auto_activator_jax,
    )

    # 5. Activator-Repressor Oscillator
    def _ic_act_rep(params: Sequence[float]) -> List[List[float]]:
        alpha_A, alpha_R, gamma_R, K_R, _, _, _, beta_A, beta_R = params
        a_hi = max(1.0, beta_A + alpha_A)
        r_hi = max(1.0, (beta_R + alpha_R) / max(gamma_R, 0.05))
        return [[0.05, 0.05], [0.8 * a_hi, 0.05], [0.05, 0.5 * r_hi], [0.5 * a_hi, 0.5 * K_R]]

    def _rhs_act_rep_py(y: Sequence[float], params: Sequence[float]) -> List[float]:
        A, R = max(y[0], 0.0), max(y[1], 0.0)
        alpha_A, alpha_R, gamma_R, K_R, K_AR, n_A, n_R, beta_A, beta_R = params
        act_A = (A ** n_A) / (1.0 + A ** n_A)
        rep_R = 1.0 / (1.0 + (R / K_R) ** n_R)
        dA = beta_A + alpha_A * act_A * rep_R - A
        dR = beta_R + alpha_R * (A ** n_A) / (K_AR ** n_A + A ** n_A) - gamma_R * R
        return [dA, dR]

    def _rhs_act_rep_jax():
        jnp, _smooth_pos = _make_smooth_pos()

        def rhs(t, y, params):
            A_raw, R_raw = y[0], y[1]
            A_p, R_p = _smooth_pos(A_raw), _smooth_pos(R_raw)
            alpha_A, alpha_R, gamma_R, K_R, K_AR, n_A, n_R, beta_A, beta_R = params
            a_na = jnp.power(A_p, n_A)
            act_A = a_na / (1.0 + a_na)
            rep_R = 1.0 / (1.0 + jnp.power(R_p / K_R, n_R))
            dA = beta_A + alpha_A * act_A * rep_R - A_raw
            dR = beta_R + alpha_R * a_na / (jnp.power(K_AR, n_A) + a_na) - gamma_R * R_raw
            return jnp.stack([dA, dR])

        return rhs

    register_circuit(
        spec=CircuitSpec(
            circuit_id="activator_repressor",
            family_name="Relaxation Oscillator",
            display_name="Activator-Repressor Oscillator",
            state_names=("A", "R"),
            observable_idx=0,
            params=(
                ParamSpec("alpha_A", 2.0, 80.0, "log", "Activator maximal synthesis rate"),
                ParamSpec("alpha_R", 1.0, 80.0, "log", "Repressor maximal synthesis rate"),
                ParamSpec("gamma_R", 0.05, 1.5, "log", "Repressor-to-activator timescale ratio"),
                ParamSpec("K_R", 0.2, 6.0, "log", "Repression threshold of R on A"),
                ParamSpec("K_AR", 0.2, 6.0, "log", "Activation threshold of A on R"),
                ParamSpec("n_A", 1.5, 4.5, "linear", "Activator Hill cooperativity"),
                ParamSpec("n_R", 1.5, 4.5, "linear", "Repressor Hill cooperativity"),
                ParamSpec("beta_A", 1e-3, 0.3, "log", "Activator basal leakage"),
                ParamSpec("beta_R", 1e-3, 0.3, "log", "Repressor basal leakage"),
            ),
            t_max=400.0,
            n_eval=500,
            n_ics=4,
            ood_param="alpha_A",
            has_burden=False,
            is_step_response=False,
            equations_latex=(
                "dA/dt = beta_A + alpha_A * (A^{n_A}/(1+A^{n_A})) * (1/(1+(R/K_R)^{n_R})) - A",
                "dR/dt = beta_R + alpha_R * (A^{n_A}/(K_{AR}^{n_A}+A^{n_A})) - gamma_R * R",
            ),
            analytical_note="Exact 2D Hopf bifurcation occurs where Tr(J) = J_AA - gamma_R = 0 and det(J) = -gamma_R^2 - J_AR*J_RA > 0; also supports bistability when det(J) < 0.",
            default_plot_axes=("alpha_A", "gamma_R"),
        ),
        ic_fn=_ic_act_rep,
        python_rhs_fn=_rhs_act_rep_py,
        jax_rhs_factory=_rhs_act_rep_jax,
    )

    # 6. Burden-Coupled Toggle Switch
    def _ic_burden_toggle(params: Sequence[float]) -> List[List[float]]:
        alpha1, alpha2, _, _, beta0, c_r, _ = params
        eff1 = (beta0 + alpha1) / (1.0 + c_r * (beta0 + alpha1))
        eff2 = (beta0 + alpha2) / (1.0 + c_r * (beta0 + alpha2))
        u_hi = eff1 / (BURDEN_GAMMA0 + BURDEN_MU0)
        v_hi = eff2 / (BURDEN_GAMMA0 + BURDEN_MU0)
        return [[u_hi, 0.01], [0.01, v_hi], [u_hi, v_hi], [0.01, 0.01]]

    def _rhs_burden_toggle_py(y: Sequence[float], params: Sequence[float]) -> List[float]:
        u, v = max(y[0], 0.0), max(y[1], 0.0)
        alpha1, alpha2, n1, n2, beta0, c_r, kappa_b = params
        wu = beta0 + alpha1 / (1.0 + v ** n1)
        wv = beta0 + alpha2 / (1.0 + u ** n2)
        denom = 1.0 + c_r * (wu + wv)
        mu = BURDEN_MU0 / (1.0 + kappa_b * (u + v))
        return [wu / denom - (BURDEN_GAMMA0 + mu) * u, wv / denom - (BURDEN_GAMMA0 + mu) * v]

    def _rhs_burden_toggle_jax():
        jnp, _smooth_pos = _make_smooth_pos()

        def rhs(t, y, params):
            u_raw, v_raw = y[0], y[1]
            u_p, v_p = _smooth_pos(u_raw), _smooth_pos(v_raw)
            alpha1, alpha2, n1, n2, beta0, c_r, kappa_b = params
            wu = beta0 + alpha1 / (1.0 + jnp.power(v_p, n1))
            wv = beta0 + alpha2 / (1.0 + jnp.power(u_p, n2))
            denom = 1.0 + c_r * (wu + wv)
            mu = BURDEN_MU0 / (1.0 + kappa_b * (u_p + v_p))
            du = wu / denom - (BURDEN_GAMMA0 + mu) * u_raw
            dv = wv / denom - (BURDEN_GAMMA0 + mu) * v_raw
            return jnp.stack([du, dv])

        return rhs

    def _growth_burden_toggle(state: Sequence[float], params: Sequence[float]) -> float:
        kappa_b = params[6]
        return 1.0 / (1.0 + kappa_b * (max(state[0], 0.0) + max(state[1], 0.0)))

    register_circuit(
        spec=CircuitSpec(
            circuit_id="burden_toggle",
            family_name="Host-Resource Coupled",
            display_name="Burden-Coupled Toggle Switch",
            state_names=("u", "v"),
            observable_idx=0,
            params=(
                ParamSpec("alpha1", 0.5, 50.0, "log", "Gene u maximal transcription demand"),
                ParamSpec("alpha2", 0.5, 50.0, "log", "Gene v maximal transcription demand"),
                ParamSpec("n1", 1.0, 5.0, "linear", "Repression cooperativity of v on u"),
                ParamSpec("n2", 1.0, 5.0, "linear", "Repression cooperativity of u on v"),
                ParamSpec("beta0", 1e-3, 1.0, "log", "Basal transcription demand"),
                ParamSpec("c_r", 1e-3, 0.5, "log", "Ribosome/resource competition load"),
                ParamSpec("kappa_b", 1e-3, 0.5, "log", "Heterologous protein growth-burden factor"),
            ),
            t_max=200.0,
            n_eval=400,
            n_ics=4,
            ood_param="kappa_b",
            has_burden=True,
            is_step_response=False,
            equations_latex=(
                "w_u = beta_0 + alpha_1/(1+v^{n_1}),  w_v = beta_0 + alpha_2/(1+u^{n_2}),  mu = 1 / (1 + kappa_b*(u+v))",
                "du/dt = w_u/(1+c_r*(w_u+w_v)) - (0.1+mu)*u,  dv/dt = w_v/(1+c_r*(w_u+w_v)) - (0.1+mu)*v",
            ),
            analytical_note="Symmetric toggle (gamma=1.1 at zero load) coupled to resource competition (c_r) and growth dilution (mu); high protein load triggers growth arrest (mu/mu_0 < 0.15).",
            default_plot_axes=("alpha1", "kappa_b"),
        ),
        ic_fn=_ic_burden_toggle,
        python_rhs_fn=_rhs_burden_toggle_py,
        jax_rhs_factory=_rhs_burden_toggle_jax,
        growth_ratio_fn=_growth_burden_toggle,
    )

    # 7. Burden-Coupled Repressilator
    def _ic_burden_repressilator(params: Sequence[float]) -> List[List[float]]:
        alpha, _, _, beta0, c_r, _ = params
        eff = (beta0 + alpha) / (1.0 + c_r * (beta0 + alpha))
        s = max(0.5, min(eff, 15.0))
        return [
            [0.2 * s, 1.5 * s, 0.05 * s, 0.2 * s, 1.5 * s, 0.05 * s],
            [2.0 * s, 0.1 * s, 0.8 * s, 1.6 * s, 0.15 * s, 0.7 * s],
        ]

    def _rhs_burden_repressilator_py(y: Sequence[float], params: Sequence[float]) -> List[float]:
        m1, m2, m3, p1, p2, p3 = (max(val, 0.0) for val in y)
        alpha, beta, n, beta0, c_r, kappa_b = params
        w1 = beta0 + alpha / (1.0 + p3 ** n)
        w2 = beta0 + alpha / (1.0 + p1 ** n)
        w3 = beta0 + alpha / (1.0 + p2 ** n)
        denom = 1.0 + c_r * (w1 + w2 + w3)
        mu = BURDEN_MU0 / (1.0 + kappa_b * (p1 + p2 + p3))
        return [
            w1 / denom - (BURDEN_GAMMA0 + mu) * m1,
            w2 / denom - (BURDEN_GAMMA0 + mu) * m2,
            w3 / denom - (BURDEN_GAMMA0 + mu) * m3,
            beta * m1 - (BURDEN_GAMMA0 * beta + mu) * p1,
            beta * m2 - (BURDEN_GAMMA0 * beta + mu) * p2,
            beta * m3 - (BURDEN_GAMMA0 * beta + mu) * p3,
        ]

    def _rhs_burden_repressilator_jax():
        jnp, _smooth_pos = _make_smooth_pos()

        def rhs(t, y, params):
            m1, m2, m3, p1, p2, p3 = y[0], y[1], y[2], y[3], y[4], y[5]
            p1_p, p2_p, p3_p = _smooth_pos(p1), _smooth_pos(p2), _smooth_pos(p3)
            alpha, beta, n, beta0, c_r, kappa_b = params
            w1 = beta0 + alpha / (1.0 + jnp.power(p3_p, n))
            w2 = beta0 + alpha / (1.0 + jnp.power(p1_p, n))
            w3 = beta0 + alpha / (1.0 + jnp.power(p2_p, n))
            denom = 1.0 + c_r * (w1 + w2 + w3)
            mu = BURDEN_MU0 / (1.0 + kappa_b * (p1_p + p2_p + p3_p))
            dm1 = w1 / denom - (BURDEN_GAMMA0 + mu) * m1
            dm2 = w2 / denom - (BURDEN_GAMMA0 + mu) * m2
            dm3 = w3 / denom - (BURDEN_GAMMA0 + mu) * m3
            dp1 = beta * m1 - (BURDEN_GAMMA0 * beta + mu) * p1
            dp2 = beta * m2 - (BURDEN_GAMMA0 * beta + mu) * p2
            dp3 = beta * m3 - (BURDEN_GAMMA0 * beta + mu) * p3
            return jnp.stack([dm1, dm2, dm3, dp1, dp2, dp3])

        return rhs

    def _growth_burden_repressilator(state: Sequence[float], params: Sequence[float]) -> float:
        kappa_b = params[5]
        total_p = max(state[3], 0.0) + max(state[4], 0.0) + max(state[5], 0.0)
        return 1.0 / (1.0 + kappa_b * total_p)

    register_circuit(
        spec=CircuitSpec(
            circuit_id="burden_repressilator",
            family_name="Host-Resource Coupled",
            display_name="Burden-Coupled Repressilator",
            state_names=("m1", "m2", "m3", "p1", "p2", "p3"),
            observable_idx=3,
            params=(
                ParamSpec("alpha", 1.0, 200.0, "log", "Maximal transcriptional demand"),
                ParamSpec("beta", 0.1, 10.0, "log", "Translation coupling rate"),
                ParamSpec("n", 1.2, 5.0, "linear", "Repression Hill cooperativity"),
                ParamSpec("beta0", 1e-3, 1.0, "log", "Basal transcription demand"),
                ParamSpec("c_r", 1e-3, 0.5, "log", "Ribosome/resource competition load"),
                ParamSpec("kappa_b", 1e-3, 0.5, "log", "Protein growth-burden coupling"),
            ),
            t_max=400.0,
            n_eval=500,
            n_ics=2,
            ood_param="kappa_b",
            has_burden=True,
            is_step_response=False,
            equations_latex=(
                "w_i = beta_0 + alpha/(1+p_{i-1}^n),  mu = 1 / (1 + kappa_b*(p_1+p_2+p_3))",
                "dm_i/dt = w_i/(1+c_r*sum(w)) - (0.1+mu)*m_i,  dp_i/dt = beta*m_i - (0.1*beta + mu)*p_i",
            ),
            analytical_note="Symmetric ring (delta=1) coupled to shared transcription capacity (c_r) and growth dilution (mu). At zero load (c_r=0, kappa_b=0), mRNA decay is 1.1 and protein decay is 0.1*beta + 1.0 (reduces to Elowitz-Leibler rescaled at beta=1); high load erodes the Hopf window and triggers growth arrest (mu/mu_0 < 0.15).",
            default_plot_axes=("alpha", "kappa_b"),
        ),
        ic_fn=_ic_burden_repressilator,
        python_rhs_fn=_rhs_burden_repressilator_py,
        jax_rhs_factory=_rhs_burden_repressilator_jax,
        growth_ratio_fn=_growth_burden_repressilator,
    )


_register_builtin_circuits()


# --- Backwards-Compatible Dispatch Helpers (Delegated to Registry) ---

def growth_rate_ratio(circuit_id: str, state: Sequence[float], params: Sequence[float]) -> float:
    """Compute host relative growth rate mu(state)/mu_0 for burden-coupled circuits (1.0 otherwise)."""
    entry = get_circuit(circuit_id)
    if entry.growth_ratio_fn is None:
        return 1.0
    return entry.growth_ratio_fn(state, params)


def generate_initial_conditions(circuit_id: str, params: Sequence[float]) -> List[List[float]]:
    """Scale-aware multi-IC protocol via circuit registry."""
    return get_circuit(circuit_id).ic_fn(params)


def python_rhs(circuit_id: str, y: Sequence[float], params: Sequence[float]) -> List[float]:
    """Pure-Python ODE RHS f(y; params) via circuit registry."""
    return get_circuit(circuit_id).python_rhs_fn(y, params)


def make_jax_rhs(circuit_id: str) -> Callable[[float, Any, Any], Any]:
    """Construct JAX-traceable ODE RHS f(t, y, params) for Diffrax via circuit registry."""
    return get_circuit(circuit_id).jax_rhs_factory()
