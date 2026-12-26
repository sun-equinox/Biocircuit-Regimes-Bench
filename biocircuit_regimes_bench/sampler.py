"""Deterministic quasi-Monte Carlo (Sobol / Halton) log-parameter space sampler.

Uses SciPy's scrambled Sobol sequence when available (production Colab A100 runs)
and falls back to a deterministic prime-base Halton sequence in pure Python
for zero-dependency local Step 1 verification.
"""

from __future__ import annotations

import math
from typing import List, Sequence

from .circuits import CIRCUIT_SPECS, ParamSpec

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _van_der_corput(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    n = index
    while n > 0:
        f /= base
        r += f * (n % base)
        n //= base
    return r


def _scale_unit_vector(u: Sequence[float], specs: Sequence[ParamSpec]) -> List[float]:
    out: List[float] = []
    for val, spec in zip(u, specs):
        clipped = min(max(float(val), 0.0), 1.0)
        if spec.scale == "log":
            lo = math.log10(spec.low)
            hi = math.log10(spec.high)
            out.append(10.0 ** (lo + clipped * (hi - lo)))
        elif spec.scale == "linear":
            out.append(spec.low + clipped * (spec.high - spec.low))
        else:
            raise ValueError(f"Unknown parameter scale: {spec.scale}")
    return out


def sample_parameters(
    circuit_id: str,
    n_samples: int,
    seed: int = 42,
    offset: int = 0,
    prefer_scipy: bool = True,
) -> List[List[float]]:
    """Sample `n_samples` parameter vectors in log/linear biological space.

    Supports deterministic `offset` so large Colab runs can be sharded and resumed
    across Google Drive checkpoints without duplicate or shifted points.
    """
    spec = CIRCUIT_SPECS[circuit_id]
    dim = len(spec.params)

    if prefer_scipy:
        try:
            import numpy as np
            from scipy.stats import qmc

            # Deterministic circuit-specific seed derivation
            circuit_seed = (seed * 1000003 + sum(ord(c) for c in circuit_id) * 97) % (2**31 - 1)
            engine = qmc.Sobol(d=dim, scramble=True, seed=circuit_seed)
            if offset > 0:
                engine.fast_forward(offset)
            unit = engine.random(n_samples)
            out = np.empty_like(unit, dtype=np.float64)
            for j, p in enumerate(spec.params):
                if p.scale == "log":
                    lo, hi = math.log10(p.low), math.log10(p.high)
                    out[:, j] = np.power(10.0, lo + unit[:, j] * (hi - lo))
                else:
                    out[:, j] = p.low + unit[:, j] * (p.high - p.low)
            return out.tolist()
        except ImportError:
            pass

    # Zero-dependency deterministic Halton fallback with circuit-dependent prime shift
    base_shift = 17 + (seed % 997) + sum(ord(c) for c in circuit_id)
    samples: List[List[float]] = []
    for i in range(n_samples):
        idx = base_shift + offset + i + 1
        u = [_van_der_corput(idx, _PRIMES[d]) for d in range(dim)]
        samples.append(_scale_unit_vector(u, spec.params))
    return samples
