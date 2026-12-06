"""Schwarz screening for two-electron integrals.

By the Cauchy-Schwarz inequality

    | (mu nu | lambda sigma) |
        <= sqrt( (mu nu | mu nu) ) * sqrt( (lambda sigma | lambda sigma) ).

We compute the diagonal shell-pair bounds ``Q_{ij} = sqrt(max_{ab} (ij|ij))``
in batched JAX, then skip any shell quartet with ``Q_{ij} * Q_{kl} < threshold``.

FP: Applicative — all Q_{ij} are independent.
"""

from __future__ import annotations

import numpy as np

from jax_qc.core.types import BasisSet
from jax_qc.integrals.jax_engine import compute_shell_pair_bounds_jax


def compute_shell_pair_bounds(
    basis: BasisSet,
    spherical: bool = False,
) -> np.ndarray:
    """Return ``Q[i, j] = sqrt(max |(ij|ij)|)`` for every shell pair.

    Defaults to Cartesian blocks (``spherical=False``) so the bound holds
    directly for raw Cartesian shell blocks; pass ``spherical=True`` when
    screening spherical-harmonic ERI blocks.
    """
    return compute_shell_pair_bounds_jax(basis, spherical=spherical)


def estimate_eri_upper_bound(
    Q: np.ndarray, i: int, j: int, k: int, l: int
) -> float:
    """Schwarz upper bound on |(ij|kl)|."""
    return float(Q[i, j] * Q[k, l])
