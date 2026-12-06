"""Two-electron repulsion integrals (mu nu | lambda sigma).

Pure-JAX batched implementation backed by :mod:`jax_qc.integrals.jax_engine`.
Exploits 8-fold shell symmetry, optional Schwarz screening, precomputed
O(N_prim^2) Hermite pair tables, and chunked ``lax.scan`` contractions.
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp

from jax_qc.core.types import BasisSet, Shell
from jax_qc.integrals.boys import boys_f0
from jax_qc.integrals.gaussian_product import distance_squared
from jax_qc.integrals.jax_engine import (
    PairPlan,
    QuartetPlan,
    build_pair_plan,
    build_quartet_plan,
    compute_eri_from_centers,
    compute_shell_pair_bounds_jax,
)
from jax_qc.integrals.obara_saika import contracted_eri_block


_PREFACTOR = 2.0 * jnp.pi ** 2.5  # 2 pi^(5/2)


def eri_primitive_ssss(alpha, A, beta, B, gamma, C, delta, D):
    """Analytic primitive (ss|ss). Convenience for tests."""
    p = alpha + beta
    q = gamma + delta
    mu_p = alpha * beta / p
    mu_q = gamma * delta / q
    AB2 = distance_squared(A, B)
    CD2 = distance_squared(C, D)
    P = (alpha[..., None] * A + beta[..., None] * B) / p[..., None]
    Q = (gamma[..., None] * C + delta[..., None] * D) / q[..., None]
    PQ2 = jnp.sum((P - Q) ** 2, axis=-1)
    rho = p * q / (p + q)
    return (
        _PREFACTOR
        / (p * q * jnp.sqrt(p + q))
        * jnp.exp(-mu_p * AB2 - mu_q * CD2)
        * boys_f0(rho * PQ2)
    )


def eri_shell_quartet_ssss(
    sa: Shell, sb: Shell, sc: Shell, sd: Shell
) -> jnp.ndarray:
    """Convenience wrapper for the s-only quartet."""
    block = contracted_eri_block(sa, sb, sc, sd)
    return jnp.asarray(block[0, 0, 0, 0])


def compute_eri_tensor(
    basis: BasisSet,
    pair_plan: Optional[PairPlan] = None,
    qplan: Optional[QuartetPlan] = None,
    schwarz_threshold: float = 1e-14,
) -> jnp.ndarray:
    """Build the 4-index ERI tensor ``(n_basis, n_basis, n_basis, n_basis)`` in pure JAX.

    Applies conservative Schwarz screening (default ``1e-14``) for molecules
    with more than 4 shells to skip negligible shell quartets.
    """
    if qplan is None:
        if pair_plan is None:
            pair_plan = build_pair_plan(basis)
        Q_bounds = None
        if schwarz_threshold > 0.0 and len(basis.shells) > 12:
            Q_bounds = compute_shell_pair_bounds_jax(
                basis, spherical=bool(basis.spherical)
            )
        qplan = build_quartet_plan(
            basis,
            pair_plan=pair_plan,
            Q_bounds=Q_bounds,
            schwarz_threshold=schwarz_threshold,
        )
    shell_centers = jnp.stack([sh.center for sh in basis.shells], axis=0)
    return compute_eri_from_centers(shell_centers, qplan)
