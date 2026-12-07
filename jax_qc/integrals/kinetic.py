"""Kinetic energy integrals T_{mu nu} = <chi_mu | -1/2 nabla^2 | chi_nu>.

Pure-JAX batched implementation backed by :mod:`jax_qc.integrals.jax_engine`.
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp

from jax_qc.core.types import BasisSet, Shell
from jax_qc.integrals.gaussian_product import distance_squared
from jax_qc.integrals.jax_engine import (
    PairPlan,
    build_pair_plan,
    compute_kinetic_from_centers,
)
from jax_qc.integrals.obara_saika import contracted_kinetic_block
from jax_qc.integrals.overlap import overlap_primitive_ss


def kinetic_primitive_ss(alpha, A, beta, B):
    """Analytic primitive s|T|s integral (Step 2 helper, kept for tests)."""
    p = alpha + beta
    mu = alpha * beta / p
    AB2 = distance_squared(A, B)
    S = overlap_primitive_ss(alpha, A, beta, B)
    return mu * (3.0 - 2.0 * mu * AB2) * S


def kinetic_shell_pair_ss(shell_a: Shell, shell_b: Shell) -> jnp.ndarray:
    block = contracted_kinetic_block(shell_a, shell_b)
    return jnp.asarray(block[0, 0])


def compute_kinetic_matrix(
    basis: BasisSet,
    plan: Optional[PairPlan] = None,
) -> jnp.ndarray:
    """Build the kinetic energy matrix T (n_basis, n_basis) in batched JAX."""
    if plan is None:
        plan = build_pair_plan(basis)
    shell_centers = jnp.stack([sh.center for sh in basis.shells], axis=0)
    return compute_kinetic_from_centers(shell_centers, plan)
