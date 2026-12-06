"""Overlap integrals S_{mu nu} = <chi_mu | chi_nu>.

Pure-JAX batched implementation backed by :mod:`jax_qc.integrals.jax_engine`.
Supports arbitrary angular momentum, spherical or Cartesian basis layouts,
``jax.jit``, and ``jax.grad``.

FP: Applicative — every (i, j) shell-pair block is independent.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import jax.numpy as jnp
import numpy as np

from jax_qc.core.types import BasisSet, Shell
from jax_qc.integrals.gaussian_product import distance_squared
from jax_qc.integrals.jax_engine import (
    PairPlan,
    build_pair_plan,
    compute_overlap_from_centers,
)
from jax_qc.integrals.mcmurchie_davidson import n_cartesian
from jax_qc.integrals.obara_saika import contracted_overlap_block
from jax_qc.integrals.spherical import cart_to_spherical


def overlap_primitive_ss(alpha, A, beta, B):
    """Primitive s|s overlap (analytic). Convenience for tests / Step 2 callers."""
    p = alpha + beta
    mu = alpha * beta / p
    AB2 = distance_squared(A, B)
    return (jnp.pi / p) ** 1.5 * jnp.exp(-mu * AB2)


def overlap_shell_pair_ss(shell_a: Shell, shell_b: Shell) -> jnp.ndarray:
    """Contracted s|s shell-pair overlap. Convenience for legacy callers."""
    block = contracted_overlap_block(shell_a, shell_b)
    return jnp.asarray(block[0, 0])


def _assert_all_s(shells: Sequence[Shell]) -> None:
    """Legacy guard kept for the few s-only call sites that still use it."""
    for i, sh in enumerate(shells):
        if int(sh.angular_momentum) != 0:
            raise NotImplementedError(
                f"Caller restricted to s-type shells; shell {i} has "
                f"l={int(sh.angular_momentum)}."
            )


def _shell_block_spherical(block_cart: np.ndarray, sa: Shell, sb: Shell) -> np.ndarray:
    Ca = cart_to_spherical(int(sa.angular_momentum))
    Cb = cart_to_spherical(int(sb.angular_momentum))
    return Ca @ block_cart @ Cb.T


def shell_offsets(shells: Sequence[Shell], spherical: bool) -> List[int]:
    """Cumulative basis-function offsets per shell, for the chosen layout."""
    offsets = [0]
    for sh in shells:
        l = int(sh.angular_momentum)
        offsets.append(offsets[-1] + ((2 * l + 1) if spherical else n_cartesian(l)))
    return offsets


def compute_overlap_matrix(
    basis: BasisSet,
    plan: Optional[PairPlan] = None,
) -> jnp.ndarray:
    """Build the overlap matrix S (n_basis, n_basis) in batched JAX."""
    if plan is None:
        plan = build_pair_plan(basis)
    shell_centers = jnp.stack([sh.center for sh in basis.shells], axis=0)
    return compute_overlap_from_centers(shell_centers, plan)
