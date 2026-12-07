"""Nuclear attraction integrals and nuclear repulsion energy.

V_{mu nu} = - sum_C Z_C * <chi_mu | 1 / |r - R_C| | chi_nu>

Pure-JAX batched implementation backed by :mod:`jax_qc.integrals.jax_engine`.
Also provides ``nuclear_repulsion_energy`` (Foldable over atom pairs).
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp
import numpy as np

from jax_qc.core.types import BasisSet, Molecule, Shell
from jax_qc.integrals.boys import boys_f0
from jax_qc.integrals.gaussian_product import (
    distance_squared,
    gaussian_product_center,
)
from jax_qc.integrals.jax_engine import (
    PairPlan,
    build_pair_plan,
    compute_nuclear_from_centers,
    compute_nuclear_repulsion_jax,
)
from jax_qc.integrals.obara_saika import contracted_nuclear_block


def nuclear_primitive_ss(alpha, A, beta, B, C, Z):
    """Analytic primitive s|V|s helper (kept for legacy / tests)."""
    p = alpha + beta
    mu = alpha * beta / p
    AB2 = distance_squared(A, B)
    P = gaussian_product_center(alpha, A, beta, B)
    PC2 = distance_squared(P, C)
    return -(2.0 * jnp.pi / p) * Z * jnp.exp(-mu * AB2) * boys_f0(p * PC2)


def nuclear_shell_pair_ss(
    shell_a: Shell,
    shell_b: Shell,
    nuc_coords: jnp.ndarray,
    nuc_charges: jnp.ndarray,
) -> jnp.ndarray:
    block = contracted_nuclear_block(shell_a, shell_b, nuc_coords, nuc_charges)
    return jnp.asarray(block[0, 0])


def compute_nuclear_matrix(
    basis: BasisSet,
    mol: Molecule,
    plan: Optional[PairPlan] = None,
) -> jnp.ndarray:
    """Build the nuclear attraction matrix V (n_basis, n_basis) in batched JAX."""
    if plan is None:
        plan = build_pair_plan(basis)
    shell_centers = jnp.stack([sh.center for sh in basis.shells], axis=0)
    return compute_nuclear_from_centers(
        shell_centers, mol.coords, mol.atomic_numbers, plan
    )


def nuclear_repulsion_energy(mol: Molecule) -> float:
    """E_nuc = sum_{A<B} Z_A Z_B / R_AB.  FP: Foldable."""
    coords = np.asarray(mol.coords, dtype=np.float64)
    n = coords.shape[0]
    if n < 2:
        return 0.0
    diff = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    iu = np.triu_indices(n, k=1)
    if np.any(dist2[iu] == 0.0):
        idx = int(np.argmax(dist2[iu] == 0.0))
        i, j = int(iu[0][idx]), int(iu[1][idx])
        raise ValueError(
            f"Atoms {i} and {j} are coincident; cannot compute E_nuc."
        )
    return float(compute_nuclear_repulsion_jax(mol.coords, mol.atomic_numbers))
