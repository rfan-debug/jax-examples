"""Exact analytical molecular dipole moment calculation.

The molecular dipole moment has nuclear and electronic contributions:

    mu_nuc  = sum_A Z_A * R_A           (nuclear charges x positions)
    mu_elec = -Tr(D * M_k),  k=x,y,z    (density-weighted dipole integrals)
    mu      = mu_nuc + mu_elec

where ``M_{k, mu nu} = <chi_mu | r_k | chi_nu>`` is computed analytically for
arbitrary angular momentum (both Cartesian and spherical harmonic bases) using
the pure-JAX McMurchie-Davidson identity:

    <x_A^i | x | x_B^j> = sqrt(pi / p) * (E_{ij}^1 + P_x * E_{ij}^0).

FP: Foldable — a reduction of D and integral data into a 3-vector.
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp

from jax_qc.core.types import BasisSet, Molecule, SCFResult
from jax_qc.integrals.jax_engine import (
    PairPlan,
    build_pair_plan,
    compute_dipole_from_centers,
)


# Conversion: 1 a.u. (e * a0) = 2.541746473 Debye (CODATA 2018)
AU_TO_DEBYE: float = 2.541746473


def compute_dipole_integrals(
    basis: BasisSet,
    plan: Optional[PairPlan] = None,
) -> jnp.ndarray:
    """Compute exact AO dipole integral matrices ``(3, n_basis, n_basis)`` in pure JAX.

    Returns:
        ``M`` of shape ``(3, n_basis, n_basis)`` with ``M[k, mu, nu] = <mu | r_k | nu>``.
    """
    if plan is None:
        plan = build_pair_plan(basis)
    shell_centers = jnp.stack([sh.center for sh in basis.shells], axis=0)
    return compute_dipole_from_centers(shell_centers, plan)


def _dipole_integrals(basis: BasisSet, S: Optional[jnp.ndarray] = None) -> jnp.ndarray:
    """Backward-compatible alias for :func:`compute_dipole_integrals`."""
    del S  # Exact analytical dipole integrals do not approximate via S.
    return compute_dipole_integrals(basis)


def nuclear_dipole(mol: Molecule) -> jnp.ndarray:
    """Nuclear contribution to the dipole moment.

    FP: Pure — function of nuclear charges and positions.

    Returns:
        (3,) dipole vector in atomic units (e * Bohr).
    """
    Z = jnp.asarray(mol.atomic_numbers, dtype=jnp.float64)
    R = jnp.asarray(mol.coords, dtype=jnp.float64)
    return jnp.einsum("a,ax->x", Z, R)


def electronic_dipole(D: jnp.ndarray, dipole_ints: jnp.ndarray) -> jnp.ndarray:
    """Electronic contribution to the dipole moment.

    FP: Foldable — -Tr(D * M_k) for each Cartesian component.

    Args:
        D:           (n, n) total density matrix.
        dipole_ints: (3, n, n) exact dipole integral matrices.

    Returns:
        (3,) electronic dipole vector in atomic units.
    """
    return -jnp.einsum("mn,kmn->k", D, dipole_ints)


def dipole_moment(result: SCFResult, mol: Molecule, basis: BasisSet) -> jnp.ndarray:
    """Total molecular dipole moment in atomic units (e * Bohr).

    FP: Foldable — combines nuclear and electronic contributions.

    Convention: points from negative to positive charge (same as PySCF).
    """
    mu_nuc = nuclear_dipole(mol)
    dip_ints = compute_dipole_integrals(basis)
    mu_elec = electronic_dipole(result.state.density, dip_ints)
    return mu_nuc + mu_elec


def dipole_moment_debye(result: SCFResult, mol: Molecule, basis: BasisSet) -> float:
    """Dipole moment magnitude in Debye.

    FP: Foldable.
    """
    mu = dipole_moment(result, mol, basis)
    return float(jnp.linalg.norm(mu)) * AU_TO_DEBYE
