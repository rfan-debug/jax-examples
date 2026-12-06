"""Mulliken population analysis.

Mulliken gross atomic populations partition the total electron count
among atoms using the overlap-weighted density:

    P_{mu} = (D S)_{mu mu}               per-basis-function population
    q_A    = Z_A - sum_{mu in A} P_{mu}   Mulliken charge on atom A

For UHF calculations, atomic spin populations are also available:

    s_A = sum_{mu in A} ((D_alpha - D_beta) S)_{mu mu}.

FP: Foldable — pure JAX scatter-reductions of D and S into per-atom scalars.
"""

from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp

from jax_qc.core.types import BasisSet, Molecule, SCFResult


def mulliken_populations(
    D: jnp.ndarray, S: jnp.ndarray, basis_to_atom: jnp.ndarray, n_atoms: int
) -> jnp.ndarray:
    """Compute gross Mulliken populations per atom (vectorized, jit-compatible).

    FP: Foldable — pure function of D, S, and the mapping arrays.
    """
    # diag(D @ S) = sum_nu D_{mu, nu} S_{nu, mu} = sum_nu D_{mu, nu} S_{mu, nu}
    PS = jnp.einsum("mn,nm->m", D, S)
    return jnp.zeros((n_atoms,), dtype=jnp.float64).at[basis_to_atom].add(PS)


def mulliken_charges(result: SCFResult, mol: Molecule, basis: BasisSet) -> jnp.ndarray:
    """Compute Mulliken partial atomic charges (nuclear charge - population).

    FP: Foldable — pure function of SCF result and molecule data.
    """
    D = result.state.density
    S = result.S
    n_atoms = len(mol.elements)
    pops = mulliken_populations(D, S, basis.basis_to_atom, n_atoms)
    Z = jnp.asarray(mol.atomic_numbers, dtype=jnp.float64)
    return Z - pops


def mulliken_spin_populations(
    result: SCFResult, mol: Molecule, basis: BasisSet
) -> jnp.ndarray:
    """Compute per-atom Mulliken spin populations ``n_alpha(A) - n_beta(A)``.

    For RHF results, returns zeros of shape ``(n_atoms,)``.
    """
    n_atoms = len(mol.elements)
    if result.density_alpha is None or result.density_beta is None:
        return jnp.zeros((n_atoms,), dtype=jnp.float64)
    D_spin = result.density_alpha - result.density_beta
    return mulliken_populations(D_spin, result.S, basis.basis_to_atom, n_atoms)


def mulliken_analysis(
    result: SCFResult, mol: Molecule, basis: BasisSet
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Full Mulliken analysis: returns ``(populations, charges)``.

    FP: Foldable.
    """
    D = result.state.density
    S = result.S
    n_atoms = len(mol.elements)
    pops = mulliken_populations(D, S, basis.basis_to_atom, n_atoms)
    Z = jnp.asarray(mol.atomic_numbers, dtype=jnp.float64)
    charges = Z - pops
    return pops, charges
