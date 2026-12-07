"""Finite-difference nuclear gradient.

Computes dE/dR by central finite differences:

    dE/dR_{A,k} = [E(R + h*e_{A,k}) - E(R - h*e_{A,k})] / (2h)

Used as an independent reference for validating analytic ``jax.grad``
gradients. Reuses static integral topology plans across all 6*N_atoms
displacements for fast execution.

FP: Effectful — triggers 6*N_atoms full SCF calculations.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jax_qc.basis.build import build_basis_set
from jax_qc.core.types import CalcConfig, IntegralSet, Molecule, make_molecule
from jax_qc.integrals.interface import compute_integrals_from_coords
from jax_qc.integrals.jax_engine import build_pair_plan, build_quartet_plan
from jax_qc.scf.interface import run_scf


def _energy_at_coords(
    coords: np.ndarray,
    mol: Molecule,
    basis,
    pair_plan,
    qplan,
    config: CalcConfig,
) -> float:
    """Compute total SCF energy at displaced coordinates reusing static plans."""
    coords_j = jnp.asarray(coords, dtype=jnp.float64)
    displaced = make_molecule(
        elements=mol.elements,
        coords=coords_j,
        atomic_numbers=mol.atomic_numbers,
        charge=mol.charge,
        spin=mol.spin,
    )
    ints_raw = compute_integrals_from_coords(
        coords_j, basis, mol.atomic_numbers, pair_plan=pair_plan, qplan=qplan
    )
    ints = IntegralSet(
        S=ints_raw.S,
        T=ints_raw.T,
        V=ints_raw.V,
        H_core=ints_raw.H_core,
        ERI=ints_raw.ERI,
        E_nuc=float(ints_raw.E_nuc),
    )
    result = run_scf(displaced, ints, config)
    return float(result.energy)


def numerical_gradient(
    mol: Molecule,
    basis_name: str = "sto-3g",
    method: str = "rhf",
    step_size: float = 1e-4,
    scf_conv: float = 1e-10,
    spherical: bool = True,
) -> jnp.ndarray:
    """Compute the nuclear gradient by central finite differences."""
    config = CalcConfig(
        method=method,
        basis=basis_name,
        scf_conv=scf_conv,
        max_scf_iter=200,
    )
    basis = build_basis_set(mol, basis_name, spherical=spherical)
    pair_plan = build_pair_plan(basis)
    qplan = build_quartet_plan(basis, pair_plan=pair_plan)

    coords = np.asarray(mol.coords, dtype=np.float64)
    n_atoms = coords.shape[0]
    grad = np.zeros_like(coords)

    for a in range(n_atoms):
        for k in range(3):
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[a, k] += step_size
            coords_minus[a, k] -= step_size

            e_plus = _energy_at_coords(
                coords_plus, mol, basis, pair_plan, qplan, config
            )
            e_minus = _energy_at_coords(
                coords_minus, mol, basis, pair_plan, qplan, config
            )
            grad[a, k] = (e_plus - e_minus) / (2.0 * step_size)

    return jnp.asarray(grad)
