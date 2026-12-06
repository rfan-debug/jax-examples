"""Numerical Hessian via central finite differences of the exact analytic gradient.

The Hessian ``d^2E / (dR_i dR_j)`` is computed by central finite differences
of the exact ``jax.grad`` RHF/UHF nuclear gradient:

    H_{ij} = [g_i(R + h*e_j) - g_i(R - h*e_j)] / (2h)

Reuses the static basis and integral plans across all ``6 * N_atoms``
displacements and supports both RHF and UHF.

FP: Effectful — requires 6*N_atoms SCF + exact VJP gradient evaluations.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jax_qc.basis.build import build_basis_set
from jax_qc.core.types import CalcConfig, IntegralSet, Molecule, make_molecule
from jax_qc.grad.interface import compute_gradient
from jax_qc.integrals.interface import compute_integrals_from_coords
from jax_qc.integrals.jax_engine import build_pair_plan, build_quartet_plan
from jax_qc.scf.interface import run_scf


def numerical_hessian(
    mol: Molecule,
    basis_name: str = "sto-3g",
    method: str = "rhf",
    step_size: float = 1e-3,
    scf_conv: float = 1e-10,
    spherical: bool = True,
) -> jnp.ndarray:
    """Compute the Hessian by central finite differences of the analytic gradient."""
    coords = np.asarray(mol.coords, dtype=np.float64)
    n_atoms = coords.shape[0]
    n_dof = 3 * n_atoms
    config = CalcConfig(
        method=method, basis=basis_name, scf_conv=scf_conv, max_scf_iter=200
    )

    basis = build_basis_set(mol, basis_name, spherical=spherical)
    pair_plan = build_pair_plan(basis)
    qplan = build_quartet_plan(basis, pair_plan=pair_plan)

    def _grad_at(c_arr: np.ndarray) -> np.ndarray:
        c_j = jnp.asarray(c_arr, dtype=jnp.float64)
        m = make_molecule(
            elements=mol.elements,
            coords=c_j,
            atomic_numbers=mol.atomic_numbers,
            charge=mol.charge,
            spin=mol.spin,
        )
        ints_raw = compute_integrals_from_coords(
            c_j, basis, mol.atomic_numbers, pair_plan=pair_plan, qplan=qplan
        )
        ints = IntegralSet(
            S=ints_raw.S,
            T=ints_raw.T,
            V=ints_raw.V,
            H_core=ints_raw.H_core,
            ERI=ints_raw.ERI,
            E_nuc=float(ints_raw.E_nuc),
        )
        res = run_scf(m, ints, config)
        return np.asarray(
            compute_gradient(
                m,
                res,
                basis_name=basis_name,
                method="analytic",
                basis=basis,
                pair_plan=pair_plan,
                qplan=qplan,
            ),
            dtype=np.float64,
        ).flatten()

    hessian = np.zeros((n_dof, n_dof), dtype=np.float64)

    for j_atom in range(n_atoms):
        for j_cart in range(3):
            j = j_atom * 3 + j_cart
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[j_atom, j_cart] += step_size
            coords_minus[j_atom, j_cart] -= step_size

            grad_plus = _grad_at(coords_plus)
            grad_minus = _grad_at(coords_minus)
            hessian[:, j] = (grad_plus - grad_minus) / (2.0 * step_size)

    hessian = 0.5 * (hessian + hessian.T)
    return jnp.asarray(hessian)
