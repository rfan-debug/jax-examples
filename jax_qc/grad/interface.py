"""Top-level gradient dispatcher.

``compute_gradient(mol, result, basis_name)`` dispatches cleanly to either
RHF or UHF analytic gradients (via ``jax.grad``) or full finite-difference
numerical gradients, returning ``dE/dR`` as an ``(n_atoms, 3)`` array.

FP: Adjunction — the gradient is the right adjoint of the energy.
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp

from jax_qc.core.types import BasisSet, Molecule, SCFResult
from jax_qc.grad.numerical_grad import numerical_gradient
from jax_qc.grad.rhf_grad import rhf_gradient, uhf_gradient
from jax_qc.integrals.jax_engine import PairPlan, QuartetPlan


def _is_uhf_result(mol: Molecule, result: SCFResult) -> bool:
    return (
        getattr(result, "method", "rhf").lower() == "uhf"
        or result.density_alpha is not None
        or mol.spin != 0
    )


def compute_gradient(
    mol: Molecule,
    result: SCFResult,
    basis_name: str = "sto-3g",
    method: str = "analytic",
    step_size: float = 1e-4,
    *,
    basis: Optional[BasisSet] = None,
    pair_plan: Optional[PairPlan] = None,
    qplan: Optional[QuartetPlan] = None,
    spherical: bool = True,
) -> jnp.ndarray:
    """Compute the nuclear gradient dE/dR for RHF or UHF.

    Args:
        mol:        the Molecule at the reference geometry.
        result:     converged SCF result (RHF or UHF).
        basis_name: basis set name (must match the SCF calculation).
        method:     ``'analytic'`` (default, exact ``jax.grad`` VJP) or
                    ``'numerical'`` (full SCF central finite differences).
        step_size:  displacement in Bohr (used only for ``method='numerical'``).
        basis:      optional pre-built BasisSet.
        pair_plan:  optional pre-built static PairPlan.
        qplan:      optional pre-built static QuartetPlan.
        spherical:  basis representation when building from ``basis_name``.

    Returns:
        ``(n_atoms, 3)`` gradient in Hartree/Bohr.
    """
    is_uhf = _is_uhf_result(mol, result)
    if method == "analytic":
        if is_uhf:
            return uhf_gradient(
                mol,
                result,
                basis_name=basis_name,
                basis=basis,
                pair_plan=pair_plan,
                qplan=qplan,
                spherical=spherical,
            )
        return rhf_gradient(
            mol,
            result,
            basis_name=basis_name,
            basis=basis,
            pair_plan=pair_plan,
            qplan=qplan,
            spherical=spherical,
        )
    elif method == "numerical":
        config_method = "uhf" if is_uhf else "rhf"
        return numerical_gradient(
            mol,
            basis_name=basis_name,
            method=config_method,
            step_size=step_size,
            spherical=spherical if basis is None else bool(basis.spherical),
        )
    else:
        raise ValueError(
            f"Unknown gradient method '{method}'; expected 'analytic' or 'numerical'."
        )
