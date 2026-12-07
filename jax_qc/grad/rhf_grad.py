"""RHF and UHF analytic nuclear gradients via ``jax.grad``.

Computes exact analytic nuclear gradients ``dE/dR`` in a single reverse-mode
AD pass (``jax.grad``) of the Hellmann-Feynman + Pulay energy Lagrangian at
fixed converged density matrices:

* **RHF**:
      L(R) = E_nuc(R)
           + Tr[ D * H_core(R) ]
           + 1/2 Tr[ D * (J(D; R) - 1/2 K(D; R)) ]
           - Tr[ W * S(R) ]
      W_{mu nu} = 2 * sum_{i=0}^{n_occ-1} eps_i C_{mu i} C_{nu i}

* **UHF**:
      L(R) = E_nuc(R)
           + Tr[ D_tot * H_core(R) ]
           + 1/2 Tr[ D_tot * J(D_tot; R) - D_a * K(D_a; R) - D_b * K(D_b; R) ]
           - Tr[ (W_a + W_b) * S(R) ]
      W_{sigma, mu nu} = sum_{i=0}^{n_sigma-1} eps_{sigma, i} C_{sigma, mu i} C_{sigma, nu i}

The two-electron contribution is contracted directly against the effective
density inside chunked ``lax.scan`` kernels without materializing the dense
``(N, N, N, N)`` ERI tensor, giving exact machine-precision analytic
gradients with bounded memory in a single backward pass.

FP: Adjunction — the nuclear gradient is the exact VJP of the Lagrangian.
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp

from jax_qc.basis.build import build_basis_set
from jax_qc.core.types import BasisSet, Molecule, SCFResult
from jax_qc.integrals.jax_engine import (
    PairPlan,
    QuartetPlan,
    build_pair_plan,
    build_quartet_plan,
    compute_kinetic_from_centers,
    compute_nuclear_from_centers,
    compute_nuclear_repulsion_jax,
    compute_overlap_from_centers,
    compute_two_electron_energy_from_centers,
)


@jax.jit
def _energy_weighted_density_kernel(
    C_occ: jnp.ndarray, eps_occ: jnp.ndarray, factor: float
) -> jnp.ndarray:
    return factor * ((C_occ * eps_occ[None, :]) @ C_occ.T)


def energy_weighted_density(
    C: jnp.ndarray, orbital_energies: jnp.ndarray, n_occ: int
) -> jnp.ndarray:
    """Energy-weighted density matrix W for RHF.

    ``W_{mu nu} = 2 * sum_{i=0}^{n_occ-1} eps_i * C_{mu i} * C_{nu i}``.

    FP: Applicative — pure function of C and orbital energies.
    """
    C_occ = C[:, :n_occ]
    eps_occ = orbital_energies[:n_occ]
    return _energy_weighted_density_kernel(C_occ, eps_occ, 2.0)


def energy_weighted_density_uhf(
    C_alpha: jnp.ndarray,
    orbital_energies_alpha: jnp.ndarray,
    n_alpha: int,
    C_beta: jnp.ndarray,
    orbital_energies_beta: jnp.ndarray,
    n_beta: int,
) -> jnp.ndarray:
    """Total energy-weighted density matrix ``W_tot = W_alpha + W_beta`` for UHF.

    Handles ``n_alpha == 0`` or ``n_beta == 0`` cleanly.
    """
    W_a = _energy_weighted_density_kernel(
        C_alpha[:, :n_alpha], orbital_energies_alpha[:n_alpha], 1.0
    )
    W_b = _energy_weighted_density_kernel(
        C_beta[:, :n_beta], orbital_energies_beta[:n_beta], 1.0
    )
    return W_a + W_b


def _hf_lagrangian(
    coords: jnp.ndarray,
    atomic_numbers: jnp.ndarray,
    D_tot: jnp.ndarray,
    W_tot: jnp.ndarray,
    pair_plan: PairPlan,
    qplan: QuartetPlan,
    D_alpha: Optional[jnp.ndarray] = None,
    D_beta: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Pure-JAX Hellmann-Feynman + Pulay energy Lagrangian at fixed densities."""
    shell_centers = coords[pair_plan.shell_atom_indices]
    S = compute_overlap_from_centers(shell_centers, pair_plan)
    T = compute_kinetic_from_centers(shell_centers, pair_plan)
    V = compute_nuclear_from_centers(shell_centers, coords, atomic_numbers, pair_plan)
    E_1e = jnp.sum(D_tot * (T + V))
    E_2e = compute_two_electron_energy_from_centers(
        shell_centers, D_tot, qplan, D_alpha=D_alpha, D_beta=D_beta
    )
    E_pulay = -jnp.sum(W_tot * S)
    E_nuc = compute_nuclear_repulsion_jax(coords, atomic_numbers)
    return E_nuc + E_1e + E_2e + E_pulay


def _resolve_plans(
    mol: Molecule,
    basis_name: str,
    basis: Optional[BasisSet],
    pair_plan: Optional[PairPlan],
    qplan: Optional[QuartetPlan],
    spherical: bool,
) -> tuple[PairPlan, QuartetPlan]:
    if pair_plan is None:
        if basis is None:
            basis = build_basis_set(mol, basis_name, spherical=spherical)
        pair_plan = build_pair_plan(basis)
    if qplan is None:
        if basis is None:
            basis = build_basis_set(mol, basis_name, spherical=pair_plan.spherical)
        qplan = build_quartet_plan(basis, pair_plan=pair_plan)
    return pair_plan, qplan


def rhf_gradient(
    mol: Molecule,
    result: SCFResult,
    basis_name: str = "sto-3g",
    step_size: Optional[float] = None,
    *,
    basis: Optional[BasisSet] = None,
    pair_plan: Optional[PairPlan] = None,
    qplan: Optional[QuartetPlan] = None,
    spherical: bool = True,
) -> jnp.ndarray:
    """Compute the exact RHF analytic nuclear gradient via ``jax.grad``.

    FP: Adjunction — single-pass VJP of the Hellmann-Feynman + Pulay
    Lagrangian with respect to nuclear coordinates.

    Args:
        mol:        the Molecule at the reference geometry.
        result:     converged RHF SCFResult at the reference geometry.
        basis_name: basis set name (used if ``basis`` / ``pair_plan`` not given).
        step_size:  deprecated/unused (retained for backward compatibility;
                    gradients are now computed analytically via ``jax.grad``).
        basis:      optional pre-built BasisSet (preserves ``spherical`` flag).
        pair_plan:  optional pre-built static PairPlan (for fast reuse in geomopt).
        qplan:      optional pre-built static QuartetPlan (for fast reuse).
        spherical:  basis representation when building from ``basis_name``.

    Returns:
        ``(n_atoms, 3)`` analytic gradient ``dE/dR`` in Hartree/Bohr.
    """
    del step_size
    if (
        getattr(result, "method", "rhf").lower() == "uhf"
        or result.density_alpha is not None
        or mol.spin != 0
    ):
        raise ValueError(
            "rhf_gradient received a UHF / open-shell system; use uhf_gradient "
            "or compute_gradient instead."
        )

    pair_plan, qplan = _resolve_plans(
        mol, basis_name, basis, pair_plan, qplan, spherical
    )
    D = jnp.asarray(result.state.density, dtype=jnp.float64)
    n_occ = mol.n_electrons // 2
    W = energy_weighted_density(
        result.state.coefficients,
        result.state.orbital_energies,
        n_occ,
    )
    coords = jnp.asarray(mol.coords, dtype=jnp.float64)
    Z = jnp.asarray(mol.atomic_numbers, dtype=jnp.float64)

    grad_fn = jax.grad(
        lambda r: _hf_lagrangian(r, Z, D, W, pair_plan, qplan)
    )
    return grad_fn(coords)


def uhf_gradient(
    mol: Molecule,
    result: SCFResult,
    basis_name: str = "sto-3g",
    *,
    basis: Optional[BasisSet] = None,
    pair_plan: Optional[PairPlan] = None,
    qplan: Optional[QuartetPlan] = None,
    spherical: bool = True,
) -> jnp.ndarray:
    """Compute the exact UHF analytic nuclear gradient via ``jax.grad``.

    Requires a UHF ``SCFResult`` carrying ``density_alpha/beta``,
    ``coefficients_alpha/beta``, and ``orbital_energies_alpha/beta`` (as
    produced by :func:`jax_qc.run_uhf`).

    Returns:
        ``(n_atoms, 3)`` analytic gradient ``dE/dR`` in Hartree/Bohr.
    """
    if (
        result.density_alpha is None
        or result.density_beta is None
        or result.coefficients_alpha is None
        or result.coefficients_beta is None
        or result.orbital_energies_alpha is None
        or result.orbital_energies_beta is None
    ):
        raise ValueError(
            "uhf_gradient requires a UHF SCFResult with populated alpha and "
            "beta spin channels (density, coefficients, orbital_energies)."
        )

    pair_plan, qplan = _resolve_plans(
        mol, basis_name, basis, pair_plan, qplan, spherical
    )
    D_a = jnp.asarray(result.density_alpha, dtype=jnp.float64)
    D_b = jnp.asarray(result.density_beta, dtype=jnp.float64)
    D_tot = D_a + D_b
    W_tot = energy_weighted_density_uhf(
        result.coefficients_alpha,
        result.orbital_energies_alpha,
        mol.n_alpha,
        result.coefficients_beta,
        result.orbital_energies_beta,
        mol.n_beta,
    )
    coords = jnp.asarray(mol.coords, dtype=jnp.float64)
    Z = jnp.asarray(mol.atomic_numbers, dtype=jnp.float64)

    grad_fn = jax.grad(
        lambda r: _hf_lagrangian(
            r, Z, D_tot, W_tot, pair_plan, qplan, D_alpha=D_a, D_beta=D_b
        )
    )
    return grad_fn(coords)
