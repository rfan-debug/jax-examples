"""Top-level entry point for the Applicative integral layer.

``compute_integrals(molecule, basis, timer=None)`` builds every matrix
required by an SCF: S, T, V, H_core = T + V, ERI, and E_nuc, sharing a
single static topology plan across all five integral stages.

Also provides ``compute_integrals_from_coords(coords, basis, atomic_numbers)``
as a pure-JAX, end-to-end differentiable entry point for ``jax.grad`` and
``jax.vmap``.
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp

from jax_qc.core.types import BasisSet, IntegralSet, Molecule
from jax_qc.integrals.eri import compute_eri_tensor
from jax_qc.integrals.jax_engine import (
    PairPlan,
    QuartetPlan,
    build_pair_plan,
    build_quartet_plan,
    compute_eri_from_centers,
    compute_kinetic_from_centers,
    compute_nuclear_from_centers,
    compute_nuclear_repulsion_jax,
    compute_overlap_from_centers,
)
from jax_qc.integrals.kinetic import compute_kinetic_matrix
from jax_qc.integrals.nuclear import (
    compute_nuclear_matrix,
    nuclear_repulsion_energy,
)
from jax_qc.integrals.overlap import compute_overlap_matrix
from jax_qc.profiling.timer import StageTimer, optional_stage


def compute_integrals(
    mol: Molecule,
    basis: BasisSet,
    timer: Optional[StageTimer] = None,
    schwarz_threshold: float = 1e-14,
) -> IntegralSet:
    """Build a complete IntegralSet for the given molecule and basis.

    FP: The entire layer is Applicative — S, T, V, ERI, and E_nuc are
    independent and computed via JIT-compiled batched JAX kernels.

    Args:
        mol:               parsed Molecule (coordinates in Bohr).
        basis:             BasisSet produced by ``jax_qc.build_basis_set``.
        timer:             optional StageTimer; each sub-stage is recorded
                           under the 'integrals' parent.
        schwarz_threshold: Schwarz ERI screening threshold (default 1e-14).

    Returns:
        IntegralSet with S, T, V, H_core, ERI, and E_nuc.
    """
    pair_plan = build_pair_plan(basis)
    with optional_stage(timer, "integrals", "applicative"):
        with optional_stage(timer, "overlap", "applicative"):
            S = compute_overlap_matrix(basis, plan=pair_plan)
        with optional_stage(timer, "kinetic", "applicative"):
            T = compute_kinetic_matrix(basis, plan=pair_plan)
        with optional_stage(timer, "nuclear", "applicative"):
            V = compute_nuclear_matrix(basis, mol, plan=pair_plan)
        with optional_stage(timer, "h_core", "applicative"):
            H_core = T + V
        with optional_stage(timer, "eri", "applicative"):
            ERI = compute_eri_tensor(
                basis,
                pair_plan=pair_plan,
                schwarz_threshold=schwarz_threshold,
            )
        with optional_stage(timer, "nuclear_repulsion", "foldable"):
            E_nuc = nuclear_repulsion_energy(mol)
    return IntegralSet(
        S=jnp.asarray(S),
        T=jnp.asarray(T),
        V=jnp.asarray(V),
        H_core=jnp.asarray(H_core),
        ERI=jnp.asarray(ERI),
        E_nuc=float(E_nuc),
    )


def compute_integrals_from_coords(
    coords: jnp.ndarray,
    basis: BasisSet,
    atomic_numbers: jnp.ndarray,
    pair_plan: Optional[PairPlan] = None,
    qplan: Optional[QuartetPlan] = None,
) -> IntegralSet:
    """Pure-JAX differentiable integral builder as a function of nuclear ``coords``.

    Every field of the returned ``IntegralSet`` (including ``E_nuc``) is a
    traced JAX array suitable for ``jax.grad``, ``jax.jvp``, and ``jax.vmap``.
    """
    if pair_plan is None:
        pair_plan = build_pair_plan(basis)
    if qplan is None:
        qplan = build_quartet_plan(basis, pair_plan=pair_plan)
    coords = jnp.asarray(coords, dtype=jnp.float64)
    shell_centers = coords[pair_plan.shell_atom_indices]
    S = compute_overlap_from_centers(shell_centers, pair_plan)
    T = compute_kinetic_from_centers(shell_centers, pair_plan)
    V = compute_nuclear_from_centers(shell_centers, coords, atomic_numbers, pair_plan)
    H_core = T + V
    ERI = compute_eri_from_centers(shell_centers, qplan)
    E_nuc = compute_nuclear_repulsion_jax(coords, atomic_numbers)
    return IntegralSet(S=S, T=T, V=V, H_core=H_core, ERI=ERI, E_nuc=E_nuc)
