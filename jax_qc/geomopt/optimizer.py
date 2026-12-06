"""BFGS geometry optimizer supporting both RHF and UHF.

Implements the Broyden-Fletcher-Goldfarb-Shanno (BFGS) quasi-Newton
method for minimizing the total energy with respect to nuclear
coordinates.

Key improvements:
* Builds the static basis and integral topology plans ONCE and reuses them
  across every step and line-search trial (zero repeated basis parsing or
  recompilation).
* Dispatches gradients through ``compute_gradient(..., method='analytic')``
  so both RHF and UHF optimizations use exact ``jax.grad`` gradients.
* Evaluates energy only (no wasted gradient pass) during Armijo line-search
  backtracking; computes the gradient once for the accepted step.
* Computes the BFGS step vector ``s = (new_coords - coords).ravel()``
  directly from the accepted coordinates (eliminating the off-by-2x step
  bug when line search hits its iteration cap).

FP: Monad over Monad — the outer optimization loop threads geometry through
inner Monadic SCF and exact VJP gradient evaluations.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from jax_qc.basis.build import build_basis_set
from jax_qc.core.types import CalcConfig, IntegralSet, Molecule, make_molecule
from jax_qc.grad.interface import compute_gradient
from jax_qc.integrals.interface import compute_integrals_from_coords
from jax_qc.integrals.jax_engine import build_pair_plan, build_quartet_plan
from jax_qc.scf.interface import run_scf


class OptResult(NamedTuple):
    """Result of a geometry optimization."""

    converged: bool
    molecule: Molecule
    energy: float
    gradient: jnp.ndarray
    n_steps: int
    trajectory: list


def _eval_scf(
    coords: np.ndarray,
    mol: Molecule,
    basis,
    pair_plan,
    qplan,
    config: CalcConfig,
):
    """Evaluate SCF energy & result at ``coords`` reusing static plans."""
    coords_j = jnp.asarray(coords, dtype=jnp.float64)
    new_mol = make_molecule(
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
    result = run_scf(new_mol, ints, config)
    return float(result.energy), result, new_mol


def _eval_gradient(
    mol_cur: Molecule,
    scf_result,
    basis_name: str,
    basis,
    pair_plan,
    qplan,
) -> np.ndarray:
    return np.asarray(
        compute_gradient(
            mol_cur,
            scf_result,
            basis_name=basis_name,
            method="analytic",
            basis=basis,
            pair_plan=pair_plan,
            qplan=qplan,
        ),
        dtype=np.float64,
    )


def optimize_bfgs(
    mol: Molecule,
    basis_name: str = "sto-3g",
    method: str = "rhf",
    max_steps: int = 50,
    grad_tol: float = 1e-4,
    step_tol: float = 1e-6,
    scf_conv: float = 1e-10,
    max_step_size: float = 0.3,
    verbose: int = 1,
    spherical: bool = True,
) -> OptResult:
    """Optimize molecular geometry using BFGS (supports both RHF and UHF)."""
    config = CalcConfig(
        method=method, basis=basis_name, scf_conv=scf_conv, max_scf_iter=200
    )
    # Build static basis & topology plans ONCE for the entire optimization.
    basis = build_basis_set(mol, basis_name, spherical=spherical)
    pair_plan = build_pair_plan(basis)
    qplan = build_quartet_plan(basis, pair_plan=pair_plan)

    coords = np.asarray(mol.coords, dtype=np.float64)
    n_atoms = coords.shape[0]
    n_dof = 3 * n_atoms

    # Initial energy and gradient
    energy, scf_res, current_mol = _eval_scf(
        coords, mol, basis, pair_plan, qplan, config
    )
    grad = _eval_gradient(current_mol, scf_res, basis_name, basis, pair_plan, qplan)
    grad_flat = grad.flatten()

    H_inv = np.eye(n_dof, dtype=np.float64)
    trajectory = [(coords.copy(), energy)]
    converged = False

    if verbose >= 1:
        print(
            f"  Step   0: E = {energy:16.10f}  |g|_max = {np.max(np.abs(grad_flat)):.2e}"
        )

    for step in range(1, max_steps + 1):
        g_max = float(np.max(np.abs(grad_flat)))
        if g_max < grad_tol:
            converged = True
            if verbose >= 1:
                print(f"  Converged: max |grad| = {g_max:.2e} < {grad_tol:.2e}")
            break

        # BFGS search direction: p = -H_inv @ g (reset to steepest descent if not descent)
        direction = -H_inv @ grad_flat
        if float(np.dot(grad_flat, direction)) >= 0.0:
            H_inv = np.eye(n_dof, dtype=np.float64)
            direction = -grad_flat

        step_norm = float(np.linalg.norm(direction))
        if step_norm > max_step_size:
            direction = direction * (max_step_size / step_norm)

        # Backtracking Armijo line search (energy-only during trials!)
        alpha = 1.0
        c1 = 1e-4
        energy_old = energy
        grad_old = grad_flat.copy()
        slope = float(np.dot(grad_old, direction))

        new_coords = coords
        energy_new = energy_old
        scf_res_new = scf_res
        new_mol = current_mol

        for _ in range(10):
            trial_coords = coords + alpha * direction.reshape(n_atoms, 3)
            trial_energy, trial_res, trial_mol = _eval_scf(
                trial_coords, mol, basis, pair_plan, qplan, config
            )
            new_coords = trial_coords
            energy_new = trial_energy
            scf_res_new = trial_res
            new_mol = trial_mol
            if energy_new <= energy_old + c1 * alpha * slope:
                break
            alpha *= 0.5

        # Actual accepted step vector (exact even if line search hit max trials)
        s = (new_coords - coords).reshape(-1)
        coords = new_coords
        energy = energy_new
        scf_res = scf_res_new
        current_mol = new_mol

        # Evaluate exact analytic gradient ONCE for the accepted step
        grad_new = _eval_gradient(
            current_mol, scf_res, basis_name, basis, pair_plan, qplan
        )
        grad_flat_new = grad_new.flatten()
        y = grad_flat_new - grad_old

        trajectory.append((coords.copy(), energy))
        g_max_new = float(np.max(np.abs(grad_flat_new)))
        s_max = float(np.max(np.abs(s)))

        if verbose >= 1:
            print(
                f"  Step {step:3d}: E = {energy:16.10f}"
                f"  |g|_max = {g_max_new:.2e}"
                f"  |s|_max = {s_max:.2e}"
            )

        grad_flat = grad_flat_new

        if g_max_new < grad_tol or (s_max < step_tol and g_max_new < grad_tol * 10):
            converged = True
            if verbose >= 1:
                print(
                    f"  Converged: max |grad| = {g_max_new:.2e}, max |step| = {s_max:.2e}"
                )
            break

        # BFGS inverse Hessian update
        sy = float(np.dot(s, y))
        if sy > 1e-10:
            rho = 1.0 / sy
            I = np.eye(n_dof, dtype=np.float64)
            V = I - rho * np.outer(s, y)
            H_inv = V @ H_inv @ V.T + rho * np.outer(s, s)

    return OptResult(
        converged=converged,
        molecule=current_mol,
        energy=energy,
        gradient=jnp.asarray(grad_flat.reshape(n_atoms, 3)),
        n_steps=len(trajectory) - 1,
        trajectory=trajectory,
    )
