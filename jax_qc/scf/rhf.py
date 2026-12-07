"""Restricted Hartree-Fock SCF driver.

FP classification:

* ``scf_step_rhf`` — pure State transition ``SCFState -> SCFState``.
  Evaluates the exact Fock matrix ``F(D_k)`` and exact variational electronic
  energy ``E(D_k)``, applies DIIS extrapolation (and optional damping), and
  diagonalizes to obtain ``D_{k+1}``.

* ``run_rhf`` — the Monadic outer loop threading ``SCFState`` through
  ``scf_step_rhf`` until both ``|dE|`` and the Pulay commutator residual
  satisfy ``config.scf_conv``. On convergence, performs a final diagonalization
  of the exact converged ``F(D)`` so ``(D, F, C, orbital_energies, E)`` are
  mutually self-consistent to machine precision.
"""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp

from jax_qc.core.types import (
    CalcConfig,
    IntegralSet,
    Molecule,
    SCFResult,
    SCFState,
)
from jax_qc.profiling.timer import StageTimer, optional_stage
from jax_qc.scf.damping import damp
from jax_qc.scf.density import density_rhf
from jax_qc.scf.diis import DIISHistory, diis_error, diis_extrapolate, diis_history_init
from jax_qc.scf.energy import electronic_energy_rhf
from jax_qc.scf.fock import build_fock_rhf
from jax_qc.scf.guess import core_guess
from jax_qc.scf.orthogonalize import symmetric_orthogonalization


@jax.jit
def _diagonalize_fock(
    F: jnp.ndarray, X: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Transform F -> F' = X^T F X, diagonalize, back-transform MOs."""
    F_prime = X.T @ F @ X
    evals, C_prime = jnp.linalg.eigh(F_prime)
    C = X @ C_prime
    return evals, C


def scf_step_rhf(
    state: SCFState,
    H_core: jnp.ndarray,
    ERI: jnp.ndarray,
    S: jnp.ndarray,
    X: jnp.ndarray,
    n_occ: int,
    diis_history: DIISHistory,
    damping: float,
    timer: Optional[StageTimer] = None,
) -> Tuple[SCFState, DIISHistory, jnp.ndarray]:
    """One RHF SCF iteration. Pure State -> State (ignoring the timer).

    Uses adaptive damping-before-DIIS: while the DIIS subspace is empty and
    the Pulay commutator error is still large (``max |e| >= 0.1``, common
    when starting 3d transition metals from a bare core Hamiltonian guess),
    Fock damping stabilizes the orbital occupations before activating DIIS.

    Returns:
        new_state:    SCFState with updated density, exact variational energy
                      of ``state.density`` (before update), and Fock matrix.
        diis_history: updated DIIS ring buffer.
        error:        exact Pulay commutator error ``X^T (F D S - S D F) X``.
    """
    with optional_stage(timer, "fock_build", "applicative"):
        F_exact = build_fock_rhf(H_core, state.density, ERI)
    with optional_stage(timer, "energy", "foldable"):
        E_elec = electronic_energy_rhf(state.density, H_core, F_exact)
    with optional_stage(timer, "diis", "applicative"):
        error = diis_error(F_exact, state.density, S, X)
        err_max = float(jnp.max(jnp.abs(error)))
        use_pre_diis_damp = (
            diis_history.size == 0
            and err_max >= 0.1
            and state.iteration < 15
        )
        if use_pre_diis_damp:
            F_ext = F_exact
        else:
            F_ext, diis_history, error = diis_extrapolate(
                diis_history, F_exact, state.density, S, X
            )
    with optional_stage(timer, "damp", "applicative"):
        eff_damp = max(damping, 0.5) if use_pre_diis_damp else damping
        if eff_damp > 0.0 and state.iteration > 0:
            F_diag = damp(F_ext, state.fock, eff_damp)
        else:
            F_diag = F_ext
    with optional_stage(timer, "diag", "applicative"):
        orb_e, C = _diagonalize_fock(F_diag, X)
    with optional_stage(timer, "density", "applicative"):
        D_new = density_rhf(C, n_occ)
    new_state = SCFState(
        density=D_new,
        fock=F_diag if use_pre_diis_damp else F_exact,
        coefficients=C,
        orbital_energies=orb_e,
        energy=float(E_elec),
        iteration=state.iteration + 1,
    )
    return new_state, diis_history, error


def run_rhf(
    mol: Molecule,
    ints: IntegralSet,
    config: CalcConfig,
    timer: Optional[StageTimer] = None,
) -> SCFResult:
    """Run RHF to self-consistency.

    Guarantees that the returned ``SCFResult`` has mutually consistent
    ``(density, fock, coefficients, orbital_energies, E_elec)`` evaluated from
    the true Fock operator ``F(D)`` (never an extrapolated DIIS combination).
    """
    if mol.spin != 0:
        raise ValueError(
            f"run_rhf requires a closed-shell molecule (spin=0); got spin={mol.spin}."
        )
    if mol.n_electrons % 2 != 0:
        raise ValueError(
            "run_rhf requires an even number of electrons; got "
            f"{mol.n_electrons}."
        )
    n_occ = mol.n_electrons // 2
    err_tol = max(config.scf_conv * 10.0, 1e-11)

    with optional_stage(timer, "scf", "monad"):
        with optional_stage(timer, "orthogonalize", "applicative"):
            X = symmetric_orthogonalization(ints.S)
        with optional_stage(timer, "initial_guess", "applicative"):
            D0 = core_guess(ints.H_core, X, n_occ)
            F0 = build_fock_rhf(ints.H_core, D0, ints.ERI)
            orb_e0, C0 = _diagonalize_fock(F0, X)
            E0 = float(electronic_energy_rhf(D0, ints.H_core, F0))
        state = SCFState(
            density=D0,
            fock=F0,
            coefficients=C0,
            orbital_energies=orb_e0,
            energy=E0,
            iteration=0,
        )
        diis_history = diis_history_init(ints.S.shape[0], config.diis_space)

        converged = False
        last_energy = float("inf")
        final_density = D0
        final_fock = F0
        final_energy = E0

        for _ in range(config.max_scf_iter):
            prev_density = state.density
            state, diis_history, error = scf_step_rhf(
                state,
                ints.H_core,
                ints.ERI,
                ints.S,
                X,
                n_occ,
                diis_history,
                damping=config.damping,
                timer=timer,
            )
            # state.energy and state.fock are the exact variational energy and
            # exact Fock matrix for prev_density; error is its commutator norm.
            dE = abs(state.energy - last_energy)
            err_max = float(jnp.max(jnp.abs(error)))
            last_energy = state.energy
            final_density = prev_density
            final_fock = state.fock
            final_energy = state.energy

            if (dE < config.scf_conv and err_max < err_tol) or (
                err_max < min(err_tol, 1e-12)
            ):
                converged = True
                break

        # Finalize: always compute the exact Fock matrix and eigenpairs for
        # final_density so (D, F, C, orbital_energies, E_elec) are mutually
        # consistent to machine precision.
        if not converged:
            final_density = state.density
        final_fock = build_fock_rhf(ints.H_core, final_density, ints.ERI)
        final_energy = float(
            electronic_energy_rhf(final_density, ints.H_core, final_fock)
        )
        if not converged:
            final_err = float(
                jnp.max(jnp.abs(diis_error(final_fock, final_density, ints.S, X)))
            )
            if abs(final_energy - last_energy) < config.scf_conv and final_err < err_tol:
                converged = True

        final_orb_e, final_C = _diagonalize_fock(final_fock, X)
        final_state = SCFState(
            density=final_density,
            fock=final_fock,
            coefficients=final_C,
            orbital_energies=final_orb_e,
            energy=final_energy,
            iteration=state.iteration,
        )

    total = final_energy + float(ints.E_nuc)
    return SCFResult(
        converged=converged,
        state=final_state,
        energy=total,
        E_elec=final_energy,
        E_nuc=float(ints.E_nuc),
        n_iterations=final_state.iteration,
        S=ints.S,
        H_core=ints.H_core,
        ERI=ints.ERI,
        method="rhf",
    )
