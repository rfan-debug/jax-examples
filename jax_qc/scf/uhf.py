"""Unrestricted Hartree-Fock SCF driver.

FP classification:

* ``scf_step_uhf`` — pure State transition ``UHFState -> UHFState``.
  Evaluates the exact spin-channel Fock matrices ``(F_a, F_b)`` and exact
  variational electronic energy for ``(D_a, D_b)``, applies combined DIIS
  extrapolation (and optional damping), and diagonalizes each spin channel.

* ``run_uhf`` — the Monadic outer loop threading ``UHFState`` until both
  ``|dE|`` and the alpha/beta Pulay commutator residuals converge. Populates
  all per-spin fields on the returned ``SCFResult`` while keeping ``state``
  backward-compatible (total density + alpha orbitals).
"""

from __future__ import annotations

from typing import Optional, Tuple

import chex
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
from jax_qc.scf.density import density_uhf
from jax_qc.scf.diis import (
    DIISHistory,
    diis_error,
    diis_extrapolate_uhf,
    diis_history_init_uhf,
)
from jax_qc.scf.energy import electronic_energy_uhf
from jax_qc.scf.fock import build_fock_uhf
from jax_qc.scf.guess import core_guess_uhf
from jax_qc.scf.orthogonalize import symmetric_orthogonalization


@chex.dataclass(frozen=True)
class UHFState:
    """Immutable UHF SCF iteration state (State Monad 's')."""

    density_alpha: jnp.ndarray
    density_beta: jnp.ndarray
    fock_alpha: jnp.ndarray
    fock_beta: jnp.ndarray
    coefficients_alpha: jnp.ndarray
    coefficients_beta: jnp.ndarray
    orbital_energies_alpha: jnp.ndarray
    orbital_energies_beta: jnp.ndarray
    energy: float
    iteration: int


@jax.jit
def _diagonalize_fock(
    F: jnp.ndarray, X: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Transform F -> F' = X^T F X, diagonalize, back-transform MOs."""
    F_prime = X.T @ F @ X
    evals, C_prime = jnp.linalg.eigh(F_prime)
    C = X @ C_prime
    return evals, C


def scf_step_uhf(
    state: UHFState,
    H_core: jnp.ndarray,
    ERI: jnp.ndarray,
    S: jnp.ndarray,
    X: jnp.ndarray,
    n_alpha: int,
    n_beta: int,
    diis_history: DIISHistory,
    damping: float,
    timer: Optional[StageTimer] = None,
) -> Tuple[UHFState, DIISHistory, jnp.ndarray]:
    """One UHF SCF iteration. Pure State -> State (ignoring the timer)."""
    with optional_stage(timer, "fock_build", "applicative"):
        F_a_exact, F_b_exact = build_fock_uhf(
            H_core, state.density_alpha, state.density_beta, ERI
        )

    with optional_stage(timer, "energy", "foldable"):
        E_elec = electronic_energy_uhf(
            state.density_alpha, state.density_beta, H_core, F_a_exact, F_b_exact
        )

    with optional_stage(timer, "diis", "applicative"):
        error_a = diis_error(F_a_exact, state.density_alpha, S, X)
        error_b = diis_error(F_b_exact, state.density_beta, S, X)
        err_max = float(
            jnp.maximum(jnp.max(jnp.abs(error_a)), jnp.max(jnp.abs(error_b)))
        )
        use_pre_diis_damp = (
            diis_history.size == 0
            and err_max >= 0.1
            and state.iteration < 15
        )
        if use_pre_diis_damp:
            F_a_ext, F_b_ext = F_a_exact, F_b_exact
        else:
            F_a_ext, F_b_ext, diis_history, error_a, error_b = diis_extrapolate_uhf(
                diis_history,
                F_a_exact,
                F_b_exact,
                state.density_alpha,
                state.density_beta,
                S,
                X,
            )

    with optional_stage(timer, "damp", "applicative"):
        eff_damp = max(damping, 0.5) if use_pre_diis_damp else damping
        if eff_damp > 0.0 and state.iteration > 0:
            F_a_diag = damp(F_a_ext, state.fock_alpha, eff_damp)
            F_b_diag = damp(F_b_ext, state.fock_beta, eff_damp)
        else:
            F_a_diag = F_a_ext
            F_b_diag = F_b_ext

    with optional_stage(timer, "diag", "applicative"):
        orb_e_a, C_a = _diagonalize_fock(F_a_diag, X)
        orb_e_b, C_b = _diagonalize_fock(F_b_diag, X)

    with optional_stage(timer, "density", "applicative"):
        D_a, D_b = density_uhf(C_a, C_b, n_alpha, n_beta)

    error = jnp.maximum(jnp.max(jnp.abs(error_a)), jnp.max(jnp.abs(error_b)))
    error_combined = jnp.array([[error]])

    new_state = UHFState(
        density_alpha=D_a,
        density_beta=D_b,
        fock_alpha=F_a_diag if use_pre_diis_damp else F_a_exact,
        fock_beta=F_b_diag if use_pre_diis_damp else F_b_exact,
        coefficients_alpha=C_a,
        coefficients_beta=C_b,
        orbital_energies_alpha=orb_e_a,
        orbital_energies_beta=orb_e_b,
        energy=float(E_elec),
        iteration=state.iteration + 1,
    )
    return new_state, diis_history, error_combined


def run_uhf(
    mol: Molecule,
    ints: IntegralSet,
    config: CalcConfig,
    timer: Optional[StageTimer] = None,
) -> SCFResult:
    """Run UHF to self-consistency and retain full alpha/beta spin channels."""
    n_alpha = mol.n_alpha
    n_beta = mol.n_beta
    err_tol = max(config.scf_conv * 10.0, 1e-11)

    with optional_stage(timer, "scf", "monad"):
        with optional_stage(timer, "orthogonalize", "applicative"):
            X = symmetric_orthogonalization(ints.S)

        with optional_stage(timer, "initial_guess", "applicative"):
            D_a0, D_b0, _ = core_guess_uhf(ints.H_core, X, n_alpha, n_beta, ints.ERI)
            F_a0, F_b0 = build_fock_uhf(ints.H_core, D_a0, D_b0, ints.ERI)
            orb_e_a0, C_a0 = _diagonalize_fock(F_a0, X)
            orb_e_b0, C_b0 = _diagonalize_fock(F_b0, X)
            E0 = float(electronic_energy_uhf(D_a0, D_b0, ints.H_core, F_a0, F_b0))

        state = UHFState(
            density_alpha=D_a0,
            density_beta=D_b0,
            fock_alpha=F_a0,
            fock_beta=F_b0,
            coefficients_alpha=C_a0,
            coefficients_beta=C_b0,
            orbital_energies_alpha=orb_e_a0,
            orbital_energies_beta=orb_e_b0,
            energy=E0,
            iteration=0,
        )
        diis_history = diis_history_init_uhf(ints.S.shape[0], config.diis_space)

        converged = False
        last_energy = float("inf")
        final_Da, final_Db = D_a0, D_b0
        final_Fa, final_Fb = F_a0, F_b0
        final_energy = E0

        _DAMP_ITERS = 5
        _INIT_DAMP = 0.3 if n_alpha != n_beta else 0.0
        for it in range(config.max_scf_iter):
            prev_Da = state.density_alpha
            prev_Db = state.density_beta
            damp_val = _INIT_DAMP if it < _DAMP_ITERS else config.damping
            state, diis_history, error = scf_step_uhf(
                state,
                ints.H_core,
                ints.ERI,
                ints.S,
                X,
                n_alpha,
                n_beta,
                diis_history,
                damping=damp_val,
                timer=timer,
            )
            dE = abs(state.energy - last_energy)
            err_max = float(jnp.max(jnp.abs(error)))
            last_energy = state.energy
            final_Da, final_Db = prev_Da, prev_Db
            final_Fa, final_Fb = state.fock_alpha, state.fock_beta
            final_energy = state.energy

            if (dE < config.scf_conv and err_max < err_tol) or (
                err_max < min(err_tol, 1e-12)
            ):
                converged = True
                break

        if not converged:
            final_Da, final_Db = state.density_alpha, state.density_beta
        final_Fa, final_Fb = build_fock_uhf(ints.H_core, final_Da, final_Db, ints.ERI)
        final_energy = float(
            electronic_energy_uhf(final_Da, final_Db, ints.H_core, final_Fa, final_Fb)
        )
        if not converged:
            err_a = jnp.max(jnp.abs(diis_error(final_Fa, final_Da, ints.S, X)))
            err_b = jnp.max(jnp.abs(diis_error(final_Fb, final_Db, ints.S, X)))
            final_err = float(jnp.maximum(err_a, err_b))
            if abs(final_energy - last_energy) < config.scf_conv and final_err < err_tol:
                converged = True

        final_orb_a, final_Ca = _diagonalize_fock(final_Fa, X)
        final_orb_b, final_Cb = _diagonalize_fock(final_Fb, X)

    total_density = final_Da + final_Db
    total = final_energy + float(ints.E_nuc)

    scf_state = SCFState(
        density=total_density,
        fock=final_Fa,
        coefficients=final_Ca,
        orbital_energies=final_orb_a,
        energy=final_energy,
        iteration=state.iteration,
    )

    return SCFResult(
        converged=converged,
        state=scf_state,
        energy=total,
        E_elec=final_energy,
        E_nuc=float(ints.E_nuc),
        n_iterations=state.iteration,
        S=ints.S,
        H_core=ints.H_core,
        ERI=ints.ERI,
        method="uhf",
        density_alpha=final_Da,
        density_beta=final_Db,
        fock_alpha=final_Fa,
        fock_beta=final_Fb,
        coefficients_alpha=final_Ca,
        coefficients_beta=final_Cb,
        orbital_energies_alpha=final_orb_a,
        orbital_energies_beta=final_orb_b,
    )
