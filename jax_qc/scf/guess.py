"""Initial-guess density matrices for SCF.

The core Hamiltonian guess diagonalizes ``X^T H_core X`` to get initial MOs
and builds the density from the lowest occupied orbitals.

For UHF:
* Open-shell systems (``n_alpha != n_beta``): build the alpha density from
  ``H_core``, then build the beta effective operator using the Coulomb
  repulsion from the alpha electrons (``H_core + J_alpha`` — note opposite
  spins have no exchange interaction) plus a small deterministic symmetry-
  breaking perturbation to break degenerate pi/p shells (e.g. O2, O atom).
* Closed-shell systems (``n_alpha == n_beta``): apply a gentle HOMO-LUMO
  orthogonal rotation (alpha ``+theta``, beta ``-theta``) so spin-unstable
  geometries (e.g. stretched H2) can break symmetry into the lower UHF
  solution, while spin-stable geometries (equilibrium H2) relax cleanly
  back to the exact RHF minimum.
"""

from __future__ import annotations

import math
from typing import Tuple

import jax.numpy as jnp

from jax_qc.scf.density import density_rhf, density_uhf


def core_guess(H_core: jnp.ndarray, X: jnp.ndarray, n_occ: int) -> jnp.ndarray:
    """Core-Hamiltonian initial density for RHF."""
    F_prime = X.T @ H_core @ X
    _, C_prime = jnp.linalg.eigh(F_prime)
    C = X @ C_prime
    return density_rhf(C, n_occ)


def core_guess_uhf(
    H_core: jnp.ndarray,
    X: jnp.ndarray,
    n_alpha: int,
    n_beta: int,
    ERI: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Core-Hamiltonian initial guess for UHF with physical symmetry breaking.

    FP: Applicative — pure function of H_core, X, and ERI.

    Returns:
        ``(D_alpha, D_beta, C_alpha)``: initial per-spin densities and
        alpha MO coefficient matrix.
    """
    F_prime = X.T @ H_core @ X
    _, C_prime = jnp.linalg.eigh(F_prime)
    C_alpha = X @ C_prime
    n = int(H_core.shape[0])

    if n_alpha != n_beta:
        C_occ_a = C_alpha[:, :n_alpha]
        D_alpha_init = C_occ_a @ C_occ_a.T

        # Opposite spins feel Coulomb repulsion J_alpha (no alpha-beta exchange).
        J_alpha = jnp.einsum("ls,mnls->mn", D_alpha_init, ERI)
        F_beta_eff = H_core + J_alpha

        # Small deterministic perturbation breaks residual spatial degeneracies
        # (such as the pi_g pair in triplet O2 or 2p in atomic O/B).
        F_prime_tmp = X.T @ F_beta_eff @ X
        evals_tmp = jnp.linalg.eigvalsh(F_prime_tmp)
        spread = jnp.max(evals_tmp) - jnp.min(evals_tmp)
        noise_scale = 0.01 * float(spread) + 0.05
        idx = jnp.arange(n, dtype=jnp.float64)
        noise = noise_scale * jnp.outer(
            jnp.sin(idx * 1.23 + 0.45), jnp.cos(idx * 0.67 + 0.89)
        )
        F_beta_eff = F_beta_eff + 0.5 * (noise + noise.T)

        F_prime_b = X.T @ F_beta_eff @ X
        _, C_prime_b = jnp.linalg.eigh(F_prime_b)
        C_beta = X @ C_prime_b
    elif 0 < n_alpha < n:
        # Standard 45-degree HOMO-LUMO mix (Gaussian/ORCA/Psi4 convention)
        # for closed-shell UHF: puts stretched bonds (e.g. H2 at R=5 Bohr)
        # cleanly inside the broken-symmetry basin away from the RHF saddle
        # point, while spin-stable closed-shell molecules relax back to RHF.
        theta = 0.25 * math.pi
        c, s = math.cos(theta), math.sin(theta)
        homo = n_alpha - 1
        lumo = n_alpha
        phi_h = C_alpha[:, homo]
        phi_l = C_alpha[:, lumo]
        C_alpha = C_alpha.at[:, homo].set(c * phi_h + s * phi_l)
        C_alpha = C_alpha.at[:, lumo].set(-s * phi_h + c * phi_l)
        C_beta = C_alpha.at[:, homo].set(c * phi_h - s * phi_l)
        C_beta = C_beta.at[:, lumo].set(s * phi_h + c * phi_l)
    else:
        C_beta = C_alpha

    D_alpha, D_beta = density_uhf(C_alpha, C_beta, n_alpha, n_beta)
    return D_alpha, D_beta, C_alpha
