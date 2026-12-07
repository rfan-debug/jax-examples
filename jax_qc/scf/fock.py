"""Fock matrix assembly for RHF and UHF (JIT-compiled Applicative kernels).

Given the density D and the two-electron integrals (mu nu | lambda sigma)
stored in chemist's notation, the Coulomb and exchange contributions are

    J_{mu nu} = sum_{lambda sigma} D_{lambda sigma} (mu nu | lambda sigma)
    K_{mu nu} = sum_{lambda sigma} D_{lambda sigma} (mu sigma | lambda nu)

**RHF** (closed-shell): F = H_core + J(D) - 1/2 K(D), where D is total.

**UHF** (open-shell): two Fock matrices built from total and per-spin
densities:

    D_total = D_alpha + D_beta
    F_alpha = H_core + J(D_total) - K(D_alpha)
    F_beta  = H_core + J(D_total) - K(D_beta)

FP: Applicative — independent ``einsum`` calls over index quadruples.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp


def _coulomb(D: jnp.ndarray, ERI: jnp.ndarray) -> jnp.ndarray:
    """Coulomb matrix J_{mn} = sum_{ls} D_{ls} (mn|ls)."""
    return jnp.einsum("ls,mnls->mn", D, ERI)


def _exchange(D: jnp.ndarray, ERI: jnp.ndarray) -> jnp.ndarray:
    """Exchange matrix K_{mn} = sum_{ls} D_{ls} (ms|ln)."""
    return jnp.einsum("ls,msln->mn", D, ERI)


@jax.jit
def build_fock_rhf(
    H_core: jnp.ndarray, D: jnp.ndarray, ERI: jnp.ndarray
) -> jnp.ndarray:
    """Assemble the closed-shell Fock matrix F = H + J - 1/2 K."""
    J = _coulomb(D, ERI)
    K = _exchange(D, ERI)
    return H_core + J - 0.5 * K


@jax.jit
def build_fock_uhf(
    H_core: jnp.ndarray,
    D_alpha: jnp.ndarray,
    D_beta: jnp.ndarray,
    ERI: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Assemble the UHF Fock matrices (F_alpha, F_beta)."""
    D_total = D_alpha + D_beta
    J = _coulomb(D_total, ERI)
    K_a = _exchange(D_alpha, ERI)
    K_b = _exchange(D_beta, ERI)
    F_alpha = H_core + J - K_a
    F_beta = H_core + J - K_b
    return F_alpha, F_beta
