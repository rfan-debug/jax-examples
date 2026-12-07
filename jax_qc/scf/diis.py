"""Pulay's Direct Inversion in the Iterative Subspace (DIIS) in pure JAX.

DIIS accelerates SCF convergence by extrapolating a new Fock matrix as a
linear combination of the previous ``m`` Fock matrices, chosen to
minimize the norm of the orthogonalized commutator error vector:

    e = X^T (F D S - S D F) X.

All matrix products, inner products, and linear solves stay in JAX (no
NumPy host copies). The error-product block ``B_sub`` is normalized before
solving so the augmented system remains well-conditioned even near
convergence (``|e| ~ 1e-12``).

FP: The history is an immutable value; ``diis_extrapolate`` is a pure
function ``history -> (F_ext, history', error)``.
"""

from __future__ import annotations

from typing import Tuple

import chex
import jax
import jax.numpy as jnp


@chex.dataclass(frozen=True)
class DIISHistory:
    """Rolling window of DIIS Fock/error pairs.

    fock_list:   (m, nrows, ncols) stack of the last m Fock matrices.
    error_list:  (m, nrows, ncols) stack of the corresponding error matrices.
    size:        current number of valid entries in the window (<= max_size).
    max_size:    ring-buffer capacity (``diis_space`` from CalcConfig).
    """

    fock_list: jnp.ndarray
    error_list: jnp.ndarray
    size: int
    max_size: int


def diis_history_init(n_basis: int, max_size: int) -> DIISHistory:
    """Create an empty DIIS history sized for an (n_basis x n_basis) Fock."""
    shape = (max_size, n_basis, n_basis)
    return DIISHistory(
        fock_list=jnp.zeros(shape, dtype=jnp.float64),
        error_list=jnp.zeros(shape, dtype=jnp.float64),
        size=0,
        max_size=max_size,
    )


@jax.jit
def diis_error(
    F: jnp.ndarray, D: jnp.ndarray, S: jnp.ndarray, X: jnp.ndarray
) -> jnp.ndarray:
    """Pulay commutator error e = X^T (F D S - S D F) X."""
    FDS = F @ D @ S
    return X.T @ (FDS - FDS.T) @ X


def _push(history: DIISHistory, F: jnp.ndarray, e: jnp.ndarray) -> DIISHistory:
    """Append (F, e) into the ring buffer, evicting oldest when full."""
    if history.size < history.max_size:
        fock_list = history.fock_list.at[history.size].set(F)
        error_list = history.error_list.at[history.size].set(e)
        return history.replace(
            fock_list=fock_list,
            error_list=error_list,
            size=history.size + 1,
        )
    fock_list = jnp.concatenate([history.fock_list[1:], F[None]], axis=0)
    error_list = jnp.concatenate([history.error_list[1:], e[None]], axis=0)
    return history.replace(fock_list=fock_list, error_list=error_list)


@jax.jit
def _solve_and_extrapolate(
    focks: jnp.ndarray,
    errors: jnp.ndarray,
    F_fallback: jnp.ndarray,
) -> jnp.ndarray:
    """Solve the normalized DIIS linear system in pure JAX and combine Focks.

    Falls back cleanly to ``F_fallback`` if the B matrix is singular or
    produces non-finite / wildly oscillating coefficients.
    """
    m = errors.shape[0]
    B_sub = jnp.einsum("imn,jmn->ij", errors, errors)
    scale = jnp.max(jnp.abs(B_sub))
    safe_scale = jnp.where(scale > 1e-30, scale, 1.0)
    B_norm = B_sub / safe_scale

    B = jnp.zeros((m + 1, m + 1), dtype=errors.dtype)
    B = B.at[:m, :m].set(B_norm)
    B = B.at[m, :m].set(-1.0)
    B = B.at[:m, m].set(-1.0)

    rhs = jnp.zeros((m + 1,), dtype=errors.dtype).at[m].set(-1.0)
    sol = jnp.linalg.solve(B, rhs)
    coeffs = sol[:m]

    valid = (
        (scale > 1e-30)
        & jnp.all(jnp.isfinite(coeffs))
        & (jnp.max(jnp.abs(coeffs)) < 1e4)
    )
    F_ext = jnp.einsum("i,imn->mn", jnp.where(valid, coeffs, jnp.zeros_like(coeffs)), focks)
    return jnp.where(valid, F_ext, F_fallback)


def diis_extrapolate(
    history: DIISHistory,
    F: jnp.ndarray,
    D: jnp.ndarray,
    S: jnp.ndarray,
    X: jnp.ndarray,
) -> Tuple[jnp.ndarray, DIISHistory, jnp.ndarray]:
    """Push (F, error) and return an extrapolated Fock.

    Returns:
        F_ext:   extrapolated Fock matrix (same shape as F).
        history: updated history with the new pair appended.
        error:   the Pulay commutator error matrix just stored.
    """
    e = diis_error(F, D, S, X)
    history = _push(history, F, e)
    if history.size < 2:
        return F, history, e
    errors = history.error_list[: history.size]
    focks = history.fock_list[: history.size]
    F_ext = _solve_and_extrapolate(focks, errors, F)
    return F_ext, history, e


# ---------------------------------------------------------------------------
#  Combined UHF DIIS
# ---------------------------------------------------------------------------


def diis_history_init_uhf(n_basis: int, max_size: int) -> DIISHistory:
    """Create an empty DIIS history for combined UHF (alpha+beta stacked)."""
    shape = (max_size, 2 * n_basis, n_basis)
    return DIISHistory(
        fock_list=jnp.zeros(shape, dtype=jnp.float64),
        error_list=jnp.zeros(shape, dtype=jnp.float64),
        size=0,
        max_size=max_size,
    )


def diis_extrapolate_uhf(
    history: DIISHistory,
    F_a: jnp.ndarray,
    F_b: jnp.ndarray,
    D_a: jnp.ndarray,
    D_b: jnp.ndarray,
    S: jnp.ndarray,
    X: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, DIISHistory, jnp.ndarray, jnp.ndarray]:
    """Combined DIIS for UHF: extrapolate alpha and beta with shared weights."""
    n = F_a.shape[0]
    e_a = diis_error(F_a, D_a, S, X)
    e_b = diis_error(F_b, D_b, S, X)

    F_combined = jnp.concatenate([F_a, F_b], axis=0)
    e_combined = jnp.concatenate([e_a, e_b], axis=0)

    history = _push(history, F_combined, e_combined)
    if history.size < 2:
        return F_a, F_b, history, e_a, e_b

    errors = history.error_list[: history.size]
    focks = history.fock_list[: history.size]
    F_ext = _solve_and_extrapolate(focks, errors, F_combined)
    return F_ext[:n, :], F_ext[n:, :], history, e_a, e_b
