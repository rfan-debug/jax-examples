"""Pure-JAX primitive and contracted integral blocks for arbitrary angular momentum.

Note: Although this module retains the historical name ``obara_saika.py`` for
backward compatibility, the underlying algorithm is the pure-JAX
McMurchie-Davidson engine in :mod:`jax_qc.integrals.mcmurchie_davidson` and
:mod:`jax_qc.integrals.jax_engine`.

For full-matrix / full-tensor builds (S, T, V, ERI, dipole), callers should
prefer the batched group kernels in :mod:`jax_qc.integrals.jax_engine` (via
``compute_overlap_matrix``, ``compute_eri_tensor``, ``compute_integrals``).
These per-shell / per-primitive helpers are kept fast, pure-JAX, and
differentiable for unit tests and fine-grained inspection.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jax_qc.integrals.jax_engine import (
    _ERI_PREFACTOR,
    _eri_primitive_chunk,
    _kinetic_group_kernel,
    _nuclear_group_kernel,
    _overlap_group_kernel,
    _prepare_eri_pair_table,
)
from jax_qc.integrals.mcmurchie_davidson import (
    cartesian_components,
    hermite_e_tensor_3d,
    hermite_r_triples,
    hermite_signs,
    n_cartesian,
)


def primitive_overlap_block(
    alpha,
    A,
    la: int,
    beta,
    B,
    lb: int,
) -> jnp.ndarray:
    """Primitive Cartesian overlap block of shape ``(nc_a, nc_b)`` (pure JAX)."""
    a = jnp.asarray([alpha], dtype=jnp.float64)
    b = jnp.asarray([beta], dtype=jnp.float64)
    w = jnp.ones((1,), dtype=jnp.float64)
    A_arr = jnp.asarray(A, dtype=jnp.float64)[None, :]
    B_arr = jnp.asarray(B, dtype=jnp.float64)[None, :]
    pidx = jnp.zeros((1,), dtype=jnp.int32)
    return _overlap_group_kernel(la, lb, False, 1, a, b, w, A_arr, B_arr, pidx)[0]


def primitive_kinetic_block(
    alpha,
    A,
    la: int,
    beta,
    B,
    lb: int,
) -> jnp.ndarray:
    """Primitive Cartesian kinetic block of shape ``(nc_a, nc_b)`` (pure JAX)."""
    a = jnp.asarray([alpha], dtype=jnp.float64)
    b = jnp.asarray([beta], dtype=jnp.float64)
    w = jnp.ones((1,), dtype=jnp.float64)
    A_arr = jnp.asarray(A, dtype=jnp.float64)[None, :]
    B_arr = jnp.asarray(B, dtype=jnp.float64)[None, :]
    pidx = jnp.zeros((1,), dtype=jnp.int32)
    return _kinetic_group_kernel(la, lb, False, 1, a, b, w, A_arr, B_arr, pidx)[0]


def primitive_nuclear_block(
    alpha,
    A,
    la: int,
    beta,
    B,
    lb: int,
    nuc_coords,
    nuc_charges,
) -> jnp.ndarray:
    """Primitive Cartesian nuclear attraction block of shape ``(nc_a, nc_b)`` (pure JAX)."""
    a = jnp.asarray([alpha], dtype=jnp.float64)
    b = jnp.asarray([beta], dtype=jnp.float64)
    w = jnp.ones((1,), dtype=jnp.float64)
    A_arr = jnp.asarray(A, dtype=jnp.float64)[None, :]
    B_arr = jnp.asarray(B, dtype=jnp.float64)[None, :]
    pidx = jnp.zeros((1,), dtype=jnp.int32)
    nc = jnp.asarray(nuc_coords, dtype=jnp.float64)
    nz = jnp.asarray(nuc_charges, dtype=jnp.float64)
    return _nuclear_group_kernel(la, lb, False, 1, a, b, w, A_arr, B_arr, pidx, nc, nz)[0]


def primitive_eri_block(
    alpha, A, la: int,
    beta, B, lb: int,
    gamma, C, lc: int,
    delta, D, ld: int,
) -> jnp.ndarray:
    """Primitive Cartesian (ab|cd) ERI block of shape ``(nc_a, nc_b, nc_c, nc_d)`` (pure JAX)."""
    w = jnp.ones((1,), dtype=jnp.float64)
    H_bra, p_bra, P_bra = _prepare_eri_pair_table(
        la, lb, False,
        jnp.asarray([alpha], dtype=jnp.float64),
        jnp.asarray([beta], dtype=jnp.float64),
        w,
        jnp.asarray(A, dtype=jnp.float64)[None, :],
        jnp.asarray(B, dtype=jnp.float64)[None, :],
    )
    H_ket, p_ket, Q_ket = _prepare_eri_pair_table(
        lc, ld, False,
        jnp.asarray([gamma], dtype=jnp.float64),
        jnp.asarray([delta], dtype=jnp.float64),
        w,
        jnp.asarray(C, dtype=jnp.float64)[None, :],
        jnp.asarray(D, dtype=jnp.float64)[None, :],
    )
    signs = jnp.asarray(hermite_signs(lc + ld), dtype=jnp.float64)
    H_ket_signed = H_ket * signs[None, None, :]
    blk = _eri_primitive_chunk(
        la + lb, lc + ld, H_bra, p_bra, P_bra, H_ket_signed, p_ket, Q_ket
    )
    return blk.reshape(n_cartesian(la), n_cartesian(lb), n_cartesian(lc), n_cartesian(ld))


# ----- contracted shell-pair / quartet wrappers (batched pure JAX) -----


def _shell_pair_prim_arrays(sa, sb):
    ea = jnp.asarray(sa.exponents, dtype=jnp.float64)
    eb = jnp.asarray(sb.exponents, dtype=jnp.float64)
    ca = jnp.asarray(sa.coefficients, dtype=jnp.float64)
    cb = jnp.asarray(sb.coefficients, dtype=jnp.float64)
    ka, kb = ea.shape[0], eb.shape[0]
    alpha = jnp.repeat(ea, kb)
    beta = jnp.tile(eb, ka)
    weight = jnp.outer(ca, cb).ravel()
    n_p = ka * kb
    A = jnp.broadcast_to(jnp.asarray(sa.center, dtype=jnp.float64), (n_p, 3))
    B = jnp.broadcast_to(jnp.asarray(sb.center, dtype=jnp.float64), (n_p, 3))
    pidx = jnp.zeros((n_p,), dtype=jnp.int32)
    return alpha, beta, weight, A, B, pidx


def contracted_overlap_block(sa, sb) -> jnp.ndarray:
    """Contracted Cartesian overlap block ``(nc_a, nc_b)`` in batched JAX."""
    alpha, beta, weight, A, B, pidx = _shell_pair_prim_arrays(sa, sb)
    return _overlap_group_kernel(
        int(sa.angular_momentum), int(sb.angular_momentum), False, 1,
        alpha, beta, weight, A, B, pidx,
    )[0]


def contracted_kinetic_block(sa, sb) -> jnp.ndarray:
    """Contracted Cartesian kinetic block ``(nc_a, nc_b)`` in batched JAX."""
    alpha, beta, weight, A, B, pidx = _shell_pair_prim_arrays(sa, sb)
    return _kinetic_group_kernel(
        int(sa.angular_momentum), int(sb.angular_momentum), False, 1,
        alpha, beta, weight, A, B, pidx,
    )[0]


def contracted_nuclear_block(sa, sb, nuc_coords, nuc_charges) -> jnp.ndarray:
    """Contracted Cartesian nuclear attraction block ``(nc_a, nc_b)`` in batched JAX."""
    alpha, beta, weight, A, B, pidx = _shell_pair_prim_arrays(sa, sb)
    nc = jnp.asarray(nuc_coords, dtype=jnp.float64)
    nz = jnp.asarray(nuc_charges, dtype=jnp.float64)
    return _nuclear_group_kernel(
        int(sa.angular_momentum), int(sb.angular_momentum), False, 1,
        alpha, beta, weight, A, B, pidx, nc, nz,
    )[0]


def contracted_eri_block(sa, sb, sc, sd) -> jnp.ndarray:
    """Contracted Cartesian ERI block ``(nc_a, nc_b, nc_c, nc_d)`` in batched JAX."""
    la, lb = int(sa.angular_momentum), int(sb.angular_momentum)
    lc, ld = int(sc.angular_momentum), int(sd.angular_momentum)
    alpha, beta, w_ab, A, B, _ = _shell_pair_prim_arrays(sa, sb)
    gamma, delta, w_cd, C, D, _ = _shell_pair_prim_arrays(sc, sd)

    H_bra, p_bra, P_bra = _prepare_eri_pair_table(la, lb, False, alpha, beta, w_ab, A, B)
    H_ket, p_ket, Q_ket = _prepare_eri_pair_table(lc, ld, False, gamma, delta, w_cd, C, D)
    signs = jnp.asarray(hermite_signs(lc + ld), dtype=jnp.float64)
    H_ket_signed = H_ket * signs[None, None, :]

    n_ab = H_bra.shape[0]
    n_cd = H_ket.shape[0]
    bra_idx = jnp.repeat(jnp.arange(n_ab, dtype=jnp.int32), n_cd)
    ket_idx = jnp.tile(jnp.arange(n_cd, dtype=jnp.int32), n_ab)

    prim_eri = _eri_primitive_chunk(
        la + lb, lc + ld,
        H_bra[bra_idx], p_bra[bra_idx], P_bra[bra_idx],
        H_ket_signed[ket_idx], p_ket[ket_idx], Q_ket[ket_idx],
    )
    total = jnp.sum(prim_eri, axis=0)
    return total.reshape(
        n_cartesian(la), n_cartesian(lb), n_cartesian(lc), n_cartesian(ld)
    )
