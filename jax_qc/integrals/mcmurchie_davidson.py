"""Pure-JAX McMurchie-Davidson recurrences for general angular momentum integrals.

Every one- and two-electron integral over Cartesian Gaussian primitives is
expressed via 1D Hermite-Gaussian expansion coefficients ``E_{ij}^t`` and
3D Coulomb auxiliary integrals ``R_{tuv}^n``.

All functions here are pure JAX and support arbitrary leading batch dimensions
as well as ``jax.jit``, ``jax.vmap``, and ``jax.grad``.

Key improvements over the legacy NumPy implementation:
* Exact total angular momentum bound ``L = la + lb`` (1e) or
  ``L = la + lb + lc + ld`` (2e) — enumerating only the
  ``(L+1)(L+2)(L+3)/6`` Hermite triples with ``t + u + v <= L`` instead of
  allocating ``(L+1)^3`` cubes with ``L_max = 3*L``.
* Single vectorized ``boys_fn_all(L, T)`` call per batch instead of scalar
  loops over ``boys_fn(n, T)``.
* Batched 3D Hermite expansion matrices ``H_ab`` so nuclear attraction and
  ERI contractions reduce to fused BLAS/XLA matrix multiplications.

References:
    * McMurchie & Davidson, J. Comput. Phys. 26, 218 (1978).
    * Helgaker, Jorgensen, Olsen, "Molecular Electronic Structure Theory",
      Section 9.3 and Section 9.9.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import jax.numpy as jnp
import numpy as np

from jax_qc.integrals.boys import boys_fn_all


# --- Cartesian & Hermite index enumerations (static, cached) -----------


@lru_cache(maxsize=32)
def cartesian_components(l: int) -> Tuple[Tuple[int, int, int], ...]:
    """Enumerate (lx, ly, lz) for total angular momentum ``l`` in libint order.

    Outer loop over lx (descending), inner over ly; lz = l - lx - ly.
    """
    out: List[Tuple[int, int, int]] = []
    for lx in range(l, -1, -1):
        for ly in range(l - lx, -1, -1):
            lz = l - lx - ly
            out.append((lx, ly, lz))
    return tuple(out)


def n_cartesian(l: int) -> int:
    """Number of Cartesian components for angular momentum ``l``: (l+1)(l+2)/2."""
    return (l + 1) * (l + 2) // 2


@lru_cache(maxsize=32)
def hermite_triples(L: int) -> Tuple[Tuple[int, int, int], ...]:
    """Enumerate all (t, u, v) with t, u, v >= 0 and t + u + v <= L."""
    out: List[Tuple[int, int, int]] = []
    for s in range(L + 1):
        for t in range(s, -1, -1):
            for u in range(s - t, -1, -1):
                v = s - t - u
                out.append((t, u, v))
    return tuple(out)


@lru_cache(maxsize=32)
def hermite_index_map(L: int) -> Dict[Tuple[int, int, int], int]:
    """Map (t, u, v) -> flat index in :func:`hermite_triples`."""
    return {tuv: idx for idx, tuv in enumerate(hermite_triples(L))}


def n_hermite_triples(L: int) -> int:
    """Number of Hermite triples with t + u + v <= L: (L+1)(L+2)(L+3)/6."""
    return (L + 1) * (L + 2) * (L + 3) // 6


@lru_cache(maxsize=64)
def eri_r_index_table(L_ab: int, L_cd: int) -> np.ndarray:
    """Static (n_H(L_ab), n_H(L_cd)) table mapping (m, m') -> index of (t+t', u+u', v+v')."""
    triples_ab = hermite_triples(L_ab)
    triples_cd = hermite_triples(L_cd)
    idx_tot = hermite_index_map(L_ab + L_cd)
    table = np.empty((len(triples_ab), len(triples_cd)), dtype=np.int32)
    for m, (t, u, v) in enumerate(triples_ab):
        for mp, (tp, up, vp) in enumerate(triples_cd):
            table[m, mp] = idx_tot[(t + tp, u + up, v + vp)]
    return table


@lru_cache(maxsize=32)
def hermite_signs(L: int) -> np.ndarray:
    """Array of (-1)^(t + u + v) for each triple in :func:`hermite_triples`."""
    triples = hermite_triples(L)
    return np.array(
        [-1.0 if ((t + u + v) & 1) else 1.0 for (t, u, v) in triples],
        dtype=np.float64,
    )


# --- Batched 1D Hermite E-coefficients (pure JAX) ----------------------


def hermite_e_dict(
    la: int,
    lb: int,
    Xpa: jnp.ndarray,
    Xpb: jnp.ndarray,
    p: jnp.ndarray,
) -> Dict[Tuple[int, int, int], jnp.ndarray]:
    """Compute 1D Hermite expansion coefficients E[(i, j, t)] as a dict of JAX arrays.

    Supports scalar or batched inputs ``Xpa, Xpb, p`` of matching shape.
    Stores only valid entries ``0 <= t <= i + j`` without in-place array updates.
    ``E[(0, 0, 0)] = 1`` (the Gaussian prefactor ``K_AB`` is kept separate).
    """
    Xpa = jnp.asarray(Xpa, dtype=jnp.float64)
    Xpb = jnp.asarray(Xpb, dtype=jnp.float64)
    p = jnp.asarray(p, dtype=jnp.float64)
    inv_2p = 0.5 / p
    ones = jnp.ones_like(p)

    E: Dict[Tuple[int, int, int], jnp.ndarray] = {(0, 0, 0): ones}

    # Increment i: E[i+1, 0, t] for t = 0..i+1
    for i in range(la):
        for t in range(i + 2):
            val = None
            if t - 1 >= 0:
                val = inv_2p * E[(i, 0, t - 1)]
            if t <= i:
                term = Xpa * E[(i, 0, t)]
                val = term if val is None else val + term
            if t + 1 <= i:
                term = (t + 1) * E[(i, 0, t + 1)]
                val = term if val is None else val + term
            E[(i + 1, 0, t)] = val

    # Increment j: E[i, j+1, t] for i = 0..la, t = 0..i+j+1
    for j in range(lb):
        for i in range(la + 1):
            for t in range(i + j + 2):
                val = None
                if t - 1 >= 0:
                    val = inv_2p * E[(i, j, t - 1)]
                if t <= i + j:
                    term = Xpb * E[(i, j, t)]
                    val = term if val is None else val + term
                if t + 1 <= i + j:
                    term = (t + 1) * E[(i, j, t + 1)]
                    val = term if val is None else val + term
                E[(i, j + 1, t)] = val

    return E


def hermite_e_array(
    la: int,
    lb: int,
    Xpa: jnp.ndarray,
    Xpb: jnp.ndarray,
    p: jnp.ndarray,
) -> jnp.ndarray:
    """Pack :func:`hermite_e_dict` into a dense JAX array of shape ``(..., la+1, lb+1, la+lb+1)``."""
    E_dict = hermite_e_dict(la, lb, Xpa, Xpb, p)
    zeros = jnp.zeros_like(E_dict[(0, 0, 0)])
    L = la + lb
    rows_i = []
    for i in range(la + 1):
        rows_j = []
        for j in range(lb + 1):
            row_t = [E_dict.get((i, j, t), zeros) for t in range(L + 1)]
            rows_j.append(jnp.stack(row_t, axis=-1))
        rows_i.append(jnp.stack(rows_j, axis=-2))
    return jnp.stack(rows_i, axis=-3)


def hermite_e(
    la: int,
    lb: int,
    Xpa,
    Xpb,
    p,
) -> jnp.ndarray:
    """Hermite Gaussian expansion coefficients E_{ij}^t for one dimension.

    Backward-compatible entry point returning shape ``(la+1, lb+1, la+lb+1)``
    for scalar inputs (or ``(..., la+1, lb+1, la+lb+1)`` for batched inputs).
    """
    return hermite_e_array(la, lb, Xpa, Xpb, p)


def hermite_e_tensor_3d(
    la: int,
    lb: int,
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute batched 3D Hermite expansion matrix H_ab and pair parameters.

    Args:
        la, lb: static angular momenta.
        alpha, beta: shape ``(P,)`` Gaussian exponents.
        A, B: shape ``(P, 3)`` Gaussian centers.

    Returns:
        (H_ab, p, P_center, K_ab) where:
            H_ab:     shape ``(P, nc_a, nc_b, n_H(la+lb))`` (without K_ab).
            p:        shape ``(P,)`` = alpha + beta.
            P_center: shape ``(P, 3)`` Gaussian product center.
            K_ab:     shape ``(P,)`` = exp(-mu * |A - B|^2).
    """
    p = alpha + beta
    mu = alpha * beta / p
    diff = A - B
    AB2 = jnp.sum(diff * diff, axis=-1)
    K_ab = jnp.exp(-mu * AB2)
    P_center = (alpha[:, None] * A + beta[:, None] * B) / p[:, None]

    PA = P_center - A
    PB = P_center - B

    Ex = hermite_e_array(la, lb, PA[:, 0], PB[:, 0], p)  # (P, la+1, lb+1, L+1)
    Ey = hermite_e_array(la, lb, PA[:, 1], PB[:, 1], p)
    Ez = hermite_e_array(la, lb, PA[:, 2], PB[:, 2], p)

    comps_a = cartesian_components(la)
    comps_b = cartesian_components(lb)
    triples = hermite_triples(la + lb)

    ax = np.array([c[0] for c in comps_a], dtype=np.int32)
    ay = np.array([c[1] for c in comps_a], dtype=np.int32)
    az = np.array([c[2] for c in comps_a], dtype=np.int32)

    bx = np.array([c[0] for c in comps_b], dtype=np.int32)
    by = np.array([c[1] for c in comps_b], dtype=np.int32)
    bz = np.array([c[2] for c in comps_b], dtype=np.int32)

    t_idx = np.array([tr[0] for tr in triples], dtype=np.int32)
    u_idx = np.array([tr[1] for tr in triples], dtype=np.int32)
    v_idx = np.array([tr[2] for tr in triples], dtype=np.int32)

    H_ab = (
        Ex[:, ax[:, None, None], bx[None, :, None], t_idx[None, None, :]]
        * Ey[:, ay[:, None, None], by[None, :, None], u_idx[None, None, :]]
        * Ez[:, az[:, None, None], bz[None, :, None], v_idx[None, None, :]]
    )
    return H_ab, p, P_center, K_ab


# --- Batched 3D Hermite Coulomb auxiliary R_{tuv}^n (pure JAX) ---------


def hermite_r_triples(
    L: int,
    p: jnp.ndarray,
    PC: jnp.ndarray,
) -> jnp.ndarray:
    """Compute ``R_{tuv}^0(p, PC)`` for all ``t + u + v <= L`` in pure batched JAX.

    Args:
        L:  static maximum total Hermite order ``t + u + v <= L``.
        p:  shape ``(...)`` exponent (``p`` for nuclear attraction, ``rho`` for ERI).
        PC: shape ``(..., 3)`` displacement vector ``P - C`` or ``P - Q``.

    Returns:
        JAX array of shape ``(..., n_H(L))`` ordered by :func:`hermite_triples`.
    """
    p = jnp.asarray(p, dtype=jnp.float64)
    PC = jnp.asarray(PC, dtype=jnp.float64)
    T = p * jnp.sum(PC * PC, axis=-1)

    # Single vectorized Boys evaluation for all orders 0..L.
    Fn = boys_fn_all(L, T)  # shape (L + 1, ...)

    R: Dict[Tuple[int, int, int, int], jnp.ndarray] = {}
    minus_2p = -2.0 * p
    pow_m2p = jnp.ones_like(p)
    for n in range(L + 1):
        R[(0, 0, 0, n)] = pow_m2p * Fn[n]
        if n < L:
            pow_m2p = pow_m2p * minus_2p

    Xpc = PC[..., 0]
    Ypc = PC[..., 1]
    Zpc = PC[..., 2]

    triples = hermite_triples(L)
    for t, u, v in triples:
        s = t + u + v
        if s == 0:
            continue
        max_n = L - s
        if t > 0:
            for n in range(max_n + 1):
                val = Xpc * R[(t - 1, u, v, n + 1)]
                if t > 1:
                    val = val + (t - 1) * R[(t - 2, u, v, n + 1)]
                R[(t, u, v, n)] = val
        elif u > 0:
            for n in range(max_n + 1):
                val = Ypc * R[(0, u - 1, v, n + 1)]
                if u > 1:
                    val = val + (u - 1) * R[(0, u - 2, v, n + 1)]
                R[(0, u, v, n)] = val
        else:
            for n in range(max_n + 1):
                val = Zpc * R[(0, 0, v - 1, n + 1)]
                if v > 1:
                    val = val + (v - 1) * R[(0, 0, v - 2, n + 1)]
                R[(0, 0, v, n)] = val

    return jnp.stack([R[(t, u, v, 0)] for (t, u, v) in triples], axis=-1)


def hermite_r_aux(
    t_max: int,
    u_max: int,
    v_max: int,
    n_max: int,
    p,
    PC,
) -> jnp.ndarray:
    """Compute R_{tuv}^n (Helgaker 9.9.18-9.9.20) for t<=t_max, u<=u_max, v<=v_max, n<=n_max.

    Backward-compatible pure-JAX entry point returning shape
    ``(..., t_max+1, u_max+1, v_max+1, n_max+1)``.
    """
    p = jnp.asarray(p, dtype=jnp.float64)
    PC = jnp.asarray(PC, dtype=jnp.float64)
    L_max = t_max + u_max + v_max + n_max
    T = p * jnp.sum(PC * PC, axis=-1)
    Fn = boys_fn_all(L_max, T)

    R: Dict[Tuple[int, int, int, int], jnp.ndarray] = {}
    minus_2p = -2.0 * p
    pow_m2p = jnp.ones_like(p)
    for n in range(L_max + 1):
        R[(0, 0, 0, n)] = pow_m2p * Fn[n]
        if n < L_max:
            pow_m2p = pow_m2p * minus_2p

    Xpc = PC[..., 0]
    Ypc = PC[..., 1]
    Zpc = PC[..., 2]

    for t in range(t_max):
        for n in range(L_max - t):
            val = Xpc * R[(t, 0, 0, n + 1)]
            if t > 0:
                val = val + t * R[(t - 1, 0, 0, n + 1)]
            R[(t + 1, 0, 0, n)] = val

    for u in range(u_max):
        for t in range(t_max + 1):
            for n in range(L_max - t - u):
                val = Ypc * R[(t, u, 0, n + 1)]
                if u > 0:
                    val = val + u * R[(t, u - 1, 0, n + 1)]
                R[(t, u + 1, 0, n)] = val

    for v in range(v_max):
        for u in range(u_max + 1):
            for t in range(t_max + 1):
                for n in range(L_max - t - u - v):
                    val = Zpc * R[(t, u, v, n + 1)]
                    if v > 0:
                        val = val + v * R[(t, u, v - 1, n + 1)]
                    R[(t, u, v + 1, n)] = val

    out_t = []
    for t in range(t_max + 1):
        out_u = []
        for u in range(u_max + 1):
            out_v = []
            for v in range(v_max + 1):
                out_n = [R[(t, u, v, n)] for n in range(n_max + 1)]
                out_v.append(jnp.stack(out_n, axis=-1))
            out_u.append(jnp.stack(out_v, axis=-2))
        out_t.append(jnp.stack(out_u, axis=-3))
    return jnp.stack(out_t, axis=-4)
