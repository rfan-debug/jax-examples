"""Pure-JAX batched molecular integral engine (Applicative).

Architecture
------------
For a fixed ``BasisSet``, all shell angular momenta, exponents, contraction
coefficients, and atom indices are static topology metadata. Only nuclear /
shell coordinates vary with geometry.

We separate static topology planning (``build_pair_plan``, ``build_quartet_plan``)
from JIT-compiled, vectorized JAX execution:

1. **Shell-pair grouping (1e + ERI bra/ket precomputation)**:
   Canonical shell pairs ``(a, b)`` with ``l_a <= l_b`` are grouped by
   ``(la, lb)`` into flat primitive-pair arrays (zero wasted padding for
   mixed contraction lengths like 6-31G). All 1e integrals (S, T, V, dipole)
   and the 3D Hermite expansion tensors ``H_ab`` are computed per group in
   one vectorized JAX pass.

2. **Shell-quartet grouping (2e ERI)**:
   Canonical shell quartets ``(p_ab, p_cd)`` with ``(la, lb) <= (lc, ld)``
   (optionally Schwarz-screened) are grouped by ``(la, lb, lc, ld)`` and
   evaluated via batched matrix multiplications ``H_ab @ R_mat @ H_cd^T``
   using the precomputed pair tables and exact total order
   ``L = la + lb + lc + ld``. Large batches are chunked with ``jax.lax.scan``
   to bound peak memory.

3. **Direct density-contracted 2e energy (for ``jax.grad``)**:
   Contracts each chunk's primitive-quartet blocks directly against the
   symmetric effective 2-electron density ``P_eff`` (supporting both RHF and
   UHF), avoiding ``O(N^4)`` memory allocation inside reverse-mode AD and
   delivering exact analytic nuclear gradients in a single ``jax.grad`` pass.

FP: Applicative — every primitive pair/quartet and every angular-momentum
group is independent and fully ``jit`` / ``grad`` compatible.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_qc.core.types import BasisSet
from jax_qc.integrals.mcmurchie_davidson import (
    cartesian_components,
    eri_r_index_table,
    hermite_e_dict,
    hermite_e_tensor_3d,
    hermite_r_triples,
    hermite_signs,
    n_cartesian,
)
from jax_qc.integrals.spherical import cart_to_spherical


_ERI_PREFACTOR = 2.0 * (np.pi ** 2.5)


def _n_funcs(l: int, spherical: bool) -> int:
    return (2 * l + 1) if spherical else n_cartesian(l)


def _sph_matrix(l: int, spherical: bool) -> Optional[jnp.ndarray]:
    if not spherical or l == 0:
        return None
    return jnp.asarray(cart_to_spherical(l), dtype=jnp.float64)


# =========================================================================
#  Static topology plans (coordinate-independent)
# =========================================================================


@dataclass(frozen=True)
class PairGroup:
    """All canonical shell pairs (a, b) sharing angular momenta (la, lb), la <= lb."""

    la: int
    lb: int
    n_pairs: int
    n_a: int
    n_b: int
    # Primitive-pair arrays of length P
    alpha: jnp.ndarray       # (P,) float64
    beta: jnp.ndarray        # (P,) float64
    weight: jnp.ndarray      # (P,) float64  (ca * cb)
    shell_a: jnp.ndarray     # (P,) int32
    shell_b: jnp.ndarray     # (P,) int32
    pair_idx: jnp.ndarray    # (P,) int32 in [0, n_pairs)
    # Shell-pair arrays of length n_pairs
    pair_shell_a: np.ndarray  # (n_pairs,) int32
    pair_shell_b: np.ndarray  # (n_pairs,) int32
    out_a_np: np.ndarray      # (n_pairs, n_a) int32 (for fast NumPy plan building)
    out_b_np: np.ndarray      # (n_pairs, n_b) int32
    out_a: jnp.ndarray        # (n_pairs, n_a) int32
    out_b: jnp.ndarray        # (n_pairs, n_b) int32
    offdiag_pairs: jnp.ndarray  # (n_off,) int32 indices into [0, n_pairs) where a != b
    # Primitive slice (start, count) for each local shell pair
    pair_prim_starts: np.ndarray  # (n_pairs,) int32
    pair_prim_counts: np.ndarray  # (n_pairs,) int32


@dataclass(frozen=True)
class PairPlan:
    """Complete static shell-pair plan for a BasisSet."""

    n_basis: int
    n_shells: int
    spherical: bool
    shell_atom_indices: jnp.ndarray  # (n_shells,) int32
    groups: Tuple[PairGroup, ...]
    # Map (min_s, max_s) -> (group_idx, local_pair_idx)
    pair_lookup: Dict[Tuple[int, int], Tuple[int, int]]


@dataclass(frozen=True)
class QuartetGroup:
    """All canonical shell quartets sharing (la, lb, lc, ld) with la<=lb, lc<=ld, (la,lb)<=(lc,ld)."""

    bra_group_idx: int
    ket_group_idx: int
    la: int
    lb: int
    lc: int
    ld: int
    n_a: int
    n_b: int
    n_c: int
    n_d: int
    n_quartets: int
    # Primitive-quartet arrays (length B_raw)
    bra_prim_idx: jnp.ndarray   # (B_raw,) int32 into bra PairGroup primitives
    ket_prim_idx: jnp.ndarray   # (B_raw,) int32 into ket PairGroup primitives
    quartet_idx: jnp.ndarray    # (B_raw,) int32 in [0, n_quartets), non-decreasing
    # Shell-quartet basis indices (length n_quartets)
    out_a: jnp.ndarray          # (n_q, n_a) int32
    out_b: jnp.ndarray          # (n_q, n_b) int32
    out_c: jnp.ndarray          # (n_q, n_c) int32
    out_d: jnp.ndarray          # (n_q, n_d) int32
    multiplicity: jnp.ndarray   # (n_q,) float64 in {1, 2, 4, 8}
    # Index subsets into [0, n_quartets) for the 8 symmetry scatter permutations
    idx_ba_cd: jnp.ndarray
    idx_ab_dc: jnp.ndarray
    idx_ba_dc: jnp.ndarray
    idx_cd_ab: jnp.ndarray
    idx_cd_ba: jnp.ndarray
    idx_dc_ab: jnp.ndarray
    idx_dc_ba: jnp.ndarray


@dataclass(frozen=True)
class QuartetPlan:
    """Complete static shell-quartet plan for 2-electron integrals."""

    pair_plan: PairPlan
    groups: Tuple[QuartetGroup, ...]


def build_pair_plan(basis: BasisSet, spherical: Optional[bool] = None) -> PairPlan:
    """Build static shell-pair groupings from ``basis`` (coordinate-independent)."""
    sph = bool(basis.spherical) if spherical is None else bool(spherical)
    shells = basis.shells
    n_shells = len(shells)

    # Basis-function index slices per shell for the requested representation.
    offsets = [0]
    for sh in shells:
        offsets.append(offsets[-1] + _n_funcs(int(sh.angular_momentum), sph))
    n_basis = offsets[-1]

    shell_atom_indices = jnp.asarray(
        [int(sh.atom_index) for sh in shells], dtype=jnp.int32
    )

    # Pre-extract numpy copies of exponents & coefficients once.
    exps_list = [np.asarray(sh.exponents, dtype=np.float64) for sh in shells]
    coeffs_list = [np.asarray(sh.coefficients, dtype=np.float64) for sh in shells]
    l_list = [int(sh.angular_momentum) for sh in shells]

    # Collect canonical pairs (a, b) with l_a <= l_b grouped by (l_a, l_b).
    grouped_pairs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for i in range(n_shells):
        for j in range(i, n_shells):
            li, lj = l_list[i], l_list[j]
            if li <= lj:
                a, b, la, lb = i, j, li, lj
            else:
                a, b, la, lb = j, i, lj, li
            grouped_pairs.setdefault((la, lb), []).append((a, b))

    groups: List[PairGroup] = []
    pair_lookup: Dict[Tuple[int, int], Tuple[int, int]] = {}

    for group_idx, (la, lb) in enumerate(sorted(grouped_pairs.keys())):
        pairs = grouped_pairs[(la, lb)]
        n_pairs = len(pairs)
        na = _n_funcs(la, sph)
        nb = _n_funcs(lb, sph)

        alpha_chunks: List[np.ndarray] = []
        beta_chunks: List[np.ndarray] = []
        weight_chunks: List[np.ndarray] = []
        sa_chunks: List[np.ndarray] = []
        sb_chunks: List[np.ndarray] = []
        pidx_chunks: List[np.ndarray] = []

        pair_sa = np.empty(n_pairs, dtype=np.int32)
        pair_sb = np.empty(n_pairs, dtype=np.int32)
        out_a = np.empty((n_pairs, na), dtype=np.int32)
        out_b = np.empty((n_pairs, nb), dtype=np.int32)
        offdiag: List[int] = []
        prim_starts = np.empty(n_pairs, dtype=np.int32)
        prim_counts = np.empty(n_pairs, dtype=np.int32)

        cursor = 0
        for local_idx, (a, b) in enumerate(pairs):
            key = (a, b) if a <= b else (b, a)
            pair_lookup[key] = (group_idx, local_idx)

            pair_sa[local_idx] = a
            pair_sb[local_idx] = b
            out_a[local_idx] = np.arange(offsets[a], offsets[a + 1], dtype=np.int32)
            out_b[local_idx] = np.arange(offsets[b], offsets[b + 1], dtype=np.int32)
            if a != b:
                offdiag.append(local_idx)

            ea, eb = exps_list[a], exps_list[b]
            ca, cb = coeffs_list[a], coeffs_list[b]
            ka, kb = len(ea), len(eb)
            n_prims = ka * kb

            prim_starts[local_idx] = cursor
            prim_counts[local_idx] = n_prims
            cursor += n_prims

            alpha_chunks.append(np.repeat(ea, kb))
            beta_chunks.append(np.tile(eb, ka))
            weight_chunks.append(np.outer(ca, cb).ravel())
            sa_chunks.append(np.full(n_prims, a, dtype=np.int32))
            sb_chunks.append(np.full(n_prims, b, dtype=np.int32))
            pidx_chunks.append(np.full(n_prims, local_idx, dtype=np.int32))

        groups.append(
            PairGroup(
                la=la,
                lb=lb,
                n_pairs=n_pairs,
                n_a=na,
                n_b=nb,
                alpha=jnp.asarray(np.concatenate(alpha_chunks), dtype=jnp.float64),
                beta=jnp.asarray(np.concatenate(beta_chunks), dtype=jnp.float64),
                weight=jnp.asarray(np.concatenate(weight_chunks), dtype=jnp.float64),
                shell_a=jnp.asarray(np.concatenate(sa_chunks), dtype=jnp.int32),
                shell_b=jnp.asarray(np.concatenate(sb_chunks), dtype=jnp.int32),
                pair_idx=jnp.asarray(np.concatenate(pidx_chunks), dtype=jnp.int32),
                pair_shell_a=pair_sa,
                pair_shell_b=pair_sb,
                out_a_np=out_a,
                out_b_np=out_b,
                out_a=jnp.asarray(out_a, dtype=jnp.int32),
                out_b=jnp.asarray(out_b, dtype=jnp.int32),
                offdiag_pairs=jnp.asarray(offdiag, dtype=jnp.int32),
                pair_prim_starts=prim_starts,
                pair_prim_counts=prim_counts,
            )
        )

    return PairPlan(
        n_basis=n_basis,
        n_shells=n_shells,
        spherical=sph,
        shell_atom_indices=shell_atom_indices,
        groups=tuple(groups),
        pair_lookup=pair_lookup,
    )


def build_quartet_plan(
    basis: BasisSet,
    pair_plan: Optional[PairPlan] = None,
    Q_bounds: Optional[np.ndarray] = None,
    schwarz_threshold: float = 0.0,
    spherical: Optional[bool] = None,
) -> QuartetPlan:
    """Build static shell-quartet groupings (with optional Schwarz screening)."""
    if pair_plan is None:
        pair_plan = build_pair_plan(basis, spherical=spherical)

    p_groups = pair_plan.groups
    n_pg = len(p_groups)
    use_screen = Q_bounds is not None and schwarz_threshold > 0.0

    q_groups: List[QuartetGroup] = []

    for g_bra in range(n_pg):
        pg_bra = p_groups[g_bra]
        for g_ket in range(g_bra, n_pg):
            pg_ket = p_groups[g_ket]

            bra_local_list: List[int] = []
            ket_local_list: List[int] = []

            for p_ab in range(pg_bra.n_pairs):
                a = int(pg_bra.pair_shell_a[p_ab])
                b = int(pg_bra.pair_shell_b[p_ab])
                q_ab = float(Q_bounds[a, b]) if use_screen else 0.0
                start_cd = p_ab if g_bra == g_ket else 0
                for p_cd in range(start_cd, pg_ket.n_pairs):
                    if use_screen:
                        c = int(pg_ket.pair_shell_a[p_cd])
                        d = int(pg_ket.pair_shell_b[p_cd])
                        if q_ab * float(Q_bounds[c, d]) < schwarz_threshold:
                            continue
                    bra_local_list.append(p_ab)
                    ket_local_list.append(p_cd)

            n_q = len(bra_local_list)
            if n_q == 0:
                continue

            bra_arr = np.array(bra_local_list, dtype=np.int32)
            ket_arr = np.array(ket_local_list, dtype=np.int32)

            # Build primitive quartet indices referencing bra/ket pair arrays.
            bra_pidx_chunks: List[np.ndarray] = []
            ket_pidx_chunks: List[np.ndarray] = []
            qidx_chunks: List[np.ndarray] = []

            idx_ba_cd: List[int] = []
            idx_ab_dc: List[int] = []
            idx_ba_dc: List[int] = []
            idx_cd_ab: List[int] = []
            idx_cd_ba: List[int] = []
            idx_dc_ab: List[int] = []
            idx_dc_ba: List[int] = []
            mult = np.empty(n_q, dtype=np.float64)

            for q in range(n_q):
                p_ab = int(bra_arr[q])
                p_cd = int(ket_arr[q])
                a = int(pg_bra.pair_shell_a[p_ab])
                b = int(pg_bra.pair_shell_b[p_ab])
                c = int(pg_ket.pair_shell_a[p_cd])
                d = int(pg_ket.pair_shell_b[p_cd])

                ab_diff = a != b
                cd_diff = c != d
                pair_diff = not (g_bra == g_ket and p_ab == p_cd)

                mult[q] = (2.0 if ab_diff else 1.0) * (2.0 if cd_diff else 1.0) * (2.0 if pair_diff else 1.0)
                if ab_diff:
                    idx_ba_cd.append(q)
                if cd_diff:
                    idx_ab_dc.append(q)
                if ab_diff and cd_diff:
                    idx_ba_dc.append(q)
                if pair_diff:
                    idx_cd_ab.append(q)
                    if ab_diff:
                        idx_cd_ba.append(q)
                    if cd_diff:
                        idx_dc_ab.append(q)
                    if ab_diff and cd_diff:
                        idx_dc_ba.append(q)

                s_ab = int(pg_bra.pair_prim_starts[p_ab])
                n_ab = int(pg_bra.pair_prim_counts[p_ab])
                s_cd = int(pg_ket.pair_prim_starts[p_cd])
                n_cd = int(pg_ket.pair_prim_counts[p_cd])

                ab_prims = np.arange(s_ab, s_ab + n_ab, dtype=np.int32)
                cd_prims = np.arange(s_cd, s_cd + n_cd, dtype=np.int32)
                bra_pidx_chunks.append(np.repeat(ab_prims, n_cd))
                ket_pidx_chunks.append(np.tile(cd_prims, n_ab))
                qidx_chunks.append(np.full(n_ab * n_cd, q, dtype=np.int32))

            out_a = jnp.asarray(pg_bra.out_a_np[bra_arr], dtype=jnp.int32)
            out_b = jnp.asarray(pg_bra.out_b_np[bra_arr], dtype=jnp.int32)
            out_c = jnp.asarray(pg_ket.out_a_np[ket_arr], dtype=jnp.int32)
            out_d = jnp.asarray(pg_ket.out_b_np[ket_arr], dtype=jnp.int32)

            q_groups.append(
                QuartetGroup(
                    bra_group_idx=g_bra,
                    ket_group_idx=g_ket,
                    la=pg_bra.la,
                    lb=pg_bra.lb,
                    lc=pg_ket.la,
                    ld=pg_ket.lb,
                    n_a=pg_bra.n_a,
                    n_b=pg_bra.n_b,
                    n_c=pg_ket.n_a,
                    n_d=pg_ket.n_b,
                    n_quartets=n_q,
                    bra_prim_idx=jnp.asarray(np.concatenate(bra_pidx_chunks), dtype=jnp.int32),
                    ket_prim_idx=jnp.asarray(np.concatenate(ket_pidx_chunks), dtype=jnp.int32),
                    quartet_idx=jnp.asarray(np.concatenate(qidx_chunks), dtype=jnp.int32),
                    out_a=out_a,
                    out_b=out_b,
                    out_c=out_c,
                    out_d=out_d,
                    multiplicity=jnp.asarray(mult, dtype=jnp.float64),
                    idx_ba_cd=jnp.asarray(idx_ba_cd, dtype=jnp.int32),
                    idx_ab_dc=jnp.asarray(idx_ab_dc, dtype=jnp.int32),
                    idx_ba_dc=jnp.asarray(idx_ba_dc, dtype=jnp.int32),
                    idx_cd_ab=jnp.asarray(idx_cd_ab, dtype=jnp.int32),
                    idx_cd_ba=jnp.asarray(idx_cd_ba, dtype=jnp.int32),
                    idx_dc_ab=jnp.asarray(idx_dc_ab, dtype=jnp.int32),
                    idx_dc_ba=jnp.asarray(idx_dc_ba, dtype=jnp.int32),
                )
            )

    return QuartetPlan(pair_plan=pair_plan, groups=tuple(q_groups))


# =========================================================================
#  JIT-compiled 1-electron primitive & group kernels
# =========================================================================


def _apply_spherical_2d(block: jnp.ndarray, la: int, lb: int, spherical: bool) -> jnp.ndarray:
    """Transform trailing (nc_a, nc_b) dims to spherical harmonics when requested."""
    if not spherical or (la == 0 and lb == 0):
        return block
    Ca = jnp.asarray(cart_to_spherical(la), dtype=jnp.float64)
    Cb = jnp.asarray(cart_to_spherical(lb), dtype=jnp.float64)
    return jnp.einsum("Ii,Jj,...ij->...IJ", Ca, Cb, block)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _overlap_group_kernel(
    la: int,
    lb: int,
    spherical: bool,
    n_pairs: int,
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
    weight: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    pair_idx: jnp.ndarray,
) -> jnp.ndarray:
    """Contracted overlap blocks of shape ``(n_pairs, n_a, n_b)``."""
    p = alpha + beta
    mu = alpha * beta / p
    diff = A - B
    AB2 = jnp.sum(diff * diff, axis=-1)
    prefac = weight * jnp.exp(-mu * AB2) * ((jnp.pi / p) ** 1.5)
    P = (alpha[:, None] * A + beta[:, None] * B) / p[:, None]
    PA = P - A
    PB = P - B

    Ex = hermite_e_dict(la, lb, PA[:, 0], PB[:, 0], p)
    Ey = hermite_e_dict(la, lb, PA[:, 1], PB[:, 1], p)
    Ez = hermite_e_dict(la, lb, PA[:, 2], PB[:, 2], p)

    comps_a = cartesian_components(la)
    comps_b = cartesian_components(lb)
    rows = []
    for ax, ay, az in comps_a:
        cols = []
        for bx, by, bz in comps_b:
            cols.append(prefac * Ex[(ax, bx, 0)] * Ey[(ay, by, 0)] * Ez[(az, bz, 0)])
        rows.append(jnp.stack(cols, axis=-1))
    prim_blocks = jnp.stack(rows, axis=-2)  # (P, nc_a, nc_b)
    blocks = jax.ops.segment_sum(prim_blocks, pair_idx, num_segments=n_pairs, indices_are_sorted=True)
    return _apply_spherical_2d(blocks, la, lb, spherical)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _kinetic_group_kernel(
    la: int,
    lb: int,
    spherical: bool,
    n_pairs: int,
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
    weight: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    pair_idx: jnp.ndarray,
) -> jnp.ndarray:
    """Contracted kinetic blocks of shape ``(n_pairs, n_a, n_b)`` (computes E once per axis)."""
    p = alpha + beta
    mu = alpha * beta / p
    diff = A - B
    AB2 = jnp.sum(diff * diff, axis=-1)
    prefac = weight * jnp.exp(-mu * AB2) * ((jnp.pi / p) ** 1.5)
    P = (alpha[:, None] * A + beta[:, None] * B) / p[:, None]
    PA = P - A
    PB = P - B

    Ex = hermite_e_dict(la + 1, lb + 1, PA[:, 0], PB[:, 0], p)
    Ey = hermite_e_dict(la + 1, lb + 1, PA[:, 1], PB[:, 1], p)
    Ez = hermite_e_dict(la + 1, lb + 1, PA[:, 2], PB[:, 2], p)

    def _kin_1d(E_axis, i: int, j: int) -> jnp.ndarray:
        val = 4.0 * alpha * beta * E_axis[(i + 1, j + 1, 0)]
        if i > 0 and j > 0:
            val = val + (i * j) * E_axis[(i - 1, j - 1, 0)]
        if j > 0:
            val = val - (2.0 * j) * alpha * E_axis[(i + 1, j - 1, 0)]
        if i > 0:
            val = val - (2.0 * i) * beta * E_axis[(i - 1, j + 1, 0)]
        return 0.5 * val

    Tx = {(i, j): _kin_1d(Ex, i, j) for i in range(la + 1) for j in range(lb + 1)}
    Ty = {(i, j): _kin_1d(Ey, i, j) for i in range(la + 1) for j in range(lb + 1)}
    Tz = {(i, j): _kin_1d(Ez, i, j) for i in range(la + 1) for j in range(lb + 1)}

    comps_a = cartesian_components(la)
    comps_b = cartesian_components(lb)
    rows = []
    for ax, ay, az in comps_a:
        cols = []
        for bx, by, bz in comps_b:
            sx, sy, sz = Ex[(ax, bx, 0)], Ey[(ay, by, 0)], Ez[(az, bz, 0)]
            val = Tx[(ax, bx)] * sy * sz + sx * Ty[(ay, by)] * sz + sx * sy * Tz[(az, bz)]
            cols.append(prefac * val)
        rows.append(jnp.stack(cols, axis=-1))
    prim_blocks = jnp.stack(rows, axis=-2)
    blocks = jax.ops.segment_sum(prim_blocks, pair_idx, num_segments=n_pairs, indices_are_sorted=True)
    return _apply_spherical_2d(blocks, la, lb, spherical)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _dipole_group_kernel(
    la: int,
    lb: int,
    spherical: bool,
    n_pairs: int,
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
    weight: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    pair_idx: jnp.ndarray,
) -> jnp.ndarray:
    """Exact analytic dipole integral blocks ``<a|r_k|b>`` of shape ``(3, n_pairs, n_a, n_b)``.

    Uses the exact 1D Hermite identity (without K_AB):
        <x_A^i | x | x_B^j> = sqrt(pi / p) * (E_{ij}^1 + P_x * E_{ij}^0).
    """
    p = alpha + beta
    mu = alpha * beta / p
    diff = A - B
    AB2 = jnp.sum(diff * diff, axis=-1)
    prefac = weight * jnp.exp(-mu * AB2) * ((jnp.pi / p) ** 1.5)
    P = (alpha[:, None] * A + beta[:, None] * B) / p[:, None]
    PA = P - A
    PB = P - B
    zeros = jnp.zeros_like(p)

    Ex = hermite_e_dict(la, lb, PA[:, 0], PB[:, 0], p)
    Ey = hermite_e_dict(la, lb, PA[:, 1], PB[:, 1], p)
    Ez = hermite_e_dict(la, lb, PA[:, 2], PB[:, 2], p)

    Px, Py, Pz = P[:, 0], P[:, 1], P[:, 2]
    Dx = {(i, j): Ex.get((i, j, 1), zeros) + Px * Ex[(i, j, 0)] for i in range(la + 1) for j in range(lb + 1)}
    Dy = {(i, j): Ey.get((i, j, 1), zeros) + Py * Ey[(i, j, 0)] for i in range(la + 1) for j in range(lb + 1)}
    Dz = {(i, j): Ez.get((i, j, 1), zeros) + Pz * Ez[(i, j, 0)] for i in range(la + 1) for j in range(lb + 1)}

    comps_a = cartesian_components(la)
    comps_b = cartesian_components(lb)
    mx_rows, my_rows, mz_rows = [], [], []
    for ax, ay, az in comps_a:
        mx_cols, my_cols, mz_cols = [], [], []
        for bx, by, bz in comps_b:
            sx, sy, sz = Ex[(ax, bx, 0)], Ey[(ay, by, 0)], Ez[(az, bz, 0)]
            mx_cols.append(prefac * Dx[(ax, bx)] * sy * sz)
            my_cols.append(prefac * sx * Dy[(ay, by)] * sz)
            mz_cols.append(prefac * sx * sy * Dz[(az, bz)])
        mx_rows.append(jnp.stack(mx_cols, axis=-1))
        my_rows.append(jnp.stack(my_cols, axis=-1))
        mz_rows.append(jnp.stack(mz_cols, axis=-1))

    prim_mx = jnp.stack(mx_rows, axis=-2)
    prim_my = jnp.stack(my_rows, axis=-2)
    prim_mz = jnp.stack(mz_rows, axis=-2)
    prim_all = jnp.stack([prim_mx, prim_my, prim_mz], axis=1)  # (P, 3, nc_a, nc_b)

    blocks = jax.ops.segment_sum(prim_all, pair_idx, num_segments=n_pairs, indices_are_sorted=True)
    blocks = jnp.swapaxes(blocks, 0, 1)  # (3, n_pairs, nc_a, nc_b)
    return _apply_spherical_2d(blocks, la, lb, spherical)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _nuclear_group_kernel(
    la: int,
    lb: int,
    spherical: bool,
    n_pairs: int,
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
    weight: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    pair_idx: jnp.ndarray,
    nuc_coords: jnp.ndarray,
    nuc_charges: jnp.ndarray,
) -> jnp.ndarray:
    """Contracted nuclear attraction blocks of shape ``(n_pairs, n_a, n_b)``."""
    H_ab, p, P, K_ab = hermite_e_tensor_3d(la, lb, alpha, beta, A, B)  # (P, nc_a, nc_b, n_H)
    PC = P[:, None, :] - nuc_coords[None, :, :]  # (P, n_nuc, 3)
    R = hermite_r_triples(la + lb, p[:, None], PC)  # (P, n_nuc, n_H)
    R_weighted = jnp.einsum("c,pcm->pm", -nuc_charges, R)  # (P, n_H)
    prefac = weight * (2.0 * jnp.pi / p) * K_ab  # (P,)
    prim_blocks = jnp.einsum("p,pijm,pm->pij", prefac, H_ab, R_weighted)
    blocks = jax.ops.segment_sum(prim_blocks, pair_idx, num_segments=n_pairs, indices_are_sorted=True)
    return _apply_spherical_2d(blocks, la, lb, spherical)


def _scatter_symmetric_1e(plan: PairPlan, group_blocks: List[jnp.ndarray]) -> jnp.ndarray:
    """Scatter canonical pair blocks into an (n_basis, n_basis) symmetric matrix."""
    M = jnp.zeros((plan.n_basis, plan.n_basis), dtype=jnp.float64)
    for grp, blocks in zip(plan.groups, group_blocks):
        M = M.at[grp.out_a[:, :, None], grp.out_b[:, None, :]].set(blocks)
        if grp.offdiag_pairs.shape[0] > 0:
            off = grp.offdiag_pairs
            oa = grp.out_a[off]
            ob = grp.out_b[off]
            M = M.at[ob[:, :, None], oa[:, None, :]].set(jnp.swapaxes(blocks[off], 1, 2))
    return M


def compute_overlap_from_centers(shell_centers: jnp.ndarray, plan: PairPlan) -> jnp.ndarray:
    """Compute overlap matrix S (n_basis, n_basis) from shell centers (pure JAX)."""
    blocks = []
    for grp in plan.groups:
        A = shell_centers[grp.shell_a]
        B = shell_centers[grp.shell_b]
        blk = _overlap_group_kernel(
            grp.la, grp.lb, plan.spherical, grp.n_pairs,
            grp.alpha, grp.beta, grp.weight, A, B, grp.pair_idx,
        )
        blocks.append(blk)
    return _scatter_symmetric_1e(plan, blocks)


def compute_kinetic_from_centers(shell_centers: jnp.ndarray, plan: PairPlan) -> jnp.ndarray:
    """Compute kinetic matrix T (n_basis, n_basis) from shell centers (pure JAX)."""
    blocks = []
    for grp in plan.groups:
        A = shell_centers[grp.shell_a]
        B = shell_centers[grp.shell_b]
        blk = _kinetic_group_kernel(
            grp.la, grp.lb, plan.spherical, grp.n_pairs,
            grp.alpha, grp.beta, grp.weight, A, B, grp.pair_idx,
        )
        blocks.append(blk)
    return _scatter_symmetric_1e(plan, blocks)


def compute_nuclear_from_centers(
    shell_centers: jnp.ndarray,
    nuc_coords: jnp.ndarray,
    nuc_charges: jnp.ndarray,
    plan: PairPlan,
) -> jnp.ndarray:
    """Compute nuclear attraction matrix V (n_basis, n_basis) (pure JAX)."""
    nuc_coords = jnp.asarray(nuc_coords, dtype=jnp.float64)
    nuc_charges = jnp.asarray(nuc_charges, dtype=jnp.float64)
    blocks = []
    for grp in plan.groups:
        A = shell_centers[grp.shell_a]
        B = shell_centers[grp.shell_b]
        blk = _nuclear_group_kernel(
            grp.la, grp.lb, plan.spherical, grp.n_pairs,
            grp.alpha, grp.beta, grp.weight, A, B, grp.pair_idx,
            nuc_coords, nuc_charges,
        )
        blocks.append(blk)
    return _scatter_symmetric_1e(plan, blocks)


def compute_dipole_from_centers(shell_centers: jnp.ndarray, plan: PairPlan) -> jnp.ndarray:
    """Compute exact analytic dipole matrices (3, n_basis, n_basis) (pure JAX)."""
    M = jnp.zeros((3, plan.n_basis, plan.n_basis), dtype=jnp.float64)
    for grp in plan.groups:
        A = shell_centers[grp.shell_a]
        B = shell_centers[grp.shell_b]
        blocks = _dipole_group_kernel(
            grp.la, grp.lb, plan.spherical, grp.n_pairs,
            grp.alpha, grp.beta, grp.weight, A, B, grp.pair_idx,
        )  # (3, n_pairs, n_a, n_b)
        M = M.at[:, grp.out_a[:, :, None], grp.out_b[:, None, :]].set(blocks)
        if grp.offdiag_pairs.shape[0] > 0:
            off = grp.offdiag_pairs
            oa = grp.out_a[off]
            ob = grp.out_b[off]
            M = M.at[:, ob[:, :, None], oa[:, None, :]].set(
                jnp.swapaxes(blocks[:, off], 2, 3)
            )
    return M


@jax.jit
def compute_nuclear_repulsion_jax(coords: jnp.ndarray, atomic_numbers: jnp.ndarray) -> jnp.ndarray:
    """Differentiable nuclear repulsion energy E_nuc = sum_{A<B} Z_A Z_B / |R_A - R_B|.

    Safe under ``jax.grad`` and ``jax.hessian``: diagonal entries ``A == B`` are
    masked before ``sqrt`` so no ``sqrt(0)`` NaN gradients can leak.
    """
    coords = jnp.asarray(coords, dtype=jnp.float64)
    Z = jnp.asarray(atomic_numbers, dtype=jnp.float64)
    n = Z.shape[0]
    if n < 2:
        return jnp.float64(0.0)
    diff = coords[:, None, :] - coords[None, :, :]  # (n, n, 3)
    dist2 = jnp.sum(diff * diff, axis=-1)
    triu_mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
    safe_dist2 = jnp.where(triu_mask, dist2, 1.0)
    inv_r = jnp.where(triu_mask, 1.0 / jnp.sqrt(safe_dist2), 0.0)
    ZZ = Z[:, None] * Z[None, :]
    return jnp.sum(ZZ * inv_r)


# =========================================================================
#  JIT-compiled 2-electron pair-prep & quartet kernels
# =========================================================================


@partial(jax.jit, static_argnums=(0, 1, 2))
def _prepare_eri_pair_table(
    la: int,
    lb: int,
    spherical: bool,
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
    weight: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Precompute O(N_prim^2) pair data for ERI evaluation.

    Returns:
        H_weighted: ``(P, n_a * n_b, n_H(la+lb))`` with ``weight * K_ab`` and
                    optional spherical transform already folded in.
        p:          ``(P,)`` combined exponents.
        P_center:   ``(P, 3)`` Gaussian product centers.
    """
    H_ab, p, P_center, K_ab = hermite_e_tensor_3d(la, lb, alpha, beta, A, B)
    if spherical and (la > 0 or lb > 0):
        Ca = jnp.asarray(cart_to_spherical(la), dtype=jnp.float64)
        Cb = jnp.asarray(cart_to_spherical(lb), dtype=jnp.float64)
        H_ab = jnp.einsum("Ii,Jj,pijm->pIJm", Ca, Cb, H_ab)
    P_len, na, nb, n_h = H_ab.shape
    scale = (weight * K_ab)[:, None, None]
    H_weighted = scale * H_ab.reshape(P_len, na * nb, n_h)
    return H_weighted, p, P_center


def _chunk_size_for_L(L_tot: int) -> int:
    """Choose primitive-quartet chunk size to keep peak memory small."""
    if L_tot >= 6:
        return 1024
    if L_tot >= 4:
        return 2048
    return 4096


def _eri_primitive_chunk(
    L_ab: int,
    L_cd: int,
    H_bra_chunk: jnp.ndarray,   # (C, n_ab, n_H_ab)
    p_bra_chunk: jnp.ndarray,   # (C,)
    P_bra_chunk: jnp.ndarray,   # (C, 3)
    H_ket_chunk: jnp.ndarray,   # (C, n_cd, n_H_cd)  (signs already applied)
    p_ket_chunk: jnp.ndarray,   # (C,)
    Q_ket_chunk: jnp.ndarray,   # (C, 3)
) -> jnp.ndarray:
    """Evaluate a chunk of primitive ERI blocks of shape ``(C, n_ab, n_cd)``."""
    L_tot = L_ab + L_cd
    pq_sum = p_bra_chunk + p_ket_chunk
    rho = (p_bra_chunk * p_ket_chunk) / pq_sum
    PQ = P_bra_chunk - Q_ket_chunk
    R_flat = hermite_r_triples(L_tot, rho, PQ)  # (C, n_H_tot)
    r_table = jnp.asarray(eri_r_index_table(L_ab, L_cd), dtype=jnp.int32)
    R_mat = R_flat[:, r_table]  # (C, n_H_ab, n_H_cd)
    prefac = _ERI_PREFACTOR / (p_bra_chunk * p_ket_chunk * jnp.sqrt(pq_sum))
    tmp = jnp.einsum("cim,cmn->cin", H_bra_chunk, R_mat)
    return prefac[:, None, None] * jnp.einsum("cin,cjn->cij", tmp, H_ket_chunk)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6, 7))
def _eri_group_direct_kernel(
    L_ab: int,
    L_cd: int,
    n_a: int,
    n_b: int,
    n_c: int,
    n_d: int,
    n_q: int,
    chunk_size: int,
    H_bra: jnp.ndarray,
    p_bra: jnp.ndarray,
    P_bra: jnp.ndarray,
    H_ket: jnp.ndarray,
    p_ket: jnp.ndarray,
    Q_ket: jnp.ndarray,
    bra_idx: jnp.ndarray,
    ket_idx: jnp.ndarray,
    q_idx: jnp.ndarray,
) -> jnp.ndarray:
    """Contracted ERI blocks ``(n_q, n_a, n_b, n_c, n_d)`` via chunked scan."""
    signs = jnp.asarray(hermite_signs(L_cd), dtype=jnp.float64)
    H_ket_signed = H_ket * signs[None, None, :]

    B_raw = bra_idx.shape[0]
    if B_raw <= chunk_size:
        prim_eri = _eri_primitive_chunk(
            L_ab, L_cd,
            H_bra[bra_idx], p_bra[bra_idx], P_bra[bra_idx],
            H_ket_signed[ket_idx], p_ket[ket_idx], Q_ket[ket_idx],
        )
        blocks = jax.ops.segment_sum(prim_eri, q_idx, num_segments=n_q, indices_are_sorted=True)
        return blocks.reshape(n_q, n_a, n_b, n_c, n_d)

    n_chunks = (B_raw + chunk_size - 1) // chunk_size
    B_pad = n_chunks * chunk_size
    pad = B_pad - B_raw

    if pad > 0:
        bra_pad = jnp.pad(bra_idx, (0, pad), constant_values=0)
        ket_pad = jnp.pad(ket_idx, (0, pad), constant_values=0)
        q_pad = jnp.pad(q_idx, (0, pad), constant_values=n_q - 1)
        valid = jnp.concatenate([jnp.ones(B_raw, dtype=jnp.float64), jnp.zeros(pad, dtype=jnp.float64)])
    else:
        bra_pad, ket_pad, q_pad = bra_idx, ket_idx, q_idx
        valid = jnp.ones(B_pad, dtype=jnp.float64)

    bra_chunks = bra_pad.reshape(n_chunks, chunk_size)
    ket_chunks = ket_pad.reshape(n_chunks, chunk_size)
    q_chunks = q_pad.reshape(n_chunks, chunk_size)
    valid_chunks = valid.reshape(n_chunks, chunk_size)

    def _scan_body(acc, inputs):
        bi, ki, qi, vm = inputs
        prim_eri = _eri_primitive_chunk(
            L_ab, L_cd,
            H_bra[bi], p_bra[bi], P_bra[bi],
            H_ket_signed[ki], p_ket[ki], Q_ket[ki],
        )
        prim_eri = prim_eri * vm[:, None, None]
        acc = acc + jax.ops.segment_sum(prim_eri, qi, num_segments=n_q)
        return acc, None

    init = jnp.zeros((n_q, n_a * n_b, n_c * n_d), dtype=jnp.float64)
    blocks, _ = jax.lax.scan(_scan_body, init, (bra_chunks, ket_chunks, q_chunks, valid_chunks))
    return blocks.reshape(n_q, n_a, n_b, n_c, n_d)


@jax.jit
def _scatter_eri_8fold_jit(
    eri: jnp.ndarray,
    blocks: jnp.ndarray,
    out_a: jnp.ndarray,
    out_b: jnp.ndarray,
    out_c: jnp.ndarray,
    out_d: jnp.ndarray,
    idx_ba_cd: jnp.ndarray,
    idx_ab_dc: jnp.ndarray,
    idx_ba_dc: jnp.ndarray,
    idx_cd_ab: jnp.ndarray,
    idx_cd_ba: jnp.ndarray,
    idx_dc_ab: jnp.ndarray,
    idx_dc_ba: jnp.ndarray,
) -> jnp.ndarray:
    """JIT-compiled vectorized 8-fold symmetric scatter of canonical quartet blocks."""
    eri = eri.at[
        out_a[:, :, None, None, None],
        out_b[:, None, :, None, None],
        out_c[:, None, None, :, None],
        out_d[:, None, None, None, :],
    ].set(blocks)

    if idx_ba_cd.shape[0] > 0:
        eri = eri.at[
            out_b[idx_ba_cd][:, :, None, None, None],
            out_a[idx_ba_cd][:, None, :, None, None],
            out_c[idx_ba_cd][:, None, None, :, None],
            out_d[idx_ba_cd][:, None, None, None, :],
        ].set(jnp.transpose(blocks[idx_ba_cd], (0, 2, 1, 3, 4)))

    if idx_ab_dc.shape[0] > 0:
        eri = eri.at[
            out_a[idx_ab_dc][:, :, None, None, None],
            out_b[idx_ab_dc][:, None, :, None, None],
            out_d[idx_ab_dc][:, None, None, :, None],
            out_c[idx_ab_dc][:, None, None, None, :],
        ].set(jnp.transpose(blocks[idx_ab_dc], (0, 1, 2, 4, 3)))

    if idx_ba_dc.shape[0] > 0:
        eri = eri.at[
            out_b[idx_ba_dc][:, :, None, None, None],
            out_a[idx_ba_dc][:, None, :, None, None],
            out_d[idx_ba_dc][:, None, None, :, None],
            out_c[idx_ba_dc][:, None, None, None, :],
        ].set(jnp.transpose(blocks[idx_ba_dc], (0, 2, 1, 4, 3)))

    if idx_cd_ab.shape[0] > 0:
        eri = eri.at[
            out_c[idx_cd_ab][:, :, None, None, None],
            out_d[idx_cd_ab][:, None, :, None, None],
            out_a[idx_cd_ab][:, None, None, :, None],
            out_b[idx_cd_ab][:, None, None, None, :],
        ].set(jnp.transpose(blocks[idx_cd_ab], (0, 3, 4, 1, 2)))

    if idx_cd_ba.shape[0] > 0:
        eri = eri.at[
            out_c[idx_cd_ba][:, :, None, None, None],
            out_d[idx_cd_ba][:, None, :, None, None],
            out_b[idx_cd_ba][:, None, None, :, None],
            out_a[idx_cd_ba][:, None, None, None, :],
        ].set(jnp.transpose(blocks[idx_cd_ba], (0, 3, 4, 2, 1)))

    if idx_dc_ab.shape[0] > 0:
        eri = eri.at[
            out_d[idx_dc_ab][:, :, None, None, None],
            out_c[idx_dc_ab][:, None, :, None, None],
            out_a[idx_dc_ab][:, None, None, :, None],
            out_b[idx_dc_ab][:, None, None, None, :],
        ].set(jnp.transpose(blocks[idx_dc_ab], (0, 4, 3, 1, 2)))

    if idx_dc_ba.shape[0] > 0:
        eri = eri.at[
            out_d[idx_dc_ba][:, :, None, None, None],
            out_c[idx_dc_ba][:, None, :, None, None],
            out_b[idx_dc_ba][:, None, None, :, None],
            out_a[idx_dc_ba][:, None, None, None, :],
        ].set(jnp.transpose(blocks[idx_dc_ba], (0, 4, 3, 2, 1)))

    return eri


def _scatter_eri_8fold(
    eri: jnp.ndarray,
    qg: QuartetGroup,
    blocks: jnp.ndarray,
) -> jnp.ndarray:
    """Vectorized 8-fold symmetric scatter of canonical quartet blocks into ERI."""
    return _scatter_eri_8fold_jit(
        eri, blocks,
        qg.out_a, qg.out_b, qg.out_c, qg.out_d,
        qg.idx_ba_cd, qg.idx_ab_dc, qg.idx_ba_dc,
        qg.idx_cd_ab, qg.idx_cd_ba, qg.idx_dc_ab, qg.idx_dc_ba,
    )


def _build_all_pair_tables(
    shell_centers: jnp.ndarray,
    pair_plan: PairPlan,
) -> List[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Precompute ERI pair tables for every PairGroup."""
    tables = []
    for pg in pair_plan.groups:
        A = shell_centers[pg.shell_a]
        B = shell_centers[pg.shell_b]
        tables.append(
            _prepare_eri_pair_table(
                pg.la, pg.lb, pair_plan.spherical,
                pg.alpha, pg.beta, pg.weight, A, B,
            )
        )
    return tables


def compute_eri_from_centers(shell_centers: jnp.ndarray, qplan: QuartetPlan) -> jnp.ndarray:
    """Compute the dense 4-index ERI tensor (n_basis, n_basis, n_basis, n_basis) in pure JAX."""
    pair_plan = qplan.pair_plan
    n = pair_plan.n_basis
    pair_tables = _build_all_pair_tables(shell_centers, pair_plan)

    eri = jnp.zeros((n, n, n, n), dtype=jnp.float64)
    for qg in qplan.groups:
        H_bra, p_bra, P_bra = pair_tables[qg.bra_group_idx]
        H_ket, p_ket, Q_ket = pair_tables[qg.ket_group_idx]
        L_ab = qg.la + qg.lb
        L_cd = qg.lc + qg.ld
        chunk_size = _chunk_size_for_L(L_ab + L_cd)
        blocks = _eri_group_direct_kernel(
            L_ab, L_cd,
            qg.n_a, qg.n_b, qg.n_c, qg.n_d, qg.n_quartets, chunk_size,
            H_bra, p_bra, P_bra, H_ket, p_ket, Q_ket,
            qg.bra_prim_idx, qg.ket_prim_idx, qg.quartet_idx,
        )
        eri = _scatter_eri_8fold(eri, qg, blocks)
    return eri


# =========================================================================
#  Direct density-contracted 2-electron energy (for O(1)-memory jax.grad)
# =========================================================================


@partial(jax.jit, static_argnums=(0, 1, 2))
def _two_electron_energy_group_kernel(
    L_ab: int,
    L_cd: int,
    chunk_size: int,
    H_bra: jnp.ndarray,
    p_bra: jnp.ndarray,
    P_bra: jnp.ndarray,
    H_ket: jnp.ndarray,
    p_ket: jnp.ndarray,
    Q_ket: jnp.ndarray,
    bra_idx: jnp.ndarray,
    ket_idx: jnp.ndarray,
    q_idx: jnp.ndarray,
    P_eff: jnp.ndarray,  # (n_q, n_a * n_b, n_c * n_d)
) -> jnp.ndarray:
    """Scalar sum_{q, ab, cd} P_eff[q, ab, cd] * I_q[ab, cd] without materializing ERI."""
    signs = jnp.asarray(hermite_signs(L_cd), dtype=jnp.float64)
    H_ket_signed = H_ket * signs[None, None, :]

    B_raw = bra_idx.shape[0]
    if B_raw <= chunk_size:
        prim_eri = _eri_primitive_chunk(
            L_ab, L_cd,
            H_bra[bra_idx], p_bra[bra_idx], P_bra[bra_idx],
            H_ket_signed[ket_idx], p_ket[ket_idx], Q_ket[ket_idx],
        )
        return jnp.sum(prim_eri * P_eff[q_idx])

    n_chunks = (B_raw + chunk_size - 1) // chunk_size
    B_pad = n_chunks * chunk_size
    pad = B_pad - B_raw

    if pad > 0:
        bra_pad = jnp.pad(bra_idx, (0, pad), constant_values=0)
        ket_pad = jnp.pad(ket_idx, (0, pad), constant_values=0)
        q_pad = jnp.pad(q_idx, (0, pad), constant_values=0)
        valid = jnp.concatenate([jnp.ones(B_raw, dtype=jnp.float64), jnp.zeros(pad, dtype=jnp.float64)])
    else:
        bra_pad, ket_pad, q_pad = bra_idx, ket_idx, q_idx
        valid = jnp.ones(B_pad, dtype=jnp.float64)

    bra_chunks = bra_pad.reshape(n_chunks, chunk_size)
    ket_chunks = ket_pad.reshape(n_chunks, chunk_size)
    q_chunks = q_pad.reshape(n_chunks, chunk_size)
    valid_chunks = valid.reshape(n_chunks, chunk_size)

    def _scan_body(acc, inputs):
        bi, ki, qi, vm = inputs
        prim_eri = _eri_primitive_chunk(
            L_ab, L_cd,
            H_bra[bi], p_bra[bi], P_bra[bi],
            H_ket_signed[ki], p_ket[ki], Q_ket[ki],
        )
        chunk_val = jnp.sum(vm * jnp.sum(prim_eri * P_eff[qi], axis=(1, 2)))
        return acc + chunk_val, None

    total, _ = jax.lax.scan(_scan_body, jnp.float64(0.0), (bra_chunks, ket_chunks, q_chunks, valid_chunks))
    return total


def _build_effective_2e_density(
    qg: QuartetGroup,
    D_tot: jnp.ndarray,
    D_alpha: Optional[jnp.ndarray],
    D_beta: Optional[jnp.ndarray],
) -> jnp.ndarray:
    """Build symmetry-weighted effective density P_eff of shape ``(n_q, n_a*n_b, n_c*n_d)``.

    For symmetric densities:
    * RHF (D_alpha is None):
        E_2e = 1/2 Tr[D (J(D) - 1/2 K(D))]
        P_eff = 0.5 * m * (D_ab D_cd - 0.25 * (D_ac D_bd + D_ad D_bc))
    * UHF:
        E_2e = 1/2 Tr[D_tot J(D_tot) - D_a K(D_a) - D_b K(D_b)]
        P_eff = 0.5 * m * (D_tot_ab D_tot_cd
                           - 0.5 * (D_a_ac D_a_bd + D_a_ad D_a_bc
                                    + D_b_ac D_b_bd + D_b_ad D_b_bc))
    """
    oa, ob, oc, od = qg.out_a, qg.out_b, qg.out_c, qg.out_d

    # Coulomb part: D_tot[oa, ob] * D_tot[oc, od] -> (n_q, n_a, n_b, n_c, n_d)
    D_ab = D_tot[oa[:, :, None], ob[:, None, :]]
    D_cd = D_tot[oc[:, :, None], od[:, None, :]]
    P_coul = D_ab[:, :, :, None, None] * D_cd[:, None, None, :, :]

    if D_alpha is None:
        D_ac = D_tot[oa[:, :, None], oc[:, None, :]]
        D_bd = D_tot[ob[:, :, None], od[:, None, :]]
        D_ad = D_tot[oa[:, :, None], od[:, None, :]]
        D_bc = D_tot[ob[:, :, None], oc[:, None, :]]
        P_exch = 0.25 * (
            D_ac[:, :, None, :, None] * D_bd[:, None, :, None, :]
            + D_ad[:, :, None, None, :] * D_bc[:, None, :, :, None]
        )
    else:
        assert D_beta is not None
        Da_ac = D_alpha[oa[:, :, None], oc[:, None, :]]
        Da_bd = D_alpha[ob[:, :, None], od[:, None, :]]
        Da_ad = D_alpha[oa[:, :, None], od[:, None, :]]
        Da_bc = D_alpha[ob[:, :, None], oc[:, None, :]]
        Db_ac = D_beta[oa[:, :, None], oc[:, None, :]]
        Db_bd = D_beta[ob[:, :, None], od[:, None, :]]
        Db_ad = D_beta[oa[:, :, None], od[:, None, :]]
        Db_bc = D_beta[ob[:, :, None], oc[:, None, :]]
        P_exch = 0.5 * (
            Da_ac[:, :, None, :, None] * Da_bd[:, None, :, None, :]
            + Da_ad[:, :, None, None, :] * Da_bc[:, None, :, :, None]
            + Db_ac[:, :, None, :, None] * Db_bd[:, None, :, None, :]
            + Db_ad[:, :, None, None, :] * Db_bc[:, None, :, :, None]
        )

    P_eff = (0.5 * qg.multiplicity)[:, None, None, None, None] * (P_coul - P_exch)
    return P_eff.reshape(qg.n_quartets, qg.n_a * qg.n_b, qg.n_c * qg.n_d)


def compute_two_electron_energy_from_centers(
    shell_centers: jnp.ndarray,
    D_tot: jnp.ndarray,
    qplan: QuartetPlan,
    D_alpha: Optional[jnp.ndarray] = None,
    D_beta: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Pure-JAX differentiable 2-electron energy E_2e(shell_centers) at fixed density.

    Never materializes the ``(N, N, N, N)`` ERI tensor, so ``jax.grad`` works
    with bounded ``O(chunk_size)`` memory for both RHF and UHF.
    """
    pair_tables = _build_all_pair_tables(shell_centers, qplan.pair_plan)
    total = jnp.float64(0.0)
    for qg in qplan.groups:
        H_bra, p_bra, P_bra = pair_tables[qg.bra_group_idx]
        H_ket, p_ket, Q_ket = pair_tables[qg.ket_group_idx]
        L_ab = qg.la + qg.lb
        L_cd = qg.lc + qg.ld
        chunk_size = _chunk_size_for_L(L_ab + L_cd)
        P_eff = _build_effective_2e_density(qg, D_tot, D_alpha, D_beta)
        total = total + _two_electron_energy_group_kernel(
            L_ab, L_cd, chunk_size,
            H_bra, p_bra, P_bra, H_ket, p_ket, Q_ket,
            qg.bra_prim_idx, qg.ket_prim_idx, qg.quartet_idx,
            P_eff,
        )
    return total


# =========================================================================
#  Fast JAX Schwarz diagonal bounds Q[i, j] = sqrt(max_{ab} (ab|ab))
# =========================================================================


def compute_shell_pair_bounds_jax(
    basis: BasisSet,
    spherical: bool = False,
) -> np.ndarray:
    """Compute Schwarz upper bounds ``Q[i, j] = sqrt(max_{a,b} (ij|ij))`` in batched JAX.

    Only evaluates the ``O(N_shell^2)`` diagonal quartets ``(ij|ij)``.
    """
    plan = build_pair_plan(basis, spherical=spherical)
    shell_centers = jnp.stack([sh.center for sh in basis.shells], axis=0)
    pair_tables = _build_all_pair_tables(shell_centers, plan)

    Q = np.zeros((plan.n_shells, plan.n_shells), dtype=np.float64)
    for g_idx, pg in enumerate(plan.groups):
        H_pair, p_pair, P_pair = pair_tables[g_idx]
        L_ab = pg.la + pg.lb

        # Build primitive quartet indices for diagonal shell pairs (p_ab, p_ab).
        bra_chunks = []
        ket_chunks = []
        qidx_chunks = []
        for q in range(pg.n_pairs):
            s = int(pg.pair_prim_starts[q])
            cnt = int(pg.pair_prim_counts[q])
            prims = np.arange(s, s + cnt, dtype=np.int32)
            bra_chunks.append(np.repeat(prims, cnt))
            ket_chunks.append(np.tile(prims, cnt))
            qidx_chunks.append(np.full(cnt * cnt, q, dtype=np.int32))

        bra_idx = jnp.asarray(np.concatenate(bra_chunks), dtype=jnp.int32)
        ket_idx = jnp.asarray(np.concatenate(ket_chunks), dtype=jnp.int32)
        q_idx = jnp.asarray(np.concatenate(qidx_chunks), dtype=jnp.int32)

        chunk_size = _chunk_size_for_L(2 * L_ab)
        blocks = _eri_group_direct_kernel(
            L_ab, L_ab,
            pg.n_a, pg.n_b, pg.n_a, pg.n_b, pg.n_pairs, chunk_size,
            H_pair, p_pair, P_pair, H_pair, p_pair, P_pair,
            bra_idx, ket_idx, q_idx,
        )  # (n_pairs, n_a, n_b, n_a, n_b)
        n_ab = pg.n_a * pg.n_b
        diag_vals = jnp.diagonal(blocks.reshape(pg.n_pairs, n_ab, n_ab), axis1=1, axis2=2)
        max_vals = np.asarray(jnp.sqrt(jnp.maximum(jnp.max(diag_vals, axis=1), 0.0)))
        for q in range(pg.n_pairs):
            a = int(pg.pair_shell_a[q])
            b = int(pg.pair_shell_b[q])
            Q[a, b] = max_vals[q]
            Q[b, a] = max_vals[q]
    return Q
