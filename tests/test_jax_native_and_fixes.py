"""Comprehensive tests for JAX-native integrals, AD gradients, and correctness fixes.

Unlike the PySCF benchmark modules, every test in this file is self-contained
(no PySCF dependency) so it always executes under ``pytest`` on a minimal
install. It verifies:

1. Boys function stability at high n & small/moderate t + arbitrary-order AD at t=0.
2. Pure-JAX McMurchie-Davidson integrals: symmetry, Schwarz screening, direct 2e
   contraction, ``jax.grad`` vs finite differences, and ``jax.vmap`` over geometries.
3. Exact analytic dipole integrals (non-zero on-atom s-p coupling, H2O dipole
   magnitude & exact origin invariance), vectorized Mulliken & spin populations,
   and UHF/0-electron orbital analysis.
4. SCF variational energy consistency, tight commutator convergence, full UHF
   spin-channel retention, and closed-shell stretched-H2 symmetry breaking.
5. True ``jax.grad`` analytic nuclear gradients for RHF & UHF (including Cartesian
   basis) vs central finite differences, plus RHF/UHF BFGS optimization and
   numerical Hessian validation.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_qc
from jax_qc.core.types import CalcConfig, make_molecule
from jax_qc.geomopt.hessian import numerical_hessian
from jax_qc.geomopt.interface import optimize_geometry
from jax_qc.grad.interface import compute_gradient
from jax_qc.grad.numerical_grad import numerical_gradient
from jax_qc.grad.rhf_grad import (
    energy_weighted_density_uhf,
    rhf_gradient,
    uhf_gradient,
)
from jax_qc.integrals.boys import boys_f0, boys_fn, boys_fn_all
from jax_qc.integrals.eri import compute_eri_tensor
from jax_qc.integrals.interface import compute_integrals, compute_integrals_from_coords
from jax_qc.integrals.jax_engine import (
    build_pair_plan,
    build_quartet_plan,
    compute_two_electron_energy_from_centers,
)
from jax_qc.integrals.mcmurchie_davidson import (
    hermite_r_aux,
    hermite_r_triples,
    hermite_triples,
)
from jax_qc.integrals.obara_saika import contracted_eri_block
from jax_qc.integrals.screening import compute_shell_pair_bounds
from jax_qc.properties.dipole import (
    compute_dipole_integrals,
    dipole_moment,
    dipole_moment_debye,
)
from jax_qc.properties.mulliken import (
    mulliken_charges,
    mulliken_populations,
    mulliken_spin_populations,
)
from jax_qc.properties.orbital_analysis import orbital_analysis
from jax_qc.scf.diis import diis_error
from jax_qc.scf.energy import electronic_energy_rhf
from jax_qc.scf.fock import build_fock_rhf
from jax_qc.scf.orthogonalize import symmetric_orthogonalization


# =========================================================================
#  Reference molecules
# =========================================================================


def _h2(r: float = 1.4):
    return make_molecule(
        elements=("H", "H"),
        coords=jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, r]]),
        atomic_numbers=jnp.array([1, 1], dtype=jnp.int32),
    )


def _heh_plus(r: float = 1.4632):
    return make_molecule(
        elements=("He", "H"),
        coords=jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, r]]),
        atomic_numbers=jnp.array([2, 1], dtype=jnp.int32),
        charge=+1,
    )


def _h2o(r: float = 1.809, angle_deg: float = 104.52):
    th = math.radians(angle_deg)
    return make_molecule(
        elements=("O", "H", "H"),
        coords=jnp.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, r * math.sin(th / 2.0), -r * math.cos(th / 2.0)],
                [0.0, -r * math.sin(th / 2.0), -r * math.cos(th / 2.0)],
            ]
        ),
        atomic_numbers=jnp.array([8, 1, 1], dtype=jnp.int32),
    )


def _oh_radical(r: float = 2.0):
    return make_molecule(
        elements=("O", "H"),
        coords=jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, r]]),
        atomic_numbers=jnp.array([8, 1], dtype=jnp.int32),
        spin=1,
    )


def _o2_triplet(r: float = 2.282):
    return make_molecule(
        elements=("O", "O"),
        coords=jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, r]]),
        atomic_numbers=jnp.array([8, 8], dtype=jnp.int32),
        spin=2,
    )


# =========================================================================
#  1. Boys function stability and automatic differentiation
# =========================================================================


def _boys_quad_ref(n: int, t: float) -> float:
    """High-precision reference F_n(t) using Kummer series (small t) or scipy/erf."""
    if t == 0.0:
        return 1.0 / (2 * n + 1)
    if t < 25.0:
        term = 1.0 / (2 * n + 1)
        s = term
        for k in range(1, 120):
            term *= (2.0 * t) / (2 * n + 2 * k + 1)
            s += term
            if term < 1e-18 * s:
                break
        return math.exp(-t) * s
    f = 0.5 * math.sqrt(math.pi / t) * math.erf(math.sqrt(t))
    e = math.exp(-t)
    for k in range(n):
        f = ((2 * k + 1) * f - e) / (2.0 * t)
    return f


def test_boys_high_order_stable_at_small_and_intermediate_t():
    """Boys F_n(t) must remain accurate to <1e-13 for n up to 16 across all t."""
    ts = jnp.array(
        [0.0, 1e-12, 1e-5, 0.02, 0.05, 0.1, 0.5, 2.5, 17.99, 18.0, 25.0, 100.0]
    )
    vals = np.asarray(jax.jit(lambda x: boys_fn_all(16, x))(ts))
    assert vals.shape == (17, ts.shape[0])
    for i, t in enumerate(np.asarray(ts)):
        for n in range(17):
            ref = _boys_quad_ref(n, float(t))
            assert vals[n, i] == pytest.approx(ref, rel=1e-13, abs=1e-15), (
                f"Mismatch at n={n}, t={t}: got {vals[n, i]}, ref {ref}"
            )


def test_boys_exact_first_and_second_derivatives_including_zero():
    """dF_n/dt = -F_{n+1} and d^2F_n/dt^2 = F_{n+2} everywhere, including t=0."""
    for n in (0, 2, 6):
        g1 = jax.jit(jax.grad(lambda x: boys_fn(n, x)))
        g2 = jax.jit(jax.grad(jax.grad(lambda x: boys_fn(n, x))))
        for t in (0.0, 1e-6, 0.02, 1.5, 18.0, 40.0):
            t_j = jnp.float64(t)
            v1 = float(g1(t_j))
            v2 = float(g2(t_j))
            assert math.isfinite(v1) and math.isfinite(v2)
            assert v1 == pytest.approx(-_boys_quad_ref(n + 1, t), rel=1e-12, abs=1e-14)
            assert v2 == pytest.approx(_boys_quad_ref(n + 2, t), rel=1e-12, abs=1e-14)


def test_boys_vmap_and_grad_batch():
    """vmap(grad(boys_fn)) works over a vector containing t=0."""
    ts = jnp.array([0.0, 0.05, 1.0, 20.0])
    grads = np.asarray(jax.vmap(jax.grad(lambda x: boys_fn(3, x)))(ts))
    refs = np.array([-_boys_quad_ref(4, float(t)) for t in np.asarray(ts)])
    np.testing.assert_allclose(grads, refs, rtol=1e-12, atol=1e-14)


# =========================================================================
#  2. JAX-native differentiable integrals
# =========================================================================


def test_hermite_r_triples_matches_hermite_r_aux():
    """Compact hermite_r_triples(L) matches dense hermite_r_aux at n=0."""
    p = jnp.float64(1.37)
    PC = jnp.array([0.25, -0.4, 0.15])
    L = 4
    triples = hermite_triples(L)
    compact = np.asarray(hermite_r_triples(L, p, PC))
    dense = np.asarray(hermite_r_aux(L, L, L, 0, p, PC))
    for idx, (t, u, v) in enumerate(triples):
        assert compact[idx] == pytest.approx(dense[t, u, v, 0], rel=1e-12, abs=1e-14)


def test_integrals_h2o_symmetry_and_schwarz_screening():
    """H2O/6-31G*: 8-fold ERI symmetry, unit S diagonal, and exact Schwarz screening."""
    mol = _h2o()
    bs = jax_qc.build_basis_set(mol, "6-31g*")
    ints = compute_integrals(mol, bs, schwarz_threshold=1e-14)
    S = np.asarray(ints.S)
    T = np.asarray(ints.T)
    V = np.asarray(ints.V)
    ERI = np.asarray(ints.ERI)

    np.testing.assert_allclose(S, S.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(S), np.ones(bs.n_basis), atol=1e-12)
    np.testing.assert_allclose(T, T.T, atol=1e-14)
    np.testing.assert_allclose(V, V.T, atol=1e-14)
    np.testing.assert_allclose(ERI, ERI.transpose(1, 0, 2, 3), atol=1e-14)
    np.testing.assert_allclose(ERI, ERI.transpose(0, 1, 3, 2), atol=1e-14)
    np.testing.assert_allclose(ERI, ERI.transpose(2, 3, 0, 1), atol=1e-14)

    # Screened vs unscreened ERI agreement on STO-3G H2O
    bs_sto = jax_qc.build_basis_set(mol, "sto-3g")
    eri_exact = np.asarray(compute_eri_tensor(bs_sto, schwarz_threshold=0.0))
    eri_scr = np.asarray(compute_eri_tensor(bs_sto, schwarz_threshold=1e-14))
    np.testing.assert_allclose(eri_scr, eri_exact, atol=1e-13)

    # Schwarz inequality on Cartesian shell blocks
    Q = compute_shell_pair_bounds(bs_sto, spherical=False)
    n_sh = len(bs_sto.shells)
    for i in range(n_sh):
        for j in range(i, n_sh):
            for k in range(i, n_sh):
                for l in range(k, n_sh):
                    blk = np.asarray(
                        contracted_eri_block(
                            bs_sto.shells[i], bs_sto.shells[j],
                            bs_sto.shells[k], bs_sto.shells[l],
                        )
                    )
                    assert float(np.max(np.abs(blk))) <= Q[i, j] * Q[k, l] + 1e-12


def test_compute_integrals_from_coords_jax_grad_and_vmap():
    """compute_integrals_from_coords supports both jax.grad and jax.vmap."""
    mol = _h2o()
    bs = jax_qc.build_basis_set(mol, "sto-3g")
    pp = build_pair_plan(bs)
    qp = build_quartet_plan(bs, pair_plan=pp)
    Z = mol.atomic_numbers

    # Random fixed symmetric probe matrices for scalar contraction
    rng = np.random.default_rng(42)
    A = rng.normal(size=(bs.n_basis, bs.n_basis))
    M1 = jnp.asarray(0.5 * (A + A.T))

    def probe_fn(coords):
        ints = compute_integrals_from_coords(coords, bs, Z, pair_plan=pp, qplan=qp)
        return (
            ints.E_nuc
            + jnp.sum(M1 * ints.S)
            + jnp.sum(M1 * ints.H_core)
            + 0.25 * jnp.einsum("mn,ls,mnls->", M1, M1, ints.ERI)
        )

    g_ad = np.asarray(jax.grad(probe_fn)(mol.coords))
    g_fd = np.zeros_like(g_ad)
    h = 1e-5
    c0 = np.asarray(mol.coords)
    for a in range(3):
        for k in range(3):
            cp, cm = c0.copy(), c0.copy()
            cp[a, k] += h
            cm[a, k] -= h
            g_fd[a, k] = (
                float(probe_fn(jnp.asarray(cp))) - float(probe_fn(jnp.asarray(cm)))
            ) / (2.0 * h)
    np.testing.assert_allclose(g_ad, g_fd, atol=1e-8)

    # vmap over 4 bond lengths of H2
    h2 = _h2()
    bs_h2 = jax_qc.build_basis_set(h2, "sto-3g")
    pp_h2 = build_pair_plan(bs_h2)
    qp_h2 = build_quartet_plan(bs_h2, pair_plan=pp_h2)
    rs = jnp.array([1.0, 1.4, 2.0, 3.0])
    batch_coords = jnp.zeros((4, 2, 3)).at[:, 1, 2].set(rs)
    batched = jax.vmap(
        lambda c: compute_integrals_from_coords(
            c, bs_h2, h2.atomic_numbers, pair_plan=pp_h2, qplan=qp_h2
        )
    )(batch_coords)
    assert batched.S.shape == (4, 2, 2)
    assert batched.ERI.shape == (4, 2, 2, 2, 2)
    np.testing.assert_allclose(np.asarray(batched.E_nuc), 1.0 / np.asarray(rs), atol=1e-13)


def test_direct_2e_energy_matches_dense_rhf_and_uhf():
    """compute_two_electron_energy_from_centers matches dense ERI for RHF & UHF."""
    # RHF on H2O
    mol = _h2o()
    bs = jax_qc.build_basis_set(mol, "sto-3g")
    ints = compute_integrals(mol, bs)
    res = jax_qc.run_rhf(mol, ints, CalcConfig(method="rhf", scf_conv=1e-11))
    D = res.state.density
    e2_dense = float(
        0.5 * jnp.einsum("mn,ls,mnls->", D, D, ints.ERI)
        - 0.25 * jnp.einsum("ml,ns,mnls->", D, D, ints.ERI)
    )
    pp = build_pair_plan(bs)
    qp = build_quartet_plan(bs, pair_plan=pp)
    sc = mol.coords[pp.shell_atom_indices]
    e2_direct = float(compute_two_electron_energy_from_centers(sc, D, qp))
    assert e2_direct == pytest.approx(e2_dense, abs=1e-12)

    # UHF on OH radical
    oh = _oh_radical()
    bs_oh = jax_qc.build_basis_set(oh, "sto-3g")
    ints_oh = compute_integrals(oh, bs_oh)
    res_oh = jax_qc.run_uhf(oh, ints_oh, CalcConfig(method="uhf", scf_conv=1e-11))
    Da, Db = res_oh.density_alpha, res_oh.density_beta
    Dt = Da + Db
    e2_uhf_dense = float(
        0.5 * jnp.einsum("mn,ls,mnls->", Dt, Dt, ints_oh.ERI)
        - 0.5 * jnp.einsum("ml,ns,mnls->", Da, Da, ints_oh.ERI)
        - 0.5 * jnp.einsum("ml,ns,mnls->", Db, Db, ints_oh.ERI)
    )
    pp_oh = build_pair_plan(bs_oh)
    qp_oh = build_quartet_plan(bs_oh, pair_plan=pp_oh)
    sc_oh = oh.coords[pp_oh.shell_atom_indices]
    e2_uhf_direct = float(
        compute_two_electron_energy_from_centers(sc_oh, Dt, qp_oh, D_alpha=Da, D_beta=Db)
    )
    assert e2_uhf_direct == pytest.approx(e2_uhf_dense, abs=1e-12)


# =========================================================================
#  3. Exact dipole integrals & post-SCF properties
# =========================================================================


def test_dipole_integrals_exact_on_atom_sp_coupling():
    """On-atom <s | z | p_z> must be non-zero and match the exact analytic value."""
    # Single oxygen atom at origin: S_{2s, 2pz} = 0, but <2s | z | 2pz> != 0!
    o_atom = make_molecule(
        elements=("O",),
        coords=jnp.zeros((1, 3)),
        atomic_numbers=jnp.array([8], dtype=jnp.int32),
        spin=2,
    )
    bs = jax_qc.build_basis_set(o_atom, "sto-3g")
    M = np.asarray(compute_dipole_integrals(bs))
    # STO-3G O shells: 0=1s (idx 0), 1=2s (idx 1), 2=2p (idx 2=px, 3=py, 4=pz)
    s_2s = bs.shells[1]
    s_2p = bs.shells[2]
    # Exact analytic <2s | z | 2pz> = sum_{ij} c_i c_j (pi / (a_i+b_j))^(3/2) / (2*(a_i+b_j))
    expected = 0.0
    for a, ca in zip(np.asarray(s_2s.exponents), np.asarray(s_2s.coefficients)):
        for b, cb in zip(np.asarray(s_2p.exponents), np.asarray(s_2p.coefficients)):
            p = a + b
            expected += ca * cb * ((math.pi / p) ** 1.5) / (2.0 * p)
    assert abs(expected) > 0.1
    assert M[2, 1, 4] == pytest.approx(expected, rel=1e-13, abs=1e-14)
    assert M[0, 1, 2] == pytest.approx(expected, rel=1e-13, abs=1e-14)
    assert M[1, 1, 3] == pytest.approx(expected, rel=1e-13, abs=1e-14)


def test_water_dipole_accurate_and_origin_invariant():
    """H2O/STO-3G dipole matches literature (~1.7257 D) and is strictly origin-invariant."""
    coords = jnp.array(
        [[0.0, 0.0, 0.22143], [0.0, 1.43052, -0.88572], [0.0, -1.43052, -0.88572]]
    )
    water = make_molecule(("O", "H", "H"), coords, jnp.array([8, 1, 1], dtype=jnp.int32))
    bs = jax_qc.build_basis_set(water, "sto-3g")
    ints = compute_integrals(water, bs)
    res = jax_qc.run_rhf(water, ints, CalcConfig(method="rhf", scf_conv=1e-11))
    mu = np.asarray(dipole_moment(res, water, bs))
    mu_debye = dipole_moment_debye(res, water, bs)
    assert mu_debye == pytest.approx(1.725725, abs=1e-4)
    assert abs(mu[0]) < 1e-12 and abs(mu[1]) < 1e-12

    # Shift molecule by an arbitrary vector — neutral dipole must be invariant
    shift = jnp.array([4.2, -3.7, 2.9])
    water_s = make_molecule(
        ("O", "H", "H"), coords + shift, jnp.array([8, 1, 1], dtype=jnp.int32)
    )
    bs_s = jax_qc.build_basis_set(water_s, "sto-3g")
    ints_s = compute_integrals(water_s, bs_s)
    res_s = jax_qc.run_rhf(water_s, ints_s, CalcConfig(method="rhf", scf_conv=1e-11))
    mu_s = np.asarray(dipole_moment(res_s, water_s, bs_s))
    np.testing.assert_allclose(mu_s, mu, atol=1e-10)


def test_mulliken_jit_and_uhf_spin_and_orbital_analysis():
    """Vectorized Mulliken is jit-able; UHF spin populations & beta orbitals work."""
    # H atom (n_alpha=1, n_beta=0): tests zero-occupied beta edge case!
    h_atom = make_molecule(
        ("H",), jnp.zeros((1, 3)), jnp.array([1], dtype=jnp.int32), spin=1
    )
    bs_h = jax_qc.build_basis_set(h_atom, "sto-3g")
    res_h = jax_qc.run_uhf(
        h_atom, compute_integrals(h_atom, bs_h), CalcConfig(method="uhf", scf_conv=1e-11)
    )
    info_a = orbital_analysis(res_h, h_atom, spin_channel="alpha")
    info_b = orbital_analysis(res_h, h_atom, spin_channel="beta")
    assert info_a.homo_index == 0 and info_a.lumo_index is None
    assert info_b.homo_index is None and info_b.homo_energy is None and info_b.lumo_index == 0

    # OH radical: spin populations sum to 2S = 1
    oh = _oh_radical()
    bs_oh = jax_qc.build_basis_set(oh, "sto-3g")
    ints_oh = compute_integrals(oh, bs_oh)
    res_oh = jax_qc.run_uhf(oh, ints_oh, CalcConfig(method="uhf", scf_conv=1e-11))
    spin_pops = np.asarray(mulliken_spin_populations(res_oh, oh, bs_oh))
    assert float(np.sum(spin_pops)) == pytest.approx(1.0, abs=1e-10)
    # Vectorized mulliken_populations is jit-compatible
    jit_pops = jax.jit(mulliken_populations, static_argnums=(3,))(
        res_oh.state.density, res_oh.S, bs_oh.basis_to_atom, 2
    )
    assert float(jnp.sum(jit_pops)) == pytest.approx(9.0, abs=1e-10)


# =========================================================================
#  4. SCF self-consistency, convergence, and UHF symmetry breaking
# =========================================================================


def test_rhf_variational_consistency_and_tight_convergence():
    """Converged RHF result must satisfy F = F(D), E = 0.5 Tr[D(H+F)], F C = S C e."""
    mol = _h2o()
    bs = jax_qc.build_basis_set(mol, "sto-3g")
    ints = compute_integrals(mol, bs)
    res = jax_qc.run_rhf(mol, ints, CalcConfig(method="rhf", scf_conv=1e-11))
    assert res.converged

    D = res.state.density
    F = res.state.fock
    C = res.state.coefficients
    eps = res.state.orbital_energies
    X = symmetric_orthogonalization(ints.S)

    F_exact = build_fock_rhf(ints.H_core, D, ints.ERI)
    np.testing.assert_allclose(np.asarray(F), np.asarray(F_exact), atol=1e-13)

    E_exact = float(electronic_energy_rhf(D, ints.H_core, F_exact))
    assert res.E_elec == pytest.approx(E_exact, abs=1e-13)

    # Commutator residual tighter than the old hard-coded 1e-6 clamp
    err = float(jnp.max(jnp.abs(diis_error(F, D, ints.S, X))))
    assert err < 1e-9

    # Exact generalized eigenvalue equation F C = S C diag(eps)
    residual = np.asarray(F @ C - ints.S @ C @ jnp.diag(eps))
    np.testing.assert_allclose(residual, 0.0, atol=1e-11)


def test_uhf_retains_spin_channels_and_breaks_symmetry_on_stretched_h2():
    """UHF preserves alpha/beta fields, matches RHF at eq H2, breaks symmetry at R=5."""
    # Equilibrium H2: UHF == RHF
    h2_eq = _h2(1.4)
    bs_eq = jax_qc.build_basis_set(h2_eq, "sto-3g")
    ints_eq = compute_integrals(h2_eq, bs_eq)
    r_rhf = jax_qc.run_rhf(h2_eq, ints_eq, CalcConfig(method="rhf", scf_conv=1e-11))
    r_uhf = jax_qc.run_uhf(h2_eq, ints_eq, CalcConfig(method="uhf", scf_conv=1e-11))
    assert r_uhf.converged and r_uhf.method == "uhf"
    assert r_uhf.energy == pytest.approx(r_rhf.energy, abs=1e-10)
    np.testing.assert_allclose(
        np.asarray(r_uhf.density_alpha + r_uhf.density_beta),
        np.asarray(r_uhf.state.density),
        atol=1e-14,
    )

    # Stretched H2 (R = 5.0 Bohr): UHF breaks symmetry to ~2 * E_H
    h2_st = _h2(5.0)
    bs_st = jax_qc.build_basis_set(h2_st, "sto-3g")
    ints_st = compute_integrals(h2_st, bs_st)
    r_rhf_st = jax_qc.run_rhf(h2_st, ints_st, CalcConfig(method="rhf", scf_conv=1e-11))
    r_uhf_st = jax_qc.run_uhf(h2_st, ints_st, CalcConfig(method="uhf", scf_conv=1e-11))
    assert r_uhf_st.converged
    assert r_uhf_st.energy < r_rhf_st.energy - 0.2
    spin_pops = np.asarray(mulliken_spin_populations(r_uhf_st, h2_st, bs_st))
    assert abs(abs(spin_pops[0]) - 1.0) < 0.02
    assert spin_pops[0] == pytest.approx(-spin_pops[1], abs=1e-6)


# =========================================================================
#  5. True jax.grad analytic gradients (RHF + UHF) & BFGS / Hessian
# =========================================================================


@pytest.mark.parametrize("spherical", [True, False])
def test_rhf_jax_grad_matches_finite_difference_h2o(spherical: bool):
    """H2O/STO-3G RHF analytic jax.grad matches numerical FD to <1e-7 (sph & cart)."""
    mol = _h2o(r=2.0, angle_deg=95.0)
    bs = jax_qc.build_basis_set(mol, "sto-3g", spherical=spherical)
    ints = compute_integrals(mol, bs)
    res = jax_qc.run_rhf(mol, ints, CalcConfig(method="rhf", scf_conv=1e-11))

    g_ad = np.asarray(
        compute_gradient(mol, res, "sto-3g", method="analytic", basis=bs)
    )
    g_fd = np.asarray(
        numerical_gradient(
            mol, "sto-3g", method="rhf", step_size=1e-4, scf_conv=1e-11, spherical=spherical
        )
    )
    np.testing.assert_allclose(g_ad, g_fd, atol=1e-7)
    # Translational invariance: sum of forces == 0
    np.testing.assert_allclose(np.sum(g_ad, axis=0), 0.0, atol=1e-10)


def test_uhf_jax_grad_matches_finite_difference_open_shell():
    """OH (doublet) and O2 (triplet) UHF analytic jax.grad matches FD to <1e-7."""
    for mol in (_oh_radical(2.1), _o2_triplet(2.4)):
        bs = jax_qc.build_basis_set(mol, "sto-3g")
        ints = compute_integrals(mol, bs)
        res = jax_qc.run_uhf(mol, ints, CalcConfig(method="uhf", scf_conv=1e-11))
        assert res.converged

        # Guard: rhf_gradient must reject UHF results instead of silently miscomputing
        with pytest.raises(ValueError):
            rhf_gradient(mol, res, basis_name="sto-3g")

        g_ad = np.asarray(compute_gradient(mol, res, "sto-3g", method="analytic"))
        g_uhf_direct = np.asarray(uhf_gradient(mol, res, "sto-3g"))
        np.testing.assert_allclose(g_ad, g_uhf_direct, atol=1e-14)

        g_fd = np.asarray(
            numerical_gradient(mol, "sto-3g", method="uhf", step_size=1e-4, scf_conv=1e-11)
        )
        np.testing.assert_allclose(g_ad, g_fd, atol=1e-7)
        np.testing.assert_allclose(np.sum(g_ad, axis=0), 0.0, atol=1e-10)


def test_bfgs_geomopt_h2o_rhf_and_oh_uhf_and_hessian():
    """BFGS optimizes H2O (RHF) and OH radical (UHF), and UHF Hessian is valid."""
    # Distorted H2O -> STO-3G equilibrium (R_OH ~ 1.87 Bohr, HOH ~ 100.0 deg)
    h2o_start = _h2o(r=2.1, angle_deg=90.0)
    opt_h2o = optimize_geometry(
        h2o_start, basis_name="sto-3g", method="rhf", max_steps=40, grad_tol=1e-5, verbose=0
    )
    assert opt_h2o.converged
    assert float(jnp.max(jnp.abs(opt_h2o.gradient))) < 1e-5
    c = np.asarray(opt_h2o.molecule.coords)
    r1 = float(np.linalg.norm(c[1] - c[0]))
    r2 = float(np.linalg.norm(c[2] - c[0]))
    assert r1 == pytest.approx(r2, abs=1e-3)
    assert r1 == pytest.approx(1.8697, abs=5e-3)
    energies = [e for _, e in opt_h2o.trajectory]
    assert all(energies[i] <= energies[i - 1] + 1e-10 for i in range(1, len(energies)))

    # Stretched OH radical (UHF doublet) -> equilibrium + positive vibrational Hessian
    oh_start = _oh_radical(2.2)
    opt_oh = optimize_geometry(
        oh_start, basis_name="sto-3g", method="uhf", max_steps=30, grad_tol=1e-5, verbose=0
    )
    assert opt_oh.converged
    assert float(jnp.max(jnp.abs(opt_oh.gradient))) < 1e-5
    c_oh = np.asarray(opt_oh.molecule.coords)
    r_eq = float(np.linalg.norm(c_oh[1] - c_oh[0]))
    assert r_eq == pytest.approx(1.916, abs=1e-2)

    H = np.asarray(numerical_hessian(opt_oh.molecule, "sto-3g", method="uhf"))
    assert H.shape == (6, 6)
    np.testing.assert_allclose(H, H.T, atol=1e-14)
    evals = np.sort(np.linalg.eigvalsh(H))
    # 5 zero trans/rot modes + 1 positive O-H stretching mode
    assert np.max(np.abs(evals[:5])) < 1e-4
    assert evals[5] > 0.5
