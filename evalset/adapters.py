"""Engine adapter bridging ``evalset`` cases to ``jax_qc``.

Designed to be defensive and forward-compatible with ongoing ``jax_qc``
iterations:
  - Dynamically probes supported angular momentum (``max_l``) and ECP
    availability so cases unlock automatically as capabilities land.
  - Performs 3-level verification (integrals -> same-start Fock/energy ->
    end-to-end SCF/properties/gradient) so transition-metal SCF local minima
    are cleanly separated from genuine integral or Fock-build bugs.
  - Supports both current single-channel ``SCFResult`` and future
    dual-channel UHF result layouts for ``<S^2>`` calculation.
"""

from __future__ import annotations

import pathlib
import time
from typing import Dict, Optional, Tuple

import numpy as np

from evalset.catalog import EVALSET_DIR
from evalset.schema import EvalCase, EvalOutcome, EvalStatus, ReferenceData

REF_DIR = EVALSET_DIR / "references"


def detect_engine_capabilities() -> Dict[str, object]:
    """Probe the installed ``jax_qc`` package for currently supported features."""
    from jax_qc.integrals.spherical import cart_to_spherical

    max_l = 0
    for l in range(1, 6):
        try:
            cart_to_spherical(l)
            max_l = l
        except NotImplementedError:
            break

    # Detect ECP support if/when added to jax_qc.integrals
    supports_ecp = False
    try:
        import jax_qc.integrals as ints_mod

        supports_ecp = hasattr(ints_mod, "compute_ecp_matrix") or hasattr(
            ints_mod, "ecp"
        )
    except Exception:
        supports_ecp = False

    return {
        "max_l": max_l,
        "supports_ecp": supports_ecp,
    }


def _extract_uhf_densities(result) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract (D_alpha, D_beta) if exposed on result or result.state."""
    for obj in (result, getattr(result, "state", None)):
        if obj is None:
            continue
        da = getattr(obj, "density_alpha", None)
        db = getattr(obj, "density_beta", None)
        if da is not None and db is not None:
            return np.asarray(da, dtype=np.float64), np.asarray(db, dtype=np.float64)
    return None


def _compute_uhf_s2(
    d_alpha: np.ndarray,
    d_beta: np.ndarray,
    S: np.ndarray,
    n_alpha: int,
    n_beta: int,
) -> float:
    """Compute <S^2> = S_z(S_z + 1) + N_beta - Tr(D_alpha S D_beta S)."""
    sz = 0.5 * (n_alpha - n_beta)
    s2_exact = sz * (sz + 1.0)
    overlap_ab = float(np.einsum("ij,jk,kl,li->", d_alpha, S, d_beta, S))
    return float(s2_exact + n_beta - overlap_ab)


def _same_start_energy_check(
    case: EvalCase,
    ints,
    ref: ReferenceData,
) -> Optional[float]:
    """Evaluate jax_qc energy at the PySCF converged density (in microhartree error).

    If this error is tiny (< 1 uHa) while end-to-end SCF differs from PySCF,
    the discrepancy is proven to be an SCF local-minimum / state difference
    rather than an integral or Fock-build bug.
    """
    if not ref.density_npz:
        return None
    npz_path = REF_DIR / ref.density_npz
    if not npz_path.is_file():
        return None

    import jax.numpy as jnp
    from jax_qc.scf.energy import electronic_energy_rhf, electronic_energy_uhf
    from jax_qc.scf.fock import build_fock_rhf, build_fock_uhf

    data = np.load(npz_path)
    if case.method == "rhf" and "density" in data:
        D = jnp.asarray(data["density"], dtype=jnp.float64)
        F = build_fock_rhf(ints.H_core, D, ints.ERI)
        e_elec = float(electronic_energy_rhf(D, ints.H_core, F))
        e_tot = e_elec + float(ints.E_nuc)
        return (e_tot - ref.energy_total) * 1e6

    if case.method == "uhf" and "density_alpha" in data and "density_beta" in data:
        Da = jnp.asarray(data["density_alpha"], dtype=jnp.float64)
        Db = jnp.asarray(data["density_beta"], dtype=jnp.float64)
        Fa, Fb = build_fock_uhf(ints.H_core, Da, Db, ints.ERI)
        e_elec = float(electronic_energy_uhf(Da, Db, ints.H_core, Fa, Fb))
        e_tot = e_elec + float(ints.E_nuc)
        return (e_tot - ref.energy_total) * 1e6

    return None


def evaluate_case_with_jax_qc(
    case: EvalCase,
    ref: Optional[ReferenceData] = None,
    capabilities: Optional[Dict[str, object]] = None,
    run_integrals_only: bool = False,
    with_properties: bool = False,
    with_grad: bool = False,
    max_scf_iter: int = 128,
    scf_conv: float = 1e-10,
    diis_space: int = 8,
    damping: float = 0.0,
    force: bool = False,
) -> EvalOutcome:
    """Run one EvalCase through ``jax_qc`` and return a structured EvalOutcome."""
    caps = capabilities or detect_engine_capabilities()

    outcome = EvalOutcome(
        case_id=case.case_id,
        category=case.category,
        tier=case.tier,
        metal_row=case.metal_row,
        method=case.method,
        basis=case.basis,
        n_basis=case.n_basis,
        status=EvalStatus.ERROR.value,
    )

    # Capability gating (prevents cryptic crashes on f-shells / ECPs)
    if not force:
        if case.requires_ecp and not caps["supports_ecp"]:
            outcome.status = EvalStatus.UNSUPPORTED.value
            outcome.reason = "requires ECP (not yet implemented in jax_qc)"
            return outcome
        if case.max_l > int(caps["max_l"]):  # type: ignore[arg-type]
            outcome.status = EvalStatus.UNSUPPORTED.value
            outcome.reason = f"requires max_l={case.max_l} > supported l={caps['max_l']}"
            return outcome

    import jax_qc
    from jax_qc.core.types import CalcConfig

    t_start = time.perf_counter()
    try:
        mol = jax_qc.read_xyz(
            EVALSET_DIR / case.xyz_relpath,
            unit="angstrom",
            charge=case.charge,
            spin=case.spin,
        )

        # 1. Basis construction
        t0 = time.perf_counter()
        basis = jax_qc.build_basis_set(mol, case.basis, spherical=case.spherical)
        outcome.time_basis_s = time.perf_counter() - t0
        outcome.n_basis = int(basis.n_basis)

        # 2. Integrals
        t0 = time.perf_counter()
        ints = jax_qc.compute_integrals(mol, basis)
        outcome.time_integrals_s = time.perf_counter() - t0
        outcome.energy_nuc = float(ints.E_nuc)

        # Integral sanity & oracle fingerprint checks
        S_np = np.asarray(ints.S, dtype=np.float64)
        T_np = np.asarray(ints.T, dtype=np.float64)
        V_np = np.asarray(ints.V, dtype=np.float64)
        H_np = np.asarray(ints.H_core, dtype=np.float64)

        if not (np.all(np.isfinite(S_np)) and np.all(np.isfinite(H_np))):
            outcome.status = EvalStatus.FAIL_INTEGRAL.value
            outcome.reason = "non-finite values in S or H_core"
            outcome.time_total_s = time.perf_counter() - t_start
            return outcome

        if ref is not None and ref.integral_norms:
            checks = {
                "S_fro": float(np.linalg.norm(S_np)),
                "T_fro": float(np.linalg.norm(T_np)),
                "V_fro": float(np.linalg.norm(V_np)),
                "H_core_fro": float(np.linalg.norm(H_np)),
            }
            if "ERI_fro" in ref.integral_norms:
                checks["ERI_fro"] = float(np.linalg.norm(np.asarray(ints.ERI, dtype=np.float64)))
            max_rel = 0.0
            worst_key = ""
            for k, val in checks.items():
                if k in ref.integral_norms:
                    rval = ref.integral_norms[k]
                    rel = abs(val - rval) / max(abs(rval), 1.0)
                    outcome.integral_rel_err[k] = rel
                    if rel > max_rel:
                        max_rel = rel
                        worst_key = k
            if max_rel > case.tol_integral:
                outcome.status = EvalStatus.FAIL_INTEGRAL.value
                outcome.reason = f"{worst_key} rel_err={max_rel:.2e} > {case.tol_integral:.1e}"
                outcome.time_total_s = time.perf_counter() - t_start
                return outcome

        if run_integrals_only:
            outcome.status = (
                EvalStatus.PASS.value if ref is not None else EvalStatus.PASS_NO_ORACLE.value
            )
            outcome.reason = "integrals-only check"
            outcome.time_total_s = time.perf_counter() - t_start
            return outcome

        # 3. Same-start Fock/energy check (when PySCF density .npz is available)
        if ref is not None:
            try:
                outcome.same_start_delta_e_uh = _same_start_energy_check(case, ints, ref)
            except Exception:
                outcome.same_start_delta_e_uh = None

        # 4. End-to-end SCF
        config = CalcConfig(
            method=case.method,
            basis=case.basis,
            max_scf_iter=max_scf_iter,
            scf_conv=scf_conv,
            diis_space=diis_space,
            damping=damping,
            verbose=0,
        )
        t0 = time.perf_counter()
        result = jax_qc.run_scf(mol, ints, config)
        outcome.time_scf_s = time.perf_counter() - t0

        outcome.converged = bool(result.converged)
        outcome.n_scf_iter = int(result.n_iterations)
        outcome.energy_total = float(result.energy)

        if case.method == "rhf":
            outcome.s2 = 0.0
        else:
            uhf_dms = _extract_uhf_densities(result)
            if uhf_dms is not None:
                outcome.s2 = _compute_uhf_s2(
                    uhf_dms[0], uhf_dms[1], S_np, case.n_alpha, case.n_beta
                )

        if not outcome.converged:
            outcome.status = EvalStatus.NOT_CONVERGED.value
            outcome.reason = f"SCF did not converge in {outcome.n_scf_iter} iters"
            if ref is not None:
                outcome.delta_e_ha = outcome.energy_total - ref.energy_total
                outcome.delta_e_uh = outcome.delta_e_ha * 1e6
            outcome.time_total_s = time.perf_counter() - t_start
            return outcome

        # 5. Optional properties (dipole)
        if with_properties and "properties" in case.tasks:
            outcome.dipole_debye = float(jax_qc.dipole_moment_debye(result, mol, basis))

        # 6. Optional nuclear gradient
        grad_arr: Optional[np.ndarray] = None
        if with_grad and "grad" in case.tasks:
            t0 = time.perf_counter()
            grad_arr = np.asarray(
                jax_qc.compute_gradient(mol, result, basis_name=case.basis, method="analytic"),
                dtype=np.float64,
            )
            outcome.time_grad_s = time.perf_counter() - t0

        # 7. Compare against oracle if available
        if ref is None:
            outcome.status = EvalStatus.PASS_NO_ORACLE.value
            outcome.reason = "no reference JSON yet"
            outcome.time_total_s = time.perf_counter() - t_start
            return outcome

        outcome.delta_e_ha = outcome.energy_total - ref.energy_total
        outcome.delta_e_uh = outcome.delta_e_ha * 1e6
        if outcome.s2 is not None and ref.s2 is not None:
            outcome.delta_s2 = abs(outcome.s2 - ref.s2)

        if abs(outcome.delta_e_ha) > case.tol_energy_ha:
            # Distinguish local-minimum / spin-state difference from real energy bug
            same_start_ok = (
                outcome.same_start_delta_e_uh is not None
                and abs(outcome.same_start_delta_e_uh) <= max(5.0, case.tol_energy_ha * 1e6)
            )
            spin_diff = outcome.delta_s2 is not None and outcome.delta_s2 > case.tol_s2
            if same_start_ok or spin_diff:
                outcome.status = EvalStatus.LOCAL_MINIMUM.value
                outcome.reason = (
                    f"dE={outcome.delta_e_uh:+.1f} uHa (different SCF state; "
                    f"same_start_dE={outcome.same_start_delta_e_uh}, dS2={outcome.delta_s2})"
                )
            else:
                outcome.status = EvalStatus.FAIL_ENERGY.value
                outcome.reason = (
                    f"|dE|={abs(outcome.delta_e_uh):.2f} uHa > {case.tol_energy_ha * 1e6:.2f} uHa"
                )
            outcome.time_total_s = time.perf_counter() - t_start
            return outcome

        if grad_arr is not None and ref.gradient_ha_bohr is not None:
            ref_g = np.asarray(ref.gradient_ha_bohr, dtype=np.float64)
            outcome.grad_max_err = float(np.max(np.abs(grad_arr - ref_g)))
            if outcome.grad_max_err > case.tol_grad_ha_bohr:
                outcome.status = EvalStatus.FAIL_GRADIENT.value
                outcome.reason = (
                    f"grad_max_err={outcome.grad_max_err:.2e} > {case.tol_grad_ha_bohr:.1e}"
                )
                outcome.time_total_s = time.perf_counter() - t_start
                return outcome

        if outcome.dipole_debye is not None and ref.dipole_debye is not None:
            outcome.dipole_err_debye = abs(outcome.dipole_debye - ref.dipole_debye)
            if outcome.dipole_err_debye > case.tol_dipole_debye:
                outcome.status = EvalStatus.FAIL_DIPOLE.value
                outcome.reason = (
                    f"dipole_err={outcome.dipole_err_debye:.3e} D > {case.tol_dipole_debye:.1e} D"
                )
                outcome.time_total_s = time.perf_counter() - t_start
                return outcome

        outcome.status = EvalStatus.PASS.value
        outcome.time_total_s = time.perf_counter() - t_start
        return outcome

    except NotImplementedError as exc:
        outcome.status = EvalStatus.UNSUPPORTED.value
        outcome.reason = str(exc)
        outcome.time_total_s = time.perf_counter() - t_start
        return outcome
    except Exception as exc:
        outcome.status = EvalStatus.ERROR.value
        outcome.reason = f"{type(exc).__name__}: {exc}"
        outcome.time_total_s = time.perf_counter() - t_start
        return outcome
