"""Offline PySCF reference generator for the JAX-QC evalset.

Generates deterministic oracle JSON files in ``evalset/references/`` using
the exact same Basis Set Exchange (BSE) exponents/contractions as ``jax_qc``,
so basis-set version drift never causes false failures.

Usage (requires ``pyscf`` installed, e.g. ``pip install -e '.[full]'``):

    python -m evalset.generate_references --tier smoke --with-grad
    python -m evalset.generate_references --phase phase_a --max-nao 60 --save-density
    python -m evalset.generate_references --case-id fe_co5__rhf__sto_3g --with-grad
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Dict, List, Optional, Sequence

import basis_set_exchange as bse
import numpy as np

from evalset.catalog import EVALSET_DIR, SYMBOL_TO_Z, load_manifest
from evalset.schema import EvalCase, ReferenceData

REF_DIR = EVALSET_DIR / "references"
DENSITY_DIR = REF_DIR / "densities"
AU_TO_DEBYE = 2.541746473


def _read_xyz_atoms(xyz_path: pathlib.Path) -> List[List[object]]:
    """Parse XYZ file (Angstrom) into PySCF atom list ``[[sym, (x, y, z)], ...]``."""
    lines = xyz_path.read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[0].strip().split()[0])
    body = [ln for ln in lines[2:] if ln.strip()][:n_atoms]
    atoms: List[List[object]] = []
    for ln in body:
        parts = ln.split()
        atoms.append([parts[0], (float(parts[1]), float(parts[2]), float(parts[3]))])
    return atoms


def _bse_pyscf_basis_and_ecp(case: EvalCase, gto_mod):
    """Fetch exact BSE basis (and ECP if present) and parse into PySCF dicts."""
    unique_elems = sorted(set(case.elements))
    basis_dict = {}
    ecp_dict = {}
    for sym in unique_elems:
        z = SYMBOL_TO_Z[sym]
        nwchem_str = bse.get_basis(
            case.basis,
            elements=[z],
            fmt="nwchem",
            uncontract_spdf=True,
            header=False,
        )
        basis_dict[sym] = gto_mod.basis.parse(nwchem_str)
        if case.requires_ecp:
            try:
                ecp_parsed = gto_mod.basis.parse_ecp(nwchem_str)
                if ecp_parsed:
                    ecp_dict[sym] = ecp_parsed
            except Exception:
                pass
    return basis_dict, (ecp_dict or None)


def _run_pyscf_case(
    case: EvalCase,
    with_grad: bool = True,
    save_density: bool = True,
    check_stability: bool = False,
    eri_norm_max_nao: int = 80,
) -> ReferenceData:
    """Run PySCF on a single EvalCase and return ReferenceData."""
    try:
        import pyscf
        from pyscf import gto, scf
    except ImportError as exc:
        raise RuntimeError(
            "PySCF is required to generate reference data. "
            "Install it with: pip install pyscf"
        ) from exc

    t0 = time.perf_counter()
    atoms = _read_xyz_atoms(EVALSET_DIR / case.xyz_relpath)
    basis_dict, ecp_dict = _bse_pyscf_basis_and_ecp(case, gto)

    pmol = gto.M(
        atom=atoms,
        basis=basis_dict,
        ecp=ecp_dict,
        unit="angstrom",
        charge=case.charge,
        spin=case.spin,
        cart=not case.spherical,
        verbose=0,
    )

    # Deterministic integral fingerprints (independent of SCF guess)
    S = pmol.intor("int1e_ovlp")
    T = pmol.intor("int1e_kin")
    V = pmol.intor("int1e_nuc")
    if ecp_dict:
        V = V + pmol.intor("ECPscalar")
    H_core = T + V

    int_norms: Dict[str, float] = {
        "S_fro": float(np.linalg.norm(S)),
        "T_fro": float(np.linalg.norm(T)),
        "V_fro": float(np.linalg.norm(V)),
        "H_core_fro": float(np.linalg.norm(H_core)),
    }
    if pmol.nao <= eri_norm_max_nao:
        eri = pmol.intor("int2e", aosym="s1")
        int_norms["ERI_fro"] = float(np.linalg.norm(eri))

    # Build SCF driver
    if case.method == "rhf":
        mf = scf.RHF(pmol)
    elif case.method == "uhf":
        mf = scf.UHF(pmol)
    else:
        raise ValueError(f"Unsupported method for PySCF oracle: {case.method}")

    mf.conv_tol = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0

    # Broken-symmetry singlet hint for tagged BS-UHF cases
    dm0 = None
    if case.method == "uhf" and case.spin == 0 and "broken_symmetry" in case.tags:
        dm_a, dm_b = mf.get_init_guess()
        # Break alpha/beta symmetry deterministically on the first off-diagonal block
        eps = 0.05
        n = dm_a.shape[0]
        if n >= 2:
            dm_a = dm_a.copy()
            dm_b = dm_b.copy()
            dm_a[0, n - 1] += eps
            dm_a[n - 1, 0] += eps
            dm_b[0, n - 1] -= eps
            dm_b[n - 1, 0] -= eps
        dm0 = (dm_a, dm_b)

    e_tot = float(mf.kernel(dm0=dm0))

    # Fallback to SOSCF Newton if DIIS failed on hard transition-metal cases
    if not mf.converged:
        mf_newton = mf.newton()
        mf_newton.conv_tol = 1e-11
        mf_newton.max_cycle_macro = 100
        e_tot = float(mf_newton.kernel(dm0=mf.make_rdm1()))
        mf = mf_newton

    stable_internal: Optional[bool] = None
    if check_stability and mf.converged:
        try:
            mo1, _, stable, _ = mf.stability(internal=True, external=False, return_status=True)
            stable_internal = bool(stable)
            if not stable and case.method == "uhf":
                dm_stab = mf.make_rdm1(mo1, mf.mo_occ)
                e_tot = float(mf.kernel(dm0=dm_stab))
                _, _, stable2, _ = mf.stability(internal=True, external=False, return_status=True)
                stable_internal = bool(stable2)
        except Exception:
            stable_internal = None

    e_elec = float(mf.energy_elec()[0])
    e_nuc = float(mf.energy_nuc())

    # Spin contamination <S^2>
    s2: Optional[float] = None
    mult_eff: Optional[float] = None
    if case.method == "uhf":
        s2_val, mult_val = mf.spin_square()
        s2 = float(s2_val)
        mult_eff = float(mult_val)
    else:
        s2 = 0.0
        mult_eff = 1.0

    # Orbital energies
    if case.method == "uhf":
        orb_e = [mf.mo_energy[0].tolist(), mf.mo_energy[1].tolist()]
    else:
        orb_e = mf.mo_energy.tolist()

    # Mulliken charges & dipole
    _, mulliken_q = mf.mulliken_pop(verbose=0)
    dip_debye_vec = mf.dip_moment(unit="Debye", verbose=0)
    dip_au_vec = dip_debye_vec / AU_TO_DEBYE
    dip_mag_debye = float(np.linalg.norm(dip_debye_vec))

    # Analytic gradient
    grad_list: Optional[List[List[float]]] = None
    if with_grad and "grad" in case.tasks and mf.converged:
        g_driver = mf.nuc_grad_method()
        g_driver.verbose = 0
        grad_arr = g_driver.kernel()
        grad_list = grad_arr.tolist()

    # Optionally persist converged density for same-start SCF verification
    density_relpath: Optional[str] = None
    if save_density and mf.converged:
        DENSITY_DIR.mkdir(parents=True, exist_ok=True)
        npz_path = DENSITY_DIR / f"{case.case_id}.npz"
        dm = mf.make_rdm1()
        if case.method == "uhf":
            np.savez_compressed(npz_path, density_alpha=dm[0], density_beta=dm[1])
        else:
            np.savez_compressed(npz_path, density=dm)
        density_relpath = f"densities/{case.case_id}.npz"

    wall_s = time.perf_counter() - t0
    return ReferenceData(
        case_id=case.case_id,
        oracle="pyscf",
        oracle_version=getattr(pyscf, "__version__", "unknown"),
        bse_version=getattr(bse, "__version__", "unknown"),
        basis=case.basis,
        method=case.method,
        spherical=case.spherical,
        n_basis=int(pmol.nao),
        n_electrons=int(pmol.nelectron),
        converged=bool(mf.converged),
        energy_total=e_tot,
        energy_elec=e_elec,
        energy_nuc=e_nuc,
        n_scf_iter=int(getattr(mf, "cycles", -1)),
        s2=s2,
        multiplicity_eff=mult_eff,
        stable_internal=stable_internal,
        orbital_energies=orb_e,
        mulliken_charges=[float(x) for x in mulliken_q],
        dipole_au=[float(x) for x in dip_au_vec],
        dipole_debye=dip_mag_debye,
        integral_norms=int_norms,
        overlap_diag=S.diagonal()[:16].tolist(),
        kinetic_diag=T.diagonal()[:16].tolist(),
        nuclear_diag=V.diagonal()[:16].tolist(),
        gradient_ha_bohr=grad_list,
        density_npz=density_relpath,
        wall_time_s=wall_s,
    )


def filter_cases(
    cases: Sequence[EvalCase],
    tiers: Optional[Sequence[str]] = None,
    tags: Optional[Sequence[str]] = None,
    metal_rows: Optional[Sequence[str]] = None,
    phases: Optional[Sequence[str]] = None,
    bases: Optional[Sequence[str]] = None,
    case_ids: Optional[Sequence[str]] = None,
    max_nao: Optional[int] = None,
) -> List[EvalCase]:
    """Filter eval cases by CLI criteria."""
    out: List[EvalCase] = []
    for c in cases:
        if tiers and c.tier not in tiers:
            continue
        if tags and not all(t in c.tags for t in tags):
            continue
        if metal_rows:
            row = c.metal_row or "main_group"
            if row not in metal_rows:
                continue
        if phases and c.capability_phase not in phases:
            continue
        if bases and c.basis.lower() not in {b.lower() for b in bases}:
            continue
        if case_ids and c.case_id not in case_ids:
            continue
        if max_nao is not None and c.n_basis > max_nao:
            continue
        out.append(c)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate PySCF reference data for JAX-QC evalset.")
    p.add_argument("--tier", action="append", choices=["smoke", "standard", "heavy", "stress"])
    p.add_argument("--tag", action="append", help="Require tag (can be repeated, AND semantics)")
    p.add_argument("--metal-row", action="append", choices=["main_group", "3d", "4d", "5d"])
    p.add_argument("--phase", action="append", choices=["phase_a", "phase_b", "phase_c"])
    p.add_argument("--basis", action="append")
    p.add_argument("--case-id", action="append")
    p.add_argument("--max-nao", type=int, default=None, help="Skip cases with n_basis > max-nao")
    p.add_argument("--with-grad", action="store_true", help="Also compute analytic gradients")
    p.add_argument("--save-density", action="store_true", help="Save converged density .npz for same-start checks")
    p.add_argument("--check-stability", action="store_true", help="Run internal SCF stability analysis")
    p.add_argument("--overwrite", action="store_true", help="Re-generate even if JSON already exists")
    p.add_argument("--dry-run", action="store_true", help="List matching cases without running PySCF")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cases = load_manifest()
    selected = filter_cases(
        cases,
        tiers=args.tier,
        tags=args.tag,
        metal_rows=args.metal_row,
        phases=args.phase,
        bases=args.basis,
        case_ids=args.case_id,
        max_nao=args.max_nao,
    )
    print(f"Matched {len(selected)} / {len(cases)} cases.")
    if args.dry_run:
        for c in selected:
            print(
                f"  {c.case_id:<36} tier={c.tier:<8} phase={c.capability_phase} "
                f"nao={c.n_basis:>3d} max_l={c.max_l} ecp={c.requires_ecp}"
            )
        return 0

    REF_DIR.mkdir(parents=True, exist_ok=True)
    generated = 0
    skipped = 0
    failed = 0
    for idx, case in enumerate(selected, 1):
        out_path = REF_DIR / f"{case.case_id}.json"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        print(f"[{idx}/{len(selected)}] Running PySCF: {case.case_id} (nao={case.n_basis}) ...", flush=True)
        try:
            ref = _run_pyscf_case(
                case,
                with_grad=args.with_grad,
                save_density=args.save_density,
                check_stability=args.check_stability,
            )
            out_path.write_text(json.dumps(ref.to_dict(), indent=2) + "\n", encoding="utf-8")
            generated += 1
            print(
                f"    E = {ref.energy_total:.10f} Ha | conv={ref.converged} | "
                f"<S^2>={ref.s2} | {ref.wall_time_s:.2f}s"
            )
        except Exception as exc:
            failed += 1
            print(f"    ERROR: {exc}", file=sys.stderr)

    print(f"Done: generated={generated}, skipped={skipped}, failed={failed}.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
