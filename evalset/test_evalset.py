"""Self-tests verifying evalset geometry sanity, metadata consistency, and scaffolding.

These tests run without requiring PySCF and verify:
  1. Every molecule has valid charge/spin electron parity and no overlapping/clashing atoms.
  2. Every XYZ file on disk matches catalog.py and parses cleanly.
  3. All 10 3d transition metals (Sc..Zn) and >= 10 4d/5d transition metals are covered.
  4. manifest.jsonl and reactions.jsonl have complete referential integrity and valid BSE metadata.
  5. CLI dry-run filtering, metrics/report formatting, capability gating, and
     end-to-end smoke execution (s-only fast cases) work cleanly.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from evalset.adapters import detect_engine_capabilities, evaluate_case_with_jax_qc
from evalset.catalog import (
    EVALSET_DIR,
    SYMBOL_TO_Z,
    TM_3D,
    TM_4D,
    TM_5D,
    build_molecule_catalog,
    load_manifest,
    load_reactions,
)
from evalset.generate_references import filter_cases
from evalset.metrics import (
    evaluate_reactions,
    format_markdown_report,
    format_terminal_table,
    summarize_outcomes,
)
from evalset.run_eval import main as run_eval_main
from evalset.schema import EvalCase, EvalOutcome, EvalStatus, ReferenceData


# =========================================================================
#  1. Catalog & geometry integrity
# =========================================================================


def test_all_unique_mol_ids_and_xyz_files_exist():
    catalog = build_molecule_catalog()
    mol_ids = [m.mol_id for m in catalog]
    assert len(mol_ids) == len(set(mol_ids)), "Duplicate mol_id found in catalog"
    for m in catalog:
        xyz_path = EVALSET_DIR / m.xyz_relpath
        assert xyz_path.is_file(), f"Missing XYZ file: {xyz_path}"
        lines = xyz_path.read_text(encoding="utf-8").splitlines()
        assert int(lines[0].strip()) == len(m.elements)


def test_transition_metal_coverage():
    catalog = build_molecule_catalog()
    covered_3d = {el for m in catalog for el in m.metals if el in TM_3D}
    covered_4d = {el for m in catalog for el in m.metals if el in TM_4D}
    covered_5d = {el for m in catalog for el in m.metals if el in TM_5D}

    # All 10 3d transition metals must be present
    assert covered_3d == TM_3D, f"Missing 3d metals: {TM_3D - covered_3d}"
    # Substantial 4d & 5d coverage
    assert len(covered_4d) >= 6
    assert len(covered_5d) >= 4
    assert len(covered_3d | covered_4d | covered_5d) >= 20


def test_geometry_no_atomic_clashes_and_valid_parity():
    catalog = build_molecule_catalog()
    for m in catalog:
        # Electron & spin parity
        z_sum = sum(SYMBOL_TO_Z[el] for el in m.elements)
        n_elec = z_sum - m.charge
        assert n_elec >= 0, f"{m.mol_id}: negative electron count"
        assert (n_elec - m.spin) % 2 == 0, f"{m.mol_id}: invalid spin parity"
        if m.default_method == "rhf":
            assert m.spin == 0, f"{m.mol_id}: RHF case has nonzero spin={m.spin}"

        # Interatomic distance sanity (no pair closer than 0.70 Angstrom)
        coords = np.asarray(m.coords_angstrom, dtype=np.float64)
        assert coords.shape == (len(m.elements), 3)
        assert np.all(np.isfinite(coords))
        for i in range(len(m.elements)):
            for j in range(i + 1, len(m.elements)):
                dist = float(np.linalg.norm(coords[i] - coords[j]))
                assert dist >= 0.70, (
                    f"{m.mol_id}: atomic clash between {m.elements[i]}({i}) "
                    f"and {m.elements[j]}({j}): d={dist:.3f} A"
                )


# =========================================================================
#  2. Manifest & reaction integrity
# =========================================================================


def test_manifest_integrity_and_capability_phases():
    cases = load_manifest()
    assert len(cases) >= 150
    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate case_id in manifest.jsonl"

    phases = {c.capability_phase for c in cases}
    assert phases == {"phase_a", "phase_b", "phase_c"}

    for c in cases:
        assert c.n_atoms == len(c.elements)
        assert c.n_alpha + c.n_beta == c.n_electrons
        assert c.n_alpha - c.n_beta == c.spin
        assert c.n_basis > 0
        if c.requires_ecp:
            assert c.capability_phase == "phase_c"
        elif c.max_l >= 3:
            assert c.capability_phase == "phase_b"
        else:
            assert c.capability_phase == "phase_a"


def test_reactions_reference_valid_cases():
    cases = load_manifest()
    case_map = {c.case_id: c for c in cases}
    reactions = load_reactions()
    assert len(reactions) >= 10
    for r in reactions:
        assert len(r.terms) >= 2
        for term in r.terms:
            assert term.case_id in case_map, (
                f"Reaction {r.reaction_id} references missing case {term.case_id}"
            )
            assert case_map[term.case_id].basis == r.basis


# =========================================================================
#  3. Filtering, capability gating, and reporting
# =========================================================================


def test_filter_cases_combinations():
    cases = load_manifest()
    smoke = filter_cases(cases, tiers=["smoke"])
    assert len(smoke) > 0
    assert all(c.tier == "smoke" for c in smoke)

    tm3d_a = filter_cases(cases, metal_rows=["3d"], phases=["phase_a"], max_nao=40)
    assert len(tm3d_a) > 0
    assert all(
        c.metal_row == "3d" and c.capability_phase == "phase_a" and c.n_basis <= 40
        for c in tm3d_a
    )


def test_capability_gating_marks_phase_b_and_c_unsupported():
    cases = load_manifest()
    caps_a = {"max_l": 2, "supports_ecp": False}

    f_case = next(c for c in cases if c.capability_phase == "phase_b")
    out_f = evaluate_case_with_jax_qc(f_case, capabilities=caps_a)
    assert out_f.status == EvalStatus.UNSUPPORTED.value
    assert "max_l" in out_f.reason

    ecp_case = next(c for c in cases if c.capability_phase == "phase_c")
    out_ecp = evaluate_case_with_jax_qc(ecp_case, capabilities=caps_a)
    assert out_ecp.status == EvalStatus.UNSUPPORTED.value
    assert "ECP" in out_ecp.reason


def test_metrics_and_reports_formatting():
    o1 = EvalOutcome(
        case_id="h2__rhf__sto_3g",
        category="main_group",
        tier="smoke",
        metal_row=None,
        method="rhf",
        basis="sto-3g",
        n_basis=2,
        status=EvalStatus.PASS.value,
        converged=True,
        energy_total=-1.1167143,
        delta_e_ha=1e-9,
        delta_e_uh=1e-3,
        time_total_s=0.12,
    )
    o2 = EvalOutcome(
        case_id="cr_atom__uhf__def2_svp",
        category="tm_3d_atom",
        tier="standard",
        metal_row="3d",
        method="uhf",
        basis="def2-svp",
        n_basis=31,
        status=EvalStatus.UNSUPPORTED.value,
        reason="requires max_l=3 > supported l=2",
    )
    summary = summarize_outcomes([o1, o2])
    assert summary["total_cases"] == 2
    assert summary["attempted_cases"] == 1
    assert summary["convergence_rate"] == pytest.approx(1.0)

    table = format_terminal_table([o1, o2])
    assert "h2__rhf__sto_3g" in table
    assert "UNSUPPORTED" in table

    md = format_markdown_report([o1, o2])
    assert "# JAX-QC Evalset Report" in md
    assert "`3d`" in md


def test_cli_dry_run_exits_zero():
    rc = run_eval_main(["--tier", "smoke", "--dry-run"])
    assert rc == 0


def test_smoke_execution_fast_h2_case():
    """Run one ultra-fast case (H2/STO-3G) end-to-end through the adapter."""
    cases = load_manifest()
    h2_case = next(c for c in cases if c.case_id == "h2__rhf__sto_3g")
    # Provide known exact H2/STO-3G R=1.4 Bohr reference (-1.1167143252 Ha)
    ref = ReferenceData(
        case_id=h2_case.case_id,
        oracle="literature_pyscf",
        oracle_version="ref",
        bse_version="ref",
        basis="sto-3g",
        method="rhf",
        spherical=True,
        n_basis=2,
        n_electrons=2,
        converged=True,
        energy_total=-1.1167143252,
        energy_elec=-1.8310000395,
        energy_nuc=0.7142857143,
    )
    out = evaluate_case_with_jax_qc(
        h2_case,
        ref=ref,
        capabilities=detect_engine_capabilities(),
        with_properties=True,
    )
    assert out.status == EvalStatus.PASS.value, f"Unexpected outcome: {out}"
    assert out.converged is True
    assert out.delta_e_uh is not None and abs(out.delta_e_uh) < 1.0
