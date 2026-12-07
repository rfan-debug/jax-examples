"""CLI runner for the JAX-QC evaluation suite.

Examples:
    # List cases without executing
    python -m evalset.run_eval --tier smoke --dry-run

    # Run smoke tier (fast main-group + 3d transition metals)
    python -m evalset.run_eval --tier smoke

    # Run all currently supported (Phase A) 3d transition-metal cases up to 40 AOs
    python -m evalset.run_eval --metal-row 3d --phase phase_a --max-nao 40

    # Run with properties + gradients and save Markdown & JSON reports
    python -m evalset.run_eval --tier smoke --with-properties --with-grad \
        --out-md evalset/report.md --out-json evalset/report.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List, Optional, Sequence

from evalset.adapters import detect_engine_capabilities, evaluate_case_with_jax_qc
from evalset.catalog import EVALSET_DIR, load_manifest, load_reactions
from evalset.generate_references import REF_DIR, filter_cases
from evalset.metrics import (
    evaluate_reactions,
    format_markdown_report,
    format_terminal_table,
    summarize_outcomes,
)
from evalset.schema import EvalOutcome, EvalStatus, ReferenceData


def load_references(ref_dir: pathlib.Path = REF_DIR) -> Dict[str, ReferenceData]:
    """Load all existing PySCF reference JSON files."""
    refs: Dict[str, ReferenceData] = {}
    if not ref_dir.is_dir():
        return refs
    for path in sorted(ref_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        ref = ReferenceData.from_dict(data)
        refs[ref.case_id] = ref
    return refs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run JAX-QC against the curated evalset.")
    p.add_argument("--tier", action="append", choices=["smoke", "standard", "heavy", "stress"])
    p.add_argument("--tag", action="append", help="Require tag (can be repeated, AND semantics)")
    p.add_argument("--metal-row", action="append", choices=["main_group", "3d", "4d", "5d"])
    p.add_argument("--phase", action="append", choices=["phase_a", "phase_b", "phase_c"])
    p.add_argument("--basis", action="append")
    p.add_argument("--case-id", action="append")
    p.add_argument("--max-nao", type=int, default=None, help="Skip cases with n_basis > max-nao")
    p.add_argument("--integrals-only", action="store_true", help="Only build & verify integrals")
    p.add_argument("--with-properties", action="store_true", help="Also evaluate dipole moments")
    p.add_argument("--with-grad", action="store_true", help="Also evaluate nuclear gradients")
    p.add_argument("--max-scf-iter", type=int, default=128)
    p.add_argument("--scf-conv", type=float, default=1e-10)
    p.add_argument("--damping", type=float, default=0.0)
    p.add_argument("--force", action="store_true", help="Bypass capability gating (try unsupported l/ECP)")
    p.add_argument("--dry-run", action="store_true", help="Show matching cases and capability status without running")
    p.add_argument("--out-json", type=pathlib.Path, default=None, help="Write JSON results to file")
    p.add_argument("--out-md", type=pathlib.Path, default=None, help="Write Markdown report to file")
    p.add_argument("--fail-on-error", action="store_true", help="Return non-zero exit code on any FAIL/ERROR")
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
    refs = load_references()
    caps = detect_engine_capabilities()

    print(
        f"JAX-QC capabilities: max_l={caps['max_l']}, supports_ecp={caps['supports_ecp']} | "
        f"Matched {len(selected)}/{len(cases)} cases | Loaded {len(refs)} oracle refs."
    )

    if args.dry_run:
        for c in selected:
            has_ref = "ref" if c.case_id in refs else "no-ref"
            supported = (not c.requires_ecp or bool(caps["supports_ecp"])) and (
                c.max_l <= int(caps["max_l"])  # type: ignore[arg-type]
            )
            sup_str = "READY" if supported else f"GATED({c.capability_phase})"
            print(
                f"  {c.case_id:<36} tier={c.tier:<8} row={str(c.metal_row or 'main'):<5} "
                f"nao={c.n_basis:>3d} l<={c.max_l} {sup_str:<15} [{has_ref}]"
            )
        return 0

    outcomes: List[EvalOutcome] = []
    for idx, case in enumerate(selected, 1):
        print(
            f"[{idx}/{len(selected)}] {case.case_id} (nao={case.n_basis}, {case.method}/{case.basis}) ...",
            end=" ",
            flush=True,
        )
        outcome = evaluate_case_with_jax_qc(
            case,
            ref=refs.get(case.case_id),
            capabilities=caps,
            run_integrals_only=args.integrals_only,
            with_properties=args.with_properties,
            with_grad=args.with_grad,
            max_scf_iter=args.max_scf_iter,
            scf_conv=args.scf_conv,
            damping=args.damping,
            force=args.force,
        )
        outcomes.append(outcome)
        t_str = f"{outcome.time_total_s:.2f}s" if outcome.time_total_s is not None else "-"
        print(f"{outcome.status} ({t_str}) {outcome.reason}")

    print()
    print(format_terminal_table(outcomes))

    # Evaluate paired reactions / spin splittings whose participants ran
    reactions = load_reactions()
    outcomes_by_id = {o.case_id: o for o in outcomes}
    rxn_results = evaluate_reactions(reactions, outcomes_by_id, refs)
    active_rxns = [r for r in rxn_results if r["status"] != "SKIPPED"]

    if active_rxns:
        print("\nReactions & Spin-State Splittings:")
        for r in active_rxns:
            print(
                f"  {r['reaction_id']:<42} {r['status']:<15} "
                f"dE={r['delta_e_kcal']:.3f} kcal/mol"
            )

    if args.out_json is not None:
        payload = {
            "capabilities": caps,
            "summary": summarize_outcomes(outcomes),
            "outcomes": [o.to_dict() for o in outcomes],
            "reactions": rxn_results,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {args.out_json}")

    if args.out_md is not None:
        md = format_markdown_report(outcomes, active_rxns or None)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report to {args.out_md}")

    if args.fail_on_error:
        bad = {
            EvalStatus.FAIL_INTEGRAL.value,
            EvalStatus.FAIL_ENERGY.value,
            EvalStatus.FAIL_GRADIENT.value,
            EvalStatus.FAIL_DIPOLE.value,
            EvalStatus.ERROR.value,
        }
        if any(o.status in bad for o in outcomes):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
