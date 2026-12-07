"""Aggregation, status classification, and reporting for JAX-QC eval runs."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from evalset.schema import EvalCase, EvalOutcome, EvalStatus, ReactionCase, ReferenceData

HARTREE_TO_KCAL_MOL = 627.5094740631


def evaluate_reactions(
    reactions: Iterable[ReactionCase],
    outcomes_by_id: Dict[str, EvalOutcome],
    refs_by_id: Dict[str, ReferenceData],
) -> List[Dict[str, object]]:
    """Compute paired reaction / spin-splitting energies and compare to oracle."""
    results: List[Dict[str, object]] = []
    for rxn in reactions:
        missing = [
            t.case_id
            for t in rxn.terms
            if t.case_id not in outcomes_by_id
            or outcomes_by_id[t.case_id].energy_total is None
        ]
        if missing:
            results.append(
                {
                    "reaction_id": rxn.reaction_id,
                    "name": rxn.name,
                    "kind": rxn.kind,
                    "basis": rxn.basis,
                    "status": "SKIPPED",
                    "reason": f"Missing evaluated cases: {missing}",
                    "delta_e_kcal": None,
                    "ref_delta_e_kcal": None,
                    "err_kcal": None,
                }
            )
            continue

        de_ha = sum(
            t.coeff * float(outcomes_by_id[t.case_id].energy_total)  # type: ignore[arg-type]
            for t in rxn.terms
        )
        de_kcal = de_ha * HARTREE_TO_KCAL_MOL

        all_have_ref = all(t.case_id in refs_by_id for t in rxn.terms)
        if all_have_ref:
            ref_ha = sum(
                t.coeff * float(refs_by_id[t.case_id].energy_total) for t in rxn.terms
            )
            ref_kcal = ref_ha * HARTREE_TO_KCAL_MOL
            err_kcal = abs(de_kcal - ref_kcal)
            status = "PASS" if err_kcal <= rxn.tol_kcal_mol else "FAIL"
        else:
            ref_kcal = None
            err_kcal = None
            status = "PASS_NO_ORACLE"

        results.append(
            {
                "reaction_id": rxn.reaction_id,
                "name": rxn.name,
                "kind": rxn.kind,
                "basis": rxn.basis,
                "status": status,
                "reason": "",
                "delta_e_kcal": de_kcal,
                "ref_delta_e_kcal": ref_kcal,
                "err_kcal": err_kcal,
            }
        )
    return results


def summarize_outcomes(outcomes: List[EvalOutcome]) -> Dict[str, object]:
    """Compute aggregate statistics overall and broken down by category/row."""
    counts = Counter(o.status for o in outcomes)
    by_category: Dict[str, Counter] = defaultdict(Counter)
    by_metal_row: Dict[str, Counter] = defaultdict(Counter)

    e_errs: List[float] = []
    g_errs: List[float] = []
    d_errs: List[float] = []
    total_time = 0.0

    for o in outcomes:
        by_category[o.category][o.status] += 1
        by_metal_row[o.metal_row or "main_group"][o.status] += 1
        if o.delta_e_uh is not None and o.status != EvalStatus.LOCAL_MINIMUM.value:
            e_errs.append(abs(o.delta_e_uh))
        if o.grad_max_err is not None:
            g_errs.append(abs(o.grad_max_err))
        if o.dipole_err_debye is not None:
            d_errs.append(abs(o.dipole_err_debye))
        if o.time_total_s is not None:
            total_time += o.time_total_s

    attempted = sum(
        1 for o in outcomes if o.status != EvalStatus.UNSUPPORTED.value
    )
    converged_n = sum(1 for o in outcomes if o.converged is True)

    return {
        "total_cases": len(outcomes),
        "attempted_cases": attempted,
        "status_counts": dict(counts),
        "convergence_rate": (converged_n / attempted) if attempted else 0.0,
        "energy_mae_uh": (sum(e_errs) / len(e_errs)) if e_errs else None,
        "energy_max_err_uh": max(e_errs) if e_errs else None,
        "grad_max_err": max(g_errs) if g_errs else None,
        "dipole_max_err_debye": max(d_errs) if d_errs else None,
        "total_wall_time_s": total_time,
        "by_category": {k: dict(v) for k, v in sorted(by_category.items())},
        "by_metal_row": {k: dict(v) for k, v in sorted(by_metal_row.items())},
    }


def _fmt_opt(val: Optional[float], fmt: str, default: str = "-") -> str:
    if val is None:
        return default
    return format(val, fmt)


def format_markdown_report(
    outcomes: List[EvalOutcome],
    reaction_results: Optional[List[Dict[str, object]]] = None,
) -> str:
    """Render a concise Markdown report suitable for PR comments or logs."""
    summary = summarize_outcomes(outcomes)
    lines: List[str] = [
        "# JAX-QC Evalset Report",
        "",
        f"- **Total cases**: {summary['total_cases']} "
        f"(attempted: {summary['attempted_cases']})",
        f"- **Status breakdown**: `{summary['status_counts']}`",
        f"- **SCF convergence rate (attempted)**: {summary['convergence_rate'] * 100:.1f}%",
        f"- **Energy MAE / Max (uHa)**: "
        f"{_fmt_opt(summary['energy_mae_uh'], '.3f')} / "
        f"{_fmt_opt(summary['energy_max_err_uh'], '.3f')}",
        f"- **Gradient Max Error (Ha/Bohr)**: "
        f"{_fmt_opt(summary['grad_max_err'], '.2e')}",
        f"- **Dipole Max Error (Debye)**: "
        f"{_fmt_opt(summary['dipole_max_err_debye'], '.2e')}",
        f"- **Total wall time**: {summary['total_wall_time_s']:.2f} s",
        "",
        "## Breakdown by Metal Row",
        "",
        "| Row | Counts |",
        "|---|---|",
    ]
    for row, cnts in summary["by_metal_row"].items():  # type: ignore[union-attr]
        lines.append(f"| `{row}` | `{cnts}` |")

    lines.extend(
        [
            "",
            "## Case Results",
            "",
            "| Case ID | Row | Method | Basis | nao | Status | dE (uHa) | Same-Start dE (uHa) | Grad Max | Time (s) | Notes |",
            "|---|---|---|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for o in outcomes:
        row = o.metal_row or "main"
        lines.append(
            f"| `{o.case_id}` | {row} | {o.method} | {o.basis} | {o.n_basis} | "
            f"**{o.status}** | {_fmt_opt(o.delta_e_uh, '.2f')} | "
            f"{_fmt_opt(o.same_start_delta_e_uh, '.2f')} | "
            f"{_fmt_opt(o.grad_max_err, '.1e')} | "
            f"{_fmt_opt(o.time_total_s, '.2f')} | {o.reason} |"
        )

    if reaction_results:
        lines.extend(
            [
                "",
                "## Reactions & Spin-State Splittings",
                "",
                "| Reaction ID | Kind | Basis | Status | dE (kcal/mol) | Ref (kcal/mol) | Err (kcal/mol) |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for r in reaction_results:
            lines.append(
                f"| `{r['reaction_id']}` | {r['kind']} | {r['basis']} | **{r['status']}** | "
                f"{_fmt_opt(r['delta_e_kcal'], '.3f')} | "  # type: ignore[arg-type]
                f"{_fmt_opt(r['ref_delta_e_kcal'], '.3f')} | "  # type: ignore[arg-type]
                f"{_fmt_opt(r['err_kcal'], '.4f')} |"  # type: ignore[arg-type]
            )

    return "\n".join(lines) + "\n"


def format_terminal_table(outcomes: List[EvalOutcome]) -> str:
    """Compact ASCII table for interactive CLI inspection."""
    header = (
        f"{'Case ID':<34} {'Row':<5} {'Meth':<4} {'Basis':<10} {'nao':>4} "
        f"{'Status':<15} {'dE(uHa)':>9} {'Time(s)':>8}  Reason"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for o in outcomes:
        row = o.metal_row or "main"
        rows.append(
            f"{o.case_id:<34} {row:<5} {o.method:<4} {o.basis:<10} {o.n_basis:>4d} "
            f"{o.status:<15} {_fmt_opt(o.delta_e_uh, '.2f'):>9} "
            f"{_fmt_opt(o.time_total_s, '.2f'):>8}  {o.reason}"
        )
    summary = summarize_outcomes(outcomes)
    rows.append(sep)
    rows.append(
        f"Total: {summary['total_cases']} | Attempted: {summary['attempted_cases']} | "
        f"Counts: {summary['status_counts']} | Wall: {summary['total_wall_time_s']:.2f}s"
    )
    return "\n".join(rows)
