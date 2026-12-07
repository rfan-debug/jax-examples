# JAX-QC Evaluation Suite (`evalset`)

A structured, tiered evaluation suite for `jax_qc` covering **main-group chemistry** and **20 transition metals** (all 10 `3d` elements `Sc–Zn` plus 10 key `4d/5d` elements `Zr, Mo, Ru, Rh, Pd, Ag, W, Ir, Pt, Au`).

## Design Principles

1. **Two-track separation**:
   - **Engine verification (Oracle = PySCF)**: compares integrals, total/electronic energies, `<S^2>`, dipoles, analytic gradients, and paired reaction energies at the *exact same* geometry, spin, charge, and BSE basis set.
   - **Chemical accuracy (future)**: the same molecular catalog and `reactions.jsonl` (spin-state splittings, CO ligand dissociations, antiferromagnetic exchange couplings) extend naturally to DFT / MP2 / CCSD(T) / relativistic benchmarks.
2. **Automatic capability gating** (`capability_phase`):
   - `phase_a`: `max_l <= 2`, no ECP (e.g., `sto-3g`, `def2-sv(p)` on 3d metals, `sto-3g` on 4d metals) — runnable immediately.
   - `phase_b`: requires `l >= 3` (`f`-shells), no ECP (e.g., `def2-svp` on 3d metals, `x2c-svpall` all-electron on 5d metals).
   - `phase_c`: requires ECP integrals (e.g., `def2-svp` on 4d/5d metals).
   - `adapters.py` probes `jax_qc` dynamically, so gated cases unlock automatically as new features land.
3. **Transition-metal 3-level diagnosis**:
   - **Level 1 (Integrals)**: compares Frobenius norms of `S, T, V, H_core, ERI` (deterministic, guess-independent).
   - **Level 2 (Same-start Fock/energy)**: evaluates `jax_qc` Fock & energy directly at the saved PySCF converged density (`references/densities/*.npz`).
   - **Level 3 (End-to-end SCF)**: separates genuine bugs (`FAIL_INTEGRAL`, `FAIL_ENERGY`, `FAIL_GRADIENT`) from transition-metal SCF local-minimum trapping (`LOCAL_MINIMUM`) and non-convergence (`NOT_CONVERGED`).

## Directory Layout

```text
evalset/
├── catalog.py              # Programmatic geometry + manifest + reaction builder
├── schema.py               # Typed schemas (EvalCase, ReferenceData, EvalOutcome, ReactionCase)
├── manifest.jsonl          # 208 (molecule, basis, method) cases with BSE metadata
├── reactions.jsonl         # 17 paired spin-splitting / ligand-dissociation / exchange cases
├── geometries/             # Standard Angstrom XYZ files
│   ├── main_group/         # 21 systems (closed-shell, radicals, ions, benzene, stretched H2)
│   ├── tm_3d/              # 55 systems across Sc..Zn (atoms/ions, small inorganics, complexes, M-N4, dimers)
│   └── tm_4d_5d/           # 12 systems across Zr, Mo, Ru, Rh, Pd, Ag, W, Ir, Pt, Au
├── references/             # Offline PySCF JSON oracles + optional density .npz files
├── generate_references.py  # Offline PySCF oracle generator (uses exact BSE basis strings)
├── adapters.py             # jax_qc adapter with capability detection & 3-level diagnostics
├── metrics.py              # Outcome aggregation, reaction eval, terminal & Markdown reports
├── run_eval.py             # CLI runner
└── test_evalset.py         # Geometry, parity, BSE metadata, and runner self-tests
```

## Quick Start

```bash
# 1. Inspect matching cases without running calculations
python -m evalset.run_eval --tier smoke --dry-run
python -m evalset.run_eval --metal-row 3d --phase phase_a --max-nao 40 --dry-run

# 2. Generate PySCF oracle references (on any machine with pyscf installed)
python -m evalset.generate_references --tier smoke --with-grad --save-density
python -m evalset.generate_references --phase phase_a --max-nao 60 --save-density --check-stability

# 3. Run jax_qc evaluation and emit reports
python -m evalset.run_eval --tier smoke --with-properties --with-grad \
    --out-md evalset/report_smoke.md --out-json evalset/report_smoke.json

# 4. Run 3d transition-metal integrals-only check (fast, guess-independent)
python -m evalset.run_eval --metal-row 3d --phase phase_a --max-nao 40 --integrals-only

# 5. Re-materialize geometries / manifests after editing catalog.py
python -m evalset.catalog

# 6. Validate evalset integrity (geometries, distances, parity, BSE metadata)
pytest evalset/test_evalset.py -v
```
