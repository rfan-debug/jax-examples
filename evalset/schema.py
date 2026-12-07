"""Data schemas for the JAX-QC evaluation suite.

All records are plain JSON-serializable dataclasses so manifests, PySCF
reference files, and evaluation reports stay human-readable, diffable,
and version-controlled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class EvalStatus(str, Enum):
    """Outcome classification for a single eval case.

    Separates genuine numerical discrepancies from SCF local-minimum
    trapping, non-convergence, and unimplemented engine capabilities
    (e.g. f-shells or ECPs on heavy transition metals).
    """

    PASS = "PASS"
    PASS_NO_ORACLE = "PASS_NO_ORACLE"  # ran & converged, no PySCF ref yet
    FAIL_INTEGRAL = "FAIL_INTEGRAL"
    FAIL_ENERGY = "FAIL_ENERGY"
    FAIL_GRADIENT = "FAIL_GRADIENT"
    FAIL_DIPOLE = "FAIL_DIPOLE"
    LOCAL_MINIMUM = "LOCAL_MINIMUM"  # converged to different SCF state / <S^2>
    NOT_CONVERGED = "NOT_CONVERGED"
    UNSUPPORTED = "UNSUPPORTED"  # gated by max_l / ECP / method
    ERROR = "ERROR"  # unexpected runtime exception


@dataclass(frozen=True)
class MoleculeSpec:
    """Chemical specification and geometry provenance for a unique molecule."""

    mol_id: str
    name: str
    formula: str
    category: str  # main_group, tm_3d_atom, tm_3d_small, tm_3d_complex, tm_4d, tm_5d
    xyz_relpath: str  # relative to evalset/
    elements: Tuple[str, ...]
    coords_angstrom: Tuple[Tuple[float, float, float], ...]
    charge: int = 0
    spin: int = 0  # 2S (0=singlet, 1=doublet, 2=triplet, ...)
    default_method: str = "rhf"  # 'rhf' or 'uhf'
    metal_row: Optional[str] = None  # None, '3d', '4d', '5d'
    metals: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    source: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalCase:
    """One runnable (molecule, basis, method) evaluation entry in manifest.jsonl."""

    case_id: str
    mol_id: str
    name: str
    category: str
    xyz_relpath: str
    elements: List[str]
    charge: int
    spin: int
    method: str  # 'rhf' or 'uhf'
    basis: str
    spherical: bool
    tier: str  # 'smoke', 'standard', 'heavy', 'stress'
    tasks: List[str]  # subset of ['integrals', 'energy', 'properties', 'grad', 'opt']
    metal_row: Optional[str]
    metals: List[str]
    tags: List[str]
    # Auto-derived from molecule + Basis Set Exchange metadata:
    n_atoms: int
    n_electrons: int
    n_alpha: int
    n_beta: int
    n_basis: int
    max_l: int
    requires_ecp: bool
    capability_phase: str  # 'phase_a' (l<=2, no ECP), 'phase_b' (l>=3, no ECP), 'phase_c' (ECP)
    # Tolerances (defaults match jax_qc plan targets)
    tol_integral: float = 1e-8
    tol_energy_ha: float = 1e-6  # 1 microhartree
    tol_grad_ha_bohr: float = 1e-5
    tol_dipole_debye: float = 1e-3
    tol_s2: float = 1e-3
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalCase":
        return cls(**data)


@dataclass(frozen=True)
class ReactionTerm:
    """One stoichiometric participant in a reaction or spin-splitting energy."""

    case_id: str
    coeff: float  # negative for reactants / low-spin ref, positive for products / high-spin


@dataclass(frozen=True)
class ReactionCase:
    """Derived energy difference (spin splitting, ligand dissociation, binding)."""

    reaction_id: str
    name: str
    kind: str  # 'spin_splitting', 'ligand_dissociation', 'exchange_coupling', 'bond_dissociation'
    basis: str
    tier: str
    terms: List[ReactionTerm]
    tags: List[str] = field(default_factory=list)
    tol_kcal_mol: float = 1e-3  # vs PySCF oracle on same level of theory
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reaction_id": self.reaction_id,
            "name": self.name,
            "kind": self.kind,
            "basis": self.basis,
            "tier": self.tier,
            "terms": [asdict(t) for t in self.terms],
            "tags": list(self.tags),
            "tol_kcal_mol": self.tol_kcal_mol,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReactionCase":
        terms = [ReactionTerm(**t) for t in data["terms"]]
        return cls(
            reaction_id=data["reaction_id"],
            name=data["name"],
            kind=data["kind"],
            basis=data["basis"],
            tier=data["tier"],
            terms=terms,
            tags=data.get("tags", []),
            tol_kcal_mol=data.get("tol_kcal_mol", 1e-3),
            notes=data.get("notes", ""),
        )


@dataclass
class ReferenceData:
    """PySCF reference data stored in evalset/references/<case_id>.json."""

    case_id: str
    oracle: str  # e.g. 'pyscf'
    oracle_version: str
    bse_version: str
    basis: str
    method: str
    spherical: bool
    n_basis: int
    n_electrons: int
    converged: bool
    energy_total: float
    energy_elec: float
    energy_nuc: float
    n_scf_iter: int = -1
    s2: Optional[float] = None
    multiplicity_eff: Optional[float] = None
    stable_internal: Optional[bool] = None
    # Orbital energies: list[float] for RHF, [alpha_list, beta_list] for UHF
    orbital_energies: Any = None
    mulliken_charges: Optional[List[float]] = None
    dipole_au: Optional[List[float]] = None
    dipole_debye: Optional[float] = None
    # Deterministic integral fingerprints (independent of SCF initial guess)
    integral_norms: Dict[str, float] = field(default_factory=dict)
    overlap_diag: Optional[List[float]] = None
    kinetic_diag: Optional[List[float]] = None
    nuclear_diag: Optional[List[float]] = None
    # Optional heavy targets
    gradient_ha_bohr: Optional[List[List[float]]] = None
    # Optional converged density (for same-start SCF verification on hard TMs)
    # Stored externally as .npz path relative to references/ to keep JSON light.
    density_npz: Optional[str] = None
    wall_time_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReferenceData":
        return cls(**data)


@dataclass
class EvalOutcome:
    """Result of running a single EvalCase through jax_qc."""

    case_id: str
    category: str
    tier: str
    metal_row: Optional[str]
    method: str
    basis: str
    n_basis: int
    status: str  # EvalStatus.value
    reason: str = ""
    # Observed values
    converged: Optional[bool] = None
    n_scf_iter: Optional[int] = None
    energy_total: Optional[float] = None
    energy_nuc: Optional[float] = None
    s2: Optional[float] = None
    dipole_debye: Optional[float] = None
    # Errors vs oracle (when reference exists)
    integral_rel_err: Dict[str, float] = field(default_factory=dict)
    delta_e_ha: Optional[float] = None
    delta_e_uh: Optional[float] = None  # microhartree
    same_start_delta_e_uh: Optional[float] = None
    delta_s2: Optional[float] = None
    grad_max_err: Optional[float] = None
    dipole_err_debye: Optional[float] = None
    # Performance
    time_basis_s: Optional[float] = None
    time_integrals_s: Optional[float] = None
    time_scf_s: Optional[float] = None
    time_grad_s: Optional[float] = None
    time_total_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
