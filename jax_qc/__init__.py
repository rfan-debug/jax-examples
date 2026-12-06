"""JAX-QC: A functional quantum chemistry framework in JAX.

Steps 1-5 provide RHF and UHF SCF on closed- and open-shell molecules.
Step 6 adds post-SCF properties (Mulliken, dipole, orbital analysis)
and a high-level convenience API.
Step 7 adds nuclear gradients (analytic and numerical).
Step 8 adds geometry optimization (BFGS) and numerical Hessian.
"""

import jax

jax.config.update("jax_enable_x64", True)

# --- Core types ---
from jax_qc.core.types import (
    Primitive,
    Shell,
    BasisSet,
    Molecule,
    IntegralSet,
    SCFState,
    SCFResult,
    CalcConfig,
)

# --- Low-level pipeline ---
from jax_qc.basis.build import build_basis_set
from jax_qc.integrals.interface import compute_integrals, compute_integrals_from_coords
from jax_qc.io.xyz import read_xyz, write_xyz
from jax_qc.profiling.timer import StageTimer
from jax_qc.profiling.report import format_report
from jax_qc.scf.interface import run_scf
from jax_qc.scf.rhf import run_rhf
from jax_qc.scf.uhf import run_uhf

# --- Properties ---
from jax_qc.properties.mulliken import (
    mulliken_charges,
    mulliken_analysis,
    mulliken_spin_populations,
)
from jax_qc.properties.dipole import (
    compute_dipole_integrals,
    dipole_moment,
    dipole_moment_debye,
)
from jax_qc.properties.orbital_analysis import orbital_analysis, OrbitalInfo

# --- High-level convenience API ---
from jax_qc.io.input_parser import build_molecule, energy, run, run_xyz

# --- Gradients ---
from jax_qc.grad.interface import compute_gradient
from jax_qc.grad.numerical_grad import numerical_gradient
from jax_qc.grad.rhf_grad import rhf_gradient, uhf_gradient

# --- Geometry optimization ---
from jax_qc.geomopt.interface import optimize_geometry
from jax_qc.geomopt.optimizer import OptResult
from jax_qc.geomopt.hessian import numerical_hessian

__all__ = [
    # Types
    "Primitive",
    "Shell",
    "BasisSet",
    "Molecule",
    "IntegralSet",
    "SCFState",
    "SCFResult",
    "CalcConfig",
    "OrbitalInfo",
    # Low-level pipeline
    "build_basis_set",
    "compute_integrals",
    "compute_integrals_from_coords",
    "read_xyz",
    "write_xyz",
    "StageTimer",
    "format_report",
    "run_scf",
    "run_rhf",
    "run_uhf",
    # Properties
    "mulliken_charges",
    "mulliken_analysis",
    "mulliken_spin_populations",
    "compute_dipole_integrals",
    "dipole_moment",
    "dipole_moment_debye",
    "orbital_analysis",
    # Convenience API
    "build_molecule",
    "energy",
    "run",
    "run_xyz",
    # Gradients
    "compute_gradient",
    "numerical_gradient",
    "rhf_gradient",
    "uhf_gradient",
    # Geometry optimization
    "optimize_geometry",
    "OptResult",
    "numerical_hessian",
]

__version__ = "0.1.0"
