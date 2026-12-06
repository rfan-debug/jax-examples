"""Molecular integrals (Applicative).

Pure-JAX batched McMurchie-Davidson integral engine for arbitrary angular
momentum: overlap (S), kinetic (T), nuclear attraction (V), dipole (M),
two-electron repulsion (ERI), and nuclear repulsion (E_nuc).
"""

from jax_qc.integrals.boys import boys_f0, boys_fn, boys_fn_all
from jax_qc.integrals.gaussian_product import (
    distance_squared,
    gaussian_product_center,
    gaussian_product_exponent,
)
from jax_qc.integrals.overlap import compute_overlap_matrix, overlap_primitive_ss
from jax_qc.integrals.kinetic import compute_kinetic_matrix, kinetic_primitive_ss
from jax_qc.integrals.nuclear import (
    compute_nuclear_matrix,
    nuclear_primitive_ss,
    nuclear_repulsion_energy,
)
from jax_qc.integrals.eri import compute_eri_tensor, eri_primitive_ssss
from jax_qc.integrals.interface import (
    compute_integrals,
    compute_integrals_from_coords,
)

__all__ = [
    "boys_f0",
    "boys_fn",
    "boys_fn_all",
    "distance_squared",
    "gaussian_product_center",
    "gaussian_product_exponent",
    "compute_overlap_matrix",
    "overlap_primitive_ss",
    "compute_kinetic_matrix",
    "kinetic_primitive_ss",
    "compute_nuclear_matrix",
    "nuclear_primitive_ss",
    "nuclear_repulsion_energy",
    "compute_eri_tensor",
    "eri_primitive_ssss",
    "compute_integrals",
    "compute_integrals_from_coords",
]
