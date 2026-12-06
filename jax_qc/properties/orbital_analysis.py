"""Orbital energy analysis.

Extracts physically meaningful quantities from the converged MO
energies: HOMO/LUMO identification, gap, and occupation summary.

Supports both RHF and UHF (both ``'alpha'`` and ``'beta'`` spin channels)
and handles zero-occupied-orbital edge cases (e.g. H atom beta channel or
0-electron cations).

FP: Foldable — pure functions over the orbital_energies array.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import jax.numpy as jnp

from jax_qc.core.types import Molecule, SCFResult


class OrbitalInfo(NamedTuple):
    """Summary of orbital energies and occupations.

    Fields:
        orbital_energies: (n_basis,) sorted eigenvalues in Hartree.
        occupations:      (n_basis,) occupation numbers (2.0/0.0 for RHF,
                          1.0/0.0 for UHF spin channel).
        homo_energy:      energy of the highest occupied MO (None if n_occ == 0).
        lumo_energy:      energy of the lowest unoccupied MO (None if all occupied).
        homo_lumo_gap:    LUMO - HOMO in Hartree (None if either is missing).
        homo_index:       index of the HOMO (None if n_occ == 0).
        lumo_index:       index of the LUMO (None if all occupied).
    """

    orbital_energies: jnp.ndarray
    occupations: jnp.ndarray
    homo_energy: Optional[float]
    lumo_energy: Optional[float]
    homo_lumo_gap: Optional[float]
    homo_index: Optional[int]
    lumo_index: Optional[int]


def orbital_analysis(
    result: SCFResult,
    mol: Molecule,
    spin_channel: str = "alpha",
) -> OrbitalInfo:
    """Analyze orbital energies from a converged SCF result.

    FP: Foldable — pure function of the SCFResult and Molecule.

    Args:
        result:       converged SCF result (RHF or UHF).
        mol:          the Molecule (provides electron counts).
        spin_channel: for UHF, ``'alpha'`` (default) or ``'beta'``.
                      Ignored for RHF.

    Returns:
        OrbitalInfo named tuple with HOMO/LUMO energies and gap.
    """
    is_uhf = (
        getattr(result, "method", "rhf").lower() == "uhf"
        or mol.spin != 0
        or result.orbital_energies_beta is not None
    )

    if not is_uhf:
        orb_e = result.state.orbital_energies
        n_occ = mol.n_electrons // 2
        occ_val = 2.0
    else:
        channel = spin_channel.lower()
        if channel == "alpha":
            orb_e = (
                result.orbital_energies_alpha
                if result.orbital_energies_alpha is not None
                else result.state.orbital_energies
            )
            n_occ = mol.n_alpha
        elif channel == "beta":
            if result.orbital_energies_beta is None:
                raise ValueError(
                    "Beta orbital energies are not available on this SCFResult."
                )
            orb_e = result.orbital_energies_beta
            n_occ = mol.n_beta
        else:
            raise ValueError(
                f"Unknown spin_channel {spin_channel!r}; expected 'alpha' or 'beta'."
            )
        occ_val = 1.0

    n_basis = int(orb_e.shape[0])
    occ = jnp.zeros((n_basis,), dtype=jnp.float64)
    if n_occ > 0:
        occ = occ.at[:n_occ].set(occ_val)
        homo_idx: Optional[int] = n_occ - 1
        homo_e: Optional[float] = float(orb_e[homo_idx])
    else:
        homo_idx = None
        homo_e = None

    if n_occ < n_basis:
        lumo_idx: Optional[int] = n_occ
        lumo_e: Optional[float] = float(orb_e[lumo_idx])
    else:
        lumo_idx = None
        lumo_e = None

    gap = (lumo_e - homo_e) if (homo_e is not None and lumo_e is not None) else None

    return OrbitalInfo(
        orbital_energies=orb_e,
        occupations=occ,
        homo_energy=homo_e,
        lumo_energy=lumo_e,
        homo_lumo_gap=gap,
        homo_index=homo_idx,
        lumo_index=lumo_idx,
    )
