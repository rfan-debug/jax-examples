"""Curated molecule catalog and manifest generator for the JAX-QC evalset.

Coverage:
  - Main-group baseline (21 systems): closed-shell, open-shell radicals,
    anions/cations, 3rd-row elements, aromatic COF core, stretched bond.
  - 3d transition metals (ALL 10 elements Sc..Zn):
      * Atoms & ions (15 systems, d^0..d^10, closed-shell & high-spin)
      * Small inorganic molecules, hydrides, oxides, halides, dimers (20 systems)
      * Coordination, organometallic, spin-splitting, M-N4, & dinuclear
        complexes (19 systems)
  - 4d & 5d transition metals (10 key elements: Zr, Mo, Ru, Rh, Pd, Ag,
    W, Ir, Pt, Au — 12 systems).

Running this module as a script writes:
  - evalset/geometries/<group>/<mol_id>.xyz
  - evalset/manifest.jsonl   (enriched with BSE n_basis / max_l / ECP metadata)
  - evalset/reactions.jsonl  (spin-splitting, ligand dissociation, exchange pairs)
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import basis_set_exchange as bse
import numpy as np

from evalset.schema import EvalCase, MoleculeSpec, ReactionCase, ReactionTerm

EVALSET_DIR = pathlib.Path(__file__).resolve().parent
GEOM_DIR = EVALSET_DIR / "geometries"

BOHR_TO_ANGSTROM = 0.529177210903

ELEMENT_SYMBOLS: Tuple[str, ...] = (
    "X",
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
    "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
)
SYMBOL_TO_Z: Dict[str, int] = {s: i for i, s in enumerate(ELEMENT_SYMBOLS)}

TM_3D = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"}
TM_4D = {"Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"}
TM_5D = {"Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"}


# =========================================================================
#  Geometry builder helpers (all return (elements, coords_angstrom))
# =========================================================================


def _atom(sym: str) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    return (sym,), ((0.0, 0.0, 0.0),)


def _diatomic(
    a: str, b: str, r: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    return (a, b), ((0.0, 0.0, 0.0), (0.0, 0.0, r))


def _linear_aba(
    center: str, ligand: str, r: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    return (center, ligand, ligand), ((0.0, 0.0, 0.0), (0.0, 0.0, r), (0.0, 0.0, -r))


def _bent_aba(
    center: str, ligand: str, r: float, angle_deg: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    half = math.radians(angle_deg / 2.0)
    return (
        (center, ligand, ligand),
        (
            (0.0, 0.0, 0.0),
            (0.0, r * math.sin(half), -r * math.cos(half)),
            (0.0, -r * math.sin(half), -r * math.cos(half)),
        ),
    )


def _trigonal_planar(
    center: str, ligand: str, r: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    coords = [(0.0, 0.0, 0.0)]
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        coords.append((r * math.cos(ang), r * math.sin(ang), 0.0))
    return (center, ligand, ligand, ligand), tuple(coords)


def _pyramidal_ab3(
    center: str, ligand: str, r: float, angle_deg: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # For C3v AB3 with bond angle theta, cos(theta) = cos^2(alpha) - 0.5*sin^2(alpha)
    # where alpha is angle between bond and C3 axis.
    cos_theta = math.cos(math.radians(angle_deg))
    cos_alpha = math.sqrt(max(0.0, (2.0 * cos_theta + 1.0) / 3.0))
    sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))
    coords = [(0.0, 0.0, 0.0)]
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        coords.append(
            (r * sin_alpha * math.cos(phi), r * sin_alpha * math.sin(phi), -r * cos_alpha)
        )
    return (center, ligand, ligand, ligand), tuple(coords)


def _tetrahedral(
    center: str, ligand: str, r: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    s = r / math.sqrt(3.0)
    coords = (
        (0.0, 0.0, 0.0),
        (s, s, s),
        (s, -s, -s),
        (-s, s, -s),
        (-s, -s, s),
    )
    return (center, ligand, ligand, ligand, ligand), coords


def _square_planar(
    center: str, ligand: str, r: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    coords = (
        (0.0, 0.0, 0.0),
        (r, 0.0, 0.0),
        (-r, 0.0, 0.0),
        (0.0, r, 0.0),
        (0.0, -r, 0.0),
    )
    return (center, ligand, ligand, ligand, ligand), coords


def _tbp_ab5(
    center: str, ligand: str, r_eq: float, r_ax: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    coords = [(0.0, 0.0, 0.0), (0.0, 0.0, r_ax), (0.0, 0.0, -r_ax)]
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        coords.append((r_eq * math.cos(ang), r_eq * math.sin(ang), 0.0))
    return (center,) + (ligand,) * 5, tuple(coords)


def _octahedral_diatomic_ligand(
    metal: str, a: str, b: str, r_ma: float, r_ab: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    dirs = [
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
    ]
    elems = [metal]
    coords = [(0.0, 0.0, 0.0)]
    for dx, dy, dz in dirs:
        elems.extend([a, b])
        coords.append((r_ma * dx, r_ma * dy, r_ma * dz))
        coords.append(((r_ma + r_ab) * dx, (r_ma + r_ab) * dy, (r_ma + r_ab) * dz))
    return tuple(elems), tuple(coords)


def _tbp_co(
    metal: str, r_eq: float, r_ax: float, r_co: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    elems = [metal]
    coords = [(0.0, 0.0, 0.0)]
    for dz in (1.0, -1.0):
        elems.extend(["C", "O"])
        coords.append((0.0, 0.0, r_ax * dz))
        coords.append((0.0, 0.0, (r_ax + r_co) * dz))
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        ux, uy = math.cos(ang), math.sin(ang)
        elems.extend(["C", "O"])
        coords.append((r_eq * ux, r_eq * uy, 0.0))
        coords.append(((r_eq + r_co) * ux, (r_eq + r_co) * uy, 0.0))
    return tuple(elems), tuple(coords)


def _tetrahedral_co(
    metal: str, r_mc: float, r_co: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    inv_s3 = 1.0 / math.sqrt(3.0)
    dirs = [
        (inv_s3, inv_s3, inv_s3),
        (inv_s3, -inv_s3, -inv_s3),
        (-inv_s3, inv_s3, -inv_s3),
        (-inv_s3, -inv_s3, inv_s3),
    ]
    elems = [metal]
    coords = [(0.0, 0.0, 0.0)]
    for ux, uy, uz in dirs:
        elems.extend(["C", "O"])
        coords.append((r_mc * ux, r_mc * uy, r_mc * uz))
        coords.append(((r_mc + r_co) * ux, (r_mc + r_co) * uy, (r_mc + r_co) * uz))
    return tuple(elems), tuple(coords)


def _trigonal_co(
    metal: str, r_mc: float, r_co: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    elems = [metal]
    coords = [(0.0, 0.0, 0.0)]
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        ux, uy = math.cos(ang), math.sin(ang)
        elems.extend(["C", "O"])
        coords.append((r_mc * ux, r_mc * uy, 0.0))
        coords.append(((r_mc + r_co) * ux, (r_mc + r_co) * uy, 0.0))
    return tuple(elems), tuple(coords)


def _square_pyramidal_co(
    metal: str, r_eq: float, r_ax: float, r_co: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    elems = [metal, "C", "O"]
    coords = [(0.0, 0.0, 0.0), (0.0, 0.0, r_ax), (0.0, 0.0, r_ax + r_co)]
    for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        elems.extend(["C", "O"])
        coords.append((r_eq * ux, r_eq * uy, 0.0))
        coords.append(((r_eq + r_co) * ux, (r_eq + r_co) * uy, 0.0))
    return tuple(elems), tuple(coords)


def _c2v_fe_co4(
    r_mc: float = 1.81, r_co: float = 1.145
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # Classic C2v sawhorse Fe(CO)4: wide angle ~147 deg in xz, narrow ~100 deg in yz
    a1 = math.radians(147.0 / 2.0)
    a2 = math.radians(100.0 / 2.0)
    dirs = [
        (math.sin(a1), 0.0, math.cos(a1)),
        (-math.sin(a1), 0.0, math.cos(a1)),
        (0.0, math.sin(a2), -math.cos(a2)),
        (0.0, -math.sin(a2), -math.cos(a2)),
    ]
    elems = ["Fe"]
    coords = [(0.0, 0.0, 0.0)]
    for ux, uy, uz in dirs:
        elems.extend(["C", "O"])
        coords.append((r_mc * ux, r_mc * uy, r_mc * uz))
        coords.append(((r_mc + r_co) * ux, (r_mc + r_co) * uy, (r_mc + r_co) * uz))
    return tuple(elems), tuple(coords)


def _mn_co5_h(
    r_mh: float = 1.576, r_mc: float = 1.85, r_co: float = 1.14
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    elems, coords_t = _square_pyramidal_co("Mn", r_eq=r_mc, r_ax=r_mc, r_co=r_co)
    return elems + ("H",), coords_t + ((0.0, 0.0, -r_mh),)


def _orthonormal_frame(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    u = u / np.linalg.norm(u)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v1 = np.cross(u, ref)
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(u, v1)
    return v1, v2


def _add_nh3_ligand(
    elems: List[str],
    coords: List[Tuple[float, float, float]],
    direction: Tuple[float, float, float],
    r_mn: float,
    r_nh: float = 1.015,
    mnh_deg: float = 110.0,
    phi_offset_deg: float = 30.0,
) -> None:
    u = np.array(direction, dtype=float)
    u = u / np.linalg.norm(u)
    v1, v2 = _orthonormal_frame(u)
    n_pos = r_mn * u
    elems.append("N")
    coords.append((float(n_pos[0]), float(n_pos[1]), float(n_pos[2])))
    # Outward angle from u is (180 - mnh_deg)
    cone = math.radians(180.0 - mnh_deg)
    c_cone, s_cone = math.cos(cone), math.sin(cone)
    for k in range(3):
        phi = math.radians(phi_offset_deg + 120.0 * k)
        h_pos = n_pos + r_nh * (c_cone * u + s_cone * (math.cos(phi) * v1 + math.sin(phi) * v2))
        elems.append("H")
        coords.append((float(h_pos[0]), float(h_pos[1]), float(h_pos[2])))


def _add_ph3_ligand(
    elems: List[str],
    coords: List[Tuple[float, float, float]],
    direction: Tuple[float, float, float],
    r_mp: float,
    r_ph: float = 1.42,
    mph_deg: float = 117.0,
    phi_offset_deg: float = 30.0,
) -> None:
    u = np.array(direction, dtype=float)
    u = u / np.linalg.norm(u)
    v1, v2 = _orthonormal_frame(u)
    p_pos = r_mp * u
    elems.append("P")
    coords.append((float(p_pos[0]), float(p_pos[1]), float(p_pos[2])))
    cone = math.radians(180.0 - mph_deg)
    c_cone, s_cone = math.cos(cone), math.sin(cone)
    for k in range(3):
        phi = math.radians(phi_offset_deg + 120.0 * k)
        h_pos = p_pos + r_ph * (c_cone * u + s_cone * (math.cos(phi) * v1 + math.sin(phi) * v2))
        elems.append("H")
        coords.append((float(h_pos[0]), float(h_pos[1]), float(h_pos[2])))


def _octahedral_h2o(
    metal: str, r_mo: float, r_oh: float = 0.96, hoh_deg: float = 104.5
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # T_h symmetric water orientations prevent inter-ligand H..H clashes
    axes_and_planes = [
        ((1, 0, 0), (0, 1, 0)),
        ((-1, 0, 0), (0, 1, 0)),
        ((0, 1, 0), (0, 0, 1)),
        ((0, -1, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0)),
        ((0, 0, -1), (1, 0, 0)),
    ]
    half = math.radians(hoh_deg / 2.0)
    c, s = math.cos(half), math.sin(half)
    elems = [metal]
    coords: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for u_t, v_t in axes_and_planes:
        u = np.array(u_t, dtype=float)
        v = np.array(v_t, dtype=float)
        o_pos = r_mo * u
        elems.append("O")
        coords.append((float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
        for sign in (1.0, -1.0):
            h_pos = o_pos + r_oh * (c * u + sign * s * v)
            elems.append("H")
            coords.append((float(h_pos[0]), float(h_pos[1]), float(h_pos[2])))
    return tuple(elems), tuple(coords)


def _octahedral_nh3(
    metal: str, r_mn: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    elems = [metal]
    coords: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    dirs = [
        ((1, 0, 0), 45.0),
        ((-1, 0, 0), 45.0),
        ((0, 1, 0), 45.0),
        ((0, -1, 0), 45.0),
        ((0, 0, 1), 45.0),
        ((0, 0, -1), 45.0),
    ]
    for d, phi in dirs:
        _add_nh3_ligand(elems, coords, d, r_mn=r_mn, phi_offset_deg=phi)
    return tuple(elems), tuple(coords)


def _square_planar_nh3(
    metal: str, r_mn: float
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    elems = [metal]
    coords: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        _add_nh3_ligand(elems, coords, d, r_mn=r_mn, phi_offset_deg=30.0)
    return tuple(elems), tuple(coords)


def _ferrocene(
    r_fe_ring: float = 1.66, r_cc: float = 1.43, r_ch: float = 1.08
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # Eclipsed D5h ferrocene (Fe-C = 2.06 A)
    rc = r_cc / (2.0 * math.sin(math.pi / 5.0))
    rh = rc + r_ch
    elems = ["Fe"]
    coords: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for z_sign in (1.0, -1.0):
        z = z_sign * r_fe_ring
        for k in range(5):
            ang = 2.0 * math.pi * k / 5.0
            elems.append("C")
            coords.append((rc * math.cos(ang), rc * math.sin(ang), z))
            elems.append("H")
            coords.append((rh * math.cos(ang), rh * math.sin(ang), z))
    return tuple(elems), tuple(coords)


def _m_diimine_n4(
    metal: str, r_mn: float = 1.90
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    """Planar [M(NH=CH-CH=NH)2]2+ mini-porphyrin / COF M-N4 active-site model."""
    bite_half = math.radians(40.0)  # 80 deg N-M-N bite angle
    ax = r_mn * math.cos(bite_half)
    by = r_mn * math.sin(bite_half)
    cx = ax + 1.18  # gives C=N ~ 1.28 A
    cy = 0.73       # gives C-C = 1.46 A
    elems = [metal]
    coords: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            # Imine N
            nx, ny = sx * ax, sy * by
            elems.append("N")
            coords.append((nx, ny, 0.0))
            # N-H pointing outward (angle ~120 deg from M-N and N-C)
            # Vector away from midpoint of M and C
            nh_dir = np.array([-sx * 0.25, sy * 0.97, 0.0])
            nh_dir /= np.linalg.norm(nh_dir)
            elems.append("H")
            coords.append((nx + 1.01 * float(nh_dir[0]), ny + 1.01 * float(nh_dir[1]), 0.0))
            # Backbone C
            c_x, c_y = sx * cx, sy * cy
            elems.append("C")
            coords.append((c_x, c_y, 0.0))
            # C-H pointing outward
            ch_dir = np.array([sx * 0.88, sy * 0.47, 0.0])
            ch_dir /= np.linalg.norm(ch_dir)
            elems.append("H")
            coords.append((c_x + 1.09 * float(ch_dir[0]), c_y + 1.09 * float(ch_dir[1]), 0.0))
    return tuple(elems), tuple(coords)


def _cro2cl2() -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    r_o, half_o = 1.581, math.radians(108.5 / 2.0)
    r_cl, half_cl = 2.126, math.radians(113.3 / 2.0)
    return (
        ("Cr", "O", "O", "Cl", "Cl"),
        (
            (0.0, 0.0, 0.0),
            (r_o * math.sin(half_o), 0.0, r_o * math.cos(half_o)),
            (-r_o * math.sin(half_o), 0.0, r_o * math.cos(half_o)),
            (0.0, r_cl * math.sin(half_cl), -r_cl * math.cos(half_cl)),
            (0.0, -r_cl * math.sin(half_cl), -r_cl * math.cos(half_cl)),
        ),
    )


def _cu2_oh2_core() -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # Planar [Cu2(mu-OH)2]2+ dinuclear antiferromagnetic core (Cu-O = 1.92 A)
    return (
        ("Cu", "Cu", "O", "O", "H", "H"),
        (
            (1.425, 0.0, 0.0),
            (-1.425, 0.0, 0.0),
            (0.0, 1.29, 0.0),
            (0.0, -1.29, 0.0),
            (0.0, 2.25, 0.0),
            (0.0, -2.25, 0.0),
        ),
    )


def _benzene(
    r_cc: float = 1.397, r_ch: float = 1.087
) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    elems: List[str] = []
    coords: List[Tuple[float, float, float]] = []
    for k in range(6):
        ang = 2.0 * math.pi * k / 6.0
        elems.append("C")
        coords.append((r_cc * math.cos(ang), r_cc * math.sin(ang), 0.0))
        elems.append("H")
        coords.append(((r_cc + r_ch) * math.cos(ang), (r_cc + r_ch) * math.sin(ang), 0.0))
    return tuple(elems), tuple(coords)


def _ethene() -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    c_x = 1.339 / 2.0
    h_dx = 1.087 * math.cos(math.radians(58.8))
    h_dy = 1.087 * math.sin(math.radians(58.8))
    return (
        ("C", "C", "H", "H", "H", "H"),
        (
            (-c_x, 0.0, 0.0),
            (c_x, 0.0, 0.0),
            (-c_x - h_dx, h_dy, 0.0),
            (-c_x - h_dx, -h_dy, 0.0),
            (c_x + h_dx, h_dy, 0.0),
            (c_x + h_dx, -h_dy, 0.0),
        ),
    )


def _rh_cl_ph3_3() -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # Square-planar RhCl(PH3)3 Wilkinson catalyst model
    elems = ["Rh", "Cl"]
    coords: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0), (2.38, 0.0, 0.0)]
    for d in ((-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        _add_ph3_ligand(elems, coords, d, r_mp=2.25)
    return tuple(elems), tuple(coords)


def _ir_cl_co_ph3_2() -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # Square-planar trans-IrCl(CO)(PH3)2 Vaska's complex model
    elems = ["Ir", "Cl", "C", "O"]
    coords: List[Tuple[float, float, float]] = [
        (0.0, 0.0, 0.0),
        (2.38, 0.0, 0.0),
        (-1.85, 0.0, 0.0),
        (-1.85 - 1.15, 0.0, 0.0),
    ]
    for d in ((0, 1, 0), (0, -1, 0)):
        _add_ph3_ligand(elems, coords, d, r_mp=2.32)
    return tuple(elems), tuple(coords)


def _cisplatin() -> Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]]:
    # Square-planar cis-PtCl2(NH3)2
    elems = ["Pt", "Cl", "Cl"]
    coords: List[Tuple[float, float, float]] = [
        (0.0, 0.0, 0.0),
        (2.32, 0.0, 0.0),
        (0.0, 2.32, 0.0),
    ]
    _add_nh3_ligand(elems, coords, (-1, 0, 0), r_mn=2.05)
    _add_nh3_ligand(elems, coords, (0, -1, 0), r_mn=2.05)
    return tuple(elems), tuple(coords)


def _detect_metals(elements: Sequence[str]) -> Tuple[Optional[str], Tuple[str, ...]]:
    unique_m: List[str] = []
    row: Optional[str] = None
    for el in elements:
        if el in TM_5D:
            if el not in unique_m:
                unique_m.append(el)
            row = "5d"
        elif el in TM_4D:
            if el not in unique_m:
                unique_m.append(el)
            if row != "5d":
                row = "4d"
        elif el in TM_3D:
            if el not in unique_m:
                unique_m.append(el)
            if row is None:
                row = "3d"
    return row, tuple(unique_m)


def _formula(elements: Sequence[str]) -> str:
    counts: Dict[str, int] = {}
    for el in elements:
        counts[el] = counts.get(el, 0) + 1
    parts = [f"{el}{'' if c == 1 else c}" for el, c in counts.items()]
    return "".join(parts)


def _mol(
    mol_id: str,
    name: str,
    category: str,
    subdir: str,
    geom: Tuple[Tuple[str, ...], Tuple[Tuple[float, float, float], ...]],
    charge: int = 0,
    spin: int = 0,
    default_method: Optional[str] = None,
    tags: Sequence[str] = (),
    source: str = "curated_equilibrium",
    notes: str = "",
) -> MoleculeSpec:
    elems, coords = geom
    row, metals = _detect_metals(elems)
    if default_method is None:
        default_method = "uhf" if spin > 0 else "rhf"
    all_tags = list(tags)
    if row is not None and f"tm_{row}" not in all_tags:
        all_tags.append(f"tm_{row}")
    if spin > 0 and "open_shell" not in all_tags:
        all_tags.append("open_shell")
    elif spin == 0 and "closed_shell" not in all_tags and default_method == "rhf":
        all_tags.append("closed_shell")
    if charge != 0 and "charged" not in all_tags:
        all_tags.append("charged")
    return MoleculeSpec(
        mol_id=mol_id,
        name=name,
        formula=_formula(elems),
        category=category,
        xyz_relpath=f"geometries/{subdir}/{mol_id}.xyz",
        elements=elems,
        coords_angstrom=coords,
        charge=charge,
        spin=spin,
        default_method=default_method,
        metal_row=row,
        metals=metals,
        tags=tuple(all_tags),
        source=source,
        notes=notes,
    )


# =========================================================================
#  Full Molecule Catalog
# =========================================================================


def build_molecule_catalog() -> List[MoleculeSpec]:
    """Return all curated molecules across main group and 3d/4d/5d metals."""
    mols: List[MoleculeSpec] = []

    # ------------------------------------------------------------------
    #  1. Main-group baseline (21 systems)
    # ------------------------------------------------------------------
    mg = "main_group"
    mols.extend(
        [
            _mol("h2", "Hydrogen dimer", mg, mg, _diatomic("H", "H", 1.4 * BOHR_TO_ANGSTROM), tags=("diatomic", "s_only")),
            _mol("he", "Helium atom", mg, mg, _atom("He"), tags=("atom", "s_only")),
            _mol("heh_plus", "Helium hydride cation", mg, mg, _diatomic("He", "H", 1.4632 * BOHR_TO_ANGSTROM), charge=1, tags=("diatomic", "s_only", "cation")),
            _mol(
                "h3_plus", "Trihydrogen cation", mg, mg,
                (
                    ("H", "H", "H"),
                    (
                        (0.0, 0.0, 0.0),
                        (1.65 * BOHR_TO_ANGSTROM, 0.0, 0.0),
                        (0.825 * BOHR_TO_ANGSTROM, 1.65 * math.sqrt(3.0) / 2.0 * BOHR_TO_ANGSTROM, 0.0),
                    ),
                ),
                charge=1, tags=("s_only", "cation"),
            ),
            _mol("lih", "Lithium hydride", mg, mg, _diatomic("Li", "H", 1.595), tags=("diatomic", "polar")),
            _mol("hf", "Hydrogen fluoride", mg, mg, _diatomic("F", "H", 0.9168), tags=("diatomic", "polar")),
            _mol("h2o", "Water", mg, mg, _bent_aba("O", "H", 0.9572, 104.52), tags=("polar", "dipole_check")),
            _mol("nh3", "Ammonia", mg, mg, _pyramidal_ab3("N", "H", 1.012, 106.7), tags=("polar",)),
            _mol("ch4", "Methane", mg, mg, _tetrahedral("C", "H", 1.087), tags=("organic",)),
            _mol("co", "Carbon monoxide", mg, mg, _diatomic("C", "O", 1.128), tags=("diatomic", "ligand", "polar")),
            _mol("n2", "Dinitrogen", mg, mg, _diatomic("N", "N", 1.098), tags=("diatomic", "triple_bond")),
            _mol("c2h4", "Ethene", mg, mg, _ethene(), tags=("organic", "pi_bond")),
            _mol("h2s", "Hydrogen sulfide", mg, mg, _bent_aba("S", "H", 1.336, 92.1), tags=("third_row", "polar")),
            _mol("o2_triplet", "Dioxygen (triplet)", mg, mg, _diatomic("O", "O", 1.2075), spin=2, tags=("diatomic", "triplet")),
            _mol("no_doublet", "Nitric oxide (doublet)", mg, mg, _diatomic("N", "O", 1.151), spin=1, tags=("diatomic", "radical")),
            _mol("oh_radical", "Hydroxyl radical", mg, mg, _diatomic("O", "H", 0.9697), spin=1, tags=("diatomic", "radical", "polar")),
            _mol("ch3_radical", "Methyl radical", mg, mg, _trigonal_planar("C", "H", 1.079), spin=1, tags=("radical", "organic")),
            _mol("cn_minus", "Cyanide anion", mg, mg, _diatomic("C", "N", 1.177), charge=-1, tags=("anion", "ligand")),
            _mol("nh4_plus", "Ammonium cation", mg, mg, _tetrahedral("N", "H", 1.028), charge=1, tags=("cation",)),
            _mol("benzene", "Benzene", mg, mg, _benzene(), tags=("aromatic", "cof_core")),
            _mol("h2_stretched", "Stretched H2 (5 Bohr)", mg, mg, _diatomic("H", "H", 5.0 * BOHR_TO_ANGSTROM), default_method="uhf", tags=("bond_dissociation", "broken_symmetry", "hard_scf")),
        ]
    )

    # ------------------------------------------------------------------
    #  2a. 3d Transition Metal Atoms & Ions — ALL 10 elements Sc..Zn (15)
    # ------------------------------------------------------------------
    cat_a = "tm_3d_atom"
    sub3 = "tm_3d"
    mols.extend(
        [
            _mol("sc_atom", "Sc atom (2D, 3d1 4s2)", cat_a, sub3, _atom("Sc"), spin=1, tags=("atom", "d1")),
            _mol("sc3_plus", "Sc3+ ion (1S, d0)", cat_a, sub3, _atom("Sc"), charge=3, spin=0, tags=("atom", "cation", "d0")),
            _mol("ti_atom", "Ti atom (3F, 3d2 4s2)", cat_a, sub3, _atom("Ti"), spin=2, tags=("atom", "d2")),
            _mol("v_atom", "V atom (4F, 3d3 4s2)", cat_a, sub3, _atom("V"), spin=3, tags=("atom", "d3")),
            _mol("cr_atom", "Cr atom (7S, 3d5 4s1)", cat_a, sub3, _atom("Cr"), spin=6, tags=("atom", "d5", "high_spin", "hard_scf")),
            _mol("mn_atom", "Mn atom (6S, 3d5 4s2)", cat_a, sub3, _atom("Mn"), spin=5, tags=("atom", "d5", "high_spin")),
            _mol("mn2_plus", "Mn2+ ion (6S, 3d5)", cat_a, sub3, _atom("Mn"), charge=2, spin=5, tags=("atom", "cation", "d5", "high_spin")),
            _mol("fe_atom", "Fe atom (5D, 3d6 4s2)", cat_a, sub3, _atom("Fe"), spin=4, tags=("atom", "d6", "high_spin")),
            _mol("fe2_plus", "Fe2+ ion (5D, 3d6)", cat_a, sub3, _atom("Fe"), charge=2, spin=4, tags=("atom", "cation", "d6", "high_spin")),
            _mol("fe3_plus", "Fe3+ ion (6S, 3d5)", cat_a, sub3, _atom("Fe"), charge=3, spin=5, tags=("atom", "cation", "d5", "high_spin")),
            _mol("co_atom", "Co atom (4F, 3d7 4s2)", cat_a, sub3, _atom("Co"), spin=3, tags=("atom", "d7")),
            _mol("ni_atom", "Ni atom (3F, 3d8 4s2)", cat_a, sub3, _atom("Ni"), spin=2, tags=("atom", "d8")),
            _mol("cu_atom", "Cu atom (2S, 3d10 4s1)", cat_a, sub3, _atom("Cu"), spin=1, tags=("atom", "d10")),
            _mol("cu_plus", "Cu+ ion (1S, 3d10)", cat_a, sub3, _atom("Cu"), charge=1, spin=0, tags=("atom", "cation", "d10")),
            _mol("zn_atom", "Zn atom (1S, 3d10 4s2)", cat_a, sub3, _atom("Zn"), spin=0, tags=("atom", "d10")),
        ]
    )

    # ------------------------------------------------------------------
    #  2b. 3d Small Inorganic Molecules, Hydrides, Oxides, Halides, Dimers (20)
    # ------------------------------------------------------------------
    cat_s = "tm_3d_small"
    mols.extend(
        [
            _mol("scf3", "Scandium trifluoride (D3h)", cat_s, sub3, _trigonal_planar("Sc", "F", 1.847), tags=("halide", "d0")),
            _mol("tih4", "Titanium tetrahydride (Td)", cat_s, sub3, _tetrahedral("Ti", "H", 1.703), tags=("hydride", "d0")),
            _mol("ticl4", "Titanium tetrachloride (Td)", cat_s, sub3, _tetrahedral("Ti", "Cl", 2.170), tags=("halide", "d0")),
            _mol("vo2_plus", "Vanadyl dication VO2+", cat_s, sub3, _diatomic("V", "O", 1.580), charge=2, spin=1, tags=("oxide", "cation", "d1", "polar")),
            _mol("vf5", "Vanadium pentafluoride (D3h)", cat_s, sub3, _tbp_ab5("V", "F", r_eq=1.708, r_ax=1.734), tags=("halide", "d0")),
            _mol("cro2cl2", "Chromyl chloride (C2v)", cat_s, sub3, _cro2cl2(), tags=("oxide", "halide", "d0", "polar")),
            _mol("mno4_minus", "Permanganate anion MnO4- (Td)", cat_s, sub3, _tetrahedral("Mn", "O", 1.629), charge=-1, tags=("oxide", "anion", "d0")),
            _mol("mnh", "Manganese monohydride (7Sigma+)", cat_s, sub3, _diatomic("Mn", "H", 1.731), spin=6, tags=("hydride", "high_spin", "polar")),
            _mol("feo", "Iron monoxide FeO (5Delta)", cat_s, sub3, _diatomic("Fe", "O", 1.616), spin=4, tags=("oxide", "high_spin", "hard_scf", "polar")),
            _mol("feh", "Iron monohydride FeH (4Delta)", cat_s, sub3, _diatomic("Fe", "H", 1.589), spin=3, tags=("hydride", "polar")),
            _mol("coh", "Cobalt monohydride CoH (3Phi)", cat_s, sub3, _diatomic("Co", "H", 1.531), spin=2, tags=("hydride", "polar")),
            _mol("nih", "Nickel monohydride NiH (2Delta)", cat_s, sub3, _diatomic("Ni", "H", 1.476), spin=1, tags=("hydride", "polar")),
            _mol("cuh", "Copper monohydride CuH (1Sigma+)", cat_s, sub3, _diatomic("Cu", "H", 1.463), tags=("hydride", "d10", "polar")),
            _mol("cucl2_minus", "Dichlorocuprate(I) anion", cat_s, sub3, _linear_aba("Cu", "Cl", 2.130), charge=-1, tags=("halide", "anion", "d10")),
            _mol("znh2", "Zinc dihydride (Dinfh)", cat_s, sub3, _linear_aba("Zn", "H", 1.535), tags=("hydride", "d10")),
            _mol("zncl2", "Zinc dichloride (Dinfh)", cat_s, sub3, _linear_aba("Zn", "Cl", 2.072), tags=("halide", "d10")),
            _mol("cr2_dimer", "Chromium dimer Cr2 (1.68 A)", cat_s, sub3, _diatomic("Cr", "Cr", 1.679), default_method="uhf", tags=("dimer", "metal_metal_bond", "hard_scf", "broken_symmetry")),
            _mol("fe2_dimer", "Iron dimer Fe2 (septet)", cat_s, sub3, _diatomic("Fe", "Fe", 2.020), spin=6, tags=("dimer", "metal_metal_bond", "hard_scf")),
            _mol("cu2_dimer", "Copper dimer Cu2", cat_s, sub3, _diatomic("Cu", "Cu", 2.220), tags=("dimer", "metal_metal_bond", "d10")),
            _mol("zn2_dimer", "Zinc dimer Zn2 (vdW)", cat_s, sub3, _diatomic("Zn", "Zn", 4.190), tags=("dimer", "d10")),
        ]
    )

    # ------------------------------------------------------------------
    #  3. 3d Coordination, Organometallic, Spin-Splitting & SAC Complexes (19)
    # ------------------------------------------------------------------
    cat_c = "tm_3d_complex"
    mols.extend(
        [
            _mol("cr_co6", "Chromium hexacarbonyl Cr(CO)6", cat_c, sub3, _octahedral_diatomic_ligand("Cr", "C", "O", 1.914, 1.140), tags=("carbonyl", "18e", "ligand_dissociation")),
            _mol("cr_co5", "Chromium pentacarbonyl Cr(CO)5 (C4v)", cat_c, sub3, _square_pyramidal_co("Cr", 1.900, 1.850, 1.140), tags=("carbonyl", "16e", "ligand_dissociation")),
            _mol("fe_co5", "Iron pentacarbonyl Fe(CO)5 (D3h)", cat_c, sub3, _tbp_co("Fe", 1.827, 1.807, 1.145), tags=("carbonyl", "18e", "ligand_dissociation")),
            _mol("fe_co4_triplet", "Iron tetracarbonyl Fe(CO)4 (triplet C2v)", cat_c, sub3, _c2v_fe_co4(), spin=2, tags=("carbonyl", "spin_splitting", "ligand_dissociation")),
            _mol("fe_co4_singlet", "Iron tetracarbonyl Fe(CO)4 (singlet C2v)", cat_c, sub3, _c2v_fe_co4(), spin=0, tags=("carbonyl", "spin_splitting", "ligand_dissociation")),
            _mol("ni_co4", "Nickel tetracarbonyl Ni(CO)4 (Td)", cat_c, sub3, _tetrahedral_co("Ni", 1.838, 1.141), tags=("carbonyl", "18e", "d10", "ligand_dissociation")),
            _mol("ni_co3", "Nickel tricarbonyl Ni(CO)3 (D3h)", cat_c, sub3, _trigonal_co("Ni", 1.800, 1.140), tags=("carbonyl", "16e", "ligand_dissociation")),
            _mol("v_co6", "Vanadium hexacarbonyl V(CO)6 (17e doublet)", cat_c, sub3, _octahedral_diatomic_ligand("V", "C", "O", 2.000, 1.138), spin=1, tags=("carbonyl", "radical", "hard_scf")),
            _mol("mn_co5_h", "Pentacarbonylmanganese hydride HMn(CO)5", cat_c, sub3, _mn_co5_h(), tags=("carbonyl", "hydride", "18e", "polar")),
            _mol("fe_h2o6_2plus_hs", "Hexaaquairon(II) high-spin (quintet)", cat_c, sub3, _octahedral_h2o("Fe", 2.130), charge=2, spin=4, tags=("aqua", "cation", "spin_splitting", "high_spin")),
            _mol("fe_h2o6_2plus_ls", "Hexaaquairon(II) low-spin (singlet)", cat_c, sub3, _octahedral_h2o("Fe", 1.990), charge=2, spin=0, tags=("aqua", "cation", "spin_splitting", "low_spin")),
            _mol("co_nh3_6_3plus_ls", "Hexaamminecobalt(III) low-spin (singlet)", cat_c, sub3, _octahedral_nh3("Co", 1.970), charge=3, spin=0, tags=("ammine", "cation", "spin_splitting", "low_spin")),
            _mol("co_nh3_6_3plus_hs", "Hexaamminecobalt(III) high-spin (quintet)", cat_c, sub3, _octahedral_nh3("Co", 2.150), charge=3, spin=4, tags=("ammine", "cation", "spin_splitting", "high_spin")),
            _mol("fe_cn6_4minus", "Ferrocyanide [Fe(CN)6]4-", cat_c, sub3, _octahedral_diatomic_ligand("Fe", "C", "N", 1.920, 1.160), charge=-4, tags=("cyanide", "anion", "18e")),
            _mol("cu_nh3_4_2plus", "Tetraamminecopper(II) [Cu(NH3)4]2+", cat_c, sub3, _square_planar_nh3("Cu", 2.030), charge=2, spin=1, tags=("ammine", "cation", "d9", "square_planar")),
            _mol("ferrocene", "Ferrocene Fe(Cp)2 (D5h)", cat_c, sub3, _ferrocene(), tags=("organometallic", "sandwich", "18e", "aromatic")),
            _mol("ni_diimine_n4_2plus", "Planar [Ni(NH=CH-CH=NH)2]2+ (COF M-N4 model)", cat_c, sub3, _m_diimine_n4("Ni", 1.88), charge=2, spin=0, tags=("m_n4", "cof_sac", "square_planar", "d8")),
            _mol("fe_diimine_n4_2plus_hs", "Planar [Fe(NH=CH-CH=NH)2]2+ high-spin (COF M-N4 model)", cat_c, sub3, _m_diimine_n4("Fe", 2.02), charge=2, spin=4, tags=("m_n4", "cof_sac", "square_planar", "high_spin")),
            _mol("cu2_oh2_2plus_triplet", "Dinuclear [Cu2(mu-OH)2]2+ (ferromagnetic triplet)", cat_c, sub3, _cu2_oh2_core(), charge=2, spin=2, tags=("dinuclear", "exchange_coupling", "cation")),
            _mol("cu2_oh2_2plus_bs", "Dinuclear [Cu2(mu-OH)2]2+ (broken-symmetry singlet)", cat_c, sub3, _cu2_oh2_core(), charge=2, spin=0, default_method="uhf", tags=("dinuclear", "exchange_coupling", "broken_symmetry", "cation")),
        ]
    )

    # ------------------------------------------------------------------
    #  4. 4d & 5d Heavy Transition Metals (10 elements: Zr, Mo, Ru, Rh, Pd, Ag, W, Ir, Pt, Au)
    # ------------------------------------------------------------------
    sub45 = "tm_4d_5d"
    mols.extend(
        [
            _mol("zrcl4", "Zirconium tetrachloride ZrCl4 (Td)", "tm_4d", sub45, _tetrahedral("Zr", "Cl", 2.320), tags=("halide", "d0")),
            _mol("mo_co6", "Molybdenum hexacarbonyl Mo(CO)6", "tm_4d", sub45, _octahedral_diatomic_ligand("Mo", "C", "O", 2.063, 1.145), tags=("carbonyl", "18e")),
            _mol("ru_co5", "Ruthenium pentacarbonyl Ru(CO)5", "tm_4d", sub45, _tbp_co("Ru", 1.960, 1.940, 1.140), tags=("carbonyl", "18e")),
            _mol("rh_cl_ph3_3", "Wilkinson model RhCl(PH3)3 (C2v)", "tm_4d", sub45, _rh_cl_ph3_3(), tags=("catalysis", "16e", "square_planar", "d8")),
            _mol("pd_co4", "Palladium tetracarbonyl Pd(CO)4 (Td)", "tm_4d", sub45, _tetrahedral_co("Pd", 2.040, 1.130), tags=("carbonyl", "18e", "d10")),
            _mol("pdcl4_2minus", "Tetrachloropalladate(II) [PdCl4]2-", "tm_4d", sub45, _square_planar("Pd", "Cl", 2.310), charge=-2, tags=("halide", "anion", "square_planar", "d8")),
            _mol("ag2_dimer", "Silver dimer Ag2", "tm_4d", sub45, _diatomic("Ag", "Ag", 2.530), tags=("dimer", "d10")),
            _mol("w_co6", "Tungsten hexacarbonyl W(CO)6", "tm_5d", sub45, _octahedral_diatomic_ligand("W", "C", "O", 2.058, 1.148), tags=("carbonyl", "18e")),
            _mol("ir_cl_co_ph3_2", "Vaska model trans-IrCl(CO)(PH3)2", "tm_5d", sub45, _ir_cl_co_ph3_2(), tags=("catalysis", "16e", "square_planar", "d8")),
            _mol("cisplatin", "Cisplatin cis-PtCl2(NH3)2", "tm_5d", sub45, _cisplatin(), tags=("bioinorganic", "square_planar", "d8", "polar")),
            _mol("aucl2_minus", "Dichloroaurate(I) [AuCl2]-", "tm_5d", sub45, _linear_aba("Au", "Cl", 2.280), charge=-1, tags=("halide", "anion", "d10")),
            _mol("au2_dimer", "Gold dimer Au2", "tm_5d", sub45, _diatomic("Au", "Au", 2.472), tags=("dimer", "d10")),
        ]
    )

    return mols


# =========================================================================
#  Basis-set capability introspection via BSE
# =========================================================================


def inspect_basis_capabilities(
    elements: Sequence[str], basis_name: str, spherical: bool = True
) -> Tuple[int, int, bool]:
    """Query BSE for (n_basis, max_l, requires_ecp) without building shells."""
    zs = [SYMBOL_TO_Z[el] for el in elements]
    unique_zs = sorted(set(zs))
    data = bse.get_basis(
        basis_name, elements=unique_zs, uncontract_spdf=True, header=False
    )
    elems_data = data.get("elements", {})

    per_z_nao: Dict[int, int] = {}
    max_l = 0
    requires_ecp = False
    for z in unique_zs:
        ed = elems_data[str(z)]
        if "ecp_potentials" in ed and ed["ecp_potentials"]:
            requires_ecp = True
        nao = 0
        for sh in ed.get("electron_shells", []):
            ls = sh["angular_momentum"]
            n_rows = len(sh["coefficients"])
            if len(ls) == n_rows:
                shell_ls = ls
            elif len(ls) == 1:
                shell_ls = [ls[0]] * n_rows
            else:
                raise ValueError(f"Unexpected shell layout in {basis_name} for Z={z}")
            for l in shell_ls:
                max_l = max(max_l, int(l))
                nao += (2 * l + 1) if spherical else ((l + 1) * (l + 2) // 2)
        per_z_nao[z] = nao

    total_nao = sum(per_z_nao[z] for z in zs)
    return total_nao, max_l, requires_ecp


def _capability_phase(max_l: int, requires_ecp: bool) -> str:
    if requires_ecp:
        return "phase_c"
    if max_l >= 3:
        return "phase_b"
    return "phase_a"


def _basis_slug(basis: str) -> str:
    return (
        basis.lower()
        .replace("*", "star")
        .replace("(p)", "_p")
        .replace("(", "_")
        .replace(")", "")
        .replace("-", "_")
    )


def _select_basis_plans(mol: MoleculeSpec) -> List[Tuple[str, str, List[str]]]:
    """Return list of (basis_name, tier, tasks) pairs for a MoleculeSpec."""
    m = mol.mol_id
    cat = mol.category

    if cat == "main_group":
        if m in {"h2", "he", "heh_plus", "h3_plus", "lih", "hf", "h2o", "o2_triplet"}:
            plans: List[Tuple[str, str, List[str]]] = [
                ("sto-3g", "smoke", ["integrals", "energy", "properties", "grad"])
            ]
            if m in {"h2", "hf", "h2o", "o2_triplet"}:
                plans.append(("def2-sv(p)", "standard", ["integrals", "energy", "properties", "grad"]))
            if m == "h2o":
                plans.append(("6-31g*", "standard", ["integrals", "energy", "properties", "grad"]))
            return plans
        if m == "benzene":
            return [
                ("sto-3g", "standard", ["integrals", "energy", "properties"]),
                ("def2-sv(p)", "heavy", ["integrals", "energy"]),
            ]
        if m == "h2_stretched":
            return [("sto-3g", "stress", ["integrals", "energy"])]
        if m == "co":
            # CO participates in TM carbonyl dissociation reactions at sto-3g, def2-sv(p), def2-svp
            return [
                ("sto-3g", "standard", ["integrals", "energy", "properties", "grad"]),
                ("def2-sv(p)", "standard", ["integrals", "energy", "properties", "grad"]),
                ("def2-svp", "standard", ["integrals", "energy", "properties"]),
            ]
        return [
            ("sto-3g", "standard", ["integrals", "energy", "properties", "grad"]),
            ("def2-sv(p)", "standard", ["integrals", "energy", "properties"]),
        ]

    if cat == "tm_3d_atom":
        # All 10 3d atoms/ions: sto-3g (fast), def2-sv(p) (max_l=2), def2-svp (phase_b f-shell)
        tier_sto = "smoke" if m in {"sc3_plus", "cr_atom", "fe_atom", "zn_atom"} else "standard"
        plans = [
            ("sto-3g", tier_sto, ["integrals", "energy"]),
            ("def2-sv(p)", "standard", ["integrals", "energy"]),
        ]
        if m in {"sc_atom", "ti_atom", "cr_atom", "mn2_plus", "fe_atom", "fe2_plus", "cu_atom", "zn_atom"}:
            plans.append(("def2-svp", "standard", ["integrals", "energy"]))
        return plans

    if cat == "tm_3d_small":
        if m in {"tih4", "cuh", "znh2"}:
            return [
                ("sto-3g", "smoke", ["integrals", "energy", "properties", "grad"]),
                ("def2-sv(p)", "standard", ["integrals", "energy", "properties", "grad"]),
                ("def2-svp", "standard", ["integrals", "energy", "properties"]),
            ]
        if m in {"cr2_dimer", "fe2_dimer", "feo"}:
            return [
                ("sto-3g", "stress", ["integrals", "energy", "properties"]),
                ("def2-sv(p)", "stress", ["integrals", "energy"]),
                ("def2-svp", "stress", ["integrals", "energy"]),
            ]
        return [
            ("sto-3g", "standard", ["integrals", "energy", "properties", "grad"]),
            ("def2-sv(p)", "standard", ["integrals", "energy", "properties"]),
            ("def2-svp", "heavy", ["integrals", "energy"]),
        ]

    if cat == "tm_3d_complex":
        if m in {"ni_co4", "ni_co3", "fe_co5", "fe_co4_triplet", "fe_co4_singlet", "cr_co6", "cr_co5"}:
            return [
                ("sto-3g", "standard", ["integrals", "energy", "properties"]),
                ("def2-sv(p)", "heavy", ["integrals", "energy"]),
                ("def2-svp", "heavy", ["integrals", "energy"]),
            ]
        if m in {"cu2_oh2_2plus_triplet", "cu2_oh2_2plus_bs"}:
            return [
                ("sto-3g", "stress", ["integrals", "energy"]),
                ("def2-sv(p)", "stress", ["integrals", "energy"]),
            ]
        return [
            ("sto-3g", "heavy", ["integrals", "energy", "properties"]),
            ("def2-sv(p)", "heavy", ["integrals", "energy"]),
        ]

    if cat == "tm_4d":
        # Phase A: all-electron sto-3g (max_l=2, no ECP) for integral/SCF check on 4d shells
        # Phase C: chemically realistic def2-svp (requires ECP + f-shells)
        plans = [("sto-3g", "heavy", ["integrals", "energy"])]
        if m in {"ag2_dimer", "zrcl4", "pdcl4_2minus"}:
            plans = [("sto-3g", "standard", ["integrals", "energy"])]
        plans.append(("def2-svp", "heavy", ["integrals", "energy"]))
        return plans

    if cat == "tm_5d":
        # 5d elements have 4f core (max_l=3) and chemically require ECP + scalar relativity
        return [
            ("def2-svp", "heavy", ["integrals", "energy"]),
            ("x2c-svpall", "stress", ["integrals", "energy"]),
        ]

    raise ValueError(f"Unknown category: {cat}")


def build_eval_cases(catalog: Sequence[MoleculeSpec]) -> List[EvalCase]:
    """Expand the molecule catalog into concrete (molecule, basis, method) EvalCases."""
    cases: List[EvalCase] = []
    for mol in catalog:
        zs = [SYMBOL_TO_Z[el] for el in mol.elements]
        n_elec = sum(zs) - mol.charge
        if n_elec < 0 or (n_elec - mol.spin) % 2 != 0:
            raise ValueError(
                f"Invalid electron/spin parity for {mol.mol_id}: "
                f"Z_sum={sum(zs)}, charge={mol.charge}, spin={mol.spin}"
            )
        n_beta = (n_elec - mol.spin) // 2
        n_alpha = n_elec - n_beta

        for basis, tier, tasks in _select_basis_plans(mol):
            n_basis, max_l, requires_ecp = inspect_basis_capabilities(
                mol.elements, basis, spherical=True
            )
            phase = _capability_phase(max_l, requires_ecp)
            case_id = f"{mol.mol_id}__{mol.default_method}__{_basis_slug(basis)}"
            tags = list(mol.tags)
            if max_l >= 3 and "requires_f" not in tags:
                tags.append("requires_f")
            if requires_ecp and "requires_ecp" not in tags:
                tags.append("requires_ecp")
            if phase == "phase_a" and "phase_a_ready" not in tags:
                tags.append("phase_a_ready")
            # Drop grad for atoms (single-atom gradient is trivially zero)
            eff_tasks = [t for t in tasks if not (t == "grad" and len(mol.elements) == 1)]
            cases.append(
                EvalCase(
                    case_id=case_id,
                    mol_id=mol.mol_id,
                    name=mol.name,
                    category=mol.category,
                    xyz_relpath=mol.xyz_relpath,
                    elements=list(mol.elements),
                    charge=mol.charge,
                    spin=mol.spin,
                    method=mol.default_method,
                    basis=basis,
                    spherical=True,
                    tier=tier,
                    tasks=eff_tasks,
                    metal_row=mol.metal_row,
                    metals=list(mol.metals),
                    tags=tags,
                    n_atoms=len(mol.elements),
                    n_electrons=n_elec,
                    n_alpha=n_alpha,
                    n_beta=n_beta,
                    n_basis=n_basis,
                    max_l=max_l,
                    requires_ecp=requires_ecp,
                    capability_phase=phase,
                    notes=mol.notes,
                )
            )
    return cases


def build_reaction_cases() -> List[ReactionCase]:
    """Paired chemical reactions, spin-state splittings, and exchange couplings."""
    rxns: List[ReactionCase] = []
    for basis, slug, tier in [
        ("sto-3g", "sto_3g", "standard"),
        ("def2-sv(p)", "def2_svp_nop", "heavy"),
    ]:
        # Override slug using canonical _basis_slug
        slug = _basis_slug(basis)
        rxns.extend(
            [
                ReactionCase(
                    reaction_id=f"spin_fe_h2o6_2plus__{slug}",
                    name="[Fe(H2O)6]2+ HS(quintet) - LS(singlet)",
                    kind="spin_splitting",
                    basis=basis,
                    tier="heavy",
                    terms=[
                        ReactionTerm(f"fe_h2o6_2plus_hs__uhf__{slug}", +1.0),
                        ReactionTerm(f"fe_h2o6_2plus_ls__rhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "spin_splitting"],
                ),
                ReactionCase(
                    reaction_id=f"spin_co_nh3_6_3plus__{slug}",
                    name="[Co(NH3)6]3+ HS(quintet) - LS(singlet)",
                    kind="spin_splitting",
                    basis=basis,
                    tier="heavy",
                    terms=[
                        ReactionTerm(f"co_nh3_6_3plus_hs__uhf__{slug}", +1.0),
                        ReactionTerm(f"co_nh3_6_3plus_ls__rhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "spin_splitting"],
                ),
                ReactionCase(
                    reaction_id=f"spin_fe_co4__{slug}",
                    name="Fe(CO)4 triplet - singlet",
                    kind="spin_splitting",
                    basis=basis,
                    tier=tier,
                    terms=[
                        ReactionTerm(f"fe_co4_triplet__uhf__{slug}", +1.0),
                        ReactionTerm(f"fe_co4_singlet__rhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "spin_splitting"],
                ),
                ReactionCase(
                    reaction_id=f"dissoc_fe_co5_singlet__{slug}",
                    name="Fe(CO)5 -> Fe(CO)4(singlet) + CO",
                    kind="ligand_dissociation",
                    basis=basis,
                    tier=tier,
                    terms=[
                        ReactionTerm(f"fe_co4_singlet__rhf__{slug}", +1.0),
                        ReactionTerm(f"co__rhf__{slug}", +1.0),
                        ReactionTerm(f"fe_co5__rhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "ligand_dissociation"],
                ),
                ReactionCase(
                    reaction_id=f"dissoc_fe_co5_triplet__{slug}",
                    name="Fe(CO)5 -> Fe(CO)4(triplet) + CO",
                    kind="ligand_dissociation",
                    basis=basis,
                    tier=tier,
                    terms=[
                        ReactionTerm(f"fe_co4_triplet__uhf__{slug}", +1.0),
                        ReactionTerm(f"co__rhf__{slug}", +1.0),
                        ReactionTerm(f"fe_co5__rhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "ligand_dissociation", "spin_crossover"],
                ),
                ReactionCase(
                    reaction_id=f"dissoc_cr_co6__{slug}",
                    name="Cr(CO)6 -> Cr(CO)5 + CO",
                    kind="ligand_dissociation",
                    basis=basis,
                    tier=tier,
                    terms=[
                        ReactionTerm(f"cr_co5__rhf__{slug}", +1.0),
                        ReactionTerm(f"co__rhf__{slug}", +1.0),
                        ReactionTerm(f"cr_co6__rhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "ligand_dissociation"],
                ),
                ReactionCase(
                    reaction_id=f"dissoc_ni_co4__{slug}",
                    name="Ni(CO)4 -> Ni(CO)3 + CO",
                    kind="ligand_dissociation",
                    basis=basis,
                    tier=tier,
                    terms=[
                        ReactionTerm(f"ni_co3__rhf__{slug}", +1.0),
                        ReactionTerm(f"co__rhf__{slug}", +1.0),
                        ReactionTerm(f"ni_co4__rhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "ligand_dissociation"],
                ),
                ReactionCase(
                    reaction_id=f"exchange_cu2_oh2_2plus__{slug}",
                    name="[Cu2(mu-OH)2]2+ triplet - broken-symmetry singlet",
                    kind="exchange_coupling",
                    basis=basis,
                    tier="stress",
                    terms=[
                        ReactionTerm(f"cu2_oh2_2plus_triplet__uhf__{slug}", +1.0),
                        ReactionTerm(f"cu2_oh2_2plus_bs__uhf__{slug}", -1.0),
                    ],
                    tags=["tm_3d", "dinuclear", "exchange_coupling"],
                ),
            ]
        )

    rxns.append(
        ReactionCase(
            reaction_id="dissoc_h2_stretch__sto_3g",
            name="H2 stretched (5 Bohr, UHF) - equilibrium (1.4 Bohr, RHF)",
            kind="bond_dissociation",
            basis="sto-3g",
            tier="stress",
            terms=[
                ReactionTerm("h2_stretched__uhf__sto_3g", +1.0),
                ReactionTerm("h2__rhf__sto_3g", -1.0),
            ],
            tags=["main_group", "bond_dissociation"],
        )
    )
    return rxns


def write_xyz_file(mol: MoleculeSpec, root: pathlib.Path = EVALSET_DIR) -> pathlib.Path:
    """Write a standard XYZ file (Angstrom) with provenance metadata in the comment line."""
    out_path = root / mol.xyz_relpath
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comment = (
        f"id={mol.mol_id} name={mol.name!r} charge={mol.charge} spin={mol.spin} "
        f"source={mol.source}"
    )
    lines = [str(len(mol.elements)), comment]
    for el, (x, y, z) in zip(mol.elements, mol.coords_angstrom):
        lines.append(f"{el:<3s} {x: .10f} {y: .10f} {z: .10f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def materialize_evalset(root: pathlib.Path = EVALSET_DIR) -> Tuple[List[EvalCase], List[ReactionCase]]:
    """Generate all XYZ geometry files, manifest.jsonl, and reactions.jsonl."""
    catalog = build_molecule_catalog()
    for mol in catalog:
        write_xyz_file(mol, root=root)

    cases = build_eval_cases(catalog)
    manifest_path = root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c.to_dict(), sort_keys=False) + "\n")

    reactions = build_reaction_cases()
    case_ids = {c.case_id for c in cases}
    for r in reactions:
        for term in r.terms:
            if term.case_id not in case_ids:
                raise ValueError(
                    f"Reaction {r.reaction_id} references unknown case_id {term.case_id!r}"
                )

    rxn_path = root / "reactions.jsonl"
    with rxn_path.open("w", encoding="utf-8") as f:
        for r in reactions:
            f.write(json.dumps(r.to_dict(), sort_keys=False) + "\n")

    return cases, reactions


def load_manifest(path: pathlib.Path = EVALSET_DIR / "manifest.jsonl") -> List[EvalCase]:
    cases: List[EvalCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(EvalCase.from_dict(json.loads(line)))
    return cases


def load_reactions(path: pathlib.Path = EVALSET_DIR / "reactions.jsonl") -> List[ReactionCase]:
    rxns: List[ReactionCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rxns.append(ReactionCase.from_dict(json.loads(line)))
    return rxns


if __name__ == "__main__":
    cases, reactions = materialize_evalset()
    metals = sorted({m for c in cases for m in c.metals})
    by_phase: Dict[str, int] = {}
    by_tier: Dict[str, int] = {}
    for c in cases:
        by_phase[c.capability_phase] = by_phase.get(c.capability_phase, 0) + 1
        by_tier[c.tier] = by_tier.get(c.tier, 0) + 1
    print(f"Materialized {len(cases)} eval cases, {len(reactions)} reactions.")
    print(f"Transition metals covered ({len(metals)}): {', '.join(metals)}")
    print(f"By capability phase: {by_phase}")
    print(f"By tier: {by_tier}")
