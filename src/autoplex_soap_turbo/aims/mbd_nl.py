"""FHI-aims PBE+MBD-NL single points, read as the per-atom ratios turboGAP predicts.

MBD-NL (Hermann & Tkatchenko, PRL 124, 146401) gives each atom a polarizability
and a C6 from the Vydrov-Van Voorhis polarizability of the density, scaled by
the free atom's: alpha_i = a_i alpha_free, C6_i = c_i C6_free. turboGAP predicts
a_i and c_i with one local-property GAP each. ``xml_file`` makes FHI-aims write
the in-solid and free-atom VV values to ``aims.xml``; nothing else needs a
rebuild of FHI-aims.

The free-atom reference is a setting. FHI-aims divides by free atoms computed
with the run's own species defaults, but their ``cut_pot`` moves the free-atom
values by several percent while the in-solid ones agree between light and tight
to ~0.1 %. GST's ratios therefore divide light in-solid values by tight
free-atom ones (:data:`GST_TIGHT_FREE_VV`).

No jobflow here, so a machine that only parses output needs none.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import Hartree

ALPHA_RATIO_LABEL = "mbd_nl_alpha_ratio"
C6_RATIO_LABEL = "mbd_nl_c6_ratio"
LABELS = (ALPHA_RATIO_LABEL, C6_RATIO_LABEL)

#: Reference arrays carry this prefix; the bare label is turboGAP's prediction.
REFERENCE_PREFIX = "REF_"
ALPHA_RATIO_KEY = REFERENCE_PREFIX + ALPHA_RATIO_LABEL
C6_RATIO_KEY = REFERENCE_PREFIX + C6_RATIO_LABEL
KEYS = (ALPHA_RATIO_KEY, C6_RATIO_KEY)

#: libmbd's MBD-NL energy, eV.
MBD_NL_ENERGY_KEY = "mbd_nl_energy"

XML_FILE = "aims.xml"

#: Vacuum (A) along a lattice vector that gets one k-point. FHI-aims measures the same gap
#: (11.5 A in a phosphorene cell it rejected); graphite at 6 A interlayer is not vacuum.
VACUUM_GAP = 8.0

#: Free-atom VV alpha_0 and C6 (a.u.), tight species defaults, FHI-aims 260501.
GST_TIGHT_FREE_VV = {
    "Ge": (33.68167717, 280.41076204),
    "Sb": (39.3256731, 427.63315217),
    "Te": (34.11065764, 377.50485969),
}

#: The same for every species fitted so far. C and P free atoms come out identical with light
#: (cp_aims-pbe-mbdnl_free-atom-vv_light-tight, Roihu).
TIGHT_FREE_VV = {
    **GST_TIGHT_FREE_VV,
    "C": (11.20575428, 50.58348846),
    "P": (23.79039192, 184.27934265),
}

#: control.in for the labels; merged under ``aims.user_params``. Forces are not
#: needed for the ratios and are left off.
DEFAULT_MBD_NL_PARAMS: dict = {
    "species_dir": "light",
    "xc": "pbe",
    "many_body_dispersion_nl": "",
    "xml_file": XML_FILE,
    "relativistic": "atomic_zora scalar",
    "spin": "none",
    "mixer": "pulay",
    "n_max_pulay": 8,
    "charge_mix_param": 0.2,
    "sc_iter_limit": 300,
    "occupation_type": "gaussian 0.01",
    "sc_accuracy_eev": 1e-4,
    "sc_accuracy_etot": 1e-6,
    "sc_accuracy_rho": 1e-6,
    "output_level": "normal",
}


def merged_params(user_params: dict) -> dict:
    """The control.in settings; refuses a set that would write no VV values."""
    params = {**DEFAULT_MBD_NL_PARAMS, **user_params}
    if "many_body_dispersion_nl" not in params:
        raise ValueError("many_body_dispersion_nl is missing from aims.user_params; "
                         "FHI-aims would compute no VV polarizabilities")
    if params.get("xml_file") != XML_FILE:
        raise ValueError(f"xml_file must be {XML_FILE!r}: the harvest reads the VV values there")
    return params


def vacuum_gaps(atoms: Atoms) -> list[float]:
    """The widest atom-free slab (A) along each lattice vector, between lattice planes."""
    plane_spacing = 1 / np.linalg.norm(np.linalg.inv(atoms.cell.array), axis=0)
    scaled = np.sort(atoms.get_scaled_positions(wrap=True), axis=0)
    gaps = np.vstack([np.diff(scaled, axis=0), 1 + scaled[:1] - scaled[-1:]])
    return [float(g) for g in gaps.max(axis=0) * plane_spacing]


def k_grid(atoms: Atoms, spacing: float, gamma_only_min_atoms: int | None = None,
           vacuum_gap: float = VACUUM_GAP) -> list[int]:
    """VASP's KSPACING rule (|b_i| includes 2 pi), or Gamma for a large cell.

    One k-point along a direction with ``vacuum_gap`` of vacuum: FHI-aims stops
    on a slab given more.
    """
    if gamma_only_min_atoms is not None and len(atoms) >= gamma_only_min_atoms:
        return [1, 1, 1]
    reciprocal = 2 * np.pi * np.linalg.inv(atoms.cell.array).T
    grid = [max(1, int(np.ceil(np.linalg.norm(b) / spacing))) for b in reciprocal]
    return [1 if gap >= vacuum_gap else k for k, gap in zip(grid, vacuum_gaps(atoms), strict=True)]


def _block(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", text, re.S)
    if match is None:
        raise ValueError(f"no <{tag}> in the FHI-aims XML")
    return match.group(1)


def _numbers(block: str) -> np.ndarray:
    return np.array(re.sub(r"<[^>]+>", " ", block).split(), dtype=float)


@dataclass
class VVValues:
    """Per-atom VV values from one ``aims.xml``, atomic units, geometry.in order."""

    symbols: list[str]
    alpha: np.ndarray
    c6: np.ndarray
    free_alpha: np.ndarray
    free_c6: np.ndarray
    energy: float  # Ha

    def ratios(self, free_reference: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """a_i and c_i; against ``free_reference`` {symbol: (alpha, C6)} when given."""
        if free_reference is None:
            return self.alpha / self.free_alpha, self.c6 / self.free_c6
        missing = sorted(set(self.symbols) - set(free_reference))
        if missing:
            raise ValueError(f"no free-atom VV reference for {missing}")
        alpha = np.array([free_reference[s][0] for s in self.symbols], dtype=float)
        c6 = np.array([free_reference[s][1] for s in self.symbols], dtype=float)
        return self.alpha / alpha, self.c6 / c6


def read_vv(path: str | Path) -> VVValues:
    """The in-solid and free-atom VV values libmbd wrote to ``aims.xml``."""
    text = Path(path).read_text()
    symbols = re.findall(r"<atom>\s*(\w+)\s*</atom>", _block(text, "elems"))
    library = _block(text, "libmbd")
    free = _block(library, "free_atoms")
    species = _numbers(_block(free, "species")).astype(int) - 1
    in_solid = library.split("</free_atoms>", 1)[1]
    values = VVValues(
        symbols=symbols,
        alpha=_numbers(_block(in_solid, "alpha_0_vv_nm")),
        c6=_numbers(_block(in_solid, "C6_vv_nm")),
        free_alpha=_numbers(_block(free, "alpha_0_vv"))[species],
        free_c6=_numbers(_block(free, "C6_vv"))[species],
        energy=float(_numbers(_block(in_solid, "energy"))[0]),
    )
    for name in ("alpha", "c6", "free_alpha", "free_c6"):
        if len(getattr(values, name)) != len(symbols):
            raise ValueError(f"{path}: {len(getattr(values, name))} {name} values for "
                             f"{len(symbols)} atoms")
    return values


def label_frame(frame: Atoms, values: VVValues, free_reference: dict | None = None) -> Atoms:
    """A copy of ``frame`` carrying the reference ratios and the MBD-NL energy."""
    if values.symbols != frame.get_chemical_symbols():
        raise ValueError("aims.xml lists the atoms in a different order from the frame")
    alpha_ratio, c6_ratio = values.ratios(free_reference)
    labelled = frame.copy()
    labelled.calc = None
    for label in LABELS:  # a model's prediction, if the frame came off a trajectory
        labelled.arrays.pop(label, None)
    labelled.set_array(ALPHA_RATIO_KEY, alpha_ratio)
    labelled.set_array(C6_RATIO_KEY, c6_ratio)
    labelled.info[MBD_NL_ENERGY_KEY] = values.energy * Hartree
    return labelled


def adopt_bare_labels(frame: Atoms) -> bool:
    """Move ratios stored under the bare labels to the reference keys.

    Datasets written outside this package (and turboGAP itself) use the bare
    label; here a bare label means a prediction. True when the frame changed.
    """
    changed = False
    for label, key in zip(LABELS, KEYS, strict=True):
        if label in frame.arrays and key not in frame.arrays:
            frame.set_array(key, np.asarray(frame.arrays[label], dtype=float))
            del frame.arrays[label]
            changed = True
    return changed


def has_ratios(frame: Atoms) -> bool:
    return all(key in frame.arrays for key in KEYS)
