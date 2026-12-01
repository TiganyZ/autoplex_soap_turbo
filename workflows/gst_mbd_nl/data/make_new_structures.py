#!/usr/bin/env python
"""new_structures.xyz: Ge-Sb-Te cells the GAP-18 seed does not have, for FHI-aims to label.

    python make_new_structures.py

Crystals at their experimental lattice parameters and compressed (the volume MBD-NL pulls
towards), each rattled so the sites differ: alpha-GeTe (R3m), rocksalt GeTe, Sb2Te3 (R-3m),
hexagonal Ge2Sb2Te5 in the Kooi and Petrov stackings, and rocksalt Ge2Sb2Te5 / GeSb2Te4 with
random cation-vacancy order. Plus four 180-atom a-GST cells relaxed with GAP + MBD-NL
(6.1 g/cm3; fetch_dense_amorphous.sh).
"""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.geometry import cellpar_to_cell
from ase.io import read, write
from ase.spacegroup import crystal

HERE = Path(__file__).parent
OUT = HERE / "new_structures.xyz"
DENSE_DIR = HERE / "dense_amorphous"
SCALES = (1.0, 0.98)        # linear; 0.98 is -6 % in volume
RATTLES_PER_SCALE = 2
RATTLE_STDEV = 0.06         # A
SEED = 2026

# Hexagonal Ge2Sb2Te5, P-3m1: layers outward from the central Te, ABC stacking.
GST_HEX_A, GST_HEX_C = 4.22, 17.18
GST_HEX_SPACINGS = (1.75, 1.80, 1.75, 1.80)  # A between layers 0-1, 1-2, 2-3, 3-4
KOOI = ("Ge", "Te", "Sb", "Te")      # layers +-1..+-4
PETROV = ("Sb", "Te", "Ge", "Te")


def alpha_gete() -> Atoms:
    cell = cellpar_to_cell([4.28, 4.28, 4.28, 58.36, 58.36, 58.36])
    atoms = Atoms("GeTe", cell=cell, pbc=True,
                  scaled_positions=[[0, 0, 0], [0.475, 0.475, 0.475]])
    return atoms.repeat((3, 3, 3))


def rocksalt_gete() -> Atoms:
    return bulk("GeTe", "rocksalt", a=6.01, cubic=True).repeat((2, 2, 2))


def sb2te3() -> Atoms:
    atoms = crystal(["Te", "Te", "Sb"], basis=[(0, 0, 0), (0, 0, 0.7872), (0, 0, 0.3988)],
                    spacegroup=166, cellpar=[4.264, 4.264, 30.458, 90, 90, 120])
    return atoms.repeat((2, 2, 1))


def gst_hexagonal(sequence) -> Atoms:
    stacking = {1: (1 / 3, 2 / 3), 2: (2 / 3, 1 / 3), 3: (0, 0), 4: (1 / 3, 2 / 3)}
    heights = np.cumsum(GST_HEX_SPACINGS) / GST_HEX_C
    symbols, positions = ["Te"], [(0, 0, 0)]
    for layer, symbol in enumerate(sequence, start=1):
        x, y = stacking[layer]
        z = heights[layer - 1]
        symbols += [symbol, symbol]
        positions += [(x, y, z), (-x % 1, -y % 1, -z % 1)]
    atoms = Atoms(symbols, cell=cellpar_to_cell([GST_HEX_A, GST_HEX_A, GST_HEX_C, 90, 90, 120]),
                  scaled_positions=positions, pbc=True)
    return atoms.repeat((2, 2, 1))


def rocksalt_gst(a: float, repeat, n_ge: int, n_sb: int, rng) -> Atoms:
    """Te on the anion sites; Ge, Sb and vacancies shuffled over the cation sites."""
    lattice = bulk("GeTe", "rocksalt", a=a, cubic=True).repeat(repeat)
    cations = [i for i, s in enumerate(lattice.get_chemical_symbols()) if s == "Ge"]
    order = rng.permutation(cations)
    symbols = lattice.get_chemical_symbols()
    for i in order[:n_ge]:
        symbols[i] = "Ge"
    for i in order[n_ge:n_ge + n_sb]:
        symbols[i] = "Sb"
    vacancies = set(order[n_ge + n_sb:].tolist())
    lattice.set_chemical_symbols(symbols)
    del lattice[sorted(vacancies)]
    return lattice


def strained_rattled(atoms: Atoms, name: str, rng) -> list[Atoms]:
    frames = []
    for scale in SCALES:
        for _ in range(RATTLES_PER_SCALE):
            frame = atoms.copy()
            frame.set_cell(frame.cell * scale, scale_atoms=True)
            frame.positions += rng.normal(scale=RATTLE_STDEV, size=frame.positions.shape)
            frame.wrap()
            frame.info["config_type"] = name
            frame.info["linear_scale"] = scale
            frames.append(frame)
    return frames


def dense_amorphous() -> list[Atoms]:
    frames = []
    for path in sorted(DENSE_DIR.glob("*.xyz")):
        last = read(path, index=-1)
        frame = Atoms(last.get_chemical_symbols(), positions=last.positions, cell=last.cell,
                      pbc=True)
        frame.info["config_type"] = "amorphous_mbd-nl_relaxed"
        frame.info["source_file"] = path.name
        frames.append(frame)
    return frames


def main():
    rng = np.random.default_rng(SEED)
    crystals = {
        "alpha-GeTe": alpha_gete(),
        "rocksalt-GeTe": rocksalt_gete(),
        "Sb2Te3": sb2te3(),
        "hex-GST225-Kooi": gst_hexagonal(KOOI),
        "hex-GST225-Petrov": gst_hexagonal(PETROV),
        "rocksalt-GST225": rocksalt_gst(6.02, (5, 2, 1), 16, 16, rng),
        "rocksalt-GST124": rocksalt_gst(6.04, (2, 2, 2), 8, 16, rng),
    }
    frames = []
    for name, atoms in crystals.items():
        frames += strained_rattled(atoms, name, rng)
    frames += dense_amorphous()
    write(OUT, frames, format="extxyz")
    for name in dict.fromkeys(f.info["config_type"] for f in frames):
        group = [f for f in frames if f.info["config_type"] == name]
        print(f"{name:26s} {len(group)} frames x {len(group[0])} atoms "
              f"({group[0].get_chemical_formula()})")
    print(f"{OUT}: {len(frames)} frames, {sum(len(f) for f in frames)} atoms")


if __name__ == "__main__":
    main()
