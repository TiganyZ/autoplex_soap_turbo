#!/usr/bin/env python
"""new_structures.xyz: carbon cells for FHI-aims to label with MBD-NL ratios.

    python make_random_cells.py && bash quench_amorphous.sh   # amorphous/ first
    python make_new_structures.py

Diamond at three volumes, AB graphite at five interlayer spacings (rigid layers, up to nearly
separate sheets), graphene, lonsdaleite, the fcc C60 crystal at three lattice constants and one
C60 molecule, and the liquid and quenched 64-atom cells of quench_amorphous.sh.
"""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule
from ase.io import read, write

HERE = Path(__file__).parent
OUT = HERE / "new_structures.xyz"
AMORPHOUS_DIR = HERE / "amorphous"
SEED = 2026
RATTLE_STDEV = 0.04  # A

DIAMOND_A = 3.567
DIAMOND_SCALES = (0.98, 1.0, 1.03)  # linear
GRAPHITE_A = 2.464
GRAPHITE_SPACINGS = (3.0, 3.35, 3.7, 4.5, 6.0)  # A between layers
GRAPHENE_VACUUM = 15.0
LONSDALEITE_A, LONSDALEITE_C = 2.51, 4.12
C60_FCC_A = (13.6, 14.17, 15.0)  # A; 14.17 experimental
C60_BOX = 20.0


def diamond(scale: float) -> Atoms:
    return bulk("C", "diamond", a=DIAMOND_A * scale, cubic=True).repeat((2, 2, 2))


def graphite(spacing: float) -> Atoms:
    a = GRAPHITE_A
    cell = [[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [0, 0, 2 * spacing]]
    frac = [[0, 0, 0.25], [0, 0, 0.75], [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]]
    return Atoms("C4", cell=cell, scaled_positions=frac, pbc=True).repeat((4, 4, 1))


def graphene() -> Atoms:
    a = GRAPHITE_A
    cell = [[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [0, 0, GRAPHENE_VACUUM]]
    frac = [[0, 0, 0.5], [1 / 3, 2 / 3, 0.5]]
    return Atoms("C2", cell=cell, scaled_positions=frac, pbc=True).repeat((4, 4, 1))


def lonsdaleite() -> Atoms:
    a, c, u = LONSDALEITE_A, LONSDALEITE_C, 0.0625
    cell = [[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [0, 0, c]]
    frac = [[1 / 3, 2 / 3, u], [2 / 3, 1 / 3, 0.5 + u], [1 / 3, 2 / 3, 0.375 + u],
            [2 / 3, 1 / 3, 0.875 + u]]
    return Atoms("C4", cell=cell, scaled_positions=frac, pbc=True).repeat((3, 3, 2))


def c60_crystal(a: float) -> Atoms:
    atoms = molecule("C60")
    atoms.center()
    atoms.positions -= atoms.get_center_of_mass()
    atoms.cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    atoms.pbc = True
    atoms.wrap()
    return atoms


def c60_molecule() -> Atoms:
    atoms = molecule("C60")
    atoms.cell = [C60_BOX] * 3
    atoms.pbc = True
    atoms.center()
    return atoms


def rattled(atoms: Atoms, rng) -> Atoms:
    atoms = atoms.copy()
    atoms.positions += rng.normal(scale=RATTLE_STDEV, size=atoms.positions.shape)
    return atoms


def tagged(atoms: Atoms, config_type: str) -> Atoms:
    atoms.info["config_type"] = config_type
    return atoms


def crystals(rng) -> list[Atoms]:
    frames = []
    for scale in DIAMOND_SCALES:
        frames += [tagged(rattled(diamond(scale), rng), "diamond") for _ in range(2)]
    frames += [tagged(rattled(graphite(d), rng), "graphite") for d in GRAPHITE_SPACINGS]
    frames += [tagged(rattled(graphene(), rng), "graphene") for _ in range(2)]
    frames.append(tagged(rattled(lonsdaleite(), rng), "lonsdaleite"))
    frames += [tagged(rattled(c60_crystal(a), rng), "c60") for a in C60_FCC_A]
    frames.append(tagged(rattled(c60_molecule(), rng), "c60_molecule"))
    return frames


def amorphous() -> list[Atoms]:
    frames = []
    for kind, config_type in (("liquid", "liquid"), ("quenched", "amorphous")):
        for path in sorted(AMORPHOUS_DIR.glob(f"{kind}_*.xyz")):
            atoms = read(path)
            for key in list(atoms.arrays):
                if key not in ("numbers", "positions"):
                    del atoms.arrays[key]
            atoms.info = {"config_type": config_type,
                          "density": float(path.stem.split("_")[1])}
            atoms.calc = None
            frames.append(atoms)
    if not frames:
        raise SystemExit(f"no liquid_*.xyz / quenched_*.xyz in {AMORPHOUS_DIR}; "
                         "run quench_amorphous.sh first")
    return frames


def main():
    rng = np.random.default_rng(SEED)
    frames = crystals(rng) + amorphous()
    write(OUT, frames, format="extxyz")
    counts = {}
    for frame in frames:
        counts[frame.info["config_type"]] = counts.get(frame.info["config_type"], 0) + 1
    print(f"{OUT}: {len(frames)} cells, {sum(len(f) for f in frames)} atoms; {counts}")


if __name__ == "__main__":
    main()
