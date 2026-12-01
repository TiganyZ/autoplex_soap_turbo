#!/usr/bin/env python
"""amorphous/start_<density>.xyz: random 64-atom carbon cells, the starts of quench_amorphous.sh.

    python make_random_cells.py
"""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

SYMBOL = "C"
N_ATOMS = 64
DENSITIES = (1.5, 2.0, 2.5, 3.0, 3.3)  # g/cm3
MIN_DISTANCE = 1.2  # A
SEED = 2026
OUT_DIR = Path(__file__).with_name("amorphous")


def cell_length(density: float, mass: float) -> float:
    return (N_ATOMS * mass * 1.66054 / density) ** (1 / 3)


def random_cell(density: float, rng) -> Atoms:
    probe = Atoms(SYMBOL)
    length = cell_length(density, probe.get_masses()[0])
    atoms = Atoms(cell=[length] * 3, pbc=True)
    while len(atoms) < N_ATOMS:
        trial = atoms + Atoms(SYMBOL, positions=[rng.random(3) * length])
        if len(atoms) == 0 or trial.get_distances(-1, range(len(atoms)), mic=True).min() > MIN_DISTANCE:
            atoms = trial
    return atoms


def main():
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    for density in DENSITIES:
        path = OUT_DIR / f"start_{density:.1f}.xyz"
        write(path, random_cell(density, rng), format="extxyz")
        print(path)


if __name__ == "__main__":
    main()
