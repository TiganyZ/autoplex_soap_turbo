#!/usr/bin/env python
"""new_structures.xyz: phosphorus cells for FHI-aims to label with MBD-NL ratios.

    python make_random_cells.py && bash quench_amorphous.sh   # amorphous/ first
    bash fetch_p4_dimer.sh
    python make_new_structures.py

Black P at five interlayer spacings (rigid layers) and compressed, a phosphorene sheet, A7 and
simple-cubic P, molecular P4 crystals at two densities, one P4 molecule, P4 pairs (three
orientations of the turboGAP test scan, and face to face at three separations), and the liquid
and quenched 64-atom cells of quench_amorphous.sh.
"""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.spacegroup import crystal

HERE = Path(__file__).parent
OUT = HERE / "new_structures.xyz"
AMORPHOUS_DIR = HERE / "amorphous"
P4_DIMER_SCAN = HERE / "p4_dimer.xyz"
SEED = 2026
RATTLE_STDEV = 0.04  # A

BLACK_P_CELL = (3.3136, 10.478, 4.3763)  # Cmce, a b c; layers stacked along b
BLACK_P_Y, BLACK_P_Z = 0.10168, 0.08056
BLACK_P_LAYER_SCALES = (0.95, 1.0, 1.08, 1.2, 1.5)  # interlayer period / experimental
PHOSPHORENE_VACUUM = 20.0
A7_A, A7_C, A7_Z = 3.377, 8.806, 0.2134  # R-3m hexagonal setting, ~5 GPa
SC_A = 2.377  # ~10 GPa
P4_BOND = 2.21
P4_CRYSTAL_DENSITIES = (1.83, 1.6)  # g/cm3, 8 molecules
P4_MIN_CONTACT = 3.0  # A between molecules
P4_PLACEMENT_TRIES = 2000
P4_DIMER_FRAMES = (0, 30, 60)
P4_FACE_SEPARATIONS = (4.0, 5.0, 6.5)  # A between centres
MOLECULE_BOX = 15.0
DIMER_BOX = 25.0


def black_p() -> Atoms:
    a, b, c = BLACK_P_CELL
    return crystal("P", [(0, BLACK_P_Y, BLACK_P_Z)], spacegroup=64, cellpar=[a, b, c, 90, 90, 90])


def black_p_layers(scale: float) -> Atoms:
    """Rigid layers: each moves with its centre (y = 0, b/2 or b) when the period changes."""
    atoms = black_p().repeat((3, 1, 2))
    b_old = atoms.cell[1, 1]
    b_new = b_old * scale
    y = atoms.positions[:, 1]
    centre = np.round(2 * y / b_old) / 2
    shifted = atoms.positions.copy()
    shifted[:, 1] = y - centre * b_old + centre * b_new
    atoms.cell[1, 1] = b_new
    atoms.positions = shifted
    atoms.wrap()
    return atoms


def phosphorene() -> Atoms:
    atoms = black_p().repeat((3, 1, 2))
    b = atoms.cell[1, 1]
    keep = np.abs(atoms.positions[:, 1] - b / 2) > b / 4
    atoms = atoms[keep]
    atoms.cell[1, 1] = PHOSPHORENE_VACUUM
    atoms.center(axis=1)
    return atoms


def a7() -> Atoms:
    return crystal("P", [(0, 0, A7_Z)], spacegroup=166,
                   cellpar=[A7_A, A7_A, A7_C, 90, 90, 120]).repeat((3, 3, 1))


def simple_cubic() -> Atoms:
    return Atoms("P", cell=[SC_A] * 3, pbc=True).repeat((3, 3, 3))


def p4() -> Atoms:
    """Tetrahedron with edge P4_BOND, centred on the origin."""
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    return Atoms("P4", positions=corners * P4_BOND / (2 * np.sqrt(2)))


def random_rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def p4_crystal(density: float, rng) -> Atoms:
    """Eight P4 on fcc sites (conventional cell doubled along a), each turned at random until
    it keeps P4_MIN_CONTACT from those placed before it."""
    mass = 4 * 30.974 * 1.66054
    a = (4 * mass / density) ** (1 / 3)
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    sites = np.vstack([fcc, fcc + [1, 0, 0]]) * a
    atoms = Atoms(cell=[2 * a, a, a], pbc=True)
    for site in sites:
        for _ in range(P4_PLACEMENT_TRIES):
            molecule = p4()
            molecule.positions = molecule.positions @ random_rotation(rng).T + site
            trial = atoms + molecule
            contacts = trial.get_all_distances(mic=True)[len(atoms):, :len(atoms)]
            if contacts.size == 0 or contacts.min() > P4_MIN_CONTACT:
                atoms = trial
                break
        else:
            raise RuntimeError(f"no orientation of a P4 fits at {density} g/cm3")
    return atoms


def in_box(atoms: Atoms, box: float) -> Atoms:
    atoms = atoms.copy()
    atoms.cell = [box] * 3
    atoms.pbc = True
    atoms.center()
    return atoms


def p4_face_to_face(separation: float) -> Atoms:
    """Two P4 with facing triangles, one turned 60 degrees (staggered)."""
    first = p4()
    first.rotate((1, 1, 1), (0, 0, -1))  # apex along -z, a face towards +z
    second = first.copy()
    second.rotate(180, "x")
    second.rotate(60, "z")
    second.positions[:, 2] += separation
    return first + second


def p4_pairs() -> list[Atoms]:
    scan = read(P4_DIMER_SCAN, ":")
    frames = [in_box(Atoms(scan[i].symbols, positions=scan[i].positions), DIMER_BOX)
              for i in P4_DIMER_FRAMES]
    frames += [in_box(p4_face_to_face(s), DIMER_BOX) for s in P4_FACE_SEPARATIONS]
    return frames


def rattled(atoms: Atoms, rng) -> Atoms:
    atoms = atoms.copy()
    atoms.positions += rng.normal(scale=RATTLE_STDEV, size=atoms.positions.shape)
    return atoms


def tagged(atoms: Atoms, config_type: str) -> Atoms:
    atoms.info["config_type"] = config_type
    return atoms


def crystals(rng) -> list[Atoms]:
    frames = [tagged(rattled(black_p_layers(s), rng), "black_P") for s in BLACK_P_LAYER_SCALES]
    frames.append(tagged(rattled(black_p_layers(1.0), rng), "black_P"))
    frames.append(tagged(rattled(phosphorene(), rng), "phosphorene"))
    frames.append(tagged(rattled(a7(), rng), "A7"))
    frames.append(tagged(rattled(simple_cubic(), rng), "sc"))
    frames += [tagged(p4_crystal(rho, rng), "P4_molecular") for rho in P4_CRYSTAL_DENSITIES]
    frames.append(tagged(in_box(p4(), MOLECULE_BOX), "P4_molecule"))
    frames += [tagged(f, "P4_dimer") for f in p4_pairs()]
    return frames


def amorphous() -> list[Atoms]:
    frames = []
    for kind, config_type in (("liquid", "liquid"), ("quenched", "amorphous")):
        for path in sorted(AMORPHOUS_DIR.glob(f"{kind}_*.xyz")):
            source = read(path)
            atoms = Atoms(source.symbols, positions=source.positions, cell=source.cell, pbc=True)
            atoms.info = {"config_type": config_type, "density": float(path.stem.split("_")[1])}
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
