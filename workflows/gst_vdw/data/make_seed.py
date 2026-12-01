#!/usr/bin/env python
"""Write seed.xyz beside this script from the GST PBE dataset.

    python make_seed.py /path/to/GST_dataset.zip

Takes GST_v8_tagged_1.xyz (what soap_turbo_pot_v8_3 was fitted to) and
GST_meltquench9.xyz, and renames their labels to the REF_ keys the fit reads:
``energy`` -> REF_energy, ``forces`` -> REF_forces, ``virial`` -> REF_virial
(nine numbers). The per-frame sigmas stay. meltquench9 has none, so it gets
meltquench8's rule. GST_MAD_structs_900.xyz is left out: its energies are a
GAP's, not DFT.
"""

import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import iread, write

LABELLED = ("GST_v8_tagged_1.xyz", "GST_meltquench9.xyz")
# meltquench8's tags: energy 0.001 eV and virial 0.01 eV per sqrt(atom), forces 0.1 eV/A.
ENERGY_SIGMA_PER_SQRT_ATOM = 0.001
VIRIAL_SIGMA_PER_SQRT_ATOM = 0.01
FORCE_COMPONENT_SIGMA = 0.1


def seed_frame(frame: Atoms) -> Atoms:
    out = Atoms(frame.get_chemical_symbols(), positions=frame.positions,
                cell=frame.cell, pbc=True)
    out.info["config_type"] = frame.info["config_type"]
    out.info["REF_energy"] = float(frame.calc.results["energy"])
    out.arrays["REF_forces"] = np.asarray(frame.calc.results["forces"], dtype=float)
    out.info["REF_virial"] = np.asarray(frame.info["virial"], dtype=float).reshape(9)
    root_n = np.sqrt(len(frame))
    out.info["energy_sigma"] = frame.info.get("energy_sigma", ENERGY_SIGMA_PER_SQRT_ATOM * root_n)
    out.info["virial_sigma"] = frame.info.get("virial_sigma", VIRIAL_SIGMA_PER_SQRT_ATOM * root_n)
    sigma = frame.arrays.get("force_component_sigma")
    out.arrays["force_component_sigma"] = (
        np.asarray(sigma, dtype=float) if sigma is not None
        else np.full((len(frame), 3), FORCE_COMPONENT_SIGMA))
    return out


def read_labelled(archive: Path) -> list[Atoms]:
    frames = []
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as zf:
        for name in LABELLED:
            zf.extract(name, tmp)
            frames += [seed_frame(f) for f in iread(Path(tmp) / name, index=":")]
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    seed = read_labelled(args.archive)
    out = Path(__file__).with_name("seed.xyz")
    write(out, seed, format="extxyz")
    print(f"{len(seed)} frames, {sum(len(f) for f in seed)} atoms -> {out}")
