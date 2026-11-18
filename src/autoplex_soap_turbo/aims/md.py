"""Born-Oppenheimer MD with FHI-aims, returned as frames with energies and forces.

FHI-aims runs the whole trajectory in one process (``MD_run``); this job writes
the inputs, runs it, and parses every step of ``aims.out``. Each frame carries
``md_step`` and ``md_time_fs`` so later stages can be lined up with it.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from jobflow import job

from autoplex_soap_turbo.fitting.energy_gap import ENERGY_KEY, FORCES_KEY
from autoplex_soap_turbo.payload import frames_to_payload

logger = logging.getLogger(__name__)

#: The PBE+TS force call shared by classical MD and the PIMD clients.
DEFAULT_FORCE_PARAMS: dict = {
    "xc": "pbe",
    "vdw_correction_hirshfeld": True,
    "relativistic": "atomic_zora scalar",
    "k_grid": [2, 2, 2],
    "sc_accuracy_rho": 1e-5,
}

#: 300 K, Bussi thermostat. ``MD_light`` still prints every step's geometry,
#: energy and forces, which is all :func:`read_md_trajectory` reads.
DEFAULT_MD_PARAMS: dict = {
    **DEFAULT_FORCE_PARAMS,
    "MD_run": "1.0 NVT_parrinello 300 0.1",
    "MD_time_step": 0.0005,
    "MD_MB_init": 300,
    "MD_RNG_seed": 1,
    "MD_clean_rotations": False,
    "output_level": "MD_light",
}

MD_SOURCE = "aims_md"


@dataclass
class AimsMDSettings:
    """``user_params`` are merged over :data:`DEFAULT_MD_PARAMS`."""

    user_params: dict = field(default_factory=dict)
    worker: str | None = None
    exec_config: str | None = None
    resources: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> AimsMDSettings:
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        return cls(**data)

    def merged_params(self) -> dict:
        params = dict(DEFAULT_MD_PARAMS)
        params.update(self.user_params)
        if "MD_run" not in params:
            raise ValueError("MD_run is missing, so FHI-aims would run a single point")
        if "species_dir" not in params:
            raise ValueError("species_dir is missing from the MD user_params")
        return params

    def time_step_fs(self) -> float:
        return float(self.merged_params()["MD_time_step"]) * 1000.0


_STEP_RE = re.compile(r"\|\s*Time step number\s*:\s*(\d+)")
_ENERGY_RE = re.compile(r"\|\s*Total energy uncorrected\s*:\s*([-+0-9.Ee]+)\s*eV")
_ATOM_RE = re.compile(r"^\s*atom\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+(\S+)")
_FORCE_RE = re.compile(r"^\s*\|\s*\d+\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)")
_LATTICE_RE = re.compile(r"^\s*lattice_vector\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)")


def _first_lattice(lines: list[str]) -> np.ndarray | None:
    vectors = []
    for line in lines:
        match = _LATTICE_RE.match(line)
        if match:
            vectors.append([float(x) for x in match.groups()])
            if len(vectors) == 3:
                return np.array(vectors)
    return None


def _read_block(lines: list[str], start: int, pattern: re.Pattern, skip: int):
    """Consecutive matches of ``pattern`` after ``skip`` header lines."""
    rows, i = [], start + skip
    while i < len(lines):
        match = pattern.match(lines[i])
        if match:
            rows.append(match.groups())
        elif lines[i].strip().startswith("velocity"):
            pass
        else:
            break
        i += 1
    return rows


def read_md_trajectory(output: str | Path, time_step_fs: float) -> list[Atoms]:
    """Every completed MD step in ``aims.out``, with its DFT energy and forces.

    Each step ends with a "Complete information for previous time-step" block
    holding the geometry; the energy and forces are the last ones printed before
    it. A run cut short still yields the steps it finished.
    """
    from autoplex_soap_turbo.aims.parse import _read_text  # noqa: PLC0415

    lines = _read_text(Path(output)).splitlines()
    cell = _first_lattice(lines)
    energy, forces, step = None, None, None
    frames = []
    for i, line in enumerate(lines):
        if (match := _ENERGY_RE.search(line)):
            energy = float(match.group(1))
        elif "Total atomic forces" in line:
            forces = np.array(_read_block(lines, i, _FORCE_RE, 1), dtype=float)
        elif (match := _STEP_RE.search(line)):
            step = int(match.group(1))
        elif "Atomic structure (and velocities) as used in the preceding time step" in line:
            rows = _read_block(lines, i, _ATOM_RE, 2)
            symbols = [r[3] for r in rows]
            positions = np.array([r[:3] for r in rows], dtype=float)
            frame = Atoms(symbols, positions=positions, cell=cell, pbc=cell is not None)
            frame.info["md_step"] = step
            frame.info["md_time_fs"] = step * time_step_fs
            frame.info["source"] = MD_SOURCE
            if energy is not None:
                frame.info[ENERGY_KEY] = energy
            if forces is not None and len(forces) == len(frame):
                frame.set_array(FORCES_KEY, forces)
            frames.append(frame)
    return frames


def _write_inputs(atoms: Atoms, params: dict, directory: Path) -> None:
    from pymatgen.io.aims.sets.core import StaticSetGenerator  # noqa: PLC0415
    from pymatgen.io.ase import AseAtomsAdaptor  # noqa: PLC0415

    structure = AseAtomsAdaptor().get_structure(atoms)
    generator = StaticSetGenerator(user_params=params)
    generator.get_input_set(structure).write_input(directory, overwrite=True)


@job(data="frames")
def run_aims_md(structure, settings: dict | None = None) -> dict:
    """Run one FHI-aims MD trajectory and return every step as a frame."""
    from autoplex_soap_turbo.aims.jobs import (  # noqa: PLC0415
        AIMS_SUCCESS,
        _run_aims_bounded,
        seconds_remaining_in_allocation,
    )
    from autoplex_soap_turbo.aims.parse import _read_text  # noqa: PLC0415
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415

    settings = AimsMDSettings.from_dict(settings)
    frames = as_atoms(structure)
    if len(frames) != 1:
        raise ValueError(f"run_aims_md takes one starting structure, got {len(frames)}")

    directory = Path.cwd()
    _write_inputs(frames[0], settings.merged_params(), directory)

    remaining = seconds_remaining_in_allocation()
    # Leave time to parse and store the trajectory.
    budget = remaining - 600.0 if remaining is not None else None
    timed_out = False
    try:
        _run_aims_bounded(budget)
    except subprocess.TimeoutExpired:
        timed_out = True

    output = directory / "aims.out"
    completed = AIMS_SUCCESS in _read_text(output) if output.is_file() else False
    trajectory = read_md_trajectory(output, settings.time_step_fs())
    if not trajectory:
        raise RuntimeError(f"no MD steps in {output}")
    if not completed:
        logger.warning("FHI-aims MD did not finish (timed out: %s); keeping %d steps",
                       timed_out, len(trajectory))

    return {
        "dir_name": str(directory),
        "completed": completed,
        "n_frames": len(trajectory),
        "time_step_fs": settings.time_step_fs(),
        "frames": frames_to_payload(trajectory),
    }
