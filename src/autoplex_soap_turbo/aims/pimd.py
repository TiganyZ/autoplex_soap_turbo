"""Thermostatted ring-polymer MD (TRPMD) with i-PI driving one FHI-aims client per bead.

Everything runs inside the job's own allocation: i-PI on the batch node, and
``nbeads`` FHI-aims clients as ``srun --exclusive -N 1`` steps, connected over
TCP so the clients may sit on any node of the allocation.

``pile_l`` damps the internal modes at ``pile_lambda`` and the centroid with
``tau_fs``; not PIGLET, which damps the centroid and so destroys the dynamics.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from jobflow import job

from autoplex_soap_turbo.aims.md import DEFAULT_FORCE_PARAMS, _write_inputs
from autoplex_soap_turbo.payload import frames_to_payload

logger = logging.getLogger(__name__)

PIMD_SOURCE = "aims_trpmd"
PREFIX = "trpmd"
IPI_READY = "Starting the polling thread main loop"

#: Seconds of the allocation kept back for i-PI's soft exit and the parse.
WALLTIME_MARGIN = 1200.0

IPI_INPUT = """<simulation verbosity='medium' safe_stride='{traj_stride}'>
  <output prefix='{prefix}'>
    <properties stride='{traj_stride}' filename='out'> [ step, time{{femtosecond}}, conserved{{electronvolt}}, temperature{{kelvin}}, kinetic_cv{{electronvolt}}, potential{{electronvolt}} ] </properties>
    <trajectory filename='pos' stride='{traj_stride}' format='xyz' cell_units='angstrom'> positions{{angstrom}} </trajectory>
    <checkpoint stride='{traj_stride}'/>
  </output>
  <total_steps>{total_steps}</total_steps>
  {total_time}
  <prng><seed>{seed}</seed></prng>
  <ffsocket name='aims' mode='inet' pbc='true'>
    <address>{host}</address>
    <port>{port}</port>
    <timeout>{timeout}</timeout>
  </ffsocket>
  <system>
    <initialize nbeads='{nbeads}'>
      <file mode='xyz' units='angstrom'> init.xyz </file>
      <velocities mode='thermal' units='kelvin'> {temperature} </velocities>
    </initialize>
    <forces><force forcefield='aims'> </force></forces>
    <ensemble><temperature units='kelvin'> {temperature} </temperature></ensemble>
    <motion mode='dynamics'>
      <dynamics mode='nvt'>
        <thermostat mode='pile_l'>
          <tau units='femtosecond'> {tau_fs} </tau>
          <pile_lambda> {pile_lambda} </pile_lambda>
        </thermostat>
        <timestep units='femtosecond'> {timestep_fs} </timestep>
      </dynamics>
    </motion>
  </system>
</simulation>
"""


@dataclass
class AimsPIMDSettings:
    """``user_params`` is the clients' control.in, merged over DEFAULT_FORCE_PARAMS."""

    user_params: dict = field(default_factory=dict)
    nbeads: int = 16
    ranks_per_client: int = 16
    temperature_k: float = 300.0
    timestep_fs: float = 0.5
    total_steps: int = 2000
    tau_fs: float = 100.0
    pile_lambda: float = 0.5
    traj_stride: int = 10
    seed: int = 1
    port: int = 31415
    socket_timeout_s: float = 3600.0
    ipi_command: str = "i-pi"
    aims_command: str = "aims"
    worker: str | None = None
    exec_config: str | None = None
    resources: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> AimsPIMDSettings:
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        return cls(**data)

    def merged_params(self, host: str) -> dict:
        params = dict(DEFAULT_FORCE_PARAMS)
        params.update(self.user_params)
        md_keys = [key for key in params if key.startswith("MD_")]
        if md_keys:
            raise ValueError(f"{md_keys} in the PIMD client control.in; i-PI runs the dynamics")
        if "species_dir" not in params:
            raise ValueError("species_dir is missing from the PIMD user_params")
        params["use_pimd_wrapper"] = f"{host} {self.port}"
        return params

    def time_step_fs(self) -> float:
        return float(self.timestep_fs)


def write_ipi_xyz(atoms: Atoms, path: Path) -> None:
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    lines = [str(len(atoms)),
             f"# CELL(abcABC): {a:.8f} {b:.8f} {c:.8f} {alpha:.5f} {beta:.5f} {gamma:.5f} "
             "positions{angstrom} cell{angstrom}"]
    for symbol, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions, strict=True):
        lines.append(f"{symbol} {x:.8f} {y:.8f} {z:.8f}")
    path.write_text("\n".join(lines) + "\n")


_STEP_RE = re.compile(r"Step:\s*(\d+)")
_BEAD_FILE_RE = re.compile(r"\.pos_(\d+)\.xyz$")


def read_bead_trajectories(directory: Path, cell, time_step_fs: float) -> list[Atoms]:
    """Every saved frame of every bead, tagged with md_step, md_time_fs and bead."""
    frames = []
    for path in sorted(directory.glob(f"{PREFIX}.pos_*.xyz")):
        bead = int(_BEAD_FILE_RE.search(path.name).group(1))
        lines = path.read_text().splitlines()
        i = 0
        while i < len(lines) and lines[i].strip():
            n = int(lines[i])
            step = int(_STEP_RE.search(lines[i + 1]).group(1))
            block = [line.split() for line in lines[i + 2:i + 2 + n]]
            if len(block) < n:
                break
            frame = Atoms([row[0] for row in block],
                          positions=np.array([row[1:4] for row in block], dtype=float),
                          cell=cell, pbc=True)
            frame.info.update(md_step=step, md_time_fs=step * time_step_fs, bead=bead,
                              source=PIMD_SOURCE)
            frames.append(frame)
            i += n + 2
    return frames


def read_properties(path: Path) -> list[list[float]]:
    if not path.is_file():
        return []
    return [[float(x) for x in line.split()] for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def _wait_for_ipi(log: Path, process: subprocess.Popen, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"i-PI exited before listening:\n{log.read_text()[-2000:]}")
        if log.is_file() and IPI_READY in log.read_text():
            return
        time.sleep(2)
    raise RuntimeError(f"i-PI did not start listening within {timeout:.0f} s")


def _launch_clients(settings: AimsPIMDSettings, template: Path, root: Path) -> list:
    aims = shutil.which(settings.aims_command) or settings.aims_command
    clients = []
    for bead in range(settings.nbeads):
        directory = root / f"client_{bead:02d}"
        directory.mkdir(exist_ok=True)
        for name in ("control.in", "geometry.in"):
            shutil.copy(template / name, directory / name)
        out = open(directory / "aims.out", "w")  # noqa: SIM115
        command = ["srun", "--exclusive", "-N", "1", "-n", str(settings.ranks_per_client),
                   "--cpu-bind=cores", aims]
        clients.append((subprocess.Popen(command, cwd=directory, stdout=out,
                                         stderr=subprocess.STDOUT), out))
    return clients


def _stop_clients(clients, grace: float = 120.0) -> None:
    deadline = time.monotonic() + grace
    for process, out in clients:
        try:
            process.wait(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.terminate()
        out.close()


@job(data="frames")
def run_aims_pimd(structure, settings: dict | None = None) -> dict:
    """Run TRPMD with i-PI + FHI-aims and return every saved frame of every bead."""
    from autoplex_soap_turbo.aims.jobs import seconds_remaining_in_allocation  # noqa: PLC0415
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415

    settings = AimsPIMDSettings.from_dict(settings)
    frames = as_atoms(structure)
    if len(frames) != 1:
        raise ValueError(f"run_aims_pimd takes one starting structure, got {len(frames)}")
    start = frames[0]

    root = Path.cwd()
    host = socket.gethostname()
    template = root / "aims_template"
    template.mkdir(exist_ok=True)
    _write_inputs(start, settings.merged_params(host), template)
    write_ipi_xyz(start, root / "init.xyz")

    remaining = seconds_remaining_in_allocation()
    total_time = (f"<total_time>{int(remaining - WALLTIME_MARGIN)}</total_time>"
                  if remaining is not None else "")
    (root / "input.xml").write_text(IPI_INPUT.format(
        prefix=PREFIX, traj_stride=settings.traj_stride, total_steps=settings.total_steps,
        total_time=total_time, seed=settings.seed, host=host, port=settings.port,
        timeout=settings.socket_timeout_s, nbeads=settings.nbeads,
        temperature=settings.temperature_k, tau_fs=settings.tau_fs,
        pile_lambda=settings.pile_lambda, timestep_fs=settings.timestep_fs))

    log = root / "ipi.out"
    with open(log, "w") as ipi_out:
        # Unbuffered, or the ready line sits in Python's buffer and is never seen.
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        server = subprocess.Popen([settings.ipi_command, "input.xml"], cwd=root, env=env,
                                  stdout=ipi_out, stderr=subprocess.STDOUT)
        try:
            _wait_for_ipi(log, server)
        except RuntimeError:
            server.terminate()
            raise
        clients = _launch_clients(settings, template, root)
        server.wait()
        _stop_clients(clients)

    trajectory = read_bead_trajectories(root, start.cell, settings.time_step_fs())
    if not trajectory:
        raise RuntimeError(f"i-PI wrote no bead frames in {root}; see ipi.out")
    steps = sorted({f.info["md_step"] for f in trajectory})
    completed = steps[-1] >= settings.total_steps - settings.traj_stride
    if not completed:
        logger.warning("TRPMD stopped at step %d of %d", steps[-1], settings.total_steps)

    return {
        "dir_name": str(root),
        "completed": completed,
        "n_frames": len(trajectory),
        "nbeads": settings.nbeads,
        "time_step_fs": settings.time_step_fs(),
        "thermo_columns": ["step", "time_fs", "conserved_eV", "temperature_K",
                           "kinetic_cv_eV", "potential_eV"],
        "thermo": read_properties(root / f"{PREFIX}.out"),
        "frames": frames_to_payload(trajectory),
    }
