"""FHI-aims MD or TRPMD of a water box, then a DFPT dipole and polarizability per snapshot.

Stages:
  1. ``run_aims_md`` (``aimd`` section, classical BOMD) or ``run_aims_pimd``
     (``pimd`` section, i-PI TRPMD with one FHI-aims client per bead).
  2. ``md_snapshots_to_clusters`` -- MD steps after ``skip_fs`` that are
     multiples of ``stride``; every bead of such a step, each with all molecules
     unwrapped whole into vacuum (``snapshots`` section).
  3. the repository's FHI-aims DFPT stage (``aims`` section, ``molecular: true``).
  4. ``dipole_time_series`` -- per MD step, the dipole averaged over beads.

The total dipole of a periodic cell is not defined, so stage 3 computes the
dipole of the same molecules isolated in vacuum, at the MD geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from jobflow import Flow, job

from autoplex_soap_turbo.aims.md import AimsMDSettings, run_aims_md
from autoplex_soap_turbo.aims.pimd import AimsPIMDSettings, run_aims_pimd
from autoplex_soap_turbo.config import ConfigError, TrainingConfig, _build, _load_yaml
from autoplex_soap_turbo.data.dataset import read_dataset
from autoplex_soap_turbo.flows import iterative_dipole
from autoplex_soap_turbo.flows.common import apply_worker, as_atoms
from autoplex_soap_turbo.flows.iterative_dipole import SEED_PASS
from autoplex_soap_turbo.payload import frames_to_payload


@dataclass
class SnapshotSettings:
    skip_fs: float = 0.0
    stride: int = 1
    padding: float = 8.0
    max_snapshots: int | None = None


@dataclass
class AimdDipoleConfig:
    training: TrainingConfig
    aimd: AimsMDSettings | None = None
    pimd: AimsPIMDSettings | None = None
    snapshots: SnapshotSettings = field(default_factory=SnapshotSettings)

    @classmethod
    def from_file(cls, path: str | Path) -> AimdDipoleConfig:
        path = Path(path).resolve()
        raw = _load_yaml(path.read_text()) or {}
        if ("aimd" in raw) == ("pimd" in raw):
            raise ConfigError(f"{path.name}: give exactly one of an 'aimd' or a 'pimd' section")
        aimd = pimd = None
        if "aimd" in raw:
            aimd = _build(AimsMDSettings, raw.pop("aimd"), f"{path.name}: aimd")
        else:
            pimd = _build(AimsPIMDSettings, raw.pop("pimd"), f"{path.name}: pimd")
        snapshots = _build(SnapshotSettings, raw.pop("snapshots", None), f"{path.name}: snapshots")
        if pimd is not None and snapshots.stride % pimd.traj_stride:
            raise ConfigError(f"{path.name}: snapshots.stride ({snapshots.stride}) must be a "
                              f"multiple of pimd.traj_stride ({pimd.traj_stride})")
        training = TrainingConfig.from_mapping(raw, path)
        if training.reference_backend() != "aims" or not training.aims.molecular:
            raise ConfigError(f"{path.name}: the 'aims' section must be present with molecular: true")
        return cls(training=training, aimd=aimd, pimd=pimd, snapshots=snapshots)

    @property
    def name(self) -> str:
        return self.training.name

    @property
    def project(self) -> str | None:
        return self.training.project

    @property
    def dynamics(self):
        return self.pimd if self.pimd is not None else self.aimd


def select_snapshots(frames, skip_fs: float, stride: int, max_snapshots: int | None):
    """Frames whose step is a multiple of ``stride`` after ``skip_fs``; all beads of a step."""
    stride = max(1, stride)
    steps = sorted({f.info["md_step"] for f in frames
                    if f.info["md_time_fs"] >= skip_fs and f.info["md_step"] % stride == 0})
    if max_snapshots:
        steps = steps[:max_snapshots]
    keep = set(steps)
    return [f for f in frames if f.info["md_step"] in keep]


def snapshot_to_cluster(frame, padding: float):
    """All molecules of a periodic water frame, unwrapped whole into vacuum."""
    from autoplex_soap_turbo.data.carve import assign_molecules, carve_cluster  # noqa: PLC0415

    mols = assign_molecules(frame)
    carve = carve_cluster(frame, int(mols.oxygens[0]), mols.n_molecules, mols=mols,
                          padding=padding)
    cluster = carve.atoms
    for key in ("md_step", "md_time_fs", "bead"):
        if key in frame.info:
            cluster.info[key] = frame.info[key]
    cluster.info["max_oh"] = carve.max_oh
    cluster.info["n_shared_protons"] = carve.n_shared
    return cluster


@job(data="frames")
def md_snapshots_to_clusters(md_output, snapshot_settings: dict) -> dict:
    settings = SnapshotSettings(**snapshot_settings)
    frames = select_snapshots(as_atoms(md_output), settings.skip_fs, settings.stride,
                              settings.max_snapshots)
    if not frames:
        raise ValueError("no MD frames left after skip_fs/stride")
    clusters = [snapshot_to_cluster(f, settings.padding) for f in frames]
    return {"n_frames": len(clusters),
            "md_steps": sorted({c.info["md_step"] for c in clusters}),
            "frames": frames_to_payload(clusters)}


def _alpha_iso(alpha) -> float:
    if alpha is None:
        return float("nan")
    return float(np.trace(np.asarray(alpha, dtype=float).reshape(3, 3)) / 3.0)


def bead_averaged_rows(frames, dipole_key: str, polarizability_key: str) -> list[list]:
    """Per MD step: step, time, bead-averaged mu (3), |<mu>|, <alpha_iso>, n_beads."""
    by_step: dict[int, list] = {}
    for f in frames:
        by_step.setdefault(int(f.info["md_step"]), []).append(f)
    rows = []
    for step in sorted(by_step):
        group = by_step[step]
        mu = np.mean([np.asarray(f.info[dipole_key], dtype=float) for f in group], axis=0)
        alpha = np.mean([_alpha_iso(f.info.get(polarizability_key)) for f in group])
        rows.append([step, float(group[0].info["md_time_fs"]), *mu.tolist(),
                     float(np.linalg.norm(mu)), float(alpha), len(group)])
    return rows


@job
def dipole_time_series(harvest: dict, dipole_key: str, polarizability_key: str) -> dict:
    rows = bead_averaged_rows(as_atoms(harvest), dipole_key, polarizability_key)
    return {"columns": ["md_step", "time_fs", "mu_x_eA", "mu_y_eA", "mu_z_eA",
                        "mu_abs_eA", "alpha_iso_A3", "n_beads"],
            "rows": rows,
            "n_harvested": harvest.get("n_harvested"),
            "n_failed": harvest.get("n_failed")}


def read_start(config: AimdDipoleConfig):
    frames = read_dataset(config.training.resolve(config.training.dataset.initial))
    if len(frames) != 1 or not all(frames[0].get_pbc()):
        raise ConfigError("dataset.initial must hold one periodic starting structure")
    return frames[0]


def aimd_dipole_flow(config: AimdDipoleConfig) -> Flow:
    training = config.training
    start = frames_to_payload([read_start(config)])
    if config.pimd is not None:
        md = run_aims_pimd(start, config.pimd.as_dict())
        md.name = f"{training.name}: aims pimd"
    else:
        md = run_aims_md(start, config.aimd.as_dict())
        md.name = f"{training.name}: aims md"
    apply_worker(md, config.dynamics)

    clusters = md_snapshots_to_clusters(md.output["frames"], vars(config.snapshots))
    clusters.name = f"{training.name}: snapshots"
    apply_worker(clusters, training.aims)

    # looked up on the module so --stub can replace it
    dfpt = iterative_dipole._reference_stage(clusters.output["frames"], training, SEED_PASS)

    series = dipole_time_series(dfpt.output, training.dataset.dipole_key,
                                training.dataset.polarizability_key)
    series.name = f"{training.name}: dipole series"
    apply_worker(series, training.aims)

    return Flow([md, clusters, dfpt, series], output=series.output, name=training.name)


def describe(flow, config: AimdDipoleConfig) -> None:
    start = read_start(config)
    snap = config.snapshots
    print(f"\nflow: {flow.name}")
    print(f"  start      : {start.get_chemical_formula()}, cell {start.cell.lengths().round(3)}")
    if config.pimd is not None:
        p = config.pimd
        print(f"  TRPMD      : {p.nbeads} beads x {p.ranks_per_client} ranks, {p.total_steps} "
              f"steps of {p.timestep_fs} fs at {p.temperature_k} K, saved every {p.traj_stride}")
    else:
        print(f"  MD         : {config.aimd.merged_params()['MD_run']}, "
              f"dt {config.aimd.time_step_fs()} fs")
    print(f"  snapshots  : from {snap.skip_fs} fs, every {snap.stride} steps, "
          f"max {snap.max_snapshots}")
    print(f"  DFPT       : {config.training.aims.user_params.get('species_dir')}")
    for index, node in enumerate(flow.jobs):
        worker = (node.config.manager_config or {}).get("worker", "(default)")
        print(f"    {index}. {node.name}  [{worker}]")
