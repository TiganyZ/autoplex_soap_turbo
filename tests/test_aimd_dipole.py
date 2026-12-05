"""FHI-aims MD parsing, snapshot carving, and the aimd_dipole flow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from monty.json import jsanitize

from autoplex_soap_turbo.aims.md import read_md_trajectory
from autoplex_soap_turbo.data.dataset import read_dataset
from autoplex_soap_turbo.flows.aimd_dipole import (
    AimdDipoleConfig,
    aimd_dipole_flow,
    select_snapshots,
    snapshot_to_cluster,
)

WORKFLOW = Path(__file__).resolve().parents[1] / "workflows" / "water_aimd_dipole"

# Two MD steps of a 3-atom cell in the layout FHI-aims prints with MD_light.
AIMS_MD_OUT = """
  lattice_vector 5.0 0.0 0.0
  lattice_vector 0.0 5.0 0.0
  lattice_vector 0.0 0.0 5.0
  | Total energy uncorrected      :         -0.100000000000000E+03 eV
  Total atomic forces (unitary forces cleaned) [eV/Ang]:
  |    1          0.100000000000000E+00          0.0          0.0
  |    2          0.0          0.200000000000000E+00          0.0
  |    3          0.0          0.0          0.300000000000000E+00
------------------------------------------------------------
  Complete information for previous time-step:
  | Time step number          :        0
------------------------------------------------------------
  Atomic structure (and velocities) as used in the preceding time step:
                      x [A]             y [A]             z [A]       Atom
   atom               0.00000000        0.00000000        0.00000000  O
     velocity          1.0         0.0         0.0
   atom               0.96000000        0.00000000        0.00000000  H
     velocity          0.0         1.0         0.0
   atom               4.80000000        0.90000000        0.00000000  H
     velocity          0.0         0.0         1.0
------------------------------------------------------------
  | Total energy uncorrected      :         -0.101000000000000E+03 eV
  Total atomic forces (unitary forces cleaned) [eV/Ang]:
  |    1          0.400000000000000E+00          0.0          0.0
  |    2          0.0          0.500000000000000E+00          0.0
  |    3          0.0          0.0          0.600000000000000E+00
------------------------------------------------------------
  Complete information for previous time-step:
  | Time step number          :        1
------------------------------------------------------------
  Atomic structure (and velocities) as used in the preceding time step:
                      x [A]             y [A]             z [A]       Atom
   atom               0.01000000        0.00000000        0.00000000  O
     velocity          1.0         0.0         0.0
   atom               0.97000000        0.00000000        0.00000000  H
     velocity          0.0         1.0         0.0
   atom               4.81000000        0.90000000        0.00000000  H
     velocity          0.0         0.0         1.0
------------------------------------------------------------
"""


def test_md_parser_pairs_each_geometry_with_its_energy_and_forces(tmp_path):
    out = tmp_path / "aims.out"
    out.write_text(AIMS_MD_OUT)
    frames = read_md_trajectory(out, time_step_fs=0.5)

    assert [f.info["md_step"] for f in frames] == [0, 1]
    assert frames[1].info["md_time_fs"] == 0.5
    assert frames[1].info["REF_energy"] == -101.0
    assert np.allclose(frames[1].arrays["REF_forces"][2], [0, 0, 0.6])
    assert np.allclose(frames[1].positions[0], [0.01, 0, 0])
    assert frames[0].pbc.all() and np.allclose(frames[0].cell.lengths(), 5.0)


def test_snapshot_cluster_keeps_every_molecule_whole():
    box = read_dataset(WORKFLOW / "data" / "water16_box.xyz")[0]
    box.info.update(md_step=7, md_time_fs=3.5)
    cluster = snapshot_to_cluster(box, padding=8.0)

    assert cluster.get_chemical_formula() == box.get_chemical_formula()
    assert not cluster.pbc.any()
    assert cluster.info["md_step"] == 7
    assert cluster.info["max_oh"] < 1.2


def test_select_snapshots_skips_then_strides():
    from ase import Atoms

    frames = []
    for step in range(10):
        frame = Atoms("H")
        frame.info.update(md_step=step, md_time_fs=0.5 * step)
        frames.append(frame)
    kept = select_snapshots(frames, skip_fs=1.0, stride=3, max_snapshots=None)
    assert [f.info["md_step"] for f in kept] == [3, 6, 9]


def test_select_snapshots_keeps_every_bead_of_a_step():
    from ase import Atoms

    frames = []
    for step in (0, 10, 20):
        for bead in range(4):
            frame = Atoms("H")
            frame.info.update(md_step=step, md_time_fs=0.5 * step, bead=bead)
            frames.append(frame)
    kept = select_snapshots(frames, skip_fs=0.0, stride=20, max_snapshots=None)
    assert sorted((f.info["md_step"], f.info["bead"]) for f in kept) == \
        [(s, b) for s in (0, 20) for b in range(4)]


def test_series_averages_the_dipole_over_beads():
    from ase import Atoms

    from autoplex_soap_turbo.flows.aimd_dipole import bead_averaged_rows

    frames = []
    for bead, mu in enumerate(([1.0, 0, 0], [3.0, 0, 0])):
        frame = Atoms("H")
        frame.info.update(md_step=40, md_time_fs=20.0, bead=bead, mu=np.array(mu),
                          alpha=np.eye(3) * (bead + 1))
        frames.append(frame)
    (row,) = bead_averaged_rows(frames, "mu", "alpha")
    assert row[:5] == [40, 20.0, 2.0, 0.0, 0.0]
    assert row[6] == pytest.approx(1.5)
    assert row[7] == 2


def test_ipi_bead_files_are_read_per_bead_and_step(tmp_path):
    from ase import Atoms

    from autoplex_soap_turbo.aims.pimd import read_bead_trajectories

    for bead in range(2):
        text = ""
        for step in (0, 10):
            text += ("2\n# CELL(abcABC): 5 5 5 90 90 90  Step: "
                     f"{step}  Bead: {bead} positions{{angstrom}} cell{{angstrom}}\n"
                     f"O 0.0 0.0 {bead}\nH 0.96 0.0 {step}\n")
        (tmp_path / f"trpmd.pos_{bead:02d}.xyz").write_text(text)
    cell = Atoms("H", cell=[5, 5, 5]).cell
    frames = read_bead_trajectories(tmp_path, cell, time_step_fs=0.5)
    keys = sorted((f.info["bead"], f.info["md_step"]) for f in frames)
    assert keys == [(0, 0), (0, 10), (1, 0), (1, 10)]
    last = [f for f in frames if f.info["bead"] == 1 and f.info["md_step"] == 10][0]
    assert last.info["md_time_fs"] == 5.0
    assert np.allclose(last.positions, [[0, 0, 1], [0.96, 0, 10]])


def test_pimd_client_control_in_rejects_md_keywords():
    from autoplex_soap_turbo.aims.pimd import AimsPIMDSettings

    settings = AimsPIMDSettings(user_params={"species_dir": "x", "MD_run": "1 NVE"})
    with pytest.raises(ValueError, match="MD_run"):
        settings.merged_params("node1")
    params = AimsPIMDSettings(user_params={"species_dir": "x"}).merged_params("node1")
    assert params["use_pimd_wrapper"] == "node1 31415"


def test_pimd_flow_serialises_and_uses_the_pimd_stage():
    config = AimdDipoleConfig.from_file(WORKFLOW / "training_pimd.yaml")
    flow = aimd_dipole_flow(config)
    assert flow.jobs[0].name.endswith("aims pimd")
    for node in flow.jobs:
        assert jsanitize(node.function_args, strict=True) is not None
        assert node.config.manager_config["worker"] == "roihu_worker"


def test_flow_serialises_and_lands_on_roihu():
    config = AimdDipoleConfig.from_file(WORKFLOW / "training.yaml")
    flow = aimd_dipole_flow(config)
    for node in flow.jobs:
        assert jsanitize(node.function_args, strict=True) is not None
        assert node.config.manager_config["worker"] == "roihu_worker"


def test_config_requires_an_aimd_section(tmp_path):
    import shutil

    import yaml

    from autoplex_soap_turbo.config import ConfigError

    raw = yaml.safe_load((WORKFLOW / "training.yaml").read_text())
    del raw["aimd"]
    (tmp_path / "training.yaml").write_text(yaml.safe_dump(raw))
    shutil.copytree(WORKFLOW / "data", tmp_path / "data")
    shutil.copy(WORKFLOW / "gap_hypers.yaml", tmp_path)
    with pytest.raises(ConfigError, match="exactly one"):
        AimdDipoleConfig.from_file(tmp_path / "training.yaml")


def test_dataset_include_adds_labelled_frames(tmp_path):
    import shutil

    import yaml
    from ase import Atoms
    from ase.io import write

    from autoplex_soap_turbo.config import TrainingConfig
    from autoplex_soap_turbo.flows.iterative_dipole import prepare_dataset

    def water(mu):
        a = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
        a.info["mu"] = np.array(mu, dtype=float)
        return a

    write(tmp_path / "seed.xyz", [water([0.1, 0, 0]) for _ in range(5)])
    write(tmp_path / "extra.xyz", [water([0, 0.2, 0]) for _ in range(5)])
    ice = WORKFLOW.parent / "water_ice_dipole"
    shutil.copy(ice / "gap_hypers.yaml", tmp_path)
    raw = yaml.safe_load((ice / "training.yaml").read_text())
    raw["dataset"].update(initial="seed.xyz", include=["extra.xyz"])
    cfg = tmp_path / "training.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    settings = TrainingConfig.from_file(cfg)
    out = prepare_dataset.__wrapped__(settings.as_dict())
    assert out["n_with_target"] == 10
