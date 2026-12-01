"""Hirshfeld volumes for turboGAP dispersion: labels, fit, potential, loop.

VASP labels RELVOL with TS pairs switched off; gap_fit fits it as a local
property on the energy model's descriptor; the GP goes into the energy model's
soap_turbo blocks; the GST workflow runs the whole loop.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write
from jobflow import run_locally
from monty.json import jsanitize

from autoplex_soap_turbo.payload import frames_to_payload

REPO = Path(__file__).resolve().parents[1]
GST = REPO / "workflows" / "gst_vdw"


# ------------------------------------------------------------- descriptor --


def test_poly3operator_survives_into_the_descriptor_string():
    from autoplex_soap_turbo.config import _gap_settings
    from autoplex_soap_turbo.fitting.descriptors import descriptor_strings

    gap = _gap_settings({"GAP": {"general": {"soap_turbo": True, "soap": False},
                                 "soap_turbo": {"basis": "poly3operator"}}})
    assert all("basis=poly3operator" in d for d in descriptor_strings(gap, ["Ge", "Te"]))


def test_a_basis_nobody_knows_is_still_refused():
    from autoplex_soap_turbo.config import _gap_settings

    with pytest.raises(Exception, match="basis"):
        _gap_settings({"GAP": {"soap_turbo": {"basis": "poly4"}}})


# -------------------------------------------------------------------- fit --


def gst_hypers():
    from autoplex_soap_turbo.config import _gap_settings, _read_yaml

    return _gap_settings(_read_yaml(GST / "gap_hypers.yaml"))


def test_the_local_property_fit_fits_only_the_property():
    from autoplex_soap_turbo.fitting.local_property_gap import (
        LocalPropertyFitConfig,
        build_local_property_gap_parameters,
    )

    args = build_local_property_gap_parameters(
        gst_hypers(), ["Ge", "Sb", "Te"], "train.extxyz", "h.xml",
        {"Ge": 0.8, "Sb": 0.85, "Te": 0.9}, LocalPropertyFitConfig(zeta=4, n_sparse=300))
    text = " ".join(args)
    assert "local_property_parameter_name=REF_hirshfeld_v" in text
    assert "local_property0={Ge:0.8:Sb:0.85:Te:0.9}" in text
    for target in ("energy", "force", "virial"):
        assert f"{target}_parameter_name=_not_fitted_" in text
    gap = next(a for a in args if a.startswith("gap="))
    assert gap.count("soap_turbo") == 3 and "distance_2b" not in gap
    assert "zeta=4" in gap and "n_sparse=300" in gap
    assert "config_type_n_sparse" not in gap
    assert "basis=poly3operator" in gap


def test_a_species_without_labels_is_refused():
    from autoplex_soap_turbo.fitting.local_property_gap import species_means

    frame = Atoms("GeTe", positions=[[0, 0, 0], [0, 0, 2.8]], cell=[6, 6, 6], pbc=True)
    frame.arrays["REF_hirshfeld_v"] = np.array([0.8, 0.9])
    with pytest.raises(ValueError, match="Sb"):
        species_means([frame], "REF_hirshfeld_v", ["Ge", "Sb", "Te"])


# -------------------------------------------------------------- potential --


def gp_xml(path: Path, sparse_files, alphas, zeta, delta, rcut=5.5, command=""):
    coords = []
    for index, (sparse, values) in enumerate(zip(sparse_files, alphas, strict=True), start=1):
        rows = "".join(f'<sparseX i="{i}" alpha="{a}" sparseCutoff="1.0"/>'
                       for i, a in enumerate(values, start=1))
        coords.append(
            f'<gpCoordinates dimensions="4" sparseX_filename="{sparse}"><theta/>'
            f"<descriptor>soap_turbo rcut_hard={rcut} alpha_max={{4 4}} n_species=2 "
            f"species_Z={{32 52}} central_index={index} zeta={zeta} delta={delta} "
            f"n_sparse={len(values)} basis=poly3operator</descriptor>{rows}</gpCoordinates>")
        (path.parent / sparse).write_text("0.1\n" * 4 * len(values))
    path.write_text(f'<GAP><GAP_params><gpSparse>{"".join(coords)}</gpSparse>'
                    f"<command_line><![CDATA[{command}]]></command_line></GAP_params></GAP>")
    return path


def converted_energy_gap(directory: Path) -> Path:
    directory.mkdir(parents=True)
    blocks = []
    for index in (1, 2):
        blocks.append(
            f"gap_beg soap_turbo\nn_species = 2\nspecies = Ge Te\ncentral_species = {index}\n"
            f'desc_sparse = "gap_files/energy/e.sparseX.{index}"\n'
            f'alphas_sparse = "gap_files/energy/alphas_soap_turbo_{index}.dat"\ngap_end\n')
    blocks.append('gap_beg core_pot\nspecies1 = Ge\nspecies2 = Ge\n'
                  'core_pot_file = "gap_files/energy/core_pot_1.dat"\ngap_end\n')
    potential = directory / "energy.gap"
    potential.write_text("\n".join(blocks))
    return potential


def test_each_block_gets_its_own_species_sparse_set(tmp_path):
    from autoplex_soap_turbo.turbogap.potential import attach_local_property

    (tmp_path / "fit").mkdir()
    energy = gp_xml(tmp_path / "fit" / "e.xml", ["e.sparseX.1", "e.sparseX.2"],
                    [[1.0, 2.0], [3.0]], zeta=6, delta=0.1)
    local = gp_xml(tmp_path / "fit" / "h.xml", ["h.sparseX.1", "h.sparseX.2"],
                   [[0.5, 0.6], [0.7]], zeta=4, delta=0.2,
                   command="local_property0={Ge:0.8:Te:0.9} gp_file=h.xml")
    potential = converted_energy_gap(tmp_path / "gap_files" / "energy")

    assert attach_local_property(potential, energy, local, "hirshfeld_v") == 2

    blocks = potential.read_text().split("gap_beg")
    ge = next(b for b in blocks if "central_species = 1" in b)
    te = next(b for b in blocks if "central_species = 2" in b)
    assert 'local_property_qs = "gap_files/energy/h.sparseX.1"' in ge
    assert 'local_property_qs = "gap_files/energy/h.sparseX.2"' in te
    assert "local_property_v0s = 0.8" in ge and "local_property_v0s = 0.9" in te
    assert "local_property_zetas = 4" in te and "local_property_deltas = 0.2" in te
    assert 'local_property_labels = "hirshfeld_v"' in ge
    assert "local_property" not in next(b for b in blocks if "core_pot" in b)
    alphas = (tmp_path / "gap_files" / "energy" / "alphas_hirshfeld_v_2.dat").read_text()
    assert [float(x) for x in alphas.split()] == [0.7]
    assert (tmp_path / "gap_files" / "energy" / "h.sparseX.2").is_file()


def test_a_property_fitted_on_another_descriptor_is_refused(tmp_path):
    from autoplex_soap_turbo.turbogap.potential import attach_local_property

    (tmp_path / "fit").mkdir()
    energy = gp_xml(tmp_path / "fit" / "e.xml", ["e.1", "e.2"], [[1.0], [2.0]], 6, 0.1)
    local = gp_xml(tmp_path / "fit" / "h.xml", ["h.1", "h.2"], [[0.5], [0.6]], 4, 0.2,
                   rcut=5.0, command="local_property0={Ge:0.8:Te:0.9}")
    potential = converted_energy_gap(tmp_path / "gap_files" / "energy")
    with pytest.raises(ValueError, match="rcut_hard"):
        attach_local_property(potential, energy, local, "hirshfeld_v")


def test_core_pot_blocks_survive_dropping_empty_descriptors(tmp_path):
    from autoplex_soap_turbo.turbogap.potential import drop_empty_sparse_blocks

    potential = converted_energy_gap(tmp_path / "gap_files" / "energy")
    (tmp_path / "gap_files" / "energy" / "alphas_soap_turbo_1.dat").write_text("0.1 1.0\n")
    (tmp_path / "gap_files" / "energy" / "alphas_soap_turbo_2.dat").write_text("\n")

    assert drop_empty_sparse_blocks(potential, tmp_path) == ["soap_turbo"]
    text = potential.read_text()
    assert "gap_beg core_pot" in text
    assert "central_species = 1" in text and "central_species = 2" not in text


# ------------------------------------------------------------------- VASP --


TS_TABLE = """
  Parameters of vdW forcefield:
            C6ts              R0ts           ALPHAts        RELVOL
            (au)              (au)            (au)
   ---------------------------------------------------------------
   Ge        300.000          4.000         38.000          0.84700000
   Te        350.000          4.100         35.000          0.93300000

  vdW correction parametrized for the method pbe
"""


def test_relvol_is_read_per_atom():
    from autoplex_soap_turbo.vasp.parse import parse_vasp_hirshfeld

    np.testing.assert_allclose(parse_vasp_hirshfeld("x" + TS_TABLE, 2), [0.847, 0.933])
    assert parse_vasp_hirshfeld("no table", 2) is None
    with pytest.raises(ValueError, match="2 rows for 3 atoms"):
        parse_vasp_hirshfeld(TS_TABLE, 3)


def test_hirshfeld_statics_switch_ts_pairs_off():
    from autoplex_soap_turbo.vasp.statics import VaspStaticSettings, hirshfeld_incar

    incar = VaspStaticSettings(hirshfeld=True).merged_incar()
    assert incar["IVDW"] == 20 and 1.0 < incar["VDW_RADIUS"] <= 1.2
    with pytest.raises(ValueError, match="TS pairs"):
        hirshfeld_incar(5.0)
    with pytest.raises(ValueError, match="IVDW 20"):
        VaspStaticSettings(hirshfeld=True, user_incar_settings={"IVDW": 11}).merged_incar()


def ge_te(cell=6.0):
    return Atoms("TeGe", positions=[[0, 0, 0], [3.0, 0, 0]], cell=[cell] * 3, pbc=True)


def static_task(atoms_in_vasp_order: Atoms, directory="host:/x", ivdw=None):
    from pymatgen.io.ase import AseAtomsAdaptor

    incar = {"ENCUT": 650, "ISMEAR": 0, "SIGMA": 0.1}
    if ivdw:
        incar.update(IVDW=20, VDW_RADIUS=1.1)
    forces = [[float(i + 1), 0.0, 0.0] for i in range(len(atoms_in_vasp_order))]
    return {"dir_name": directory, "input": {"incar": incar, "potcar_spec": []},
            "output": {"energy": -9.0, "forces": forces, "stress": np.zeros((3, 3)).tolist(),
                       "structure": AseAtomsAdaptor().get_structure(
                           atoms_in_vasp_order).as_dict()},
            "calcs_reversed": [{"output": {"ionic_steps": [{"e_fr_energy": -9.0}]}}]}


def test_a_static_frame_follows_the_order_vasp_wrote():
    from autoplex_soap_turbo.vasp.statics import static_frame

    atoms = ge_te()
    sorted_like_vasp = atoms[[1, 0]]
    frame = static_frame(static_task(sorted_like_vasp), atoms)
    assert frame.get_chemical_symbols() == ["Ge", "Te"]
    assert frame.arrays["REF_forces"][0, 0] == 1.0


def test_no_pair_ts_labels_the_same_surface_as_no_ts():
    from autoplex_soap_turbo.vasp.statics import settings_digest

    atoms = ge_te()
    assert settings_digest(static_task(atoms, ivdw=True)) == settings_digest(static_task(atoms))


def test_the_harvest_reads_the_volumes_from_the_outcar(tmp_path):
    from autoplex_soap_turbo.vasp.statics import collect_vasp_statics

    atoms = ge_te()
    (tmp_path / "OUTCAR").write_text(TS_TABLE)
    task = static_task(atoms[[1, 0]], directory=f"roihu:{tmp_path}", ivdw=True)
    result = collect_vasp_statics.original([task], frames_to_payload([atoms]), hirshfeld=True)
    frame = result["frames"][0]
    assert result["n_without_hirshfeld"] == 0
    assert frame["symbols"] == ["Ge", "Te"]
    np.testing.assert_allclose(frame["arrays"]["REF_hirshfeld_v"], [0.847, 0.933])


# ---------------------------------------------------------------- sampler --


def test_a_sampled_frame_loses_the_models_volumes():
    from autoplex_soap_turbo.turbogap.md import strip_model_outputs

    frame = ge_te()
    frame.arrays["hirshfeld_v"] = np.array([0.8, 0.9])
    strip_model_outputs(frame, method="turbogap_md", non_periodic=False)
    assert "hirshfeld_v" not in frame.arrays


# --------------------------------------------------------------- relabel --


def gst_cell(seed: int, config_type: str) -> Atoms:
    rng = np.random.default_rng(seed)
    atoms = bulk("NaCl", "rocksalt", a=6.0).repeat(2)
    symbols = ["Te" if s == "Cl" else ("Ge" if i % 4 else "Sb")
               for i, s in enumerate(atoms.get_chemical_symbols())]
    atoms.set_chemical_symbols(symbols)
    atoms = atoms[np.argsort([("Ge", "Sb", "Te").index(s) for s in symbols], kind="stable")]
    atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
    atoms.info.update(config_type=config_type, REF_energy=-3.5 * len(atoms) + 0.01 * seed,
                      REF_virial=np.zeros(9))
    atoms.arrays["REF_forces"] = rng.normal(scale=0.1, size=(len(atoms), 3))
    return atoms


def relabelled(seed_frames, index, energy_shift=0.0):
    original = seed_frames[index]
    order = np.arange(len(original))[::-1]
    frame = original[order]
    frame.info = {"seed_index": index,
                  "REF_energy": original.info["REF_energy"] + energy_shift * len(original)}
    frame.arrays["REF_forces"] = original.arrays["REF_forces"][order]
    frame.arrays["REF_hirshfeld_v"] = np.linspace(0.7, 0.9, len(original))[order]
    return frame


def gst_settings(tmp_path, seed_frames="{tern: 2, relax: 1}"):
    from autoplex_soap_turbo.flows.iterative_energy import EnergyTrainingConfig

    for name in ("training.yaml", "gap_hypers.yaml"):
        shutil.copy(GST / name, tmp_path / name)
    (tmp_path / "data").mkdir()
    shutil.copy(GST / "data" / "GST_core_pot.xml", tmp_path / "data")
    frames = [gst_cell(i, "tern" if i % 2 else "relax") for i in range(8)]
    write(tmp_path / "data" / "seed.xyz", frames, format="extxyz")
    text = (tmp_path / "training.yaml").read_text()
    start = text.index("  seed_frames:")
    end = text.index("  zeta:", start)
    text = text[:start] + f"  seed_frames: {seed_frames}\n" + text[end:]
    text = text.replace("start_config_types: [meltquench2, meltquench3, meltquench4, "
                        "meltquench5,\n                       meltquench6, meltquench7, "
                        "meltquench8, meltquench9, relax, anneal]",
                        "start_config_types: [relax]")
    (tmp_path / "training.yaml").write_text(text)
    return EnergyTrainingConfig.from_file(tmp_path / "training.yaml"), frames


def test_relabelled_volumes_land_on_their_seed_atoms(tmp_path):
    from autoplex_soap_turbo.flows.iterative_energy import attach_seed_hirshfeld

    settings, frames = gst_settings(tmp_path)
    check = attach_seed_hirshfeld(frames, [relabelled(frames, 3)], settings)
    assert check["n_attached"] == 1
    np.testing.assert_allclose(frames[3].arrays["REF_hirshfeld_v"],
                               np.linspace(0.7, 0.9, len(frames[3])))
    assert check["overall"]["rmse_dF_eV_A"] == pytest.approx(0.0)


def test_a_relabel_on_another_surface_stops_the_run(tmp_path):
    from autoplex_soap_turbo.flows.iterative_energy import attach_seed_hirshfeld

    settings, frames = gst_settings(tmp_path)
    with pytest.raises(RuntimeError, match="disagree with the seed"):
        attach_seed_hirshfeld(frames, [relabelled(frames, 3, energy_shift=0.01)], settings)


def test_seed_frames_for_a_type_the_seed_lacks_are_refused(tmp_path):
    from autoplex_soap_turbo.config import ConfigError
    from autoplex_soap_turbo.flows.iterative_energy import needs_hirshfeld_relabel

    settings, frames = gst_settings(tmp_path, seed_frames="{tern: 2, liquid: 1}")
    with pytest.raises(ConfigError, match="liquid"):
        needs_hirshfeld_relabel(frames, settings)


# ------------------------------------------------------------------- flow --


def _jobs(flow):
    for node in flow.jobs:
        yield from _jobs(node) if hasattr(node, "jobs") else [node]


def test_every_gst_stage_serialises_and_lands_on_its_worker(tmp_path):
    from autoplex_soap_turbo.flows.iterative_energy import iterative_energy_training

    settings, _ = gst_settings(tmp_path)
    workers = {}
    for job in _jobs(iterative_energy_training(settings)):
        assert jsanitize(job.function_args, strict=True) is not None
        assert jsanitize(job.function_kwargs, strict=True) is not None
        workers[job.name.split(": ")[-1]] = (job.config.manager_config.get("worker"),
                                            job.config.manager_config.get("exec_config"))
    assert workers["load seed"][0] == "alto_worker"
    assert workers["pick hirshfeld seed"][0] == "alto_worker"
    assert workers["vasp seed"][0] == "roihu_cpu_vasp"
    assert workers["fit 0"] == ("triton_gapfit", "triton_gapfit_soapturbo_config")
    assert workers["sample 0"] == ("roihu_cpu_turbogap", "roihu_turbogap_master_config")
    assert workers["export"][0] == "roihu_cpu_turbogap"


def test_the_seed_is_passed_by_reference_not_by_value(tmp_path):
    from autoplex_soap_turbo.flows.iterative_energy import iterative_energy_training

    settings, _ = gst_settings(tmp_path)
    prepare = next(j for j in _jobs(iterative_energy_training(settings))
                   if j.name.endswith("prepare dataset"))
    assert type(prepare.function_args[0]).__name__ == "OutputReference"


def test_the_stubbed_gst_loop_fits_volumes_from_the_first_iteration(tmp_path):
    from autoplex_soap_turbo.flows.iterative_energy import iterative_energy_training
    from autoplex_soap_turbo.stubs import memory_job_store, stubbed_energy_stages

    settings, _ = gst_settings(tmp_path)
    store = memory_job_store()
    with stubbed_energy_stages():
        flow = iterative_energy_training(settings)
        run_locally(flow, store=store, create_folders=True, root_dir=tmp_path,
                    ensure_success=True)
    rows = flow.output.resolve(store)["iterations"]
    assert [r["iteration"] for r in rows] == [0, 1, 2, 3]
    # Three relabelled seed frames, one of eight held out; then every new frame.
    assert rows[0]["n_hirshfeld_frames"] in (2, 3)
    assert all(b["n_hirshfeld_frames"] - a["n_hirshfeld_frames"] == b["n_train"] - a["n_train"]
               for a, b in zip(rows, rows[1:], strict=False))
