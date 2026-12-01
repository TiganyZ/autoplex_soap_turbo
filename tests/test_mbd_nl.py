"""MBD-NL ratio models: FHI-aims labels, the local-property fit, the potential, the flow."""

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

from autoplex_soap_turbo.aims import mbd_nl
from autoplex_soap_turbo.payload import files_to_payload, frames_to_payload

REPO = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("data") / "mbd_nl_ge2_aims.xml"


def ge2() -> Atoms:
    """The two-atom Ge cell of the fixture, frame 2 of GST_GAP18_recomputed.xyz."""
    cell = [[3.18303726, 1.29803403, 1.49540638], [1.55134054, -1.02877384, 3.94855328],
            [2.41493504, -2.98675038, 0.76139162]]
    return Atoms("Ge2", positions=[[6.28939, -2.38093, 5.43694], [0.93046, -0.26923, 0.78629]],
                 cell=cell, pbc=True)


# ------------------------------------------------------------------ labels --


def test_ratios_match_the_seed_dataset():
    values = mbd_nl.read_vv(FIXTURE)
    a, c = values.ratios(mbd_nl.GST_TIGHT_FREE_VV)
    # collect_vv_dataset.py's values for this frame
    assert a == pytest.approx([0.58199553] * 2, abs=1e-8)
    assert c == pytest.approx([0.47636726] * 2, abs=1e-8)


def test_without_a_reference_the_runs_own_free_atoms_are_used():
    values = mbd_nl.read_vv(FIXTURE)
    a, _ = values.ratios()
    assert a == pytest.approx(values.alpha / 31.389054227365129)


def test_a_labelled_frame_carries_reference_keys_and_no_prediction():
    frame = ge2()
    frame.set_array(mbd_nl.ALPHA_RATIO_LABEL, np.array([0.1, 0.1]))  # a model's prediction
    labelled = mbd_nl.label_frame(frame, mbd_nl.read_vv(FIXTURE), mbd_nl.GST_TIGHT_FREE_VV)
    assert mbd_nl.has_ratios(labelled)
    assert mbd_nl.ALPHA_RATIO_LABEL not in labelled.arrays
    assert labelled.info[mbd_nl.MBD_NL_ENERGY_KEY] == pytest.approx(-0.0208289064 * 27.211386, 1e-6)


def test_bare_labels_are_adopted_as_reference():
    frame = ge2()
    frame.set_array(mbd_nl.ALPHA_RATIO_LABEL, np.array([0.5, 0.6]))
    frame.set_array(mbd_nl.C6_RATIO_LABEL, np.array([0.4, 0.5]))
    assert mbd_nl.adopt_bare_labels(frame)
    assert set(mbd_nl.KEYS) <= set(frame.arrays) and mbd_nl.ALPHA_RATIO_LABEL not in frame.arrays


def test_k_grid_follows_kspacing_and_gamma_for_large_cells():
    small = bulk("GeTe", "rocksalt", a=6.0, cubic=True)
    assert mbd_nl.k_grid(small, 0.25) == [5, 5, 5]
    assert mbd_nl.k_grid(small.repeat((3, 3, 3)), 0.25, gamma_only_min_atoms=100) == [1, 1, 1]


def test_k_grid_puts_one_k_point_across_vacuum():
    from ase.build import graphene

    sheet = graphene(a=2.46, vacuum=7.5).repeat((4, 4, 1))
    assert mbd_nl.k_grid(sheet, 0.25) == [3, 3, 1]
    stacked = sheet.copy()
    stacked.cell[2, 2] = 6.0
    stacked.center()
    assert mbd_nl.k_grid(stacked, 0.25) == [3, 3, 5]
    molecule = Atoms("P4", positions=[(0, 0, 0), (2.2, 0, 0), (1.1, 1.9, 0), (1.1, 0.64, 1.8)], cell=[20] * 3,
                     pbc=True)
    assert mbd_nl.k_grid(molecule, 0.25) == [1, 1, 1]


def test_control_in_settings_ask_for_the_vv_values():
    from autoplex_soap_turbo.aims.jobs import AimsDipoleSettings

    params = AimsDipoleSettings(calculation="mbd_nl", user_params={"species_dir": "light"},
                                molecular=False).merged_params()
    assert "many_body_dispersion_nl" in params and params["xml_file"] == "aims.xml"
    assert "electric_field_response" not in params
    with pytest.raises(ValueError, match="xml_file"):
        mbd_nl.merged_params({"xml_file": "other.xml"})


def test_the_harvest_reads_each_runs_xml_and_skips_unconverged(tmp_path):
    from autoplex_soap_turbo.aims.jobs import collect_aims_mbd_nl

    run = tmp_path / "run0"
    run.mkdir()
    shutil.copy(FIXTURE, run / "aims.xml")
    outputs = [{"dir_name": f"roihu:{run}", "converged": True},
               {"dir_name": str(tmp_path / "run1"), "converged": False, "attempts": 2}]
    result = collect_aims_mbd_nl.__wrapped__(outputs, frames_to_payload([ge2(), ge2()]),
                                          free_reference=mbd_nl.GST_TIGHT_FREE_VV)
    assert result["n_harvested"] == 1 and result["n_unconverged"] == 1
    from autoplex_soap_turbo.payload import frames_from_payload

    frame = frames_from_payload(result["frames"])[0]
    assert frame.arrays[mbd_nl.ALPHA_RATIO_KEY] == pytest.approx([0.58199553] * 2, abs=1e-8)


# --------------------------------------------------------------------- fit --


def energy_xml(path: Path) -> Path:
    descriptor = ("soap_turbo l_max=3 alpha_max={4 4} rcut_hard=5.5 basis=poly3operator "
                  "n_species=2 species_Z={32 52} central_index=%d zeta=6 delta=0.1 f0=0.0 "
                  "covariance_type=dot_product sparse_method=cur_points "
                  "config_type_n_sparse={liquid:450:relax:150}")
    coords = "".join(f'<gpCoordinates sparseX_filename="e.{i}"><descriptor>{descriptor % i}'
                     f"</descriptor></gpCoordinates>" for i in (1, 2))
    two_body = "<gpCoordinates><descriptor>distance_2b Z1=32 Z2=52</descriptor></gpCoordinates>"
    path.write_text(f"<GAP><GAP_params><gpSparse>{two_body}{coords}</gpSparse></GAP_params></GAP>")
    return path


def test_descriptors_come_from_the_energy_xml(tmp_path):
    from autoplex_soap_turbo.fitting.local_property_gap import (
        LocalPropertyFitConfig,
        descriptors_from_gap_xml,
    )

    found = descriptors_from_gap_xml(energy_xml(tmp_path / "e.xml"),
                                     LocalPropertyFitConfig(zeta=4, delta=0.04, n_sparse=1500))
    assert len(found) == 2
    for text in found:
        assert "zeta=4 " in text and "delta=0.04 " in text and text.endswith("n_sparse=1500")
        assert "config_type_n_sparse" not in text and "basis=poly3operator" in text
        assert "zeta=6" not in text
        assert "alpha_max={{4 4}}" in text and "species_Z={{32 52}}" in text


def test_the_fit_arguments_use_the_given_descriptors(tmp_path):
    from autoplex_soap_turbo.fitting.local_property_gap import (
        LocalPropertyFitConfig,
        build_local_property_gap_parameters,
    )

    options = LocalPropertyFitConfig(property_key=mbd_nl.C6_RATIO_KEY)
    args = build_local_property_gap_parameters(
        None, ["Ge", "Te"], "train.extxyz", "c6.xml", {"Ge": 0.45, "Te": 0.7}, options,
        descriptors=["soap_turbo central_index=1", "soap_turbo central_index=2"])
    assert "gap={soap_turbo central_index=1 :soap_turbo central_index=2}" in args
    assert f"local_property_parameter_name={mbd_nl.C6_RATIO_KEY}" in args


# --------------------------------------------------------------- potential --


def test_both_ratios_go_into_each_soap_turbo_block(tmp_path):
    from test_hirshfeld import converted_energy_gap, gp_xml

    from autoplex_soap_turbo.turbogap.potential import attach_local_properties

    (tmp_path / "fit").mkdir()
    energy = gp_xml(tmp_path / "fit" / "e.xml", ["e.1", "e.2"], [[1.0], [2.0]], 6, 0.1)
    alpha = gp_xml(tmp_path / "fit" / "a.xml", ["a.1", "a.2"], [[0.5], [0.6]], 4, 0.04,
                   command="local_property0={Ge:0.58:Te:0.8}")
    c6 = gp_xml(tmp_path / "fit" / "c.xml", ["c.1", "c.2"], [[0.3], [0.4]], 4, 0.05,
                command="local_property0={Ge:0.45:Te:0.7}")
    potential = converted_energy_gap(tmp_path / "gap_files" / "energy")

    counts = attach_local_properties(potential, energy, {mbd_nl.ALPHA_RATIO_LABEL: alpha,
                                                         mbd_nl.C6_RATIO_LABEL: c6})
    assert counts == {mbd_nl.ALPHA_RATIO_LABEL: 2, mbd_nl.C6_RATIO_LABEL: 2}
    te = next(b for b in potential.read_text().split("gap_beg") if "central_species = 2" in b)
    assert "n_local_properties = 2" in te
    assert 'local_property_labels = "mbd_nl_alpha_ratio" "mbd_nl_c6_ratio"' in te
    assert 'local_property_qs = "gap_files/energy/a.2" "gap_files/energy/c.2"' in te
    assert "local_property_v0s = 0.8 0.7" in te and "local_property_deltas = 0.04 0.05" in te
    assert te.count("has_local_properties") == 1


# ------------------------------------------------------------------- flow --


def settings_for(tmp_path, iterations=2, new=True):
    from autoplex_soap_turbo.flows.mbd_nl import MbdNlTrainingConfig

    rng = np.random.default_rng(0)
    seed = []
    for i in range(12):
        frame = bulk("GeTe", "rocksalt", a=6.0, cubic=True)
        frame.positions += rng.normal(scale=0.05, size=frame.positions.shape)
        frame.arrays[mbd_nl.ALPHA_RATIO_LABEL] = np.full(len(frame), 0.6 + 0.01 * i)
        frame.arrays[mbd_nl.C6_RATIO_LABEL] = np.full(len(frame), 0.5)
        frame.info["config_type"] = "relax"
        seed.append(frame)
    write(tmp_path / "seed.xyz", seed, format="extxyz")
    write(tmp_path / "new.xyz", [bulk("GeTe", "rocksalt", a=5.9, cubic=True)] * 3,
          format="extxyz")
    energy_xml(tmp_path / "e.xml")
    (tmp_path / "training.yaml").write_text(f"""
name: test_mbd_nl
species_list: [Ge, Te]
iterations: {iterations}
dataset: {{initial: seed.xyz, {'new_structures: new.xyz,' if new else ''} test_fraction: 0.25,
           load_worker: runner_worker}}
aims: {{worker: aims_worker, free_reference: gst_tight,
        resource_tiers: [{{max_atoms: null, resources: {{account: a, partition: p}}}}]}}
fit: {{worker: fit_worker, energy_potential: e.xml}}
sampling: {{worker: md_worker, method: rattle, n_candidates: 6}}
selection: {{n_select: 2}}
""")
    return MbdNlTrainingConfig.from_file(tmp_path / "training.yaml")


def test_settings_refuse_an_unknown_free_reference(tmp_path):
    from autoplex_soap_turbo.config import ConfigError

    path = settings_for(tmp_path).root / "training.yaml"
    path.write_text(path.read_text().replace("gst_tight", "nonsense"))
    from autoplex_soap_turbo.flows.mbd_nl import MbdNlTrainingConfig

    with pytest.raises(ConfigError, match="free_reference"):
        MbdNlTrainingConfig.from_file(path)


def test_every_stage_serialises_and_lands_on_its_worker(tmp_path):
    from autoplex_soap_turbo.flows.mbd_nl import mbd_nl_training

    flow = mbd_nl_training(settings_for(tmp_path))
    workers = {}
    for job in flow.jobs:
        jsanitize(job.function_args, strict=True, allow_bson=True)
        jsanitize(job.function_kwargs, strict=True, allow_bson=True)
        workers[job.name] = (job.config.manager_config or {}).get("worker")
    assert workers["test_mbd_nl: load seed"] == "runner_worker"
    assert workers["test_mbd_nl: aims new"] == "aims_worker"
    assert workers["test_mbd_nl: fit 0"] == "fit_worker"
    assert workers["test_mbd_nl: score 1"] == "md_worker"
    assert workers["test_mbd_nl: sample 0"] == "md_worker"
    assert workers["test_mbd_nl: export"] == "md_worker"


def test_the_sampler_strips_every_ratio(tmp_path, monkeypatch):
    from autoplex_soap_turbo.flows.mbd_nl import prepare_mbd_nl_dataset, sample_mbd_nl
    from autoplex_soap_turbo.payload import frames_from_payload

    settings = settings_for(tmp_path, new=False)
    config = settings.as_dict()
    from ase.io import read

    dataset = prepare_mbd_nl_dataset.__wrapped__(frames_to_payload(read(tmp_path / "seed.xyz", ":")),
                                              config)
    (tmp_path / "m").mkdir()
    for name in ("e.xml", "a.xml", "c.xml"):
        (tmp_path / "m" / name).write_text("<GAP/>")
    files = lambda name: files_to_payload([tmp_path / "m" / name], root=tmp_path / "m")  # noqa: E731
    fit = {"potential": {mbd_nl.ALPHA_RATIO_LABEL: files("a.xml"),
                         mbd_nl.C6_RATIO_LABEL: files("c.xml")}}
    monkeypatch.chdir(tmp_path)
    result = sample_mbd_nl.__wrapped__(dataset, {"potential": files("e.xml")}, fit, config, 0)
    frames = frames_from_payload(result["frames"])
    assert frames and result["method"] == "rattle"
    for frame in frames:
        assert not set(mbd_nl.KEYS) & set(frame.arrays)
        assert not set(mbd_nl.LABELS) & set(frame.arrays)
        assert "origin" not in frame.info


def test_the_stubbed_flow_runs_and_splits_seed_and_new_alike(tmp_path):
    from autoplex_soap_turbo.flows.mbd_nl import mbd_nl_training
    from autoplex_soap_turbo.stubs import memory_job_store, stubbed_mbd_nl_stages

    settings = settings_for(tmp_path)
    with stubbed_mbd_nl_stages():
        flow = mbd_nl_training(settings)
        responses = run_locally(flow, store=memory_job_store(), ensure_success=True,
                                create_folders=True, root_dir=tmp_path / "run")
    summary = responses[flow.output.uuid][1].output
    assert [row["iteration"] for row in summary["iterations"]] == [0, 1]
    prepare = next(j for j in flow.jobs if j.name.endswith("prepare dataset"))
    by_origin = responses[prepare.uuid][1].output["by_origin"]
    assert by_origin["seed"] == {"train": 9, "test": 3}
    assert by_origin["new"]["test"] >= 1
    merge = next(j for j in flow.jobs if j.name.endswith("merge 0"))
    assert responses[merge.uuid][1].output["n_added"] == 2


def test_the_gst_workflow_builds(tmp_path):
    from autoplex_soap_turbo.flows.mbd_nl import MbdNlTrainingConfig, mbd_nl_training

    workflow = REPO / "workflows" / "gst_mbd_nl"
    if not (workflow / "data" / "seed.xyz").is_file():
        pytest.skip("data/seed.xyz not built here")
    flow = mbd_nl_training(MbdNlTrainingConfig.from_file(workflow / "training.yaml"))
    names = [job.name for job in flow.jobs]
    assert "gst_mbd_nl: aims new" in names and "gst_mbd_nl: fit 1" in names


# ------------------------------------------------- seedless runs, compress files --


def test_a_compress_file_travels_with_the_potential(tmp_path):
    from autoplex_soap_turbo.fitting.dipole_gap import gap_potential_files

    xml = tmp_path / "e.xml"
    xml.write_text("<GAP><descriptor>soap_turbo compress_file=compress.dat n_species=1"
                   "</descriptor></GAP>")
    (tmp_path / "e.xml.sparseX.1").write_text("")
    with pytest.raises(FileNotFoundError, match="compress.dat"):
        gap_potential_files(xml)
    (tmp_path / "compress.dat").write_text("1\n")
    assert [p.name for p in gap_potential_files(xml)] == ["e.xml", "e.xml.sparseX.1",
                                                          "compress.dat"]


def test_the_ratio_fits_run_beside_the_compress_file(tmp_path, monkeypatch):
    from ase.io import read

    from autoplex_soap_turbo.fitting import local_property_gap
    from autoplex_soap_turbo.flows.mbd_nl import (
        fit_mbd_nl,
        load_energy_potential,
        prepare_mbd_nl_dataset,
    )
    from autoplex_soap_turbo.payload import payload_to_files

    settings = settings_for(tmp_path, new=False)
    config = settings.as_dict()
    xml = tmp_path / "e.xml"
    xml.write_text(xml.read_text().replace("covariance_type",
                                           "compress_file=compress.dat covariance_type"))
    (tmp_path / "compress.dat").write_text("1\n")
    for i in (1, 2):
        (tmp_path / f"e.xml.sparseX.{i}").write_text("")
    seen = []

    def fake_fit(frames, species, hyperparameters, output_dir, config=None,
                 gap_file_name="x.xml", descriptors=None, **kwargs):
        seen.append((Path(output_dir) / "compress.dat").is_file())
        assert all("compress_file=compress.dat" in d for d in descriptors)
        gap = Path(output_dir) / gap_file_name
        gap.write_text("<GAP><descriptor>soap_turbo compress_file=compress.dat</descriptor></GAP>")
        return {"gap_file": str(gap), "n_atoms": 1}

    monkeypatch.setattr(local_property_gap, "fit_local_property_gap", fake_fit)
    energy = load_energy_potential.__wrapped__(str(xml))
    dataset = prepare_mbd_nl_dataset.__wrapped__(
        frames_to_payload(read(tmp_path / "seed.xyz", ":")), config)
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path / "run")
    result = fit_mbd_nl.__wrapped__(dataset, energy, config, 0)
    assert seen == [True, True]
    for label in mbd_nl.LABELS:
        written = payload_to_files(result["potential"][label], tmp_path / "out" / label)
        assert "compress.dat" in [p.name for p in written]


def seedless(tmp_path) -> Path:
    settings_for(tmp_path)
    path = tmp_path / "training.yaml"
    path.write_text(path.read_text().replace("initial: seed.xyz", "initial: null"))
    return path


def test_a_run_without_a_seed_starts_from_the_labelled_new_structures(tmp_path):
    from autoplex_soap_turbo.flows.mbd_nl import MbdNlTrainingConfig, mbd_nl_training
    from autoplex_soap_turbo.stubs import memory_job_store, stubbed_mbd_nl_stages

    settings = MbdNlTrainingConfig.from_file(seedless(tmp_path))
    with stubbed_mbd_nl_stages():
        flow = mbd_nl_training(settings)
        responses = run_locally(flow, store=memory_job_store(), ensure_success=True,
                                create_folders=True, root_dir=tmp_path / "run")
    names = [job.name for job in flow.jobs]
    assert "test_mbd_nl: load seed" not in names
    prepare = next(j for j in flow.jobs if j.name.endswith("prepare dataset"))
    assert responses[prepare.uuid][1].output["by_origin"] == {"new": {"train": 2, "test": 1}}
    summary = responses[flow.output.uuid][1].output
    assert [row["iteration"] for row in summary["iterations"]] == [0, 1]


def test_settings_need_a_seed_or_new_structures(tmp_path):
    from autoplex_soap_turbo.config import ConfigError
    from autoplex_soap_turbo.flows.mbd_nl import MbdNlTrainingConfig

    path = seedless(tmp_path)
    path.write_text(path.read_text().replace("new_structures: new.xyz,", ""))
    with pytest.raises(ConfigError, match="initial .*new_structures"):
        MbdNlTrainingConfig.from_file(path)


def test_the_tight_reference_covers_carbon_and_phosphorus():
    from autoplex_soap_turbo.flows.mbd_nl import FREE_REFERENCES

    assert {"C", "P", "Ge", "Sb", "Te"} <= set(FREE_REFERENCES["tight"])


@pytest.mark.parametrize("name", ["carbon_mbd_nl", "phosphorus_mbd_nl"])
def test_the_elemental_workflows_build(name):
    from autoplex_soap_turbo.flows.mbd_nl import MbdNlTrainingConfig, mbd_nl_training

    workflow = REPO / "workflows" / name
    if not (workflow / "data" / "new_structures.xyz").is_file() \
            or not (workflow / "data" / "gap_files").is_dir():
        pytest.skip("data/ not built here")
    settings = MbdNlTrainingConfig.from_file(workflow / "training.yaml")
    names = [job.name for job in mbd_nl_training(settings).jobs]
    assert f"{name}: aims new" in names and f"{name}: fit 1" in names
    assert (f"{name}: load seed" in names) == (settings.dataset.initial is not None)
