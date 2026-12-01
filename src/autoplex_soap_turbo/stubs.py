"""Cheap stand-ins for the stages that need a cluster.

An iterative training flow cannot normally be run on a laptop: the fit wants
``gap_fit``, the sampler wants turboGAP, and the reference stage wants VASP or
FHI-aims. That leaves the parts most likely to be wrong -- the shape of the
flow, the payload routing, the worker assignments, and a convergence gate that
replaces itself several levels deep -- checkable only by submitting a run and
waiting.

So this module replaces exactly those stages with ``@job`` functions that return
the same *shapes* the real ones return, and nothing else. What is left running
is real: the dataset preparation, the merge, the gate, the summary, and every
serialisation boundary between them.

    from autoplex_soap_turbo.stubs import stubbed_cluster_stages

    with stubbed_cluster_stages():
        flow = iterative_dipole_training(settings)
        run_locally(flow, store=memory_job_store())

**Build the flow inside the context**, not before it. ``iterative_dipole``
resolves these names at build time, so a flow constructed outside the block
holds the real jobs regardless of what is patched when it runs.

This is what ``examples/minimal/run.py --stub`` uses, and it is the same
technique ``tests/test_gated_loop.py`` established.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import numpy as np
from ase import Atoms
from jobflow import job

from autoplex_soap_turbo.payload import frames_to_payload

#: The RMSE the stubbed evaluation reports, one entry per iteration. A gated run
#: stops at the first value at or below ``validation.tolerance``, so this is how
#: a demonstration decides when to converge. It falls back to the last entry if
#: the loop runs longer than the list.
SCORES: list[float] = [0.9, 0.5, 0.2, 0.05, 0.02, 0.01]


def _frame(seed: int) -> Atoms:
    """One water monomer with a plausible dipole, jittered by ``seed``."""
    rng = np.random.default_rng(seed)
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]]
    ) + rng.normal(scale=0.02, size=(3, 3))
    frame = Atoms("OH2", positions=positions, cell=np.eye(3) * 20.0, pbc=False)
    frame.info["mu"] = np.array([0.35, 0.05, 0.0])
    return frame


def _score(iteration: int) -> float:
    return SCORES[min(iteration, len(SCORES) - 1)] if SCORES else 0.0


@job(data="potential")
def stub_fit_dipole(dataset, config, iteration):
    return {
        "iteration": iteration,
        "n_train": 10 + iteration,
        "n_test": 2,
        "train_error": {"rmse_component": 0.01, "mae_component": 0.008,
                        "r2_component": 0.99, "n_frames": 10 + iteration},
        "test_error": {"rmse_component": _score(iteration), "mae_component": 0.04,
                       "r2_component": 0.9, "n_frames": 2},
        "potential": {"files": [], "main": "stub.xml"},
    }


@job(data="potential")
def stub_fit_energy(dataset, config, iteration):
    return {
        "iteration": iteration,
        "n_train": 10 + iteration,
        "fitted": True,
        "train_error": {"rmse_energy_per_atom": 5.0, "n_frames": 10 + iteration},
        "test_error": {"rmse_energy_per_atom": 9.0, "n_frames": 2},
        "potential": {"files": [], "main": "stub_energy.xml"},
    }


@job
def stub_evaluate(fit_result, test_set, config, iteration):
    return {
        "iteration": iteration,
        "n_frames": 4,
        "errors": {"rmse_component": _score(iteration), "r2_component": 0.9},
    }


@job(data="frames")
def stub_sample(dataset, fit_result, config, iteration, energy_fit_result=None):
    return {
        "iteration": iteration,
        "method": "stub",
        "requested_method": "stub",
        "n_candidates": 4,
        "frames": frames_to_payload([_frame(100 + iteration + i) for i in range(4)]),
    }


@job(data="frames")
def stub_select(candidates, dataset, config, iteration):
    return {
        "iteration": iteration,
        "n_selected": 1,
        "frames": frames_to_payload([_frame(200 + iteration)]),
    }


@job(data="frames")
def stub_reference(selected, iteration: int = 0):
    """Stands in for the whole VASP or FHI-aims stage, batch job included.

    Labels what it was given, as the real stage does: a seed batch of bare
    structures comes back the same size, so the split after it has frames.
    """
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415

    frames = [frame.copy() for frame in as_atoms(selected)] or [_frame(300 + iteration)]
    for frame in frames:
        frame.info["mu"] = np.array([0.35, 0.05, 0.0])
    return {
        "n_harvested": len(frames),
        "n_failed": 0,
        "failures": [],
        "frames": frames_to_payload(frames),
    }


@job(data="potentials")
def stub_fit_committee(dataset, config, iteration):
    return {"iteration": iteration, "n_members": 4, "failures": [],
            "potentials": [{"files": [], "main": f"m{i}.xml"} for i in range(4)]}


@job(data="frames")
def stub_score_candidates(candidates, committee, config, iteration):
    """Attach a spread that varies across frames, so selection has something to
    rank. Descending, so the ordering is checkable rather than arbitrary."""
    frames = []
    for index in range(4):
        frame = _frame(400 + iteration * 10 + index)
        frame.info["committee_spread"] = 0.05 / (index + 1)
        frames.append(frame)
    return {"iteration": iteration, "n_scored": len(frames), "n_members": 4,
            "spread_mean": 0.026, "spread_max": 0.05,
            "frames": frames_to_payload(frames)}


#: Which name in ``flows.iterative_dipole`` each stub replaces.
_REPLACEMENTS = {
    "fit_dipole_model": stub_fit_dipole,
    "fit_energy_model": stub_fit_energy,
    "evaluate_on_test_set": stub_evaluate,
    "sample_candidates": stub_sample,
    "select_structures": stub_select,
    "fit_committee": stub_fit_committee,
    "score_candidates": stub_score_candidates,
}


@contextlib.contextmanager
def stubbed_cluster_stages(scores: list[float] | None = None) -> Iterator[None]:
    """Replace the cluster-bound stages for the duration of the block.

    ``scores`` sets the RMSE sequence a gated run sees, so a demonstration can
    choose how many iterations it takes to converge.
    """
    from autoplex_soap_turbo.flows import iterative_dipole as module

    previous = {name: getattr(module, name) for name in _REPLACEMENTS}
    previous_stage = module._reference_stage
    previous_scores = list(SCORES)
    if scores is not None:
        SCORES[:] = scores

    for name, replacement in _REPLACEMENTS.items():
        setattr(module, name, replacement)
    # `_reference_stage` picks VASP or FHI-aims off the settings and returns
    # (jobs, output); the stub is one job, so it is wrapped to match.
    module._reference_stage = lambda selected, settings, iteration: stub_reference(
        selected, iteration
    )
    try:
        yield
    finally:
        for name, original in previous.items():
            setattr(module, name, original)
        module._reference_stage = previous_stage
        SCORES[:] = previous_scores


@job(data="potential")
def stub_fit_potential(dataset, config, iteration):
    n_train = len(dataset["frames"]["train"])
    return {
        "iteration": iteration,
        "n_train": n_train,
        "n_test": len(dataset["frames"]["test"]),
        "train_error": {"rmse_energy_per_atom": 2.0, "rmse_forces": 0.08},
        "test_error": {"rmse_energy_per_atom": 20.0 / (1 + iteration), "rmse_forces": 0.2},
        "potential": {"files": [], "main": "stub_potential.xml"},
        "hirshfeld": _stub_hirshfeld_fit(dataset, config),
    }


def _stub_hirshfeld_fit(dataset, config):
    """What fit_hirshfeld reports, when the run has a Hirshfeld model and labels for it."""
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415
    from autoplex_soap_turbo.flows.iterative_energy import HIRSHFELD_KEY  # noqa: PLC0415

    if not (config.get("hirshfeld") or {}).get("enabled"):
        return None
    labelled = [f for f in as_atoms(dataset["frames"]["train"]) if HIRSHFELD_KEY in f.arrays]
    if not labelled:
        raise ValueError("a Hirshfeld fit with no frame carrying volumes")
    return {"n_frames": len(labelled), "n_atoms": sum(len(f) for f in labelled),
            "potential": {"files": [], "main": "stub_hirshfeld.xml"}}


@job(data="potential")
def stub_export_potential(fit_result, dataset, config, iteration):
    return {"iteration": iteration, "score": None, "pot_file": "gap_files/turbogap.gap",
            "potential": {"files": [], "main": "stub_potential.gap"}}


@job(data="frames")
def stub_sample_periodic(dataset, fit_result, config, iteration):
    """Rattled copies of the training cells, as a sampler would return them."""
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415
    from autoplex_soap_turbo.flows.iterative_energy import (  # noqa: PLC0415
        strip_reference_labels,
    )
    from autoplex_soap_turbo.turbogap.md import strip_model_outputs  # noqa: PLC0415

    rng = np.random.default_rng(500 + iteration)
    frames = []
    for frame in as_atoms(dataset["frames"]["train"])[:6]:
        frame = frame.copy()
        frame.positions += rng.normal(scale=0.08, size=frame.positions.shape)
        strip_model_outputs(frame, method="stub", non_periodic=False)
        strip_reference_labels(frame)
        frame.info["iteration"] = iteration
        frames.append(frame)
    return {"iteration": iteration, "method": "stub", "requested_method": "stub",
            "n_candidates": len(frames), "frames": frames_to_payload(frames)}


@job(data="frames")
def stub_vasp_statics(structures, iteration: int = 0, hirshfeld: bool = False):
    """Labels each cell with a made-up energy, zero forces and zero virial.

    A relabelled seed frame keeps its seed energy, as calibrated settings would.
    """
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415

    frames = []
    for index, frame in enumerate(as_atoms(structures)):
        frame = frame.copy()
        frame.info["REF_energy"] = frame.info.get("stub_seed_energy", -7.0 * len(frame) + 0.01 * index)
        frame.info["REF_virial"] = np.zeros(9)
        frame.set_array("REF_forces", frame.arrays.get("stub_seed_forces", np.zeros((len(frame), 3))))
        if hirshfeld:
            frame.set_array("REF_hirshfeld_v", np.full(len(frame), 0.8))
        frames.append(frame)
    return {"n_structures": len(frames), "n_harvested": len(frames), "n_failed": 0,
            "failures": [], "frames": frames_to_payload(frames)}


_ENERGY_REPLACEMENTS = {
    "fit_potential": stub_fit_potential,
    "sample_periodic": stub_sample_periodic,
    "export_potential": stub_export_potential,
}


@contextlib.contextmanager
def stubbed_energy_stages() -> Iterator[None]:
    """The same as :func:`stubbed_cluster_stages`, for ``flows.iterative_energy``.

    Selection and merging stay real.
    """
    from autoplex_soap_turbo.flows import iterative_energy as module

    previous = {name: getattr(module, name) for name in _ENERGY_REPLACEMENTS}
    previous_stage = module._reference_stage
    previous_relabel = module.hirshfeld_seed_frames
    for name, replacement in _ENERGY_REPLACEMENTS.items():
        setattr(module, name, replacement)
    module._reference_stage = lambda structures, settings, iteration: stub_vasp_statics(
        structures, iteration, hirshfeld=settings.hirshfeld.enabled
    )

    def relabel_with_seed_labels(seed, settings):
        # The stub VASP hands these back, so the relabel gate passes as with real
        # calibrated settings.
        chosen = previous_relabel(seed, settings)
        for frame in chosen:
            original = seed[int(frame.info[module.SEED_INDEX])]
            frame.info["stub_seed_energy"] = original.info["REF_energy"]
            frame.set_array("stub_seed_forces", np.asarray(original.arrays["REF_forces"]))
        return chosen

    module.hirshfeld_seed_frames = relabel_with_seed_labels
    try:
        yield
    finally:
        for name, original in previous.items():
            setattr(module, name, original)
        module._reference_stage = previous_stage
        module.hirshfeld_seed_frames = previous_relabel


# ------------------------------------------------------------------ mbd-nl --


def _stub_ratio_errors(value: float) -> dict:
    from autoplex_soap_turbo.aims.mbd_nl import LABELS  # noqa: PLC0415

    return {label: {"n_atoms": 1, "rmse": value, "mae": value, "max_abs": value,
                    "rmse_by_species": {}} for label in LABELS}


@job(data="potential")
def stub_fit_mbd_nl(dataset, energy_potential, config, iteration):
    from autoplex_soap_turbo.aims.mbd_nl import LABELS  # noqa: PLC0415
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415
    from autoplex_soap_turbo.flows.mbd_nl import _labelled  # noqa: PLC0415

    train = as_atoms(dataset["frames"]["train"])
    if len(_labelled(train)) != len(train):
        raise ValueError("a training frame without both MBD-NL ratios reached the fit")
    return {"iteration": iteration, "n_train": len(train),
            "n_test": len(dataset["frames"]["test"]),
            "fits": {label: {"n_frames": len(train)} for label in LABELS},
            "potential": {label: [] for label in LABELS}}


@job
def stub_score_mbd_nl(dataset, energy_potential, fit_result, config, iteration):
    errors = _stub_ratio_errors(0.01 / (1 + iteration))
    return {"iteration": iteration,
            "train": {"n_frames": len(dataset["frames"]["train"]), "local_properties": errors,
                      "by_origin": {"seed": errors}},
            "test": {"n_frames": len(dataset["frames"]["test"]), "local_properties": errors,
                     "by_origin": {"seed": errors}}}


@job(data="frames")
def stub_sample_mbd_nl(dataset, energy_potential, fit_result, config, iteration):
    """Rattled copies of training cells, with every ratio stripped as the real one does."""
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415
    from autoplex_soap_turbo.flows.mbd_nl import _SAMPLED_ARRAYS  # noqa: PLC0415

    rng = np.random.default_rng(700 + iteration)
    frames = []
    for frame in as_atoms(dataset["frames"]["train"])[:6]:
        frame = frame.copy()
        frame.positions += rng.normal(scale=0.08, size=frame.positions.shape)
        for key in _SAMPLED_ARRAYS:
            frame.arrays.pop(key, None)
        frame.info.pop("origin", None)
        frames.append(frame)
    return {"iteration": iteration, "method": "stub", "n_candidates": len(frames),
            "frames": frames_to_payload(frames)}


@job(data="frames")
def stub_aims_mbd_nl(structures, label: str = ""):
    """Labels every atom with plausible ratios, as the harvest would."""
    from autoplex_soap_turbo.aims.mbd_nl import ALPHA_RATIO_KEY, C6_RATIO_KEY  # noqa: PLC0415
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415

    frames = []
    for frame in as_atoms(structures):
        frame = frame.copy()
        frame.set_array(ALPHA_RATIO_KEY, np.full(len(frame), 0.7))
        frame.set_array(C6_RATIO_KEY, np.full(len(frame), 0.6))
        frames.append(frame)
    return {"n_structures": len(frames), "n_harvested": len(frames), "n_failed": 0,
            "failures": [], "frames": frames_to_payload(frames)}


@job(data="potential")
def stub_export_mbd_nl(fit_result, energy_potential, config):
    return {"iteration": fit_result["iteration"], "pot_file": "gap_files/turbogap.gap",
            "potential": []}


_MBD_NL_REPLACEMENTS = {
    "fit_mbd_nl": stub_fit_mbd_nl,
    "score_mbd_nl": stub_score_mbd_nl,
    "sample_mbd_nl": stub_sample_mbd_nl,
    "export_mbd_nl": stub_export_mbd_nl,
}


@contextlib.contextmanager
def stubbed_mbd_nl_stages() -> Iterator[None]:
    """:func:`stubbed_cluster_stages` for ``flows.mbd_nl``: the fit, scoring,
    sampler, export and FHI-aims are faked; loading, the split, selection and
    the merge stay real."""
    from autoplex_soap_turbo.flows import mbd_nl as module

    previous = {name: getattr(module, name) for name in _MBD_NL_REPLACEMENTS}
    previous_stage = module._aims_stage
    for name, replacement in _MBD_NL_REPLACEMENTS.items():
        setattr(module, name, replacement)
    module._aims_stage = lambda structures, settings, label: stub_aims_mbd_nl(structures, label)
    try:
        yield
    finally:
        for name, original in previous.items():
            setattr(module, name, original)
        module._aims_stage = previous_stage


@job(data="frames")
def stub_aims_md(structure, settings=None):
    """A jittered trajectory of the real start structure, as long as MD_run asks."""
    from autoplex_soap_turbo.aims.md import AimsMDSettings  # noqa: PLC0415
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415

    md = AimsMDSettings.from_dict(settings)
    dt_fs = md.time_step_fs()
    n_steps = int(float(md.merged_params()["MD_run"].split()[0]) * 1000.0 / dt_fs) + 1
    start = as_atoms(structure)[0]
    rng = np.random.default_rng(0)
    frames = []
    for step in range(n_steps):
        frame = start.copy()
        frame.positions += rng.normal(scale=0.01, size=frame.positions.shape)
        frame.info.update(md_step=step, md_time_fs=dt_fs * step)
        frames.append(frame)
    return {"completed": True, "n_frames": len(frames), "time_step_fs": dt_fs,
            "frames": frames_to_payload(frames)}


@job(data="frames")
def stub_aims_pimd(structure, settings=None):
    """Jittered beads of the real start structure at every saved TRPMD step."""
    from autoplex_soap_turbo.aims.pimd import AimsPIMDSettings  # noqa: PLC0415
    from autoplex_soap_turbo.flows.common import as_atoms  # noqa: PLC0415

    pimd = AimsPIMDSettings.from_dict(settings)
    start = as_atoms(structure)[0]
    rng = np.random.default_rng(0)
    frames = []
    for step in range(0, pimd.total_steps + 1, pimd.traj_stride):
        for bead in range(pimd.nbeads):
            frame = start.copy()
            frame.positions += rng.normal(scale=0.01, size=frame.positions.shape)
            frame.info.update(md_step=step, md_time_fs=pimd.timestep_fs * step, bead=bead)
            frames.append(frame)
    return {"completed": True, "n_frames": len(frames), "nbeads": pimd.nbeads,
            "time_step_fs": pimd.timestep_fs, "thermo": [],
            "frames": frames_to_payload(frames)}


@contextlib.contextmanager
def stubbed_aimd_stages() -> Iterator[None]:
    """Fake the FHI-aims MD/TRPMD and the DFPT stage of ``flows.aimd_dipole``."""
    from autoplex_soap_turbo.flows import aimd_dipole
    from autoplex_soap_turbo.flows import iterative_dipole as module

    previous_md = aimd_dipole.run_aims_md
    previous_pimd = aimd_dipole.run_aims_pimd
    previous_stage = module._reference_stage
    aimd_dipole.run_aims_md = stub_aims_md
    aimd_dipole.run_aims_pimd = stub_aims_pimd
    module._reference_stage = lambda selected, settings, iteration: stub_reference(
        selected, iteration
    )
    try:
        yield
    finally:
        aimd_dipole.run_aims_md = previous_md
        aimd_dipole.run_aims_pimd = previous_pimd
        module._reference_stage = previous_stage


def memory_job_store():
    """An in-memory ``JobStore`` with the additional store the payloads need.

    ``@job(data=...)`` routes frames and potentials to a store named ``data``,
    so a plain ``JobStore(MemoryStore())`` cannot hold them and the run fails
    where a real one would not.
    """
    from jobflow import JobStore  # noqa: PLC0415
    from maggma.stores import MemoryStore  # noqa: PLC0415

    store = JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})
    store.connect()
    return store
