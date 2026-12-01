"""MBD-NL ratio models for turboGAP, fitted with gap_fit on a frozen energy GAP.

turboGAP's ``vdw_type = mbd-nl`` takes each atom's polarizability and C6 as
ratios to the free atom, predicted by two local-property GPs inside the energy
model's soap_turbo blocks (:mod:`autoplex_soap_turbo.aims.mbd_nl`). The energy
model is given and not refitted; its own descriptor strings are reused, so
the ratio GPs are evaluated on exactly what they were fitted on.

    load seed, load energy GAP [, FHI-aims on new structures] -> prepare
    fit -> score [-> sample -> select -> FHI-aims -> merge -> fit -> score] ... -> export

New frames from the samplers go to training only, so every iteration is scored
on the same held-out set; structures given in ``dataset.new_structures`` are
split like the seed, so the held-out set contains some of them.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from jobflow import Flow, job

from autoplex_soap_turbo.aims.mbd_nl import (
    GST_TIGHT_FREE_VV,
    KEYS,
    LABELS,
    MBD_NL_ENERGY_KEY,
    REFERENCE_PREFIX,
    TIGHT_FREE_VV,
    adopt_bare_labels,
    has_ratios,
)
from autoplex_soap_turbo.config import (
    AimsSettings,
    ConfigError,
    SamplingSettings,
    SelectionSettings,
    TrainingConfig,
    WorkerSettings,
    _build,
    _load_yaml,
)
from autoplex_soap_turbo.data.dataset import split_train_test
from autoplex_soap_turbo.flows.common import apply_worker, as_atoms
from autoplex_soap_turbo.payload import (
    files_to_payload,
    frames_to_payload,
    main_file,
    payload_to_files,
)

logger = logging.getLogger(__name__)

SAMPLERS = ("rattle", "turbogap_md")
ORIGIN = "origin"

#: Named free-atom references for ``aims.free_reference``.
FREE_REFERENCES = {"gst_tight": GST_TIGHT_FREE_VV, "tight": TIGHT_FREE_VV}


# ------------------------------------------------------------------ settings --


@dataclass
class MbdNlDatasetSettings:
    """``initial`` holds frames with the ratios, under ``REF_<label>`` or the
    bare label; null when there are none. ``new_structures`` are unlabelled
    cells FHI-aims labels before the first fit. ``load_worker`` reads both
    files on the machine that holds them; passed by value they would sit in a
    job document."""

    initial: str | None = "data/seed.xyz"
    new_structures: str | None = None
    test_fraction: float = 0.1
    seed: int = 0
    load_worker: str | None = None


@dataclass
class MbdNlAimsSettings(AimsSettings):
    """PBE+MBD-NL single points. ``user_params`` goes over
    :data:`~autoplex_soap_turbo.aims.mbd_nl.DEFAULT_MBD_NL_PARAMS`. The k-grid
    follows VASP's KSPACING rule, Gamma only from ``gamma_only_min_atoms`` up.
    ``free_reference`` is a name in :data:`FREE_REFERENCES`, a mapping
    {symbol: [alpha, C6]}, or null for the run's own free atoms."""

    molecular: bool = False
    kspacing: float = 0.25
    gamma_only_min_atoms: int | None = 100
    free_reference: Any = None

    def free_reference_values(self) -> dict | None:
        if isinstance(self.free_reference, str):
            return {k: list(v) for k, v in FREE_REFERENCES[self.free_reference].items()}
        return self.free_reference


@dataclass
class MbdNlFitSettings(WorkerSettings):
    """One gap_fit local-property GP per ratio, on ``energy_potential``'s
    soap_turbo descriptors. ``sigma`` is the expected error of one atom's
    ratio; ``delta`` about the spread of the ratios within a species."""

    energy_potential: str = ""
    zeta: float = 4.0
    delta: float = 0.04
    n_sparse: int = 1500
    sigma: float = 0.002
    local_property0: dict | None = None
    num_processes: int = 48
    mpi_ranks: int | None = None
    extra: dict = field(default_factory=dict)


_SECTIONS = {
    "dataset": MbdNlDatasetSettings,
    "aims": MbdNlAimsSettings,
    "fit": MbdNlFitSettings,
    "sampling": SamplingSettings,
    "selection": SelectionSettings,
}


@dataclass
class MbdNlTrainingConfig:
    """A complete MBD-NL ratio training run. ``sampling``'s worker also scores
    and exports, since both run turboGAP."""

    name: str = "mbd_nl_ratios"
    project: str | None = None
    species_list: list[str] = field(default_factory=list)
    iterations: int = 1
    dataset: MbdNlDatasetSettings = field(default_factory=MbdNlDatasetSettings)
    aims: MbdNlAimsSettings = field(default_factory=MbdNlAimsSettings)
    fit: MbdNlFitSettings = field(default_factory=MbdNlFitSettings)
    sampling: SamplingSettings = field(
        default_factory=lambda: SamplingSettings(method="turbogap_md"))
    selection: SelectionSettings = field(default_factory=SelectionSettings)
    root: Path = field(default_factory=Path.cwd)

    @classmethod
    def from_file(cls, path: str | Path) -> MbdNlTrainingConfig:
        path = Path(path).resolve()
        if not path.is_file():
            raise ConfigError(f"no settings file at {path}")
        raw = _load_yaml(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected a mapping at the top level")
        sections = {key: _build(model, raw.pop(key, None), f"{path.name}: {key}")
                    for key, model in _SECTIONS.items()}
        known = {f.name for f in fields(cls)} - set(_SECTIONS) - {"root"}
        unknown = set(raw) - known
        if unknown:
            raise ConfigError(f"{path.name}: unknown top-level setting(s) {sorted(unknown)}. "
                              f"Valid settings are {sorted(known | set(_SECTIONS))}.")
        config = cls(**raw, **sections, root=path.parent)
        config.validate()
        return config

    @classmethod
    def from_dict(cls, data: dict) -> MbdNlTrainingConfig:
        data = dict(data)
        for key, model in _SECTIONS.items():
            if isinstance(data.get(key), dict):
                data[key] = model(**data[key])
        if "root" in data:
            data["root"] = Path(data["root"])
        return cls(**data)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["root"] = str(self.root)
        return data

    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.root / path).resolve()

    def validate(self) -> None:
        problems = []
        if not self.species_list:
            problems.append("species_list is empty")
        if self.iterations < 1:
            problems.append("iterations must be at least 1")
        if not 0.0 < self.dataset.test_fraction < 1.0:
            problems.append("dataset.test_fraction must be in (0, 1)")
        if not self.dataset.initial and not self.dataset.new_structures:
            problems.append("dataset needs initial (labelled frames), new_structures, or both")
        if self.dataset.initial and not self.resolve(self.dataset.initial).is_file():
            problems.append(f"dataset.initial does not exist: {self.resolve(self.dataset.initial)}")
        if self.dataset.new_structures and not self.resolve(self.dataset.new_structures).is_file():
            problems.append(f"dataset.new_structures does not exist: "
                            f"{self.resolve(self.dataset.new_structures)}")
        if not self.fit.energy_potential or not self.resolve(self.fit.energy_potential).is_file():
            problems.append(f"fit.energy_potential (the energy GAP XML) does not exist: "
                            f"{self.fit.energy_potential!r}")
        reference = self.aims.free_reference
        if isinstance(reference, str) and reference not in FREE_REFERENCES:
            problems.append(f"aims.free_reference {reference!r} is not one of "
                            f"{sorted(FREE_REFERENCES)}")
        if self.sampling.method not in SAMPLERS:
            problems.append(f"sampling.method {self.sampling.method!r} is not one of "
                            f"{list(SAMPLERS)}")
        if self.selection.method not in ("fps", "random"):
            problems.append("selection.method must be 'fps' or 'random' here")
        problems += TrainingConfig._tier_problems(self.aims.resource_tiers, "aims")
        if problems:
            raise ConfigError("settings problems:\n  " + "\n  ".join(problems))


def _settings(config: dict) -> MbdNlTrainingConfig:
    return MbdNlTrainingConfig.from_dict(config)


# ---------------------------------------------------------------------- jobs --


def _with_origin(frames: list, origin: str) -> list:
    for frame in frames:
        frame.info.setdefault(ORIGIN, origin)
    return frames


def _labelled(frames: list) -> list:
    for frame in frames:
        adopt_bare_labels(frame)
    return [f for f in frames if has_ratios(f)]


def _write_energy_potential(energy_potential: dict, directory: Path) -> Path:
    payload_to_files(energy_potential["potential"], directory)
    return directory / main_file(energy_potential["potential"], ".xml")


def _write_ratio_models(fit_result: dict, directory: Path) -> dict[str, Path]:
    files = {}
    for label in LABELS:
        payload = fit_result["potential"][label]
        payload_to_files(payload, directory / label)
        files[label] = directory / label / main_file(payload, ".xml")
    return files


@job(data="potential")
def load_energy_potential(path: str) -> dict:
    """The energy GAP XML and its sparse files, read where they are."""
    from autoplex_soap_turbo.fitting.dipole_gap import gap_potential_files  # noqa: PLC0415

    files = gap_potential_files(path)
    return {"gap_file": Path(path).name, "n_files": len(files),
            "potential": files_to_payload(files)}


@job(data="frames")
def prepare_mbd_nl_dataset(seed, config: dict, harvested: dict | None = None) -> dict:
    """Seed and newly labelled structures, each split into train and test alike."""
    settings = _settings(config)
    groups = {}
    if seed is not None:
        groups["seed"] = _with_origin(_labelled(as_atoms(seed)), "seed")
    if harvested is not None:
        groups["new"] = _with_origin(_labelled(as_atoms(harvested["frames"])), "new")
    train, test, counts = [], [], {}
    for origin, frames in groups.items():
        if len(frames) < 2:
            train += frames
            counts[origin] = {"train": len(frames), "test": 0}
            continue
        a, b = split_train_test(frames, 1.0 - settings.dataset.test_fraction,
                                seed=settings.dataset.seed)
        train += a
        test += b
        counts[origin] = {"train": len(a), "test": len(b)}
    if not train:
        raise ValueError(f"no frame carries {list(KEYS)} (or the bare labels)")
    return {"n_train": len(train), "n_test": len(test), "by_origin": counts,
            "frames": {"train": frames_to_payload(train), "test": frames_to_payload(test)}}


@job(data="potential")
def fit_mbd_nl(dataset: dict, energy_potential: dict, config: dict, iteration: int) -> dict:
    """gap_fit, one local-property GP per ratio, on the energy model's descriptors."""
    from autoplex_soap_turbo.fitting.dipole_gap import (  # noqa: PLC0415
        compress_files,
        gap_potential_files,
    )
    from autoplex_soap_turbo.fitting.local_property_gap import (  # noqa: PLC0415
        LocalPropertyFitConfig,
        descriptors_from_gap_xml,
        fit_local_property_gap,
    )

    settings = _settings(config)
    fit = settings.fit
    train = as_atoms(dataset["frames"]["train"])
    workdir = Path.cwd() / f"fit_iteration_{iteration}"
    energy_xml = _write_energy_potential(energy_potential, workdir / "energy")

    fits, payloads = {}, {}
    for label in LABELS:
        options = LocalPropertyFitConfig(
            property_key=REFERENCE_PREFIX + label, zeta=fit.zeta, delta=fit.delta,
            n_sparse=fit.n_sparse, sigma=fit.sigma,
            local_property0=(fit.local_property0 or {}).get(label), extra=fit.extra)
        fit_dir = workdir / label
        fit_dir.mkdir(parents=True, exist_ok=True)
        for path in compress_files(energy_xml):  # gap_fit reads it from its working directory
            shutil.copy(path, fit_dir / path.name)
        result = fit_local_property_gap(
            train, settings.species_list, None, fit_dir, config=options,
            num_processes=fit.num_processes, mpi_ranks=fit.mpi_ranks,
            gap_file_name=f"{label}.xml",
            descriptors=descriptors_from_gap_xml(energy_xml, options))
        fits[label] = {k: v for k, v in result.items() if k != "gap_file"}
        payloads[label] = files_to_payload(gap_potential_files(result["gap_file"]))
        logger.info("iteration %d: %s fitted on %d atoms", iteration, label, result["n_atoms"])
    return {"iteration": iteration, "n_train": len(train),
            "n_test": len(dataset["frames"]["test"]), "fits": fits, "potential": payloads}


@job
def score_mbd_nl(dataset: dict, energy_potential: dict, fit_result: dict, config: dict,
                 iteration: int) -> dict:
    """The ratio models through turboGAP on the training and held-out frames."""
    from autoplex_soap_turbo.turbogap.score import score_with_turbogap  # noqa: PLC0415

    settings = _settings(config)
    workdir = Path.cwd() / f"score_iteration_{iteration}"
    energy_xml = _write_energy_potential(energy_potential, workdir / "energy")
    models = _write_ratio_models(fit_result, workdir / "models")
    species = settings.sampling.species_list or settings.species_list
    result = {"iteration": iteration}
    for split in ("train", "test"):
        frames = as_atoms(dataset["frames"][split])
        if not frames:
            result[split] = None
            continue
        score = score_with_turbogap(frames, energy_xml, species, workdir / split,
                                    local_property_files=models,
                                    timeout=settings.sampling.timeout, group_key=ORIGIN)
        result[split] = {"n_frames": score["n_frames"],
                         "local_properties": score["local_properties"],
                         "by_origin": score["local_properties_by_group"]}
    for split in ("train", "test"):
        for label, errors in ((result[split] or {}).get("local_properties") or {}).items():
            logger.info("iteration %d %s %s: RMSE %.5f", iteration, split, label,
                        errors.get("rmse", float("nan")))
    return result


#: What a sampled frame must not take to FHI-aims: turboGAP's predictions under
#: the bare labels, and any reference value a copied training frame still has.
_SAMPLED_ARRAYS = (*LABELS, *KEYS)


@job(data="frames")
def sample_mbd_nl(dataset: dict, energy_potential: dict, fit_result: dict, config: dict,
                  iteration: int) -> dict:
    """turboGAP MD with the frozen energy model and the ratio models just fitted."""
    from autoplex_soap_turbo.turbogap.md import (  # noqa: PLC0415
        TurbogapMDSettings,
        sample_structures,
        strip_model_outputs,
    )

    settings = _settings(config)
    sampling = settings.sampling
    workdir = Path.cwd() / f"sample_iteration_{iteration}"
    energy_xml = _write_energy_potential(energy_potential, workdir / "energy")
    models = _write_ratio_models(fit_result, workdir / "models")

    starts = as_atoms(dataset["frames"]["train"])
    if sampling.start_config_types:
        starts = [f for f in starts if f.info.get("config_type") in sampling.start_config_types]
        if not starts:
            raise ValueError(f"no training frame has a config_type in "
                             f"{sampling.start_config_types}")
    md_settings = None
    if sampling.method == "turbogap_md":
        md_settings = TurbogapMDSettings(
            potential_file=energy_xml, local_property_files=models,
            species_list=sampling.species_list or settings.species_list,
            keywords=sampling.md, discard_initial=sampling.discard_initial,
            non_periodic=False, timeout=sampling.timeout)
    candidates, method = sample_structures(
        starts, sampling.n_candidates, workdir, md_settings=md_settings,
        rattle_stdev=sampling.rattle_stdev, seed=settings.dataset.seed + iteration,
        non_periodic=False, require_simulation=md_settings is not None)
    for frame in candidates:
        strip_model_outputs(frame, method=method, non_periodic=False)
        for key in _SAMPLED_ARRAYS:
            frame.arrays.pop(key, None)
        frame.info.pop(MBD_NL_ENERGY_KEY, None)
        frame.info.pop(ORIGIN, None)
    logger.info("iteration %d: %d candidates from %s", iteration, len(candidates), method)
    return {"iteration": iteration, "method": method, "n_candidates": len(candidates),
            "frames": frames_to_payload(candidates)}


@job(data="frames")
def select_mbd_nl(candidates: dict, dataset: dict, config: dict, iteration: int) -> dict:
    """Drop broken geometries, then the most novel by farthest-point sampling."""
    from autoplex_soap_turbo.data.selection import (  # noqa: PLC0415
        drop_close_contacts,
        drop_collapsed,
        drop_non_finite,
        select_diverse,
    )

    settings = _settings(config)
    selection = settings.selection
    pool, non_finite = drop_non_finite(as_atoms(candidates["frames"]))
    pool, collapsed = drop_collapsed(pool, selection.min_separation)
    close = []
    if selection.pair_separations():
        pool, close = drop_close_contacts(pool, selection.pair_separations())
    if not pool:
        raise ValueError(f"iteration {iteration}: no candidate survived the geometry checks "
                         f"({len(non_finite)} non-finite, {len(collapsed)} collapsed, "
                         f"{len(close)} close contacts)")
    chosen = select_diverse(
        pool, n_select=selection.n_select, existing=as_atoms(dataset["frames"]["train"]),
        method=selection.method, seed=settings.dataset.seed + iteration,
        r_cut=selection.r_cut, n_bins=selection.n_bins, sigma=selection.sigma)
    return {"iteration": iteration, "n_selected": len(chosen), "n_pool": len(pool),
            "frames": frames_to_payload(chosen)}


@job(data="frames")
def merge_mbd_nl(dataset: dict, harvested: dict, config: dict, iteration: int) -> dict:
    """New frames go to training only, so every iteration is scored on the same test set."""
    train = as_atoms(dataset["frames"]["train"])
    test = as_atoms(dataset["frames"]["test"])
    new = _with_origin(_labelled(as_atoms(harvested.get("frames", []))), f"iteration {iteration}")
    train = [*train, *new]
    return {"iteration": iteration, "n_added": len(new), "n_train": len(train),
            "n_test": len(test),
            "frames": {"train": frames_to_payload(train), "test": frames_to_payload(test)}}


@job(data="potential")
def export_mbd_nl(fit_result: dict, energy_potential: dict, config: dict) -> dict:
    """The energy model with both ratio models inside, as ``gap_files/turbogap.gap``."""
    from autoplex_soap_turbo.turbogap.potential import (  # noqa: PLC0415
        GAP_FILES_DIR,
        build_md_potential,
    )

    settings = _settings(config)
    workdir = Path.cwd() / "export"
    energy_xml = _write_energy_potential(energy_potential, workdir / "energy")
    models = _write_ratio_models(fit_result, workdir / "models")
    species = settings.sampling.species_list or settings.species_list
    run_dir = workdir / "turbogap"
    built = build_md_potential(run_dir, energy_xml, species, local_property_gaps=models,
                               output_name="turbogap.gap")
    files = sorted(p for p in (run_dir / GAP_FILES_DIR).rglob("*") if p.is_file())
    return {"iteration": fit_result["iteration"], "species": species,
            "pot_file": str(built["potential_file"]),
            "local_property_blocks": built["local_property_blocks"],
            "potential": files_to_payload(files, root=run_dir)}


@job
def summarise_mbd_nl_run(scores: list[dict], fits: list[dict]) -> dict:
    """One row per iteration: dataset size and each ratio's RMSE, train and held out."""
    rows = []
    for score, fit in zip(scores, fits, strict=True):
        row = {"iteration": score["iteration"], "n_train": fit["n_train"],
               "n_test": fit["n_test"]}
        for split in ("train", "test"):
            for label, errors in ((score.get(split) or {}).get("local_properties") or {}).items():
                row[f"{split}_rmse_{label}"] = errors.get("rmse")
        rows.append(row)
    last = scores[-1] if scores else {}
    return {"iterations": rows, "last_test_by_origin": (last.get("test") or {}).get("by_origin")}


# ---------------------------------------------------------------------- flow --


def _aims_stage(structures, settings: MbdNlTrainingConfig, label: str):
    """The FHI-aims MBD-NL batch for one set of structures, pinned to the aims worker."""
    from autoplex_soap_turbo.aims.jobs import (  # noqa: PLC0415
        AimsDipoleSettings,
        aims_mbd_nl_calculations,
    )

    aims = settings.aims
    batch = AimsDipoleSettings(
        user_params=aims.user_params, molecular=False, calculation="mbd_nl",
        name_prefix=f"{settings.name} aims {label}", resource_tiers=aims.resource_tiers,
        max_attempts=aims.max_attempts, walltime_margin=aims.walltime_margin,
        worker=aims.worker, exec_config=aims.exec_config, batch_resources=aims.resources)
    calculation = aims_mbd_nl_calculations(
        structures, settings=batch.as_dict(), kspacing=aims.kspacing,
        gamma_only_min_atoms=aims.gamma_only_min_atoms,
        free_reference=aims.free_reference_values(), require_all=aims.require_all)
    calculation.name = f"{settings.name}: aims {label}"
    apply_worker(calculation, aims, propagate=not aims.resource_tiers)
    return calculation


def mbd_nl_training(settings: MbdNlTrainingConfig) -> Flow:
    """[label new structures] -> prepare -> (fit -> score -> sample -> select -> aims ->
    merge) ... -> fit -> score -> export."""
    from autoplex_soap_turbo.flows.iterative_energy import load_seed  # noqa: PLC0415

    config = settings.as_dict()
    loader = WorkerSettings(worker=settings.dataset.load_worker)
    energy = load_energy_potential(str(settings.resolve(settings.fit.energy_potential)))
    energy.name = f"{settings.name}: load energy GAP"
    apply_worker(energy, loader)
    jobs = [energy]
    seed_frames = None
    if settings.dataset.initial:
        seed = load_seed(str(settings.resolve(settings.dataset.initial)))
        seed.name = f"{settings.name}: load seed"
        apply_worker(seed, loader)
        jobs.insert(0, seed)
        seed_frames = seed.output["frames"]

    harvested = None
    if settings.dataset.new_structures:
        new = load_seed(str(settings.resolve(settings.dataset.new_structures)))
        new.name = f"{settings.name}: load new structures"
        apply_worker(new, loader)
        reference = _aims_stage(new.output["frames"], settings, "new")
        jobs += [new, reference]
        harvested = reference.output
    prepare = prepare_mbd_nl_dataset(seed_frames, config, harvested)
    prepare.name = f"{settings.name}: prepare dataset"
    jobs.append(prepare)

    dataset_ref = prepare.output
    fits, scores = [], []
    for iteration in range(settings.iterations):
        fit = fit_mbd_nl(dataset_ref, energy.output, config, iteration)
        fit.name = f"{settings.name}: fit {iteration}"
        apply_worker(fit, settings.fit)
        score = score_mbd_nl(dataset_ref, energy.output, fit.output, config, iteration)
        score.name = f"{settings.name}: score {iteration}"
        apply_worker(score, settings.sampling)
        jobs += [fit, score]
        fits.append(fit.output)
        scores.append(score.output)
        if iteration == settings.iterations - 1:
            break

        sample = sample_mbd_nl(dataset_ref, energy.output, fit.output, config, iteration)
        sample.name = f"{settings.name}: sample {iteration}"
        apply_worker(sample, settings.sampling)
        select = select_mbd_nl(sample.output, dataset_ref, config, iteration)
        select.name = f"{settings.name}: select {iteration}"
        reference = _aims_stage(select.output["frames"], settings, str(iteration))
        merge = merge_mbd_nl(dataset_ref, reference.output, config, iteration)
        merge.name = f"{settings.name}: merge {iteration}"
        jobs += [sample, select, reference, merge]
        dataset_ref = merge.output

    export = export_mbd_nl(fit.output, energy.output, config)
    export.name = f"{settings.name}: export"
    apply_worker(export, settings.sampling)
    summary = summarise_mbd_nl_run(scores, fits)
    summary.name = f"{settings.name}: summary"
    jobs += [export, summary]
    return Flow(jobs, output=summary.output, name=settings.name)


def describe(flow, settings: MbdNlTrainingConfig) -> None:
    from autoplex_soap_turbo.data.dataset import read_dataset  # noqa: PLC0415
    from autoplex_soap_turbo.runner import _print_jobs  # noqa: PLC0415

    print(f"\nflow: {flow.name}")
    print(f"  species        : {', '.join(settings.species_list)}")
    if settings.dataset.initial:
        seed = read_dataset(settings.resolve(settings.dataset.initial))
        print(f"  seed           : {len(_labelled(seed))} of {len(seed)} frames carry the ratios "
              f"({settings.resolve(settings.dataset.initial)})")
    else:
        print("  seed           : none")
    if settings.dataset.new_structures:
        new = read_dataset(settings.resolve(settings.dataset.new_structures))
        print(f"  new structures : {len(new)}, {sum(len(f) for f in new)} atoms, labelled by "
              f"FHI-aims first")
    print(f"  energy GAP     : {settings.resolve(settings.fit.energy_potential)}")
    print(f"  ratio GPs      : zeta {settings.fit.zeta}, delta {settings.fit.delta}, "
          f"n_sparse {settings.fit.n_sparse}, sigma {settings.fit.sigma}")
    print(f"  free reference : {settings.aims.free_reference or 'the run own free atoms'}")
    print(f"  iterations     : {settings.iterations}; sampling {settings.sampling.method}, "
          f"{settings.selection.n_select} new frames per round")
    print("\n  jobs:")
    _print_jobs(flow.jobs)
    print()


def _stub():
    from autoplex_soap_turbo.stubs import stubbed_mbd_nl_stages  # noqa: PLC0415

    return stubbed_mbd_nl_stages()


def workflow():
    """The front end's description of this flow; see :class:`runner.Workflow`."""
    from autoplex_soap_turbo.runner import Workflow  # noqa: PLC0415

    return Workflow(load=MbdNlTrainingConfig.from_file, build=mbd_nl_training,
                    describe=describe, stub=_stub)

