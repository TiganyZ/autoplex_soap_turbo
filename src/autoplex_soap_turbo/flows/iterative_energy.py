"""Iterative training of a periodic energy/force GAP.

One iteration: fit a GAP to what is known, run turboGAP with it (MD, or a
Monte-Carlo walk), keep the candidates least like the training set, compute
them with VASP statics, and fold them back in.

The same shape as :mod:`.iterative_dipole`, for the other target. Every stage
names its worker, and the dataset and the potential travel through the job
store, so the fit, the sampler and VASP can sit on clusters that share no
filesystem.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from jobflow import Flow, job

from autoplex_soap_turbo.config import (
    ConfigError,
    SamplingSettings,
    SelectionSettings,
    TrainingConfig,
    WorkerSettings,
    _build,
    _gap_settings,
    _load_yaml,
    _read_yaml,
)
from autoplex_soap_turbo.data.dataset import read_dataset, split_train_test, write_dataset
from autoplex_soap_turbo.fitting.energy_gap import ENERGY_KEY, FORCES_KEY
from autoplex_soap_turbo.flows.common import apply_worker, as_atoms, describe_errors
from autoplex_soap_turbo.payload import (
    files_to_payload,
    frames_to_payload,
    main_file,
    payload_to_files,
)
from autoplex_soap_turbo.vasp.statics import HIRSHFELD_KEY, VIRIAL_KEY

logger = logging.getLogger(__name__)

SAMPLERS = ("rattle", "turbogap_md", "gcmc")
SEED_PASS = -1


# ------------------------------------------------------------------ settings --


@dataclass
class EnergyDatasetSettings:
    """The seed structures: periodic cells, with or without DFT labels.

    Unlabelled seeds get a VASP pass before the first fit.
    """

    initial: str = "data/seed.xyz"
    train_fraction: float = 0.9
    seed: int = 0
    max_initial_frames: int | None = None
    #: Worker on the machine that builds the flow, which reads ``initial`` in a
    #: job so the frames reach the store through GridFS. Needed for a seed of
    #: more than a few MB: passed by value it lands in a job document, and
    #: MongoDB refuses one over 16 MB.
    load_worker: str | None = None


@dataclass
class EnergyVaspSettings(WorkerSettings):
    """VASP statics. ``input_set``: ``atomate2`` (INCAR merged over
    ``vasp.statics.DEFAULT_STATIC_INCAR``) or ``omat24`` (MPRelaxSet as OMat24 ran it)."""

    user_incar_settings: dict = field(default_factory=dict)
    user_potcar_settings: dict = field(default_factory=dict)
    input_set: str = "atomate2"
    resource_tiers: list[dict] = field(default_factory=list)
    require_all: bool = False


@dataclass
class PotentialFitSettings(WorkerSettings):
    """``gap_fit`` for energies, forces and virials.

    ``default_sigma`` is gap_fit's ``{energy force virial hessian}``; energy and
    virial per atom, in eV. ``mpi_ranks`` launches gap_fit under srun with that
    many ranks of ``num_processes`` threads. ``core_param_file`` is a QUIP
    potential XML (e.g. a Glue pair repulsion) fitted on top of, with
    ``core_ip_args`` its init string; its contents travel inlined.
    """

    hyperparameters_file: str = "gap_hypers.yaml"
    hyperparameters: dict | None = None
    num_processes: int = 48
    mpi_ranks: int | None = None
    default_sigma: list[float] = field(default_factory=lambda: [0.001, 0.05, 0.05, 0.0])
    fit_virials: bool = True
    e0: dict[str, float] | None = None
    e0_method: str = "average"
    openmp_chunk_size: int = 100
    gap_file_name: str = "potential.xml"
    core_param_file: str | None = None
    core_ip_args: str | None = None
    core_param_contents: str | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class HirshfeldSettings:
    """A GAP for each atom's Hirshfeld volume ratio, for turboGAP's TS/MBD.

    Fitted in the energy fit's job, on the energy model's soap_turbo
    descriptor; every VASP static labels RELVOL with TS pairs switched off (no
    pair inside ``vdw_radius``), so
    the energies stay PBE. ``seed_frames`` relabels that many frames of each
    config type of a seed that has no volumes, chosen by farthest-point
    sampling; their new PBE energies must agree with the seed's within
    ``max_relabel_rmse_mev`` and ``max_relabel_force_rmse``, or the run stops
    before fitting anything.
    """

    enabled: bool = False
    seed_frames: dict[str, int] = field(default_factory=dict)
    zeta: float = 4.0
    delta: float = 0.1
    n_sparse: int = 1000
    sigma: float = 0.001
    local_property0: dict[str, float] | None = None
    vdw_radius: float = 1.1
    max_relabel_rmse_mev: float = 3.0
    max_relabel_force_rmse: float = 0.05
    gap_file_name: str = "hirshfeld.xml"
    extra: dict = field(default_factory=dict)


_SECTIONS = {
    "dataset": EnergyDatasetSettings,
    "vasp": EnergyVaspSettings,
    "fit": PotentialFitSettings,
    "hirshfeld": HirshfeldSettings,
    "sampling": SamplingSettings,
    "selection": SelectionSettings,
}


@dataclass
class EnergyTrainingConfig:
    """A complete iterative energy/force training run."""

    name: str = "iterative_energy"
    project: str | None = None
    species_list: list[str] = field(default_factory=list)
    iterations: int = 4
    dataset: EnergyDatasetSettings = field(default_factory=EnergyDatasetSettings)
    vasp: EnergyVaspSettings = field(default_factory=EnergyVaspSettings)
    fit: PotentialFitSettings = field(default_factory=PotentialFitSettings)
    hirshfeld: HirshfeldSettings = field(default_factory=HirshfeldSettings)
    sampling: SamplingSettings = field(
        default_factory=lambda: SamplingSettings(method="turbogap_md"))
    selection: SelectionSettings = field(default_factory=SelectionSettings)
    root: Path = field(default_factory=Path.cwd)

    @classmethod
    def from_file(cls, path: str | Path) -> EnergyTrainingConfig:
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
    def from_dict(cls, data: dict) -> EnergyTrainingConfig:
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
        if self.sampling.method not in SAMPLERS:
            problems.append(f"sampling.method {self.sampling.method!r} is not one of "
                            f"{list(SAMPLERS)} for a periodic system")
        if self.selection.method not in ("fps", "random"):
            problems.append("selection.method must be 'fps' or 'random' here")
        if len(self.fit.default_sigma) != 4:
            problems.append("fit.default_sigma needs four values: energy force virial hessian")
        if not self.resolve(self.dataset.initial).is_file():
            problems.append(f"dataset.initial does not exist: {self.resolve(self.dataset.initial)}")
        if not self.fit.hyperparameters and not self.resolve(self.fit.hyperparameters_file).is_file():
            problems.append(f"fit.hyperparameters_file does not exist: "
                            f"{self.resolve(self.fit.hyperparameters_file)}")
        if self.fit.core_param_file and not self.fit.core_param_contents and not self.resolve(
                self.fit.core_param_file).is_file():
            problems.append(f"fit.core_param_file does not exist: "
                            f"{self.resolve(self.fit.core_param_file)}")
        if bool(self.fit.core_param_file) != bool(self.fit.core_ip_args):
            problems.append("fit.core_param_file and fit.core_ip_args go together")
        problems += TrainingConfig._tier_problems(self.vasp.resource_tiers, "vasp")
        if problems:
            raise ConfigError("settings problems:\n  " + "\n  ".join(problems))

    def inline(self) -> None:
        """Carry file contents instead of paths; workers cannot read the runner's files."""
        if not self.fit.hyperparameters:
            self.fit.hyperparameters = _read_yaml(self.resolve(self.fit.hyperparameters_file))
        if self.fit.core_param_file and not self.fit.core_param_contents:
            self.fit.core_param_contents = self.resolve(self.fit.core_param_file).read_text()
        contents = {}
        for entry in self.sampling.mc_molecule_files:
            if entry not in ("none", "None", ""):
                contents[Path(entry).name] = self.resolve(entry).read_text()
        self.sampling.mc_molecule_contents = contents

    def load_hyperparameters(self):
        return _gap_settings(self.fit.hyperparameters)


# ---------------------------------------------------------------------- jobs --


def _settings(config: dict) -> EnergyTrainingConfig:
    return EnergyTrainingConfig.from_dict(config)


#: Labels a candidate must not carry into the next DFT batch: a rattled copy of a
#: training cell still has that cell's.
REFERENCE_INFO = (ENERGY_KEY, VIRIAL_KEY, "REF_energy_kind", "dft_settings", "dft_dir")


def strip_reference_labels(frame) -> None:
    for key in REFERENCE_INFO:
        frame.info.pop(key, None)
    frame.arrays.pop(FORCES_KEY, None)


def _labelled(frames) -> list:
    return [f for f in frames if ENERGY_KEY in f.info and FORCES_KEY in f.arrays]


SEED_INDEX = "seed_index"


def relabel_check(seed: list, relabelled: list) -> dict:
    """How far relabelled frames' new energies and forces sit from the seed's own.

    The new statics only add Hirshfeld volumes, but every later iteration's
    frames get their energies from the same settings, so they must reproduce
    the labels the seed was fitted with. Per config type and overall.
    """
    from autoplex_soap_turbo.vasp.statics import match_sites  # noqa: PLC0415

    by_type: dict[str, dict[str, list]] = {}
    for frame in relabelled:
        if ENERGY_KEY not in frame.info:
            continue
        original = seed[int(frame.info[SEED_INDEX])]
        order = match_sites(original, frame)
        n = len(frame)
        rows = by_type.setdefault(str(original.info.get("config_type", "none")), {"e": [], "f": []})
        rows["e"].append((frame.info[ENERGY_KEY] - original.info[ENERGY_KEY]) / n * 1e3)
        rows["f"].append(np.asarray(frame.arrays[FORCES_KEY])[order] - original.arrays[FORCES_KEY])

    def stats(e, f):
        f = np.concatenate([x.ravel() for x in f])
        return {"n_frames": len(e), "mean_dE_meV_per_atom": float(np.mean(e)),
                "rmse_dE_meV_per_atom": float(np.sqrt(np.mean(np.square(e)))),
                "rmse_dF_eV_A": float(np.sqrt(np.mean(f ** 2)))}

    if not by_type:
        return {"overall": None, "by_config_type": {}}
    every_e = [x for rows in by_type.values() for x in rows["e"]]
    every_f = [x for rows in by_type.values() for x in rows["f"]]
    return {"overall": stats(every_e, every_f),
            "by_config_type": {k: stats(v["e"], v["f"]) for k, v in by_type.items()}}


def attach_seed_hirshfeld(seed: list, harvested: list, settings: EnergyTrainingConfig) -> dict:
    """Put relabelled frames' volumes on the seed frames they came from; gate the relabel."""
    check = relabel_check(seed, harvested)
    overall = check["overall"]
    if overall is None:
        raise RuntimeError("no relabelled seed frame came back with an energy")
    limits = settings.hirshfeld
    if (overall["rmse_dE_meV_per_atom"] > limits.max_relabel_rmse_mev
            or overall["rmse_dF_eV_A"] > limits.max_relabel_force_rmse):
        raise RuntimeError(
            f"the relabelled seed frames disagree with the seed's own labels: energy RMSE "
            f"{overall['rmse_dE_meV_per_atom']:.2f} meV/atom (limit "
            f"{limits.max_relabel_rmse_mev}), force RMSE {overall['rmse_dF_eV_A']:.3f} eV/A "
            f"(limit {limits.max_relabel_force_rmse}). New frames would be labelled on a "
            f"different surface; fix vasp.user_incar_settings / user_potcar_settings.\n"
            f"by config type: {check['by_config_type']}")
    from autoplex_soap_turbo.vasp.statics import match_sites  # noqa: PLC0415

    n_attached = 0
    for frame in harvested:
        if HIRSHFELD_KEY in frame.arrays:
            original = seed[int(frame.info[SEED_INDEX])]
            volumes = np.asarray(frame.arrays[HIRSHFELD_KEY], dtype=float)
            original.set_array(HIRSHFELD_KEY, volumes[match_sites(original, frame)])
            n_attached += 1
    return {"n_attached": n_attached, **check}


@job(data="frames")
def prepare_energy_dataset(seed, config: dict, harvested: dict | None = None,
                           hirshfeld_harvest: dict | None = None) -> dict:
    """Split the labelled seed into the training set and a fixed test set.

    ``hirshfeld_harvest`` is a VASP pass over some seed frames, whose volumes
    are copied onto them; see :func:`attach_seed_hirshfeld`.
    """
    settings = _settings(config)
    frames = as_atoms(harvested if harvested is not None else seed)
    relabel = None
    if hirshfeld_harvest is not None:
        relabel = attach_seed_hirshfeld(frames, as_atoms(hirshfeld_harvest["frames"]), settings)
    labelled = _labelled(frames)
    if not labelled:
        raise ValueError(f"none of the {len(frames)} seed frames carries '{ENERGY_KEY}' "
                         f"and '{FORCES_KEY}', so there is nothing to fit")
    for frame in labelled:
        frame.info.setdefault("iteration", SEED_PASS)
    train, test = split_train_test(labelled, settings.dataset.train_fraction,
                                   seed=settings.dataset.seed)
    return {"n_seed": len(frames), "n_train": len(train), "n_test": len(test),
            "n_hirshfeld": sum(HIRSHFELD_KEY in f.arrays for f in labelled),
            "relabel_check": relabel,
            "frames": {"train": frames_to_payload(train), "test": frames_to_payload(test)}}


def fit_hirshfeld(train: list, hyperparameters, settings: EnergyTrainingConfig,
                  workdir: Path) -> dict | None:
    """The Hirshfeld-volume GAP on the energy model's descriptor; None when switched off."""
    from autoplex_soap_turbo.fitting.dipole_gap import gap_potential_files  # noqa: PLC0415
    from autoplex_soap_turbo.fitting.local_property_gap import (  # noqa: PLC0415
        LocalPropertyFitConfig,
        fit_local_property_gap,
    )

    options = settings.hirshfeld
    if not options.enabled:
        return None
    result = fit_local_property_gap(
        train, settings.species_list, hyperparameters, workdir,
        config=LocalPropertyFitConfig(
            property_key=HIRSHFELD_KEY, zeta=options.zeta, delta=options.delta,
            n_sparse=options.n_sparse, sigma=options.sigma,
            local_property0=options.local_property0, extra=options.extra),
        num_processes=settings.fit.num_processes, mpi_ranks=settings.fit.mpi_ranks,
        gap_file_name=options.gap_file_name)
    return {**{k: v for k, v in result.items() if k != "gap_file"},
            "potential": files_to_payload(gap_potential_files(result["gap_file"]))}


@job(data="potential")
def fit_potential(dataset: dict, config: dict, iteration: int) -> dict:
    """gap_fit on the current training set; energies, forces and (periodic) virials."""
    from autoplex_soap_turbo.fitting.descriptors import limit_n_sparse  # noqa: PLC0415
    from autoplex_soap_turbo.fitting.dipole_gap import gap_potential_files  # noqa: PLC0415
    from autoplex_soap_turbo.fitting.energy_gap import (  # noqa: PLC0415
        EnergyFitConfig,
        fit_energy_gap,
    )

    settings = _settings(config)
    fit = settings.fit
    train = as_atoms(dataset["frames"]["train"])
    test = as_atoms(dataset["frames"]["test"])
    for frame in (*train, *test):
        if VIRIAL_KEY in frame.info:
            frame.info[VIRIAL_KEY] = np.asarray(frame.info[VIRIAL_KEY], dtype=float).reshape(9)

    workdir = Path.cwd() / f"fit_iteration_{iteration}"
    workdir.mkdir(parents=True, exist_ok=True)
    train_file = write_dataset(workdir / "train.extxyz", train)
    test_file = write_dataset(workdir / "test.extxyz", test) if test else None

    fit_virials = fit.fit_virials and any(VIRIAL_KEY in f.info for f in train)
    hyperparameters, capped = limit_n_sparse(settings.load_hyperparameters(), train,
                                             settings.species_list)
    extra = dict(fit.extra)
    if fit.core_param_file:
        core_file = workdir / Path(fit.core_param_file).name
        core_file.write_text(fit.core_param_contents)
        extra.update(core_param_file=core_file.name, core_ip_args=fit.core_ip_args)
    result = fit_energy_gap(
        train_file=train_file,
        species_list=settings.species_list,
        hyperparameters=hyperparameters,
        output_dir=workdir,
        test_file=test_file,
        config=EnergyFitConfig(
            default_sigma=tuple(fit.default_sigma),
            fit_virials=fit_virials,
            virial_key=VIRIAL_KEY,
            e0=fit.e0,
            e0_method=fit.e0_method,
            openmp_chunk_size=fit.openmp_chunk_size,
            extra=extra,
        ),
        num_processes=fit.num_processes,
        gap_file_name=fit.gap_file_name,
        mpi_ranks=fit.mpi_ranks,
    )
    logger.info("iteration %d: train %s | test %s", iteration,
                describe_errors(result.get("train_error")),
                describe_errors(result.get("test_error")))
    hirshfeld = fit_hirshfeld(train, hyperparameters, settings, workdir / "hirshfeld")
    return {
        "hirshfeld": hirshfeld,
        "iteration": iteration,
        "n_train": len(train),
        "n_test": len(test),
        "fitted_virials": fit_virials,
        "n_sparse_cap": capped,
        "train_error": result.get("train_error"),
        "test_error": result.get("test_error"),
        "command": result["command"],
        "potential": files_to_payload(gap_potential_files(result["gap_file"])),
    }


@job(data="frames")
def sample_periodic(dataset: dict, fit_result: dict, config: dict, iteration: int) -> dict:
    """turboGAP MD or Monte Carlo with the potential just fitted."""
    from autoplex_soap_turbo.flows.iterative_dipole import (  # noqa: PLC0415
        _write_mc_molecules,
    )
    from autoplex_soap_turbo.turbogap.md import (  # noqa: PLC0415
        TurbogapMDSettings,
        sample_structures,
    )

    settings = _settings(config)
    sampling = settings.sampling
    existing = as_atoms(dataset["frames"]["train"])
    workdir = Path.cwd() / f"sample_iteration_{iteration}"
    workdir.mkdir(parents=True, exist_ok=True)

    potential, source = None, None
    if sampling.method != "rattle":
        if sampling.energy_potential:
            potential, source = settings.resolve(sampling.energy_potential), "configured"
        elif fit_result.get("potential"):
            payload_to_files(fit_result["potential"], workdir / "potential")
            potential = workdir / "potential" / main_file(fit_result["potential"], ".xml")
            source = "fitted"

    local_properties = {}
    if (fit_result.get("hirshfeld") or {}).get("potential"):
        payload = fit_result["hirshfeld"]["potential"]
        payload_to_files(payload, workdir / "hirshfeld")
        local_properties["hirshfeld_v"] = workdir / "hirshfeld" / main_file(payload, ".xml")

    species = sampling.species_list or settings.species_list
    score = None
    if potential is not None and source == "fitted":
        score = score_before_sampling(as_atoms(dataset["frames"]["test"]), potential,
                                      local_properties, species, fit_result,
                                      workdir / "score", sampling.timeout)
    if sampling.start_config_types:
        existing = [f for f in existing
                    if f.info.get("config_type") in sampling.start_config_types] or existing

    md_settings = mc_settings = None
    if potential is not None and sampling.method == "gcmc":
        from autoplex_soap_turbo.turbogap.mc import (  # noqa: PLC0415
            DEFAULT_MC_TYPES,
            TurbogapMCSettings,
        )

        mc_settings = TurbogapMCSettings(
            potential_file=potential,
            species_list=species,
            keywords=sampling.mc,
            discard_initial=sampling.discard_initial,
            timeout=sampling.timeout,
            mc_species=sampling.mc_species,
            mc_mu=sampling.mc_mu,
            mc_molecule_files=_write_mc_molecules(sampling, workdir),
            mc_mu_reference=sampling.mc_mu_reference,
            mc_types=list(sampling.mc_types or DEFAULT_MC_TYPES),
            mc_acceptance=sampling.mc_acceptance,
            mc_relax_after=sampling.mc_relax_after,
        )
    elif potential is not None:
        md_settings = TurbogapMDSettings(
            potential_file=potential,
            local_property_files=local_properties,
            species_list=species,
            keywords=sampling.md,
            discard_initial=sampling.discard_initial,
            timeout=sampling.timeout,
        )

    candidates, method = sample_structures(
        existing,
        n_samples=sampling.n_candidates,
        directory=workdir,
        md_settings=md_settings,
        mc_settings=mc_settings,
        rattle_stdev=sampling.rattle_stdev,
        seed=settings.dataset.seed + iteration,
        non_periodic=False,
        require_simulation=potential is not None,
    )
    for frame in candidates:
        strip_reference_labels(frame)
        frame.info["iteration"] = iteration
    logger.info("iteration %d: %d candidates from %s", iteration, len(candidates), method)
    return {"iteration": iteration, "method": method, "requested_method": sampling.method,
            "potential_source": source, "n_candidates": len(candidates),
            "local_properties": sorted(local_properties), "score": score,
            "frames": frames_to_payload(candidates)}


def score_before_sampling(test: list, potential: Path, local_properties: dict,
                          species: list[str], fit_result: dict, directory: Path,
                          timeout: int | None) -> dict | None:
    """The fitted potential on the test set, through turboGAP, checked against quip's score."""
    from autoplex_soap_turbo.turbogap.score import (  # noqa: PLC0415
        check_agrees_with_quip,
        score_with_turbogap,
    )

    if not test:
        return None
    score = score_with_turbogap(test, potential, species, directory,
                                local_property_files=local_properties, timeout=timeout)
    quip = (fit_result.get("test_error") or {}).get("rmse_energy_per_atom")
    check_agrees_with_quip(score["energy_forces"]["rmse_energy_per_atom"], quip)
    return score


@job(data="frames")
def select_periodic(candidates: dict, dataset: dict, config: dict, iteration: int) -> dict:
    """Drop broken geometries, then pick the most novel by farthest-point sampling."""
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
    if selection.max_atoms is not None:
        pool = [a for a in pool if len(a) <= selection.max_atoms]
    if not pool:
        raise ValueError(f"iteration {iteration}: no candidate survived the geometry checks "
                         f"({len(non_finite)} non-finite, {len(collapsed)} collapsed, "
                         f"{len(close)} close contacts)")

    chosen = select_diverse(
        pool, n_select=selection.n_select,
        existing=as_atoms(dataset["frames"]["train"]),
        method=selection.method, seed=settings.dataset.seed + iteration,
        r_cut=selection.r_cut, n_bins=selection.n_bins, sigma=selection.sigma,
    )
    return {"iteration": iteration, "n_selected": len(chosen), "n_pool": len(pool),
            "n_non_finite": len(non_finite), "n_collapsed": len(collapsed),
            "n_close_contacts": len(close), "frames": frames_to_payload(chosen)}


@job(data="frames")
def merge_energy_dataset(dataset: dict, harvested: dict, config: dict, iteration: int) -> dict:
    """New frames go to training only, so every iteration is scored on the same test set."""
    train = as_atoms(dataset["frames"]["train"])
    test = as_atoms(dataset["frames"]["test"])
    new = _labelled(as_atoms(harvested.get("frames", [])))
    for frame in new:
        frame.info["iteration"] = iteration
    train = [*train, *new]
    logger.info("iteration %d: +%d frames, %d train / %d test",
                iteration, len(new), len(train), len(test))
    return {"iteration": iteration, "n_added": len(new), "n_train": len(train),
            "n_test": len(test),
            "frames": {"train": frames_to_payload(train), "test": frames_to_payload(test)}}


@job(data="potential")
def export_potential(fit_result: dict, dataset: dict, config: dict, iteration: int) -> dict:
    """The last fit as the turboGAP potential an MD run reads, scored through turboGAP.

    ``potential`` is the whole ``gap_files/`` directory: the energy model with
    the Hirshfeld GP inside its soap_turbo blocks, as ``gap_files/turbogap.gap``.
    """
    from autoplex_soap_turbo.turbogap.potential import GAP_FILES_DIR  # noqa: PLC0415

    settings = _settings(config)
    workdir = Path.cwd() / f"export_iteration_{iteration}"
    payload_to_files(fit_result["potential"], workdir / "potential")
    potential = workdir / "potential" / main_file(fit_result["potential"], ".xml")
    local_properties = {}
    if (fit_result.get("hirshfeld") or {}).get("potential"):
        payload = fit_result["hirshfeld"]["potential"]
        payload_to_files(payload, workdir / "hirshfeld")
        local_properties["hirshfeld_v"] = workdir / "hirshfeld" / main_file(payload, ".xml")
    species = settings.sampling.species_list or settings.species_list
    run_dir = workdir / "score"
    score = score_before_sampling(as_atoms(dataset["frames"]["test"]), potential,
                                  local_properties, species, fit_result, run_dir,
                                  settings.sampling.timeout)
    if score is None:
        from autoplex_soap_turbo.turbogap.potential import build_md_potential  # noqa: PLC0415

        build_md_potential(run_dir, potential, species, local_property_gaps=local_properties,
                           output_name="score_potential.gap")
    gap_dir = run_dir / GAP_FILES_DIR
    (gap_dir / "score_potential.gap").rename(gap_dir / "turbogap.gap")
    files = sorted(p for p in gap_dir.rglob("*") if p.is_file())
    return {"iteration": iteration, "score": score, "species": species,
            "pot_file": f"{GAP_FILES_DIR}/turbogap.gap",
            "potential": files_to_payload(files, root=run_dir)}


@job
def summarise_energy_run(fit_results: list[dict], exported: dict | None = None) -> dict:
    """One row per iteration; the best one by held-out energy RMSE."""
    rows = []
    for result in fit_results:
        test = result.get("test_error") or {}
        rows.append({
            "iteration": result["iteration"],
            "n_train": result["n_train"],
            "test_rmse_energy_meV_per_atom": test.get("rmse_energy_per_atom"),
            "test_rmse_forces_eV_per_A": test.get("rmse_forces"),
            "n_hirshfeld_frames": (result.get("hirshfeld") or {}).get("n_frames"),
        })
    scored = [r for r in rows if r["test_rmse_energy_meV_per_atom"] is not None]
    best = min(scored, key=lambda r: r["test_rmse_energy_meV_per_atom"]) if scored else None
    return {"iterations": rows, "best_iteration": best["iteration"] if best else None,
            "exported_score": (exported or {}).get("score")}


# ---------------------------------------------------------------------- flow --


def _reference_stage(structures, settings: EnergyTrainingConfig, iteration: int):
    """The VASP statics for one batch, pinned to the VASP worker."""
    from autoplex_soap_turbo.vasp.statics import (  # noqa: PLC0415
        VaspStaticSettings,
        vasp_static_calculations,
    )

    label = "seed" if iteration == SEED_PASS else str(iteration)
    static = VaspStaticSettings(
        user_incar_settings=settings.vasp.user_incar_settings,
        user_potcar_settings=settings.vasp.user_potcar_settings,
        hirshfeld=settings.hirshfeld.enabled,
        vdw_radius=settings.hirshfeld.vdw_radius,
        resource_tiers=settings.vasp.resource_tiers,
        worker=settings.vasp.worker,
        exec_config=settings.vasp.exec_config,
        batch_resources=settings.vasp.resources,
        name_prefix=f"{settings.name} vasp {label}",
        input_set=settings.vasp.input_set,
    )
    calculation = vasp_static_calculations(structures, settings=static.as_dict(),
                                           require_all=settings.vasp.require_all)
    calculation.name = f"{settings.name}: vasp {label}"
    apply_worker(calculation, settings.vasp, propagate=not settings.vasp.resource_tiers)
    return calculation


def read_seed(settings: EnergyTrainingConfig) -> list:
    """The seed frames, checked to be periodic cells."""
    frames = read_dataset(settings.resolve(settings.dataset.initial))
    if settings.dataset.max_initial_frames is not None:
        frames = frames[: settings.dataset.max_initial_frames]
    for index, frame in enumerate(frames):
        if not np.all(frame.pbc) or frame.cell.rank < 3:
            raise ConfigError(f"seed frame {index} is not a periodic cell; this workflow "
                              "trains periodic potentials")
    return frames


@job(data="frames")
def load_seed(path: str, max_frames: int | None = None) -> dict:
    """The seed frames, read on the machine that holds the file."""
    frames = read_dataset(path)
    if max_frames is not None:
        frames = frames[:max_frames]
    return {"n_frames": len(frames), "frames": frames_to_payload(frames)}


@job(data="frames")
def pick_hirshfeld_seed(seed, config: dict) -> dict:
    """:func:`hirshfeld_seed_frames` as a job, for a seed that travels by reference."""
    chosen = hirshfeld_seed_frames(as_atoms(seed), _settings(config))
    return {"n_frames": len(chosen), "n_atoms": sum(len(f) for f in chosen),
            "frames": frames_to_payload(chosen)}


def needs_hirshfeld_relabel(seed: list, settings: EnergyTrainingConfig) -> bool:
    """Whether some seed frames must go to VASP for volumes; cheap, unlike the pick."""
    options = settings.hirshfeld
    if not (options.enabled and options.seed_frames and _labelled(seed)):
        return False
    if any(HIRSHFELD_KEY in f.arrays for f in seed):
        return False
    present = {str(f.info.get("config_type")) for f in seed}
    missing = sorted(set(options.seed_frames) - present)
    if missing:
        raise ConfigError(f"hirshfeld.seed_frames names config types the seed lacks: {missing}")
    return True


def hirshfeld_seed_frames(seed: list, settings: EnergyTrainingConfig) -> list:
    """Unlabelled copies of the seed frames to relabel for Hirshfeld volumes.

    ``hirshfeld.seed_frames`` frames per config type, farthest-point within the
    type; each carries ``seed_index`` back to its seed frame. Empty when the run
    has no Hirshfeld model or the seed already carries volumes.
    """
    from autoplex_soap_turbo.data.selection import select_diverse  # noqa: PLC0415

    options = settings.hirshfeld
    if not needs_hirshfeld_relabel(seed, settings):
        return []
    by_type: dict[str, list] = {}
    for index, frame in enumerate(seed):
        config_type = str(frame.info.get("config_type"))
        if config_type not in options.seed_frames:
            continue
        copy = frame.copy()
        copy.calc = None
        strip_reference_labels(copy)
        copy.info[SEED_INDEX] = index
        by_type.setdefault(config_type, []).append(copy)
    chosen = []
    for config_type, count in options.seed_frames.items():
        chosen += select_diverse(by_type[config_type], count, method="fps",
                                 seed=settings.dataset.seed, r_cut=settings.selection.r_cut,
                                 n_bins=settings.selection.n_bins,
                                 sigma=settings.selection.sigma)
    return chosen


def iterative_energy_training(settings: EnergyTrainingConfig) -> Flow:
    """fit -> sample -> select -> VASP -> merge, ``iterations`` times; the last only fits."""
    settings.inline()
    config = settings.as_dict()
    seed = read_seed(settings)

    jobs = []
    load_worker = settings.dataset.load_worker
    if load_worker:
        load = load_seed(str(settings.resolve(settings.dataset.initial)),
                         settings.dataset.max_initial_frames)
        load.name = f"{settings.name}: load seed"
        apply_worker(load, WorkerSettings(worker=load_worker))
        jobs.append(load)
        seed_ref = load.output["frames"]
    else:
        seed_ref = frames_to_payload(seed)

    relabel = None
    if needs_hirshfeld_relabel(seed, settings):
        if load_worker:
            pick = pick_hirshfeld_seed(seed_ref, config)
            pick.name = f"{settings.name}: pick hirshfeld seed"
            apply_worker(pick, WorkerSettings(worker=load_worker))
            jobs.append(pick)
            relabel = pick.output["frames"]
        else:
            relabel = frames_to_payload(hirshfeld_seed_frames(seed, settings))

    if relabel is not None:
        reference = _reference_stage(relabel, settings, SEED_PASS)
        jobs.append(reference)
        prepare = prepare_energy_dataset(seed_ref, config, hirshfeld_harvest=reference.output)
    elif _labelled(seed):
        prepare = prepare_energy_dataset(seed_ref, config)
    else:
        reference = _reference_stage(frames_to_payload(seed), settings, SEED_PASS)
        jobs.append(reference)
        prepare = prepare_energy_dataset(None, config, harvested=reference.output)
    prepare.name = f"{settings.name}: prepare dataset"
    jobs.append(prepare)

    dataset_ref = prepare.output
    fits = []
    for iteration in range(settings.iterations):
        fit = fit_potential(dataset_ref, config, iteration)
        fit.name = f"{settings.name}: fit {iteration}"
        apply_worker(fit, settings.fit)
        jobs.append(fit)
        fits.append(fit.output)
        if iteration == settings.iterations - 1:
            break

        sample = sample_periodic(dataset_ref, fit.output, config, iteration)
        sample.name = f"{settings.name}: sample {iteration}"
        apply_worker(sample, settings.sampling)
        select = select_periodic(sample.output, dataset_ref, config, iteration)
        select.name = f"{settings.name}: select {iteration}"
        reference = _reference_stage(select.output, settings, iteration)
        merge = merge_energy_dataset(dataset_ref, reference.output, config, iteration)
        merge.name = f"{settings.name}: merge {iteration}"
        jobs += [sample, select, reference, merge]
        dataset_ref = merge.output

    export = export_potential(fit.output, dataset_ref, config, settings.iterations - 1)
    export.name = f"{settings.name}: export"
    apply_worker(export, settings.sampling)
    summary = summarise_energy_run(fits, export.output)
    summary.name = f"{settings.name}: summary"
    jobs += [export, summary]
    return Flow(jobs, output=summary.output, name=settings.name)


def describe(flow, settings: EnergyTrainingConfig) -> None:
    from autoplex_soap_turbo.runner import _print_jobs  # noqa: PLC0415

    seed = read_seed(settings)
    print(f"\nflow: {flow.name}")
    print(f"  species        : {', '.join(settings.species_list)}")
    print(f"  seed           : {len(seed)} cells from {settings.resolve(settings.dataset.initial)}"
          f"{'' if _labelled(seed) else ' (unlabelled: VASP runs on them first)'}")
    print(f"  iterations     : {settings.iterations}")
    print(f"  sampling       : {settings.sampling.method}, "
          f"{settings.sampling.n_candidates} candidates")
    print(f"  new frames/iter: {settings.selection.n_select}")
    if settings.hirshfeld.enabled:
        relabel = (sum(settings.hirshfeld.seed_frames.values())
                   if needs_hirshfeld_relabel(seed, settings) else 0)
        print(f"  hirshfeld      : GAP on soap_turbo, zeta {settings.hirshfeld.zeta}, "
              f"n_sparse {settings.hirshfeld.n_sparse}; up to {relabel} seed frames "
              "relabelled by VASP, picked by FPS in a job")
        vdw = settings.sampling.md.get("vdw_type", "none")
        print(f"  sampler vdW    : vdw_type {vdw}")
    print(f"  random seed    : {settings.dataset.seed}")
    print("\n  jobs:")
    _print_jobs(flow.jobs)
    print()


def _stub():
    from autoplex_soap_turbo.stubs import stubbed_energy_stages  # noqa: PLC0415

    return stubbed_energy_stages()


def workflow():
    """The front end's description of this flow; see :class:`runner.Workflow`."""
    from autoplex_soap_turbo.runner import Workflow  # noqa: PLC0415

    return Workflow(load=EnergyTrainingConfig.from_file, build=iterative_energy_training,
                    describe=describe, stub=_stub)
