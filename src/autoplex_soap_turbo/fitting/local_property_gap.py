"""Fit a per-atom property -- a Hirshfeld volume or an MBD-NL ratio -- with ``gap_fit``.

turboGAP evaluates such a model inside the energy model's soap_turbo blocks:
the property is a second GP over the *same* descriptor, with its own sparse
set, alphas, zeta, delta and baseline. So the fit here reuses the energy
model's soap_turbo strings and changes only what turboGAP lets differ.

gap_fit fits a local property directly, one target per atom
(``local_property_parameter_name``). quip cannot predict one, so the model is
scored through turboGAP (:mod:`autoplex_soap_turbo.turbogap.predict`).
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms

from autoplex_soap_turbo.data.dataset import write_dataset
from autoplex_soap_turbo.fitting.descriptors import descriptor_strings
from autoplex_soap_turbo.fitting.dipole_gap import NOT_FITTED, _bool_flag, run_gap_fit

logger = logging.getLogger(__name__)

#: Per-atom DFT Hirshfeld volume ratio V_eff/V_free, as VASP's RELVOL.
HIRSHFELD_KEY = "REF_hirshfeld_v"

#: turboGAP's name for it; the name switches on the vdW machinery.
HIRSHFELD_LABEL = "hirshfeld_v"

#: soap_turbo keys the local-property GP may set differently from the energy GP.
OWN_KEYS = ("zeta", "delta", "n_sparse", "config_type_n_sparse")


@dataclass
class LocalPropertyFitConfig:
    """What the local-property fit needs beyond the energy model's descriptor.

    ``local_property0`` is the per-species baseline the GP is a correction to;
    None takes each species' mean over the training labels. ``sigma`` is the
    expected error of one atom's value, in the property's own units.
    """

    property_key: str = HIRSHFELD_KEY
    zeta: float = 4.0
    delta: float = 0.1
    n_sparse: int = 1000
    sigma: float = 0.001
    local_property0: dict[str, float] | None = None
    sparse_jitter: float = 1.0e-8
    openmp_chunk_size: int = 100
    extra: dict[str, str] = field(default_factory=dict)


def species_means(frames: list[Atoms], key: str, species_list: list[str]) -> dict[str, float]:
    """Mean of a per-atom array for each species; refuses a species with no value."""
    values = {s: [] for s in species_list}
    for frame in frames:
        for symbol, value in zip(frame.get_chemical_symbols(), frame.arrays[key], strict=True):
            values[symbol].append(float(value))
    missing = [s for s, v in values.items() if not v]
    if missing:
        raise ValueError(f"no '{key}' value for {missing}: the GP of that species would be empty")
    return {s: float(np.mean(v)) for s, v in values.items()}


def local_property_hyperparameters(hyperparameters, config: LocalPropertyFitConfig) -> dict:
    """The energy model's soap_turbo only, with the GP's own zeta, delta and n_sparse."""
    params = (hyperparameters.model_dump(by_alias=True)
              if hasattr(hyperparameters, "model_dump") else dict(hyperparameters))
    soap = dict(params["soap_turbo"])
    soap.pop("config_type_n_sparse", None)
    soap.update(zeta=config.zeta, delta=config.delta, n_sparse=config.n_sparse)
    general = dict.fromkeys(params.get("general", {}), False)
    general["soap_turbo"] = True
    return {"general": general, "soap_turbo": soap}


def labelled_frames(frames: list[Atoms], key: str) -> list[Atoms]:
    """Frames carrying the property, stripped to geometry and the target."""
    out = []
    for frame in frames:
        if key not in frame.arrays:
            continue
        bare = Atoms(frame.get_chemical_symbols(), positions=frame.positions,
                     cell=frame.cell, pbc=frame.pbc)
        bare.arrays[key] = np.asarray(frame.arrays[key], dtype=float)
        if "config_type" in frame.info:
            bare.info["config_type"] = frame.info["config_type"]
        out.append(bare)
    return out


def _set_field(descriptor: str, key: str, value) -> str:
    pattern = rf"(?<![\w]){key}=\S+"
    if re.search(pattern, descriptor):
        return re.sub(pattern, f"{key}={value}", descriptor)
    return f"{descriptor} {key}={value}"


def descriptors_from_gap_xml(gap_xml: str | Path, config: LocalPropertyFitConfig) -> list[str]:
    """The energy model's own soap_turbo descriptor strings, with the GP's zeta, delta, n_sparse.

    For a model fitted elsewhere, or by hand: the strings gap_fit recorded are
    the descriptor turboGAP will evaluate the property on, so nothing has to be
    re-derived from a hyperparameter file.
    """
    descriptors = []
    for coords in ET.parse(gap_xml).getroot().iter("gpCoordinates"):
        node = coords.find("descriptor")
        text = " ".join((node.text or "").split()) if node is not None else ""
        if not text.startswith("soap_turbo"):
            continue
        text = re.sub(r"\s*config_type_n_sparse=\{[^}]*\}", "", text)
        for key, value in (("zeta", f"{config.zeta:g}"), ("delta", f"{config.delta:g}"),
                           ("n_sparse", config.n_sparse)):
            text = _set_field(text, key, value)
        # The XML holds the string after gap_fit took one level of braces off;
        # inside gap={...} a list value needs two.
        descriptors.append(text.replace("{", "{{").replace("}", "}}"))
    if not descriptors:
        raise ValueError(f"{gap_xml} has no soap_turbo GP to take the descriptor from")
    return descriptors


def build_local_property_gap_parameters(
    hyperparameters,
    species_list: list[str],
    train_file: str | Path,
    gap_file: str | Path,
    local_property0: dict[str, float],
    config: LocalPropertyFitConfig,
    descriptors: list[str] | None = None,
) -> list[str]:
    """The ``gap_fit`` argument list for a local-property model.

    ``descriptors`` (:func:`descriptors_from_gap_xml`) replaces the ones built
    from ``hyperparameters``.
    """
    if descriptors is None:
        descriptors = descriptor_strings(
            local_property_hyperparameters(hyperparameters, config), species_list)
    baseline = ":".join(f"{s}:{local_property0[s]:.8g}" for s in species_list)
    zeros = ":".join(f"{s}:0" for s in species_list)
    arguments = [
        f"atoms_filename={train_file}",
        f"gap={{{' :'.join(descriptors)}}}",
        "default_sigma={0.001 0.1 0.1 0.1}",
        f"default_local_property_sigma={config.sigma:g}",
        f"local_property_parameter_name={config.property_key}",
        f"local_property0={{{baseline}}}",
        f"energy_parameter_name={NOT_FITTED}",
        f"force_parameter_name={NOT_FITTED}",
        f"virial_parameter_name={NOT_FITTED}",
        f"e0={{{zeros}}}",
        f"sparse_jitter={config.sparse_jitter:g}",
        f"do_copy_at_file={_bool_flag(False)}",
        f"sparse_separate_file={_bool_flag(True)}",
        f"openmp_chunk_size={config.openmp_chunk_size}",
        f"gp_file={gap_file}",
    ]
    arguments += [f"{key}={value}" for key, value in config.extra.items()]
    return arguments


def fit_local_property_gap(
    frames: list[Atoms],
    species_list: list[str],
    hyperparameters,
    output_dir: str | Path,
    config: LocalPropertyFitConfig | None = None,
    num_processes: int = 1,
    mpi_ranks: int | None = None,
    gap_file_name: str = "hirshfeld.xml",
    descriptors: list[str] | None = None,
) -> dict:
    """Fit the local property on every frame that carries it."""
    config = config or LocalPropertyFitConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = labelled_frames(frames, config.property_key)
    if not train:
        raise ValueError(f"no frame carries '{config.property_key}'")
    baseline = config.local_property0 or species_means(train, config.property_key, species_list)
    train_file = write_dataset(output_dir / "train_local_property.extxyz", train).resolve()

    arguments = build_local_property_gap_parameters(
        hyperparameters, species_list, train_file, gap_file_name, baseline, config,
        descriptors=descriptors)
    gap_path = run_gap_fit(arguments, num_processes=num_processes, workdir=output_dir,
                           mpi_ranks=mpi_ranks)
    n_atoms = sum(len(f) for f in train)
    logger.info("local property %s: %d frames, %d atoms, baseline %s",
                config.property_key, len(train), n_atoms, baseline)
    return {
        "gap_file": str(gap_path),
        "command": "gap_fit " + " ".join(arguments),
        "local_property0": baseline,
        "n_frames": len(train),
        "n_atoms": n_atoms,
    }
