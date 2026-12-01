"""Score an energy model and its local properties through turboGAP.

The fit scores its energies with quip, on the XML. Production runs the
converted ``.gap`` in turboGAP, and a local property cannot be predicted by quip
at all. So before a potential drives sampling it is evaluated here, on the
held-out frames, the way the sampler will evaluate it -- and its energy error
is held against quip's: the two run the same descriptor code only if gap_fit
was linked against turboGAP's soap_turbo, and a mismatch shows up as a gap.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from ase import Atoms

from autoplex_soap_turbo.data.dataset import read_dataset, write_dataset
from autoplex_soap_turbo.fitting.energy_gap import ENERGY_KEY, energy_force_errors
from autoplex_soap_turbo.turbogap.potential import build_md_potential
from autoplex_soap_turbo.turbogap.predict import TurbogapPredictSettings, run_turbogap_predict

logger = logging.getLogger(__name__)

#: Reference key of a local property, from its turboGAP label.
REFERENCE_PREFIX = "REF_"

#: turboGAP's energy RMSE may exceed quip's by this factor plus this many
#: meV/atom before the two are taken to be running different descriptors.
QUIP_AGREEMENT_FACTOR = 1.5
QUIP_AGREEMENT_SLACK_MEV = 0.5


def score_keywords() -> dict:
    """turboGAP predict keywords.

    No ``n_local_properties``: turboGAP writes every local property the
    potential carries, and naming them in the input allocates
    ``write_local_properties`` a second time, which aborts the run
    (turbogap_setup.f90, master 3053b2c).
    """
    return {"do_forces": ".true."}


def local_property_errors(reference: list[Atoms], predicted: list[Atoms], label: str) -> dict:
    """RMSE and MAE of a per-atom property, overall and per species."""
    key = REFERENCE_PREFIX + label
    residuals: dict[str, list[float]] = {}
    for ref, pred in zip(reference, predicted, strict=True):
        if key not in ref.arrays:
            continue
        if label not in pred.arrays:
            raise RuntimeError(f"turboGAP wrote no '{label}' array; the property did not "
                               "make it into the potential it loaded")
        delta = np.asarray(pred.arrays[label], float) - np.asarray(ref.arrays[key], float)
        for symbol, value in zip(ref.get_chemical_symbols(), delta, strict=True):
            residuals.setdefault(symbol, []).append(float(value))
    if not residuals:
        return {"n_atoms": 0}
    every = np.concatenate([np.asarray(v) for v in residuals.values()])
    return {
        "n_atoms": int(every.size),
        "rmse": float(np.sqrt(np.mean(every ** 2))),
        "mae": float(np.mean(np.abs(every))),
        "max_abs": float(np.max(np.abs(every))),
        "rmse_by_species": {s: float(np.sqrt(np.mean(np.square(v)))) for s, v in residuals.items()},
    }


def check_agrees_with_quip(turbogap_rmse: float, quip_rmse: float | None) -> None:
    """Refuse a converted potential whose energies disagree with the fit's own."""
    if quip_rmse is None:
        return
    limit = QUIP_AGREEMENT_FACTOR * quip_rmse + QUIP_AGREEMENT_SLACK_MEV
    if turbogap_rmse > limit:
        raise RuntimeError(
            f"turboGAP's held-out energy RMSE is {turbogap_rmse:.2f} meV/atom against quip's "
            f"{quip_rmse:.2f} for the same potential. They are evaluating different "
            "descriptors: was gap_fit linked against the soap_turbo turboGAP pins?")


def score_with_turbogap(
    frames: list[Atoms],
    energy_xml: str | Path,
    species_list: list[str],
    directory: str | Path,
    local_property_files: dict[str, str | Path] | None = None,
    executable: str | None = None,
    timeout: int | None = None,
    group_key: str | None = None,
) -> dict:
    """Energies, forces and local properties of ``frames`` as turboGAP predicts them.

    With ``group_key``, the local-property errors are also given per value of
    that ``info`` key (frames without it are grouped as ``none``).
    """
    from autoplex.fitting.common.turbogap import write_turbogap_input  # noqa: PLC0415

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    local_property_files = dict(local_property_files or {})
    built = build_md_potential(directory, energy_xml, species_list,
                               local_property_gaps=local_property_files,
                               output_name="score_potential.gap")

    geometry = [Atoms(f.get_chemical_symbols(), positions=f.positions, cell=f.cell, pbc=True)
                for f in frames]
    write_dataset(directory / "atoms.xyz", geometry)
    write_turbogap_input(directory=directory, potential_file=built["potential_file"],
                         species_list=species_list, atoms_file="atoms.xyz",
                         isolated_atom_energies=built["isolated_atom_energies"],
                         extra_keywords=score_keywords())
    output = run_turbogap_predict(directory, TurbogapPredictSettings(
        species_list=species_list, executable=executable, timeout=timeout))

    predicted = read_dataset(output)
    if len(predicted) != len(frames):
        raise RuntimeError(f"turboGAP predict returned {len(predicted)} frames for {len(frames)}")
    result = {
        "n_frames": len(frames),
        # Local-property data (MBD-NL ratios) may carry no energies at all.
        "energy_forces": (energy_force_errors(frames, predicted)
                          if any(ENERGY_KEY in f.info for f in frames) else None),
        "local_properties": {label: local_property_errors(frames, predicted, label)
                             for label in local_property_files},
        "local_property_blocks": built["local_property_blocks"],
    }
    if group_key is not None:
        groups: dict[str, list[int]] = {}
        for index, frame in enumerate(frames):
            groups.setdefault(str(frame.info.get(group_key, "none")), []).append(index)
        result["local_properties_by_group"] = {
            group: {label: local_property_errors([frames[i] for i in members],
                                                 [predicted[i] for i in members], label)
                    for label in local_property_files}
            for group, members in sorted(groups.items())}
    logger.info("turboGAP scoring: %s", result)
    return result
