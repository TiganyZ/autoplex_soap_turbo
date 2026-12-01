"""Build the turboGAP potential file that an MD sampling run reads.

turboGAP takes one potential file, and that file is a sequence of
``gap_beg ... gap_end`` blocks. A dipole model is a *separate GAP* whose blocks
carry ``dipole_model = .true.``: turboGAP then treats the fitted scalar not as
an energy but as a potential whose gradient with respect to the central atom's
own position is the local dipole, and keeps it out of the energy, force and
virial totals.

So driving MD with an energy model while predicting dipoles along the way means
concatenating two converted potentials into one file. That is what this module
does, and it is fiddly in exactly one way: turboGAP's converter names its
outputs after the descriptor type (``alphas_soap_turbo_1.dat`` and so on), so
two models converted into the same directory overwrite each other's files. Each
model therefore gets a subdirectory, and the paths inside its blocks are
rewritten to match.

The layout this produces is the one a working hand-built example uses::

    gap_files/
      energy/   energy.gap, alphas_*.dat, *.sparseX.*
      dipole/   dipole.gap, alphas_*.dat, *.sparseX.*
      combined.gap
"""

from __future__ import annotations

import logging
import re
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

from ase.data import chemical_symbols

logger = logging.getLogger(__name__)

#: The flag that turns a soap_turbo block into a dipole model.
DIPOLE_MODEL_FLAG = "dipole_model = .true."

#: Directory turboGAP potential files are referenced under, relative to the run
#: directory. The converter hardcodes it into the paths it writes.
GAP_FILES_DIR = "gap_files"

#: Keys inside a block whose values are paths needing rewriting.
_PATH_KEYS = (
    "desc_sparse", "alphas_sparse", "file_compress_soap", "file_alphas",
    # The core repulsion's spline. Absent from this list, an adopted potential
    # keeps pointing at the directory it was converted in and turboGAP dies in
    # Fortran with a backtrace and no file name.
    "core_pot_file",
    # A local property -- Hirshfeld volumes, for Tkatchenko-Scheffler
    # dispersion -- is a second GP inside the same soap_turbo block, with its
    # own sparse set and its own alphas. Missing from this list, an adopted
    # potential loads its energy model from the new subdirectory and then looks
    # for its Hirshfeld files where the ORIGINAL lived, so a potential that has
    # been moved works for everything except the term the move was made for.
    "local_property_qs", "local_property_alphas",
)


def is_turbogap_format(path: str | Path) -> bool:
    """Whether this is already a turboGAP potential rather than a GAP XML.

    A turboGAP ``.gap`` opens with a ``gap_beg`` block; a QUIP XML opens with
    ``<``. Cheap to tell apart, and worth telling apart: converting an XML loses
    anything the converter cannot represent, and an already-converted potential
    has kept it.
    """
    with Path(path).open() as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            return stripped.startswith("gap_beg")
    return False


def declared_species(potential: str | Path) -> list[str]:
    """The species a turboGAP potential says it was built for, in its own order.

    Read from the ``species = ...`` line of a ``soap_turbo`` block. The order is
    the point, not just the membership: turboGAP resolves a block's
    ``central_species = N`` against the *input file's* species list by position,
    so the two lists have to agree element for element.

    Returns an empty list for a potential that declares none, which is not an
    error -- a pure two-body potential has ``species1``/``species2`` per block
    and no positional index to get wrong.
    """
    species: list[str] = []
    for line in Path(potential).read_text(errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("species ") or stripped.startswith("species="):
            _, _, value = stripped.partition("=")
            found = value.split()
            if found and not species:
                species = found
    return species


def check_species_match(potential: str | Path, species_list: Sequence[str]) -> None:
    """Refuse a species list that does not match what the potential declares.

    turboGAP maps each ``soap_turbo`` block's ``central_species = N`` onto the
    Nth entry of the species list in the *input file*. If those lists differ,
    every block is evaluated against the wrong element and nothing says so: the
    run starts, the forces are wrong, and the dynamics diverge somewhere in the
    middle with no message naming the cause.

    That is not hypothetical. A CHO potential declaring ``species = H C O`` was
    run with ``species = H O``, so its ``central_species = 2`` block -- carbon's
    -- was applied to oxygen. Gradient descent still reduced the energy
    monotonically, because it was faithfully minimising the wrong potential; the
    dynamics then went to NaN at step 500 with the total energy frozen at a
    value that is not an energy. It cost two runs to notice, and only because
    the second failed the same way as the first.
    """
    declared = declared_species(potential)
    if not declared:
        return
    if list(species_list) != declared:
        raise ValueError(
            f"{Path(potential).name} was built for species {declared}, but this "
            f"run declares {list(species_list)}. turboGAP matches a descriptor's "
            "central_species to the species list by position, so these must be "
            "the same list in the same order -- include every species the "
            "potential names, even ones the structure does not contain."
        )


def adopt_turbogap_potential(potential: str | Path, run_dir: str | Path, name: str) -> Path:
    """Copy an already-converted potential and its data files into ``run_dir``.

    The alternative -- re-converting the XML it came from -- is lossy. GAP
    stores its core repulsion as a spline in a separate file rather than as a
    sparse GP, so ``core_pot`` descriptors carry an empty sparse set;
    ``convert_gap_to_turbogap`` strips those, because turboGAP aborts on a
    descriptor with no sparse points. The rebuilt potential is then missing its
    short-range repulsive wall, and the LiF core_pot spline says that wall is
    worth 836 eV at 0.1 A. Without it a geometry optimiser walks straight
    through where an atom should not be.

    A potential that was converted once, with its ``core_pot_*.dat`` beside it,
    has all of that. So it is copied, not rebuilt.
    """
    potential = Path(potential).resolve()
    target = Path(run_dir) / GAP_FILES_DIR / name
    target.mkdir(parents=True, exist_ok=True)

    # Everything beside it, without exception. The turboGAP potential references
    # the sparseX files directly -- they are its descriptors, not leftovers from
    # the conversion -- so excluding them leaves a potential that names files
    # which are not there.
    for entry in potential.parent.iterdir():
        if entry.is_file():
            shutil.copy(entry, target / entry.name)

    adopted = target / f"{name}.gap"
    if potential.name != adopted.name:
        shutil.copy(potential, adopted)
        # The copy under its original name would otherwise sit beside this one,
        # unrewritten, for the next reader to pick up by mistake.
        (target / potential.name).unlink(missing_ok=True)

    # The potential names its data files as `gap_files/x.dat`, resolved by
    # turboGAP against the run directory; after this copy they are one level
    # deeper.
    _rewrite_paths(adopted, f"{GAP_FILES_DIR}/{name}/")
    logger.info("adopted %s as %s (no reconversion)", potential.name, adopted)
    return adopted


#: ``key = ""value""`` -- a quoted string that has been quoted twice.
_DOUBLE_QUOTED = re.compile(r'^(\s*\w+\s*=\s*)""([^"]*)""(\s*)$')


def normalise_quoting(potential: str | Path) -> int:
    """Collapse doubled quotes in a converted potential, returning how many.

    A ``gap_fit`` descriptor string carries its string options already quoted --
    ``compress_mode="trivial"`` -- and the converter quotes the value it reads
    a second time, emitting ``compress_mode = ""trivial""``. turboGAP does not
    parse that, and what it says is not that the value is malformed but that the
    keyword is *missing*:

        ERROR: you're trying to use compression but neither a file_compress_soap
        nor compress_mode are defined!

    which sends the reader looking for an absent line rather than at the one
    that is there. It then exits **0**, having written no trajectory.

    Only the energy model in a pair is usually hand-checked, so this shows up on
    the dipole model, whose blocks are the ones that came from this campaign's
    own ``gap_fit`` invocation.
    """
    path = Path(potential)
    lines = path.read_text(errors="replace").splitlines(keepends=True)
    fixed = 0
    for index, line in enumerate(lines):
        match = _DOUBLE_QUOTED.match(line.rstrip("\n"))
        if match:
            prefix, value, trailing = match.groups()
            lines[index] = f'{prefix}"{value}"{trailing}\n'
            fixed += 1
    if fixed:
        path.write_text("".join(lines))
        logger.info("normalised %d doubly-quoted value(s) in %s", fixed, path.name)
    return fixed


def drop_empty_sparse_blocks(potential: Path, root: Path) -> list[str]:
    """Remove blocks whose sparse set is empty, in place; returns their types.

    turboGAP divides by a block's sparse count while reading it, so an empty
    one aborts the run. autoplex's own version also drops every core_pot block,
    which has a spline and no sparse set at all, and with it the short-range
    repulsion; this keeps any block that names no ``alphas_sparse``. ``root``
    is the directory the block's paths are relative to.
    """
    text = potential.read_text()
    blocks = re.findall(r"gap_beg .*?gap_end\n", text, flags=re.DOTALL)
    kept, dropped = [], []
    for block in blocks:
        match = re.search(r'alphas_sparse\s*=\s*"(.*?)"', block)
        alphas = root / match.group(1) if match else None
        if alphas is not None and not any(line.strip() for line in alphas.read_text().splitlines()):
            dropped.append(block.split()[1])
        else:
            kept.append(block)
    if dropped:
        potential.write_text("\n".join(kept))
    return dropped


def convert_potential(
    gap_xml: str | Path,
    species_list: list[str],
    run_dir: str | Path,
    name: str,
) -> Path:
    """Convert one GAP XML into ``<run_dir>/gap_files/<name>/``.

    Returns the path of the converted ``.gap`` file. Its internal references are
    rewritten to point into the subdirectory, so several converted potentials
    can coexist under one ``gap_files/``.
    """
    from autoplex.fitting.common.turbogap import convert_gap_to_turbogap  # noqa: PLC0415

    from autoplex_soap_turbo.fitting.dipole_gap import compress_files  # noqa: PLC0415

    gap_xml = Path(gap_xml).resolve()
    run_dir = Path(run_dir)
    staging = run_dir / f".convert_{name}"
    staging.mkdir(parents=True, exist_ok=True)
    # The converter copies compress_file from its working directory.
    for path in compress_files(gap_xml):
        shutil.copy(path, staging / path.name)

    conversion = convert_gap_to_turbogap(
        gap_xml_path=gap_xml,
        species_list=species_list,
        output_dir=staging,
        potential_name=f"{name}.gap",
        remove_empty_descriptors=False,
    )
    conversion["dropped_descriptors"] = drop_empty_sparse_blocks(
        Path(conversion["potential_file"]), staging)
    if conversion.get("dropped_descriptors"):
        logger.info(
            "dropped %d empty descriptor(s) from %s: %s",
            len(conversion["dropped_descriptors"]),
            name,
            ", ".join(conversion["dropped_descriptors"]),
        )

    # Move the converter's gap_files/ contents into this model's subdirectory.
    target = run_dir / GAP_FILES_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    for entry in Path(conversion["gap_files_dir"]).iterdir():
        destination = target / entry.name
        if destination.exists():
            destination.unlink()
        shutil.move(str(entry), destination)
    shutil.rmtree(staging, ignore_errors=True)

    potential = target / f"{name}.gap"
    _rewrite_paths(potential, f"{GAP_FILES_DIR}/{name}/")
    # After the paths are rewritten and before anything reads the file. The
    # converter re-quotes values that arrived already quoted from the gap_fit
    # args string, and turboGAP reports the result as a *missing* keyword
    # rather than a malformed one, then exits 0 having written no trajectory.
    normalise_quoting(potential)
    logger.info("converted %s to %s", gap_xml.name, potential)
    return potential, list(conversion.get("dropped_descriptors") or [])


def _rewrite_paths(potential: Path, prefix: str) -> None:
    """Point a converted potential's file references at its subdirectory.

    The converter writes ``gap_files/x.dat``; after the move the file is at
    ``gap_files/<name>/x.dat``, and turboGAP resolves these relative to the run
    directory rather than to the potential file.
    """
    text = potential.read_text()

    def replace(match: re.Match) -> str:
        key, path = match.group("key"), match.group("path")
        # A local-property key holds one path per property, space-separated
        # inside the one pair of quotes, so this rewrites each of them.
        rewritten = " ".join(prefix + part.rsplit("/", 1)[-1]
                             for part in path.split())
        return f'{key} = "{rewritten}"'

    pattern = re.compile(
        r'(?P<key>' + "|".join(_PATH_KEYS) + r')\s*=\s*"(?P<path>[^"]+)"'
    )
    potential.write_text(pattern.sub(replace, text))


def mark_as_dipole_model(potential: Path) -> int:
    """Add ``dipole_model = .true.`` to every block of a potential.

    Returns the number of blocks marked. A dipole GAP fitted through this repo
    has one soap_turbo block per central species, so for water that is two.
    turboGAP honours the flag only in soap_turbo blocks, so any other block
    would be summed into the energy; such a file is refused.
    """
    text = potential.read_text()
    if DIPOLE_MODEL_FLAG in text:
        return text.count(DIPOLE_MODEL_FLAG)

    lines = text.splitlines()
    others = sorted({
        line.split()[1] for line in lines
        if line.split()[:1] == ["gap_beg"] and len(line.split()) > 1
        and line.split()[1] != "soap_turbo"
    })
    if others:
        raise ValueError(
            f"{potential.name} has {', '.join(others)} block(s); turboGAP reads "
            "dipole_model only in soap_turbo blocks, so these would add to the "
            "energy. Fit the dipole model with soap_turbo alone."
        )

    marked, output = 0, []
    for line in lines:
        if line.strip() == "gap_end":
            output.append(DIPOLE_MODEL_FLAG)
            marked += 1
        output.append(line)

    if marked == 0:
        raise ValueError(
            f"{potential.name} has no 'gap_end' line, so no block could be marked "
            "as a dipole model. This does not look like a turboGAP potential file."
        )

    potential.write_text("\n".join(output) + "\n")
    logger.info("marked %d block(s) in %s as dipole models", marked, potential.name)
    return marked


def combine_potentials(
    potentials: list[Path], output: str | Path, header: str | None = None
) -> Path:
    """Concatenate converted potentials into the single file turboGAP reads.

    Order matters only for legibility: turboGAP sums the energy contributions of
    every block that is not a dipole model, and takes the dipole from those that
    are.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    parts = []
    if header:
        parts.append("\n".join(f"! {line}" for line in header.splitlines()) + "\n")
    for potential in potentials:
        parts.append(f"! ---- from {potential.name} ----\n")
        parts.append(potential.read_text().rstrip() + "\n\n")

    output.write_text("".join(parts))
    logger.info(
        "combined %d potential(s) into %s", len(potentials), output
    )
    return output


#: Descriptor keys a local-property GP may set differently from the energy GP
#: it shares a soap_turbo block with. Any other difference means the property
#: is evaluated on a descriptor it was not fitted on.
LOCAL_PROPERTY_OWN_KEYS = frozenset(
    {"n_sparse", "config_type_n_sparse", "zeta", "delta", "sparse_method",
     "covariance_type", "f0", "add_species"})


def _descriptor_fields(text: str) -> dict[str, str]:
    """``key=value`` pairs of a QUIP descriptor string, braced values kept whole."""
    return dict(re.findall(r"(\w+)=(\{[^}]*\}|\S+)", text))


def soap_turbo_gps(gap_xml: str | Path) -> dict[int, dict]:
    """Each soap_turbo GP of a GAP XML by central index: fields, sparse file, alphas."""
    gps = {}
    for coords in ET.parse(gap_xml).getroot().iter("gpCoordinates"):
        descriptor = coords.find("descriptor")
        text = (descriptor.text or "").strip() if descriptor is not None else ""
        if not text.startswith("soap_turbo"):
            continue
        fields = _descriptor_fields(text)
        gps[int(fields.get("central_index", 1))] = {
            "fields": fields,
            "sparse_file": coords.get("sparseX_filename"),
            "alphas": [float(s.get("alpha")) for s in coords.iter("sparseX")],
        }
    return gps


def local_property_baseline(gap_xml: str | Path) -> dict[str, float]:
    """``local_property0`` from the fit's command line, as {symbol: value}."""
    match = re.search(r"local_property0=\{([^}]*)\}", Path(gap_xml).read_text(errors="replace"))
    if match is None:
        raise ValueError(f"{Path(gap_xml).name} records no local_property0; "
                         "is it a local-property fit?")
    parts = match.group(1).replace(":", " ").split()
    return {parts[i]: float(parts[i + 1]) for i in range(0, len(parts), 2)}


def _species_of(fields: dict, index: int) -> str:
    numbers = fields["species_Z"].strip("{}").split()
    return chemical_symbols[int(numbers[index - 1])]


def check_same_descriptor(energy: dict[int, dict], local: dict[int, dict], name: str) -> None:
    """Refuse a local-property GP whose descriptor differs from the energy GP's."""
    if set(local) != set(energy):
        raise ValueError(f"{name} has soap_turbo GPs for central indices {sorted(local)}, "
                         f"the energy model for {sorted(energy)}")
    for index, gp in local.items():
        mine = {k: v for k, v in gp["fields"].items() if k not in LOCAL_PROPERTY_OWN_KEYS}
        theirs = {k: v for k, v in energy[index]["fields"].items()
                  if k not in LOCAL_PROPERTY_OWN_KEYS}
        differing = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        if differing:
            details = ", ".join(f"{k}: {mine.get(k)} vs {theirs.get(k)}" for k in differing)
            raise ValueError(f"{name}, central index {index}: descriptor differs from the "
                             f"energy model's in {details}")


def _local_property_lines(entries: list[tuple]) -> list[str]:
    """Block lines for (label, sparse, alphas, zeta, delta, v0) entries, in order."""
    return [
        "has_local_properties = .true.",
        f"n_local_properties = {len(entries)}",
        "local_property_labels = " + " ".join(f'"{e[0]}"' for e in entries),
        "local_property_qs = " + " ".join(f'"{e[1]}"' for e in entries),
        "local_property_alphas = " + " ".join(f'"{e[2]}"' for e in entries),
        "local_property_zetas = " + " ".join(str(e[3]) for e in entries),
        "local_property_deltas = " + " ".join(str(e[4]) for e in entries),
        "local_property_v0s = " + " ".join(f"{e[5]:.10g}" for e in entries),
    ]


def attach_local_properties(potential: Path, energy_xml: str | Path,
                            local_xmls: dict[str, str | Path]) -> dict[str, int]:
    """Put fitted local properties into the energy model's soap_turbo blocks.

    turboGAP's own converter takes every block's sparse set from the first GP
    of the local-property XML, which pairs Sb's and Te's alphas with Ge's
    descriptors. This pairs them by central index, writes the alphas one per
    line, and copies the sparse files beside the converted energy model. Each
    block lists every label, in the order of ``local_xmls``.

    Returns the number of blocks each label went into.
    """
    potential, energy_xml = Path(potential), Path(energy_xml)
    energy = soap_turbo_gps(energy_xml)
    target = potential.parent
    prefix = f"{GAP_FILES_DIR}/{target.name}/"
    blocks: dict[int, list[tuple]] = {}
    for label, local_xml in local_xmls.items():
        local_xml = Path(local_xml)
        local = soap_turbo_gps(local_xml)
        check_same_descriptor(energy, local, local_xml.name)
        baseline = local_property_baseline(local_xml)
        for index, gp in local.items():
            shutil.copy(local_xml.parent / gp["sparse_file"], target / gp["sparse_file"])
            alphas = target / f"alphas_{label}_{index}.dat"
            alphas.write_text("".join(f"{a:.16e}\n" for a in gp["alphas"]))
            blocks.setdefault(index, []).append(
                (label, prefix + gp["sparse_file"], prefix + alphas.name, gp["fields"]["zeta"],
                 gp["fields"]["delta"], baseline[_species_of(gp["fields"], index)]))

    output, kind, central, attached = [], None, None, 0
    for line in potential.read_text().splitlines():
        words = line.split()
        if words[:1] == ["gap_beg"]:
            kind, central = (words[1] if len(words) > 1 else None), None
        elif kind == "soap_turbo" and words[:2] == ["central_species", "="]:
            central = int(words[2])
        elif kind == "soap_turbo" and words[:1] == ["n_local_properties"]:
            raise ValueError(f"{potential.name} already carries local properties")
        elif line.strip() == "gap_end" and kind == "soap_turbo" and central in blocks:
            output += _local_property_lines(blocks[central])
            attached += 1
        output.append(line)
    if attached != len(blocks):
        raise ValueError(f"{potential.name}: gave local properties to {attached} soap_turbo "
                         f"blocks of the {len(blocks)} the property GAPs have GPs for")
    potential.write_text("\n".join(output) + "\n")
    counts = {label: sum(label in [e[0] for e in entries] for entries in blocks.values())
              for label in local_xmls}
    logger.info("attached %s to the soap_turbo blocks of %s", counts, potential.name)
    return counts


def attach_local_property(potential: Path, energy_xml: str | Path, local_xml: str | Path,
                          label: str) -> int:
    """:func:`attach_local_properties` for one label; the number of blocks given it."""
    return attach_local_properties(potential, energy_xml, {label: local_xml})[label]


def build_md_potential(
    run_dir: str | Path,
    energy_gap: str | Path,
    species_list: list[str],
    dipole_gap: str | Path | None = None,
    output_name: str = "md_potential.gap",
    local_property_gaps: dict[str, str | Path] | None = None,
) -> dict:
    """Prepare the potential for one MD sampling run.

    The energy model drives the dynamics. The dipole model, if given, is
    converted alongside, marked, and concatenated, so each written frame carries
    the current model's own dipole prediction.

    Returns a dict with ``potential_file`` (relative to ``run_dir``, which is
    what the turboGAP ``input`` needs), ``isolated_atom_energies`` from the
    energy model, and ``n_dipole_blocks``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    energy_gap = Path(energy_gap)
    if not energy_gap.is_file():
        raise FileNotFoundError(f"no energy potential at {energy_gap}")

    if is_turbogap_format(energy_gap):
        # Already converted, and therefore complete. Nothing to extract e0 from
        # either -- a turboGAP potential does not carry them; they go in the
        # input file, and the caller supplies them.
        # Before it is copied: an adopted potential is taken verbatim, so
        # nothing downstream will ever compare its species to the caller's.
        check_species_match(energy_gap, species_list)
        energy_potential = adopt_turbogap_potential(energy_gap, run_dir, "energy")
        dropped: list[str] = []
        isolated_atom_energies = {}
    else:
        # Only the conversion path needs autoplex, and only for the e0 values a
        # GAP XML carries. Importing it at the top of the function makes an
        # already-converted potential -- which needs neither -- depend on a
        # fitting stack that a compute node running MD has no reason to have.
        from autoplex.fitting.common.turbogap import (  # noqa: PLC0415
            extract_isolated_atom_energies,
        )

        energy_potential, dropped = convert_potential(
            energy_gap, species_list, run_dir, "energy"
        )
        isolated_atom_energies = extract_isolated_atom_energies(energy_gap)

    local_property_blocks = {}
    if local_property_gaps:
        if is_turbogap_format(energy_gap):
            raise ValueError(f"cannot attach {sorted(local_property_gaps)} to an already-"
                             "converted energy model: the descriptor needs checking against "
                             "the energy GAP XML")
        local_property_blocks = attach_local_properties(
            energy_potential, energy_gap, local_property_gaps)
    converted = [energy_potential]

    n_dipole_blocks = 0
    if dipole_gap is not None:
        dipole_gap = Path(dipole_gap)
        if not dipole_gap.is_file():
            raise FileNotFoundError(f"no dipole potential at {dipole_gap}")
        if is_turbogap_format(dipole_gap):
            # Same reasoning as the energy branch: a potential that has already
            # been converted is complete, and reconverting its XML would lose
            # whatever the converter cannot represent. A dipole GAP fitted
            # through this repo also arrives already flagged, and
            # mark_as_dipole_model is a no-op in that case.
            check_species_match(dipole_gap, species_list)
            dipole_potential = adopt_turbogap_potential(dipole_gap, run_dir, "dipole")
        else:
            dipole_potential, _ = convert_potential(
                dipole_gap, species_list, run_dir, "dipole"
            )
        n_dipole_blocks = mark_as_dipole_model(dipole_potential)
        converted.append(dipole_potential)

    combined = combine_potentials(
        converted,
        run_dir / GAP_FILES_DIR / output_name,
        header=(
            "Built by autoplex_soap_turbo. The energy model drives the dynamics;\n"
            "blocks flagged dipole_model contribute only to the dipole."
        ),
    )

    return {
        "potential_file": combined.relative_to(run_dir),
        "isolated_atom_energies": isolated_atom_energies,
        "n_dipole_blocks": n_dipole_blocks,
        "local_property_blocks": local_property_blocks,
        # What the conversion had to throw away. `core_pot` in here means the
        # model has no short-range repulsive wall, which decides whether a
        # geometry optimiser can be trusted with it -- see
        # `TurbogapMCSettings.relaxes()` and the check in prepare_mc_directory.
        "dropped_descriptors": dropped,
    }
