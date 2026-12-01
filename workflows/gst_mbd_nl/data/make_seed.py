#!/usr/bin/env python
"""seed.xyz: the 856 GAP-18 frames FHI-aims labelled with MBD-NL ratios, ratios under REF_ keys.

    python make_seed.py [vv_dataset.xyz]

The source is collect_vv_dataset.py's output (light in-solid / tight free-atom VV values,
FHI-aims 260501). Each frame's GAP-18 config_type is taken from its ``source`` note.
"""

import re
import sys
from pathlib import Path

from ase.io import read, write

SOURCE = "/home/tigany/claude/gst-mbd-nl/vv_dataset_gap18.xyz"
OUT = Path(__file__).with_name("seed.xyz")
LABELS = ("mbd_nl_alpha_ratio", "mbd_nl_c6_ratio")


def config_type(frame) -> str:
    match = re.search(r"\(([^)]*)\)\s*$", str(frame.info.get("source", "")))
    return match.group(1) if match else "none"


def relabel(frame):
    for label in LABELS:
        frame.set_array("REF_" + label, frame.arrays.pop(label))
    frame.info["config_type"] = config_type(frame)
    return frame


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else SOURCE
    frames = [relabel(f) for f in read(source, ":")]
    write(OUT, frames, format="extxyz")
    print(f"{OUT}: {len(frames)} frames, {sum(len(f) for f in frames)} atoms")


if __name__ == "__main__":
    main()
