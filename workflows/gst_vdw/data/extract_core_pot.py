#!/usr/bin/env python
"""Write GST_core_pot.xml beside this script: the Glue pair repulsion inside a GAP XML.

    python extract_core_pot.py /path/to/soap_turbo_pot_v8_3.xml

v8_3 was fitted on top of core_param_file=GST_core_pot.xml with core_ip_args
{IP Glue}; the GAP XML keeps that file as its <pairpot> section. The wrapper
matters: gap_fit copies the file into the new XML verbatim, and turboGAP's
converter only turns a <pairpot> into core_pot blocks.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def pairpot(gap_xml: Path) -> ET.Element:
    found = list(ET.parse(gap_xml).getroot().iter("pairpot"))
    if len(found) != 1 or found[0].find("Glue_params") is None:
        raise SystemExit(f"{gap_xml}: expected one <pairpot> holding <Glue_params>")
    return found[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gap_xml", type=Path)
    args = parser.parse_args()
    out = Path(__file__).with_name("GST_core_pot.xml")
    ET.ElementTree(pairpot(args.gap_xml)).write(out)
    print(f"wrote {out}")
