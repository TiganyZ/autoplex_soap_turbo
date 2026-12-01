#!/usr/bin/env python
"""FHI-aims MD of 16 waters, then a DFPT dipole per snapshot.

    python run.py --dry-run
    python run.py --stub
    python run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from autoplex_soap_turbo.flows.aimd_dipole import (  # noqa: E402
    AimdDipoleConfig,
    aimd_dipole_flow,
    describe,
)
from autoplex_soap_turbo.runner import Workflow, main  # noqa: E402


def _stub():
    from autoplex_soap_turbo.stubs import stubbed_aimd_stages  # noqa: PLC0415

    return stubbed_aimd_stages()


WATER_AIMD_DIPOLE = Workflow(
    load=AimdDipoleConfig.from_file,
    build=aimd_dipole_flow,
    describe=describe,
    stub=_stub,
)

if __name__ == "__main__":
    raise SystemExit(main(default_config=Path(__file__).with_name("training.yaml"),
                          workflow=WATER_AIMD_DIPOLE))
