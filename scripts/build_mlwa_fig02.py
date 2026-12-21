#!/usr/bin/env python3
"""Build the manuscript fig02 (physics SSA fidelity and Bode) with CM fonts.

Uses the same archived payloads as the publication pipeline and the Computer
Modern rcParams of ``generate_mlwa_submission_artifacts.py``. Writes
``$MLWA_PAPER_DIR/figures/fig02_physics_ssa_fidelity_and_bode.{pdf,png}``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Importing the generator applies its Computer Modern rcParams at module load.
from scripts.generate_mlwa_submission_artifacts import (  # noqa: E402
    _load_json,
    _save_fig,
)

_CM_RCPARAMS = dict(mpl.rcParams)

# Importing the visualization package runs its default publication style at
# module import, so restore the generator's Computer Modern rcParams below.
from src.visualization.variable_load_figures import (  # noqa: E402
    plot_fig02_physics_ssa_fidelity_and_bode,
)

mpl.rcParams.update(_CM_RCPARAMS)


def main() -> None:
    bode_payload = _load_json("bode_plot_payload.json")
    physics_audit_ds02 = _load_json("data_physics_audit.json")
    physics_audit_ds01 = json.loads(
        (ROOT / "papers" / "results" / "mlwa_study" / "data_physics_audit.json").read_text(
            encoding="utf-8"
        )
    )
    fig = plot_fig02_physics_ssa_fidelity_and_bode(
        bode_payload,
        physics_audit_ds02,
        physics_audit_ds01,
        apply_style=False,
    )
    _save_fig(fig, "fig02_physics_ssa_fidelity_and_bode")


if __name__ == "__main__":
    main()
