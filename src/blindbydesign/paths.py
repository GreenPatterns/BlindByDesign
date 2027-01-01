"""Every folder of the repository. Nothing else in the package builds a path from scratch.

Two environment variables change where the code reads and writes. The scripts set them from their options, so you rarely need them:

BBD_OUT      the folder of an experiment of your own: its queue, its models and scores, and its results. Without it, the analysis
             reads the archived scores in results/scores and writes to results/reproduced, and no run can start.
BBD_RESULTS  another folder for the results of the analysis.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DATA = ROOT / "data"
GRAPHS, AUDITED_NODES = DATA / "graphs", DATA / "audited_nodes"
ARCHIVE = ROOT / "results/scores"  # the scores behind the paper; nothing writes here
REFERENCE = ROOT / "results/reference"  # the numbers, tables and plots of the paper
REPRODUCED = ROOT / "results/reproduced"  # what you compute from the archived scores
LITERATURE = ROOT / "literature"
THIRD_PARTY = ROOT / "third_party"
TEST_MODELS = ROOT / "tests/models"

_own = os.environ.get("BBD_OUT")
OUT = Path(_own).resolve() if _own else ARCHIVE
RESULTS = (
    Path(os.environ["BBD_RESULTS"]).resolve()
    if os.environ.get("BBD_RESULTS")
    else OUT / "results"
    if _own
    else REPRODUCED / "analysis"
)


def run_folder() -> Path:
    """The folder of the user's own experiment. Stops if there is none, so that a run never writes among the archived scores."""
    if OUT == ARCHIVE or ARCHIVE in OUT.parents:
        raise SystemExit(
            "This command trains or attacks models and needs a folder of its own: pass --output <folder> to the script, or set BBD_OUT=<folder>."
        )
    return OUT


def shown(path: Path) -> str:
    """The path as the user would type it in the main folder."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
