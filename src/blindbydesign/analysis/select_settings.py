"""The setting of every unlearning method with the highest mean utility on splits 24 to 29, for the runs that need one model per method.
scripts/queue_runs.py --selected calls it.

Writes <graph>_selected.json into the folder of the results. It stops if a setting is incomplete, and it refuses to replace a different selection.
"""

from __future__ import annotations

import json
import sys

from blindbydesign.analysis.additions import FIVE, rated_as, selection
from blindbydesign.core.world import World
from blindbydesign.paths import RESULTS


def select(graph: str) -> None:
    w = World(graph)
    found = selection(w)
    missing = [m for m in FIVE if not found["methods"].get(m, {}).get("complete")]
    if missing:
        raise SystemExit(f"not complete: {missing}")
    settings = {m: found["methods"][m]["best"] for m in FIVE}
    result = {
        "settings": settings,
        "folders": {**{m: rated_as(s) for m, s in settings.items()}, "push": "push"},
        **found,
    }
    path = RESULTS / f"{w.dataset}_selected.json"
    if path.exists() and json.loads(path.read_text())["settings"] != settings:
        raise SystemExit("a different selection is already in use")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(w.dataset, settings)


if __name__ == "__main__":
    select(sys.argv[1])
