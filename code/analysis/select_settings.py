"""The setting of every unlearning method with the highest mean utility on splits 24 to 29, for the runs that need one model per method.

    python analysis/select_settings.py <bitcoinotc|bitcoinalpha>

Writes $PANEL_OUT/results/<graph>_selected.json. It stops if a setting is incomplete, and it refuses to replace a different selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from more import FIVE, OUT, World, rated_as, selection  # noqa: E402


def main() -> None:
    w = World(sys.argv[1])
    found = selection(w)
    missing = [m for m in FIVE if not found["methods"].get(m, {}).get("complete")]
    if missing:
        raise SystemExit(f"not complete: {missing}")
    settings = {m: found["methods"][m]["best"] for m in FIVE}
    result = {"settings": settings, "folders": {**{m: rated_as(s) for m, s in settings.items()}, "push": "push"}, **found}
    path = OUT / "results" / f"{w.dataset}_selected.json"
    if path.exists() and json.loads(path.read_text())["settings"] != settings:
        raise SystemExit("a different selection is already in use")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(w.dataset, settings)


if __name__ == "__main__":
    main()
