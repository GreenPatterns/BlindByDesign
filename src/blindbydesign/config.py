"""The parameters of all experiments, read from configs/*.yaml.

To run an experiment with other parameters, copy the folder configs/, edit the copy and set BBD_CONFIGS=<copy>. Every command then uses it.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

from blindbydesign.paths import ROOT

FOLDER = Path(os.environ.get("BBD_CONFIGS") or ROOT / "configs").resolve()
# what every file must hold: key -> type; a float may be written as a whole number
EXPECTED = {
    "graphs": {"bitcoinotc": dict, "bitcoinalpha": dict},
    "model": {"network": dict, "training": dict},
    "design": {
        "groups": int,
        "permutations": int,
        "power_factor": float,
        "kinds": dict,
        "second_set": dict,
        "released_models": dict,
        "adversaries": dict,
        "seeds": dict,
    },
    "unlearning": {"defaults": dict, "settings": dict, "selection_splits": list},
    "published": {"gnndelete": dict, "idea": dict, "lethe": dict, "trust_models": dict},
}


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """The content of configs/<name>.yaml. Stops with the file and the key if something is missing or has another type."""
    path = FOLDER / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"{path} is missing. BBD_CONFIGS must name a folder with the files of configs/.")
    content = yaml.safe_load(path.read_text())
    for key, kind in EXPECTED[name].items():
        if key not in content:
            raise SystemExit(f"{path}: the key '{key}' is missing")
        if not isinstance(content[key], (int, float) if kind is float else kind) or isinstance(content[key], bool):
            raise SystemExit(f"{path}: '{key}' must be of type {kind.__name__}, but is {content[key]!r}")
    return content
