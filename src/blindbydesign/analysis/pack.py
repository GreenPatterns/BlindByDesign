"""Pack the scores of the stored models, so that the analysis runs without the models.

    python -m blindbydesign.analysis.pack <dataset> [<output folder>]        (with BBD_OUT=<folder of the experiment>)

Every model file holds its weights and the logit of every edge under two inputs. The analysis needs one logit for each
audited edge (trained edges on the input of the last training step, later edges on the full input) and one for each edge of
the utility test. This script writes them to <output folder>/<dataset>_<arm>.npz. planned.py reads such a file from
$BBD_OUT/packed in place of the models of the arm. More than 36 splits go into further files, <dataset>_<arm>.part2.npz and
so on. <dataset>_requests.json keeps the result of the section `requests`, which needs more than scores from the models. For
the settings of the unlearning methods, the selected ones are packed like the first ones. <dataset>_selected.json names them,
<dataset>_runs.json has the number of epochs and the reach of GNNDelete, and the results for all settings and for small
requests are kept as they are (<dataset>_more_settings.json, <dataset>_more_setting_values.json with one value per split, <dataset>_more_small.json). The parts of the runs on the exact
current graph and of their control are joined into one file per split, <output folder>/../current/<dataset>/s<split>_0of1.npz
and the same under current_control.
<dataset>-new, the second set of audited users, has the arm N only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from blindbydesign.analysis.additions import epochs_of, reach_of
from blindbydesign.analysis.planned import METHODS, complete, join_parts, requests
from blindbydesign.core.world import BASE, GROUPS, NEW, RATED, World
from blindbydesign.paths import OUT, RESULTS

PART = 36  # splits per file: the files stay below 8 MB, the limit of some hosts


def layout(w: World) -> tuple[np.ndarray, np.ndarray]:
    """Rows that the analysis reads, and the view of each: 0 is the input of the last training step, 1 the full input."""
    owned, tested = w.owner >= 0, ~w.trained & ~w.touches
    rows = np.flatnonzero(owned | tested)
    return rows, np.where(w.trained[rows] | tested[rows], 0, 1)


def pack(w: World, folder: Path, groups: list[int], tail: str, name: str, target: Path) -> str:
    rows, view = layout(w)
    ends = [f"_g{g}{tail}.npz" for g in groups]
    splits = sorted(int(f.name[1:4]) for f in folder.glob(f"s*{ends[0]}") if not f.name.startswith("."))
    splits = [s for s in splits if all((folder / f"s{s:03d}{e}").exists() for e in ends)]
    if not splits:
        return f"{name}: nothing"
    out = np.empty((len(splits), len(groups), len(rows)), np.float32)
    for i, s in enumerate(splits):
        for j, e in enumerate(ends):
            with np.load(folder / f"s{s:03d}{e}") as z:
                out[i, j] = z["logits"][view, rows]
    target.mkdir(parents=True, exist_ok=True)
    paths = [
        target / f"{w.dataset}_{name}{f'.part{i // PART + 1}' if i else ''}.npz" for i in range(0, len(splits), PART)
    ]
    for i, path in enumerate(paths):
        some = slice(i * PART, (i + 1) * PART)
        np.savez_compressed(
            path,
            splits=np.array(splits[some]),
            groups=np.array(groups),
            rows=rows,
            view=view,
            edges=len(w.src),
            logits=out[some],
        )
    return f"{name}: {len(splits)} splits, {sum(p.stat().st_size for p in paths) / 1e6:.1f} MB"


def join(w: World, name: str, target: Path) -> str:
    files: dict[str, list[Path]] = {}
    for f in sorted((OUT / name / w.dataset).glob("s*_*of*.npz")):
        files.setdefault(f.name[:4], []).append(f)
    ready = {s: fs for s, fs in files.items() if len(fs) == int(fs[0].stem.split("of")[1])}
    target.mkdir(parents=True, exist_ok=True)
    for s, fs in ready.items():
        data = join_parts(fs)
        np.savez_compressed(
            target / f"{s}_0of1.npz", **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in data.items()}
        )
    return f"{name}: {len(ready)} splits, {sum(f.stat().st_size for f in target.iterdir()) / 1e6:.1f} MB"


def selected(w: World, target: Path) -> str:
    """The models of the selected settings, and what the analysis reads from them besides scores."""
    path = RESULTS / f"{w.dataset}_selected.json"
    if not path.exists():
        return "selected settings: nothing"
    folders, lines, runs = json.loads(path.read_text())["folders"], [], {"epochs": {}, "reach": {}}
    for m in sorted(set(folders.values()) - set(METHODS)):
        for kind, before in (("unlearned", ""), ("unlearned_other", "other_")):
            lines.append(pack(w, OUT / kind / w.dataset / m, list(range(GROUPS)), "", before + m, target))
    for m in sorted({"ascent", folders["ascent"]}):
        ready = complete(OUT / "unlearned" / w.dataset / m, 10**6, range(GROUPS))
        runs["epochs"][m] = dict(zip(map(str, ready), epochs_of(w, m, ready).tolist()))
    for m in sorted({"gnndelete", folders["gnndelete"]}):
        runs["reach"][m] = reach_of(w, m, RATED)
    (target / f"{w.dataset}_runs.json").write_text(json.dumps(runs))
    for name in ("selected", "more_settings", "more_setting_values", "more_small"):
        source = RESULTS / f"{w.dataset}_{name}.json"
        if source.exists():
            (target / source.name).write_bytes(source.read_bytes())
    return " | ".join(lines)


def main(dataset: str, target: Path = OUT / "packed") -> None:
    w, five = World(dataset), list(range(GROUPS))
    models = OUT / "models" / w.dataset
    if dataset.endswith(NEW):
        print(pack(w, models / "N", five, "", "N", target), flush=True)
        return
    for arm in ("N", "two", "H", "U", "L", "D3", "D10", "D30"):
        print(pack(w, models / arm, five, "", arm, target), flush=True)
    print(pack(w, models / "N", [BASE], "", f"N_g{BASE}", target), flush=True)
    print(pack(w, models / "L", five, "_r100", "L_r100", target), flush=True)
    for m in METHODS:
        print(pack(w, OUT / "unlearned" / w.dataset / m, five, "", m, target), flush=True)
        print(pack(w, OUT / "unlearned_other" / w.dataset / m, five, "", f"other_{m}", target), flush=True)
    print(selected(w, target), flush=True)
    (target / f"{w.dataset}_requests.json").write_text(json.dumps(requests(w), indent=1))
    if target.resolve() != (OUT / "packed").resolve():  # never next to the parts themselves
        for name in ("current", "current_control"):
            print(join(w, name, target.parent / name / w.dataset), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
