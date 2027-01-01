"""A small version of the main experiment, from the graph to the result: train models, test them for a trace, compare them with ours, draw a plot.

    python scripts/quick_experiment.py                     # two splits of BitcoinAlpha: ten models, 4 to 8 minutes on ten cores
    python scripts/quick_experiment.py --splits 4          # four splits: twenty models
    python scripts/quick_experiment.py --output runs/quick --workers 5

This is the crossed test of the paper (Section 4, Table 4) with 2 instead of 96 splits. Intervals are therefore wide, and the numbers are NOT those of
the paper. The comparison with the archived scores of the same splits tells whether your machine trains the same models. Models that are trained
already are not trained again, so an interrupted run continues where it stopped.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--graph",
        default="bitcoinalpha",
        help="bitcoinalpha (default), bitcoinotc, or a graph that you added with scripts/add_graph.py",
    )
    parser.add_argument("--splits", type=int, default=2, help="number of splits, at least 2 (default: %(default)s)")
    parser.add_argument(
        "--workers",
        type=int,
        help="models at the same time, one core and 1 GB of memory each (default: number of models or of cores)",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/quick", help="folder of the experiment (default: runs/quick)"
    )
    options = parser.parse_args()
    if not 2 <= options.splits <= 94:
        raise SystemExit("--splits must lie between 2 and 94")
    os.environ["BBD_OUT"] = str(options.output.resolve())  # paths.py reads it when it is imported
    import numpy as np

    from blindbydesign.analysis import planned
    from blindbydesign.core.world import DATASETS, GROUPS, World
    from blindbydesign.paths import ARCHIVE, shown
    from blindbydesign.runs import runner

    if options.graph not in DATASETS:
        raise SystemExit(f"There is no graph {options.graph!r}. Graphs: {', '.join(DATASETS)}")
    splits, folder, start = (
        range(2, 2 + options.splits),
        options.output.resolve(),
        time.time(),
    )  # the archive has the models of splits 0 and 1
    runner.add(
        f"020__train__{options.graph}__N__{s}__{g}"
        for s in splits
        for g in range(GROUPS)
        if not (folder / f"models/{options.graph}/N/s{s:03d}_g{g}.npz").exists()
    )
    waiting = len(runner.waiting())
    workers = options.workers or min(waiting or 1, len(os.sched_getaffinity(0)))
    print(f"1. train {waiting} models of {options.graph} with {workers} workers (folder {shown(folder)})", flush=True)
    if waiting:
        runner.start(workers, 0.05, report=True)
    if failed := runner.failed():
        raise SystemExit(f"{len(failed)} runs failed; the errors are in {shown(folder / 'failed')}")
    print(f"   done after {time.time() - start:.0f} s", flush=True)

    print("2. compare their scores with the archived ones", flush=True)
    w, folder_of_models = World(options.graph), folder / f"models/{options.graph}/N"
    parts = [np.load(p) for p in (ARCHIVE / "packed").glob(f"{options.graph}_N.*npz")]
    far = []
    for s in splits:
        if part := next((p for p in parts if s in p["splits"]), None):
            ours = part["logits"][list(part["splits"]).index(s)]
            for g in range(GROUPS):
                theirs = np.load(folder_of_models / f"s{s:03d}_g{g}.npz")["logits"][part["view"], part["rows"]]
                far.append(float(np.nanmax(np.abs(theirs - ours[g]))))
    if os.environ.get("BBD_CONFIGS"):
        print(
            "   BBD_CONFIGS is set, so your parameters can differ from those of the archive, and so can the scores",
            flush=True,
        )
    if not far:
        print("   the archive has no scores for this graph", flush=True)
    else:
        print(
            f"   {'the same, bit by bit' if max(far) == 0 else f'largest difference of a trust logit: {max(far):.2g}'}",
            flush=True,
        )

    print("3. the crossed test on these splits", flush=True)
    complete = [s for s in range(96) if all((folder_of_models / f"s{s:03d}_g{g}.npz").exists() for g in range(GROUPS))]
    planned.run(options.graph, ["trace"])
    found = json.loads((folder / f"results/{options.graph}_trace.json").read_text())["trained"]
    for kind, r in found.items():
        print(
            f"   trace on {kind + ' edges:':16s} {1000 * r['estimate']:6.1f} mnat, 95% interval {1000 * r['ci'][0]:6.1f} to {1000 * r['ci'][1]:6.1f}, p = {r['p']:.4f}"
        )
    plot = draw(found, options.graph, len(complete), folder / "trace")
    print(f"4. plot: {shown(plot)}\nfinished after {time.time() - start:.0f} s; {len(complete)} splits, {w.dataset}")
    return 0


def draw(found: dict, graph: str, splits: int, target: Path) -> Path:
    """The three traces with their intervals."""
    from blindbydesign import config
    from blindbydesign.analysis.figure_style import GUIDE, INK, LIGHT, UP, Style

    style = Style(latex=False)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 1.9), layout="constrained")
    for y, (kind, r) in enumerate(reversed(found.items())):
        sure = r["ci"][0] > 0 or r["ci"][1] < 0
        ax.plot([1000 * v for v in r["ci"]], [y, y], color=UP if sure else INK, lw=1.4, zorder=2)
        ax.plot(1000 * r["estimate"], y, "o", ms=5.5, mfc=UP if sure else "white", mec=UP if sure else INK, zorder=3)
    ax.axvline(0, color=LIGHT, lw=0.9, dashes=(4, 2), zorder=1)
    ax.set_yticks(range(3), ["distrust edges", "trust edges", "all trained edges"])
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlabel("trace (mnat per edge), 95% interval; filled: the interval excludes 0")
    ax.set_title(f"{config.load('graphs')[graph]['title']}, {splits} splits (the paper uses 96)", fontsize=8.5)
    ax.grid(axis="x", color=GUIDE, lw=0.5, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return style.save(fig, target)[1]


if __name__ == "__main__":
    raise SystemExit(main())
