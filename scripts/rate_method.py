"""Rate an unlearning method with the crossed test: what it keeps, removes and leaves of the trace (Section 4.6 of the paper).

    python scripts/rate_method.py flip                                                # a method of the paper, on the archived models of two splits
    python scripts/rate_method.py noise --plugin examples/noise_method.py             # a method of your own; see docs/EXTENDING.md
    python scripts/rate_method.py flip --graph bitcoinotc --splits 8 --workers 32     # more splits; trains the missing models first

With two splits, which need no training, the result only shows that the method runs: the intervals are very wide. The paper uses 24 splits, and each
further split needs six models of 200 to 290 seconds. Finished runs are kept, so you can add splits later.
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
        "method", help="finetune, flip, ascent, push, gnndelete, influence, or the name of your own function"
    )
    parser.add_argument("--plugin", type=Path, help="Python file that registers your method")
    parser.add_argument(
        "--graph",
        default="bitcoinalpha",
        help="bitcoinalpha (default), bitcoinotc, or a graph that you added with scripts/add_graph.py",
    )
    parser.add_argument("--splits", type=int, default=2, help="number of splits, 2 to 24 (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)), help="default: all cores")
    parser.add_argument("--output", type=Path, help="folder of the experiment (default: runs/method_<name>)")
    options = parser.parse_args()
    if not 2 <= options.splits <= 24:
        raise SystemExit("--splits must lie between 2 and 24")
    if options.plugin:
        if not options.plugin.exists():
            raise SystemExit(f"{options.plugin} does not exist")
        os.environ["BBD_PLUGIN"] = str(options.plugin.resolve())  # every worker loads it
    folder = (options.output or ROOT / f"runs/method_{options.method}").resolve()
    os.environ["BBD_OUT"] = str(folder)  # paths.py reads it when it is imported
    from blindbydesign.analysis import planned
    from blindbydesign.core.world import BASE, DATASETS, GROUPS
    from blindbydesign.paths import ARCHIVE, shown
    from blindbydesign.runs import runner
    from blindbydesign.unlearning.methods import METHODS

    if options.method not in METHODS:
        raise SystemExit(
            f"There is no method {options.method!r}. Known: {', '.join(METHODS)}. Name the file of your own method with --plugin."
        )
    if options.graph not in DATASETS:
        raise SystemExit(f"There is no graph {options.graph!r}. Graphs: {', '.join(DATASETS)}")
    start, models = time.time(), folder / f"models/{options.graph}/N"
    models.mkdir(parents=True, exist_ok=True)
    for archived in (ARCHIVE / f"models/{options.graph}/N").glob("*.npz"):
        if not (models / archived.name).exists():
            (models / archived.name).symlink_to(archived)
    splits, groups = range(options.splits), range(GROUPS)
    wanted = {
        models / f"s{s:03d}_g{g}.npz": f"020__train__{options.graph}__N__{s}__{g}"
        for s in splits
        for g in (*groups, BASE)
    }
    for kind, task, priority in (("unlearned", "unlearn", 35), ("unlearned_other", "unlearn_other", 36)):
        at = folder / kind / options.graph / options.method
        wanted |= {
            at / f"s{s:03d}_g{g}.npz": f"{priority:03d}__{task}__{options.graph}__{s}__{g}__{options.method}"
            for s in splits
            for g in groups
        }
    runner.add(name for path, name in wanted.items() if not path.exists())
    if count := len(runner.waiting()):
        print(f"{count} runs with {min(count, options.workers)} workers (folder {shown(folder)})", flush=True)
        runner.start(min(count, options.workers), 1.2 if options.splits > 2 else 0.05, report=True)
    if failed := runner.failed():
        raise SystemExit(f"{len(failed)} runs failed; the errors are in {shown(folder / 'failed')}")
    planned.run(options.graph, ["unlearn"])
    result = json.loads((folder / f"results/{options.graph}_unlearn.json").read_text())["methods"][options.method]
    print(
        f"{options.method} on {options.graph}, {result['splits']} splits, in mnat per edge with 95% intervals over the splits ({time.time() - start:.0f} s)"
    )
    print(f"{'edges':10s} {'kept':>24s} {'removed':>24s} {'left':>24s}")
    cell = lambda r: f"{1000 * r['estimate']:8.1f} [{1000 * r['ci'][0]:.0f}, {1000 * r['ci'][1]:.0f}]"
    for kind in ("all", "trust", "distrust"):
        r = result[f"trained_{kind}"]
        print(f"{kind:10s} {cell(r['kept']):>24s} {cell(r['removal']):>24s} {cell(r['left']):>24s}")
    print('Exact retraining leaves a value near 0. Compare with: python scripts/show.py "Table 7"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
