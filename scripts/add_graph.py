"""Add a trust graph of your own, so that you can train models on it, test them for a trace and rate unlearning methods.

    python scripts/add_graph.py mygraph edges.csv --title "My graph"         # edges.csv has the columns source,target,rating,time
    python scripts/quick_experiment.py --graph mygraph                       # then, for example
    python scripts/add_graph.py mygraph --remove                             # delete its files and its entry again

The command writes data/graphs/mygraph.csv and mygraph-rating.txt, draws the audited nodes by the rule of the paper (half of them with more than 20
edges, the others with 4 to 20, all with at least one trust edge) and adds the graph to configs/graphs.yaml. A rating above 0 is trust, any other
rating is distrust. `time` is any number that grows with time; the time span is cut into 22 snapshots of equal length. Times that are not whole numbers, or
that span less than a million units, are stretched to whole numbers first. That changes no snapshot.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_data import convert

from blindbydesign import config
from blindbydesign.analysis import reproduction
from blindbydesign.paths import AUDITED_NODES, GRAPHS, shown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="a short name in small letters and digits")
    parser.add_argument("edges", type=Path, nargs="?", help="CSV file with a header: source,target,rating,time")
    parser.add_argument("--title", help="name in plots and tables (default: the short name)")
    parser.add_argument("--audited", type=int, default=100, help="number of audited nodes (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the audited nodes (default: %(default)s)")
    parser.add_argument("--remove", action="store_true", help="delete a graph that was added with this command")
    options = parser.parse_args()
    files = (
        GRAPHS / f"{options.name}.csv",
        GRAPHS / f"{options.name}-rating.txt",
        AUDITED_NODES / f"{options.name}.json",
    )
    if options.remove:
        return remove(options.name, files)
    if options.edges is None or not options.edges.exists():
        raise SystemExit(f"{options.edges or 'The CSV file with the edges'} is missing. See --help for its columns.")
    if not re.fullmatch(r"[a-z][a-z0-9]*", options.name):
        raise SystemExit("The name must consist of small letters and digits and begin with a letter.")
    if options.name in config.load("graphs"):
        raise SystemExit(f"configs/graphs.yaml has a graph {options.name!r} already.")
    with open(options.edges, newline="") as f:
        reader = csv.DictReader(f)
        if missing := {"source", "target", "rating", "time"} - set(reader.fieldnames or ()):
            raise SystemExit(f"{options.edges} lacks the columns {', '.join(sorted(missing))}")
        names, lines = {}, []
        for row in reader:
            a, b = (names.setdefault(row[k], len(names)) for k in ("source", "target"))  # any names become numbers
            try:
                lines.append((a, b, 1 if float(row["rating"]) > 0 else -1, float(row["time"])))
            except (TypeError, ValueError):
                raise SystemExit(f"{options.edges}, line {reader.line_num}: rating and time must be numbers") from None
    at = np.array([line[3] for line in lines])
    if not len(at) or not np.isfinite(at).all() or np.ptp(at) == 0:
        raise SystemExit(f"{options.edges} needs edges with at least two different times")
    if np.ptp(at) < 1e6 or (at != np.round(at)).any():
        at = np.round((at - at.min()) / np.ptp(at) * 1e9)
    times, edges = convert("\n".join(f"{a},{b},{rating},{t}" for (a, b, rating, _), t in zip(lines, at)))
    table = np.array([line.split("\t") for line in edges.splitlines()], dtype=int)
    n, degree = len(names), np.bincount(table[:, :2].ravel(), minlength=len(names))
    trusted = np.zeros(n, bool)
    trusted[table[table[:, 2] == 1][:, :2].ravel()] = True
    rng, half = np.random.default_rng(options.seed), options.audited // 2
    high, low = np.flatnonzero(trusted & (degree > 20)), np.flatnonzero(trusted & (degree >= 4) & (degree <= 20))
    if len(high) < half or len(low) < options.audited - half:
        raise SystemExit(
            f"The graph has {len(high)} nodes with more than 20 edges and {len(low)} with 4 to 20. Choose a smaller --audited."
        )
    nodes = np.sort(
        np.r_[rng.choice(high, half, replace=False), rng.choice(low, options.audited - half, replace=False)]
    )
    for path, text in (
        (files[0], times),
        (files[1], edges),
        (
            files[2],
            json.dumps(
                {
                    "graph": options.name,
                    "set": "first",
                    "rule": "half of the nodes have more than 20 edges, the others 4 to 20",
                    "nodes": nodes.tolist(),
                }
            )
            + "\n",
        ),
    ):
        path.write_text(text, newline="")
        print("wrote", shown(path))
    with open(config.FOLDER / "graphs.yaml", "a") as f:
        f.write(
            f"{options.name}:\n  title: {json.dumps(options.title or options.name)}\n  short: {options.name}\n  nodes: {n}\n"
        )
    print(
        f"added {options.name} to {shown(config.FOLDER / 'graphs.yaml')}: {n:,} nodes, {len(table):,} edges, {100 * table[:, 3].mean():.1f}% distrust, {len(nodes)} audited nodes"
    )
    cut = np.linspace(at.min(), at.max(), config.load("model")["training"]["snapshots"] + 1)
    empty = int((np.histogram(at, cut)[0] == 0).sum())
    if empty:
        print(
            f"{empty} of the {len(cut) - 1} snapshots have no edge and are left out. Each of the four clients needs at least three snapshots."
        )
    return 0


def remove(name: str, files: tuple[Path, ...]) -> int:
    listed = config.FOLDER / "graphs.yaml"
    text = listed.read_text()
    block = re.search(rf"^{re.escape(name)}:\n(?:[ \t]+.*\n)*", text, re.M)
    if name in reproduction.GRAPHS or not block:
        raise SystemExit(f"{name!r} is not a graph that was added with this command.")
    listed.write_text(text[: block.start()] + text[block.end() :])
    for path in files:
        path.unlink(missing_ok=True)
        print("deleted", shown(path))
    print(f"removed {name} from {shown(listed)}. Results in runs/ are still there")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
