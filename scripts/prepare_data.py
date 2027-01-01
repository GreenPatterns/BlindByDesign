"""Check the two trust graphs, and make them again from the original downloads.

    python scripts/prepare_data.py               # check the files in data/graphs and print their statistics; needs no internet
    python scripts/prepare_data.py --download    # download the originals from SNAP, convert them, and compare the result with the files that are here
    python scripts/prepare_data.py --write       # the same, and write the result into data/graphs

The repository already has both graphs, so you need --download only to check where they come from. SNAP (Stanford Network Analysis Project) has one line
per rating: source, target, rating (-10 to 10), time. We sort the lines by time (ties keep the order of SNAP) and write
<graph>.csv          the sorted lines, with the time in whole seconds
<graph>-rating.txt   the same lines as source, target, trust, distrust: the nodes are numbered from 0 in the order of their SNAP numbers, and an edge is
                     trust (1 0) if its rating is positive and distrust (0 1) otherwise
"""

import argparse
import gzip
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blindbydesign.analysis import reproduction  # noqa: E402
from blindbydesign.core.world import World  # noqa: E402
from blindbydesign.paths import GRAPHS  # noqa: E402

SNAP = "https://snap.stanford.edu/data/soc-sign-{}.csv.gz"


def convert(text: str) -> tuple[str, str]:
    """The two files of a graph from lines `source,target,rating,time`."""
    rows = sorted((line.split(",") for line in text.split()), key=lambda r: float(r[3]))
    number = {node: i for i, node in enumerate(sorted({int(v) for r in rows for v in r[:2]}))}
    times = "source,target,rating,time\n" + "".join(
        f"{a},{b},{rating},{round(float(at))}\n" for a, b, rating, at in rows
    )
    edges = "".join(
        f"{number[int(a)]}\t{number[int(b)]}\t{int(int(rating) > 0)}\t{int(int(rating) <= 0)}\n"
        for a, b, rating, _ in rows
    )
    return times, edges


def check(graph: str) -> bool:
    """Checksums and statistics of the files that are here."""
    listed = {
        name: digest
        for digest, name in (line.split("  ", 1) for line in (ROOT / "SHA256SUMS").read_text().splitlines())
    }
    good = True
    for path in (GRAPHS / f"{graph}.csv", GRAPHS / f"{graph}-rating.txt"):
        same = path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == listed.get(
            str(path.relative_to(ROOT))
        )
        good &= same
        print(f"{'ok     ' if same else 'DIFFERS'}  {path.relative_to(ROOT)}")
    w = World(graph)
    days = [
        time.strftime("%Y-%m-%d", time.gmtime(int(line.split(",")[3])))
        for line in ((GRAPHS / f"{graph}.csv").read_text().splitlines()[i] for i in (1, -1))
    ]
    print(
        f"         {w.n:,} nodes, {len(w.src):,} edges from {days[0]} to {days[1]}, {100 * np.mean(w.trust == 0):.1f}% distrust"
    )
    print(
        f"         snapshots per client: {', '.join(str(n) for n in w.n_shots.values())}; edges in the loss: {int(w.trained.sum()):,}; in the last snapshots: {int((~w.trained).sum()):,}"
    )
    print(
        f"         audited nodes: {len(w.users)}; their edges in the loss, without those between two audited nodes: {int((w.trained & (w.owner >= 0)).sum()):,}"
    )
    return good


def download(graph: str, write: bool) -> bool:
    """Make the files from the original download and compare them with those that are here."""
    try:
        with urllib.request.urlopen(SNAP.format(graph), timeout=120) as answer:
            made = convert(gzip.decompress(answer.read()).decode())
    except urllib.error.URLError as problem:
        raise SystemExit(
            f"{SNAP.format(graph)} cannot be reached ({problem.reason}). The files in data/graphs work without it."
        )
    good = True
    for name, text in zip((f"{graph}.csv", f"{graph}-rating.txt"), made):
        path = GRAPHS / name
        if write:
            path.write_text(text, newline="")
        same = path.exists() and path.read_bytes() == text.encode()
        good &= same
        print(
            f"{'ok     ' if same else 'DIFFERS'}  {name}: {text.count(chr(10)):,} lines from SNAP, {'the same as here' if same else 'not the same as here'}"
        )
    return good


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="compare with the original downloads")
    parser.add_argument("--write", action="store_true", help="write the files made from the original downloads")
    options = parser.parse_args()
    good = [download(g, options.write) if options.download or options.write else check(g) for g in reproduction.GRAPHS]
    return int(not all(good))


if __name__ == "__main__":
    raise SystemExit(main())
