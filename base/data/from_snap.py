"""Make the graph files of this folder from the original downloads of the Stanford Network Analysis Project (SNAP).

    python base/data/from_snap.py            # download both graphs and compare the result with the files that are here
    python base/data/from_snap.py --write    # write the files

SNAP has one line per rating: source, target, rating (-10 to 10), time. We sort the lines by time (ties keep the order of SNAP) and write
graphs/<graph>.csv          the sorted lines, with the time in whole seconds
graphs/<graph>-rating.txt   the same lines as source, target, trust, distrust: the nodes are numbered from 0 in the order of their SNAP
                               numbers, and an edge is trust (1 0) if its rating is positive and distrust (0 1) otherwise
"""
from __future__ import annotations

import gzip
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent / "graphs"
SNAP = "https://snap.stanford.edu/data/soc-sign-{}.csv.gz"


def convert(text: str) -> tuple[str, str]:
    rows = sorted((line.split(",") for line in text.split()), key=lambda r: float(r[3]))
    number = {node: i for i, node in enumerate(sorted({int(v) for r in rows for v in r[:2]}))}
    times = "source,target,rating,time\n" + "".join(f"{a},{b},{rating},{round(float(time))}\n" for a, b, rating, time in rows)
    edges = "".join(f"{number[int(a)]}\t{number[int(b)]}\t{int(int(rating) > 0)}\t{int(int(rating) <= 0)}\n" for a, b, rating, _ in rows)
    return times, edges


def main() -> int:
    differ = 0
    for graph in ("bitcoinotc", "bitcoinalpha"):
        with urllib.request.urlopen(SNAP.format(graph), timeout=120) as answer:
            made = convert(gzip.decompress(answer.read()).decode())
        for name, text in zip((f"{graph}.csv", f"{graph}-rating.txt"), made):
            path = HERE / name
            if "--write" in sys.argv[1:]:
                path.write_text(text, newline="")
            same = path.exists() and path.read_bytes() == text.encode()
            differ += not same
            print(f"{name}: {text.count(chr(10))} lines, {'the same as here' if same else 'DIFFERENT'}")
    return differ


if __name__ == "__main__":
    raise SystemExit(main() > 0)
