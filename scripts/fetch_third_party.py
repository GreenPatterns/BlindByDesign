"""Download the files of other authors that the published evaluations and trust models need, and check them.

    python scripts/fetch_third_party.py

third_party/FILES.txt lists repository, commit, git hash, path in the repository and path here. The code of these authors is
not part of this repository, because two of the repositories (TrustGuard and Guardian) have no license. The graphs of the published evaluations
(Cora, CiteSeer, PubMed, DBLP, Amazon Photo) are downloaded by PyTorch Geometric into third_party/datasets when a run needs them.
"""

from __future__ import annotations

import hashlib
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "third_party"


def fetch(line: str) -> str:
    repository, commit, wanted, source, target = line.split("\t")
    path = FOLDER / target
    known = lambda b: hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == wanted
    if path.exists() and known(path.read_bytes()):
        return f"there already   {target}"
    with urllib.request.urlopen(
        f"https://raw.githubusercontent.com/{repository}/{commit}/{urllib.parse.quote(source)}", timeout=60
    ) as answer:
        data = answer.read()
    if not known(data):
        raise SystemExit(f"{target}: the file differs from the one that the paper used")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return f"downloaded      {target}"


if __name__ == "__main__":
    lines = (FOLDER / "FILES.txt").read_text().splitlines()
    with ThreadPoolExecutor(6) as pool:
        for message in pool.map(fetch, lines):
            print(message)
