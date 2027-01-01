"""Run one split of a published evaluation, or a published trust model, with the data, models and attacks of its authors (Section 6.1, Appendix E).

    python scripts/fetch_third_party.py                                                            # once: download the code of the authors
    python scripts/run_published.py --output runs/published evaluations idea Cora 0                # 3 minutes; also CiteSeer, PubMed
    python scripts/run_published.py --output runs/published evaluations lethe Photo 0 easy         # 20 minutes; also hard
    python scripts/run_published.py --output runs/published evaluations gnndelete DBLP 0           # 45 minutes; also PubMed
    python scripts/run_published.py --output runs/published whole_request idea Cora 0              # one retrain without the whole request
    python scripts/run_published.py --output runs/published idea_method Cora 0                     # IDEA's own unlearning
    python scripts/run_published.py --output runs/published trust_models blindness trustguard bitcoinotc    # also guardian advogato, signedgcn bitcoinotc
    python scripts/run_published.py --output runs/published blindness idea Cora SGC                # is the attack of an evaluation blind?

The result is a file in runs/published/cases. Add --compare to compare it with the archived result of the same split.
"""

import argparse
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
MODULES = ("evaluations", "whole_request", "idea_method", "trust_models", "blindness")


def compare(folder: Path, since: float) -> None:
    """Largest difference of every array to the archived file."""
    import numpy as np

    from blindbydesign.paths import ARCHIVE

    for path in sorted(p for p in folder.rglob("*.npz") if p.stat().st_mtime >= since):
        stored = ARCHIVE / "cases" / path.relative_to(folder)
        if not stored.exists():
            print(f"{path.relative_to(folder)}: the archive has no such split")
            continue
        a, b = np.load(path), np.load(stored)
        for key in a.files:
            far = float(np.nanmax(np.abs(a[key].astype(float) - b[key].astype(float)))) if a[key].size else 0.0
            print(
                f"{path.relative_to(folder)}  {key:28s} {'the same' if far == 0 else f'largest difference {far:.2g}'}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="folder of the experiment")
    parser.add_argument("--compare", action="store_true", help="compare the result with the archived one")
    parser.add_argument("module", choices=MODULES)
    parser.add_argument("arguments", nargs="+")
    options = parser.parse_args()
    os.environ["BBD_OUT"] = str(options.output.resolve())  # paths.py reads it when it is imported
    import time

    start = time.time()
    sys.argv = [options.module, *options.arguments]
    runpy.run_module(f"blindbydesign.published.{options.module}", run_name="__main__")
    print(f"finished after {time.time() - start:.0f} s; the result is in {options.output}/cases")
    if options.compare:
        compare(options.output.resolve() / "cases", start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
