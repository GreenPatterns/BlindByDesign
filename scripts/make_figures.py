"""Draw Figures 2, 3 and 4 of the paper from the results of the analysis.

    python scripts/make_figures.py                         # from results/reproduced into results/reproduced/figures
    python scripts/make_figures.py "Figure 3"              # one of them
    python scripts/make_figures.py --latex                 # with the fonts of the paper; needs pdflatex, libertine and newtxmath

Run scripts/reproduce.py before, or let it draw the plots itself. Figure 1 of the paper is a drawing; `scripts/show.py "Figure 1"` prints its numbers.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from blindbydesign.analysis.figures import FIGURES, draw  # noqa: E402
from blindbydesign.paths import REPRODUCED, shown  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "figures", nargs="*", metavar="FIGURE", help=f"{', '.join(FIGURES)}; without a name, all of them"
    )
    parser.add_argument(
        "--from",
        dest="source",
        type=Path,
        default=REPRODUCED,
        help="folder that scripts/reproduce.py has written (default: results/reproduced)",
    )
    parser.add_argument("--output", type=Path, help="folder of the plots (default: figures/ in that folder)")
    parser.add_argument("--latex", action="store_true", help="use the fonts of the paper")
    options = parser.parse_args()
    for path in draw(options.source, options.output or options.source / "figures", options.figures, options.latex):
        print(shown(path.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
