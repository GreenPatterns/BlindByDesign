"""Print the numbers behind a table, a figure or a section of the paper.

    python scripts/show.py                                  # all places that have numbers
    python scripts/show.py "Table 4"                        # the numbers that the paper prints there
    python scripts/show.py "Table 4" --from reproduced      # the numbers that scripts/reproduce.py computed on your machine
    python scripts/show.py "Table 4" --format markdown      # or csv
    python scripts/show.py otcTraceDis                      # one number by its name

In a table, ^ stands for the color that means "above", v for "below", ~ for "changed", and * for bold.
Names begin with the graph: otc is BitcoinOTC, alp is BitcoinAlpha. An ending Ci is a 95% interval, Mde the minimum detectable effect.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from blindbydesign.analysis import places  # noqa: E402
from blindbydesign.paths import REFERENCE, REPRODUCED  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="*", help="a table, figure or section of the paper, or the name of a number")
    parser.add_argument(
        "--from",
        dest="source",
        default="paper",
        help='"paper" (default), "reproduced", or a folder with a numbers.json',
    )
    parser.add_argument("--format", choices=("text", "markdown", "csv"), default="text")
    options = parser.parse_args()
    folder = {"paper": REFERENCE, "reproduced": REPRODUCED}.get(options.source, Path(options.source))
    values, layout = places.numbers(folder), places.layout()
    known, refs, wanted = layout["places"], layout["refs"], " ".join(options.what)
    if not wanted:
        print(
            "\n".join(
                f"{name:12s} {'the whole table' if 'rows' in p else str(len(p['names'])) + ' numbers'}"
                for name, p in known.items()
            )
        )
        return 0
    if wanted in values:
        print(f"{wanted} = {places.plain(values[wanted])}")
        return 0
    name = next((n for n in known if n.lower() == wanted.lower()), None)
    if name is None:
        if wanted.lower() in ("figure 2", "figure 4"):
            print(f"{wanted} is a plot without numbers in its text. Draw it with: python scripts/make_figures.py")
            return 0
        print(f"There is no place or number with the name {wanted!r}. `python scripts/show.py` lists the places.")
        return 1
    place = known[name]
    if "rows" in place and options.format == "csv":
        print(places.as_csv(place, values, refs), end="")
        return 0
    if "rows" in place and options.format == "markdown":
        print(places.as_markdown(name, place, values, refs), end="")
        return 0
    print(
        f"{name}, {'as the paper prints it' if options.source == 'paper' else f'computed on this machine, from {folder}'}\n"
    )
    if "rows" in place:
        print(places.as_text(place, values, refs))
    if place["names"]:
        print("\nnumbers in the head and the notes:" if "rows" in place else "", end="\n" if "rows" in place else "")
        width = max(map(len, place["names"]))
        print("\n".join(f"{n.ljust(width)}  {places.plain(values[n])}" for n in place["names"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
