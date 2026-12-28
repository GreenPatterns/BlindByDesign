"""Print the values behind a table, a figure or a section of the paper.

    python show.py                          # all places that have values
    python show.py "Table 4"                # the values that the paper prints there
    python show.py "Table 4" --from mine    # the values that `python reproduce.py --keep mine` computed on your machine
    python show.py otcTraceDis              # one value by its name

Names begin with the graph: otc is BitcoinOTC, alp is BitcoinAlpha. An ending Ci is a 95% interval, Mde the minimum detectable effect.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLOTS = {"figure 2": "make_fig_dose", "figure 3": "make_fig_left", "figure 4": "make_fig_users"}
MARKS = {"tintup": "^", "tintdown": "v", "tintchange": "~"}
SIGNS = {r"\pm": "±", r"\times": "x", r"\downarrow": "lower is better", r"\uparrow": "higher is better", r"\dagger": "+", r"\quad": "  ", r"\%": "%", r"\,": " ", "{,}": ",", "~": " "}


def argument(text: str, start: int) -> tuple[str, int]:
    """The text between the brace at `start` and its partner, and the place after it."""
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start + 1:i], i + 1
    raise ValueError(text)


def plain(text: str, refs: dict[str, str] = {}) -> str:
    """The stored values are LaTeX. This turns them into plain text; ^ v ~ stand for the three colors of the tables."""
    text = re.sub(r"\\ref\{([^{}]*)\}", lambda m: refs.get(m[1], m[1]), text)
    while found := re.search(r"\\(phantom|multicolumn|addlinespace|cmidrule|tintup|tintdown|tintchange|llap|rlap|smash|textbf|mathbf|emph)(?![A-Za-z])(?:\([^)]*\))?(?:\[[^\]]*\])?", text):
        name, end = found[1], found.end()
        inner = ""
        if end < len(text) and text[end] == "{":
            inner, end = argument(text, end)
        if name == "multicolumn":
            _, end = argument(text, end)
            inner, end = argument(text, end)
        text = text[:found.start()] + ("" if name in ("phantom", "addlinespace", "cmidrule") else inner + (" " + MARKS[name] if name in MARKS else "")) + text[end:]
    for old, new in SIGNS.items():
        text = text.replace(old, new)
    return re.sub(r"\^(?=[{\d+-])", "^", re.sub(r"[${}]", "", re.sub(r"\^\{([^{}]*)\}", r"^\1", text))).rstrip()


def table(rows: str, columns: list[str], refs: dict[str, str]) -> str:
    lines = [columns]
    for row in re.split(r"\\\\(?:\[[^\]]*\])?", rows):
        if cells := [plain(c, refs).strip("\n") for c in row.split(" & ")]:
            if any(c.strip() for c in cells):
                lines.append(cells)
    full = [line for line in lines if len(line) == len(columns)]
    if len(full) + sum(len(line) == 1 for line in lines) != len(lines):
        raise ValueError("a row has another number of columns than the head")
    width = [max(len(line[i]) for line in full) for i in range(len(columns))]
    text = ["  ".join(c.ljust(w) for c, w in zip(line, width)).rstrip() if len(line) > 1 else "\n" + line[0].strip() for line in lines]
    return "\n".join([text[0], "-" * min(sum(width) + 2 * len(width), 200), *text[1:]])


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    words = sys.argv[1:]
    folder, source = ROOT / "expected", "as the paper prints it"
    if "--from" in words:
        at = words.index("--from")
        folder = Path(words[at + 1])
        source = f"computed on this machine, from {folder}"
        del words[at:at + 2]
    values, layout = json.loads((folder / "numbers.json").read_text()), json.loads((ROOT / "expected/places.json").read_text())
    places = layout["places"]
    if not words:
        print("\n".join(f"{name:12s} {'the whole table' if 'rows' in p else str(len(p['names'])) + ' values'}" for name, p in places.items()))
        return 0
    wanted = " ".join(words)
    if wanted in values:
        print(f"{wanted} = {plain(values[wanted])}")
        return 0
    if (script := PLOTS.get(wanted.lower())):
        print(f"{wanted} is a plot. Draw it from your own results (this needs pdflatex):\n\n    python reproduce.py --keep mine\n    python code/analysis/{script}.py mine/results figure.pdf\n")
    name = next((n for n in places if n.lower() == wanted.lower()), None)
    if name is None and script:
        return 0
    if name is None:
        print(f"There is no place or value with the name {wanted!r}. `python show.py` lists the places.")
        return 1
    place = places[name]
    print(f"{name}, {source}\n")
    if "rows" in place:
        print(table(values[place["rows"]], place["columns"], layout["refs"]), "\n\n" + place["marks"])
    if place["names"]:
        print("" if "rows" not in place else "\nvalues in the head and the notes:")
        width = max(map(len, place["names"]))
        print("\n".join(f"{n.ljust(width)}  {plain(values[n])}" for n in place["names"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
