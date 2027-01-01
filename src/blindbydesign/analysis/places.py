"""The numbers of the paper by place: which table, figure or section holds which number, and the tables as text, Markdown or CSV.

The values are stored as the LaTeX that the paper inserts. results/reference/places.json says where the paper uses each of them.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from blindbydesign.paths import REFERENCE

COLORS = {"tintup": "^", "tintdown": "v", "tintchange": "~"}  # the three colors of the tables
SIGNS = {
    r"\pm": "±",
    r"\times": "x",
    r"\downarrow": "lower is better",
    r"\uparrow": "higher is better",
    r"\dagger": "†",
    r"\quad": "  ",
    r"\%": "%",
    r"\,": " ",
    "{,}": ",",
    "~": " ",
}
COMMANDS = re.compile(
    r"\\(phantom|multicolumn|addlinespace|cmidrule|tintup|tintdown|tintchange|llap|rlap|smash|textbf|mathbf|emph)(?![A-Za-z])(?:\([^)]*\))?(?:\[[^\]]*\])?"
)


def layout() -> dict:
    """{"places": name of the place -> its numbers and, for a table, its rows and columns; "refs": label in the paper -> number}"""
    return json.loads((REFERENCE / "places.json").read_text())


def numbers(folder: Path = REFERENCE) -> dict[str, str]:
    path = folder / "numbers.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Compute the numbers first: python scripts/reproduce.py")
    return json.loads(path.read_text())


def _argument(text: str, start: int) -> tuple[str, int]:
    """The text between the brace at `start` and its partner, and the place after it."""
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start + 1 : i], i + 1
    raise ValueError(text)


def plain(text: str, refs: dict[str, str] | None = None, star: bool = False) -> str:
    """LaTeX as plain text. ^, v and ~ stand for the three colors of the tables. With `star`, a text with a bold part gets a star at its end."""
    star = star and bool(re.search(r"\\(textbf|mathbf)", text))
    text = re.sub(r"\\ref\{([^{}]*)\}", lambda m: (refs or {}).get(m[1], m[1]), text)
    while found := COMMANDS.search(text):
        name, end, inner = found[1], found.end(), ""
        if end < len(text) and text[end] == "{":
            inner, end = _argument(text, end)
        if name == "multicolumn":
            _, end = _argument(text, end)
            inner, end = _argument(text, end)
        mark = " " + COLORS[name] if name in COLORS else ""
        text = (
            text[: found.start()]
            + ("" if name in ("phantom", "addlinespace", "cmidrule") else inner + mark)
            + text[end:]
        )
    for old, new in SIGNS.items():
        text = text.replace(old, new)
    text = re.sub(r"[${}]", "", re.sub(r"\^\{([^{}]*)\}", lambda m: m[1] if m[1] == "†" else "^" + m[1], text)).rstrip()
    return text + "*" if star else text


def rows(place: dict, values: dict[str, str], refs: dict[str, str]) -> list[list[str]]:
    """The rows of a table as plain text. A row with one cell is a heading inside the table. A star marks bold numbers."""
    out = []
    for row in re.split(r"\\\\(?:\[[^\]]*\])?", values[place["rows"]]):
        parts = row.split(" & ")
        cells = [plain(c, refs, star=len(parts) > 1).strip("\n") for c in parts]
        if any(c.strip() for c in cells):
            if len(cells) not in (1, len(place["columns"])):
                raise ValueError("a row has another number of columns than the head")
            out.append(cells)
    return out


def note(place: dict, lines: list[list[str]]) -> str:
    """What the signs in a table mean."""
    bold = any("*" in c for line in lines if len(line) > 1 for c in line)
    return "; ".join(filter(None, [place.get("marks", ""), "* bold in the paper" if bold else ""]))


def as_text(place: dict, values: dict[str, str], refs: dict[str, str]) -> str:
    lines, head = rows(place, values, refs), place["columns"]
    full = [head, *(line for line in lines if len(line) > 1)]
    width = [max(len(line[i]) for line in full) for i in range(len(head))]
    join = lambda line: "  ".join(c.ljust(w) for c, w in zip(line, width)).rstrip()
    body = [join(line) if len(line) > 1 else "\n" + line[0].strip() for line in lines]
    return "\n".join([join(head), "-" * min(sum(width) + 2 * len(width), 200), *body, "", note(place, lines)])


def as_markdown(name: str, place: dict, values: dict[str, str], refs: dict[str, str]) -> str:
    lines = rows(place, values, refs)
    cell = lambda c: c.strip().replace("|", "\\|")
    body = [
        f"| {' | '.join(map(cell, line))} |"
        if len(line) > 1
        else f"| **{cell(line[0])}** |" + " |" * (len(place["columns"]) - 1)
        for line in lines
    ]
    return (
        "\n".join(
            [
                f"# {name}",
                "",
                f"| {' | '.join(place['columns'])} |",
                "|" + " --- |" * len(place["columns"]),
                *body,
                "",
                note(place, lines),
            ]
        ).rstrip()
        + "\n"
    )


def as_csv(place: dict, values: dict[str, str], refs: dict[str, str]) -> str:
    """Headings inside the table become the first column."""
    buffer, heading = io.StringIO(), ""
    write = csv.writer(buffer, lineterminator="\n").writerow
    write(["Part", *place["columns"]])
    for line in rows(place, values, refs):
        if len(line) == 1:
            heading = line[0].strip()
        else:
            write([heading, *(c.strip() for c in line)])
    return buffer.getvalue()
