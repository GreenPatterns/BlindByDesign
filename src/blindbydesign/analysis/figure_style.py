"""The look that the three plots share, in two versions: with the fonts of the paper, which needs pdflatex with the packages libertine and
newtxmath, or with serif fonts that come with Matplotlib. Data, axes, colors and sizes are the same in both.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import matplotlib as mpl

INK, LIGHT, GUIDE = "#333333", "#8A8A8A", "#E6E6E6"
UP, DOWN = "#C1500A", "#0072B2"  # above and below the reference value; the markers also differ in their filling
PDF_INFO = {
    "CreationDate": None,
    "ModDate": None,
    "Creator": None,
    "Producer": None,
}  # the same input gives the same file


class Style:
    """Sets up Matplotlib and writes bold text in the chosen version."""

    def __init__(self, latex: bool) -> None:
        if latex and not shutil.which("pdflatex"):
            raise SystemExit("pdflatex is not on the PATH. Leave out --latex to draw the plots without LaTeX.")
        os.environ["TZ"] = "UTC"  # no local time in the properties of the PDF
        time.tzset()
        self.latex = latex
        mpl.use("pgf" if latex else "agg")
        mpl.rcParams.update(
            {
                "font.family": "serif",
                "font.size": 8,
                "axes.linewidth": 0.6,
                "axes.edgecolor": LIGHT,
                "xtick.color": INK,
                "ytick.color": INK,
                "axes.labelcolor": INK,
                "text.color": INK,
                "xtick.major.width": 0.6,
                "ytick.major.width": 0.6,
            }
        )
        if latex:
            mpl.rcParams.update(
                {
                    "pgf.texsystem": "pdflatex",
                    "pgf.rcfonts": False,
                    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}",
                }
            )
        else:
            mpl.rcParams.update(
                {
                    "font.serif": ["STIXGeneral"],
                    "mathtext.fontset": "stix",
                    "axes.unicode_minus": True,
                    "pdf.fonttype": 42,
                }
            )

    def bold(self, text: str) -> dict:
        """Arguments for a text in bold."""
        return {"s": rf"\textbf{{{text}}}"} if self.latex else {"s": text, "fontweight": "bold"}

    def panel_title(self, ax, first: str, second: str) -> None:
        """A title of two lines above a panel, the first one in bold."""
        if self.latex:  # the invisible letters give every line the same height, so all titles stand level
            ax.set_title(
                rf"\shortstack{{\vphantom{{dq}}\textbf{{{first}}}\\\vphantom{{dq}}{second}}}", fontsize=8, pad=3
            )
            return
        for text, height, weight in ((second, 4.2, "normal"), (first, 13.4, "bold")):
            ax.annotate(
                text,
                (0.5, 1),
                (0, height),
                xycoords="axes fraction",
                textcoords="offset points",
                ha="center",
                va="baseline",
                fontsize=8,
                fontweight=weight,
            )

    def save(self, fig, target: Path) -> list[Path]:
        """The plot as PDF and, without LaTeX, also as PNG with twice the resolution of a usual screen."""
        target.parent.mkdir(parents=True, exist_ok=True)
        made = [target.with_suffix(".pdf")]
        fig.savefig(
            made[0], **({} if self.latex else {"metadata": PDF_INFO, "bbox_inches": "tight", "pad_inches": 0.05})
        )
        if not self.latex:
            made.append(target.with_suffix(".png"))
            fig.savefig(
                made[1], dpi=260, facecolor="white", metadata={"Software": None}, bbox_inches="tight", pad_inches=0.05
            )
        mpl.pyplot.close(fig)
        return made
