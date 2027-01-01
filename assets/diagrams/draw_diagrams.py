"""Draw the diagrams of the documentation: edit this file, run it, and every diagram is written again as SVG.

    python assets/diagrams/draw_diagrams.py          # the SVG files; needs nothing but Python
    python assets/diagrams/draw_diagrams.py --png    # also the PNG files that the documentation shows; needs playwright with Chromium

The colors are those of the plots: orange for the focus, blue for a second role, grays for the rest. White ground, so that the diagrams are
readable in light and dark mode.
"""

import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK, MUTED, SOFT, RULE, ACC, ACCT, BLUE, BLUET, PAPER, PANEL = (
    "#333333",
    "#5F5F5F",
    "#6E6E6E",
    "#8A8A8A",
    "#C1500A",
    "#FDF2EA",
    "#0072B2",
    "#EAF3FA",
    "#FFFFFF",
    "#F6F6F6",
)
SANS, MONO = "Geist, Inter, 'Helvetica Neue', Arial, sans-serif", "'Geist Mono', Menlo, Consolas, monospace"

DRAWN: dict[str, str] = {}


def t(x, y, s, size=13, fill=INK, w=400, a="start", mono=False, extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{w}" text-anchor="{a}" font-family="{MONO if mono else SANS}"{extra}>{escape(s)}</text>'


def box(x, y, w, h, name, lines=(), code="", kind="step"):
    fill, stroke, sw = {
        "step": (PAPER, RULE, 1),
        "focus": (ACCT, ACC, 1.6),
        "store": (PANEL, RULE, 1),
        "blue": (BLUET, BLUE, 1.2),
    }[kind]
    cx, n = x + w / 2, 1 + len(lines) + bool(code)
    y0 = y + h / 2 - (18 * n) / 2 + 14
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{PAPER}"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>',
        t(f"{cx:g}", f"{y0:g}", name, 15, INK, 600, "middle"),
    ]
    for i, s in enumerate(lines):
        out.append(t(f"{cx:g}", f"{y0 + 18 * (i + 1):g}", s, 12.5, MUTED, 400, "middle"))
    if code:
        out.append(t(f"{cx:g}", f"{y0 + 18 * (len(lines) + 1):g}", code, 11.5, MUTED, 400, "middle", True))
    return "\n".join(out)


def path(pts, color=SOFT, dash=False, r=8, width=1.4):
    d = [f"M{pts[0][0]:g},{pts[0][1]:g}"]
    for i in range(1, len(pts) - 1):
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1 : i + 2]
        s = lambda a, b: (b > a) - (b < a)
        d.append(
            f"L{x1 - r * s(x0, x1):g},{y1 - r * s(y0, y1):g} Q{x1:g},{y1:g} {x1 + r * s(x1, x2):g},{y1 + r * s(y1, y2):g}"
        )
    d.append(f"L{pts[-1][0]:g},{pts[-1][1]:g}")
    m = {SOFT: "arrow", ACC: "arrow-accent", BLUE: "arrow-link"}[color]
    return f'<path d="{" ".join(d)}" fill="none" stroke="{color}" stroke-width="{width}"{" stroke-dasharray=" + chr(34) + "5,4" + chr(34) if dash else ""} marker-end="url(#{m})"/>'


def label(x, y, s, a="middle"):
    """x, y: middle of the text line"""
    w = 7.2 * len(s) + 8
    x0 = x - w / 2 if a == "middle" else x - 4
    return f'<rect x="{x0:g}" y="{y - 7:g}" width="{w:g}" height="14" rx="2" fill="{PAPER}"/>' + t(
        f"{x:g}", f"{y + 4:g}", s, 11, SOFT, 400, a, True, ' letter-spacing="0.04em"'
    )


def page(slug, title, desc, w, h, body):
    marks = "".join(
        f'<marker id="{i}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="{c}"/></marker>'
        for i, c in (("arrow", SOFT), ("arrow-accent", ACC), ("arrow-link", BLUE))
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="{slug}-title {slug}-desc" style="min-width:{w}px">
<title id="{slug}-title">{escape(title)}</title>
<desc id="{slug}-desc">{escape(desc)}</desc>
<defs>{marks}</defs>
<rect width="100%" height="100%" fill="{PAPER}"/>
{body}
</svg>"""
    (HERE / f"{slug}.svg").write_text(svg + "\n")
    DRAWN[slug] = svg


C, W = (24, 264, 504, 744), 192  # columns
mid = lambda c: C[c] + W / 2


def overview():
    R, H = (28, 188, 348), 96
    y = lambda r: R[r] + H / 2
    b = [
        path([(C[0] + W, y(0)), (C[1], y(0))]),
        path([(C[1] + W, y(0)), (C[2], y(0))]),
        path([(C[2] + W, y(0)), (C[3], y(0))]),
        path([(mid(0), R[0] + H), (mid(0), R[1])]),
        path([(C[0] + W, y(1)), (C[1], y(1))]),
        path([(C[1] + W, y(1)), (C[2], y(1))]),
        path([(C[2] + W, y(1)), (C[3], y(1))], ACC),
        path([(mid(1), R[1] + H), (mid(1), y(2)), (C[2], y(2))]),
        path([(C[2] + W, y(2)), (mid(3), y(2)), (mid(3), R[1] + H)], ACC),
        path([(mid(1), R[1]), (mid(1), R[1] - 32), (mid(2), R[1] - 32), (mid(2), R[0] + H)], dash=True),
        label((mid(1) + mid(2)) / 2, R[1] - 46, "RETRAINS TOO"),
        box(C[0], R[0], W, H, "Trust graph", ("trust and distrust edges",), "data/graphs", "store"),
        box(C[1], R[0], W, H, "Original model", ("trained on all nodes",), "fast_trainer.py"),
        box(C[2], R[0], W, H, "Unlearning", ("five methods, one control",), "unlearning/methods.py"),
        box(
            C[3],
            R[0],
            W,
            H,
            "Rating of a method",
            ("kept, removed, left,", "next to exact retraining"),
            "analysis/planned.py",
        ),
        box(C[0], R[1], W, H, "Random split", ("audited nodes in five", "groups, 96 times"), "core/world.py"),
        box(C[1], R[1], W, H, "Five models", ("each one trained without", "one group of nodes"), "fast_trainer.py"),
        box(C[2], R[1], W, H, "Fit", ("how well a model fits", "the edges of a node"), "analysis/planned.py"),
        box(
            C[3],
            R[1],
            W,
            H,
            "Crossed test",
            ("trace or success,", "by a permutation test"),
            "core/crossed_test.py",
            "focus",
        ),
        box(C[2], R[2], W, H, "Four adversaries", ("how often each one", "guesses right"), "attacks/"),
    ]
    page(
        "overview",
        "Overview of the experiments",
        "A trust graph gives an original model and, for each random split, five models that each lack one group of nodes. Their fit and the success of four adversaries go into the crossed test. Unlearning methods start from the original model and from the retrained models and are rated against exact retraining.",
        960,
        472,
        "\n".join(b),
    )


def crossed():
    b, CW, CH = [], 36, 30

    def cell(x, y, out, w=CW, h=CH):
        return f'<rect x="{x}" y="{y}" width="{w - 4}" height="{h - 4}" rx="3" fill="{PAPER if out else BLUET}" stroke="{ACC if out else BLUE}" stroke-width="{1.8 if out else 1}"/>'

    X = (24, 344, 664)
    for (
        x,
        n,
        head,
    ) in zip(X, "123", ("Train five models", "Compare the fit", "Shuffle the reference")):
        b += [t(x, 36, n, 15, ACC, 600), t(x + 18, 36, head, 15, INK, 600)]
    # 1: models x groups
    gx, gy = X[0] + 76, 92
    b.append(t(gx + 2.5 * CW - 2, 68, "model", 12.5, MUTED, 400, "middle"))
    for m in range(5):
        b.append(t(gx + m * CW + 16, 86, str(m + 1), 12.5, MUTED, 400, "middle"))
        b.append(t(gx - 10, gy + m * CH + 18, f"group {m + 1}", 12.5, MUTED, 400, "end"))
        b += [cell(gx + k * CW, gy + m * CH, k == m) for k in range(5)]
    b += [
        t(X[0], 274, "Each audited node belongs to one group,", 12.5, MUTED),
        t(X[0], 292, "so exactly one model never saw its edges.", 12.5, MUTED),
    ]
    # 2: one node of group 2
    b.append(t(X[1], 68, "a node of group 2, all its edges put back", 12.5, MUTED))
    b += [cell(X[1] + 44 + k * CW, 92, k == 1) for k in range(5)]
    b += [
        t(X[1] + 8, 156, "trace  =", 15, INK, 600),
        f'<rect x="{X[1] + 76}" y="136" width="148" height="32" rx="6" fill="{BLUET}" stroke="{BLUE}"/>',
        t(X[1] + 150, 157, "mean fit of the four", 12.5, INK, 400, "middle"),
        t(X[1] + 56, 200, "−", 17, INK, 600, "middle"),
        f'<rect x="{X[1] + 76}" y="180" width="148" height="32" rx="6" fill="{PAPER}" stroke="{ACC}" stroke-width="1.8"/>',
        t(X[1] + 150, 201, "fit of the one", 12.5, INK, 400, "middle"),
        t(X[1], 256, "Averaged over nodes and 96 splits.", 12.5, MUTED),
        t(X[1], 274, "An adversary gives the same table with its", 12.5, MUTED),
        t(X[1], 292, "success in place of the difference in fit.", 12.5, MUTED),
    ]
    # 3: shuffles
    for i, (k, name) in enumerate(((1, "true"), (3, "shuffle 1"), (0, "shuffle 2"), (4, "shuffle 3"))):
        y = 62 + i * 34
        b.append(t(X[2] + 66, y + 18, name, 12.5, INK if not i else MUTED, 600 if not i else 400, "end"))
        b += [cell(X[2] + 76 + j * CW, y, j == k) for j in range(5)]
    b += [
        t(X[2] + 66, 212, "…", 15, MUTED, 400, "end"),
        t(X[2] + 76, 212, "10,000 shuffles", 12.5, MUTED),
        t(X[2], 256, "p = share of shuffles whose mean is at", 12.5, MUTED),
        t(X[2], 274, "least as far from zero as the true one.", 12.5, MUTED),
        t(X[2], 292, "The scores may have any distribution.", 12.5, MUTED),
    ]
    for x in (X[1] - 20, X[2] - 20):
        b.append(f'<line x1="{x}" y1="24" x2="{x}" y2="296" stroke="#D8D8D8"/>')
    b += [
        '<line x1="24" y1="316" x2="936" y2="316" stroke="#D8D8D8"/>',
        cell(24, 332, False, 28, 24),
        t(56, 346, "trained with the edges of this group", 12.5, MUTED),
        cell(312, 332, True, 28, 24),
        t(344, 346, "trained without them: the reference model of the group", 12.5, MUTED),
    ]
    page(
        "crossed-test",
        "The crossed test",
        "Five models each lack one group of nodes. The trace of a node is the mean fit of the four models that trained on it minus the fit of the one that did not. Shuffling which model counts as the reference shows how large the difference becomes by chance.",
        960,
        372,
        "\n".join(b),
    )


def model():
    b, y, H = [], 52, 104
    yc = y + H / 2
    b += [t(24, 28, "One model", 15, INK, 600), t(108, 28, "59,904 weights", 12.5, MUTED)]
    b += [path([(C[i] + W, yc), (C[i + 1], yc)]) for i in range(3)]
    b += [
        box(
            C[0],
            y,
            W,
            H,
            "Input features",
            ("a random draw per node,", "smoothed over the graph"),
            "trustmodel/utils.py",
            "store",
        ),
        box(
            C[1],
            y,
            W,
            H,
            "Message passing",
            ("3 layers per snapshot,", "along edges, with labels"),
            "structure_layer.py",
        ),
        box(
            C[2],
            y,
            W,
            H,
            "Temporal layer",
            ("joins the snapshots: state", "space and sparse attention"),
            "trustmodel/s3r.py",
        ),
        box(C[3], y, W, H, "Head", ("scores a pair of nodes:", "trust or distrust"), "local_model.py", "focus"),
    ]
    # time axis
    b += [
        t(24, 208, "Training", 15, INK, 600),
        t(92, 208, "22 snapshots in time order, cut into four periods, one client each", 12.5, MUTED),
    ]
    x, S, top, centers = 24, 26, 228, []
    for c, n in enumerate((6, 6, 5, 5)):
        x0 = x
        for k in range(n):
            last = k == n - 1
            b.append(
                f'<rect x="{x}" y="{top}" width="{S - 4}" height="28" rx="3" fill="{PAPER if last else BLUET}" stroke="{RULE if last else BLUE}"{" stroke-dasharray=" + chr(34) + "3,2" + chr(34) if last else ""}/>'
            )
            x += S
        centers.append((x0 + x - 4) / 2)
        b.append(t(f"{centers[-1]:g}", top + 48, f"client {c + 1}", 12.5, MUTED, 400, "middle"))
        x += 16
    end = x - 8
    b.insert(0, f'<rect x="12" y="{top - 10}" width="{end - 12}" height="68" rx="6" fill="{PAPER}" stroke="{RULE}"/>')
    b += [
        path([(end, 240), (C[3], 240)]),
        path([(C[3], 262), (end, 262)], dash=True),
        label((end + C[3]) / 2, 226, "WEIGHTS"),
        label((end + C[3]) / 2, 276, "AVERAGE"),
        box(C[3], 210, W, 84, "Server", ("averages the four clients,", "50 rounds"), "fast_trainer.py"),
    ]
    b += [
        '<line x1="24" y1="308" x2="936" y2="308" stroke="#D8D8D8"/>',
        f'<rect x="24" y="324" width="22" height="20" rx="3" fill="{BLUET}" stroke="{BLUE}"/>',
        t(56, 339, "edges in the loss", 12.5, MUTED),
        f'<rect x="184" y="324" width="22" height="20" rx="3" fill="{PAPER}" stroke="{RULE}" stroke-dasharray="3,2"/>',
        t(
            216,
            339,
            "last snapshot of a client: never in the loss, used to measure utility and as a control",
            12.5,
            MUTED,
        ),
    ]
    page(
        "model",
        "The trust model and its training",
        "Random node features pass through three message-passing layers for each snapshot, a temporal layer and a head that scores a pair of nodes as trust or distrust. Four clients, one per period, train locally and a server averages their weights for 50 rounds.",
        960,
        364,
        "\n".join(b),
    )


def pipeline():
    R, H = (52, 196, 340), 84
    y = lambda r: R[r] + H / 2
    b = [
        path([(C[0] + W, y(0)), (C[1], y(0))]),
        path([(mid(1), R[1]), (mid(1), R[0] + H)]),
        path([(C[1] + W, y(0)), (C[2], y(0))], dash=True),
        path([(C[2] + W, y(0)), (C[3], y(0))]),
        path([(mid(2), R[0] + H), (mid(2), R[1])], ACC),
        path([(C[2] + W, y(1)), (C[3], y(1))], ACC),
        path([(mid(2), R[2]), (mid(2), R[1] + H)], dash=True),
        path([(mid(3), R[1] + H), (mid(3), R[2])], ACC),
        path([(C[2] + W, y(2)), (C[3], y(2))]),
        label(mid(2) + 12, (R[1] + H + R[2]) / 2, "COMPARE", "start"),
        t(24, 28, "Run the experiments", 15, INK, 600),
        t(180, 28, "1,395 core-hours for all", 12.5, MUTED),
        t(24, R[2] + 20, "Check the paper", 15, ACC, 600),
        t(24, R[2] + 42, "Follow the orange arrows. They start at the archived", 12.5, MUTED),
        t(24, R[2] + 60, "scores, train nothing and take about two minutes.", 12.5, MUTED),
        box(C[0], R[0], W, H, "queue_runs.py", ("one file per run:", "24,783 in all"), "scripts/"),
        box(C[1], R[0], W, H, "run_queue.py", ("trains, unlearns, attacks,", "one run per core"), "scripts/"),
        box(C[2], R[0], W, H, "results/scores", ("the archived scores of", "all models of the paper"), "", "focus"),
        box(C[3], R[0], W, H, "independent_check.py", ("the main result", "without our code"), ""),
        box(C[1], R[1], W, H, "Inputs", ("graphs, parameters,", "code of other authors"), "data/ configs/", "store"),
        box(C[2], R[1], W, H, "reproduce.py", ("computes all numbers,", "tables and plots"), "scripts/"),
        box(C[3], R[1], W, H, "results/reproduced", ("your own results:", "4,180 numbers"), "", "store"),
        box(C[2], R[2], W, H, "results/reference", ("the same numbers", "as the paper has them"), "", "store"),
        box(C[3], R[2], W, H, "show.py", ("any table, figure or", "section as text"), "make_figures.py"),
    ]
    page(
        "pipeline",
        "From the runs to the numbers of the paper",
        "Runs are listed by queue_runs.py and worked off by run_queue.py in a folder of their own. The scores of the paper's runs are archived in results/scores. From them, reproduce.py computes all numbers, compares them with results/reference and writes them to results/reproduced, and show.py prints any table, figure or section.",
        960,
        448,
        "\n".join(b),
    )


def zone(x, y, w, h, title):
    return [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{PANEL}" stroke="#D8D8D8"/>',
        t(x + 16, y + 24, title, 13, INK, 600),
    ]


def threat():
    top, high, BW, BH, rows = 24, 332, 208, 72, (68, 164, 260)
    X = (24, 336, 648)
    b = [
        *zone(X[0], top, 240, high, "Operator"),
        *zone(X[1], top, 240, high, "Released"),
        *zone(X[2], top, 288, high, "Adversary, after the deletion"),
    ]
    left, mid_x = X[0] + 16, X[1] + 16
    b += [
        f'<line x1="300" y1="12" x2="300" y2="368" stroke="{BLUE}" stroke-width="1.6" stroke-dasharray="7,5"/>',
        t(308, 20, "trust boundary", 12, BLUE, 600),
    ]
    for k, r in enumerate(rows):
        if k != 1:  # the original model is not released
            b.append(path([(left + BW, r + BH / 2), (mid_x, r + BH / 2)], BLUE))
        b.append(path([(mid_x + BW, r + BH / 2), (X[2] + 16, r + BH / 2)]))
        if k < 2:
            b.append(path([(left + BW / 2, r + BH), (left + BW / 2, rows[k + 1])]))
    b += [
        box(left, rows[0], BW, BH, "Graph with all edges", ("holds the edges of node u",), "", "step"),
        box(left, rows[1], BW, BH, "Original model", ("trained on all edges, not released",), "", "step"),
        box(left, rows[2], BW, BH, "Unlearning method", ("is asked to delete u",), "", "step"),
        box(mid_x, rows[0], BW, BH, "Current graph", ("u is there, without edges",), "", "blue"),
        box(mid_x, rows[1], BW, BH, "Random draw", ("behind the input features",), "", "blue"),
        box(mid_x, rows[2], BW, BH, "Released model", ("with all its weights",), "", "blue"),
    ]
    x, bw = X[2] + 16, 256
    b.append(f'<rect x="{x}" y="{rows[0]}" width="{bw}" height="264" rx="6" fill="{PAPER}" stroke="{RULE}"/>')
    b.append(t(x + 12, rows[0] + 22, "what it knows about u; what it wants", 12, MUTED))
    for k, (name, knows, wants) in enumerate(
        (
            ("Stranger", "that u existed", "its partners"),
            ("Acquaintance", "half of its partners", "the other partners"),
            ("Observer", "all edges, no labels", "the distrust edges"),
            ("Insider", "all edges and labels", "trained on u?"),
        )
    ):
        yy = rows[0] + 36 + 46 * k
        b.append(
            f'<rect x="{x + 12}" y="{yy + 6}" width="6" height="32" rx="2" fill="{ACC}" opacity="{0.25 + 0.25 * k}"/>'
        )
        b += [t(x + 28, yy + 18, name, 13, INK, 600), t(x + 28, yy + 34, f"{knows}; {wants}", 12, MUTED)]
    b += [
        t(x + 12, rows[0] + 240, "trains its own reference models on the", 12, MUTED),
        t(x + 12, rows[0] + 255, "current graph, which never saw the edges", 12, MUTED),
    ]
    b += [
        f'<rect x="24" y="380" width="912" height="72" rx="6" fill="{ACCT}" stroke="{ACC}" stroke-width="1.6"/>',
        t(40, 404, "Evaluator", 15, INK, 600),
        t(
            40,
            424,
            "works before a method is used, on a graph whose edges are all known, and may retrain. So the evaluator can put the edges of u back",
            12.5,
            MUTED,
        ),
        t(
            40,
            442,
            "and measure what a model holds (the trace), and can play all four adversaries on the same models.",
            12.5,
            MUTED,
        ),
    ]
    page(
        "threat-model",
        "Threat model and trust boundary",
        "The operator holds the graph with all edges, the original model and the unlearning method. Released are the current graph, the random draw behind the features and the model with its weights. Four adversaries differ in what they know about the deleted node. The evaluator holds everything and can retrain.",
        960,
        468,
        "\n".join(b),
    )


def data():
    R, H = (28, 180, 332), 96
    y = lambda r: R[r] + H / 2
    b = [
        *(path([(C[k] + W, y(0)), (C[k + 1], y(0))]) for k in range(3)),
        *(path([(C[k] + W, y(1)), (C[k + 1], y(1))]) for k in range(2)),
        path([(mid(2), R[0] + H), (mid(2), R[1])]),
        path([(mid(3), R[0] + H), (mid(3), R[1])]),
        path([(mid(2), R[1] + H), (mid(2), R[2])]),
        path([(C[2] + W, y(2)), (C[3], y(2))], ACC),
        path([(mid(3), R[1] + H), (mid(3), R[2])], ACC),
        box(C[0], R[0], W, H, "SNAP download", ("source, target,", "rating -10 to 10, time"), "", "store"),
        box(C[1], R[0], W, H, "Conversion", ("sorted by time; trust if", "the rating is positive"), "prepare_data.py"),
        box(C[2], R[0], W, H, "Two graphs", ("35,592 and", "24,186 edges"), "data/graphs", "store"),
        box(
            C[3],
            R[0],
            W,
            H,
            "22 snapshots",
            ("of equal length, cut into", "four clients: 6, 6, 5, 5"),
            "partitioned_edges.py",
        ),
        box(C[0], R[1], W, H, "Audited nodes", ("two sets: 265 and 94", "nodes each"), "data/audited_nodes", "store"),
        box(C[1], R[1], W, H, "Random groups", ("five per split,", "96 splits"), "core/world.py"),
        box(C[2], R[1], W, H, "Graph of one model", ("all edges except those", "of one group"), "core/world.py"),
        box(C[3], R[1], W, H, "Role of an edge", ("in the loss, later,", "or withheld"), "core/world.py"),
        box(
            C[2], R[2], W, H, "Input features", ("a random draw per node,", "smoothed over this graph"), "core/world.py"
        ),
        box(C[3], R[2], W, H, "Training", ("50 rounds,", "one model in 3 to 5 min"), "fast_trainer.py", "focus"),
        t(24, R[2] + 20, "Roles of the edges", 13, INK, 600),
        t(24, R[2] + 42, "in the loss: 29,679 (BitcoinOTC) and 20,955 (BitcoinAlpha)", 12.5, MUTED),
        t(24, R[2] + 60, "later: 5,913 and 3,231, in the last snapshot of a client, never trained on", 12.5, MUTED),
        t(24, R[2] + 78, "withheld: a quarter of the audited nodes' edges, in one kind of control runs", 12.5, MUTED),
    ]
    page(
        "data",
        "From the download to the training input",
        "The original files of SNAP are sorted by time and converted into two graphs. Each graph is cut into 22 snapshots and four clients. The audited nodes are divided into five random groups per split, and each model gets the graph without one group, with input features computed on that graph.",
        960,
        452,
        "\n".join(b),
    )


def modules():
    layers = (
        ("Commands", (("scripts/", "one script per step of the README"), ("Makefile", "the evaluation levels"))),
        (
            "Runs and analysis",
            (("runs/", "tasks, workers and their queue"), ("analysis/", "from scores to numbers, tables, plots")),
        ),
        (
            "Methods",
            (
                ("attacks/", "four adversaries, link attack"),
                ("unlearning/", "five methods, one control"),
                ("published/", "evaluations of other authors"),
            ),
        ),
        ("Foundation", (("core/", "crossed test; data, groups, seeds"), ("models/", "trust model, training, readout"))),
        (
            "Inputs",
            (
                ("configs/", "all parameters"),
                ("data/", "graphs, audited nodes"),
                ("results/scores", "archived scores"),
                ("third_party/", "downloads"),
            ),
        ),
    )
    b, yy = [], 24
    for k, (name, parts) in enumerate(layers):
        focus = name == "Foundation"
        b += [
            f'<rect x="24" y="{yy}" width="912" height="76" rx="8" fill="{PANEL}" stroke="#D8D8D8"/>',
            t(40, yy + 43, name, 13, INK, 600),
        ]
        x, w = 184, (736 - 12 * (len(parts) - 1)) / len(parts)
        for title, what in parts:
            hot = focus and title == "core/"
            b += [
                f'<rect x="{x:g}" y="{yy + 10}" width="{w:g}" height="56" rx="6" fill="{ACCT if hot else PAPER}" stroke="{ACC if hot else RULE}" stroke-width="{1.6 if hot else 1}"/>',
                t(f"{x + w / 2:g}", yy + 34, title, 13, INK, 600, "middle", True),
                t(f"{x + w / 2:g}", yy + 53, what, 12, MUTED, 400, "middle"),
            ]
            x += w + 12
        yy += 88
    b.append(
        t(
            24,
            yy + 8,
            "A layer uses itself and the layers below it. runs/, analysis/, attacks/, unlearning/, published/, core/ and models/ lie in src/blindbydesign.",
            12.5,
            MUTED,
        )
    )
    page(
        "modules",
        "Modules of the package",
        "Five layers: commands; runs and analysis; the methods, which are attacks, unlearning and published evaluations; the foundation with the crossed test and the trust model; and the inputs. Each layer uses itself and the layers below it.",
        960,
        yy + 24,
        "\n".join(b),
    )


def png():
    """Render every diagram with its web fonts, twice as large as on the page."""
    from playwright.sync_api import sync_playwright

    fonts = '<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;600&family=Geist+Mono:wght@400;600&display=swap" rel="stylesheet">'
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for slug, svg in DRAWN.items():
            view = browser.new_page(viewport={"width": 1000, "height": 700}, device_scale_factor=2)
            view.set_content(
                f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">{fonts}<style>body{{margin:0}}</style></head><body>{svg}</body></html>',
                wait_until="networkidle",
            )
            view.evaluate("document.fonts.ready")
            view.locator("svg").first.screenshot(path=str(HERE / f"{slug}.png"))
        browser.close()


if __name__ == "__main__":
    for diagram in (overview, crossed, model, pipeline, threat, data, modules):
        diagram()
    if "--png" in sys.argv[1:]:
        png()
    print("wrote", ", ".join(DRAWN))
