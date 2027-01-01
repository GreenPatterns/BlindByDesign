"""The decision rule and the stop rule on what exact retraining leaves (docs/PLAN.md, point 25 (e) to (g)), over both graphs.

Reads <dataset>_more_exact_left.json of both graphs, prints the report and writes exact_rule.json.
"""

from __future__ import annotations

import json

from blindbydesign.analysis.reproduction import GRAPHS
from blindbydesign.core.crossed_test import holm
from blindbydesign.paths import RESULTS

LEFT = ("all", "distrust")  # the columns "Trace left" of Figure 3, once per graph
KNOWN = {
    ("bitcoinotc", "all"): 9.3,
    ("bitcoinotc", "distrust"): 56.3,
    ("bitcoinalpha", "all"): 18.3,
    ("bitcoinalpha", "distrust"): 178.8,
}  # printed traces of the 24 rating splits


def main() -> None:
    found = {d: json.loads((RESULTS / f"{d}_more_exact_left.json").read_text()) for d in GRAPHS}
    show = (
        lambda r,
        scale: f"{scale * r['estimate']:8.3f} [{scale * r['ci'][0]:.3f}, {scale * r['ci'][1]:.3f}] p={r['p_t']:.4f}"
    )
    for d, r in found.items():
        print(f"\n{d}: {r['splits']} splits. Exact retraining (mnat per edge; success of the adversaries)")
        for k, e in r["exact"].items():
            if "T1" in e:
                print(
                    f"  {k:9s} T1 {show(e['T1'], 1000)} | T2 {show(e['T2'], 1000)}\n{'':12s}b {show(e['left'], 1000)}, {100 * e['share_of_trace']:.0f}% of T1"
                )
            else:
                print(f"  {k:9s} {show(e, 1)} ({e['splits']} splits)")
        print("  against exact retraining: value, D, interval, p, p after Holm per column")
        for m, e in {"original": r["original"], **r["methods"]}.items():
            for k, x in e.items():
                f = 1 if k in ("observer", "insider") else 1000
                print(
                    f"  {m:10s} {k:9s} {f * x['value']:9.3f}  D {f * x['D']:9.3f} [{f * x['ci'][0]:.3f}, {f * x['ci'][1]:.3f}] p={x['p']:.4f}"
                    + (f" Holm {r['holm'][k][m]:.4f}" if m != "original" else " (single test)")
                )
    family = holm(
        {f"{m}:{d}:{k}": found[d]["methods"][m][k]["p"] for d in found for m in found[d]["methods"] for k in LEFT}
    )
    differ = {
        m: [f"{d}:{k}" for d in found for k in LEFT if family[f"{m}:{d}:{k}"] < 0.05]
        for m in found["bitcoinotc"]["methods"]
    }
    share = {f"{d}:{k}": found[d]["exact"][k]["share_of_trace"] for d in found for k in LEFT}
    checks = {
        f"{d}:{k}": [1000 * found[d]["exact"][k]["T1_rating_splits"]["estimate"], v] for (d, k), v in KNOWN.items()
    }
    literal = holm(
        {
            f"{d}:{k}": e["literal_minus_b"]["p_t"]
            for d in found
            for k, e in found[d]["exact"].items()
            if "literal_minus_b" in e
        }
    )
    out = {
        "tests": len(family),
        "holm_all_tests": family,
        "differ_in": differ,
        "rule_holds": all(differ[m] for m in differ if m != "push"),
        "share_of_trace": share,
        "within_15_percent": all(abs(v) <= 0.15 for v in share.values()),
        "known_traces": checks,
        "known_traces_agree": all(abs(a - b) < 0.05 + 1e-9 for a, b in checks.values()),
        "literal_minus_b_holm": literal,
        "literal_agrees": all(p >= 0.05 for p in literal.values()),
    }
    (RESULTS / "exact_rule.json").write_text(json.dumps(out, indent=1))
    print("\n" + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
