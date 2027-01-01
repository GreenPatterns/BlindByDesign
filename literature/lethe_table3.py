"""Table 3 of Lethe (arXiv:2610.21869): link-stealing AUC (LS) on the model that never unlearned, on the exact retrain ("Gold")
and on the unlearning methods, as printed. Writes lethe_table3.json with the ranges used in the related work."""

import json
from pathlib import Path

GRAPHS = ("Photos", "Computers", "DBLP", "Flickr", "ogbn-arxiv")
LS = {
    "GCN": {
        "original": (0.639, 0.525, 0.733, 0.746, 0.833),
        "retrain": (0.635, 0.587, 0.729, 0.765, 0.833),
        "Finetuning": (0.714, 0.554, 0.733, 0.750, 0.829),
        "NegGrad": (0.597, 0.661, 0.732, 0.741, 0.829),
        "AdvNegGrad": (0.716, 0.807, 0.731, 0.741, 0.816),
        "UNSIR": (0.867, 0.838, 0.733, 0.749, 0.804),
        "BadTeaching": (0.734, 0.530, 0.733, 0.844, 0.815),
        "Scrub": (0.605, 0.839, 0.730, 0.726, 0.786),
        "FisherForg.": (0.623, 0.521, 0.730, 0.742, 0.832),
        "SSD": (0.670, 0.535, 0.734, 0.743, 0.826),
        "SalUn": (0.727, 0.543, 0.732, 0.855, 0.808),
        "IDEA": (0.641, 0.525, 0.705, 0.746, 0.833),
        "UtU": (0.639, 0.525, 0.733, 0.746, 0.833),
        "GNNDelete": (0.530, 0.826, 0.865, 0.625, 0.682),
    },
    "SGC": {
        "original": (0.538, 0.542, 0.600, 0.902, 0.533),
        "retrain": (0.542, 0.532, 0.552, 0.906, 0.534),
        "CGU": (0.621, 0.512, 0.613, 0.656, 0.505),
        "ScaleGUN": (0.604, 0.514, 0.510, 0.638, 0.506),
        "CEU": (0.538, 0.542, 0.600, 0.902, 0.533),
    },
}
gap = {a: [round(o - g, 3) for o, g in zip(t["original"], t["retrain"])] for a, t in LS.items()}
every = gap["GCN"] + gap["SGC"]
methods = {
    a: {
        g: (
            min(v[i] for k, v in t.items() if k not in ("original", "retrain")),
            max(v[i] for k, v in t.items() if k not in ("original", "retrain")),
        )
        for i, g in enumerate(GRAPHS)
    }
    for a, t in LS.items()
}
out = {
    "original_minus_retrain": gap,
    "smallest": min(every),
    "largest": max(every),
    "positive": sum(x > 0 for x in every),
    "settings": len(every),
    "within_two_hundredths": sum(abs(x) <= 0.02 for x in every),
    "retrain_lowest": min(min(t["retrain"]) for t in LS.values()),
    "retrain_highest": max(max(t["retrain"]) for t in LS.values()),
    "spread_of_methods": methods,
    "table": LS,
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k != "table"})
