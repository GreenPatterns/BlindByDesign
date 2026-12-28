"""Table 3 of Lethe (arXiv:2610.21869): link-stealing AUC (LS) on the model that never unlearned, on the exact retrain ("Gold")
and on the unlearning methods, as printed. Writes lethe_table3.json with the ranges used in the related work."""
import json
from pathlib import Path

GRAPHS = ("Photos", "Computers", "DBLP", "Flickr", "ogbn-arxiv")
LS = {
    "GCN": {"original": (.639, .525, .733, .746, .833), "retrain": (.635, .587, .729, .765, .833),
            "Finetuning": (.714, .554, .733, .750, .829), "NegGrad": (.597, .661, .732, .741, .829), "AdvNegGrad": (.716, .807, .731, .741, .816),
            "UNSIR": (.867, .838, .733, .749, .804), "BadTeaching": (.734, .530, .733, .844, .815), "Scrub": (.605, .839, .730, .726, .786),
            "FisherForg.": (.623, .521, .730, .742, .832), "SSD": (.670, .535, .734, .743, .826), "SalUn": (.727, .543, .732, .855, .808),
            "IDEA": (.641, .525, .705, .746, .833), "UtU": (.639, .525, .733, .746, .833), "GNNDelete": (.530, .826, .865, .625, .682)},
    "SGC": {"original": (.538, .542, .600, .902, .533), "retrain": (.542, .532, .552, .906, .534),
            "CGU": (.621, .512, .613, .656, .505), "ScaleGUN": (.604, .514, .510, .638, .506), "CEU": (.538, .542, .600, .902, .533)},
}
gap = {a: [round(o - g, 3) for o, g in zip(t["original"], t["retrain"])] for a, t in LS.items()}
every = gap["GCN"] + gap["SGC"]
methods = {a: {g: (min(v[i] for k, v in t.items() if k not in ("original", "retrain")), max(v[i] for k, v in t.items() if k not in ("original", "retrain")))
               for i, g in enumerate(GRAPHS)} for a, t in LS.items()}
out = {"original_minus_retrain": gap, "smallest": min(every), "largest": max(every), "positive": sum(x > 0 for x in every), "settings": len(every),
       "within_two_hundredths": sum(abs(x) <= 0.02 for x in every), "retrain_lowest": min(min(t["retrain"]) for t in LS.values()),
       "retrain_highest": max(max(t["retrain"]) for t in LS.values()), "spread_of_methods": methods, "table": LS}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k != "table"})
