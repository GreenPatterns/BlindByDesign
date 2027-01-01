"""Two separate processes with the same seeds must return the same arrays: two rounds of training and all six unlearning methods, and with other
arguments the published evaluations and TrustGuard with few epochs.

    python tests/known_answers/check_repeat.py training                            (9 minutes)
    python tests/known_answers/check_repeat.py gnndelete idea lethe trustguard     (3 minutes; needs scripts/fetch_third_party.py)
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"
RUN = """
import os, sys
os.environ["BBD_OUT"] = {folder!r}
sys.path.insert(0, {src!r})
import numpy as np, torch
torch.set_num_threads(1)
if {name!r} == "trustguard":
    from blindbydesign.published import trust_models
    trust_models.trustguard({data!r}, 3, epochs=2)
elif {name!r} == "training":
    from blindbydesign.models import fast_trainer as fasttrain
    from blindbydesign.unlearning import methods as unlearn
    from blindbydesign.core.world import World, feature_seed, init_seed
    w = World({data!r})
    every, b = np.ones(len(w.src), bool), fasttrain.Backbone(w.initial_model(0))
    start = b.flatten(w.initial_model(init_seed(3, 9)).state_dict())
    flat = fasttrain.train(b, start, w.features(every, feature_seed(3)), fasttrain.prepare(w, every), 2, w.args.epochs, w.args.lr, w.args.weight_decay)
    out = {{"flat": flat.numpy()}}
    for method, run in unlearn.METHODS.items():
        out.update({{f"{{method}}_{{k}}": np.asarray(v) for k, v in run(unlearn.request(w, b, flat, w.members(3, 0), feature_seed(3), 30)).items()}})
    np.savez({folder!r} + "/result.npz", **out)
else:
    from blindbydesign.published import evaluations
    evaluations.EVALUATIONS.get({name!r})
    np.savez({folder!r} + "/result.npz", **getattr(evaluations, {name!r})({data!r}, 3, *{extra!r}, **{few!r}))
"""
CASES = [
    ("training", "bitcoinotc", (), {}),
    ("training", "bitcoinalpha", (), {}),
    ("gnndelete", "DBLP", (), {"epochs": 4, "every": 2}),
    ("gnndelete", "PubMed", (), {"epochs": 4, "every": 2}),
    ("idea", "Cora", (), {"epochs": 20}),
    ("lethe", "Photo", ("easy",), {"epochs": 5, "probes": 10}),
    ("lethe", "Photo", ("hard",), {"epochs": 5, "probes": 10}),
    ("trustguard", "bitcoinalpha", (), {}),
]
CASES = [c for c in CASES if len(sys.argv) < 2 or c[0] in sys.argv[1:]]

with tempfile.TemporaryDirectory() as tmp:
    jobs = []
    for i, (name, data, extra, few) in enumerate(CASES):
        for again in (0, 1):
            folder = Path(tmp) / f"{i}_{again}"
            folder.mkdir()
            script = RUN.format(folder=str(folder), src=str(SRC), name=name, data=data, extra=extra, few=few)
            jobs.append(
                (
                    name,
                    data,
                    extra,
                    folder,
                    subprocess.Popen([sys.executable, "-W", "ignore", "-c", script], stderr=subprocess.PIPE, text=True),
                )
            )
    bad = []
    for *_, job in jobs:
        error = job.communicate()[1]
        if job.returncode:
            raise SystemExit(error[-2000:])
    for (name, data, extra, a, _), (*_, b, _) in zip(jobs[::2], jobs[1::2]):
        one, two = (dict(np.load(next(f.rglob("*.npz")), allow_pickle=False)) for f in (a, b))
        same = one.keys() == two.keys() and all(
            np.array_equal(one[k], two[k], equal_nan=one[k].dtype.kind == "f") for k in one
        )
        print(
            f"{' '.join((name, data, *extra)):24s} {len(one)} arrays, {'identical' if same else 'DIFFERENT: ' + str([k for k in one if not np.array_equal(one[k], two[k])])}"
        )
        if not same:
            bad.append(name)
        if name == "gnndelete" and not np.array_equal(one["stat_ratio"][:, -1], np.ones(len(one["stat_ratio"]))):
            bad.append("the ratio of the original model to itself is not 1")
raise SystemExit("not repeatable: " + ", ".join(bad) if bad else 0)
