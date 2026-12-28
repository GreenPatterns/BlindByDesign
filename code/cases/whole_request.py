"""The published evaluations with the whole request as one group: a model on all edges and an exact retrain of the request.

    python cases/whole_request.py <gnndelete|idea|lethe> <dataset> <split> [easy|hard]

evaluations.py compares models that lack one fifth of the deleted edges each, as the crossed test needs. The published protocol
compares with a retrain that lacks all of them. The forget sets are the same as there; the training seeds are not paired.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluations  # noqa: E402


def main() -> None:
    torch.set_num_threads(1)
    evaluations.GROUPS = 1  # one group: column 0 is the retrain without the forget set, column 1 the original model
    name, dataset, split, *rest = sys.argv[1:]
    out = evaluations.EVALUATIONS[name](dataset, int(split), *rest)
    path = evaluations.OUT / "cases" / "_".join(["whole", name, dataset, *rest]) / f"s{int(split):03d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)


if __name__ == "__main__":
    main()
