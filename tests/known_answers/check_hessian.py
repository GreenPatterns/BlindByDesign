"""Why the influence update uses the Gauss-Newton matrix: the exact Hessian of the training loss is indefinite.

    python tests/known_answers/check_hessian.py <dataset> [splits]

For the first two splits, whose models are stored, or for the first `splits`: largest and smallest eigenvalue of the exact Hessian at the original model (power iteration, the second
one on the shifted matrix), and the size of GIF's recursion h <- v + h - H h / scale with that Hessian against the size of its start v.
Along a direction with a negative eigenvalue the recursion grows without bound. With the Gauss-Newton matrix it stays bounded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.core.world import BASE, feature_seed
from blindbydesign.runs.tasks import backbone, model_path, weights, world
from blindbydesign.unlearning import methods as unlearn


def main(dataset: str, splits: int = 2) -> None:
    torch.set_num_threads(1)
    w = world(dataset)
    for split in range(splits):
        r = unlearn.request(
            w,
            backbone(dataset),
            weights(model_path(dataset, "N", split, BASE)),
            w.members(split, 0),
            feature_seed(split),
            1,
        )
        theta = r.base.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(
            unlearn.class_weighted(r, r.before, r.b.named(theta)), theta, create_graph=True
        )
        times = lambda x: torch.autograd.grad(gradient, theta, x, retain_graph=True)[0]

        def top(shift: float, steps: int = 60) -> float:
            x = torch.from_numpy(np.random.default_rng(0).normal(size=len(theta))).float()
            for _ in range(steps):
                x = x / x.norm()
                y = times(x) - shift * x
                value, x = float(x @ y), y
            return value + shift

        first = top(0.0)  # the eigenvalue of largest size
        other = top(first)  # the one at the other end of the spectrum
        high, low = max(first, other), min(first, other)
        v, scale = (
            torch.autograd.grad(
                unlearn.class_weighted(r, r.before, r.b.named(theta))
                - unlearn.class_weighted(r, r.after, r.b.named(theta)),
                theta,
            )[0],
            1.1 * max(abs(high), abs(low)),
        )
        h, sizes = v.clone(), []
        for step in range(1, 301):
            h = v + h - times(h) / scale
            if step in (100, 300):
                sizes.append(float(h.norm() / v.norm()))
        print(
            f"{dataset} split {split}: eigenvalues from {low:.3g} to {high:.3g}; size of the recursion after 100 and 300 steps: {', '.join(f'{s:.3g}' for s in sizes)}",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
