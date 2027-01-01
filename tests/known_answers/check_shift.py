"""Is the crossed test valid with one shift per USER and model? Claim: yes for a rank reading (stranger), no for the insider. The observer needs one shift per model: see check_theorem.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from blindbydesign.attacks.partner_search import auc_rows
from blindbydesign.core.crossed_test import crossed

rng = np.random.default_rng(3)
M, U, S, R = 5, 20, 4, 1500


def run(kind, shifted):
    p, t = [], []
    for r in range(R):
        D, own = np.zeros((S, U, M)), np.stack([rng.permutation(np.arange(U) % M) for _ in range(S)])
        for s in range(S):
            shift = (
                np.where(own[s][:, None] == np.arange(M), 1.0, 0.0) if shifted else np.tile(rng.normal(0, 1, M), (U, 1))
            )  # shift that depends on the user's own reference
            if kind == "stranger":
                n = 12
                lab = np.r_[np.ones(3, int), np.zeros(n - 3, int)]
                x = rng.normal(0, 1, (U, M, n)) + shift[..., None]
                for u in range(U):
                    d = (x[u][:, None] - x[u][None]).reshape(-1, n)
                    D[s, u] = (auc_rows(d, lab).reshape(M, M).sum(0) - 0.5) / (M - 1)
            else:
                f = rng.normal(0, 1, (U, M)) + shift
                f -= f.mean(0)
                D[s] = ((f[..., None] > f[..., None, :]) + 0.5 * (f[..., None] == f[..., None, :])).sum(1) / (
                    M - 1
                ) - 0.5 / (M - 1)
        out = crossed(D, own, centre=0.5, draws=199, seed=r)
        p.append(out["p"])
        t.append(out["estimate"])
    return np.mean(np.array(p) <= 0.05), np.mean(t)


R, bad = 400, 0
for kind in ("stranger", "insider"):
    for shifted in (False, True):
        rate, mean = run(kind, shifted)
        print(
            f"{kind:9s} {'shift per user and model' if shifted else 'shift per model':25s} rejection at 5%: {rate:.3f}   mean of T: {mean:.4f}"
        )
        valid = rate <= 0.05 + 4 * (0.05 * 0.95 / R) ** 0.5 and abs(mean - 0.5) < 0.01
        bad += valid == (kind == "insider" and shifted)
raise SystemExit(int(bad))
