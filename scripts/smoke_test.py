"""Check the installation in about a minute: packages, files, configuration, the crossed test, the stored scores and the training.

    python scripts/smoke_test.py

Every line must begin with "ok". The command writes nothing.
"""

import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def packages() -> str:
    """The pinned packages are installed in the pinned versions."""
    wrong = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if "==" in line and not line.startswith(("#", "-")):
            name, wanted = line.split("#")[0].strip().split("==")
            try:
                found = version(name).split("+")[0]
            except PackageNotFoundError:
                found = "nothing"
            if found != wanted.split("+")[0]:
                wrong.append(f"{name}: {found} instead of {wanted}")
    if wrong:
        raise RuntimeError("; ".join(wrong) + ". Run: pip install -r requirements.txt")
    return f"Python {sys.version.split()[0]}"


def files() -> str:
    """All files that SHA256SUMS lists are there and not empty. `sha256sum --quiet -c SHA256SUMS` also compares their contents."""
    listed = [line.split("  ", 1)[1] for line in (ROOT / "SHA256SUMS").read_text().splitlines()]
    missing = [
        f
        for f in listed
        if not (ROOT / f).exists() or ((ROOT / f).stat().st_size == 0 and not f.endswith("__init__.py"))
    ]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(listed)} files are missing or empty, for example {missing[0]}. Download the repository again."
        )
    return f"{len(listed)} files"


def configuration() -> str:
    """The configuration files hold all keys, and both graphs load."""
    from blindbydesign import config
    from blindbydesign.analysis.reproduction import GRAPHS
    from blindbydesign.core.world import World

    for name in config.EXPECTED:
        config.load(name)
    return ", ".join(f"{g}: {len(World(g).src):,} edges" for g in GRAPHS)


def crossed_test() -> str:
    """The crossed test finds an effect that was put in, and none where there is none."""
    import numpy as np

    from blindbydesign import crossed, others_minus_own

    rng = np.random.default_rng(0)
    own = np.stack([rng.permutation(np.arange(100) % 5) for _ in range(40)])
    noise = rng.normal(size=(40, 100, 5))
    found, none = (
        crossed(others_minus_own(noise - 0.2 * (own[..., None] == np.arange(5))), own),
        crossed(others_minus_own(noise), own),
    )
    if not (abs(found["estimate"] - 0.2) < 0.06 and found["p"] < 0.001 and none["p"] > 0.05):
        raise RuntimeError(
            f"unexpected result: {found['estimate']:.3f} (p = {found['p']:.4f}) and {none['estimate']:.3f} (p = {none['p']:.4f})"
        )
    return f"effect 0.2 put in, {found['estimate']:.3f} found (p = {found['p']:.4f}); without an effect p = {none['p']:.2f}"


def stored_model() -> str:
    """A stored model gives its stored scores."""
    import numpy as np
    import torch

    from blindbydesign.core.world import World, feature_seed
    from blindbydesign.models.fast_trainer import Backbone
    from blindbydesign.models.readout import EdgeReader
    from blindbydesign.paths import ARCHIVE

    w = World("bitcoinalpha")
    b, stored = Backbone(w.initial_model(0)), np.load(ARCHIVE / "models/bitcoinalpha/N/s000_g0.npz")
    got = EdgeReader(w)(
        b, b.named(torch.from_numpy(stored["flat"])), w.features(np.ones(len(w.src), bool), feature_seed(0))
    )
    far = float(np.nanmax(np.abs(got - stored["logits"])))
    if far > 1e-3:
        raise RuntimeError(f"the logits differ by up to {far:.2g}")
    return f"largest difference of a logit {far:.0e}"


def training() -> str:
    """One round of training lowers the loss on the training edges."""
    import numpy as np
    import torch

    from blindbydesign.core.world import World, feature_seed, init_seed
    from blindbydesign.models import fast_trainer as ft

    w = World("bitcoinalpha")
    b, keep = ft.Backbone(w.initial_model(0)), np.ones(len(w.src), bool)
    start, features, clients = (
        b.flatten(w.initial_model(init_seed(0, 9)).state_dict()),
        w.features(keep, feature_seed(0)),
        ft.prepare(w, keep),
    )
    loss = lambda flat: float(np.mean([b.loss(b.named(flat), features, c.steps[-1], c.shots).item() for c in clients]))
    with torch.no_grad():
        before = loss(start)
    flat = ft.train(b, start, features, clients, 1, w.args.epochs, w.args.lr, w.args.weight_decay)
    with torch.no_grad():
        after = loss(flat)
    if not after < before:
        raise RuntimeError(f"the loss went from {before:.3f} to {after:.3f}")
    return f"loss {before:.3f} before, {after:.3f} after one round"


def main() -> int:
    bad = 0
    for check in (packages, files, configuration, crossed_test, stored_model, training):
        start, name = time.time(), check.__name__.replace("_", " ")
        try:
            print(f"ok      {name:14s} {check()} ({time.time() - start:.0f} s)", flush=True)
        except (RuntimeError, OSError, ImportError, SystemExit) as problem:
            bad += 1
            print(f"FAILED  {name:14s} {problem}", flush=True)
    print("the installation works" if not bad else f"{bad} checks failed; see docs/TROUBLESHOOTING.md")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
