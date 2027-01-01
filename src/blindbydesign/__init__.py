"""Blind by Design: the crossed test for traces of deleted nodes, the adversaries who read them, and the rating of unlearning methods.

Packages: core (the crossed test, data and splits), models (the trust model and its training), attacks, unlearning, published (evaluations and
trust models of other authors), analysis (from scores to the numbers, tables and plots of the paper), runs (the queue of training runs).
"""

import os
import warnings

# One process uses one core: the work is split into many small tasks, and more threads would only slow them down. NumPy and PyTorch read these
# settings when they are imported. Set them yourself to change them.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")

from blindbydesign.core.crossed_test import class_centred, crossed, holm, others_minus_own

__all__ = ["class_centred", "crossed", "holm", "others_minus_own"]
