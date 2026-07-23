"""Per-band normalization shared by training and evaluation.

Per-tile, per-band z-score keeps the pipeline stat-free (no dataset-wide
mean/std files to ship to the cluster) while giving the frozen Prithvi
encoder inputs on a sane scale. Applied identically at train and test time.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-6


def normalize_composite(composite: np.ndarray) -> np.ndarray:
    """Z-score each band of a (C, H, W) composite independently.

    Returns a new array; the input is not modified. Depression depth is
    intentionally NOT normalized (DAG gates on absolute depth), so callers
    must split it off before calling this.
    """
    mean = composite.mean(axis=(1, 2), keepdims=True)
    std = composite.std(axis=(1, 2), keepdims=True)
    return (composite - mean) / (std + _EPS)
