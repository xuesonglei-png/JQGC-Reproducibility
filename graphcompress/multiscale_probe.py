"""Depth-specific and tied linear readouts of the same frozen diffusion blocks."""

import numpy as np
from scipy import linalg


DEPTH_KEYS = ("raw_input", "raw_sgc2", "raw_sgc4")
FUSIONS = ("fixed_mixture", "equal_mixture", "depth_concatenation")
RIDGE_PENALTY = 0.1


def _unit_rows(matrix):
    result = np.array(matrix, dtype=np.float32, order="C", copy=True)
    if result.ndim != 2 or min(result.shape) < 1:
        raise ValueError("expected a nonempty node-by-feature matrix")
    for start in range(0, len(result), 2048):
        block = result[start:start + 2048]
        norms = np.sqrt(np.einsum("ij,ij->i", block, block, dtype=np.float64))
        if not np.isfinite(norms).all():
            raise ValueError("nonfinite depth features")
        np.divide(block, norms[:, None], out=block, where=norms[:, None] > 0)
    return result


def normalized_depths(blocks):
    """Independently normalize each lifted block, leaving exact zero rows at zero."""
    rows = tuple(_unit_rows(blocks[key]) for key in DEPTH_KEYS)
    if any(block.shape != rows[0].shape for block in rows[1:]):
        raise ValueError("all diffusion depths must share node and feature coordinates")
    return rows


def fuse_depths(unit_blocks, method):
    """Return a unit-row readout using three separately normalized diffusion depths."""
    raw, near, far = unit_blocks
    if method == "depth_concatenation":
        mixed = np.concatenate((raw, near, far), axis=1)
    elif method == "fixed_mixture":
        mixed = 0.1 * raw + 0.4 * near + 0.5 * far
    elif method == "equal_mixture":
        mixed = (raw + near + far) / 3.0
    else:
        raise ValueError(f"unknown fusion method {method!r}")
    return _unit_rows(mixed)


def fit_centered_ridge(train_features, train_labels, *, num_classes, penalty=RIDGE_PENALTY):
    """Minimize summed one-hot squared error plus penalty * ||W||²; the intercept is free."""
    x = np.array(train_features, dtype=np.float64, order="C", copy=True)
    labels = np.asarray(train_labels)
    if (x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all() or num_classes < 2
            or labels.shape != (len(x),) or labels.dtype.kind not in "iu"
            or labels.min() < 0 or labels.max() >= num_classes
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("invalid ridge training rows, labels or regularization strength")
    target = np.eye(num_classes)[labels]
    x_bar, target_bar = x.mean(axis=0), target.mean(axis=0)
    x -= x_bar
    target -= target_bar
    if len(x) <= x.shape[1]:
        gram = x @ x.T
        gram.flat[::len(gram) + 1] += penalty
        dual = linalg.solve(gram, target, assume_a="pos", check_finite=False)
        weight = x.T @ dual
    else:
        gram = x.T @ x
        gram.flat[::len(gram) + 1] += penalty
        weight = linalg.solve(gram, x.T @ target, assume_a="pos", check_finite=False)
    intercept = target_bar - x_bar @ weight
    return weight.astype(np.float32), intercept.astype(np.float32)
