"""Source-fitted compression for the final embedding of a fixed two-layer encoder.

Compilation consumes topology and features only. The exported linear head is
replaceable; the prediction certificate is specific to the packaged head.
"""

from dataclasses import dataclass
from io import BytesIO
from hashlib import sha256

import numpy as np

from .frozen_model import FrozenModel, transition_matrix
from .serve import QuantizedHidden, encode_cached, encode_projected, load_bundle


def penultimate(model, adjacency, features):
    if model.weight1.dtype != np.float32:
        raise ValueError("the deployment format uses float32 model weights")
    if np.iscomplexobj(features):
        raise ValueError("features must be real valued")
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape != (adjacency.shape[0], model.weight1.shape[0]) or not np.isfinite(x).all():
        raise ValueError("features must match node count and the frozen encoder input schema")
    op = transition_matrix(adjacency)
    hidden = np.maximum((op @ x) @ model.weight1 + model.bias1, 0.)
    values = op @ hidden
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite penultimate embeddings")
    return op, values


def _quantize(values):
    low, high = values.min(axis=0), values.max(axis=0)
    scale = (high - low) / np.float32(255.)
    normalized = np.divide(values - low, scale, out=np.zeros_like(values), where=scale > 0)
    return QuantizedHidden(np.rint(normalized).clip(0, 255).astype(np.uint8), low, scale)


def _exceptions(reference, prediction, tolerance):
    if reference.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid compiled predictions")
    error = np.max(np.abs(reference - prediction), axis=1)
    changed = np.any((reference >= 0) != (prediction >= 0), axis=1)
    return np.flatnonzero((error > tolerance) | changed)


@dataclass(frozen=True)
class SourcePolicy:
    basis: np.ndarray
    mean: np.ndarray
    tolerance: float
    model_hash: str

    def __post_init__(self):
        if (self.basis.dtype != np.float32 or self.mean.dtype != np.float32 or self.basis.ndim != 2
                or self.mean.shape != (self.basis.shape[1],) or not 1 <= self.basis.shape[0] <= len(self.mean)
                or not np.isfinite(self.basis).all() or not np.isfinite(self.mean).all()
                or not np.isfinite(self.tolerance) or self.tolerance < 0):
            raise ValueError("invalid frozen projection policy")
        if len(self.model_hash) != 64 or any(c not in "0123456789abcdef" for c in self.model_hash):
            raise ValueError("expected source model SHA-256")

    def save(self, path):
        np.savez(path, basis=self.basis, mean=self.mean, tolerance=self.tolerance, model_hash=self.model_hash)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f["basis"], f["mean"], float(f["tolerance"].item()), str(f["model_hash"].item()))


def _encode_embedding(values, model, tolerance, basis=None, mean=None):
    reference = values @ model.weight2 + model.bias2
    if basis is None:
        quantized = _quantize(values)
        approximate = quantized.decode() @ model.weight2 + model.bias2
        def encode(ids):
            return encode_cached(quantized, model.weight2, model.bias2,
                                 repair_ids=ids, repair_hidden=values[ids])
    else:
        quantized = _quantize((values - mean) @ basis.T)
        approximate = quantized.decode() @ (basis @ model.weight2) + (mean @ model.weight2 + model.bias2)
        def encode(ids):
            return encode_projected(quantized, basis, mean, ids, values[ids], model.weight2, model.bias2)
    ids = _exceptions(reference, approximate, tolerance)
    bundle = encode(ids)
    delivered = load_bundle(BytesIO(bundle)).predict_logits()
    # Verify serialized arithmetic, including the BLAS association used by the consumer.
    retry = _exceptions(reference, delivered, tolerance)
    if retry.size:
        ids = np.union1d(ids, retry)
        bundle = encode(ids)
        delivered = load_bundle(BytesIO(bundle)).predict_logits()
        if _exceptions(reference, delivered, tolerance).size:
            return encode_cached(values, model.weight2, model.bias2), {"repair_rows": len(values), "exact_fallback": True}
    return bundle, {"repair_rows": int(len(ids)), "exact_fallback": False}


def fit_policy(training_graphs, calibration_graphs, model, model_hash, tolerance=.10):
    """Fit basis on source/train X,A; choose one rank by source/calibration bytes, without Y."""
    covariance = np.zeros((len(model.bias1), len(model.bias1)), dtype=np.float64)
    total = np.zeros(len(model.bias1), dtype=np.float64)
    count = 0
    for graph in training_graphs:
        values = penultimate(model, graph.adjacency, graph.features)[1].astype(np.float64)
        total += values.sum(axis=0)
        covariance += values.T @ values
        count += len(values)
    if not count or not calibration_graphs:
        raise ValueError("source training and source calibration graphs are required")
    mean = total / count
    _, axes = np.linalg.eigh(covariance / count - np.outer(mean, mean))
    basis = np.ascontiguousarray(axes[:, ::-1].T, dtype=np.float32)
    mean = mean.astype(np.float32)
    calibration = [penultimate(model, g.adjacency, g.features)[1] for g in calibration_graphs]
    ranks = sorted({min(len(mean), r) for r in (4, 8, 16, 24, 32, 48, 64, len(mean))})
    totals = {}
    for r in ranks:
        totals[r] = sum(len(_encode_embedding(h, model, tolerance, basis[:r], mean)[0]) for h in calibration)
    rank = min(ranks, key=lambda r: (totals[r], r))
    return SourcePolicy(basis[:rank].copy(), mean, tolerance, model_hash), totals


def compile_snapshot(adjacency, features, model, policy):
    if policy.mean.shape != model.bias1.shape or sha256(model.to_bytes()).hexdigest() != policy.model_hash:
        raise ValueError("policy must match the frozen model")
    _, values = penultimate(model, adjacency, features)
    return _encode_embedding(values, model, policy.tolerance, policy.basis, policy.mean)


def cached_reference_bundles(values, model, tolerance):
    """Independent exact and same-certificate quantized caches, with the same output head."""
    exact = encode_cached(values, model.weight2, model.bias2)
    packed, _ = _encode_embedding(values, model, tolerance)
    return {"exact_cache": exact, "safe_uint8_cache": packed}
