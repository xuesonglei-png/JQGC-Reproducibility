"""Linear reconstruction of omitted attributes, fitted on unlabeled zero-hop rows."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class AttributeDecoder:
    source_width: int
    columns: np.ndarray
    direction: np.ndarray
    shared: np.ndarray
    indices: np.ndarray
    weights: np.ndarray

    @property
    def omitted(self):
        return np.setdiff1d(np.arange(self.source_width), self.columns)

    def predict_omitted(self, retained):
        """Apply the same linear column map to node readouts or to a latent decoder basis."""
        retained = np.asarray(retained)
        if retained.ndim != 2 or retained.shape[1] != len(self.columns):
            raise ValueError('readout does not match the retained vocabulary')
        predicted = np.multiply.outer(retained @ self.direction, self.shared)
        for indices, weights in zip(self.indices.T, self.weights.T):
            predicted += retained[:, indices] * weights
        return predicted

    def decode(self, retained):
        retained = np.asarray(retained)
        prediction = self.predict_omitted(retained)
        result = np.empty((len(retained), self.source_width), dtype=prediction.dtype)
        result[:, self.columns] = retained
        result[:, self.omitted] = prediction
        return result

    def save(self, path):
        path = Path(path)
        ordinal = np.uint16 if self.source_width <= 65536 else np.uint32 if self.source_width <= 2**32 else np.uint64
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, version=np.uint8(1), source_width=np.int64(self.source_width),
                                    columns=self.columns.astype(ordinal), direction=self.direction,
                                    shared=self.shared, indices=self.indices.astype(ordinal), weights=self.weights)
                stream.close()
                temporary.replace(path)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
        return path.stat().st_size

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as stored:
            if stored['version'].shape != () or int(stored['version']) != 1:
                raise ValueError('unsupported attribute decoder version')
            width = int(stored['source_width'])
            cols, indices = stored['columns'], stored['indices']
            direction, shared, weights = (stored[k] for k in ('direction', 'shared', 'weights'))
        if (width < 1 or cols.ndim != 1 or not len(cols) or cols.dtype.kind not in 'iu'
                or len(np.unique(cols)) != len(cols) or cols.min() < 0 or cols.max() >= width
                or direction.shape != cols.shape or shared.shape != (width - len(cols),)
                or indices.ndim != 2 or indices.shape[0] != len(shared) or indices.dtype.kind not in 'iu'
                or (indices.size and (indices.min() < 0 or indices.max() >= len(cols)))
                or weights.shape != indices.shape
                or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (weights, direction, shared))):
            raise ValueError('inconsistent attribute decoder dimensions or coefficients')
        return cls(width, cols.astype(np.intp), direction, shared, indices.astype(np.intp), weights)


def fit_attribute_decoders(features, columns, *, neighbors=4, ridge=.001):
    """Fit a shared mean direction and a conditional sparse least-squares residual for each omitted column.

    No intercept is used so the column decoder commutes with linear graph propagation.
    Pearson-style partial scores here residualize on that direction, without centering rows.
    """
    cols = np.asarray(columns)
    n, width = features.shape
    if (not n or cols.ndim != 1 or cols.dtype.kind not in 'iu' or not len(cols)
            or len(np.unique(cols)) != len(cols) or cols.min() < 0 or cols.max() >= width
            or neighbors < 1 or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError('invalid feature vocabulary or decoder settings')
    matrix = (sparse.csc_matrix(features, dtype=np.float64) if sparse.issparse(features)
              else np.asarray(features, dtype=np.float64))
    observed = matrix.data if sparse.issparse(matrix) else matrix
    if not np.isfinite(observed).all():
        raise ValueError('expected finite zero-hop features')
    kept = matrix[:, cols]
    missing = np.setdiff1d(np.arange(width), cols)
    target = matrix[:, missing]
    mean = np.asarray(kept.mean(axis=0)).ravel()
    norm = np.linalg.norm(mean)
    direction = (mean / norm if norm else np.ones(len(cols)) / np.sqrt(len(cols))).astype(np.float32)
    shared_signal = np.asarray(kept @ direction).ravel()
    shared_energy = shared_signal @ shared_signal
    xg = np.asarray(kept.T @ shared_signal).ravel()
    yg = np.asarray(target.T @ shared_signal).ravel()
    x_on_g = xg / shared_energy if shared_energy else np.zeros_like(xg)
    y_on_g = yg / shared_energy if shared_energy else np.zeros_like(yg)
    empty_ids = np.empty((len(missing), 0), dtype=np.intp)
    shared_only = AttributeDecoder(width, cols, direction, y_on_g.astype(np.float32),
                                   empty_ids, np.empty(empty_ids.shape, dtype=np.float32))
    if not len(missing):
        return shared_only, shared_only
    gram = kept.T @ kept
    if sparse.issparse(gram):
        gram = gram.tocsr()
    residual_norm = np.sqrt(np.maximum(np.asarray(gram.diagonal()).ravel() - xg * x_on_g, 0.))
    # Numerically constant predictors contribute zero partial information.
    valid = residual_norm > np.sqrt(np.finfo(np.float64).eps * np.maximum(gram.diagonal(), 1.))
    scale = np.where(valid, residual_norm, 1.)
    count = min(neighbors, len(cols))
    ids = np.empty((len(missing), count), dtype=np.intp)
    selected_rhs = np.empty_like(ids, dtype=np.float64)
    for start in range(0, len(missing), 128):
        section = slice(start, min(start + 128, len(missing)))
        cross = kept.T @ target[:, section]
        cross = cross.toarray() if sparse.issparse(cross) else cross
        residual = (cross - np.outer(x_on_g, yg[section])) / scale[:, None]
        residual[~valid] = 0.
        selected = np.argsort(-np.abs(residual), axis=0, kind='stable')[:count]
        ids[section] = selected.T
        selected_rhs[section] = np.take_along_axis(residual, selected, axis=0).T
    local = np.empty((len(missing), count, count), dtype=np.float64)
    for i in range(count):
        for j in range(i + 1):
            left, right = ids[:, i], ids[:, j]
            values = np.asarray(gram[left, right]).ravel() - x_on_g[left] * xg[right]
            normalized = np.where(valid[left] & valid[right], values / (scale[left] * scale[right]), 0.)
            local[:, i, j] = local[:, j, i] = normalized
    local[:, np.arange(count), np.arange(count)] += ridge
    coefficients = np.linalg.solve(local, selected_rhs[..., None])[..., 0] / scale[ids]
    shared_coefficient = y_on_g - np.sum(coefficients * x_on_g[ids], axis=1)
    conditional = AttributeDecoder(width, cols, direction, shared_coefficient.astype(np.float32),
                                   ids, coefficients.astype(np.float32))
    return shared_only, conditional
