"""Lossless graph-input storage for the QSH and representative-graph controls."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse

from .degree_quotient import (
    _decode_layout, _feature_fields, _features, _identity, _indices, _layout_fields,
    _load_features, _maps,
)
from .serve import _uint


def _compact_values(values):
    """Use constants and narrow integers only when they reproduce the float32 array exactly."""
    if not values.size:
        return np.empty(0, dtype=np.uint8)
    if (values == values[0]).all():
        values = values[:1].reshape(())
    if values.max() < 2**32 and np.equal(values, np.floor(values)).all():
        return _uint(values.astype(np.uint64))
    return values


def _float_vector(values, count):
    if values.dtype.kind not in 'uf' or values.shape not in ((), (count,)):
        raise ValueError('invalid encoded weight vector')
    result = np.broadcast_to(values, (count,)).astype(np.float32, copy=False)
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError('weights must be finite and nonnegative')
    return result


def _reverse_prediction(upper_values, rows, cols, sizes):
    # For QSH, M_i B_ij = M_j B_ji in real arithmetic. The stored XOR residue
    # restores the actual independently accumulated float32 value in every pair.
    return (upper_values.astype(np.float64) * sizes[rows] / sizes[cols]).astype(np.float32)


@dataclass(frozen=True)
class ComparisonQuotient:
    """A weighted adjacency or directed QSH operator, selected attributes and hard lift maps."""

    operator: sparse.csr_matrix
    features: np.ndarray | sparse.csr_matrix
    owner: np.ndarray
    centers: np.ndarray
    columns: np.ndarray
    source_feature_count: int
    directed_operator: bool

    def save(self, path):
        path = Path(path)
        matrix = sparse.csr_matrix(self.operator, copy=True)
        x = _features(self.features)
        n, (m, k), p = len(self.owner), x.shape, self.source_feature_count
        owner, centers, columns = _maps(self.owner, self.centers, self.columns, n, m, p, k)
        if (matrix.shape != (m, m) or matrix.dtype != np.float32
                or not np.isfinite(matrix.data).all() or (matrix.data < 0).any()):
            raise ValueError('expected a nonnegative square float32 matrix matching the features')
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        upper = sparse.triu(matrix, k=1, format='csr')
        lower = sparse.tril(matrix, k=-1, format='csr').T.tocsr()
        upper.sort_indices()
        lower.sort_indices()
        if (not np.array_equal(upper.indptr, lower.indptr)
                or not np.array_equal(upper.indices, lower.indices)):
            raise ValueError('these undirected-input controls require reciprocal edge support')
        fields = {
            'version': np.uint8(1), 'directed_operator': np.uint8(self.directed_operator),
            'dimensions': _uint(np.array([n, m, p, k], dtype=np.int64)),
            **_layout_fields(upper, 'edge', upper=True), 'edge_values': _compact_values(upper.data),
            **_feature_fields(x, owner, allow_mean_count_encoding=True),
        }
        diagonal = matrix.diagonal()
        if diagonal.any():
            fields['diagonal'] = _compact_values(diagonal)
        if not np.array_equal(upper.data, lower.data):
            if not self.directed_operator:
                raise ValueError('a representative adjacency must have symmetric weights')
            rows = np.repeat(np.arange(m), np.diff(upper.indptr))
            predicted = _reverse_prediction(upper.data, rows, upper.indices, np.bincount(owner, minlength=m))
            fields['reverse_xor'] = _uint(predicted.view(np.uint32) ^ lower.data.view(np.uint32))
        if n != m or not _identity(owner):
            fields['owner'] = _uint(owner)
        if not _identity(centers):
            fields['centers'] = _uint(centers)
        if not _identity(columns):
            fields['columns'] = _uint(columns)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, **fields)
                stream.close()
                temporary.replace(path)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
        return path.stat().st_size

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            fields = {name: archive[name] for name in archive.files}
        if (fields['version'].shape != () or int(fields['version']) != 1
                or fields['directed_operator'].shape != () or int(fields['directed_operator']) not in (0, 1)):
            raise ValueError('unsupported comparison quotient format')
        directed = bool(fields['directed_operator'])
        n, m, p, k = map(int, _indices(fields['dimensions'], 'dimensions', 4))
        if not (1 <= m <= n and 1 <= k <= p) or ('owner' not in fields and n != m):
            raise ValueError('invalid comparison quotient dimensions')
        owner, centers, columns = _maps(
            fields['owner'] if 'owner' in fields else np.arange(n),
            fields['centers'] if 'centers' in fields else np.arange(m),
            fields['columns'] if 'columns' in fields else np.arange(k), n, m, p, k)
        # Each strict-upper row starts relative to its own row number. The
        # general row decoder allows empty rows, including the final row.
        offsets, ptr = _decode_layout(fields, 'edge', (m, m))
        rows = np.repeat(np.arange(m), np.diff(ptr))
        if (offsets < 1).any() or (offsets >= m - rows).any():
            raise ValueError('strict-upper column offset outside its row')
        cols = offsets + rows
        upper_values = _float_vector(fields['edge_values'], len(cols))
        reverse_values = upper_values
        if 'reverse_xor' in fields:
            residual = fields['reverse_xor']
            if not directed or residual.shape != cols.shape or residual.dtype.kind != 'u' or residual.dtype.itemsize > 4:
                raise ValueError('invalid reverse edge residue')
            predicted = _reverse_prediction(upper_values, rows, cols, np.bincount(owner, minlength=m))
            reverse_values = (predicted.view(np.uint32) ^ residual.astype(np.uint32)).view(np.float32)
            _float_vector(reverse_values, len(cols))
        upper = sparse.csr_matrix((upper_values, cols, ptr), shape=(m, m))
        reverse = sparse.csr_matrix((reverse_values, cols, ptr), shape=(m, m))
        matrix = (upper + reverse.T).tocsr()
        if 'diagonal' in fields:
            matrix.setdiag(_float_vector(fields['diagonal'], m))
            matrix.eliminate_zeros()
        matrix.sort_indices()
        return cls(matrix, _load_features(fields, owner, (m, k)), owner, centers, columns, p, directed)
