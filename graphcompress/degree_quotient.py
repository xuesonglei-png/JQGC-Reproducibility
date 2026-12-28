"""Portable degree-weighted Galerkin quotient of a loop-free, undirected unit graph."""

from dataclasses import dataclass
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse

from .cluster_mean_storage import ClusterMeanStorage
from .diffusion_readout import (
    _project_features, depth_blocks_from_operator, normalized_symmetric_operator, readouts_from_operator,
)
from .serve import _uint


_VERSION = 2
_DENSE, _SPARSE_BINARY, _SPARSE_VALUES, _SPARSE_MEAN_COUNTS = range(4)
_CLUSTER_MEAN, _DEGREE_GALERKIN = range(2)
_MAX_INT = min(np.iinfo(np.intp).max, np.iinfo(np.int64).max)


def _indices(value, name, size=None):
    x = np.asarray(value)
    if x.ndim != 1 or x.dtype.kind not in 'ui' or (size is not None and x.size != size):
        raise ValueError(f'{name} must be an integer vector of the declared length')
    if x.size and (int(x.min()) < 0 or int(x.max()) > _MAX_INT):
        raise ValueError(f'{name} exceeds the supported integer range')
    return x.astype(np.int64, copy=False)


def _total(values):
    """Sum nonnegative int64 counts without ever accumulating into an overflowing dtype."""
    if int(values.max(initial=0)) * len(values) <= _MAX_INT:
        return int(values.sum(dtype=np.int64))
    result = sum(map(int, values))
    if result > _MAX_INT:
        raise OverflowError('graph counts exceed the signed 64-bit accumulator')
    return result


def _maps(owner, centers, columns, n, m, p, k):
    if not (1 <= m <= n <= _MAX_INT and 1 <= k <= p <= _MAX_INT):
        raise ValueError('invalid source and compact graph dimensions')
    owner = _indices(owner, 'owner', n)
    centers = _indices(centers, 'centers', m)
    columns = _indices(columns, 'columns', k)
    if (owner.max() >= m or centers.max() >= n or columns.max() >= p
            or not np.array_equal(owner[centers], np.arange(m)) or np.unique(columns).size != k):
        raise ValueError('owner must map each center to its slot and columns must be distinct and in range')
    return owner, centers, columns


def _identity(mapping):
    return np.array_equal(mapping, np.arange(len(mapping), dtype=np.int64))


def _float32_exact(x):
    if x.dtype.kind not in 'bifu' or not np.isfinite(x).all():
        raise ValueError('compact features must be finite real numbers')
    if x.dtype == np.float32:
        return x
    with np.errstate(invalid='ignore', over='ignore'):
        converted = x.astype(np.float32)
        exact = np.isfinite(converted).all() and np.array_equal(converted.astype(x.dtype), x)
    if not exact:
        raise ValueError('compact features must be exactly representable as float32')
    return converted


def _features(compact):
    if sparse.issparse(compact):
        x = sparse.csr_matrix(compact, copy=True)
        if x.ndim != 2 or min(x.shape) < 1:
            raise ValueError('compact features require a nonempty two-dimensional matrix')
        x.sum_duplicates()
        x.sort_indices()
        x.data = _float32_exact(x.data)
        # Retain explicit signed zeros when present, which the sparse value codec preserves.
        if not np.signbit(x.data[x.data == 0]).any():
            x.eliminate_zeros()
        return x
    x = np.asarray(compact)
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError('compact features require a nonempty two-dimensional matrix')
    return np.ascontiguousarray(_float32_exact(x))


def _layout_fields(matrix, prefix, upper=False):
    sizes = np.diff(matrix.indptr)
    active = np.flatnonzero(sizes)
    starts = matrix.indptr[active]
    cols = matrix.indices.astype(np.int64, copy=False)
    gaps = np.diff(cols, prepend=np.int64(0))
    gaps[starts] = cols[starts] - (active if upper else 0)
    return {f'{prefix}_row_sizes': _uint(sizes), f'{prefix}_col_gaps': _uint(gaps)}


def _decode_layout(fields, prefix, shape, upper=False):
    n, p = shape
    sizes = _indices(fields[f'{prefix}_row_sizes'], prefix + ' row sizes', n)
    if (sizes > p).any() or (upper and ((sizes == 0).any() or (sizes > p - np.arange(n)).any())):
        raise ValueError(f'invalid {prefix} row sizes')
    entries = _total(sizes)
    gaps = _indices(fields[f'{prefix}_col_gaps'], prefix + ' column gaps', entries)
    if gaps.size and gaps.max() >= p:
        raise ValueError(f'invalid {prefix} column gaps')
    ptr = np.r_[np.int64(0), np.cumsum(sizes, dtype=np.int64)]
    active = np.flatnonzero(sizes)
    starts = ptr[active]
    if upper and np.any(gaps[starts] != 0):
        raise ValueError('each flow row must include its diagonal')
    if int(gaps.max(initial=0)) * entries + n <= _MAX_INT:
        prefix_sum = np.cumsum(gaps, dtype=np.int64)
        offsets = prefix_sum[starts] - gaps[starts] - (active if upper else 0)
        cols = prefix_sum - np.repeat(offsets, sizes[active])
    else:
        # Wide valid rows can have a global prefix sum larger than signed int64.
        cols = np.empty(entries, dtype=np.int64)
        for row in active:
            section = slice(ptr[row], ptr[row + 1])
            base = int(row) if upper else 0
            if _total(gaps[section]) + base >= p:
                raise ValueError(f'{prefix} column index is out of range')
            cols[section] = base + np.cumsum(gaps[section], dtype=np.int64)
    if (cols >= p).any():
        raise ValueError(f'{prefix} column index is out of range')
    repeated = gaps == 0
    repeated[starts] = False
    if repeated.any():
        raise ValueError(f'{prefix} columns must be distinct in each row')
    return cols, ptr


def _feature_fields(features, owner, *, allow_mean_count_encoding):
    if not sparse.issparse(features):
        return {'feature_mode': np.uint8(_DENSE), 'feature_values': features}
    fields = _layout_fields(features, 'feature')
    x = features.data
    if allow_mean_count_encoding and (x == 1).all():
        return {**fields, 'feature_mode': np.uint8(_SPARSE_BINARY)}
    # Binary-input cluster means may be encoded losslessly as counts. Degree-
    # Galerkin coordinates use different denominators and must retain their values.
    if (allow_mean_count_encoding and len(owner) <= 2 ** 53 and (x >= 0).all()
            and (x <= 1).all() and not np.signbit(x).any()):
        sizes = np.bincount(owner, minlength=features.shape[0])
        denominators = np.repeat(sizes, np.diff(features.indptr))
        numerators = np.rint(x.astype(np.float64) * denominators).astype(np.int64)
        if np.array_equal((numerators / denominators).astype(np.float32), x):
            return {**fields, 'feature_mode': np.uint8(_SPARSE_MEAN_COUNTS),
                    'feature_counts': _uint(numerators)}
    return {**fields, 'feature_mode': np.uint8(_SPARSE_VALUES), 'feature_values': x}


def _load_features(fields, owner, shape):
    mode = fields['feature_mode']
    if mode.shape != () or mode.dtype.kind not in 'iu':
        raise ValueError('invalid feature mode')
    mode = int(mode)
    if mode == _DENSE:
        x = fields['feature_values']
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('invalid dense float32 feature matrix')
        return x
    cols, ptr = _decode_layout(fields, 'feature', shape)
    if mode == _SPARSE_BINARY:
        values = np.ones(cols.size, dtype=np.float32)
    elif mode == _SPARSE_MEAN_COUNTS:
        numerators = _indices(fields['feature_counts'], 'feature numerators', cols.size)
        denominators = np.repeat(np.bincount(owner, minlength=shape[0]), np.diff(ptr))
        if (numerators > denominators).any():
            raise ValueError('feature count exceeds the number of cluster members')
        values = (numerators / denominators).astype(np.float32)
    elif mode == _SPARSE_VALUES:
        values = fields['feature_values']
        if values.dtype != np.float32 or values.shape != cols.shape or not np.isfinite(values).all():
            raise ValueError('invalid sparse float32 feature values')
    else:
        raise ValueError('unknown feature mode')
    return sparse.csr_matrix((values, cols, ptr), shape=shape)


@dataclass(frozen=True)
class DegreeQuotient:
    """Integer quotient flow F, selected representative features and original-row lift maps."""

    flow: sparse.csr_matrix
    features: np.ndarray | sparse.csr_matrix
    owner: np.ndarray
    centers: np.ndarray
    columns: np.ndarray
    source_feature_count: int
    degrees: np.ndarray
    feature_transform: str = 'cluster_mean'

    @classmethod
    def from_graph(cls, adjacency, compact_features, owner, centers, columns, source_feature_count,
                   *, source_features=None):
        """Compile a label-free quotient, optionally with exact degree-mass feature coordinates."""
        raw = sparse.coo_matrix(adjacency)
        n = raw.shape[0]
        if (raw.shape != (n, n) or not n or raw.dtype.kind not in 'bifu'
                or not np.all((raw.data == 0) | (raw.data == 1))):
            raise ValueError('source adjacency must be a nonempty square unit-edge matrix')
        if int(raw.nnz) + n > _MAX_INT:
            raise OverflowError('source graph flow exceeds the signed 64-bit accumulator')
        a = raw.astype(np.int64).tocsr()
        a.sum_duplicates()
        a.eliminate_zeros()
        if (a.data != 1).any() or a.diagonal().any() or (a != a.T).nnz:
            raise ValueError('source adjacency must be symmetric, loop-free and free of duplicate edges')
        stored_means = isinstance(compact_features, ClusterMeanStorage)
        compact = _features(compact_features.decode() if stored_means else compact_features)
        m, k = compact.shape
        p = index(source_feature_count)
        owner, centers, columns = _maps(owner, centers, columns, n, m, p, k)
        if stored_means and not np.array_equal(compact_features.cluster_sizes, np.bincount(owner, minlength=m)):
            raise ValueError('cluster means and owner map disagree on cluster sizes')
        degrees = np.diff(a.indptr).astype(np.int64) + 1
        looped = a + sparse.eye(n, format='csr', dtype=np.int64)
        membership = sparse.csr_matrix(
            (np.ones(n, dtype=np.int64), (np.arange(n), owner)), shape=(n, m))
        if n == m and _identity(owner):
            flow = looped
        else:
            flow = (membership.T @ looped @ membership).tocsr()
        flow.sort_indices()

        feature_transform = 'cluster_mean'
        if source_features is not None:
            if getattr(source_features, 'shape', None) != (n, p):
                raise ValueError('source feature dimensions disagree with the graph and vocabulary')
            if sparse.issparse(source_features):
                source = sparse.csr_matrix(source_features, copy=True)
                if source.dtype.kind not in 'biuf' or not np.isfinite(source.data).all():
                    raise ValueError('source features must contain finite real values')
                source.sum_duplicates()
                source.eliminate_zeros()
                selected = source[:, columns].astype(np.float64)
            else:
                source = np.asarray(source_features)
                if (source.dtype.kind not in 'biuf' or source.ndim != 2
                        or not np.isfinite(source).all()):
                    raise ValueError('source features must be a finite real matrix')
                selected = np.asarray(source[:, columns], dtype=np.float64)
            volumes = np.asarray(flow.sum(axis=1)).ravel().astype(np.float64)
            gains = np.sqrt(degrees.astype(np.float64)) / np.sqrt(volumes[owner])
            if sparse.issparse(selected):
                weighted = selected.multiply(gains[:, None])
                projected = (membership.T @ weighted).tocsr().astype(np.float32)
                projected.eliminate_zeros()
                projected.sort_indices()
            else:
                projected = np.asarray(membership.T @ (gains[:, None] * selected), dtype=np.float32)
            if not np.isfinite(projected.data if sparse.issparse(projected) else projected).all():
                raise OverflowError('degree-Galerkin feature coordinates exceed float32 storage')
            compact = _features(projected)
            feature_transform = 'degree_galerkin'
        return cls(flow, compact, owner, centers, columns, p, degrees, feature_transform)

    def save(self, path):
        """Atomically write the complete deployment archive and return its actual byte count."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        m, k = self.features.shape
        upper = sparse.triu(self.flow, k=0, format='csr')
        upper.sort_indices()
        if self.feature_transform not in {'cluster_mean', 'degree_galerkin'}:
            raise ValueError('unknown compact feature transform')
        transform_id = _CLUSTER_MEAN if self.feature_transform == 'cluster_mean' else _DEGREE_GALERKIN
        fields = {'version': np.uint8(_VERSION),
                  'feature_transform': np.uint8(transform_id),
                  'dimensions': _uint(np.array([len(self.owner), m, self.source_feature_count, k], dtype=np.int64)),
                  **_layout_fields(upper, 'flow', upper=True), 'flow_counts': _uint(upper.data),
                  **_feature_fields(self.features, self.owner,
                                    allow_mean_count_encoding=transform_id == _CLUSTER_MEAN)}
        if len(self.owner) != m or not _identity(self.owner):
            fields['owner'] = _uint(self.owner)
            fields['degrees'] = _uint(self.degrees)
        if not _identity(self.centers):
            fields['centers'] = _uint(self.centers)
        if not _identity(self.columns):
            fields['columns'] = _uint(self.columns)
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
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
        """Decode and check all maps, integer flows and features using only the archive."""
        with np.load(path, allow_pickle=False) as archive:
            fields = {name: archive[name] for name in archive.files}
        version = fields['version']
        if version.shape != () or version.dtype.kind not in 'ui' or int(version) not in (1, _VERSION):
            raise ValueError('unsupported degree quotient version')
        if int(version) == 1:
            feature_transform = 'cluster_mean'
        else:
            transform_id = fields['feature_transform']
            if transform_id.shape != () or transform_id.dtype.kind not in 'ui':
                raise ValueError('invalid compact feature transform')
            if int(transform_id) == _CLUSTER_MEAN:
                feature_transform = 'cluster_mean'
            elif int(transform_id) == _DEGREE_GALERKIN:
                feature_transform = 'degree_galerkin'
            else:
                raise ValueError('unknown compact feature transform')
        n, m, p, k = map(int, _indices(fields['dimensions'], 'graph dimensions', 4))
        if not (1 <= m <= n and 1 <= k <= p) or ('owner' not in fields and m != n):
            raise ValueError('declared graph dimensions and owner map disagree')
        owner = fields['owner'] if 'owner' in fields else np.arange(n)
        centers = fields['centers'] if 'centers' in fields else np.arange(m)
        columns = fields['columns'] if 'columns' in fields else np.arange(k)
        owner, centers, columns = _maps(owner, centers, columns, n, m, p, k)
        cols, ptr = _decode_layout(fields, 'flow', (m, m), upper=True)
        counts = _indices(fields['flow_counts'], 'flow counts', cols.size)
        diagonal = counts[ptr[:-1]]
        cluster_sizes = np.bincount(owner, minlength=m)
        if ((counts == 0).any() or (diagonal < cluster_sizes).any()
                or ((diagonal - cluster_sizes) % 2 != 0).any()):
            raise ValueError('flow diagonals must include one loop per node plus both directions of internal edges')
        if 2 * _total(counts) - _total(diagonal) > _MAX_INT:
            raise OverflowError('decoded graph flow exceeds the signed 64-bit accumulator')
        upper = sparse.csr_matrix((counts, cols, ptr), shape=(m, m))
        flow = (upper + sparse.triu(upper, k=1, format='csr').T).tocsr()
        flow.sort_indices()
        volumes = np.asarray(flow.sum(axis=1)).ravel()
        if n == m and (counts != 1).any():
            raise ValueError('a singleton partition must retain unit edge counts')
        if n == m and _identity(owner):
            if 'degrees' in fields:
                raise ValueError('identity degree metadata is redundant')
            degrees = volumes
        else:
            degrees = _indices(fields['degrees'], 'source degrees', n)
            if (degrees == 0).any() or (degrees > n).any() or _total(degrees) != _total(volumes):
                raise ValueError('source degrees and integer flow totals disagree')
            by_cluster = np.zeros(m, dtype=np.int64)
            np.add.at(by_cluster, owner, degrees)
            if not np.array_equal(by_cluster, volumes):
                raise ValueError('source degrees and cluster volumes disagree')
        features = _load_features(fields, owner, (m, k))
        return cls(flow, features, owner, centers, columns, p, degrees, feature_transform)

    def readouts(self, *, dim, seed, mass_lift=True, basis=None, depth_blocks=False,
                 readout_function=None):
        """Return lifted SGC2/SGC4/SIGN readouts and the feature projection basis.

        Degree-Galerkin archives store Xc=C.T@X and use B=C.T@S@C, where
        C=D**.5 H (H.T D H)**-.5. Legacy archives store cluster means and retain
        their original amplitude-weighted input rule. A supplied basis is reused
        for portable inference. Turning off mass_lift uses the cluster-average
        decoder coefficient as a diagnostic control. Set depth_blocks to return
        the zero-, two- and four-hop outputs separately. An optional readout_function
        computes another named collection of graph filters on the same compact operator.
        """
        dim = index(dim)
        seed = index(seed)
        if dim < 1 or not 0 <= seed < 2 ** 32 or not isinstance(mass_lift, (bool, np.bool_)):
            raise ValueError('invalid readout dimension, seed or mass_lift switch')
        if readout_function is not None and (depth_blocks or not callable(readout_function)):
            raise ValueError('supply either depth_blocks or a callable operator readout')
        propagation = readout_function or (depth_blocks_from_operator if depth_blocks else readouts_from_operator)
        m, k = self.features.shape
        if m == 1 and k > 1024:
            if basis is not None:
                raise ValueError('a singleton quotient does not use a feature projection basis')
            # A singleton has no distinct SVD directions to truncate. Keep its coordinates exactly.
            x = self.features.toarray() if sparse.issparse(self.features) else self.features
            basis = None
        elif basis is None:
            x, basis = _project_features(self.features, dim, seed)
        else:
            basis = np.asarray(basis, dtype=np.float32)
            expected_components = min(3 * dim, k - 1, m - 1)
            if (k <= 1024 or basis.shape != (expected_components, k)
                    or not np.isfinite(basis).all()):
                raise ValueError('stored feature projection basis has incompatible dimensions or values')
            x = np.asarray(self.features @ basis.T, dtype=np.float32)
        if len(self.owner) == m and _identity(self.owner):
            adjacency = self.flow.copy()
            adjacency.setdiag(0)
            adjacency.eliminate_zeros()
            operator = normalized_symmetric_operator(adjacency)
            return propagation(operator, x), basis

        volumes = np.asarray(self.flow.sum(axis=1)).ravel()
        inverse_sqrt_volume = 1. / np.sqrt(volumes.astype(np.float64))
        scale = sparse.diags(inverse_sqrt_volume)
        operator = (scale @ self.flow @ scale).tocsr().astype(np.float32)
        gains = np.sqrt(self.degrees.astype(np.float64)) * inverse_sqrt_volume[self.owner]
        if self.feature_transform == 'degree_galerkin':
            compact = propagation(operator, x)
        else:
            amplitudes = np.bincount(self.owner, weights=gains, minlength=m)
            compact = propagation(operator, amplitudes.astype(np.float32)[:, None] * x)
        if not mass_lift:
            means = np.bincount(self.owner, weights=gains, minlength=m)
            means /= np.bincount(self.owner, minlength=m)
            gains = means[self.owner]
        gains = gains.astype(np.float32)[:, None]
        return {name: values[self.owner] * gains for name, values in compact.items()}, basis
