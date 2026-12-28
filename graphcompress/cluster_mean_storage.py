"""Exact storage for per-cluster feature means."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse


_FORMAT_VERSION = 1


@dataclass(frozen=True)
class ClusterMeanStorage:
    """Store binary means as integer counts and sizes, other means as float32.

    Sparse inputs retain sparse storage. Dense inputs retain dense storage.
    Binary values are represented exactly by counts / cluster_sizes, while
    non-binary values are accumulated in float64 and stored as float32 means.
    """

    encoding: str
    cluster_sizes: np.ndarray
    values: sparse.csr_matrix | np.ndarray
    source_sparse: bool

    @classmethod
    def from_features(cls, features, owner, columns):
        if len(features.shape) != 2 or min(features.shape) < 1:
            raise ValueError("features must be a nonempty matrix")
        owner = _validate_owner(owner, features.shape[0])
        columns = _validate_columns(columns, features.shape[1])
        cluster_sizes = np.bincount(owner, minlength=int(owner.max()) + 1)
        if not cluster_sizes.size or (cluster_sizes == 0).any():
            raise ValueError("every cluster must own at least one source node")
        size_dtype = _count_dtype(cluster_sizes)
        cluster_sizes = cluster_sizes.astype(size_dtype, copy=False)

        if sparse.issparse(features):
            source = sparse.csr_matrix(features, copy=False)
            if source.dtype.kind not in "biuf":
                raise ValueError("features must be real")
            selected = source[:, columns].astype(np.float64, copy=False)
            selected.sum_duplicates()
            selected.eliminate_zeros()
            selected.sort_indices()
            if not np.isfinite(selected.data).all():
                raise ValueError("features must contain finite values")
            is_binary = np.isin(selected.data, (0., 1.)).all()
            membership = sparse.csr_matrix(
                (np.ones(len(owner), dtype=np.int64), (np.arange(len(owner)), owner)),
                shape=(len(owner), len(cluster_sizes)),
            )
            if is_binary:
                integer_features = selected.astype(np.int64)
                counts = (membership.T @ integer_features).tocsr()
                counts.sum_duplicates()
                if counts.data.size and (counts.data < 0).any():
                    raise OverflowError("binary feature counts exceeded the exact accumulator range")
                counts.data = counts.data.astype(size_dtype, copy=False)
                counts.eliminate_zeros()
                counts.sort_indices()
                return cls("binary_sparse_counts", cluster_sizes, counts, True)

            sums = (membership.astype(np.float64).T @ selected.astype(np.float64)).tocsr()
            means = (sparse.diags(1. / cluster_sizes.astype(np.float64)) @ sums).tocsr()
            means = means.astype(np.float32)
            if not np.isfinite(means.data).all():
                raise OverflowError("cluster means exceed float32 storage")
            means.eliminate_zeros()
            means.sort_indices()
            return cls("float32_sparse_means", cluster_sizes, means, True)

        selected = np.asarray(features[:, columns])
        if selected.ndim != 2 or selected.dtype.kind not in "biuf" or not np.isfinite(selected).all():
            raise ValueError("features must be a finite two-dimensional matrix")
        is_binary = np.isin(selected, (0., 1.)).all()
        if is_binary:
            counts = np.zeros((len(cluster_sizes), selected.shape[1]), dtype=size_dtype)
            np.add.at(counts, owner, selected.astype(size_dtype, copy=False))
            return cls("binary_dense_counts", cluster_sizes, counts, False)

        sums = np.zeros((len(cluster_sizes), selected.shape[1]), dtype=np.float64)
        np.add.at(sums, owner, selected.astype(np.float64, copy=False))
        means = (sums / cluster_sizes[:, None]).astype(np.float32)
        if not np.isfinite(means).all():
            raise OverflowError("cluster means exceed float32 storage")
        return cls("float32_dense_means", cluster_sizes, means, False)

    @property
    def is_binary(self):
        return self.encoding.startswith("binary_")

    @property
    def shape(self):
        return self.values.shape

    def decode(self):
        """Return cluster means in float32 for the readout implementation."""
        if not self.is_binary:
            return self.values.copy()
        if sparse.issparse(self.values):
            counts = self.values.astype(np.float64)
            inverse_sizes = 1. / self.cluster_sizes.astype(np.float64)
            means = (sparse.diags(inverse_sizes) @ counts).tocsr().astype(np.float32)
            means.sort_indices()
            return means
        return (self.values.astype(np.float64) / self.cluster_sizes[:, None]).astype(np.float32)

    def save(self, path):
        """Write a self-describing, pickle-free compressed NumPy archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "format_version": np.asarray(_FORMAT_VERSION, dtype=np.uint16),
            "encoding": np.asarray(self.encoding),
            "cluster_sizes": self.cluster_sizes,
            "source_sparse": np.asarray(self.source_sparse, dtype=np.bool_),
        }
        if sparse.issparse(self.values):
            matrix = self.values.tocsr()
            arrays.update({"matrix_data": matrix.data, "matrix_indices": matrix.indices,
                           "matrix_indptr": matrix.indptr,
                           "matrix_shape": np.asarray(matrix.shape, dtype=np.int64)})
        else:
            arrays["matrix_values"] = self.values
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            try:
                np.savez_compressed(stream, **arrays)
                stream.close()
                temp.replace(path)
            finally:
                stream.close()
                temp.unlink(missing_ok=True)
        return path.stat().st_size

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            version = int(archive["format_version"])
            if version != _FORMAT_VERSION:
                raise ValueError(f"unsupported cluster-mean storage version {version}")
            encoding = str(archive["encoding"])
            cluster_sizes = np.asarray(archive["cluster_sizes"])
            source_sparse = bool(archive["source_sparse"])
            if "matrix_data" in archive.files:
                shape = tuple(int(value) for value in archive["matrix_shape"])
                values = sparse.csr_matrix(
                    (archive["matrix_data"], archive["matrix_indices"], archive["matrix_indptr"]),
                    shape=shape,
                )
            else:
                values = np.asarray(archive["matrix_values"])
        valid_encodings = {"binary_sparse_counts", "binary_dense_counts",
                           "float32_sparse_means", "float32_dense_means"}
        if encoding not in valid_encodings:
            raise ValueError(f"unknown cluster-mean encoding {encoding!r}")
        if (cluster_sizes.ndim != 1 or not cluster_sizes.size or cluster_sizes.dtype.kind != "u"
                or (cluster_sizes == 0).any() or values.ndim != 2
                or values.shape[0] != len(cluster_sizes)):
            raise ValueError("stored cluster means have incompatible dimensions")
        is_sparse = sparse.issparse(values)
        if (is_sparse != source_sparse or is_sparse != ("_sparse_" in encoding)
                or (encoding.startswith("binary_") and values.dtype.kind != "u")
                or (encoding.startswith("float32_") and values.dtype != np.float32)):
            raise ValueError("stored arrays do not match their declared feature encoding")
        return cls(encoding, cluster_sizes, values, source_sparse)


def _count_dtype(cluster_sizes):
    maximum = int(np.max(cluster_sizes, initial=0))
    for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
        if maximum <= np.iinfo(dtype).max:
            return np.dtype(dtype)
    raise OverflowError("cluster sizes exceed uint64 storage")


def _validate_owner(owner, node_count):
    owner = np.asarray(owner)
    if (owner.ndim != 1 or owner.size != node_count or not owner.size
            or owner.dtype.kind not in "iu" or owner.min() < 0
            or owner.max() >= node_count):
        raise ValueError("owner must be a nonempty, in-range integer map")
    owner = owner.astype(np.intp, copy=False)
    sizes = np.bincount(owner, minlength=int(owner.max()) + 1)
    if (sizes == 0).any():
        raise ValueError("cluster IDs must be contiguous and nonempty")
    return owner


def _validate_columns(columns, feature_count):
    columns = np.asarray(columns)
    if (columns.ndim != 1 or not columns.size or columns.dtype.kind not in "iu"
            or columns.min() < 0 or columns.max() >= feature_count
            or np.unique(columns).size != columns.size):
        raise ValueError("columns must be distinct, in-range feature indices")
    return columns.astype(np.intp, copy=False)
