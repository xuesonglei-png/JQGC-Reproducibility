"""Input validation, reproducible example graphs, and the deployment format."""

from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import tarfile
from urllib.request import urlopen

import numpy as np
from scipy import sparse


def _mask(value, shape, name):
    array = np.asarray(value)
    if array.shape == (shape[0],):
        array = np.broadcast_to(array[:, None], shape)
    if array.shape != shape or not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must be a binary node or node-label mask")
    return array.astype(bool)


@dataclass
class Dataset:
    adjacency: sparse.csr_matrix
    features: np.ndarray
    labels: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    task: str = "multilabel"

    def __post_init__(self):
        if any(np.iscomplexobj(a) for a in (self.features, self.labels, self.adjacency)):
            raise ValueError("input features, targets and adjacency must be real-valued")
        self.features = np.asarray(self.features, dtype=np.float64)
        self.labels = np.asarray(self.labels, dtype=np.float64)
        if self.features.ndim != 2 or min(self.features.shape) < 1 or not np.isfinite(self.features).all():
            raise ValueError("features must be a finite, nonempty dense N by p matrix")
        n = self.features.shape[0]
        if self.labels.ndim != 2 or self.labels.shape[0] != n or not self.labels.shape[1]:
            raise ValueError("labels must be an N by K matrix")
        if self.task not in {"multilabel", "multiclass"}:
            raise ValueError("task must be multilabel or multiclass")
        a = sparse.csr_matrix(self.adjacency, dtype=np.float64, copy=True)
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        if (a.shape != (n, n) or not np.isfinite(a.data).all() or (a.data < 0).any()
                or a.diagonal().any() or (a != a.T).nnz):
            raise ValueError("input adjacency must be symmetric, nonnegative, finite and loop-free")
        self.adjacency = a
        self._validate_masks()
        if self.task == "multiclass" and (not np.isfinite(self.labels).all()
                                          or not np.all(self.labels.sum(axis=1) == 1.)
                                          or not np.isin(self.labels, [0, 1]).all()):
            raise ValueError("multiclass labels must be fully observed one-hot rows")

    def with_split(self, train_mask, val_mask, test_mask):
        """Share a validated graph, features and targets with a fresh observation split."""
        dataset = copy(self)
        dataset.train_mask, dataset.val_mask, dataset.test_mask = train_mask, val_mask, test_mask
        dataset._validate_masks()
        return dataset

    def _validate_masks(self):
        shape = self.labels.shape
        masks = [_mask(x, shape, name) for x, name in
                 [(self.train_mask, "train_mask"), (self.val_mask, "val_mask"), (self.test_mask, "test_mask")]]
        self.train_mask, self.val_mask, self.test_mask = masks
        if not self.train_mask.any() or not self.val_mask.any():
            raise ValueError("training and validation must each contain observed labels")
        if np.any(sum(m.astype(np.int8) for m in masks) > 1):
            raise ValueError("training, validation and test observations overlap")
        if self.task == "multiclass" and any(not (m == m[:, :1]).all() for m in masks):
            raise ValueError("multiclass splits must contain whole-node masks")
        if not np.isin(self.labels[self.train_mask | self.val_mask | self.test_mask], [0, 1]).all():
            raise ValueError("observed label entries must be binary; NaN is allowed only outside the masks")


def _adjacency(edges, n, weights=None):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("edges must be an integer array of shape (E, 2)")
    if (edges < 0).any() or (edges >= n).any() or (edges[:, 0] == edges[:, 1]).any():
        raise ValueError("invalid edge endpoint or self-loop")
    edges = np.sort(edges, axis=1)
    if len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("list each undirected edge once")
    if np.iscomplexobj(weights):
        raise ValueError("edge weights must be real-valued")
    values = np.ones(len(edges)) if weights is None else np.asarray(weights)
    if (values.dtype.kind not in "bfiu" or values.shape != (len(edges),)
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError("edge weights must be finite and positive")
    a = sparse.csr_matrix((values, (edges[:, 0], edges[:, 1])), shape=(n, n))
    return (a + a.T).tocsr()


def load_dataset(path):
    """Read dense features, multilabel targets, masks and a once-listed weighted edge list."""
    with np.load(path, allow_pickle=False) as archive:
        expected = {"features", "labels", "train_mask", "val_mask", "test_mask", "edges"}
        missing = expected - set(archive.files)
        if missing:
            raise ValueError(f"missing input arrays: {sorted(missing)}")
        x = archive["features"]
        if x.ndim != 2:
            raise ValueError("features must be a matrix")
        a = _adjacency(archive["edges"], len(x), archive.get("weights"))
        return Dataset(a, x, archive["labels"], archive["train_mask"], archive["val_mask"], archive["test_mask"])


def _node_split(n, seed):
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    assignment = np.full(n, 2)
    assignment[permutation[:int(n * .6)]] = 0
    assignment[permutation[int(n * .6):int(n * .8)]] = 1
    return [assignment == i for i in range(3)]


def demo_dataset(seed=17):
    """A small homophilous graph with overlapping labels and redundant features."""
    rng = np.random.default_rng(seed)
    n, groups = 64, 8
    group = np.repeat(np.arange(groups), n // groups)
    centers = rng.normal(size=(groups, 4))
    signal = centers[group] + rng.normal(scale=.08, size=(n, 4))
    features = np.column_stack([signal, signal, signal[:, :2]])
    labels = np.column_stack([group % 2 == 0, group < 4, np.isin(group, [0, 3, 5, 6])]).astype(float)
    left, right = np.triu_indices(n, k=1)
    keep = (right == left + 1) | ((group[left] == group[right]) & (rng.random(len(left)) < .35))
    a = _adjacency(np.column_stack((left[keep], right[keep])), n)
    return Dataset(a, features, labels, *_node_split(n, seed))


SNAP_URL = "https://snap.stanford.edu/data/facebook.tar.gz"
SNAP_SHA256 = "78594c43169b698e99a77741bc298581af87146e4f3d3e8ad48a48361b5d92b6"


def snap_ego_dataset(seed=17, ego=0, *, content=None):
    """Load one published ego graph. A supplied archive permits repeatable offline splits."""
    if not isinstance(ego, int) or ego < 0:
        raise ValueError("ego must be a nonnegative integer")
    if content is None:
        with urlopen(SNAP_URL, timeout=30) as response:
            content = response.read()
    if sha256(content).hexdigest() != SNAP_SHA256:
        raise ValueError("SNAP archive checksum differs from the documented release")
    with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
        prefix = f"facebook/{ego}"
        rows = np.loadtxt(archive.extractfile(prefix + ".feat"), dtype=int)
        ids = {int(source): i for i, source in enumerate(rows[:, 0])}
        links = np.loadtxt(archive.extractfile(prefix + ".edges"), dtype=int)
        edges = sorted({tuple(sorted((ids[int(u)], ids[int(v)]))) for u, v in links if u != v})
        circles = [line.split()[1:] for line in archive.extractfile(prefix + ".circles")]
    labels = np.zeros((len(rows), len(circles)), dtype=float)
    for j, members in enumerate(circles):
        for node in members:
            labels[ids[int(node)], j] = 1.
    return Dataset(_adjacency(np.asarray(edges), len(rows)), rows[:, 1:], labels, *_node_split(len(rows), seed))


def _feature_payload(x):
    """Compare the actual incremental NPZ entry sizes; all other entries are shared."""
    rows, cols = x.shape
    shape = np.array(x.shape, dtype=np.int64)
    candidates = [(x.nbytes, "dense")]
    if np.logical_or(x == 0, x == 1).all():
        candidates.append((rows * ((cols + 7) // 8) + shape.nbytes, "bits"))
    candidates.append((np.count_nonzero(x) * 16 + (rows + 1) * 8 + shape.nbytes, "csr"))
    best_size = np.inf
    best_payload = None
    for data_bytes, encoding in sorted(candidates):
        if data_bytes >= best_size:
            break
        if encoding == "bits":
            payload = {"feature_bits": np.packbits(x.astype(bool), axis=1), "feature_shape": shape}
        elif encoding == "csr":
            xs = sparse.csr_matrix(x)
            payload = {"feature_data": xs.data, "feature_indices": xs.indices.astype(np.int64),
                       "feature_indptr": xs.indptr.astype(np.int64), "feature_shape": shape}
        else:
            payload = {"features": x}
        buffer = BytesIO()
        np.savez(buffer, **payload)
        if buffer.tell() < best_size:
            best_size, best_payload = buffer.tell(), payload
    return best_payload


def graph_archive(adjacency, features, targets, counts, partition, columns):
    """Actual NPZ deployment bytes, including provenance, training targets and ownership."""
    a = adjacency.tocsr(copy=True)
    a.sort_indices()
    payload = _feature_payload(np.ascontiguousarray(features, dtype=np.float64))
    buffer = BytesIO()
    np.savez(buffer, indptr=a.indptr.astype(np.int64), indices=a.indices.astype(np.int64),
             weights=a.data.astype(np.float64), **payload, targets=np.asarray(targets, dtype=np.float64),
             counts=np.asarray(counts, dtype=np.int64), owner=partition.owner.astype(np.int64),
             centers=partition.centers.astype(np.int64), columns=np.asarray(columns, dtype=np.int64))
    return buffer.getvalue()


def _restore_csr(values, indices, indptr, shape, field):
    # SciPy may prune trailing entries at construction. Check the stored lengths first.
    if (indptr.shape != (shape[0] + 1,) or indptr.dtype.kind not in "iu"
            or indices.ndim != 1 or indices.dtype.kind not in "iu"
            or values.shape != indices.shape or values.dtype.kind not in "fiu"
            or indptr[0] != 0 or indptr[-1] != len(indices) or (indptr[1:] < indptr[:-1]).any()
            or (indices < 0).any() or (indices >= shape[1]).any() or not np.isfinite(values).all()):
        raise ValueError(f"invalid {field} CSR arrays")
    matrix = sparse.csr_matrix((values, indices, indptr), shape=shape)
    matrix.sum_duplicates()
    return matrix


def load_compressed(path):
    """Restore A', P', and the data needed for hard-column retraining and prediction lift."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    required = {"weights", "indices", "indptr", "owner", "centers", "columns", "counts", "targets"}
    missing = required - arrays.keys()
    if missing:
        raise ValueError(f"missing deployment arrays: {sorted(missing)}")
    centers, owner, columns = arrays["centers"], arrays["owner"], arrays["columns"]
    for name, vector in (("centers", centers), ("owner", owner), ("columns", columns)):
        if vector.ndim != 1 or not vector.size or vector.dtype.kind not in "iu" or (vector < 0).any():
            raise ValueError(f"{name} must be a nonempty vector of nonnegative indices")
    m = len(centers)
    if (centers.max() >= len(owner) or owner.max() >= m
            or not np.array_equal(owner[centers], np.arange(m))):
        raise ValueError("center and owner indices are inconsistent")
    if np.unique(columns).size != len(columns):
        raise ValueError("selected columns must be distinct")

    expected_shape = (m, len(columns))
    forms = {"features", "feature_bits", "feature_data"} & arrays.keys()
    if len(forms) != 1:
        raise ValueError("archive must contain one feature encoding")
    if "features" not in forms:
        shape = arrays.pop("feature_shape", None)
        if shape is None or shape.dtype.kind not in "iu" or not np.array_equal(shape, expected_shape):
            raise ValueError("encoded feature shape disagrees with centers and columns")
    if "feature_bits" in forms:
        bits = arrays.pop("feature_bits")
        if bits.shape != (m, (len(columns) + 7) // 8) or bits.dtype != np.uint8:
            raise ValueError("packed feature bytes disagree with the declared shape")
        arrays["features"] = np.unpackbits(bits, axis=1, count=len(columns)).astype(np.float64)
    elif "feature_data" in forms:
        if not {"feature_indices", "feature_indptr"} <= arrays.keys():
            raise ValueError("missing sparse feature index arrays")
        xs = _restore_csr(arrays.pop("feature_data"), arrays.pop("feature_indices"),
                          arrays.pop("feature_indptr"), expected_shape, "feature")
        arrays["features"] = xs.toarray()
    x = arrays["features"]
    if x.shape != expected_shape or x.dtype.kind not in "fibu" or not np.isfinite(x).all():
        raise ValueError("features must be finite with one row per center and one column per retained attribute")
    targets, counts = arrays["targets"], arrays["counts"]
    sizes = np.bincount(owner.astype(np.intp), minlength=m)
    if (counts.ndim != 2 or counts.shape[0] != m or counts.shape[1] == 0 or counts.dtype.kind not in "iu"
            or targets.shape != counts.shape or targets.dtype.kind not in "fibu"
            or (counts < 0).any() or (counts > sizes[:, None]).any() or not counts.any()):
        raise ValueError("invalid ball-label observation counts or target dimensions")
    observed = targets[counts > 0]
    if not np.isfinite(observed).all() or (observed < 0).any() or (observed > 1).any():
        raise ValueError("observed ball-label targets must be probabilities")

    a = _restore_csr(arrays.pop("weights"), arrays.pop("indices"), arrays.pop("indptr"), (m, m), "adjacency")
    mass = np.asarray(a.sum(axis=1)).ravel()
    if (a.data < 0).any() or (a != a.T).nnz or not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("deployment adjacency must be nonnegative, symmetric and have positive finite row masses")
    return a, a.multiply((1 / mass)[:, None]).tocsr(), arrays
