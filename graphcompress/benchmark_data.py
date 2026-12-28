"""Adapters for the four benchmark NPZ graphs and the official WikiCS split file."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .data import Dataset


DEFAULT_GNNBENCH_ROOT = Path(
    "data/gnn-benchmark/npz"
)
DEFAULT_WIKICS_FILE = Path(
    "data/wikics/data.json"
)

_NPZ_FILES = {
    "coauthor-cs": "ms_academic_cs.npz",
    "coauthor-physics": "ms_academic_phy.npz",
    "photo": "amazon_electronics_photo.npz",
    "computers": "amazon_electronics_computers.npz",
}


@dataclass(frozen=True)
class NodeSplit:
    index: int
    train_mask: np.ndarray
    validation_mask: np.ndarray
    test_mask: np.ndarray
    protocol: str
    seed: int | None = None
    stopping_mask: np.ndarray | None = None


@dataclass(frozen=True)
class BenchmarkGraph:
    name: str
    adjacency: sparse.csr_matrix
    features: sparse.csr_matrix | np.ndarray
    labels: np.ndarray
    node_ids: np.ndarray
    splits: tuple[NodeSplit, ...]


@dataclass(frozen=True)
class BenchmarkSplit:
    dataset: str
    split_id: int
    data: Dataset
    protocol: str
    stopping_mask: np.ndarray | None = None
    node_ids: np.ndarray | None = None


def _binary_sparse(archive, prefix):
    shape = tuple(int(value) for value in archive[f"{prefix}_shape"])
    matrix = sparse.csr_matrix((archive[f"{prefix}_data"], archive[f"{prefix}_indices"],
                                archive[f"{prefix}_indptr"]), shape=shape)
    if (matrix.dtype.kind not in "biuf" or not np.isfinite(matrix.data).all()
            or (matrix.data < 0).any()):
        raise ValueError(f"{prefix} must contain finite nonnegative entries")
    matrix.eliminate_zeros()
    matrix.sum_duplicates()
    matrix = matrix.astype(np.float32, copy=False)
    matrix.data.fill(1.)
    return matrix


def _load_npz_graph(name, root, train_per_class, validation_per_class, seeds):
    path = root / _NPZ_FILES[name]
    with np.load(path, allow_pickle=False) as archive:
        required = {"labels", "adj_data", "adj_indices", "adj_indptr", "adj_shape",
                    "attr_data", "attr_indices", "attr_indptr", "attr_shape"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path.name} is missing arrays {sorted(missing)}")
        encoded_labels = np.asarray(archive["labels"])
        adjacency = _binary_sparse(archive, "adj")
        features = _binary_sparse(archive, "attr")
    if (min(features.shape) < 1 or adjacency.shape[0] != adjacency.shape[1]
            or features.shape[0] != adjacency.shape[0]
            or encoded_labels.shape != (adjacency.shape[0],) or encoded_labels.dtype.kind not in "iu"):
        raise ValueError(f"{path.name} has incompatible graph, feature or label dimensions")

    # Match gnn-benchmark preprocessing: undirected, unweighted, loop-free,
    # largest connected component and binary bag-of-words attributes.
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    component_count, component_ids = connected_components(adjacency, directed=False)
    component_sizes = np.bincount(component_ids, minlength=component_count)
    largest_component = int(np.argsort(component_sizes)[::-1][0])
    keep = np.flatnonzero(component_ids == largest_component)
    adjacency = adjacency[keep][:, keep].tocsr()
    features = features[keep].tocsr()
    _, class_ids = np.unique(encoded_labels[keep], return_inverse=True)
    class_ids = class_ids.ravel()
    splits = []
    for split_id, seed in enumerate(seeds):
        rng = np.random.RandomState(seed)
        train = _sample_classes(rng, class_ids, train_per_class)
        validation = _sample_classes(rng, class_ids, validation_per_class, forbidden=train)
        train_mask = _mask_from_indices(train, len(keep))
        validation_mask = _mask_from_indices(validation, len(keep))
        test_mask = ~(train_mask | validation_mask)
        if not test_mask.any():
            raise ValueError("training and validation exhaust the graph; no test nodes remain")
        protocol = (f"gnn-benchmark standardize; {train_per_class} train and "
                    f"{validation_per_class} validation nodes per class; seed={seed}")
        splits.append(NodeSplit(split_id, train_mask, validation_mask, test_mask, protocol, int(seed)))
    return BenchmarkGraph(name, adjacency, features, class_ids, keep, tuple(splits))


def _sample_classes(rng, labels, count, forbidden=()):
    forbidden = set(int(index) for index in forbidden)
    selected = []
    for class_id in range(int(labels.max()) + 1):
        candidates = np.flatnonzero(labels == class_id)
        candidates = np.asarray([index for index in candidates if int(index) not in forbidden], dtype=np.int64)
        if len(candidates) < count:
            raise ValueError(f"class {class_id} has fewer than {count} available nodes")
        selected.append(rng.choice(candidates, count, replace=False))
    return np.concatenate(selected)


def _mask_from_indices(indices, node_count):
    mask = np.zeros(node_count, dtype=bool)
    mask[indices] = True
    return mask


def _load_wikics(path, *, split_protocol="official", seeds=range(10),
                  train_per_class=20, validation_per_class=30):
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"features", "labels", "links", "train_masks", "stopping_masks", "val_masks", "test_mask"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"WikiCS data.json is missing fields {sorted(missing)}")
    features = np.asarray(payload.pop("features"), dtype=np.float32)
    class_ids = np.asarray(payload["labels"])
    if (features.ndim != 2 or min(features.shape) < 1 or class_ids.shape != (len(features),)
            or class_ids.dtype.kind not in "iu"):
        raise ValueError("WikiCS features and labels have incompatible dimensions")
    if not np.isfinite(features).all() or class_ids.min(initial=0) < 0:
        raise ValueError("WikiCS features or labels are invalid")
    _, class_ids = np.unique(class_ids, return_inverse=True)
    class_ids = class_ids.ravel()
    if len(payload["links"]) != len(features):
        raise ValueError("WikiCS adjacency list must have one row per node")
    rows = np.repeat(np.arange(len(features)), [len(neighbors) for neighbors in payload["links"]])
    columns = np.asarray([neighbor for neighbors in payload["links"] for neighbor in neighbors], dtype=np.int64)
    if columns.size and ((columns < 0).any() or (columns >= len(features)).any()):
        raise ValueError("WikiCS edge endpoint is outside the node range")
    adjacency = sparse.csr_matrix((np.ones(len(columns), dtype=np.float32), (rows, columns)),
                                  shape=(len(features), len(features)))
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.data.fill(1.)
    adjacency.sort_indices()

    def masks(name, shape):
        raw = np.asarray(payload[name])
        if raw.shape != shape or not np.isin(raw, [0, 1]).all():
            raise ValueError(f"WikiCS {name} must be binary and have shape {shape}")
        result = raw.astype(bool, copy=False)
        if not result.any(axis=-1).all():
            raise ValueError(f"WikiCS {name} contains an empty split")
        return result

    if split_protocol == "official":
        split_shape = (20, len(features))
        train = masks("train_masks", split_shape)
        stop = masks("stopping_masks", split_shape)
        validation = masks("val_masks", split_shape)
        test = masks("test_mask", (len(features),))
        if (train.astype(np.uint8) + stop + validation + test > 1).any():
            raise ValueError("official WikiCS train, stopping, validation and test masks overlap")
        protocol = "official WikiCS split; train/stopping/validation masks preserved; fixed test mask"
        splits = tuple(NodeSplit(i, train[i], validation[i], test, protocol, stopping_mask=stop[i])
                       for i in range(20))
    elif split_protocol == "fresh-stratified":
        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("fresh WikiCS split seeds must be nonempty and unique")
        splits = []
        for index, seed in enumerate(seeds):
            rng = np.random.RandomState(seed)
            train_rows = _sample_classes(rng, class_ids, train_per_class)
            validation_rows = _sample_classes(rng, class_ids, validation_per_class,
                                               forbidden=train_rows)
            train_mask = _mask_from_indices(train_rows, len(features))
            validation_mask = _mask_from_indices(validation_rows, len(features))
            test_mask = ~(train_mask | validation_mask)
            protocol = ("custom transductive stratified split; "
                        f"{train_per_class} train and {validation_per_class} validation nodes per class; "
                        f"seed={seed}; not the official WikiCS test split")
            splits.append(NodeSplit(index, train_mask, validation_mask, test_mask,
                                    protocol, int(seed)))
        splits = tuple(splits)
    else:
        raise ValueError(f"unknown WikiCS split protocol {split_protocol!r}")
    return BenchmarkGraph("wikics", adjacency, features, class_ids,
                          np.arange(len(features), dtype=np.int64), splits)


def load_benchmark_graph(name, *, gnnbench_root=DEFAULT_GNNBENCH_ROOT,
                         wikics_file=DEFAULT_WIKICS_FILE, seeds=range(10),
                         train_per_class=20, validation_per_class=30,
                         wiki_split_protocol="official"):
    """Load shared float32 graph features and one-dimensional node masks for each split."""
    name = name.lower().replace("_", "-")
    aliases = {"cs": "coauthor-cs", "physics": "coauthor-physics",
               "wiki-cs": "wikics", "amazon-photo": "photo", "amazon-computers": "computers"}
    name = aliases.get(name, name)
    if (not isinstance(train_per_class, (int, np.integer)) or train_per_class < 1
            or not isinstance(validation_per_class, (int, np.integer)) or validation_per_class < 1):
        raise ValueError("train and validation counts per class must be positive integers")
    if name == "wikics":
        return _load_wikics(Path(wikics_file), split_protocol=wiki_split_protocol, seeds=seeds,
                            train_per_class=train_per_class,
                            validation_per_class=validation_per_class)
    if name not in _NPZ_FILES:
        raise ValueError(f"unknown graph benchmark {name!r}")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("NPZ split seeds must be nonempty and unique")
    if any(not isinstance(n, (int, np.integer)) or n < 1
           for n in (train_per_class, validation_per_class)):
        raise ValueError("train and validation counts per class must be positive integers")
    return _load_npz_graph(name, Path(gnnbench_root), train_per_class, validation_per_class, seeds)


def load_benchmark_splits(name, *, gnnbench_root=DEFAULT_GNNBENCH_ROOT,
                          wikics_file=DEFAULT_WIKICS_FILE, seeds=range(10),
                          train_per_class=20, validation_per_class=30,
                          wiki_split_protocol="official"):
    """Build the dense, float64 Dataset objects required by supervised compression."""
    graph = load_benchmark_graph(name, gnnbench_root=gnnbench_root, wikics_file=wikics_file,
                                 seeds=seeds, train_per_class=train_per_class,
                                 validation_per_class=validation_per_class,
                                 wiki_split_protocol=wiki_split_protocol)
    features = graph.features.astype(np.float64, copy=False)
    if sparse.issparse(features):
        features = features.toarray()
    one_hot = np.eye(int(graph.labels.max()) + 1)[graph.labels]
    result = []
    for split in graph.splits:
        if not result:
            data = Dataset(graph.adjacency, features, one_hot, split.train_mask,
                           split.validation_mask, split.test_mask, task="multiclass")
        else:
            data = result[0].data.with_split(split.train_mask, split.validation_mask, split.test_mask)
        result.append(BenchmarkSplit(graph.name, split.index, data, split.protocol,
                                     stopping_mask=split.stopping_mask, node_ids=graph.node_ids))
    return result



