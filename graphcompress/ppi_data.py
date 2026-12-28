"""GraphSAGE's inductive tissue PPI data, with the published GAT grouping.

Source: https://snap.stanford.edu/graphsage/ppi.zip
Grouping: https://github.com/PetarV-/GAT/blob/465ca7af124a9091dc6678ecc11bda86b2906fa7/utils/process_ppi.py
The archive uses undirected node-link edges and the original val/test flags.
We keep the source features (no normalization fitted on validation or test).
"""

from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, gettempdir
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


PPI_URL = "https://snap.stanford.edu/graphsage/ppi.zip"
PPI_SHA256 = "53aeb76e54fd41b645e7edb48b62929240b89839495396b048086fd212503fbd"
_SPLIT_IDS = {"train": range(1, 21), "valid": range(21, 23), "test": range(23, 25)}


def _verify(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != PPI_SHA256:
        raise ValueError("PPI archive SHA-256 differs from the pinned Stanford release")


def cached_archive():
    """Download the original zip once and expose only a verified complete file."""
    path = Path(gettempdir()) / f"graphcompress-ppi-{PPI_SHA256[:12]}.zip"
    if path.is_file():
        _verify(path)
        return path
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix="graphcompress-ppi-", suffix=".part", delete=False) as out:
            temporary = Path(out.name)
            with urlopen(PPI_URL, timeout=90) as response:
                for block in iter(lambda: response.read(1 << 20), b""):
                    out.write(block)
        _verify(temporary)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _group_nodes(adjacency, split_codes, first_ids, expected_counts):
    """Published GAT DFS numbering, separately within the source-defined splits.

    Components with 1 or 2 members retain all their nodes and go into the
    first tissue of the *same* split, exactly as in the GAT reference code.
    """
    count, component = connected_components(adjacency, directed=False)
    sizes = np.bincount(component, minlength=count)
    split_min = np.full(count, 3)
    split_max = np.full(count, -1)
    np.minimum.at(split_min, component, split_codes)
    np.maximum.at(split_max, component, split_codes)
    if not np.array_equal(split_min, split_max):
        raise ValueError("PPI edge crosses an official train/validation/test boundary")
    # csgraph returns components in first-node order, the DFS order of the
    # published preprocessing. Enforce this order explicitly for reproducibility.
    _, first = np.unique(component, return_index=True)
    ids = np.empty(count, dtype=np.int64)
    for split, (first_id, expected) in enumerate(zip(first_ids, expected_counts)):
        selected = np.flatnonzero((sizes >= 3) & (split_min == split))
        selected = selected[np.argsort(first[selected])]
        if len(selected) != expected:
            raise ValueError(f"PPI split {split} has {len(selected)} main components; expected {expected}")
        ids[split_min == split] = first_id
        ids[selected] = first_id + np.arange(expected)
    return ids[component]


@lru_cache(maxsize=1)
def _inputs(path):
    with ZipFile(path) as archive:
        graph = json.loads(archive.read("ppi/ppi-G.json"))
        feature_ids = json.loads(archive.read("ppi/ppi-id_map.json"))
        with archive.open("ppi/ppi-feats.npy") as source:
            features = np.load(source, allow_pickle=False)
    if graph["directed"]:
        raise ValueError("expected the undirected Stanford PPI source")
    nodes = graph["nodes"]
    ids = np.array([entry["id"] for entry in nodes], dtype=int)
    n = len(nodes)
    if len(np.unique(ids)) != n or features.shape != (n, 50) or not np.isfinite(features).all():
        raise ValueError("unexpected PPI node IDs or feature dimensions")
    positions = {int(node): i for i, node in enumerate(ids)}
    feature_rows = np.array([feature_ids[str(node)] for node in ids], dtype=int)
    if not np.array_equal(np.sort(feature_rows), np.arange(n)):
        raise ValueError("PPI feature ID map must cover every feature row once")
    features = np.ascontiguousarray(features[feature_rows])
    flags = np.array([(entry["val"], entry["test"]) for entry in nodes], dtype=bool)
    if np.any(flags.all(axis=1)):
        raise ValueError("PPI validation and test flags overlap")
    codes = flags[:, 0].astype(int) + 2 * flags[:, 1]
    edges = np.array([(positions[e["source"]], positions[e["target"]]) for e in graph["links"]], dtype=int)
    a = sparse.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)
    a.sort_indices()
    owners = _group_nodes(a, codes, (1, 21, 23), (20, 2, 2))
    return ids, features, a, owners


@lru_cache(maxsize=3)
def _split_labels(path, split):
    """Decode only requested rows from the source's single flat JSON label map."""
    raw_ids, _, _, owners = _inputs(path)
    rows = np.flatnonzero(np.isin(owners, _SPLIT_IDS[split]))
    wanted = {int(raw_ids[row]): i for i, row in enumerate(rows)}
    values = np.empty((len(rows), 121), dtype=np.float32)
    with ZipFile(path) as archive:
        raw = archive.read("ppi/ppi-class_map.json")
    # A single compressed entry contains *all* labels. Scan keys, and parse a
    # value array only if its node belongs to this split. The pinned schema
    # is a flat mapping of integer-string node IDs to binary numeric arrays.
    for match in re.finditer(rb'"([0-9]+)"\s*:\s*(\[[^\[\]]*\])', raw):
        pos = wanted.pop(int(match.group(1)), None)
        if pos is None:
            continue
        labels = np.asarray(json.loads(match.group(2)), dtype=np.float32)
        if labels.shape != (121,):
            raise ValueError("PPI labels must be binary with 121 columns")
        values[pos] = labels
    if wanted:
        raise ValueError("PPI class map omitted nodes of the requested split")
    if not np.logical_or(values == 0, values == 1).all():
        raise ValueError("PPI labels must be binary with 121 columns")
    return {g: values[owners[rows] == g] for g in _SPLIT_IDS[split]}


@dataclass(frozen=True)
class PpiGraph:
    graph_id: int
    adjacency: sparse.csr_matrix
    features: np.ndarray
    node_ids: np.ndarray
    _archive: Path = field(repr=False)
    _split: str = field(repr=False)

    @cached_property
    def labels(self):
        return _split_labels(self._archive, self._split)[self.graph_id]


def load_ppi(split, archive=None):
    """Return 20 train, 2 valid, or 2 test graphs; labels are accessed lazily."""
    if split == "val":
        split = "valid"
    if split not in _SPLIT_IDS:
        raise ValueError("split must be train, valid (or val), or test")
    path = cached_archive() if archive is None else Path(archive).resolve()
    if archive is not None:
        _verify(path)
    ids, features, adjacency, owners = _inputs(path)
    graphs = []
    for graph_id in _SPLIT_IDS[split]:
        rows = np.flatnonzero(owners == graph_id)
        graphs.append(PpiGraph(graph_id, adjacency[rows][:, rows].tocsr(),
                               features[rows], ids[rows], path, split))
    return graphs
