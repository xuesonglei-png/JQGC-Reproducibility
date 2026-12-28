"""Matched node- and feature-budget pooling controls for representative graphs."""

from io import BytesIO

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import DisjointSet
from scipy.sparse.csgraph import connected_components

from .representation_graph import RepresentativeGraph, _edge_variants
from .structure import Partition


_STRATEGIES = {"project_zero", "random_connected", "heavy_edge", "random_columns"}


def _validated_inputs(adjacency, features, centers, owner, columns):
    graph = sparse.csr_matrix(adjacency, dtype=np.float32, copy=True)
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()

    if (graph.shape[0] != graph.shape[1] or graph.shape[0] < 1
            or not np.isfinite(graph.data).all() or (graph.data < 0).any()):
        raise ValueError("adjacency must be a finite, nonnegative square matrix")
    if (graph != graph.T).nnz:
        raise ValueError("adjacency must be symmetric")

    if sparse.issparse(features):
        values = sparse.csr_matrix(features, dtype=np.float32, copy=False)
        if not np.isfinite(values.data).all():
            raise ValueError("features must be finite")
    else:
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("features must be a finite matrix")

    nodes, feature_count = values.shape
    centers = np.asarray(centers)
    owner = np.asarray(owner)
    columns = np.asarray(columns)
    for name, indices in (("centers", centers), ("owner", owner), ("columns", columns)):
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or indices.size == 0:
            raise ValueError(f"{name} must be a nonempty integer vector")

    if graph.shape != (nodes, nodes) or owner.shape != (nodes,):
        raise ValueError("adjacency, features and owner must have matching node counts")
    if (centers.min() < 0 or centers.max() >= nodes or owner.min() < 0
            or owner.max() >= len(centers)
            or not np.array_equal(owner[centers], np.arange(len(centers)))):
        raise ValueError("centers and owner must describe a valid partition")
    if (np.unique(centers).size != len(centers) or columns.min() < 0
            or columns.max() >= feature_count or np.unique(columns).size != len(columns)):
        raise ValueError("centers and columns must contain distinct valid indices")

    return graph, values, centers.astype(np.intp, copy=False), owner.astype(np.intp, copy=False), \
        columns.astype(np.intp, copy=False)


def _contract_to_budget(adjacency, target_count, strategy, seed):
    """Contract adjacent singleton regions until the requested count is reached."""
    node_count = adjacency.shape[0]
    if target_count < 1 or target_count > node_count:
        raise ValueError("the representative budget must be between one and the node count")
    component_count, _ = connected_components(adjacency, directed=False)
    if target_count < component_count:
        raise ValueError("the representative budget must retain at least one node per component")

    edges = sparse.triu(adjacency, k=1, format="coo")
    edges.eliminate_zeros()
    edge_count = edges.nnz
    generator = np.random.default_rng(seed)

    if target_count == node_count:
        group_ids = np.arange(node_count, dtype=np.intp)
    else:
        if strategy == "random_connected":
            order = generator.permutation(edge_count)
        else:
            degree = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float64)
            denominator = np.sqrt(degree[edges.row] * degree[edges.col])
            weights = edges.data.astype(np.float64) / denominator
            tie_break = generator.random(edge_count)
            order = np.lexsort((np.arange(edge_count), tie_break, -weights))

        groups = DisjointSet(range(node_count))
        remaining = node_count
        for edge in order:
            if groups.merge(int(edges.row[edge]), int(edges.col[edge])):
                remaining -= 1
                if remaining == target_count:
                    break
        if remaining != target_count:
            raise ValueError("the input graph cannot reach the requested connected budget")
        roots = np.fromiter((groups[i] for i in range(node_count)), dtype=np.intp, count=node_count)
        _, group_ids = np.unique(roots, return_inverse=True)

    group_sizes = np.bincount(group_ids, minlength=target_count)
    ordered_nodes = np.argsort(group_ids, kind="stable")
    members = np.split(ordered_nodes, np.cumsum(group_sizes)[:-1])
    return members, generator


def _partition(adjacency, target_count, strategy, seed):
    members, generator = _contract_to_budget(adjacency, target_count, strategy, seed)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    centers = []
    for group in members:
        if strategy == "random_connected":
            center = int(generator.choice(group))
        else:
            center = int(group[np.argmax(degree[group])])
        centers.append(center)

    order = np.argsort(centers, kind="stable")
    centers = np.asarray(centers, dtype=np.intp)[order]
    owner = np.empty(adjacency.shape[0], dtype=np.intp)
    for ball, member_index in enumerate(order):
        owner[members[member_index]] = ball
    return Partition(centers, owner)


def _selected_features(features, centers, columns):
    if sparse.issparse(features):
        return features[centers][:, columns].tocsr().astype(np.float32, copy=False)
    return np.ascontiguousarray(features[np.ix_(centers, columns)], dtype=np.float32)


def matched_graph(adjacency, features, centers, owner, columns, *, strategy, seed) -> RepresentativeGraph:
    """Construct a connected-pooling or random-column control at a matched budget.

    ``random_connected`` shuffles original undirected edges and contracts them
    while maintaining connected clusters. ``heavy_edge`` greedily contracts
    edges in descending order of ``A_uv / sqrt(d_u d_v)``. Both retain the
    supplied column set and choose a real node as each representative.
    ``random_columns`` retains the supplied partition and uniformly samples
    the same number of original feature columns. All controls use the same
    zero-contrast quotient construction. ``project_zero`` uses the supplied
    rows and columns to isolate the effect of edge reweighting.
    """
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {sorted(_STRATEGIES)}")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    graph, values, centers, owner, columns = _validated_inputs(
        adjacency, features, centers, owner, columns)
    generator = np.random.default_rng(seed)

    if strategy in {"random_columns", "project_zero"}:
        selected_columns = (np.sort(generator.choice(values.shape[1], size=len(columns), replace=False))
                            if strategy == "random_columns" else columns)
        partition = Partition(centers, owner)
    else:
        partition = _partition(graph, len(centers), strategy, seed)
        selected_columns = columns

    coarse_features = _selected_features(values, partition.centers, selected_columns)
    looped = (graph + sparse.eye(graph.shape[0], format="csr")).tocsr()
    # No attribute probe is consumed when contrast is zero. Reuse the project
    # aggregation and diagonal normalization rather than constructing another quotient.
    empty_probe = np.empty((graph.shape[0], 0), dtype=np.float64)
    variants = _edge_variants(looped, partition, empty_probe, coarse_features, selected_columns, (0.,))
    return variants[0.]



def _matrix_archive_size(matrix):
    buffer = BytesIO()
    if sparse.issparse(matrix):
        sparse.save_npz(buffer, sparse.csr_matrix(matrix), compressed=True)
    else:
        np.save(buffer, np.asarray(matrix), allow_pickle=False)
    return buffer.tell()


def serialized_payload_bytes(graph):
    """Return exact serialized bytes for the project's three graph artifacts."""
    adjacency_bytes = _matrix_archive_size(graph.adjacency)
    feature_bytes = _matrix_archive_size(graph.features)
    maps = BytesIO()
    np.savez_compressed(maps, owner=np.asarray(graph.partition.owner, dtype=np.int32),
                        centers=np.asarray(graph.partition.centers, dtype=np.int32),
                        columns=np.asarray(graph.columns, dtype=np.int32))
    map_bytes = maps.tell()
    return {"adjacency_bytes": adjacency_bytes, "feature_bytes": feature_bytes,
            "maps_bytes": map_bytes, "total_bytes": adjacency_bytes + feature_bytes + map_bytes}


def matched_payload_report(reference, control):
    """Check matched node/column budgets and report exact serialized-size change."""
    reference_nodes = reference.partition.owner.size
    control_nodes = control.partition.owner.size
    reference_representatives = reference.partition.centers.size
    control_representatives = control.partition.centers.size
    reference_columns = len(reference.columns)
    control_columns = len(control.columns)
    matched = (reference_nodes == control_nodes
               and reference_representatives == control_representatives
               and reference_columns == control_columns)
    if not matched:
        raise ValueError("control and reference must use the same source, representative and column counts")

    reference_size = serialized_payload_bytes(reference)
    control_size = serialized_payload_bytes(control)
    difference = control_size["total_bytes"] - reference_size["total_bytes"]
    return {
        "source_node_counts_match": True,
        "representative_counts_match": True,
        "column_counts_match": True,
        "source_node_count": reference_nodes,
        "representative_count": reference_representatives,
        "column_count": reference_columns,
        "reference": reference_size,
        "control": control_size,
        "difference_bytes": difference,
        "difference_fraction_of_reference": difference / reference_size["total_bytes"],
    }
