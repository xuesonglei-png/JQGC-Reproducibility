import numpy as np
from scipy import sparse

from graphcompress.representation_graph import RepresentativeHierarchy
from graphcompress.structure import Partition


def test_feedback_cap_rebuilds_partition_and_probe_from_final_columns(monkeypatch):
    adjacency = sparse.diags([np.ones(5), np.ones(5)], [-1, 1], format="csr")
    features = np.arange(24, dtype=np.float32).reshape(6, 4)
    hierarchy = RepresentativeHierarchy(
        adjacency,
        features,
        [0.5],
        seed=17,
        merge_objective="spatial",
        column_objective="raw_sse",
        feedback_rounds=0,
    )

    owner = np.repeat(np.arange(3), 2)
    partitions = {
        (0, 1): Partition(np.array([0, 2, 4]), owner),
        (1, 2): Partition(np.array([1, 3, 5]), owner),
        (2, 3): Partition(np.array([0, 3, 4]), owner),
    }
    partition_calls = []

    def materialize_partition(node_count, columns):
        key = tuple(columns.tolist())
        partition_calls.append(key)
        probe = np.full((len(owner), 1), float(key[0]), dtype=np.float32)
        mass = np.full(len(owner), float(key[0] + 1), dtype=np.float32)
        return partitions[key], probe, mass

    updates = iter((np.array([1, 2]), np.array([2, 3])))
    monkeypatch.setattr(hierarchy, "_partition_for_columns", materialize_partition)
    monkeypatch.setattr(
        hierarchy,
        "_columns_for_partition",
        lambda partition, node_count, fraction: next(updates),
    )

    initial = hierarchy.partitions[hierarchy.counts[0.5]]
    final = hierarchy._feedback_partition(
        3, 0.5, initial, np.array([0, 1]), max_rounds=2)
    partition, columns, probe, mass, rounds, converged, rebuilt = final

    assert partition_calls == [(0, 1), (1, 2), (2, 3)]
    assert partition is partitions[(2, 3)]
    np.testing.assert_array_equal(columns, [2, 3])
    np.testing.assert_array_equal(probe, np.full((6, 1), 2, dtype=np.float32))
    np.testing.assert_array_equal(mass, np.full(6, 3, dtype=np.float32))
    assert rounds == 2
    assert converged is False
    assert rebuilt is True
