import json

import numpy as np
from scipy import sparse

from graphcompress.benchmark_data import load_benchmark_graph, load_benchmark_splits


def _write_sparse(archive, prefix, matrix):
    matrix = sparse.csr_matrix(matrix)
    archive[f"{prefix}_data"] = matrix.data
    archive[f"{prefix}_indices"] = matrix.indices
    archive[f"{prefix}_indptr"] = matrix.indptr
    archive[f"{prefix}_shape"] = np.asarray(matrix.shape, dtype=np.int64)


def test_npz_adapter_matches_per_class_split_and_standardization(tmp_path):
    node_count = 120
    row = np.arange(node_count - 1)
    adjacency = sparse.csr_matrix((np.ones(2 * len(row)),
                                   (np.r_[row, row + 1], np.r_[row + 1, row])),
                                  shape=(node_count, node_count))
    adjacency.setdiag(4.)
    features = sparse.csr_matrix(np.column_stack((np.arange(node_count) % 3, np.ones(node_count))))
    arrays = {"labels": np.repeat([0, 1], 60)}
    _write_sparse(arrays, "adj", adjacency)
    _write_sparse(arrays, "attr", features)
    np.savez(tmp_path / "amazon_electronics_photo.npz", **arrays)

    graph = load_benchmark_graph("amazon-photo", gnnbench_root=tmp_path, seeds=[17],
                                 train_per_class=20, validation_per_class=30)
    splits = load_benchmark_splits("Photo", gnnbench_root=tmp_path, seeds=[17],
                                  train_per_class=20, validation_per_class=30)

    assert len(splits) == 1
    result = splits[0]
    assert result.node_ids.shape == (node_count,)
    assert result.data.task == "multiclass"
    assert np.all(result.data.adjacency.diagonal() == 0)
    assert np.all(result.data.features[:, 1] == 1.)
    class_ids = result.data.labels.argmax(axis=1)
    assert sparse.isspmatrix_csr(graph.features) and graph.features.dtype == np.float32
    np.testing.assert_array_equal(graph.labels, class_ids)
    np.testing.assert_array_equal(graph.splits[0].train_mask, result.data.train_mask[:, 0])
    np.testing.assert_array_equal(np.bincount(class_ids[result.data.train_mask.all(axis=1)]), [20, 20])
    np.testing.assert_array_equal(np.bincount(class_ids[result.data.val_mask.all(axis=1)]), [30, 30])
    np.testing.assert_array_equal(np.bincount(class_ids[result.data.test_mask.all(axis=1)]), [10, 10])
    assert np.all(result.data.labels.sum(axis=1) == 1.)


def test_wikics_adapter_retains_all_official_split_masks(tmp_path):
    node_count = 5
    split_masks = []
    stopping_masks = []
    val_masks = []
    for _ in range(20):
        split_masks.append([True, False, False, False, False])
        stopping_masks.append([False, False, False, True, False])
        val_masks.append([False, True, False, False, False])
    payload = {
        "features": np.eye(node_count, 3).tolist(),
        "labels": [0, 1, 0, 1, 0],
        "links": [[1], [0, 2], [1, 3], [2, 4], [3]],
        "train_masks": split_masks,
        "stopping_masks": stopping_masks,
        "val_masks": val_masks,
        "test_mask": [False, False, True, False, True],
    }
    path = tmp_path / "data.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    splits = load_benchmark_splits("WikiCS", wikics_file=path)

    assert len(splits) == 20
    assert splits[0].stopping_mask.sum() == 1
    np.testing.assert_array_equal(splits[0].data.train_mask.all(axis=1), split_masks[0])
    np.testing.assert_array_equal(splits[0].data.val_mask.all(axis=1), val_masks[0])
    np.testing.assert_array_equal(splits[0].data.test_mask.all(axis=1), payload["test_mask"])
    assert np.array_equal(splits[0].node_ids, np.arange(node_count))
