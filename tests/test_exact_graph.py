from io import BytesIO
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

from graphcompress.exact_graph import encode_exact_graph, load_exact_graph
from graphcompress.frozen_model import FrozenModel, transition_matrix
from graphcompress.portable import SourcePolicy
from graphcompress.serve import load_bundle, main


def _example():
    # Leading, trailing and internal empty rows exercise row-local delta encoding.
    edges = sparse.coo_matrix(([1., 1.00000000000001, 4.5, .25],
                               ([1, 1, 3, 4], [3, 6, 5, 6])), shape=(9, 9)).tocsr()
    a = edges + edges.T
    x = np.arange(18, dtype=np.float64).reshape(9, 2)
    x[4, 1] += 1e-10
    w = np.eye(2, dtype=np.float32)
    m = FrozenModel(w, np.ones(2, dtype=np.float32), w[:, :1], np.zeros(1, dtype=np.float32))
    return a, x, m


@pytest.mark.parametrize("codec", ["csr", "delta", "auto"])
def test_weighted_graph_and_frozen_inference_roundtrip(codec):
    a, x, m = _example()
    data = encode_exact_graph(a, x, m, codec)
    aa, xx, mm = load_exact_graph(BytesIO(data))
    assert aa.dtype == a.dtype and xx.dtype == x.dtype
    np.testing.assert_array_equal(aa.indptr, a.indptr)
    np.testing.assert_array_equal(aa.indices, a.indices)
    np.testing.assert_array_equal(aa.data, a.data)
    np.testing.assert_array_equal(xx, x)
    ref = m.logits(transition_matrix(a), x)
    np.testing.assert_array_equal(mm.logits(transition_matrix(aa), xx), ref)
    np.testing.assert_array_equal(load_bundle(BytesIO(data)).predict_logits(), ref)


def test_auto_uses_smaller_complete_archive_and_serves_from_cli(tmp_path):
    a, x, m = _example()
    payload = encode_exact_graph(a, x, m)
    assert len(payload) == min(len(encode_exact_graph(a, x, m, c)) for c in ["csr", "delta"])
    path, output = tmp_path / "exact.npz", tmp_path / "scores.npy"
    path.write_bytes(payload)
    main([str(path), "--output", str(output)])
    np.testing.assert_array_equal(np.load(output), m.logits(transition_matrix(a), x))


@pytest.mark.parametrize("weights", [np.array([2**53 + 1, 2**53 + 3], dtype=np.int64),
                                     np.array([.25, 1.125], dtype=np.float32)])
def test_deploy_cli_preserves_input_weight_precision_and_dtype(tmp_path, weights):
    _, _, model = _example()
    model_path, policy_path = tmp_path / "model.npz", tmp_path / "policy.npz"
    model_hash = model.save(model_path)
    SourcePolicy(np.eye(2, dtype=np.float32), np.zeros(2, dtype=np.float32),
                 tolerance=.1, model_hash=model_hash).save(policy_path)
    graph_path, output_dir = tmp_path / "input.npz", tmp_path / "release"
    features = np.array([[2**53 + 1, 0], [1, 2], [0, -1]], dtype=np.int64)
    np.savez(graph_path, edges=np.array([[0, 1], [1, 2]]), features=features, weights=weights)
    subprocess.run([sys.executable, "-m", "graphcompress.deploy", "--graph", str(graph_path),
                    "--model", str(model_path), "--policy", str(policy_path), "--output", str(output_dir)],
                   check=True, capture_output=True)

    adjacency, restored, _ = load_exact_graph(output_dir / "graph.npz")
    assert adjacency.dtype == weights.dtype and restored.dtype == features.dtype
    assert adjacency.nnz == 4
    np.testing.assert_array_equal(adjacency.toarray(),
                                  [[0, weights[0], 0], [weights[0], 0, weights[1]], [0, weights[1], 0]])
    np.testing.assert_array_equal(restored, features)


def test_empty_graph_and_bulk_binary_features():
    _, _, m = _example()
    a = sparse.csr_matrix((300, 300), dtype=bool)
    x = np.zeros((300, 2), dtype=np.uint8)
    data = encode_exact_graph(a, x, m, "delta")
    aa, xx, _ = load_exact_graph(BytesIO(data))
    assert aa.dtype == a.dtype and aa.nnz == 0
    np.testing.assert_array_equal(xx, x)
    assert xx.dtype == x.dtype


def test_reject_invalid_graph_and_corrupted_columns():
    a, x, m = _example()
    with pytest.raises(ValueError, match="symmetric"):
        encode_exact_graph(sparse.triu(a), x, m)
    with np.load(BytesIO(encode_exact_graph(a, x, m, "delta")), allow_pickle=False) as original:
        fields = {k: original[k] for k in original.files}
    fields["upper_gaps"][0] = 0
    stream = BytesIO()
    np.savez(stream, **fields)
    stream.seek(0)
    with pytest.raises(ValueError, match="positive"):
        load_exact_graph(stream)
