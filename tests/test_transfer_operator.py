from hashlib import sha256
import json
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

from graphcompress.exact_graph import load_exact_graph
from graphcompress.frozen_model import FrozenModel, transition_matrix
from graphcompress.portable import SourcePolicy
from graphcompress.serve import load_bundle
from graphcompress.transfer_operator import reweight_adjacency


def test_formula_for_original_balanced_and_contrast():
    weights = np.array([[0, 2, 3, 4, 0], [2, 0, 1, 0, 0], [3, 1, 0, 0, 0],
                        [4, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.int64)
    x = np.array([[1, 0], [-1, 0], [0, 0], [1, 0], [0, 1]])
    a = sparse.csr_matrix(weights)
    original = reweight_adjacency(a, x, "original")
    assert original.dtype == a.dtype
    np.testing.assert_array_equal(original.toarray(), weights)
    expected = np.zeros(weights.shape)
    first, second = np.nonzero(weights)
    degree = weights.sum(axis=1)
    expected[first, second] = weights[first, second] / np.sqrt(degree[first] * degree[second])
    balanced = reweight_adjacency(a, x, "balanced")
    np.testing.assert_allclose(balanced.toarray(), expected)
    expected[0, 1] *= np.exp(-1)
    expected[1, 0] *= np.exp(-1)
    expected[0, 3] *= np.exp(1)
    expected[3, 0] *= np.exp(1)
    contrast = reweight_adjacency(a, x, "contrast")
    np.testing.assert_allclose(contrast.toarray(), expected)
    assert contrast.has_canonical_format and (contrast != contrast.T).nnz == 0
    assert not contrast.diagonal().any() and contrast.nnz == a.nnz
    assert not np.allclose(transition_matrix(contrast).diagonal(), transition_matrix(a).diagonal())


def test_norm_and_degree_scaling_with_extreme_inputs():
    limit = np.finfo(np.float64).max
    a = sparse.csr_matrix([[0., limit, limit], [limit, 0., 0.], [limit, 0., 0.]])
    x = np.array([[limit, limit], [limit, limit], [0., 0.]])
    result = reweight_adjacency(a, x, "contrast")
    np.testing.assert_allclose(result.data, np.array([np.e, 1., np.e, 1.]) / np.sqrt(2))
    empty = reweight_adjacency(sparse.csr_matrix((3, 3)), x, "contrast")
    assert empty.nnz == 0 and empty.shape == (3, 3)


@pytest.mark.parametrize("a,x,mode", [
    ([[1, 0], [0, 0]], [[0], [0]], "balanced"),
    ([[0, 1], [2, 0]], [[0], [0]], "contrast"),
    ([[0, -1], [-1, 0]], [[0], [0]], "original"),
    ([[0, 0], [0, 0]], [[np.inf], [0]], "contrast"),
    ([[0]], [[0]], "unrecognized"),
])
def test_reject_invalid_inputs(a, x, mode):
    with pytest.raises(ValueError):
        reweight_adjacency(sparse.csr_matrix(a), x, mode)


def test_source_bound_cli_publishes_effective_graph_and_certified_snapshot(tmp_path):
    w = np.eye(2, dtype=np.float32)
    zeros = np.zeros(2, dtype=np.float32)
    model = FrozenModel(w, zeros, w, zeros)
    model_path, policy_path = tmp_path / "model.npz", tmp_path / "policy.npz"
    digest = model.save(model_path)
    SourcePolicy(w, zeros, .1, digest).save(policy_path)
    recipe = {"selected_mode": "contrast", "model_sha256": digest,
              "policy_sha256": sha256(policy_path.read_bytes()).hexdigest()}
    source = tmp_path / "recipe.json"
    source.write_text(json.dumps(recipe), encoding="utf-8")
    x = np.array([[1, 0], [-1, 0], [.2, .5]], dtype=np.float64)
    graph_path, output = tmp_path / "unlabeled.npz", tmp_path / "release"
    np.savez(graph_path, features=x, edges=np.array([[0, 1], [1, 2]]), weights=np.array([2, 3]))
    command = [sys.executable, "-m", "graphcompress.transfer_operator", "--graph", str(graph_path),
               "--model", str(model_path), "--policy", str(policy_path), "--source", str(source), "--output"]
    subprocess.run([*command, str(output)], check=True, capture_output=True)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    adjacency, restored_x, _ = load_exact_graph(output / "graph.npz")
    expected = reweight_adjacency(sparse.csr_matrix([[0, 2, 0], [2, 0, 3], [0, 3, 0]]), x, "contrast")
    np.testing.assert_array_equal(adjacency.data, expected.data)
    np.testing.assert_array_equal(restored_x, x)
    assert manifest["selected_mode"] == "contrast" and "effective" in manifest["graph_contents"]
    ref = model.logits(transition_matrix(expected), x)
    delivered = load_bundle(output / "snapshot.npz").predict_logits()
    np.testing.assert_array_equal(delivered >= 0, ref >= 0)
    assert np.max(np.abs(delivered - ref)) <= .1
    recipe["policy_sha256"] = "0" * 64
    source.write_text(json.dumps(recipe), encoding="utf-8")
    rejected = tmp_path / "rejected"
    result = subprocess.run([*command, str(rejected)], capture_output=True, text=True)
    assert result.returncode and "policy checksum" in result.stderr and not rejected.exists()
