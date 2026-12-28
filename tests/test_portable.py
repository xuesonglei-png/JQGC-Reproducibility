from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from graphcompress.deploy import compile_artifacts
from graphcompress.exact_graph import load_exact_graph
from graphcompress.frozen_model import FrozenModel, transition_matrix
from graphcompress.portable import SourcePolicy, compile_snapshot, fit_policy
from graphcompress.serve import load_bundle


def _graph(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(31, 4)).astype(np.float32)
    pairs = np.arange(len(x) - 1)
    a = sparse.csr_matrix((np.ones(len(pairs)), (pairs, pairs + 1)), shape=(len(x), len(x)))
    return SimpleNamespace(adjacency=a + a.T, features=x)


def test_unlabeled_graph_compiles_with_source_policy_and_standalone_head(tmp_path):
    rng = np.random.default_rng(4)
    model = FrozenModel(*(rng.normal(size=s).astype(np.float32) for s in ((4, 12), (12,), (12, 5), (5,))))
    digest = model.save(tmp_path / "model.npz")
    policy, scores = fit_policy([_graph(4)], [_graph(5)], model, digest, tolerance=.1)
    assert len(policy.basis) == min(scores, key=lambda k: (scores[k], k))
    policy.save(tmp_path / "policy.npz")
    graph = _graph(97)  # This object has no labels or validation mask.
    op = transition_matrix(graph.adjacency)
    reference = model.logits(op, graph.features)
    for p in (SourcePolicy.load(tmp_path / "policy.npz"), replace(policy, basis=policy.basis[:1], tolerance=0.)):
        packages, desc = compile_artifacts(graph.adjacency, graph.features, model, p)
        full_graph, x, weights = load_exact_graph(BytesIO(packages["graph_auto"]))
        np.testing.assert_array_equal(x, graph.features)
        assert (full_graph != graph.adjacency).nnz == 0
        np.testing.assert_array_equal(reference, weights.logits(transition_matrix(full_graph), x))
        for name in ["projected", "safe_uint8_cache", "exact_cache", "snapshot"]:
            logits = load_bundle(BytesIO(packages[name])).predict_logits()
            np.testing.assert_array_equal(logits >= 0, reference >= 0)
            assert np.abs(logits - reference).max() <= p.tolerance
        assert desc["snapshot_selected"] in desc["certified_snapshot_encodings"]
        assert len(packages["snapshot"]) == min(len(packages[k]) for k in desc["certified_snapshot_encodings"])
        assert sha256(model.to_bytes()).hexdigest() == p.model_hash
    with pytest.raises(ValueError, match="different source model"):
        compile_artifacts(graph.adjacency, graph.features, model, replace(policy, model_hash="a"*64))


def test_zero_threshold_is_preserved_near_a_decision_boundary():
    model = FrozenModel(np.eye(3,dtype=np.float32),np.zeros(3,dtype=np.float32),
                        np.ones((3,1),dtype=np.float32),np.array([-.5],dtype=np.float32))
    x = np.array([[.2,.2,.0999],[.2,.2,.1001],[.2,.2,0]],dtype=np.float32)
    p = SourcePolicy(np.array([[1,0,0]],dtype=np.float32),np.zeros(3,dtype=np.float32),
                     1.,sha256(model.to_bytes()).hexdigest())
    a = sparse.csr_matrix((3,3))
    payload, detail = compile_snapshot(a, x, model, p)
    restored = load_bundle(BytesIO(payload)).predict_logits()
    assert detail["repair_rows"] > 0
    np.testing.assert_array_equal(restored >= 0, model.logits(transition_matrix(a),x) >= 0)
