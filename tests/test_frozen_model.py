from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from graphcompress.frozen_model import FrozenModel, fit_source_model, transition_matrix


def _graph(x):
    x = np.asarray(x, dtype=np.float32)
    a = sparse.diags([np.ones(len(x)-1)] * 2, offsets=[1, -1], format="csr")
    return SimpleNamespace(adjacency=a, features=x, labels=(x > 0).astype(np.float32))


def test_frozen_portable_weights_predict_new_graph_without_training(tmp_path):
    g1 = _graph([[1, 0], [1, -1], [2, 1]])
    g2 = _graph([[-1, 0], [0, 1], [-1, 2], [1, 2], [2, 0]])
    m = fit_source_model([g1, g2], seed=3, hidden=5, epochs=2)
    path = tmp_path / "model.npz"
    digest = m.save(path)
    assert digest == sha256(path.read_bytes()).hexdigest()
    reload = FrozenModel.load(path, expected_sha256=digest)
    target = _graph([[0, 1], [0, 1], [1, -1], [1, 0]])
    del target.labels
    op = transition_matrix(target.adjacency)
    expected = (op.toarray() @ np.maximum((op.toarray() @ target.features) @ m.weight1 + m.bias1, 0)) @ m.weight2 + m.bias2
    output = reload.logits(op, target.features)
    assert output.dtype == np.float32
    np.testing.assert_allclose(output, expected, rtol=1e-5, atol=2e-7)
    np.testing.assert_array_equal(output, m.logits(op, target.features))
    assert not reload.weight1.flags.writeable
    with pytest.raises(ValueError, match="checksum"):
        FrozenModel.load(path, expected_sha256="0"*64)


def test_training_shared_graph_schema_and_seed():
    g1 = _graph([[1, 0], [1, 2], [-1, 1]])
    g2 = _graph([[-1, 0], [0, 1], [1, 2]])
    a = fit_source_model([g1, g2], epochs=2, seed=1, hidden=4)
    b = fit_source_model([g1, g2], epochs=2, seed=1, hidden=4)
    np.testing.assert_array_equal(a.logits(transition_matrix(g1.adjacency), g1.features),
                                  b.logits(transition_matrix(g1.adjacency), g1.features))
    g2.labels = g2.labels[:, :1]
    with pytest.raises(ValueError, match="channels"):
        fit_source_model([g1, g2], epochs=1, hidden=2)


def test_frozen_shape_dtype_and_operator_contracts(tmp_path):
    eye = np.eye(2, dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    with pytest.raises(ValueError, match="dtype"):
        FrozenModel(eye, bias.astype(np.float64), eye, bias)
    with pytest.raises(ValueError, match="dimensions"):
        FrozenModel(eye, bias[:1], eye, bias)
    model = FrozenModel(eye, bias, eye, bias)
    with pytest.raises(ValueError, match="row stochastic"):
        model.logits(sparse.csr_matrix(2 * eye), eye)
    path = tmp_path / "partial.npz"
    np.savez(path, weight1=eye, weight2=eye)
    with pytest.raises(ValueError, match="format"):
        FrozenModel.load(path)
