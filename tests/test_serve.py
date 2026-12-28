from io import BytesIO
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

from graphcompress.serve import (QuantizedHidden, encode_cached, encode_compiled, encode_full,
                                 encode_projected, load_bundle)


def _sample(seed=11):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((5, 4)).astype(np.float32)
    w1 = rng.standard_normal((4, 6)).astype(np.float32)
    b1 = rng.standard_normal(6).astype(np.float32)
    w2 = rng.standard_normal((6, 2)).astype(np.float32)
    b2 = rng.standard_normal(2).astype(np.float32)
    op = sparse.csr_matrix([[.5, .5, 0, 0, 0], [0, .5, .5, 0, 0], [0, .25, .5, .25, 0],
                            [0, 0, 0, .25, .75], [0, 0, 0, 0, 1]], dtype=np.float32)
    return op, x, w1, b1, w2, b2


def test_full_and_exact_hidden_bundles_recompute_the_two_layers_and_retain_order():
    op, x, w1, b1, w2, b2 = _sample()
    h = np.maximum((op @ x) @ w1 + b1, 0.)
    ref = (op @ h) @ w2 + b2
    for encoded in [encode_full(op, x, w1, b1, w2, b2), encode_compiled(op, h, None, w2, b2)]:
        predictor = load_bundle(BytesIO(encoded))
        np.testing.assert_array_equal(predictor.predict_logits(), ref)
        np.testing.assert_array_equal(predictor.operator.indptr, op.indptr)
        np.testing.assert_array_equal(predictor.operator.indices, op.indices)
        np.testing.assert_array_equal(predictor.operator.data, op.data)
        new_head = np.eye(w2.shape[0], dtype=np.float32)
        np.testing.assert_array_equal(predictor.predict_logits(new_head, np.zeros(w2.shape[0])), op @ h)
        with pytest.raises(ValueError, match="together"):
            predictor.predict_logits(new_head)


def test_rectangular_quantized_transport_and_nonidentity_lift():
    q = QuantizedHidden(np.array([[255, 0, 8], [0, 23, 191]], dtype=np.uint8),
                        np.array([-.5, .25, 2.]), np.array([.005, 0., .25]))
    op = sparse.csr_matrix(np.array([[1., 0.], [0., 1.], [.5, .5], [.125, .875]], dtype=np.float32))
    owner = np.array([2, 1, 2, 0, 3, 0, 2])
    w2 = np.array([[.375], [2.], [-.5]], dtype=np.float32)
    b2 = np.array([1], dtype=np.float32)
    encoded = encode_compiled(op, q, owner, w2, b2)
    restored = load_bundle(BytesIO(encoded))
    with np.load(BytesIO(encoded)) as fields:
        assert "codes" in fields and fields["codes"].dtype == np.uint8
    np.testing.assert_array_equal(restored.predict_logits(), ((op @ q.decode()) @ w2 + b2)[owner])
    with pytest.raises(ValueError, match="owner"):
        encode_compiled(op, q, [0, 1, 2, -1], w2, b2)


@pytest.mark.parametrize("quantize", [False, True])
def test_projected_snapshot_folds_replaceable_heads_and_restores_exact_exception_rows(quantize):
    rng = np.random.default_rng(18)
    n, rank, channels = 65, 7, 12
    codes = rng.integers(0, 255, (n, rank), dtype=np.uint8)
    payload = QuantizedHidden(codes, np.arange(rank) * -.2, np.linspace(0, .01, rank))
    z = payload.decode()
    basis = rng.standard_normal((rank, channels)).astype(np.float32)
    mean = rng.standard_normal(channels).astype(np.float32)
    repaired = rng.standard_normal((3, channels)).astype(np.float32)
    ids = np.array([24, 4, 63])
    w = rng.standard_normal((channels, 4)).astype(np.float32)
    b = rng.standard_normal(4).astype(np.float32)
    artifact = encode_projected(payload if quantize else z, basis, mean, ids, repaired, w, b)
    runtime = load_bundle(BytesIO(artifact))
    reference = z @ basis + mean
    reference[ids] = repaired
    np.testing.assert_allclose(runtime.predict_logits(), reference @ w + b, rtol=3e-6, atol=4e-6)
    np.testing.assert_array_equal(runtime.predict_logits()[ids], repaired @ w + b)
    task2 = np.eye(channels, dtype=np.float32)
    np.testing.assert_allclose(runtime.predict_logits(task2, np.zeros(channels)), reference, rtol=1e-6, atol=1e-6)
    with np.load(BytesIO(artifact)) as fields:
        assert "row_size" not in fields and "col_delta" not in fields and "owner" not in fields
        assert ("codes" in fields) == quantize
    with pytest.raises(ValueError, match="repair"):
        encode_projected(z, basis, mean, np.array([4, 4, 63]), repaired, w, b)


def test_cached_snapshot_has_no_identity_operator_or_target_labels():
    _, x, w1, b1, _, _ = _sample()
    bundle = encode_cached(x, w1, b1)
    with np.load(BytesIO(bundle)) as f:
        assert {"row_size", "col_delta", "owner", "edge_weight", "labels", "logits"}.isdisjoint(f.files)
    model = load_bundle(BytesIO(bundle))
    assert model.operator is None
    np.testing.assert_array_equal(model.predict_logits(), x @ w1 + b1)


def test_cached_uint8_baseline_preserves_repair_rows_for_each_head():
    q = QuantizedHidden(np.array([[0, 4], [5, 0], [2, 8]], dtype=np.uint8),
                        np.array([0., 2.]), np.array([.1, .5]))
    h = np.array([[.1, -1.], [.83, .66]], dtype=np.float32)
    ids = np.array([2, 0])
    w, b = np.array([[.3], [-1.]], dtype=np.float32), np.array([.5], dtype=np.float32)
    model = load_bundle(BytesIO(encode_cached(q, w, b, repair_ids=ids, repair_hidden=h)))
    expected = q.decode()
    expected[ids] = h
    np.testing.assert_array_equal(model.predict_logits(), expected @ w + b)
    np.testing.assert_array_equal(model.predict_logits(np.eye(2), np.zeros(2)), expected)


def test_all_repaired_projection_matches_cached_logits():
    _, x, w1, b1, _, _ = _sample()
    z = np.ones((x.shape[0], 1), dtype=np.float32)
    encoded = encode_projected(z, np.ones((1, x.shape[1])), np.ones(x.shape[1]),
                               np.arange(x.shape[0]), x, w1, b1)
    np.testing.assert_array_equal(load_bundle(BytesIO(encoded)).predict_logits(), x @ w1 + b1)


def test_implicit_uniform_row_has_no_weight_array_and_disk_cli_can_run(tmp_path):
    op = sparse.csr_matrix(np.array([[.5, .5, 0], [0, 1, 0], [0, .5, .5]], dtype=np.float32))
    hidden = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    w2, b2 = np.eye(2, dtype=np.float32), np.array([-1, 0], dtype=np.float32)
    encoded = encode_compiled(op, hidden, None, w2, b2)
    with np.load(BytesIO(encoded)) as fields:
        assert "edge_weight" not in fields and "row_weight" not in fields
    archive, dest = tmp_path / "serving.npz", tmp_path / "logits.npy"
    archive.write_bytes(encoded)
    subprocess.run([sys.executable, "-m", "graphcompress.serve", str(archive), "--output", str(dest)],
                   cwd=Path(__file__).resolve().parents[1], check=True)
    np.testing.assert_array_equal(np.load(dest), op @ hidden + b2)


def test_packed_binary_and_sparse_values_are_lossless_including_tail_columns():
    rng = np.random.default_rng(7)
    n, p = 37, 133
    op = sparse.eye(n, format="csr", dtype=np.float32)
    w = np.eye(p, dtype=np.float32)
    for x in (rng.integers(0, 2, (n, p)).astype(np.float32), np.zeros((n, p), dtype=np.float32)):
        if not x.any():
            x[[1, 2, 3], [-1, 0, 98]] = [2.125, 3.25, .1]
        model = load_bundle(BytesIO(encode_compiled(op, x, None, w, np.zeros(p))))
        np.testing.assert_array_equal(model.predict_logits(), x)


@pytest.mark.parametrize("error", ["delta", "size", "mode", "owner", "weights"])
def test_inconsistent_bundles_fail_before_prediction(error):
    op, x, _, _, _, _ = _sample()
    encoded = encode_compiled(op, x, None, np.ones((x.shape[1], 1)), np.zeros(1))
    with np.load(BytesIO(encoded)) as f:
        fields = {k: f[k] for k in f.files}
    if error == "delta":
        fields["col_delta"][1] = 0
    elif error == "size":
        fields["row_size"][0] = 0
    elif error == "mode":
        fields["mode"] = np.array("other")
    elif error == "owner":
        fields["owner"] = np.array([-1] * op.shape[0])
    else:
        fields["edge_weight"] = np.zeros_like(fields["edge_weight"])
    bad = BytesIO()
    np.savez_compressed(bad, **fields)
    bad.seek(0)
    with pytest.raises(ValueError):
        load_bundle(bad)
