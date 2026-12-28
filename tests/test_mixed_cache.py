from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pytest
from scipy import sparse

from graphcompress.exact_graph import encode_exact_graph
from graphcompress.frozen_model import FrozenModel
from graphcompress.mixed_cache import compile_certified, load_snapshot, publish, read_fields, repack_mixed
from graphcompress.portable import SourcePolicy
from graphcompress.serve import _npz, encode_cached


def test_half_repair_sign_flips_and_overflow_keep_exact_rows():
    w = np.array([[1], [-1]], dtype=np.float32)
    b = np.zeros(1, dtype=np.float32)
    exact = np.array([[1., 1.0002], [1., .9373], [70000., 69999.]], dtype=np.float32)
    reference = exact @ w + b
    v1 = encode_cached(np.zeros_like(exact), w, b, repair_ids=np.arange(3), repair_hidden=exact)
    v2, stats = repack_mixed(v1, reference, tolerance=.01)
    assert stats["fp16_repair_rows"] == 1 and stats["fp32_repair_rows"] == 2
    assert stats["decision_changes"] == 0 and stats["max_absolute_logit_error"] < .01
    fields = read_fields(BytesIO(v2))
    np.testing.assert_array_equal(fields["repair_f32_pos"], [0, 2])
    predictor = load_snapshot(BytesIO(v2))
    np.testing.assert_array_equal(predictor.repair_hidden[[0, 2]], exact[[0, 2]])
    assert predictor.repair_hidden[1, 1] != exact[1, 1]
    np.testing.assert_array_equal(load_snapshot(BytesIO(v1)).predict_logits(), reference)
    fields["repair_f32_pos"][:] = 0
    with pytest.raises(ValueError, match="mixed repair rows"):
        load_snapshot(BytesIO(_npz(fields)))


def test_label_free_release_selects_smallest_certified_candidate_and_preserves_ids(tmp_path):
    rng = np.random.default_rng(16)
    model = FrozenModel(*(rng.normal(size=s).astype(np.float32) for s in ((3, 5), (5,), (5, 2), (2,))))
    bound = sha256(model.to_bytes()).hexdigest()
    policy = SourcePolicy(np.eye(5, dtype=np.float32)[:2], np.zeros(5, dtype=np.float32), .1, bound)
    x = np.zeros((6, 3), dtype=np.float32)
    a = sparse.csr_matrix((len(x), len(x)))
    blob, desc = compile_certified(a, x, model, policy)
    assert set(desc["candidates"]) == {"exact_cache", "full_uint8", "projected", "mixed_full_uint8", "mixed_projected"}
    assert len(blob) == min(row["npz_bytes"] for row in desc["candidates"].values() if row["certified"])
    assert desc["checked_logits_per_candidate"] == len(x) * len(model.bias2)
    assert desc["selected"] == "exact_cache"
    with pytest.raises(ValueError, match="do not match"):
        compile_certified(a, x, model, replace(policy, model_hash="0"*64))
    graph = tmp_path / "graph.npz"
    weights = tmp_path / "policy.npz"
    ids = tmp_path / "ids.npy"
    output = tmp_path / "delivery"
    graph.write_bytes(encode_exact_graph(a, x, model))
    policy.save(weights)
    np.save(ids, np.arange(len(x))[::-1], allow_pickle=False)
    manifest = publish(graph, weights, output, ids)
    assert manifest == json.loads((output / "manifest.json").read_text("utf-8"))
    assert (output / "snapshot.npz").read_bytes() == blob
    assert (output / "node_ids.npy").read_bytes() == ids.read_bytes()
    np.testing.assert_array_equal(load_snapshot(output / "snapshot.npz").predict_logits(),
                                  load_snapshot(BytesIO(blob)).predict_logits())
    with pytest.raises(FileExistsError, match="fresh output"):
        publish(graph, weights, output, ids)
    np.save(ids, np.zeros(len(x), dtype=np.int64), allow_pickle=False)
    with pytest.raises(ValueError, match="distinct integer"):
        publish(graph, weights, tmp_path / "bad", ids)
    assert not (tmp_path / "bad").exists()
