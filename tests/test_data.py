"""Regression tests for lossless deployment encodings and checked prediction lift."""
from io import BytesIO

import numpy as np
import pytest
from scipy import sparse

from graphcompress.data import Dataset, graph_archive, load_compressed, load_dataset
from graphcompress.structure import Partition


def _npz(arrays):
    buf = BytesIO()
    np.savez(buf, **arrays)
    buf.seek(0)
    return buf


def _pack(x):
    m, p = x.shape
    return graph_archive(sparse.eye(m, format="csr"), x, np.ones((m, 1)),
                         np.ones((m, 1), dtype=int), Partition(np.arange(m), np.arange(m)), np.arange(p))


@pytest.mark.parametrize("field", ["features", "labels", "adjacency", "weights"])
def test_complex_input_is_rejected_before_float_conversion(field):
    data = {"adjacency": sparse.csr_matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
            "features": np.ones((3, 2)), "labels": np.ones((3, 1)),
            "train_mask": np.array([1, 0, 0]), "val_mask": np.array([0, 1, 0]),
            "test_mask": np.array([0, 0, 1])}
    with pytest.raises(ValueError, match="real"):
        if field == "weights":
            data.pop("adjacency")
            load_dataset(_npz({**data, "edges": np.array([[0, 1]]), "weights": np.array([1 + 2j])}))
        else:
            data[field] = data[field] * (1 + 2j)
            Dataset(**data)


@pytest.mark.parametrize("shape,kind", [((2, 2), "features"), ((9, 64), "feature_bits"),
                                         ((16, 4096), "feature_data")])
def test_binary_encoder_minimizes_actual_archive_length(shape, kind):
    x = np.zeros(shape)
    x[0, -1] = 1
    blob = _pack(x)
    with np.load(BytesIO(blob)) as data:
        assert kind in data.files
        common = {field: data[field] for field in data.files if not field.startswith("feature")}
    xs = sparse.csr_matrix(x)
    options = [
        {"features": x},
        {"feature_bits": np.packbits(x.astype(bool), axis=1), "feature_shape": np.array(x.shape, np.int64)},
        {"feature_data": xs.data, "feature_indptr": xs.indptr.astype(np.int64),
         "feature_indices": xs.indices.astype(np.int64), "feature_shape": np.array(x.shape, np.int64)},
    ]
    assert len(blob) == min(len(_npz({**payload, **common}).getvalue()) for payload in options)
    for payload in options:
        # Older writers could choose any of the three encodings for the same matrix.
        adj, op, arrays = load_compressed(_npz({**common, **payload}))
        np.testing.assert_array_equal(arrays["features"], x)
        np.testing.assert_array_equal(adj.toarray(), op.toarray())


def _example():
    x = np.ones((8, 19))
    x[1, -1] = 0
    with np.load(BytesIO(_pack(x))) as data:
        return {key: data[key] for key in data.files}


@pytest.mark.parametrize("mode", ["truncated_bits", "declared_shape", "dense_shape", "negative_owner",
                                  "center_mismatch", "duplicate_columns", "csr_trailing", "csr_bounds",
                                  "invalid_counts", "missing_mass", "observed_nan"])
def test_inconsistent_artifacts_fail_before_retraining_or_lifting(mode):
    arrays = _example()
    if mode == "truncated_bits":
        arrays["feature_bits"] = arrays["feature_bits"][:, :-1]
    elif mode == "declared_shape":
        arrays["feature_shape"][0] += 1
    elif mode == "dense_shape":
        del arrays["feature_bits"], arrays["feature_shape"]
        arrays["features"] = np.ones((8, 18))
    elif mode == "negative_owner":
        arrays["owner"][0] = -1
    elif mode == "center_mismatch":
        arrays["centers"][0] = arrays["centers"][1]
    elif mode == "duplicate_columns":
        arrays["columns"][0] = arrays["columns"][1]
    elif mode == "csr_trailing":
        arrays["indptr"][-1] -= 1
    elif mode == "csr_bounds":
        arrays["indices"][0] = len(arrays["centers"])
    elif mode == "invalid_counts":
        arrays["counts"][0, 0] += 1  # This ball contains only one node.
    elif mode == "missing_mass":
        arrays["weights"][0] = 0
    elif mode == "observed_nan":
        arrays["targets"][0, 0] = np.nan
    with pytest.raises(ValueError):
        load_compressed(_npz(arrays))
