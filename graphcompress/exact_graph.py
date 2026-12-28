"""Lossless graph/model delivery. No labels or target-side parameter fitting."""

import numpy as np
from scipy import sparse

from .frozen_model import FrozenModel
from .serve import _matrix_fields, _npz, _restore_values, _uint


def _feature_fields(x):
    # Use existing feature codecs when float32 round-trips exactly; otherwise
    # preserve the source array directly, including unusual wider numeric values.
    with np.errstate(over="ignore", invalid="ignore"):
        f32 = np.asarray(x, dtype=np.float32)
        roundtrips = np.isfinite(f32).all() and np.array_equal(f32.astype(x.dtype), x)
    if roundtrips and not (x.dtype.kind == "f" and np.any((x == 0) & np.signbit(x))):
        return _matrix_fields(f32)
    return {"exact_input": x}


def encode_exact_graph(adjacency, features, model, codec="auto"):
    """Serialize original-order A, X, and frozen weights in a single inference NPZ.

    Both alternatives store the same upper triangle, narrow row counts, model
    and lossless feature encoding. Only the encoding of the columns changes.
    """
    if codec not in {"csr", "delta", "auto"}:
        raise ValueError("codec must be csr, delta or auto")
    if not isinstance(model, FrozenModel):
        raise ValueError("model must be a FrozenModel")
    a = sparse.csr_matrix(adjacency, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    n = a.shape[0]
    x = np.asarray(features)
    if (n == 0 or a.shape != (n, n) or a.dtype.kind not in "bfiu"
            or not np.isfinite(a.data).all() or not (a.data > 0).all()
            or a.diagonal().any() or (a != a.T).nnz):
        raise ValueError("exact graph requires a finite symmetric positive loop-free adjacency")
    if (x.ndim != 2 or x.shape != (n, model.weight1.shape[0])
            or x.dtype.kind not in "bfiu" or not np.isfinite(x).all()):
        raise ValueError("features must be a finite matrix aligned to the graph and model")
    upper = sparse.triu(a, k=1, format="csr")
    upper.sort_indices()
    counts = np.diff(upper.indptr)
    fields = {"version": np.uint8(1), "mode": np.array("exact_graph"),
              "feature_dtype": np.array(x.dtype.str), "adjacency_dtype": np.array(a.dtype.str),
              "upper_sizes": _uint(counts), **_feature_fields(x),
              "weight1": model.weight1, "bias1": model.bias1,
              "weight2": model.weight2, "bias2": model.bias2}
    if not np.all(upper.data == 1):
        fields["upper_weight"] = upper.data
    variants = []
    if codec in {"csr", "auto"}:
        variants.append(_npz({**fields, "codec": np.array("csr"), "upper_columns": _uint(upper.indices)}))
    if codec in {"delta", "auto"}:
        # First gap is relative to the row id. Other gaps are relative to the
        # previous neighbor in that row. Empty rows have no initial gap.
        gaps = np.diff(upper.indices.astype(np.int64), prepend=0)
        active = np.flatnonzero(counts)
        starts = upper.indptr[active]
        gaps[starts] = upper.indices[starts] - active
        variants.append(_npz({**fields, "codec": np.array("delta"), "upper_gaps": _uint(gaps)}))
    return min(variants, key=len)


def _decode_exact_fields(fields):
    if (fields["mode"].shape != () or fields["mode"].item() != "exact_graph"
            or fields["version"].shape != () or fields["version"].item() != 1):
        raise ValueError("invalid exact graph schema")
    xt, at = (np.dtype(fields[key].item()) for key in ("feature_dtype", "adjacency_dtype"))
    if xt.kind not in "bfiu" or at.kind not in "bfiu":
        raise ValueError("unsupported graph or feature dtype")
    model = FrozenModel(fields["weight1"], fields["bias1"], fields["weight2"], fields["bias2"])
    if "exact_input" in fields:
        x = fields["exact_input"]
        if x.dtype != xt or {"values", "bits", "nz", "codes"} & fields.keys():
            raise ValueError("invalid exact input representation")
    else:
        if "codes" in fields:
            raise ValueError("quantized values cannot represent an exact graph")
        x = _restore_values(fields).astype(xt, copy=False)
    if x.ndim != 2 or not len(x) or x.shape[1] != model.weight1.shape[0] or not np.isfinite(x).all():
        raise ValueError("feature shape disagrees with frozen model")
    n = len(x)
    size = fields["upper_sizes"]
    if (size.dtype.kind not in "ui" or size.shape != (n,) or (size < 0).any()
            or (size > n - 1 - np.arange(n)).any()):
        raise ValueError("invalid upper-triangle row sizes")
    counts = size.astype(np.int64)
    ptr = np.r_[0, np.cumsum(counts)]
    codec = fields["codec"].item()
    if codec not in {"csr", "delta"}:
        raise ValueError("unknown exact graph codec")
    keys = {"upper_columns", "upper_gaps"} & fields.keys()
    key = "upper_columns" if codec == "csr" else "upper_gaps"
    if keys != {key}:
        raise ValueError("conflicting upper-triangle column representation")
    stored = fields[key]
    if (stored.dtype.kind not in "ui" or stored.shape != (int(ptr[-1]),)
            or (stored < 0).any() or (stored >= n).any()):
        raise ValueError("invalid encoded upper-triangle columns")
    rows = np.repeat(np.arange(n), counts)
    cols = stored.astype(np.int64)
    if codec == "delta":
        if (cols == 0).any():
            raise ValueError("column gaps must be positive")
        active = np.flatnonzero(counts)
        starts = ptr[active]
        prefix = np.cumsum(cols)
        cols = prefix - np.repeat(prefix[starts] - cols[starts], counts[active]) + rows
    if (cols <= rows).any() or (cols >= n).any():
        raise ValueError("upper-triangle columns out of bounds")
    weights = fields.get("upper_weight")
    if weights is None:
        weights = np.ones(len(cols), dtype=at)
    if (weights.dtype != at or weights.shape != cols.shape or not np.isfinite(weights).all()
            or not (weights > 0).all()):
        raise ValueError("invalid upper-triangle weights")
    upper = sparse.csr_matrix((weights, cols, ptr), shape=(n, n))
    if not upper.has_canonical_format:
        raise ValueError("upper-triangle rows must have sorted distinct columns")
    a = (upper + upper.T).tocsr()
    a.sort_indices()
    return a, x, model


def load_exact_graph(path):
    """Restore the original graph, original features and independently reusable model."""
    with np.load(path, allow_pickle=False) as archive:
        fields = {key: archive[key] for key in archive.files}
    try:
        return _decode_exact_fields(fields)
    except KeyError as error:
        raise ValueError(f"missing exact graph field: {error.args[0]}") from error
