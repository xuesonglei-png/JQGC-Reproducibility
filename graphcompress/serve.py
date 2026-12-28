"""Portable fixed-graph inference bundles. Prediction requires only NumPy and SciPy.

A full bundle evaluates both GNN layers. A compiled bundle evaluates the
transport operator on stored first-layer activations and then applies a head.
The transport may be rectangular: each output row can have its own neighborhood
over shared hidden representatives. Cached and projected bundles serve a fixed
post-propagation embedding. All formats support replacing the output head.
"""

import argparse
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse


def _float(value, ndim, name):
    x = np.asarray(value)
    if x.ndim != ndim or not x.size or x.dtype.kind not in "bfiu":
        raise ValueError(f"{name} must be a nonempty real {ndim}-D array")
    result = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite float32 values")
    return result


def _uint(values):
    """Exact narrow unsigned representation of already validated indices."""
    x = np.asarray(values)
    return x.astype(np.min_scalar_type(int(x.max(initial=0))))


@dataclass(frozen=True)
class QuantizedHidden:
    codes: np.ndarray
    minimum: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        codes = np.asarray(self.codes)
        if codes.dtype != np.uint8 or codes.ndim != 2 or not codes.size:
            raise ValueError("hidden codes must be a nonempty uint8 matrix")
        minimum = _float(self.minimum, 1, "minimum")
        scale = _float(self.scale, 1, "scale")
        if minimum.shape != (codes.shape[1],) or minimum.shape != scale.shape or (scale < 0).any():
            raise ValueError("hidden quantizer needs one offset and nonnegative scale per column")
        object.__setattr__(self, "codes", np.ascontiguousarray(codes))
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "scale", scale)

    def decode(self):
        return self.codes.astype(np.float32) * self.scale + self.minimum


def _head(weight, bias, channels):
    w, b = _float(weight, 2, "weight2"), _float(bias, 1, "bias2")
    if w.shape != (channels, b.size):
        raise ValueError("output head dimensions do not match activations or bias")
    return w, b


def _owner(values, outputs):
    if values is None:
        return None
    x = np.asarray(values)
    if (x.ndim != 1 or x.dtype.kind not in "iu" or not x.size or x.min() < 0
            or x.max() >= outputs or np.unique(x).size != outputs):
        raise ValueError("owner must map original nodes onto valid output rows")
    if x.size == outputs and np.array_equal(x, np.arange(outputs)):
        return None
    return x


def _npz(fields):
    stream = BytesIO()
    np.savez_compressed(stream, **fields)
    return stream.getvalue()


def _matrix_fields(x):
    """Choose among lossless representations by their actual DEFLATE bytes."""
    shape = np.asarray(x.shape, dtype=np.int64)
    dense = {"values": x}
    variants = [dense]
    if np.logical_or(x == 0., x == 1.).all():
        variants.append({"bits": np.packbits(x.astype(bool), axis=1), "value_shape": shape})
    # Only consider sparse form for matrices with sufficiently many structural zeros.
    if np.count_nonzero(x) < .5 * x.size:
        rows, cols = np.nonzero(x)
        variants.append({"nz": x[rows, cols], "nz_col": _uint(cols),
                         "nz_count": _uint(np.bincount(rows, minlength=x.shape[0])), "value_shape": shape})
    return min(variants, key=lambda fields: len(_npz(fields)))


def _operator_fields(operator, inputs):
    if np.iscomplexobj(operator):
        raise ValueError("transport must be real")
    op = sparse.csr_matrix(operator, dtype=np.float32, copy=True)
    op.sum_duplicates()
    op.sort_indices()
    op.eliminate_zeros()
    if (op.shape[0] < 1 or op.shape[1] != inputs or not np.isfinite(op.data).all()
            or (op.data < 0).any() or not np.allclose(np.asarray(op.sum(axis=1)), 1., rtol=1e-5, atol=1e-6)):
        raise ValueError("transport must be finite and row stochastic with one column per input row")
    counts = np.diff(op.indptr)
    # Subtract the previous column within each row; restart the sequence at row boundaries.
    gaps = np.diff(op.indices, prepend=0)
    gaps[op.indptr[:-1]] = op.indices[op.indptr[:-1]]
    fields = {"row_size": _uint(counts), "col_delta": _uint(gaps)}
    row_values = op.data[op.indptr[:-1]]
    if np.array_equal(op.data, np.repeat(row_values, counts)):
        implicit = np.reciprocal(counts.astype(np.float32))
        if not np.array_equal(implicit, row_values):
            fields["row_weight"] = row_values
    else:
        fields["edge_weight"] = op.data
    return fields, op.shape[0]


def _values_payload(values):
    if isinstance(values, QuantizedHidden):
        return {"codes": values.codes, "minimum": values.minimum, "scale": values.scale}, values.codes.shape
    x = _float(values, 2, "values")
    return _matrix_fields(x), x.shape


def _encode(mode, operator, values, owner, weight2, bias2, weight1=None, bias1=None):
    if mode == "full" and isinstance(values, QuantizedHidden):
        raise ValueError("raw input features may not be quantized hidden codes")
    value_fields, (n, p) = _values_payload(values)
    fields, out_rows = _operator_fields(operator, n)
    fields.update(value_fields)
    if mode == "full":
        w1, b1 = _float(weight1, 2, "weight1"), _float(bias1, 1, "bias1")
        if w1.shape != (p, b1.size) or out_rows != n:
            raise ValueError("full graph requires a square operator and a compatible first layer")
        fields.update(weight1=w1, bias1=b1)
        p = b1.size
    ownership = _owner(owner, out_rows)
    if ownership is not None:
        fields["owner"] = _uint(ownership)
    w, b = _head(weight2, bias2, p)
    fields.update(version=np.int16(1), mode=np.array(mode), weight2=w, bias2=b)
    return _npz(fields)


def encode_full(operator, features, weight1, bias1, weight2, bias2):
    """Encode the input graph and complete frozen two-layer float32 model."""
    return _encode("full", operator, features, None, weight2, bias2, weight1, bias1)


def encode_compiled(operator, hidden, owner, weight2, bias2):
    """Encode task-specific hidden representatives, transport, optional lift and frozen head."""
    return _encode("compiled", operator, hidden, owner, weight2, bias2)


def encode_cached(hidden, weight2, bias2, *, repair_ids=None, repair_hidden=None):
    """Store the exact or quantized post-propagation embedding and replaceable head."""
    fields, (n, channels) = _values_payload(hidden)
    w, b = _head(weight2, bias2, channels)
    fields.update(version=np.int16(1), mode=np.array("cached"), weight2=w, bias2=b)
    ids, h = _repairs(n, channels, repair_ids, repair_hidden)
    if ids is not None:
        fields.update(repair_ids=_uint(ids), repair_hidden=h)
    return _npz(fields)


def _repairs(n, channels, repair_ids, repair_hidden):
    if (repair_ids is None) != (repair_hidden is None):
        raise ValueError("supply repair row ids and reference embeddings together")
    if repair_ids is None:
        return None, None
    ids = _integers(np.asarray(repair_ids), "repair ids")
    h = np.asarray(repair_hidden)
    if (ids.size != np.unique(ids).size or (ids >= n).any() or h.shape != (ids.size, channels)):
        raise ValueError("invalid repair rows or reference embeddings")
    if not ids.size:
        return None, None
    return ids, _float(h, 2, "repair embeddings")


def _projection(shape, basis, mean, repair_ids, repair_hidden):
    n, rank = shape
    basis, mean = _float(basis, 2, "basis"), _float(mean, 1, "mean")
    if basis.shape != (rank, mean.size):
        raise ValueError("projection basis must map latent channels to embedding coordinates")
    ids, h = _repairs(n, mean.size, repair_ids, repair_hidden)
    return basis, mean, ids, h


def encode_projected(codes, basis, mean, repair_ids, repair_hidden, weight2, bias2):
    """Store scores in a shared subspace and optional exact exception rows."""
    fields, shape = _values_payload(codes)
    basis, mean, ids, h = _projection(shape, basis, mean, repair_ids, repair_hidden)
    w, b = _head(weight2, bias2, mean.size)
    fields.update(version=np.int16(1), mode=np.array("projected"), basis=basis, mean=mean,
                  weight2=w, bias2=b)
    if ids is not None:
        fields.update(repair_ids=_uint(ids), repair_hidden=h)
    return _npz(fields)


def _integers(x, name):
    if x.ndim != 1 or x.dtype.kind not in "iu" or (x < 0).any() or x.max(initial=0) > np.iinfo(np.int64).max:
        raise ValueError(f"invalid stored {name}")
    return x.astype(np.int64)


def _restore_values(f):
    forms = {"values", "bits", "codes", "nz"} & f.keys()
    if len(forms) != 1:
        raise ValueError("bundle must declare a single matrix representation")
    if "values" in forms:
        return _float(f["values"], 2, "values")
    if "codes" in forms:
        return _float(QuantizedHidden(f["codes"], f["minimum"], f["scale"]).decode(), 2, "hidden")
    shape = _integers(f["value_shape"], "value shape")
    if shape.shape != (2,) or (shape == 0).any():
        raise ValueError("invalid encoded input shape")
    rows, cols = map(int, shape)
    if "bits" in forms:
        bits = f["bits"]
        if bits.dtype != np.uint8 or bits.shape != (rows, (cols + 7) // 8):
            raise ValueError("invalid packed matrix dimensions")
        return np.unpackbits(bits, axis=1, count=cols).astype(np.float32)
    counts = _integers(f["nz_count"], "nonzero counts")
    indices = _integers(f["nz_col"], "nonzero columns")
    nz = f["nz"]
    if (counts.size != rows or (counts > cols).any() or counts.sum() != indices.size
            or (indices >= cols).any() or nz.shape != indices.shape or nz.dtype != np.float32
            or not np.isfinite(nz).all()):
        raise ValueError("invalid sparse input matrix")
    ptr = np.r_[0, np.cumsum(counts)]
    x = sparse.csr_matrix((nz, indices, ptr), shape=(rows, cols))
    if not x.has_canonical_format:
        raise ValueError("stored input has duplicate or unsorted columns")
    return x.toarray()


def _restore_operator(f, n):
    counts = _integers(f["row_size"], "row sizes")
    gaps = _integers(f["col_delta"], "column deltas")
    if not counts.size or (counts < 1).any() or (counts > n).any() or counts.sum() != gaps.size:
        raise ValueError("invalid operator row boundaries")
    ptr = np.r_[0, np.cumsum(counts)]
    first = ptr[:-1]
    prefix = np.cumsum(gaps)
    indices = prefix - np.repeat(prefix[first] - gaps[first], counts)
    if (indices < 0).any() or (indices >= n).any():
        raise ValueError("operator column out of bounds")
    if "edge_weight" in f and "row_weight" in f:
        raise ValueError("ambiguous operator weight encoding")
    if "edge_weight" in f:
        weights = _float(f["edge_weight"], 1, "edge weights")
    else:
        row_weights = (_float(f["row_weight"], 1, "row weights")
                       if "row_weight" in f else np.reciprocal(counts.astype(np.float32)))
        if row_weights.shape != counts.shape:
            raise ValueError("invalid uniform row weights")
        weights = np.repeat(row_weights, counts)
    if weights.size != indices.size or (weights < 0).any():
        raise ValueError("invalid operator weights")
    op = sparse.csr_matrix((weights, indices, ptr), shape=(counts.size, n))
    if not op.has_canonical_format or not np.allclose(np.asarray(op.sum(axis=1)), 1., rtol=1e-5, atol=1e-6):
        raise ValueError("stored operator must be row stochastic and have ordered, distinct columns")
    return op


@dataclass
class Predictor:
    mode: str
    operator: sparse.csr_matrix | None
    values: np.ndarray
    owner: np.ndarray | None
    weight2: np.ndarray
    bias2: np.ndarray
    weight1: np.ndarray | None = None
    bias1: np.ndarray | None = None
    basis: np.ndarray | None = None
    mean: np.ndarray | None = None
    repair_ids: np.ndarray | None = None
    repair_hidden: np.ndarray | None = None

    def predict_logits(self, weight2=None, bias2=None):
        """Compute original-node logits; optionally apply a supplied compatible output head."""
        if (weight2 is None) != (bias2 is None):
            raise ValueError("supply output weights and bias together")
        w, b = ((self.weight2, self.bias2) if weight2 is None
                else _head(weight2, bias2, self.weight2.shape[0]))
        h = self.values
        if self.mode == "cached":
            logits = h @ w + b
            if self.repair_ids is not None:
                logits[self.repair_ids] = self.repair_hidden @ w + b
            return logits
        if self.mode == "projected":
            logits = h @ (self.basis @ w) + (self.mean @ w + b)
            if self.repair_ids is not None:
                logits[self.repair_ids] = self.repair_hidden @ w + b
            return logits
        if self.mode == "full":
            h = np.maximum((self.operator @ h) @ self.weight1 + self.bias1, 0.)
        logits = (self.operator @ h) @ w + b
        return logits if self.owner is None else logits[self.owner]


def load_bundle(path):
    """Read an inference NPZ from a path or file-like object, without pickle."""
    with np.load(path, allow_pickle=False) as archive:
        f = {k: archive[k] for k in archive.files}
    try:
        if f["version"].shape != () or f["version"].item() != 1 or f["mode"].shape != ():
            raise ValueError("unsupported bundle version or mode")
        mode = f["mode"].item()
        if mode == "exact_graph":
            from .exact_graph import _decode_exact_fields
            from .frozen_model import transition_matrix
            a, x, model = _decode_exact_fields(f)
            op = transition_matrix(a, model.weight1.dtype)
            return Predictor("full", op, np.asarray(x, dtype=model.weight1.dtype), None,
                             model.weight2, model.bias2, model.weight1, model.bias1)
        if mode not in ("full", "compiled", "cached", "projected"):
            raise ValueError("unsupported bundle mode")
        values = _restore_values(f)
        w1 = b1 = None
        basis = mean = ids = repairs = op = owner = None
        p = values.shape[1]
        if mode in ("full", "compiled"):
            op = _restore_operator(f, len(values))
            owner = _owner(f.get("owner"), op.shape[0])
        if mode == "projected":
            basis, mean, ids, repairs = _projection(values.shape, f["basis"], f["mean"],
                                                     f.get("repair_ids"), f.get("repair_hidden"))
            p = mean.size
        elif mode == "cached":
            ids, repairs = _repairs(len(values), p, f.get("repair_ids"), f.get("repair_hidden"))
        if mode == "full":
            w1, b1 = _float(f["weight1"], 2, "weight1"), _float(f["bias1"], 1, "bias1")
            if op.shape[0] != op.shape[1] or w1.shape != (p, b1.size) or owner is not None or "codes" in f:
                raise ValueError("invalid full model dimensions or input representation")
            p = b1.size
        w2, b2 = _head(f["weight2"], f["bias2"], p)
    except KeyError as error:
        raise ValueError(f"missing inference bundle field: {error.args[0]}") from error
    return Predictor(mode, op, values, owner, w2, b2, w1, b1, basis, mean, ids, repairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="destination NPY for original-node logits")
    args = parser.parse_args(argv)
    if args.bundle.resolve() == args.output.resolve():
        parser.error("output would overwrite the inference bundle")
    logits = load_bundle(args.bundle).predict_logits()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, logits, allow_pickle=False)
        os.replace(temporary, args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
