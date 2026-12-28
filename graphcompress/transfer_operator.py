"""Compile a frozen model on source-selected, positively reweighted neighbor edges.

The inference model subsequently adds a *unit* self-loop to each node. Rescaling
off-diagonal edges changes their contribution relative to this unit self-loop.
The contrast variant also weights neighbor messages by feature cosine similarity.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

from .data import _adjacency
from .deploy import compile_artifacts
from .frozen_model import FrozenModel
from .portable import SourcePolicy


MODES = ("original", "balanced", "contrast")


def _log_degrees(a):
    # Factor out each row's largest weight before summing to avoid overflow.
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    maximum = np.zeros(a.shape[0])
    np.maximum.at(maximum, rows, a.data)
    relative = np.bincount(rows, weights=a.data / maximum[rows], minlength=len(maximum))
    active = maximum > 0
    log_degree = np.zeros_like(maximum)
    log_degree[active] = np.log(maximum[active]) + np.log(relative[active])
    return log_degree


def _cosine_for_edges(features, rows, cols):
    vectors = np.array(features, dtype=np.float64, copy=True)
    # Per-row scaling protects the norm calculation for large/small feature values.
    maxima = np.max(np.abs(vectors), axis=1, keepdims=True)
    np.divide(vectors, maxima, out=vectors, where=maxima > 0)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    # CSR upper edges are in source-row order. Cap both gathered feature blocks
    # together at 4 MiB (or one edge for an unusually wide feature matrix).
    batch = max(1, (4 << 20) // (2 * vectors.itemsize * vectors.shape[1]))
    result = np.empty(len(rows))
    for first in range(0, len(rows), batch):
        ids = slice(first, first + batch)
        result[ids] = np.einsum("ij,ij->i", vectors[rows[ids]], vectors[cols[ids]])
    return np.clip(result, -1., 1.)


def reweight_adjacency(adjacency, features, mode):
    """Return an undirected loop-free CSR with original, balanced or contrast weights.

    balanced uses w_ij / sqrt(d_i d_j) for the original weighted degrees.
    contrast multiplies that weight by exp(cos(x_i, x_j)); a zero vector gives
    similarity zero. Compute each undirected edge once, then mirror its value.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    a = sparse.csr_matrix(adjacency, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    n = a.shape[0]
    if (n == 0 or a.shape != (n, n) or a.dtype.kind not in "bfiu"
            or not np.isfinite(a.data).all() or (a.data <= 0).any()
            or a.diagonal().any() or (a != a.T).nnz):
        raise ValueError("adjacency must be finite, positive, symmetric and loop-free")
    x = np.asarray(features)
    if (x.ndim != 2 or x.shape[0] != n or not x.shape[1] or x.dtype.kind not in "bfiu"
            or not np.isfinite(x).all()):
        raise ValueError("features must be finite numeric rows aligned to adjacency")
    if mode == "original":
        return a

    a = a.astype(np.float64, copy=False)
    log_degree = _log_degrees(a)
    upper = sparse.triu(a, k=1, format="coo")
    rows, cols = upper.row, upper.col
    exponent = np.log(upper.data) - .5 * (log_degree[rows] + log_degree[cols])
    if mode == "contrast":
        exponent += _cosine_for_edges(x, rows, cols)
    weights = np.exp(exponent)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("effective edge weight is outside the positive float64 range")
    upper = sparse.csr_matrix((weights, (rows, cols)), shape=a.shape)
    effective = (upper + upper.T).tocsr()
    effective.sort_indices()
    return effective


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="source selection recipe JSON")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True, help="unlabeled NPZ containing features, edges and optional weights")
    parser.add_argument("--output", type=Path, required=True, help="new deployment directory")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh output directory")
    try:
        recipe_bytes = args.source.read_bytes()
        recipe = json.loads(recipe_bytes)
        mode = recipe["selected_mode"]
        model = FrozenModel.load(args.model, expected_sha256=recipe["model_sha256"])
        policy_bytes = args.policy.read_bytes()
        if sha256(policy_bytes).hexdigest() != recipe["policy_sha256"]:
            raise ValueError("source policy checksum mismatch")
        policy = SourcePolicy.load(BytesIO(policy_bytes))
        with np.load(args.graph, allow_pickle=False) as graph:
            x = graph["features"]
            if x.ndim != 2:
                raise ValueError("features must be a node-by-channel matrix")
            a = _adjacency(graph["edges"], len(x), graph.get("weights"))
        effective = reweight_adjacency(a, x, mode)
        packages, manifest = compile_artifacts(effective, x, model, policy)
        manifest.update(selected_mode=mode, source_recipe_sha256=sha256(recipe_bytes).hexdigest(),
                        source_policy_sha256=recipe["policy_sha256"],
                        graph_contents="effective adjacency after the source-selected operator, original features, and frozen model")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            staged = Path(tmp) / "compiled"
            staged.mkdir()
            manifest["artifacts"] = {}
            for name, key in (("graph.npz", "graph_auto"), ("snapshot.npz", "snapshot")):
                payload = packages[key]
                (staged / name).write_bytes(payload)
                manifest["artifacts"][name] = sha256(payload).hexdigest()
            (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False),
                                                  encoding="utf-8")
            os.rename(staged, args.output)
    except (KeyError, ValueError, TypeError, OSError, FloatingPointError) as error:
        parser.exit(1, f"compile: {error}\n")
    print(f"Compiled {mode} propagation. graph.npz restores the effective adjacency.")


if __name__ == "__main__":
    main()
