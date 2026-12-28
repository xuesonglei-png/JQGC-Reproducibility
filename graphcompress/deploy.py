"""Compile an unlabeled static graph with a previously packaged source model and policy."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import _adjacency
from .exact_graph import encode_exact_graph
from .frozen_model import FrozenModel
from .portable import SourcePolicy, _encode_embedding, cached_reference_bundles, penultimate
from .serve import encode_full, load_bundle


def compile_artifacts(adjacency, features, model, policy):
    """Produce auditable baselines and two deliverables with no target label input."""
    if policy.model_hash != sha256(model.to_bytes()).hexdigest():
        raise ValueError("the compilation policy belongs to a different source model")
    op, values = penultimate(model, adjacency, features)
    graph_csr = encode_exact_graph(adjacency, features, model, codec="csr")
    graph_delta = encode_exact_graph(adjacency, features, model, codec="delta")
    graph = min((graph_csr, graph_delta), key=len)
    full = encode_full(op, features, model.weight1, model.bias1, model.weight2, model.bias2)
    projected, repairs = _encode_embedding(values, model, policy.tolerance, policy.basis, policy.mean)
    caches = cached_reference_bundles(values, model, policy.tolerance)
    reference = values @ model.weight2 + model.bias2
    options = {**caches, "projected": projected}
    certified = {}
    for name, payload in options.items():
        delivered = load_bundle(BytesIO(payload)).predict_logits()
        difference = float(np.max(np.abs(delivered - reference)))
        flips = int(np.count_nonzero((delivered >= 0) != (reference >= 0)))
        if difference <= policy.tolerance and flips == 0:
            certified[name] = {"max_logit_error": difference, "decision_changes": flips}
    if "exact_cache" not in certified:
        raise FloatingPointError("exact cache failed its deployment check")
    selected = min(certified, key=lambda name: (len(options[name]), certified[name]["max_logit_error"]))
    packages = {"graph_csr": graph_csr, "graph_delta": graph_delta, "graph_auto": graph, "full": full,
                **options, "snapshot": options[selected]}
    meta = {"snapshot_selected": selected, "snapshot_certificate": certified[selected],
            "certified_snapshot_encodings": certified, "source_rank": len(policy.basis),
            "projected": repairs, "logit_tolerance": policy.tolerance, "threshold": 0.,
            "source_model_sha256": policy.model_hash,
            "graph_codec": "csr" if graph is graph_csr else "delta",
            "bytes": {name: len(payload) for name, payload in packages.items()}}
    return packages, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True, help="NPZ with features, edges and optional weights")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new release directory")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh output directory")
    try:
        policy = SourcePolicy.load(args.policy)
        model = FrozenModel.load(args.model, expected_sha256=policy.model_hash)
        with np.load(args.graph, allow_pickle=False) as f:
            features = f["features"]
            adjacency = _adjacency(f["edges"], len(features), f.get("weights"))
        packages, manifest = compile_artifacts(adjacency, features, model, policy)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            staged = Path(tmp) / "compiled"
            staged.mkdir()
            manifest["artifacts"] = {}
            for file, key in (("graph.npz", "graph_auto"), ("snapshot.npz", "snapshot")):
                blob = packages[key]
                (staged / file).write_bytes(blob)
                manifest["artifacts"][file] = sha256(blob).hexdigest()
            (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
            os.rename(staged, args.output)
    except (KeyError, ValueError, OSError, FloatingPointError) as error:
        parser.exit(1, f"compile: {error}\n")
    print(f"graph {len(packages['graph_auto'])} bytes; snapshot {len(packages['snapshot'])} bytes; "
          f"max logit error {manifest['snapshot_certificate']['max_logit_error']:.6g}")


if __name__ == "__main__":
    main()
