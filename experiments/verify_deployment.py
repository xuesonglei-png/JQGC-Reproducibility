"""Verify a distributed release from its extracted root, without training dependencies."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

# Match the reference CPU setup for floating point comparisons.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from graphcompress.exact_graph import load_exact_graph
from graphcompress.frozen_model import transition_matrix
from graphcompress.serve import load_bundle


def verify_quality(root, checks):
    folder = root / "quality"
    if not (folder / "confirmation_lock.json").exists():
        return
    recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    lock = json.loads((folder / "confirmation_lock.json").read_text(encoding="utf-8"))
    confirmation = json.loads((folder / "confirmation.json").read_text(encoding="utf-8"))
    if (lock["recipe_sha256"] != checks["quality/recipe.json"]
            or lock["protocol_sha256"] != checks["quality/protocol.json"]
            or confirmation["lock_sha256"] != checks["quality/confirmation_lock.json"]):
        raise ValueError("quality confirmation receipts disagree")
    selected = lock["models"][recipe["selected_mode"]]
    for key in ("model", "policy"):
        if selected[key + "_sha256"] != checks["quality/" + recipe[key + "_path"]]:
            raise ValueError(f"quality {key} mismatch")
    if confirmation["recommend_quality_upgrade"]:
        for graph, hashes in selected["graph_packages"].items():
            name = f"quality/targets/{graph}/snapshot.npz"
            if checks[name] != hashes["snapshot"]:
                raise ValueError(f"quality graph {graph} differs from its pre-score lock")
            logits = load_bundle(root / name).predict_logits()
            ids = np.load(folder / "targets" / graph / "node_ids.npy", allow_pickle=False)
            if logits.shape != (len(ids), 121) or not np.isfinite(logits).all() or np.unique(ids).size != len(ids):
                raise ValueError(f"quality graph {graph} has inconsistent rows or scores")
            print(f"quality graph {graph}: loaded {len(ids)} nodes, snapshot hash matches pre-score lock")


def main():
    root = Path.cwd()
    checks = json.loads((root / "SHA256.json").read_text(encoding="utf-8"))
    for name, digest in checks.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
    lock = json.loads((root / "source_lock.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    targets = json.loads((root / "target_lock.json").read_text(encoding="utf-8"))
    for name, digest in lock["code_sha256"].items():
        if checks[name] != digest:
            raise ValueError(f"implementation differs from source lock: {name}")
    for name, field in (("source-model.npz", "model_sha256"), ("policy.npz", "policy_sha256"),
                        ("protocol.json", "protocol_sha256")):
        if checks[name] != lock[field]:
            raise ValueError(f"source receipt mismatch: {name}")
    for graph_id in protocol["target_ids"]:
        folder = root / "targets" / str(graph_id)
        manifest = targets[str(graph_id)]
        if manifest != json.loads((folder / "manifest.json").read_text(encoding="utf-8")):
            raise ValueError(f"inconsistent target manifest: {graph_id}")
        for artifact in manifest["artifacts"].values():
            if checks[artifact["path"]] != artifact["sha256"]:
                raise ValueError(f"target receipt mismatch: {artifact['path']}")
        a, x, model = load_exact_graph(folder / "graph.npz")
        if sha256(model.to_bytes()).hexdigest() != lock["model_sha256"]:
            raise ValueError(f"target model mismatch: {graph_id}")
        ids = np.load(folder / "node_ids.npy", allow_pickle=False)
        if ids.shape != (len(x),) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"invalid node ID mapping: {graph_id}")
        reference = model.logits(transition_matrix(a), x)
        exact = load_bundle(folder / "graph.npz").predict_logits()
        snapshot = load_bundle(folder / "snapshot.npz").predict_logits()
        if snapshot.shape != reference.shape or not np.array_equal(exact, reference):
            raise ValueError(f"graph inference or snapshot dimensions changed: {graph_id}")
        error = float(np.max(np.abs(snapshot - reference)))
        changes = int(np.count_nonzero((snapshot >= 0) != (reference >= 0)))
        if not np.isfinite(error) or error > protocol["max_absolute_logit_error"] or changes:
            raise ValueError(f"snapshot certificate failed: {graph_id}, error={error}, changes={changes}")
        print(f"graph {graph_id}: {len(ids)} nodes, {reference.shape[1]} outputs, "
              f"max logit error {error:.7f}, {changes} changed decisions")
        mixed = root / "mixed" / "targets" / str(graph_id)
        if mixed.exists():
            from graphcompress.mixed_cache import load_snapshot
            candidate = load_snapshot(mixed / "snapshot.npz").predict_logits()
            mixed_error = np.max(np.abs(candidate - reference))
            if (not np.array_equal(np.load(mixed / "node_ids.npy", allow_pickle=False), ids)
                    or not np.isfinite(mixed_error) or mixed_error > protocol["max_absolute_logit_error"]
                    or not np.array_equal(candidate >= 0, reference >= 0)):
                raise ValueError(f"mixed cache {graph_id} failed its certificate")
            print(f"mixed graph {graph_id}: max logit error {mixed_error:.7f}, 0 changed decisions")
    verify_quality(root, checks)
    if "torch" in sys.modules:
        raise RuntimeError("consumer unexpectedly loaded training dependencies")
    print(f"Verified {len(checks)} file hashes and the deployed graph packages.")


if __name__ == "__main__":
    main()
