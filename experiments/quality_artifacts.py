"""Reproduce confirmed PPI delivery files from a frozen recipe and unlabeled A/X."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from graphcompress.deploy import compile_artifacts
from graphcompress.frozen_model import FrozenModel
from graphcompress.portable import SourcePolicy
from graphcompress.ppi_data import cached_archive, load_ppi
from graphcompress.transfer_operator import reweight_adjacency


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(blob):
    return sha256(blob).hexdigest()


def render(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").replace("\n", os.linesep).encode()


def matches(path, blob):
    actual = path.read_bytes()
    if actual == blob or (path.suffix == ".json" and json.loads(actual) == json.loads(blob)):
        return
    raise ValueError(f"existing file differs from frozen reproduction: {path}")


def publish(files):
    # Preflight every named file before adding any missing artifact.
    for path, blob in files.items():
        if path.exists():
            matches(path, blob)
    for path, blob in files.items():
        if path.exists():
            matches(path, blob)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            staged = Path(tmp.name)
            tmp.write(blob)
        try:
            # Atomic create-if-absent on the same volume, including concurrent reruns.
            try:
                os.link(staged, path)
            except FileExistsError:
                matches(path, blob)
        finally:
            staged.unlink(missing_ok=True)


def comparison(graph, mode, model, policy, expected, id_bytes):
    a = reweight_adjacency(graph.adjacency, graph.features, mode)
    packages, desc = compile_artifacts(a, graph.features, model, policy)
    hashes = {name: digest(packages[name]) for name in ("snapshot", "full")}
    if hashes != expected:
        raise ValueError(f"source prediction lock differs for {mode} / tissue {graph.graph_id}")
    eligible = [name for name in ("exact_cache", "safe_uint8_cache") if name in desc["certified_snapshot_encodings"]]
    best = min(eligible, key=lambda name: len(packages[name]))
    size = desc["bytes"]
    edge_description = {"original": "original unit weights", "balanced": "degree-balanced positive float64 weights, same node/edge support",
                        "contrast": "degree and cosine reweighted positive float64 weights, same node/edge support"}
    values = {
        "effective_edge_weights": edge_description[mode], "lossless_graph_codec": desc["graph_codec"],
        "lossless_effective_graph_bytes": size["graph_auto"], "full_normalized_operator_model_bytes": size["full"],
        "exact_float32_cache_bytes": size["exact_cache"], "certified_uint8_cache_bytes": size["safe_uint8_cache"],
        "best_independent_certified_cache": best, "best_independent_cache_bytes": size[best],
        "projected_candidate_bytes": size["projected"], "snapshot_bytes": size["snapshot"],
        "snapshot_bytes_with_shared_node_ids": size["snapshot"] + id_bytes, "snapshot_selected": desc["snapshot_selected"],
        "snapshot_subspace_rank_configured": len(policy.basis), "snapshot_bytes_saved_vs_best_independent_cache": size[best] - size["snapshot"],
        "verified_digests": hashes, "snapshot_output_certificate": desc["snapshot_certificate"],
    }
    return packages["snapshot"], values


def reproduce(quality, original, archive):
    recipe = json_file(quality / "recipe.json")
    confirmation = json_file(quality / "confirmation.json")
    lock_file = quality / "confirmation_lock.json"
    lock_hash, lock = digest(lock_file.read_bytes()), json_file(lock_file)
    selected = recipe["selected_mode"]
    if (not confirmation["performed"] or confirmation["lock_sha256"] != lock_hash
            or confirmation["selected_mode"] != selected or digest((quality / "recipe.json").read_bytes()) != lock["recipe_sha256"]
            or digest((quality / "protocol.json").read_bytes()) != lock["protocol_sha256"]):
        raise ValueError("confirmation, recipe and protocol do not belong to the same run")
    paths = {"original": (original / "source-model.npz", original / "policy.npz"),
             selected: (quality / recipe["model_path"], quality / recipe["policy_path"])}
    models = {}
    for mode, (model_file, policy_file) in paths.items():
        evidence = lock["models"][mode]
        policy_bytes = policy_file.read_bytes()
        if digest(policy_bytes) != evidence["policy_sha256"]:
            raise ValueError(f"{mode} source policy checksum mismatch")
        models[mode] = (FrozenModel.load(model_file, expected_sha256=evidence["model_sha256"]),
                        SourcePolicy.load(BytesIO(policy_bytes)))
    surfaces, output = {}, {}
    graphs = load_ppi("valid", archive)
    if [g.graph_id for g in graphs] != [21, 22]:
        raise ValueError("expected official validation tissues 21 and 22")
    for graph in graphs:
        graph_id = str(graph.graph_id)
        ids = np.asarray(graph.node_ids)
        if ids.shape != (len(graph.features),) or len(np.unique(ids)) != len(ids):
            raise ValueError("invalid Stanford node IDs")
        buffer = BytesIO()
        np.save(buffer, ids, allow_pickle=False)
        sidecar = buffer.getvalue()
        per_mode = {}
        for mode, (model, policy) in models.items():
            locked = lock["models"][mode]["graph_packages"][graph_id]
            snapshot, cost = comparison(graph, mode, model, policy, locked, len(sidecar))
            per_mode[mode] = cost
            if mode == selected:
                folder = quality / "targets" / graph_id
                files = {"snapshot.npz": snapshot, "node_ids.npy": sidecar}
                output.update({folder / name: data for name, data in files.items()})
                manifest = {
                    "graph_id": graph.graph_id, "selected_mode": mode, "nodes": len(ids), "output_channels": len(model.bias2),
                    "artifacts": {name: {"sha256": digest(blob), "bytes": len(blob)} for name, blob in files.items()},
                    "confirmation_lock_sha256": lock_hash, "snapshot_selected": cost["snapshot_selected"],
                    "snapshot_certificate": {**cost["snapshot_output_certificate"], "tolerance": policy.tolerance, "threshold": 0.},
                    "snapshot_metrics": confirmation["graphs"][graph_id]["measures"][mode]["snapshot"],
                    "snapshot_metrics_source": "../../confirmation.json", "node_id_mapping": "node_ids.npy[i] is the Stanford node id for snapshot output row i",
                }
                output[folder / "manifest.json"] = render(manifest)
        new, base = per_mode[selected], per_mode["original"]
        surfaces[graph_id] = {
            "nodes": len(ids), "undirected_edges": graph.adjacency.nnz // 2, "shared_node_id_bytes": len(sidecar), "modes": per_mode,
            f"{selected}_minus_original_snapshot_bytes": new["snapshot_bytes"] - base["snapshot_bytes"],
            f"{selected}_snapshot_fractional_increase": new["snapshot_bytes"] / base["snapshot_bytes"] - 1,
            f"{selected}_minus_original_effective_graph_bytes": new["lossless_effective_graph_bytes"] - base["lossless_effective_graph_bytes"],
        }
    output[quality / "delivery_cost.json"] = render({
        "confirmation_lock_sha256": lock_hash, "measurement": "actual serialized NPZ length including embedded model or head; node ID sidecar shared between all modes and shown separately",
        "scope": "recompiled from unlabeled tissue 21/22 A,X; verified both modes against all four locked snapshot and all four locked full digests",
        "lossless_graph_semantics": f"graph_auto restores the input to that model; original stores raw edges, {selected} stores reweighted edges and original features",
        "graphs": surfaces,
    })
    publish(output)
    print(f"Verified both source modes and {len(output)} delivery files for tissues 21 and 22.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, default=Path("runs/ppi-quality"), help="quality release with frozen confirmation evidence")
    parser.add_argument("--original", type=Path, default=Path("runs/ppi-release"), help="reference source-model.npz and policy.npz directory")
    parser.add_argument("--archive", type=Path, help="official Stanford PPI zip, SHA-256 verified by loader")
    args = parser.parse_args(argv)
    reproduce(args.quality, args.original, args.archive or cached_archive())


if __name__ == "__main__":
    main()
