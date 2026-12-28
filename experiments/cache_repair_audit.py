"""Post-release, label-free comparison of mixed-precision exception rows."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

# Match the single-thread arithmetic of the two issued reference packages.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from graphcompress.exact_graph import load_exact_graph
from graphcompress.frozen_model import FrozenModel
from graphcompress.portable import SourcePolicy, _encode_embedding, penultimate
from graphcompress.mixed_cache import compile_certified, load_snapshot, repack_mixed
from graphcompress.ppi_data import PPI_SHA256, load_ppi


def locked_bytes(path, expected_hash):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"release lock mismatch for {path.name}")
    return content


def audit(run_dir, bundles):
    source = json.loads((run_dir / "source_lock.json").read_text(encoding="utf-8"))
    targets = json.loads((run_dir / "target_lock.json").read_text(encoding="utf-8"))
    policy = SourcePolicy.load(BytesIO(locked_bytes(run_dir / "policy.npz", source["policy_sha256"])))
    if policy.model_hash != source["model_sha256"] or len(policy.basis) != 24:
        raise ValueError("expected the locked rank-24 release policy")
    report = {
        "scope": "Post hoc sensitivity audit, after the original two target releases. No labels, rank search, threshold adjustments or model fitting.",
        "protocol": "Reuse both original uint8 representations, full output heads and original repair IDs. For both methods try float16 on every original exception embedding, widen before the unchanged consumer arithmetic, and keep float32 for any row that changes a threshold-zero decision or exceeds the frozen absolute logit tolerance. Store disjoint precision groups and verify the loaded file.",
        "comparison": "Matched fidelity constraint, not identical errors. Bytes count the complete compressed NPZ, including indices, dtype metadata, DEFLATE headers, full head and projected basis/mean when applicable. An identical row-ID sidecar is reported separately.",
        "format": "v2 NPZ. repair_ids contains original repair row IDs. repair_f32_pos contains positions within repair_ids, repair_f32 and repair_f16 store disjoint rows in original repair order. Empty f32 groups are omitted.",
        "source_policy_sha256": source["policy_sha256"], "source_model_sha256": policy.model_hash,
        "frozen_rank": len(policy.basis), "tolerance": policy.tolerance, "decision_threshold": 0.,
        "targets": []}
    if bundles:
        bundles.mkdir(parents=True, exist_ok=True)
    for gid in (23, 24):
        meta = targets[str(gid)]
        artifacts = meta["artifacts"]
        graph_bytes = locked_bytes(run_dir / artifacts["graph.npz"]["path"], artifacts["graph.npz"]["sha256"])
        old_projected = locked_bytes(run_dir / artifacts["snapshot.npz"]["path"], artifacts["snapshot.npz"]["sha256"])
        a, x, model = load_exact_graph(BytesIO(graph_bytes))
        if sha256(model.to_bytes()).hexdigest() != policy.model_hash or meta["snapshot_selected"] != "projected":
            raise ValueError("wrong source model or old target representation")
        _, values = penultimate(model, a, x)
        reference = values @ model.weight2 + model.bias2
        old_cache, _ = _encode_embedding(values, model, policy.tolerance)
        if len(old_cache) != meta["bytes"]["safe_uint8_cache"]:
            raise ValueError("reproduced old full-width cache bytes differ from release")
        output = {"graph_id": gid, "nodes": len(x), "label_channels": len(model.bias2),
                  "shared_node_ids_bytes": artifacts["node_ids.npy"]["bytes"], "methods": {}}
        for method, old in (("full_uint8", old_cache), ("projected", old_projected)):
            blob, detail = repack_mixed(old, reference, policy.tolerance)
            detail["old_fp32_repair_npz_bytes"] = len(old)
            detail["saving_vs_own_old"] = 1. - len(blob) / len(old)
            detail["bytes_with_node_ids"] = len(blob) + output["shared_node_ids_bytes"]
            output["methods"][method] = detail
            if bundles:
                (bundles / f"{gid}-{method}.npz").write_bytes(blob)
        full = output["methods"]["full_uint8"]["npz_bytes"]
        projected = output["methods"]["projected"]["npz_bytes"]
        output["mixed_projected_saved_vs_mixed_full_bytes"] = full - projected
        output["mixed_projected_saving_vs_mixed_full"] = 1. - projected / full
        output["old_projected_saved_vs_mixed_full_bytes"] = full - len(old_projected)
        report["targets"].append(output)
    return report


def confirmation(run_dir, archive):
    """Apply the fixed two mixed encodings once to the two old source calibration graphs."""
    lock = json.loads((run_dir / "source_lock.json").read_text(encoding="utf-8"))
    policy = SourcePolicy.load(BytesIO(locked_bytes(run_dir / "policy.npz", lock["policy_sha256"])))
    model = FrozenModel.load(run_dir / "source-model.npz", expected_sha256=lock["model_sha256"])
    if len(policy.basis) != 24 or policy.model_hash != lock["model_sha256"] or policy.tolerance != .10:
        raise ValueError("confirmation requires the initially issued rank-24, tolerance-0.10 policy")
    result = {
        "scope": "Label-free check on the two previously used original rank calibration graphs; these are not new independent holdouts. No refitting or reselection of rank, model, thresholds or repair scheme.",
        "comparison": "Before this check the two representations were fixed: uint8 full width vs uint8 frozen rank 24, both with the same float16-then-float32 row repair rule. Report both complete reloaded packages on both graphs even if the projection is larger.",
        "archive_sha256": PPI_SHA256, "source_model_sha256": policy.model_hash,
        "source_policy_sha256": lock["policy_sha256"], "rank": 24, "tolerance": policy.tolerance,
        "decision_threshold": 0., "graphs": []}
    for graph in load_ppi("valid", archive):
        _, manifest = compile_certified(graph.adjacency, graph.features, model, policy)
        records = {key: manifest["candidates"][key] for key in ("mixed_full_uint8", "mixed_projected")}
        full, projected = (records[k]["npz_bytes"] for k in ("mixed_full_uint8", "mixed_projected"))
        result["graphs"].append({"graph_id": graph.graph_id, "rows": manifest["rows"],
                                 "checked_logits_per_candidate": manifest["checked_logits_per_candidate"],
                                 "candidates": records, "projected_saved_bytes": full - projected,
                                 "projected_saving_over_full": 1. - projected / full})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    compare = sub.add_parser("compare", help="reproduce the two paired size and fidelity comparisons")
    compare.add_argument("--run", type=Path, default=Path("runs/ppi-release"))
    compare.add_argument("--output", type=Path, default=Path("runs/ppi-repair-audit.json"))
    compare.add_argument("--bundles", type=Path, help="also export all four independently loadable NPZs")
    check = sub.add_parser("confirm", help="check both unchanged mixed schemes on source graphs 21 and 22")
    check.add_argument("--run", type=Path, default=Path("runs/ppi-release"))
    check.add_argument("--archive", type=Path, help="optional pinned original PPI archive")
    check.add_argument("--output", type=Path, default=Path("runs/ppi-mixed/confirmation.json"))
    decode = sub.add_parser("predict", help="load a mixed precision snapshot and generate all node logits")
    decode.add_argument("bundle", type=Path)
    decode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "predict":
        if args.output.resolve() == args.bundle.resolve():
            parser.error("prediction output must differ from the input bundle")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb") as stream:
            np.save(stream, load_snapshot(args.bundle).predict_logits(), allow_pickle=False)
        return
    result = confirmation(args.run, args.archive) if args.action == "confirm" else audit(args.run, args.bundles)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result.get("graphs", result.get("targets")), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
