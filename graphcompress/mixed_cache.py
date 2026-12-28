"""Compile and serve certified fixed-graph caches with mixed-precision repair rows."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

# Keep command-line compilation and prediction on the release arithmetic path.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from .exact_graph import load_exact_graph
from .portable import SourcePolicy, _encode_embedding, _exceptions, penultimate
from .serve import Predictor, _head, _npz, _projection, _repairs, _restore_values, _uint, encode_cached, load_bundle


def read_fields(source):
    with np.load(source, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _mixed_predictor(fields):
    if (fields["version"].shape != () or fields["version"].item() != 2 or fields["mode"].shape != ()
            or fields["mode"].item() not in {"cached", "projected"}
            or "repair_hidden" in fields):
        raise ValueError("expected mixed-precision cache or projection")
    if "repair_ids" in fields:
        n = fields["repair_ids"].size
        d = fields["weight2"].shape[0]
        if ("repair_f32" in fields) != ("repair_f32_pos" in fields):
            raise ValueError("float32 repairs require positions and values together")
        index = fields.pop("repair_f32_pos", np.empty(0, dtype=np.uint8))
        exact = fields.pop("repair_f32", np.empty((0, d), dtype=np.float32))
        half = fields.pop("repair_f16")
        if (index.dtype.kind != "u" or index.ndim != 1 or (index >= n).any()
                or (index[1:] <= index[:-1]).any() or exact.dtype != np.float32
                or exact.shape != (len(index), d) or half.dtype != np.float16
                or half.shape != (n - len(index), d)):
            raise ValueError("invalid mixed repair rows")
        is_half = np.ones(n, dtype=bool)
        is_half[index] = False
        repairs = np.empty((n, d), dtype=np.float32)
        repairs[is_half] = half
        repairs[index] = exact
        fields["repair_hidden"] = repairs
    elif {"repair_f16", "repair_f32", "repair_f32_pos"} & fields.keys():
        raise ValueError("mixed repairs require original node positions")
    values = _restore_values(fields)
    ids, repairs = fields.get("repair_ids"), fields.get("repair_hidden")
    basis = mean = None
    mode = fields["mode"].item()
    hidden = values.shape[1]
    if mode == "projected":
        basis, mean, ids, repairs = _projection(values.shape, fields["basis"], fields["mean"], ids, repairs)
        hidden = mean.size
    else:
        ids, repairs = _repairs(len(values), hidden, ids, repairs)
    w, b = _head(fields["weight2"], fields["bias2"], hidden)
    return Predictor(mode, None, values, None, w, b, basis=basis, mean=mean, repair_ids=ids, repair_hidden=repairs)


def load_mixed(source):
    """Restore a v2 NPZ to the validated, replaceable-head predictor."""
    return _mixed_predictor(read_fields(source))


def load_snapshot(source):
    """Load a delivered mixed, legacy quantized, or exact snapshot without training code."""
    with np.load(source, allow_pickle=False) as fields:
        version = fields["version"]
        if version.shape == () and version.item() == 2:
            return _mixed_predictor({key: fields[key] for key in fields.files})
    if hasattr(source, "seek"):
        source.seek(0)
    if version.shape != () or version.item() != 1:
        raise ValueError("unsupported snapshot version")
    return load_bundle(source)


def certificate(reference, logits):
    if logits.shape != reference.shape or not np.isfinite(logits).all() or not np.isfinite(reference).all():
        raise FloatingPointError("nonfinite or misaligned inference results")
    return {"max_absolute_logit_error": float(np.max(np.abs(reference - logits))),
            "decision_changes": int(np.count_nonzero((reference >= 0) != (logits >= 0)))}


def repack_mixed(original, reference, tolerance):
    predictor = load_bundle(BytesIO(original))
    if _exceptions(reference, predictor.predict_logits(), tolerance).size:
        raise ValueError("input did not meet its original certificate")
    fields = read_fields(BytesIO(original))
    fields["version"] = np.int16(2)
    count = high_count = 0
    if predictor.repair_ids is not None:
        ids = predictor.repair_ids
        raw = fields.pop("repair_hidden")
        count = len(ids)
        with np.errstate(over="ignore"):
            half = raw.astype(np.float16)
        overflow = ~np.isfinite(half).all(axis=1)
        predictor.repair_hidden = half.astype(np.float32)
        predictor.repair_hidden[overflow] = raw[overflow]
        failed = _exceptions(reference, predictor.predict_logits(), tolerance)
        # Every unpatched row is unchanged from the certified v1 package.
        if not np.isin(failed, ids).all():
            raise ValueError("unexpected certificate failure outside the original repair set")
        is_high = overflow | np.isin(ids, failed)
        high_count = int(is_high.sum())
        fields["repair_f16"] = half[~is_high]
        if high_count:
            fields["repair_f32_pos"] = _uint(np.flatnonzero(is_high))
            fields["repair_f32"] = raw[is_high]
    blob = _npz(fields)
    delivered = load_mixed(BytesIO(blob)).predict_logits()
    if _exceptions(reference, delivered, tolerance).size:
        raise FloatingPointError("reloaded mixed package failed its original certificate")
    description = {"npz_bytes": len(blob), "sha256": sha256(blob).hexdigest(),
                   "fp16_repair_rows": count - high_count, "fp32_repair_rows": high_count,
                   **certificate(reference, delivered)}
    return blob, description


def compile_certified(adjacency, features, model, policy):
    """Select the smallest certified candidate without input labels or masks."""
    model_hash = sha256(model.to_bytes()).hexdigest()
    if model_hash != policy.model_hash or policy.mean.shape != model.bias1.shape:
        raise ValueError("policy and frozen model do not match")
    _, values = penultimate(model, adjacency, features)
    reference = values @ model.weight2 + model.bias2
    raw = {"exact_cache": encode_cached(values, model.weight2, model.bias2)}
    records = {}
    for name, basis, mean in (("full_uint8", None, None), ("projected", policy.basis, policy.mean)):
        raw[name], details = _encode_embedding(values, model, policy.tolerance, basis, mean)
        records[name] = {"exact_fallback": details["exact_fallback"]}
        mixed = f"mixed_{name}"
        try:
            raw[mixed], records[mixed] = repack_mixed(raw[name], reference, policy.tolerance)
            records[mixed]["exact_fallback"] = details["exact_fallback"]
        except FloatingPointError as error:
            records[mixed] = {"certified": False, "reason": str(error)}
    accepted = []
    for name, blob in raw.items():
        detail = records.setdefault(name, {})
        pred = load_snapshot(BytesIO(blob))
        metrics = certificate(reference, pred.predict_logits())
        valid = metrics["max_absolute_logit_error"] <= policy.tolerance and metrics["decision_changes"] == 0
        detail.update(npz_bytes=len(blob), sha256=sha256(blob).hexdigest(), stored_mode=pred.mode,
                      certified=valid, **metrics)
        if valid:
            accepted.append(name)
    if "exact_cache" not in accepted:
        raise FloatingPointError("exact fallback failed the all-node certificate")
    chosen = min(accepted, key=lambda name: (len(raw[name]), records[name]["max_absolute_logit_error"]))
    manifest = {"selected": chosen, "source_model_sha256": model_hash, "rank": len(policy.basis),
                "tolerance": policy.tolerance, "decision_threshold": 0., "rows": len(reference),
                "outputs": reference.shape[1], "checked_logits_per_candidate": reference.size,
                "reference": "frozen model on all original graph/feature rows; original output head",
                "candidates": records}
    return raw[chosen], manifest


def publish(graph, policy_path, output, node_ids=None):
    if output.exists():
        raise FileExistsError("choose a fresh output directory")
    graph_bytes, policy_bytes = graph.read_bytes(), policy_path.read_bytes()
    a, x, model = load_exact_graph(BytesIO(graph_bytes))
    policy = SourcePolicy.load(BytesIO(policy_bytes))
    blob, manifest = compile_certified(a, x, model, policy)
    artifacts = {"snapshot.npz": blob}
    if node_ids is not None:
        content = node_ids.read_bytes()
        ids = np.load(BytesIO(content), allow_pickle=False)
        if ids.dtype.kind not in "iu" or ids.shape != (len(x),) or np.unique(ids).size != len(x):
            raise ValueError("node IDs must contain one distinct integer per input row")
        artifacts["node_ids.npy"] = content
    manifest.update(input_graph_sha256=sha256(graph_bytes).hexdigest(),
                    policy_file_sha256=sha256(policy_bytes).hexdigest(),
                    row_order="input graph feature rows", artifacts={
                        name: {"bytes": len(data), "sha256": sha256(data).hexdigest()}
                        for name, data in artifacts.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "snapshot"
        staged.mkdir()
        for name, data in artifacts.items():
            (staged / name).write_bytes(data)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
        os.rename(staged, output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("compile", help="compile an unlabeled exact graph with a frozen policy")
    build.add_argument("--graph", type=Path, required=True, help="exact graph.npz containing A, X and model")
    build.add_argument("--policy", type=Path, required=True)
    build.add_argument("--node-ids", type=Path, help="optional original-row to external-ID vector")
    build.add_argument("--output", type=Path, required=True, help="fresh output directory")
    predict = sub.add_parser("predict", help="restore a selected snapshot and save logits")
    predict.add_argument("bundle", type=Path)
    predict.add_argument("--output", type=Path, required=True, help="destination .npy")
    args = parser.parse_args(argv)
    try:
        if args.action == "compile":
            result = publish(args.graph, args.policy, args.output, args.node_ids)
            print(f"{result['selected']}: {result['artifacts']['snapshot.npz']['bytes']} bytes; "
                  f"{result['checked_logits_per_candidate']} checked logits per candidate")
            return
        if args.output.resolve() == args.bundle.resolve():
            parser.error("prediction output must differ from the input bundle")
        logits = load_snapshot(args.bundle).predict_logits()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
                temp = Path(stream.name)
                np.save(stream, logits, allow_pickle=False)
            os.replace(temp, args.output)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    except (KeyError, ValueError, OSError, FloatingPointError) as error:
        parser.exit(1, f"{args.action}: {error}\n")


if __name__ == "__main__":
    main()
