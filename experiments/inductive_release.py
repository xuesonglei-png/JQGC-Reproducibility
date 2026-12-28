"""Paired out-of-tissue evaluation of a frozen GraphSAGE-PPI deployment policy."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace

# Apply the protocol equally to fitting, baselines, deployment and fresh consumers.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
import torch

from graphcompress.deploy import compile_artifacts
from graphcompress.exact_graph import load_exact_graph
from graphcompress.frozen_model import FrozenModel, fit_source_model, transition_matrix
from graphcompress.learning import classification_metrics
from graphcompress.portable import SourcePolicy, fit_policy
from graphcompress.ppi_data import PPI_SHA256, PPI_URL, cached_archive, load_ppi
from graphcompress.serve import load_bundle


PROTOCOL = {
    "dataset": "Stanford GraphSAGE PPI, GAT tissue grouping, original source split flags",
    "archive_url": PPI_URL, "archive_sha256": PPI_SHA256,
    "source_train_ids": list(range(1, 21)), "source_calibration_ids": [21, 22],
    "target_ids": [23, 24], "seed": 17, "hidden_width": 64, "epochs": 20, "learning_rate": .005,
    "source_rank_choice": "min total serialized projected bytes on two unlabeled source calibration graphs",
    "candidate_ranks": [4, 8, 16, 24, 32, 48, 64],
    "deployment_choice": "min serialized bytes among independently certified caches and fixed-rank projection",
    "max_absolute_logit_error": .10, "decision_threshold": 0., "allowed_decision_changes": 0,
    "max_per_target_map_loss": .01,
    "size_criterion": "strictly smaller than the smaller certified exact/uint8 cache on each target",
    "structural_size_criterion": "graph_auto strictly smaller than graph_csr with identical decoded A, X, model",
    "measurement": "single CPU thread; 5 warmups and 32 timed in-memory predictions per method in rotated order",
    "label_use": "source/train fit only; target labels scored after both target package hashes written",
    "map_aggregation": "per tissue, macro AP averaged over label channels with at least one positive",
    "byte_accounting": "per-mode bytes include its embedded model/head; one node_ids.npy sidecar is shared by both deliverables",
}
DELIVERED = {"graph.npz": "graph_auto", "snapshot.npz": "snapshot"}
CODE_FILES = ("experiments/inductive_release.py", "graphcompress/ppi_data.py", "graphcompress/learning.py",
              "graphcompress/frozen_model.py", "graphcompress/portable.py", "graphcompress/deploy.py",
              "graphcompress/exact_graph.py", "graphcompress/serve.py")


def write_json(path, value):
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def hash_bytes(payload):
    return sha256(payload).hexdigest()


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    return {file: hash_bytes((root / file).read_bytes()) for file in CODE_FILES}


def fit_and_lock(output, archive):
    train = load_ppi("train", archive)
    calibration = load_ppi("valid", archive)
    ids = [g.graph_id for g in train], [g.graph_id for g in calibration]
    if ids != (PROTOCOL["source_train_ids"], PROTOCOL["source_calibration_ids"]):
        raise ValueError(f"source split differs from protocol: {ids}")
    started = perf_counter()
    model = fit_source_model(train, epochs=PROTOCOL["epochs"], hidden=PROTOCOL["hidden_width"],
                             seed=PROTOCOL["seed"], learning_rate=PROTOCOL["learning_rate"])
    fit_seconds = perf_counter() - started
    digest = model.save(output / "source-model.npz")
    model = FrozenModel.load(output / "source-model.npz", expected_sha256=digest)
    unlabeled = lambda graphs: [SimpleNamespace(adjacency=g.adjacency, features=g.features) for g in graphs]
    started = perf_counter()
    policy, totals = fit_policy(unlabeled(train), unlabeled(calibration), model, digest,
                                tolerance=PROTOCOL["max_absolute_logit_error"])
    policy_seconds = perf_counter() - started
    if sorted(totals) != PROTOCOL["candidate_ranks"]:
        raise ValueError("evaluated source ranks differ from precommitted grid")
    policy_path = output / "policy.npz"
    policy.save(policy_path)
    receipt = {
        "model_sha256": digest, "policy_sha256": hash_bytes(policy_path.read_bytes()),
        "protocol_sha256": hash_bytes((output / "protocol.json").read_bytes()), "source_rank": len(policy.basis),
        "source_model_bytes": (output / "source-model.npz").stat().st_size, "source_policy_bytes": policy_path.stat().st_size,
        "source_training_seconds": fit_seconds, "source_policy_seconds": policy_seconds, "code_sha256": code_hashes(),
        "calibration_projected_bytes_by_rank": totals,
    }
    write_json(output / "source_lock.json", receipt)
    print(f"Source frozen, rank={len(policy.basis)}, model={digest}, policy={receipt['policy_sha256']}", flush=True)


def load_locked(output):
    receipt = json.loads((output / "source_lock.json").read_text(encoding="utf-8"))
    protocol_path, policy_path = output / "protocol.json", output / "policy.npz"
    if (json.loads(protocol_path.read_text(encoding="utf-8")) != PROTOCOL
            or hash_bytes(protocol_path.read_bytes()) != receipt["protocol_sha256"]
            or hash_bytes(policy_path.read_bytes()) != receipt["policy_sha256"]
            or code_hashes() != receipt["code_sha256"]):
        raise ValueError("code, source policy or protocol differs from frozen receipt")
    model = FrozenModel.load(output / "source-model.npz", expected_sha256=receipt["model_sha256"])
    policy = SourcePolicy.load(policy_path)
    if (policy.model_hash != receipt["model_sha256"] or len(policy.basis) != receipt["source_rank"]
            or policy.tolerance != PROTOCOL["max_absolute_logit_error"]):
        raise ValueError("model binding, projection rank or tolerance differs from receipt")
    return model, policy, receipt


def compile_and_lock(output, targets, model, policy):
    groups = []
    manifests = {}
    for graph in targets:
        started = perf_counter()
        packages, meta = compile_artifacts(graph.adjacency, graph.features, model, policy)
        seconds = perf_counter() - started
        folder = output / "targets" / str(graph.graph_id)
        folder.mkdir(parents=True, exist_ok=False)
        artifacts = {}
        for fname, mode in DELIVERED.items():
            path = folder / fname
            path.write_bytes(packages[mode])
            digest = hash_bytes(path.read_bytes())
            if digest != hash_bytes(packages[mode]):
                raise OSError("incorrect bytes in exported package")
            artifacts[fname] = {"path": path.relative_to(output).as_posix(), "sha256": digest, "bytes": path.stat().st_size}
        id_path = folder / "node_ids.npy"
        ids = np.asarray(graph.node_ids)
        if ids.shape != (graph.features.shape[0],) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
            raise ValueError("expected one distinct integer Stanford source ID for every node row")
        np.save(id_path, ids, allow_pickle=False)
        if not np.array_equal(np.load(id_path, allow_pickle=False), ids):
            raise OSError("incorrect exported node ID mapping")
        artifacts[id_path.name] = {"path": id_path.relative_to(output).as_posix(),
                                   "sha256": hash_bytes(id_path.read_bytes()), "bytes": id_path.stat().st_size}
        manifest = {"artifacts": artifacts, "compile_all_seconds": seconds,
                    "both_packages_and_shared_node_ids_bytes": sum(v["bytes"] for v in artifacts.values()),
                    **meta}
        manifests[str(graph.graph_id)] = manifest
        write_json(folder / "manifest.json", manifest)
        groups.append((graph, packages, manifest))
    write_json(output / "target_lock.json", manifests)
    print("Both target bundles frozen; starting paired evaluation.", flush=True)
    return groups


def verify_lossless(blob, graph, model_hash):
    adjacency, features, restored = load_exact_graph(BytesIO(blob))
    a = graph.adjacency
    if (adjacency.shape != a.shape or adjacency.dtype != a.dtype or (adjacency != a).nnz
            or features.dtype != graph.features.dtype or not np.array_equal(features, graph.features)
            or hash_bytes(restored.to_bytes()) != model_hash):
        raise ValueError("raw graph, feature schema or model changed in lossless package")


def interleaved_timings(predictors):
    names = list(predictors)
    samples = {name: [] for name in names}
    for rep in range(5 + 32):
        offset = rep % len(names)
        for name in names[offset:] + names[:offset]:
            started = perf_counter_ns()
            predictors[name].predict_logits()
            elapsed = (perf_counter_ns() - started) / 1e6
            if rep >= 5:
                samples[name].append(elapsed)
    return {name: {"predict_median_ms": float(np.median(times)), "predict_p90_ms": float(np.percentile(times, 90))}
            for name, times in samples.items()}


def check_fresh_cli(path, expected):
    # Exercise the public module and ensure the minimal consumer never imports the training backend.
    code = ("import runpy,sys; sys.argv=['graphcompress.serve',*sys.argv[1:]]; "
            "runpy.run_module('graphcompress.serve',run_name='__main__'); assert 'torch' not in sys.modules")
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "logits.npy"
        subprocess.run([sys.executable, "-c", code, str(path.resolve()), "--output", str(target)],
                       check=True, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        if not np.array_equal(expected, np.load(target, allow_pickle=False)):
            raise ValueError(f"fresh CLI changed logits for {path.name}")
    return True


def score(output, graph, packages, manifest, model, fresh):
    reference = model.logits(transition_matrix(graph.adjacency), graph.features)
    labels = graph.labels
    mask = np.ones(labels.shape, dtype=bool)
    predictors, modes = {}, {}
    for name, payload in packages.items():
        if name.startswith("graph_"):
            verify_lossless(payload, graph, manifest["source_model_sha256"])
        started = perf_counter()
        predictor = load_bundle(BytesIO(payload))
        load_ms = 1000 * (perf_counter() - started)
        predictors[name] = predictor
        logits = predictor.predict_logits()
        changes = int(np.count_nonzero((logits >= 0) != (reference >= 0)))
        error = float(np.max(np.abs(logits - reference)))
        exact = name in ("graph_csr", "graph_delta", "graph_auto", "full", "exact_cache")
        if exact and not np.array_equal(logits, reference):
            raise ValueError(f"{name} failed exact prediction equality")
        metrics = classification_metrics(logits, labels, mask)
        modes[name] = {"bytes": len(payload),
                       "bytes_with_node_ids": len(payload) + manifest["artifacts"]["node_ids.npy"]["bytes"],
                       "load_ms": load_ms, "decision_changes": changes,
                       "max_absolute_logit_error": error, "micro_f1": metrics["micro_f1"],
                       "macro_f1": metrics["macro_f1"], "map": metrics["map"], "ap_channels": metrics["ap_labels"]}
        if name in ("exact_cache", "safe_uint8_cache", "projected", "snapshot"):
            modes[name]["repair_rows_in_bundle"] = 0 if predictor.repair_ids is None else len(predictor.repair_ids)
            modes[name]["stored_mode"] = predictor.mode
        if fresh and name in DELIVERED.values():
            fname = next(f for f, mode in DELIVERED.items() if mode == name)
            modes[name]["fresh_numpy_scipy_cli_verified"] = check_fresh_cli(output / "targets" / str(graph.graph_id) / fname, logits)
    for name, stats in interleaved_timings(predictors).items():
        modes[name].update(stats)
    baseline_names = [name for name in ("exact_cache", "safe_uint8_cache")
                      if modes[name]["decision_changes"] == 0 and modes[name]["max_absolute_logit_error"] <= PROTOCOL["max_absolute_logit_error"]]
    best = min(baseline_names, key=lambda name: modes[name]["bytes"])
    selected, full, cache = modes["snapshot"], modes["full"], modes[best]
    saved_ms = full["predict_median_ms"] - selected["predict_median_ms"]
    map_loss = float(full["map"] - selected["map"])
    certificate = selected["decision_changes"] == 0 and selected["max_absolute_logit_error"] <= PROTOCOL["max_absolute_logit_error"]
    if not certificate:
        raise ValueError(f"{graph.graph_id}: delivered package violated the precommitted logits certificate")
    advantage = selected["bytes"] < cache["bytes"]
    comparison = {
        "best_independent_cache": best, "snapshot_method": manifest["snapshot_selected"],
        "snapshot_bytes_saved_vs_best_cache": cache["bytes"] - selected["bytes"],
        "snapshot_bytes_saved_fraction_vs_best_cache": 1 - selected["bytes"] / cache["bytes"],
        "snapshot_strictly_smaller_than_best_cache": advantage, "snapshot_map_loss_vs_full": map_loss,
        "snapshot_accuracy_criterion_met": map_loss <= PROTOCOL["max_per_target_map_loss"] and certificate,
        "snapshot_practical_size_and_accuracy_criteria_met": advantage and map_loss <= PROTOCOL["max_per_target_map_loss"],
        "snapshot_speedup_vs_full": full["predict_median_ms"] / selected["predict_median_ms"],
        "snapshot_speedup_vs_best_cache": cache["predict_median_ms"] / selected["predict_median_ms"],
        "compile_all_break_even_calls_vs_full_estimate": int(np.ceil(1000 * manifest["compile_all_seconds"] / saved_ms)) if saved_ms > 0 else None,
        "graph_bytes_saved_vs_csr": modes["graph_csr"]["bytes"] - modes["graph_auto"]["bytes"],
        "graph_bytes_saved_fraction_vs_csr": 1 - modes["graph_auto"]["bytes"] / modes["graph_csr"]["bytes"],
        "lossless_csr_delta_auto_verified": True,
    }
    print(f"Tissue {graph.graph_id}: {manifest['graph_codec']}, {manifest['snapshot_selected']}; "
          f"snapshot saves {comparison['snapshot_bytes_saved_vs_best_cache']} B vs {best}, mAP loss={map_loss:.6f}", flush=True)
    return {"graph_id": graph.graph_id, "nodes": len(labels), "undirected_edges": graph.adjacency.nnz // 2,
            "label_channels": labels.shape[1], "compile_all_seconds": manifest["compile_all_seconds"],
            "artifacts": manifest["artifacts"], "compiler_diagnostics": manifest, "modes": modes, "comparison": comparison}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/ppi-release"))
    parser.add_argument("--archive", type=Path, help="local copy of the pinned official PPI zip")
    parser.add_argument("--phase", choices=("all", "source", "targets"), default="all",
                        help="targets requires a completed source lock and no prior target artifacts")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == "targets":
        if not (args.output / "source_lock.json").is_file() or any((args.output / name).exists() for name in ("targets", "summary.json", "target_lock.json")):
            parser.error("target phase requires an unused output with a prior source lock")
    elif args.output.exists():
        parser.error("choose a fresh output directory to preserve existing releases")
    archive = args.archive or cached_archive()
    if args.phase != "targets":
        args.output.mkdir(parents=True)
        write_json(args.output / "protocol.json", PROTOCOL)
        fit_and_lock(args.output, archive)
    if args.phase == "source":
        return
    model, policy, receipt = load_locked(args.output)
    targets = load_ppi("test", archive)
    if [g.graph_id for g in targets] != PROTOCOL["target_ids"]:
        raise ValueError("target split differs from precommitted graph IDs")
    groups = compile_and_lock(args.output, targets, model, policy)
    evaluated = [score(args.output, graph, packages, manifest, model, i == 0)
                 for i, (graph, packages, manifest) in enumerate(groups)]
    write_json(args.output / "summary.json", {
        "protocol": PROTOCOL, "source_lock": receipt, "targets": evaluated,
        "both_graphs_strictly_smaller_lossless": all(g["comparison"]["graph_bytes_saved_vs_csr"] > 0 for g in evaluated),
        "both_snapshots_strictly_smaller_and_accuracy_criterion_met": all(g["comparison"]["snapshot_practical_size_and_accuracy_criteria_met"] for g in evaluated),
        "timing_scope": "one in-memory CPU process, exclude package I/O, initialization and output writes; break-even charges compilation of all comparison candidates",
        "environment": {"os": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__, "threads": 1},
    })


if __name__ == "__main__":
    main()
