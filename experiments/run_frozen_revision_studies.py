"""Paired structure/attribute, readout and calibration ablations on frozen quotients."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from graphcompress.anchor_interpolation import AnchorLift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.diffusion_readout import READOUTS, diffusion_readouts
from graphcompress.representation_budget import validate_budget_metadata
from .frozen_calibration import calibrate_logits
from .representation_eval import fit_linear_probe, score_nodes
from .representation_plan import DATASETS
from .run_frozen_revision import load_representation_input
from .run_representation_study import _json, _save_splits
from .study_reporting import StudyReport


BUDGETS = ("adaptive", "all_columns", "identity")
PROTOCOL = "paired-calibrated-and-plain-diffusion-v1"


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _fit_views(graph, split, views, seed, device, epochs):
    train, validation, test = (np.flatnonzero(mask) for mask in
                               (split.train_mask, split.validation_mask, split.test_mask))
    stopping = np.flatnonzero(split.stopping_mask) if split.stopping_mask is not None else None
    fitted, adjusted_logits, plain_logits = {}, {}, {}
    for name in READOUTS:
        logits, probe = fit_linear_probe(
            views[name], train, graph.labels[train], num_classes=int(graph.labels[train].max()) + 1,
            stop_rows=stopping, stop_labels=graph.labels[stopping] if stopping is not None else None,
            epochs=epochs, seed=seed, device=device)
        plain_logits[name] = logits
        plain_accuracy = float(np.mean(logits[validation].argmax(1) == graph.labels[validation]))
        if stopping is None:
            logits, calibration = calibrate_logits(logits, train, graph.labels[train],
                                                   validation, graph.labels[validation])
            selection_score = calibration["selected_validation_score"]
        else:
            calibration = {"selection": "official split validation accuracy"}
            selection_score = plain_accuracy
        adjusted_logits[name] = logits
        fitted[name] = {
            "probe": probe, "calibration": calibration, "selection_score": selection_score,
            "validation_accuracy": float(np.mean(logits[validation].argmax(1) == graph.labels[validation])),
            "uncalibrated_validation_accuracy": plain_accuracy,
        }
    # Both heads/readouts are locked on the split's validation mask before scoring any test node.
    def pick(key):
        return max(READOUTS, key=lambda name: (fitted[name][key], -views[name].shape[1]))
    chosen, plain_chosen = pick("selection_score"), pick("uncalibrated_validation_accuracy")
    for name in READOUTS:
        fitted[name]["test_metrics"] = score_nodes(adjusted_logits[name], test, graph.labels[test])
    return {"split": split.index, "selected_readout": chosen,
            "selection_metric": fitted[chosen]["calibration"]["selection"],
            "views": fitted, "uncalibrated_selected_readout": plain_chosen,
            "uncalibrated_test_metrics": score_nodes(plain_logits[plain_chosen], test, graph.labels[test])}


def _record(report, dataset, seed, budget, result):
    for item in result["splits"]:
        split, fitted = item["split"], item["views"]
        chosen = fitted[item["selected_readout"]]
        if budget in {"adaptive", "identity"}:
            method = "project" if budget == "adaptive" else "full-diffusion"
            for metric in ("accuracy", "macro_f1", "map"):
                report.record("classification", dataset, method, "default", seed, split,
                              "test_" + metric, chosen["test_metrics"][metric])
        report.record("pooling", dataset, "project", budget, seed, split,
                      "test_accuracy", chosen["test_metrics"]["accuracy"])
        report.record("ablation", dataset, "project", {"adaptive": "full", "all_columns": "all_columns",
                      "identity": "identity"}[budget], seed, split, "test_accuracy", chosen["test_metrics"]["accuracy"])
        if budget == "adaptive":
            for name, details in fitted.items():
                report.record("ablation", dataset, "project", name, seed, split,
                              "test_accuracy", details["test_metrics"]["accuracy"])
                report.record("sensitivity", dataset, "project", name, seed, split,
                              "validation_accuracy", details["validation_accuracy"])
            report.record("sensitivity", dataset, "project", "default", seed, split,
                          "validation_accuracy", chosen["validation_accuracy"])
            report.record("ablation", dataset, "project", "no_prior_calibration", seed, split,
                          "test_accuracy", item["uncalibrated_test_metrics"]["accuracy"])
    for metric, value in result["timing"].items():
        if metric not in {"split_count", "probe_epochs"}:
            report.record("efficiency", dataset, "full-diffusion" if budget == "identity" else "project",
                          "default" if budget == "identity" else budget, seed, None, metric, value)


def _metadata(args, dataset, seed):
    sources = {}
    for budget, root in (("adaptive", args.budget_root), ("all_columns", args.all_columns_root)):
        folder = root / dataset / f"seed-{seed}" / f"budget-{budget}"
        meta = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
        validate_budget_metadata(meta, expected_readout_dim=args.dim,
                                 expected_merge_objective=args.merge_objective,
                                 expected_column_objective=args.column_objective,
                                 expected_feedback_rounds=args.feedback_rounds)
        if (meta["policy"] != budget or meta["tolerance"] != args.tolerance
                or meta["multiview_width"] != args.multiview_width):
            raise ValueError(f"{folder}: budget protocol differs from the requested settings")
        sources[budget] = (folder, meta)
    a, b = sources["adaptive"][1], sources["all_columns"][1]
    if (a["selection_protocol"] != b["selection_protocol"] or a["selection_objective"] != b["selection_objective"]
            or a["candidates"][0] != b["candidates"][0]):
        raise ValueError(f"{dataset}/seed-{seed}: budget controls do not share a common full reference and protocol")
    return sources


def _evaluate(args, graph, splits, seed, budget, sources, device):
    reference = sources["adaptive"][1]["candidates"][0]
    load_start = perf_counter()
    lift = None
    if budget == "identity":
        adjacency, features, selected, offline_seconds = graph.adjacency, graph.features, reference, 0.
    else:
        folder, metadata = sources[budget]
        adjacency, features, owner, selected = load_representation_input(
            folder, graph, expected_readout_dim=args.dim, expected_merge_objective=args.merge_objective,
            expected_column_objective=args.column_objective, expected_feedback_rounds=args.feedback_rounds)
        if metadata["selected_index"] != 0:
            lift = AnchorLift.load(folder / "lift.npz", owner)
        if budget == "all_columns" and features.shape[1] != graph.features.shape[1]:
            raise ValueError(f"{folder}: the all-column control dropped columns")
        offline_seconds = metadata.get("seconds")
    load_seconds = perf_counter() - load_start
    start = perf_counter()
    views = diffusion_readouts(adjacency, features, dim=args.dim, seed=seed)
    diffusion_seconds = perf_counter() - start
    start = perf_counter()
    if lift is not None:
        views = lift.apply(views)
    lift_seconds = perf_counter() - start
    if device.type == "cuda":
        _synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    split_results = [_fit_views(graph, split, views, seed, device, args.probe_epochs) for split in splits]
    _synchronize(device)
    probe_seconds = perf_counter() - start
    array_bytes = selected["payload_bytes"] + (lift.nbytes if lift is not None else 0)
    timing = {"cached_input_load_seconds": load_seconds, "diffusion_seconds": diffusion_seconds,
              "all_node_lift_seconds": lift_seconds, "linear_probe_and_calibration_seconds": probe_seconds,
              "frozen_views_bytes": sum(view.nbytes for view in views.values()),
              "offline_budget_seconds": offline_seconds, "split_count": len(splits), "probe_epochs": args.probe_epochs,
              "end_to_end_including_budget_seconds": (None if offline_seconds is None else offline_seconds +
                  load_seconds + diffusion_seconds + lift_seconds + probe_seconds),
              "input_payload_ratio": array_bytes / reference["payload_bytes"],
              "input_array_bytes": array_bytes, "serialized_file_bytes": selected["actual_total_input_file_bytes"],
              "serialized_file_ratio": selected["actual_file_ratio"],
              "peak_cuda_probe_allocated_bytes": (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)}
    return {"dataset": graph.name, "seed": seed, "condition": budget, "budget": selected, "timing": timing,
            "splits": split_results, "view_policy": "validation-selected among raw_sgc2, raw_sgc4, and raw_sign"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS[:3])
    parser.add_argument("--budget-root", type=Path, default=Path("runs/representation-budget-two-anchor-v2"))
    parser.add_argument("--all-columns-root", type=Path, default=Path("runs/representation-budget-two-anchor-all-columns-v2"))
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--encoder-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split-seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--wiki-splits", type=int, nargs="+", choices=range(20), default=list(range(20)))
    parser.add_argument("--wiki-split-protocol", choices=("official", "fresh-stratified"), default="official")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--merge-objective", choices=("spatial", "multiview"), default="multiview")
    parser.add_argument("--column-objective", choices=("raw_sse", "multiview_readout"), default="multiview_readout")
    parser.add_argument("--feedback-rounds", type=int, default=1)
    parser.add_argument("--multiview-width", type=int, default=16)
    parser.add_argument("--tolerance", type=float, default=.35)
    parser.add_argument("--probe-epochs", type=int, default=300)
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for values in (args.datasets, args.encoder_seeds, args.split_seeds, args.wiki_splits):
        if len(values) != len(set(values)):
            parser.error("datasets, seeds and WikiCS split IDs must be distinct")
    if (min(args.dim, args.probe_epochs, args.multiview_width, args.cpu_threads) < 1 or args.feedback_rounds < 0
            or min(*args.encoder_seeds, *args.split_seeds) < 0 or not np.isfinite(args.tolerance) or args.tolerance < 0):
        parser.error("invalid dimension, epochs, threads, seed, feedback rounds or tolerance")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
    settings = json.loads(json.dumps(settings))
    path = args.output / "manifest.json"
    if args.resume:
        previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if previous.get("arguments") != settings or previous.get("protocol_id") != PROTOCOL:
            parser.error("resume requires a manifest with matching arguments and protocol")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest = {"status": "running", "arguments": settings, "protocol_id": PROTOCOL,
                "python": sys.executable, "torch": torch.__version__,
                "protocol": "Each budget uses the same frozen readouts, probe and split masks. Stratified masks use "
                "train/validation-only prior calibration with unlabeled predictions. Validation locks both readout choices "
                "before any test scores are computed. Each budget independently selects its feasible node count. "
                "The all-column control compares policies and may differ in both nodes and achieved bytes. "
                "Preparation times come from the original budget search. Other times were measured under concurrent load.",
                "completed_datasets": [], "completed_conditions": []}
    _json(path, manifest)
    report = StudyReport(args.output / "tables")
    torch.set_num_threads(args.cpu_threads)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file,
                                             seeds=args.split_seeds, wiki_split_protocol=args.wiki_split_protocol)
                splits = [s for s in graph.splits if dataset != "wikics" or s.index in args.wiki_splits]
                folder = args.output / dataset
                folder.mkdir(exist_ok=True)
                _save_splits(folder, graph, splits)
                for seed in args.encoder_seeds:
                    sources = _metadata(args, dataset, seed)
                    for budget in BUDGETS:
                        target = folder / f"seed-{seed}" / budget / "readouts.json"
                        target.parent.mkdir(exist_ok=True, parents=True)
                        if args.resume and target.is_file():
                            result = json.loads(target.read_text(encoding="utf-8"))
                        else:
                            result = _evaluate(args, graph, splits, seed, budget, sources, device)
                            _json(target, result)
                        _record(report, dataset, seed, budget, result)
                        manifest["completed_conditions"].append([dataset, seed, budget])
                        _json(path, manifest)
                        print(f"{dataset} seed {seed} {budget}: {len(splits)} splits, "
                              f"file ratio {result['timing']['serialized_file_ratio']:.3f}", flush=True)
                    report.save()
                manifest["completed_datasets"].append(dataset)
                _json(path, manifest)
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="interrupted", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        _json(path, manifest)
        report.save()


if __name__ == "__main__":
    main()
