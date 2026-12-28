"""Run the five single-factor graph-compression sensitivity sweeps in the paper."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from graphcompress.anchor_interpolation import fit_anchor_lift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.diffusion_readout import READOUTS
from graphcompress.representation_budget import _FullAttributeFidelity
from graphcompress.representation_graph import RepresentativeHierarchy
from experiments.representation_plan import DATASETS


SWEEPS = {
    "node_retention": (0.65, 0.80, 0.95),
    "feature_retention": (0.60, 0.75, 0.95),
    "projection_width": (8, 16, 32, 64),
    "readout_views": (1, 2, 3),
    "contrast_strength": (0.0, 0.25),
}
BASE_NODE_RATE = 0.80
BASE_FEATURE_RATE = 0.75
BASE_WIDTH = 16


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _evaluate(graph, quotient, seed, fidelity):
    started = perf_counter()
    lift = fit_anchor_lift(
        graph.adjacency, graph.features, quotient.partition.owner,
        quotient.partition.centers, quotient.columns, seed=seed,
        compact_adjacency=quotient.adjacency, compact_features=quotient.features,
        sketch_dim=128, readout_dim=128, fit_objective="raw_sse")
    fit_seconds = perf_counter() - started
    started = perf_counter()
    errors = fidelity.errors(quotient, lift)
    evaluate_seconds = perf_counter() - started
    return errors, lift, fit_seconds, evaluate_seconds


def _row(dataset, seed, parameter, value, quotient, errors, fit_seconds, evaluate_seconds):
    selected = list(READOUTS[:int(value)]) if parameter == "readout_views" else list(READOUTS)
    values = [errors[name] for name in selected]
    return {
        "dataset": dataset, "seed": seed, "parameter": parameter, "value": value,
        "node_retention_requested": (value if parameter == "node_retention" else BASE_NODE_RATE),
        "feature_retention_requested": (value if parameter == "feature_retention" else BASE_FEATURE_RATE),
        "projection_width": (value if parameter == "projection_width" else BASE_WIDTH),
        "readout_views": selected,
        "contrast_strength": (value if parameter == "contrast_strength" else 0.0),
        "representative_count": len(quotient.partition.centers),
        "representative_fraction": len(quotient.partition.centers) / graph_n(dataset),
        "feature_count": len(quotient.columns),
        "mean_readout_rrmse": float(np.mean(values)),
        "readout_rrmse": {name: errors[name] for name in selected},
        "decoder_fit_seconds": fit_seconds, "fidelity_seconds": evaluate_seconds,
    }


_NODE_COUNTS = {}


def graph_n(dataset):
    return _NODE_COUNTS[dataset]


def _run_graph(graph, seed, args):
    _NODE_COUNTS[graph.name] = graph.features.shape[0]
    rows = []
    fidelity = _FullAttributeFidelity(graph.adjacency, graph.features, dim=128, seed=seed)

    configs = [
        ("node_retention", BASE_WIDTH, (0.65, 0.80, 0.95), (BASE_FEATURE_RATE,), (0.0,)),
        ("feature_retention", BASE_WIDTH, (BASE_NODE_RATE,), (0.60, 0.75, 0.95), (0.0,)),
    ]
    for parameter, width, node_rates, feature_rates, strengths in configs:
        tree = RepresentativeHierarchy(
            graph.adjacency, graph.features, node_rates, seed,
            merge_objective="multiview", column_objective="multiview_readout",
            multiview_width=width, multiview_readout_dim=128, feedback_rounds=0)
        for node_rate in node_rates:
            for feature_rate in feature_rates:
                if parameter == "node_retention" and feature_rate != BASE_FEATURE_RATE:
                    continue
                if parameter == "feature_retention" and node_rate != BASE_NODE_RATE:
                    continue
                quotient = tree.variants(node_rate, feature_rate, strengths)[0.0]
                errors, lift, fit_s, eval_s = _evaluate(graph, quotient, seed, fidelity)
                value = node_rate if parameter == "node_retention" else feature_rate
                rows.append(_row(graph.name, seed, parameter, value, quotient, errors, fit_s, eval_s))
                del quotient, lift

    for width in SWEEPS["projection_width"]:
        tree = RepresentativeHierarchy(
            graph.adjacency, graph.features, (BASE_NODE_RATE,), seed,
            merge_objective="multiview", column_objective="multiview_readout",
            multiview_width=width, multiview_readout_dim=128, feedback_rounds=0)
        quotient = tree.variants(BASE_NODE_RATE, BASE_FEATURE_RATE, (0.0,))[0.0]
        errors, lift, fit_s, eval_s = _evaluate(graph, quotient, seed, fidelity)
        rows.append(_row(graph.name, seed, "projection_width", width, quotient, errors, fit_s, eval_s))
        del quotient, lift, tree

    tree = RepresentativeHierarchy(
        graph.adjacency, graph.features, (BASE_NODE_RATE,), seed,
        merge_objective="multiview", column_objective="multiview_readout",
        multiview_width=BASE_WIDTH, multiview_readout_dim=128, feedback_rounds=0)
    for strength in SWEEPS["contrast_strength"]:
        quotient = tree.variants(BASE_NODE_RATE, BASE_FEATURE_RATE, (strength,))[strength]
        errors, lift, fit_s, eval_s = _evaluate(graph, quotient, seed, fidelity)
        rows.append(_row(graph.name, seed, "contrast_strength", strength, quotient, errors, fit_s, eval_s))
        del quotient, lift
    quotient = tree.variants(BASE_NODE_RATE, BASE_FEATURE_RATE, (0.0,))[0.0]
    errors, lift, fit_s, eval_s = _evaluate(graph, quotient, seed, fidelity)
    for count in SWEEPS["readout_views"]:
        rows.append(_row(graph.name, seed, "readout_views", count, quotient, errors, fit_s, eval_s))

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=(3, 4, 5))
    parser.add_argument("--split-seeds", nargs="+", type=int, default=tuple(range(30, 40)))
    parser.add_argument("--wiki-split-protocol", choices=("official", "fresh-stratified"), default="official")
    parser.add_argument("--wiki-splits", nargs="+", type=int, choices=range(20), default=tuple(range(20)))
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds):
        parser.error("datasets and seeds must be unique")
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable, "arguments": {k: str(v) if isinstance(v, Path) else v
                                                    for k, v in vars(args).items()},
        "protocol": "Each sweep varies one named parameter while holding the other settings fixed. "
                    "The outcome is full-attribute decoded readout RRMSE; lower is better. "
                    "Readout-view count reports the mean RRMSE across the first k of raw_sgc2, raw_sgc4, raw_sign. "
                    "No labels are used. Requested retention rates can differ from achieved integer counts.",
        "base_settings": {"node_retention": BASE_NODE_RATE, "feature_retention": BASE_FEATURE_RATE,
                          "projection_width": BASE_WIDTH, "readout_dim": 128,
                          "merge_objective": "multiview", "column_objective": "multiview_readout",
                          "decoder": "two-anchor, raw_sse fit", "contrast_strength": 0.0,
                          "seed_control": "encoder seed plus fit_anchor_lift stream 91873"},
        "sweeps": SWEEPS, "completed_graph_seeds": []}
    _json(args.output / "manifest.json", manifest)
    csv_path = args.output / "conditions.csv"
    fields = ["dataset", "seed", "parameter", "value", "node_retention_requested",
              "feature_retention_requested", "projection_width", "readout_views", "contrast_strength",
              "representative_count", "representative_fraction", "feature_count",
              "mean_readout_rrmse", "readout_rrmse", "decoder_fit_seconds", "fidelity_seconds"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        stream.flush()
        try:
            with threadpool_limits(limits=args.cpu_threads):
                for dataset in args.datasets:
                    graph = load_benchmark_graph(
                        dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file,
                        seeds=args.split_seeds, wiki_split_protocol=args.wiki_split_protocol)
                    if dataset == "wikics" and not set(args.wiki_splits).issubset(
                            {split.index for split in graph.splits}):
                        raise ValueError("requested WikiCS official split IDs are unavailable")
                    for seed in args.seeds:
                        started = perf_counter()
                        rows = _run_graph(graph, seed, args)
                        for row in rows:
                            writer.writerow({**row, "readout_views": ";".join(row["readout_views"]),
                                             "readout_rrmse": json.dumps(row["readout_rrmse"],
                                                                           sort_keys=True)})
                        stream.flush()
                        manifest["completed_graph_seeds"].append({"dataset": dataset, "seed": seed,
                                                                   "rows": len(rows),
                                                                   "seconds": perf_counter() - started})
                        _json(args.output / "manifest.json", manifest)
                        print(f"completed {dataset} seed {seed}: {len(rows)} conditions", flush=True)
            manifest["status"] = "complete"
        except BaseException as exc:
            manifest.update(status="interrupted", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
            _json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
