"""Join split-level classification scores only after checking source IDs and the actual masks."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from graphcompress.benchmark_data import load_benchmark_graph
from .run_matched_galerkin import _read_json, _write_csv, _write_json


METRICS = ("test_accuracy", "test_macro_f1", "test_map")


def _split_seeds(root, dataset):
    graph = _read_json(root / dataset / "graph.json")
    if graph["dataset"] != dataset:
        raise ValueError(f"graph identity differs for {dataset}")
    splits = {s["split"]: (s["split_seed"], s["protocol"]) for s in graph["splits"]}
    if len(splits) != len(graph["splits"]) or len({s[0] for s in splits.values()}) != len(splits):
        raise ValueError(f"split IDs and seeds must be unique for {dataset}")
    return splits


def _check_masks(project, external, dataset, expected_splits):
    splits = _split_seeds(external, dataset)
    if splits != _split_seeds(project, dataset) or {s[0] for s in splits.values()} != set(expected_splits):
        raise ValueError(f"split IDs, seeds or protocols differ for {dataset}")
    required = {"source_node_ids"} | {f"split_{s}_{key}_mask" for s in splits
                                    for key in ("train", "validation", "test")}
    with np.load(project / dataset / "rows.npz", allow_pickle=False) as left, np.load(
        external / dataset / "rows.npz", allow_pickle=False
    ) as right:
        if set(left.files) != required or set(right.files) != required:
            raise ValueError(f"missing or unexpected stratified masks for {dataset}")
        for key in sorted(required):
            if not np.array_equal(left[key], right[key]):
                raise ValueError(f"different source IDs or masks: {dataset}/{key}")
    return {split: info[0] for split, info in splits.items()}


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _store(result, key, value):
    if key in result or not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"duplicate score or invalid fractional metric for {key}")
    result[key] = value


def _native_scores(external, cfg, split_seeds):
    scores = {}
    for row in _read_csv(external / "tables" / "table4_classification.csv"):
        if (row["study"] != "classification" or row["variant"] != "default"
                or row["method"] not in cfg["methods"] or row["metric"] not in METRICS):
            raise ValueError(f"unexpected external record: {row}")
        graph, split = row["dataset"], int(row["split"])
        key = (graph, int(row["seed"]), split_seeds[graph][split], row["method"], row["metric"])
        _store(scores, key, float(row["value"]))
    return scores


def audit_external(external):
    manifest = _read_json(external / "manifest.json")
    cfg = manifest["arguments"]
    if manifest["status"] != "complete" or cfg["wiki_split_protocol"] != "fresh-stratified":
        raise ValueError("expected a completed fresh-stratified run")
    details, split_seeds = {}, {}
    for dataset in cfg["datasets"]:
        graph = load_benchmark_graph(dataset, gnnbench_root=cfg["gnnbench_root"],
                                     wikics_file=cfg["wikics_file"], seeds=cfg["split_seeds"],
                                     wiki_split_protocol=cfg["wiki_split_protocol"])
        indexed = _split_seeds(external, dataset)
        if indexed != {s.index: (s.seed, s.protocol) for s in graph.splits}:
            raise ValueError(f"split metadata differs from the graph loader for {dataset}")
        split_seeds[dataset] = {s.index: s.seed for s in graph.splits}
        row_counts = {}
        with np.load(external / dataset / "rows.npz", allow_pickle=False) as rows:
            if not np.array_equal(graph.node_ids, rows["source_node_ids"]):
                raise ValueError(f"source node ordering differs for {dataset}")
            for split in graph.splits:
                for key in ("train_mask", "validation_mask", "test_mask"):
                    if not np.array_equal(rows[f"split_{split.index}_{key}"], np.flatnonzero(getattr(split, key))):
                        raise ValueError(f"incorrect row IDs: {dataset}, {split.seed}, {key}")
                train, val, test = split.train_mask, split.validation_mask, split.test_mask
                if (not np.all(train.astype(int) + val + test == 1)
                        or not np.all(np.bincount(graph.labels[train]) == 20)
                        or not np.all(np.bincount(graph.labels[val]) == 30)):
                    raise ValueError(f"expected exhaustive disjoint stratified masks: {dataset}/{split.seed}")
                row_counts[split.seed] = {"train": int(train.sum()), "validation": int(val.sum()), "test": int(test.sum())}
        overlaps = [np.count_nonzero(a.test_mask & b.test_mask) / np.count_nonzero(a.test_mask | b.test_mask)
                    for i, a in enumerate(graph.splits) for b in graph.splits[i + 1:]]
        details[dataset] = {"nodes": len(graph.node_ids), "splits": row_counts,
                            "test_jaccard_range_across_resplits": [min(overlaps), max(overlaps)] if overlaps else None}
    scores = _native_scores(external, cfg, split_seeds)
    rows = []
    for dataset in cfg["datasets"]:
        for seed in cfg["encoder_seeds"]:
            for method in cfg["methods"]:
                for split, split_seed in split_seeds[dataset].items():
                    values = {metric: scores[(dataset, seed, split_seed, method, metric)] for metric in METRICS}
                    rows.append({"dataset": dataset, "seed": seed, "split": split, "split_seed": split_seed,
                                 "method": method, **values})
    if len(rows) * len(METRICS) != len(scores):
        raise ValueError("unexpected metric observations outside the configured run grid")
    _write_csv(external / "classification.csv", rows)
    _write_json(external / "split_audit.json", {"status": "complete", "scope": "saved row IDs and masks compared elementwise to local source and graph-loader resplits",
                                               "split_scores": len(rows), "metrics_per_score": len(METRICS), "datasets": details})
    return rows


def pair_results(project, external, methods):
    left_manifest, right_manifest = (_read_json(root / "manifest.json") for root in (project, external))
    if any(m["status"] != "complete" for m in (left_manifest, right_manifest)):
        raise ValueError("complete both experiments before constructing paired results")
    cfg, other = left_manifest["arguments"], right_manifest["arguments"]
    if (any(set(cfg[key]) != set(other[key]) for key in ("datasets", "encoder_seeds", "split_seeds"))
            or cfg["wiki_split_protocol"] != other["wiki_split_protocol"]
            or cfg["wiki_split_protocol"] != "fresh-stratified"):
        raise ValueError("incompatible graph or split configuration")
    datasets, seeds = cfg["datasets"], cfg["encoder_seeds"]
    peers = other["methods"]
    multiscale = "fusions" in left_manifest
    if multiscale:
        available = {f"{rep}/{fusion}" for rep in left_manifest["representations"] for fusion in left_manifest["fusions"]}
        metrics = left_manifest["metrics"]
        if (other.get("baseline_probe") != "unit-ridge" or cfg.get("baseline_probe") != "unit-ridge"
                or left_manifest["ridge_penalty"] != 0.1 or set(peers) != {"hpool-local", "dgi"}
                or set(metrics) != {"test_accuracy", "test_macro_f1"}):
            raise ValueError("incompatible multiscale ridge protocol")
    else:
        available, metrics = set(left_manifest["methods"]), METRICS
        if (set(peers) != {"hpool-local", "gcn", "dgi"} or cfg["probe_epochs"] != other["probe_epochs"]
                or other.get("baseline_probe", "adam-calibrated") != "adam-calibrated"):
            raise ValueError("incompatible Adam-probe run or baseline methods")
    if set(methods) - available or len(set(methods)) != len(methods):
        raise ValueError("project methods must be present and distinct")
    split_seeds = {dataset: _check_masks(project, external, dataset, cfg["split_seeds"]) for dataset in datasets}
    baselines = _native_scores(external, other, split_seeds)
    projects, widths = {}, {}
    for row in _read_csv(project / "classification.csv"):
        method = f'{row["representation"]}/{row["fusion"]}' if multiscale else row["method"]
        if method not in methods:
            continue
        graph, seed = row["dataset"], int(row["seed"])
        split_seed = split_seeds[graph][int(row["split"])]
        if split_seed != int(row["split_seed"]):
            raise ValueError(f"CSV and mask split seeds differ for {graph}, {seed}, {method}")
        block = (graph, seed, method)
        if multiscale:
            width = int(row["embedding_width"])
            if widths.setdefault(block, width) != width:
                raise ValueError(f"embedding width differs across splits for {block}")
        elif block not in widths:
            widths[block] = _read_json(project / graph / f"seed-{seed}" / f"{method}.result.json")["embedding_width"]
        for metric in metrics:
            _store(projects, (graph, seed, split_seed, method, metric), float(row[metric]))
    count = len(datasets) * len(seeds) * len(cfg["split_seeds"])
    if len(baselines) != count * len(peers) * len(METRICS) or len(projects) != count * len(methods) * len(metrics):
        raise ValueError("unexpected number of unique metric observations")
    pairs, summary = [], []
    for dataset in datasets:
        for method in methods:
            for peer in peers:
                for metric in metrics:
                    values, references, seed_means = [], [], []
                    wins = ties = 0
                    for seed in seeds:
                        deltas = []
                        for split, split_seed in sorted(split_seeds[dataset].items()):
                            key = (dataset, seed, split_seed)
                            value = projects[(*key, method, metric)]
                            reference = baselines[(*key, peer, metric)]
                            difference = value - reference
                            values.append(value)
                            references.append(reference)
                            deltas.append(difference)
                            wins += int(difference > 0)
                            ties += int(difference == 0)
                            pairs.append({"dataset": dataset, "seed": seed, "split": split,
                                          "split_seed": split_seed, "method": method, "baseline": peer,
                                          "project_width": widths[(dataset, seed, method)],
                                          "baseline_hidden_width": other["dim"], "metric": metric,
                                          "project": value, "reference": reference, "difference": difference})
                        seed_means.append(mean(deltas))
                    summary.append({"dataset": dataset, "method": method, "baseline": peer, "metric": metric,
                                    "pairs": len(values), "project_mean": mean(values),
                                    "reference_mean": mean(references), "mean_difference": mean(seed_means),
                                    "min_seed_mean_difference": min(seed_means), "max_seed_mean_difference": max(seed_means),
                                    "positive_pairs": wins, "tied_pairs": ties})
    _write_csv(external / "paired_project.csv", pairs)
    _write_csv(external / "paired_project_summary.csv", summary)
    primary = []
    strongest = []
    for method in methods:
        deltas = []
        for dataset in datasets:
            rows = [row for row in summary if row["method"] == method and row["dataset"] == dataset
                    and row["metric"] == "test_accuracy"]
            best = max(rows, key=lambda row: row["reference_mean"])
            deltas.append(best["mean_difference"])
            primary.append({"dataset": dataset, "method": method, "baseline": best["baseline"],
                            "mean_project_accuracy": best["project_mean"], "mean_baseline_accuracy": best["reference_mean"],
                            "accuracy_difference": best["mean_difference"], "positive_pairs": best["positive_pairs"],
                            "tied_pairs": best["tied_pairs"], "pairs": best["pairs"]})
        if len(deltas) > 1:
            leave_one_out = [mean(deltas[:i] + deltas[i+1:]) for i in range(len(deltas))]
        else:
            leave_one_out = []
        strongest.append({"method": method, "positive_graphs": sum(delta > 0 for delta in deltas),
                          "graphs": len(deltas), "equal_graph_accuracy_difference": mean(deltas),
                          "min_omitting_one_graph": min(leave_one_out, default=None),
                          "max_omitting_one_graph": max(leave_one_out, default=None)})
    _write_csv(external / "highest_external_accuracy_by_graph.csv", primary)
    _write_csv(external / "highest_external_accuracy_macro.csv", strongest)
    macro = []
    for method in methods:
        for peer in peers:
            for metric in metrics:
                graphs = [row for row in summary if row["method"] == method
                          and row["baseline"] == peer and row["metric"] == metric]
                if len(graphs) != len(datasets):
                    raise ValueError("incomplete dataset-level external comparison")
                macro.append({"method": method, "baseline": peer, "metric": metric,
                              "graphs": len(graphs), "positive_graphs": sum(row["mean_difference"] > 0 for row in graphs),
                              "equal_graph_mean": mean(row["project_mean"] for row in graphs),
                              "equal_graph_baseline": mean(row["reference_mean"] for row in graphs),
                              "equal_graph_difference": mean(row["mean_difference"] for row in graphs),
                              "min_graph_difference": min(row["mean_difference"] for row in graphs),
                              "max_graph_difference": max(row["mean_difference"] for row in graphs)})
    _write_csv(external / "paired_project_macro.csv", macro)
    _write_json(external / "paired_project_mask_audit.json", {
        "verified_dimensions": ["dataset", "source_node_ids", "split_seed", "train_rows", "validation_rows", "test_rows"],
        "datasets": datasets, "encoder_seeds": seeds, "split_seeds_by_graph": split_seeds,
        "method_manifest": str(project / "manifest.json"), "baseline_manifest": str(external / "manifest.json"),
        "project_methods": methods, "compared_methods": peers, "metrics": list(metrics), "metric_pairs": len(pairs),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="matched Galerkin or multiscale classification run")
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", help="Galerkin method names or multiscale representation/fusion pairs")
    args = parser.parse_args()
    if (args.project is None) != (args.methods is None):
        parser.error("supply both --project and --methods for paired results")
    audit_external(args.external)
    if args.project is not None:
        pair_results(args.project, args.external, args.methods)


if __name__ == "__main__":
    main()
