"""Assemble current five-graph frozen-view results with matched archived baselines.

Baselines use embeddings fitted on the same original transductive graphs. Their
clustering and retrieval results do not depend on which classification masks
were selected. The current project, hard-owner and full-graph controls are
recomputed from the v7 budgets and selected custom WikiCS protocol.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .representation_plan import DATASETS
from .study_reporting import StudyReport

BASELINES = ("features", "svd", "spectral", "dgi", "grace-block", "hpool-local")
METRICS = {"clustering": ("nmi", "homogeneity"),
           "retrieval": ("sim_at_5", "sim_at_10")}
EXPECTED_SEEDS = (0, 1, 2)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_manifest(root, *, small):
    manifest = read_json(root / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError(f"reference run is not complete: {root}")
    if small:
        arguments = manifest["arguments"]
        configured_datasets = set(arguments["datasets"])
        methods = set(arguments["methods"])
        epochs, dimension, negatives = (arguments["epochs"], arguments["dim"],
                                        arguments["negatives"])
        if not {"clustering", "retrieval"}.issubset(arguments["studies"]):
            raise ValueError(f"reference run lacks downstream studies: {root}")
    else:
        arguments = manifest["source_arguments"]
        configured_datasets = set(arguments["datasets"])
        methods = set(arguments["methods"])
        studies = set(manifest.get("studies", ()))
        if not {"clustering", "retrieval"}.issubset(studies):
            raise ValueError(f"reference run lacks downstream studies: {root}")
        epochs, dimension, negatives = (arguments["epochs"], arguments["dim"],
                                        arguments["negatives"])
    if not set(BASELINES).issubset(methods):
        raise ValueError(f"reference run omits a requested baseline: {root}")
    if (epochs, dimension, negatives) != (100, 128, 256):
        raise ValueError(f"reference encoder settings differ from the current plan: {root}")
    if tuple(arguments["encoder_seeds"]) != EXPECTED_SEEDS:
        raise ValueError(f"reference encoder seeds differ from the current plan: {root}")
    expected_datasets = set(DATASETS[:3] if small else DATASETS[3:])
    if configured_datasets != expected_datasets:
        raise ValueError(f"reference dataset set is incompatible: {root}")
    return manifest


def check_graph_rows(source, current, dataset):
    source_graph = read_json(source / dataset / "graph.json")
    current_graph = read_json(current / dataset / "graph.json")
    if any(source_graph[key] != current_graph[key] for key in ("nodes", "features")):
        raise ValueError(f"the graph dimensions differ for {dataset}")
    source_rows, current_rows = source / dataset / "rows.npz", current / dataset / "rows.npz"
    if source_rows.is_file() and current_rows.is_file():
        with np.load(source_rows, allow_pickle=False) as left, np.load(current_rows, allow_pickle=False) as right:
            if not np.array_equal(left["source_node_ids"], right["source_node_ids"]):
                raise ValueError(f"source node identifiers differ for {dataset}")
    return {"nodes": current_graph["nodes"], "features": current_graph["features"],
            "source_node_ids_match": source_rows.is_file() and current_rows.is_file()}


def append_baselines(report, root, datasets):
    for study, metrics in METRICS.items():
        source_rows = read_rows(root / "tables" / f"table5_clustering.csv" if study == "clustering"
                                else root / "tables" / "table6_retrieval.csv")
        for dataset in datasets:
            for method in BASELINES:
                selected = [row for row in source_rows
                            if row["dataset"] == dataset and row["method"] == method
                            and row["variant"] == "default" and row["metric"] in metrics]
                expected = len(EXPECTED_SEEDS) * len(metrics)
                if len(selected) != expected:
                    raise ValueError(f"incomplete {study} reference rows for {dataset}/{method}: "
                                     f"expected {expected}, found {len(selected)}")
                for row in selected:
                    seed = int(row["seed"])
                    if seed not in EXPECTED_SEEDS or row["split"]:
                        raise ValueError(f"unexpected seed or split in {dataset}/{method}")
                    report.record(study, dataset, method, "raw_sign", seed, None,
                                  row["metric"], float(row["value"]))


def append_current_controls(report, current):
    for study, metrics in METRICS.items():
        source_rows = read_rows(current / "tables" / f"table5_clustering.csv" if study == "clustering"
                                else current / "tables" / f"table6_retrieval.csv")
        for dataset in DATASETS:
            for method in ("project", "hard-lift", "full-diffusion"):
                selected = [row for row in source_rows
                            if row["dataset"] == dataset and row["method"] == method
                            and row["variant"] == "raw_sign" and row["metric"] in metrics]
                expected = len(EXPECTED_SEEDS) * len(metrics)
                if len(selected) != expected:
                    raise ValueError(f"incomplete current {study} rows for {dataset}/{method}: "
                                     f"expected {expected}, found {len(selected)}")
                for row in selected:
                    seed = int(row["seed"])
                    if seed not in EXPECTED_SEEDS or row["split"]:
                        raise ValueError(f"unexpected seed or split in {dataset}/{method}")
                    report.record(study, dataset, method, "raw_sign", seed, None,
                                  row["metric"], float(row["value"]))


def write_effect_counts(report_folder):
    source = report_folder / "paired_differences.csv"
    output = report_folder / "geometry_paired_effects.csv"
    fields = ("study", "dataset", "metric", "comparison", "seeds", "project_wins",
              "ties", "project_losses", "mean_project_difference", "median_project_difference")
    rows = []
    for row in read_rows(source):
        if (row["left_method"] != "project" or row["metric"] not in
                {"nmi", "homogeneity", "sim_at_5", "sim_at_10"}):
            continue
        difference = float(row["difference"])
        rows.append({"study": row["study"], "dataset": row["dataset"], "metric": row["metric"],
                     "comparison": row["right_method"], "_seed": int(row["seed"]),
                     "_difference": difference})
    grouped = {}
    for row in rows:
        key = row["study"], row["dataset"], row["metric"], row["comparison"]
        grouped.setdefault(key, []).append(row)
    output_rows = []
    for (study, dataset, metric, comparison), group in sorted(grouped.items()):
        differences = [row["_difference"] for row in group]
        output_rows.append({"study": study, "dataset": dataset, "metric": metric,
                            "comparison": comparison, "seeds": len(differences),
                            "project_wins": sum(value > 0 for value in differences),
                            "ties": sum(value == 0 for value in differences),
                            "project_losses": sum(value < 0 for value in differences),
                            "mean_project_difference": float(np.mean(differences)),
                            "median_project_difference": float(np.median(differences))})
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default=Path("runs/paper-fivegraph-v7/anchor-control"))
    parser.add_argument("--small-reference", type=Path, default=Path("runs/representation-other-small"))
    parser.add_argument("--large-reference", type=Path, default=Path("runs/coauthor-reference-matched-v2"))
    parser.add_argument("--output", type=Path, default=Path("runs/paper-fivegraph-v7/geometry-comparisons"))
    args = parser.parse_args()
    current_manifest = read_json(args.current / "manifest.json")
    if current_manifest.get("status") != "complete":
        parser.error("the v7 anchor-control run must finish before results can be assembled")
    arguments = current_manifest["arguments"]
    if (set(arguments["datasets"]) != set(DATASETS)
            or tuple(arguments["encoder_seeds"]) != EXPECTED_SEEDS
            or arguments["dim"] != 128 or arguments.get("kmeans_repeats", 10) != 10
            or arguments.get("retrieval_block", 256) != 256):
        parser.error("v7 control settings do not match the five-graph comparison protocol")
    small = check_manifest(args.small_reference, small=True)
    large = check_manifest(args.large_reference, small=False)
    graph_dimensions = {}
    for dataset in DATASETS:
        source = args.small_reference if dataset in DATASETS[:3] else args.large_reference
        graph_dimensions[dataset] = check_graph_rows(source, args.current, dataset)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"output directory must be empty: {args.output}")
    report = StudyReport(args.output / "tables")
    append_baselines(report, args.small_reference, DATASETS[:3])
    append_baselines(report, args.large_reference, DATASETS[3:])
    append_current_controls(report, args.current)
    report.save()
    write_effect_counts(args.output / "tables")
    manifest = {
        "status": "complete",
        "protocol": "Five-graph frozen representation comparison. The six baseline embeddings "
                    "are reused from completed 100-epoch runs with the same seeds and 128 dimensions. "
                    "Project, hard-owner and full-diffusion raw_sign values come from the completed "
                    "v7 budget and anchor-control study. WikiCS baseline encoders are split-independent, "
                    "while the current v7 run records fresh stratified masks.",
        "baseline_methods": list(BASELINES),
        "project_controls": ["project", "hard-lift", "full-diffusion"],
        "encoder_seeds": list(EXPECTED_SEEDS),
        "primary_metrics": {study: list(metrics) for study, metrics in METRICS.items()},
        "clustering_repeats": arguments.get("kmeans_repeats", 10),
        "retrieval_block_size": arguments.get("retrieval_block", 256),
        "reference_roots": {"small": str(args.small_reference), "large": str(args.large_reference),
                            "current_v7": str(args.current)},
        "reference_status": {"small": small["status"], "large": large["status"]},
        "graph_dimensions": graph_dimensions,
        "interpretation": "Paired differences are descriptive across three encoder seeds. "
                          "No statistical significance or universal superiority is inferred.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(f"Saved five-graph paired geometry tables to {args.output.resolve()}")


if __name__ == "__main__":
    main()
