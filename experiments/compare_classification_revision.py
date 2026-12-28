"""Pair revised project accuracies with Table 4 from a completed reference study."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np


TABLE = Path("tables/table4_classification.csv")


def _read_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"Incomplete study: {folder}")
    return manifest


def _accuracies(folder, datasets, methods):
    observations = defaultdict(dict)
    with (folder / TABLE).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ds, method = row["dataset"], row["method"]
            if (row["study"], row["variant"], row["metric"]) != ("classification", "default", "test_accuracy"):
                continue
            if ds not in datasets or method not in methods:
                continue
            key = int(row["seed"]), int(row["split"])
            values = observations[ds, method]
            value = float(row["value"])
            if key in values or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Duplicate or invalid accuracy for {ds}/{method}/{key} in {folder}")
            values[key] = value
    return observations


def _paired_test_sizes(reference_folder, revised_folder, dataset):
    rows_meta = []
    for folder in (reference_folder, revised_folder):
        path = folder / dataset / "graph.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
        if graph["dataset"] != dataset:
            raise ValueError(f"Dataset mismatch in {path}")
        splits = {row["split"]: (row["split_seed"], row["protocol"]) for row in graph["splits"]}
        if not splits or len(splits) != len(graph["splits"]):
            raise ValueError(f"Empty or duplicate split descriptions in {path}")
        rows_meta.append((graph["nodes"], graph["features"], splits))
    if rows_meta[0] != rows_meta[1]:
        raise ValueError(f"Graph dimensions, split IDs, seeds or protocols differ for {dataset}")
    nodes, _, splits = rows_meta[0]
    with (np.load(reference_folder / dataset / "rows.npz", allow_pickle=False) as original,
          np.load(revised_folder / dataset / "rows.npz", allow_pickle=False) as revised):
        if set(original.files) != set(revised.files):
            raise ValueError(f"Node ID or split mask keys differ for {dataset}")
        for name in original.files:
            if not np.array_equal(original[name], revised[name]):
                raise ValueError(f"Node mapping or mask differs for {dataset}/{name}")
        if original["source_node_ids"].shape != (nodes,):
            raise ValueError(f"Node count mismatch for {dataset}")
        test_counts = {}
        for split in splits:
            masks = ["train_mask", "validation_mask", "test_mask"]
            if dataset == "wikics":
                masks.append("stopping_mask")
            selections = [original[f"split_{split}_{key}"] for key in masks]
            if any(x.ndim != 1 or x.dtype.kind not in "iu" or not x.size
                   or x.min() < 0 or x.max() >= nodes for x in selections):
                raise ValueError(f"Invalid split rows for {dataset}/{split}")
            joined = np.concatenate(selections)
            if len(np.unique(joined)) != len(joined):
                raise ValueError(f"Repeated nodes across masks for {dataset}/{split}")
            test_counts[split] = selections[2].size
    return test_counts


def _correct(score, size):
    # Scores must agree with integer hit counts. Permit float32 serialization.
    correct = round(score * size)
    if abs(score - correct / size) > 1e-7:
        raise ValueError(f"Accuracy {score} is incompatible with {size} test nodes")
    return correct


def _complete_scores(dataset, method, observations, expected, sizes):
    if set(observations) != expected:
        raise ValueError(f"Incomplete or unexpected pair keys for {dataset}/{method}: "
                         f"missing {sorted(expected - observations.keys())}, "
                         f"unexpected {sorted(observations.keys() - expected)}")
    return {key: _correct(score, sizes[key[1]]) for key, score in observations.items()}


def _validate_arguments(reference, revision):
    for field in ("datasets", "encoder_seeds"):
        old, new = reference[field], revision[field]
        if not old or set(old) != set(new) or len(set(old)) != len(old) or len(set(new)) != len(new):
            raise ValueError(f"Reference and revised {field} must cover the same complete unique set")
    if "project" not in reference["methods"] or "project" not in revision["methods"]:
        raise ValueError("A project run is required in each study")
    if len(set(reference["methods"]) - {"project"}) == 0:
        raise ValueError("A reference baseline is required")


def compare(reference_folder, revised_folder, full_control=None):
    reference = _read_manifest(reference_folder)
    revised = _read_manifest(revised_folder)
    old_args, new_args = reference["arguments"], revised["arguments"]
    _validate_arguments(old_args, new_args)
    datasets, methods, seeds = old_args["datasets"], old_args["methods"], old_args["encoder_seeds"]
    reference_accuracy = _accuracies(reference_folder, datasets, methods)
    if full_control is not None:
        control_args = _read_manifest(full_control)["arguments"]
        if (set(control_args["datasets"]) != set(datasets) or set(control_args["encoder_seeds"]) != set(seeds)
                or "full-diffusion" not in control_args["methods"]):
            raise ValueError("full-graph control must cover the same datasets and encoder seeds")
        for ds in datasets:
            _paired_test_sizes(full_control, revised_folder, ds)
        reference_accuracy.update(_accuracies(full_control, datasets, {"full-diffusion"}))
        methods = [*methods, "full-diffusion"]
    revision_accuracy = _accuracies(revised_folder, datasets, {"project"})
    pair_rows, summaries = [], []
    for ds in datasets:
        test_sizes = _paired_test_sizes(reference_folder, revised_folder, ds)
        scheduled = set(old_args["wiki_splits"]) if ds == "wikics" else set(range(len(old_args["split_seeds"])))
        if set(test_sizes) != scheduled:
            raise ValueError(f"Graph split files do not cover the reference schedule for {ds}")
        expected = set(product(seeds, test_sizes))
        revised_hits = _complete_scores(ds, "project (revised)", revision_accuracy[ds, "project"],
                                        expected, test_sizes)
        comparisons = []
        for method in methods:
            prior_hits = _complete_scores(ds, method, reference_accuracy[ds, method], expected, test_sizes)
            by_seed = defaultdict(list)
            wins, ties, losses = 0, 0, 0
            for seed, split in sorted(expected):
                key = seed, split
                size = test_sizes[split]
                difference = revised_hits[key] - prior_hits[key]
                wins += difference > 0
                ties += difference == 0
                losses += difference < 0
                by_seed[seed].append(difference / size)
                pair_rows.append({"dataset": ds, "reference_method": method, "seed": seed, "split": split,
                                  "test_nodes": size, "revised_correct": revised_hits[key],
                                  "reference_correct": prior_hits[key], "difference": difference / size})
            seed_means = [mean(values) for values in by_seed.values()]
            comparisons.append({
                "reference_method": method, "reference_mean_accuracy": mean(
                    prior_hits[key] / test_sizes[key[1]] for key in expected),
                "revised_minus_reference": mean(seed_means), "wins": wins, "ties": ties, "losses": losses,
                "sd_across_seed_mean_differences": stdev(seed_means) if len(seed_means) >= 2 else None,
            })
        revised_mean = mean(revised_hits[key] / test_sizes[key[1]] for key in expected)
        external = {row["reference_method"]: row["reference_mean_accuracy"]
                    for row in comparisons if row["reference_method"] != "project"}
        scores = {**external, "project": revised_mean}
        best = max(scores.values())
        winners = sorted(method for method, score in scores.items() if abs(best - score) <= 1e-12)
        rank = 1 + sum(score > revised_mean + 1e-12 for score in external.values())
        summaries.append({"dataset": ds, "pairs": len(expected), "revised_project_mean_accuracy": revised_mean,
                          "project_rank": rank, "methods_compared": len(scores), "highest_mean_methods": winners,
                          "best_baseline_mean_accuracy": max(external.values()),
                          "revised_minus_best_baseline": revised_mean - max(external.values()),
                          "comparisons": comparisons})
    return {
        "reference_study": str(reference_folder.resolve()), "revised_study": str(revised_folder.resolve()),
        "metric": "test_accuracy", "averaging": "equal-weight seed means over equal-weight shared splits",
        "scope": "Completed configurations on identical test masks. Comparisons describe paired outcomes.",
        "test_set_reuse": "The reference test results were available before this revision.",
        "reference_arguments": old_args, "revised_arguments": new_args,
        "full_graph_control": str(full_control.resolve()) if full_control is not None else None,
        "revision_classification_protocol": revised.get("classification_protocol"),
        "datasets": summaries,
    }, pair_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("runs/representation-classification-small"))
    parser.add_argument("--revision", type=Path, default=Path("runs/representation-frozen-exact"))
    parser.add_argument("--full-control", type=Path)
    parser.add_argument("--output", type=Path, help="output directory, defaults to revised study directory")
    args = parser.parse_args()
    summary, pairs = compare(args.reference, args.revision, args.full_control)
    folder = args.output or args.revision
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        summary_path = Path(temp) / "paired_classification.json"
        pair_path = Path(temp) / "paired_classification.csv"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        with pair_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        pair_path.replace(folder / pair_path.name)
        summary_path.replace(folder / summary_path.name)
    for result in summary["datasets"]:
        print(f"{result['dataset']}: project {result['revised_project_mean_accuracy']:.2%}, "
              f"rank {result['project_rank']}/{result['methods_compared']}, "
              f"paired delta vs top baseline {100 * result['revised_minus_best_baseline']:+.3f} pp")


if __name__ == "__main__":
    main()
