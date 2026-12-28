"""Pair all-node clustering and retrieval scores by graph, node order, and encoder seed."""

import argparse
from pathlib import Path

from .pair_external_classification import _check_masks, _read_csv, _store
from .run_matched_galerkin import _read_json, _write_csv, _write_json
from .study_reporting import _statistics


def pair_results(project, external):
    main, peer = (_read_json(folder / "manifest.json") for folder in (project, external))
    if main["status"] != "complete" or peer["status"] != "complete":
        raise ValueError("both geometry runs must be complete")
    left, right = main["arguments"], peer["arguments"]
    if (any(set(left[key]) != set(right[key]) for key in ("datasets", "encoder_seeds", "split_seeds"))
            or right["kmeans_repeats"] != 10 or set(right["methods"]) != {"hpool-local", "dgi"}):
        raise ValueError("incompatible graph/encoder grid, k-means budget or external methods")
    for dataset in left["datasets"]:
        _check_masks(project, external, dataset, left["split_seeds"])
    details, summary = [], []
    for study, filename, metrics in (("clustering", "table5_clustering", ("nmi", "homogeneity")),
                                     ("retrieval", "table6_retrieval", ("sim_at_5", "sim_at_10"))):
        reference, project_scores = {}, {}
        for row in _read_csv(external / "tables" / f"{filename}.csv"):
            if row["metric"] in metrics and row["variant"] == "default" and row["study"] == study:
                _store(reference, (row["dataset"], int(row["seed"]), row["method"], row["metric"]), float(row["value"]))
        for row in _read_csv(project / f"{study}.csv"):
            for metric in metrics:
                _store(project_scores, (row["dataset"], int(row["seed"]), row["method"], metric), float(row[metric]))
        per_method = len(left["datasets"]) * len(left["encoder_seeds"]) * len(metrics)
        if len(reference) != per_method * len(right["methods"]) or len(project_scores) != per_method * len(main["methods"]):
            raise ValueError(f"incomplete or extra {study} rows")
        for dataset in left["datasets"]:
            for method in main["methods"]:
                for baseline in right["methods"]:
                    for metric in metrics:
                        group = {"study": study, "dataset": dataset, "metric": metric, "left_method": method,
                                 "left_variant": "raw_sign", "right_method": baseline, "right_variant": "default"}
                        deltas = []
                        for seed in left["encoder_seeds"]:
                            value = project_scores[(dataset, seed, method, metric)]
                            ref = reference[(dataset, seed, baseline, metric)]
                            deltas.append((seed, value - ref))
                            details.append({**group, "seed": seed, "split": None, "left_value": value,
                                            "right_value": ref, "difference": value - ref})
                        count = len(deltas)
                        summary.append({**group, "left_rows": count, "right_rows": count, "shared_rows": count,
                                        "valid_pairs": count, **_statistics(deltas)})
    _write_csv(external / "tables" / "paired_differences.csv", details)
    _write_csv(external / "tables" / "paired_summary.csv", summary)
    _write_json(external / "paired_geometry_audit.json", {"project": str(project), "external": str(external),
                "datasets": left["datasets"], "encoder_seeds": left["encoder_seeds"],
                "all_graph_node_ids_equal": True, "pair_count": len(details), "summary_count": len(summary),
                "measurement": "all-node k-means (10 initializations) and all-node cosine retrieval"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    args = parser.parse_args()
    pair_results(args.project, args.external)
