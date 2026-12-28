"""Select the smallest fixed-rate quotient within a validation accuracy margin.

The policy is selected independently for every encoder seed and split. Test scores
are read only after the validation-based choice has been made.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

EXPECTED_CONDITIONS = ("identity", "n95c95", "n80c75", "n65c60")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_curve(path):
    record = read_json(path)
    conditions = {item["condition"]: item for item in record["conditions"]}
    if set(conditions) != set(EXPECTED_CONDITIONS):
        raise ValueError(f"unexpected rate-distortion conditions in {path}")
    return conditions

def select_for_split(conditions, split, margin):
    identity = next(point for point in conditions["identity"]["splits"] if point["split"] == split)
    eligible = []
    for name, condition in conditions.items():
        point = next(point for point in condition["splits"] if point["split"] == split)
        if point["validation_accuracy"] >= identity["validation_accuracy"] - margin:
            eligible.append((condition["file_bytes"], -point["validation_accuracy"], name, point))
    if not eligible:
        raise ValueError(f"identity must satisfy its own validation threshold for split {split}")
    file_bytes, _, name, selected = min(eligible)
    return {
        "selected_condition": name,
        "selected_file_bytes": file_bytes,
        "identity_file_bytes": conditions["identity"]["file_bytes"],
        "validation_accuracy": selected["validation_accuracy"],
        "identity_validation_accuracy": identity["validation_accuracy"],
        "test_accuracy": selected["test_accuracy"],
        "identity_test_accuracy": identity["test_accuracy"],
        "test_accuracy_difference": selected["test_accuracy"] - identity["test_accuracy"],
        "file_ratio": file_bytes / conditions["identity"]["file_bytes"],
        "test_macro_f1": selected["test_macro_f1"],
        "test_map": selected["test_map"],
    }

def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/paper-fivegraph-v7/rate-distortion-fresh"))
    parser.add_argument("--output", type=Path, default=Path("runs/paper-fivegraph-v7/validation-budget-policy"))
    parser.add_argument("--validation-margin", type=float, default=.005)
    args = parser.parse_args()
    if not 0 <= args.validation_margin < 1 or not np.isfinite(args.validation_margin):
        parser.error("validation margin must be finite and lie in [0, 1)")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose an empty output directory")
    manifest = read_json(args.run / "manifest.json")
    if manifest.get("status") != "complete":
        parser.error("wait for all fixed-rate experiments to finish")
    datasets = manifest["arguments"]["datasets"]
    seeds = manifest["arguments"]["seeds"]
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        for seed in seeds:
            conditions = read_curve(args.run / dataset / f"seed-{seed}" / "curve.json")
            split_ids = sorted(point["split"] for point in conditions["identity"]["splits"])
            for condition in conditions.values():
                if sorted(point["split"] for point in condition["splits"]) != split_ids:
                    raise ValueError(f"split mismatch for {dataset}, seed {seed}")
            for split in split_ids:
                rows.append({"dataset": dataset, "seed": seed, "split": split,
                             **select_for_split(conditions, split, args.validation_margin)})
    fields = ("dataset", "seed", "split", "selected_condition", "selected_file_bytes",
              "identity_file_bytes", "validation_accuracy", "identity_validation_accuracy",
              "test_accuracy", "identity_test_accuracy", "test_accuracy_difference", "file_ratio",
              "test_macro_f1", "test_map")
    write_csv(args.output / "per_split.csv", rows, fields)
    summaries = []
    for dataset in datasets:
        selected_rows = [row for row in rows if row["dataset"] == dataset]
        by_seed = []
        for seed in seeds:
            sample = [row for row in selected_rows if row["seed"] == seed]
            by_seed.append({
                "seed": seed,
                "mean_test_accuracy": float(np.mean([row["test_accuracy"] for row in sample])),
                "mean_test_accuracy_difference": float(np.mean([row["test_accuracy_difference"] for row in sample])),
                "mean_file_ratio": float(np.mean([row["file_ratio"] for row in sample])),
                "compressed_split_fraction": float(np.mean([row["selected_condition"] != "identity" for row in sample])),
            })
        summaries.append({
            "dataset": dataset,
            "splits": len(selected_rows),
            "selected_conditions": {name: sum(row["selected_condition"] == name for row in selected_rows)
                                     for name in EXPECTED_CONDITIONS},
            "mean_test_accuracy": float(np.mean([row["test_accuracy"] for row in selected_rows])),
            "mean_test_accuracy_difference": float(np.mean([row["test_accuracy_difference"] for row in selected_rows])),
            "mean_file_ratio": float(np.mean([row["file_ratio"] for row in selected_rows])),
            "min_seed_accuracy_difference": min(row["mean_test_accuracy_difference"] for row in by_seed),
            "max_seed_accuracy_difference": max(row["mean_test_accuracy_difference"] for row in by_seed),
            "per_seed": by_seed,
        })
    rule = ("choose the smallest actual serialized input file with validation accuracy no more than the configured margin below identity; identity is always eligible")
    note = ("Exploratory validation-selected accuracy-compression policy. Test scores are descriptive held-out outcomes, not a significance claim. Fresh splits and seed-level variation should be reported.")
    summary = {
        "status": "complete", "rate_distortion_run": str(args.run),
        "selection_scope": "each encoder seed and split independently",
        "candidate_conditions": list(EXPECTED_CONDITIONS), "selection_rule": rule,
        "validation_accuracy_margin": args.validation_margin,
        "test_labels_used_for_selection": False, "interpretation": note, "datasets": summaries,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "complete", "arguments": {key: str(value) if isinstance(value, Path) else value
                                                  for key, value in vars(args).items()},
        "source_manifest": str(args.run / "manifest.json"), "selection_rule": rule,
        "test_labels_used_for_selection": False, "note": note,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved validation-selected budget policy to {args.output.resolve()}")

if __name__ == "__main__":
    main()
