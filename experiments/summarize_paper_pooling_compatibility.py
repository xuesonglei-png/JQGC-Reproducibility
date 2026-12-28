"""Aggregate per-split results for the paper's pooling compatibility table."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DATASETS = ("photo", "wikics", "computers", "coauthor-cs", "coauthor-physics")
STRATEGIES = ("random", "topk", "gpool", "mvpool", "sag", "connected_multiview")
LABELS = {"photo": "Photo", "wikics": "WikiCS", "computers": "Computers",
          "coauthor-cs": "CS", "coauthor-physics": "Physics"}
STRATEGY_LABELS = {"random": "Random Pooling", "topk": "TopKPool", "gpool": "gPool",
                   "mvpool": "MVPool", "sag": "SAGPool",
                   "connected_multiview": "Connected multiview partition"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    log_lines = []
    for dataset in DATASETS:
        for strategy in STRATEGIES:
            records = [json.loads(path.read_text(encoding="utf-8"))
                       for path in sorted((args.run / dataset).rglob(f"{strategy}.json"))
                       if path.parent.name.startswith("seed-")]
            if not records:
                continue
            split_values = [split["test_accuracy"] for record in records for split in record["splits"]]
            seed_means = [record["mean_test_accuracy"] for record in records]
            f1_values = [split["test_macro_f1"] for record in records for split in record["splits"]]
            for record in records:
                log_lines.append(json.dumps({
                    "event": "repeat_complete", "dataset": dataset, "seed": record["seed"],
                    "strategy": strategy, "split_count": record["split_count"],
                    "mean_test_accuracy": record["mean_test_accuracy"],
                    "sd_test_accuracy": record["sd_test_accuracy"],
                    "representative_fraction": record["representative_fraction"],
                    "feature_fraction": record["feature_fraction"],
                    "decoder_fit_seconds": record["decoder_fit_seconds"],
                    "readout_seconds": record["readout_seconds"]}, ensure_ascii=False))
            rows.append({
                "dataset": dataset, "strategy": strategy,
                "encoder_seeds": len(records), "splits": len(split_values),
                "accuracy_mean_pct": 100 * float(np.mean(split_values)),
                "accuracy_sd_pp": 100 * float(np.std(split_values, ddof=1)) if len(split_values) > 1 else 0.0,
                "seed_mean_sd_pp": 100 * float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
                "macro_f1_mean_pct": 100 * float(np.mean(f1_values)),
                "representative_fraction_mean": float(np.mean([r["representative_fraction"] for r in records])),
                "feature_fraction_mean": float(np.mean([r["feature_fraction"] for r in records])),
            })
    output = args.run / "summary.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    header = json.dumps({"event": "run", "status": manifest.get("status"),
                         "arguments": manifest.get("arguments"),
                         "strategies": manifest.get("strategies"),
                         "node_retention_target": manifest.get("node_retention_target"),
                         "feature_retention_target": manifest.get("feature_retention_target"),
                         "classification": manifest.get("classification")}, ensure_ascii=False)
    (args.run / "execution.jsonl").write_text("\n".join([header, *log_lines]) + "\n", encoding="utf-8")
    lines = ["Dataset\t" + "\t".join(STRATEGY_LABELS[s] for s in STRATEGIES)]
    by_key = {(r["dataset"], r["strategy"]): r for r in rows}
    for dataset in DATASETS:
        values = []
        for strategy in STRATEGIES:
            row = by_key.get((dataset, strategy))
            values.append("" if row is None else
                          f"{row['accuracy_mean_pct']:.2f} ± {row['accuracy_sd_pp']:.2f}")
        if values:
            lines.append(LABELS[dataset] + "\t" + "\t".join(values))
    (args.run / "table10.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} strategy summaries to {output}")


if __name__ == "__main__":
    main()
