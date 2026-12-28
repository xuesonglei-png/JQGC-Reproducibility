"""Aggregate and plot the completed five-graph sensitivity measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASETS = ("photo", "wikics", "computers", "coauthor-cs", "coauthor-physics")
LABELS = {"photo": "Photo", "wikics": "WikiCS", "computers": "Computers",
          "coauthor-cs": "Coauthor-CS", "coauthor-physics": "Coauthor-Physics"}
PARAMETERS = ("node_retention", "feature_retention", "projection_width",
              "readout_views", "contrast_strength")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    source = args.run / "conditions.csv"
    rows = pd.read_csv(source)
    rows["value"] = pd.to_numeric(rows["value"])
    summary = (rows.groupby(["parameter", "dataset", "value"], as_index=False)
               .agg(mean_rrmse=("mean_readout_rrmse", "mean"),
                    sample_sd=("mean_readout_rrmse", "std"),
                    seeds=("seed", "nunique"), observations=("seed", "count")))
    summary["sample_sd"] = summary["sample_sd"].fillna(0.0)
    summary.to_csv(args.run / "summary.csv", index=False, float_format="%.8g", encoding="utf-8-sig")
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    log_lines = [json.dumps({"event": "run", "status": manifest.get("status"),
                             "arguments": manifest.get("arguments"),
                             "base_settings": manifest.get("base_settings"),
                             "sweeps": manifest.get("sweeps")}, ensure_ascii=False)]
    for condition in manifest.get("completed_graph_seeds", []):
        log_lines.append(json.dumps({"event": "graph_seed_complete", **condition}, ensure_ascii=False))
    (args.run / "execution.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    output = args.run / "figures"
    output.mkdir(exist_ok=True)
    for parameter in PARAMETERS:
        fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
        data = summary[summary.parameter == parameter]
        for dataset in DATASETS:
            part = data[data.dataset == dataset].sort_values("value")
            if part.empty:
                continue
            ax.errorbar(part.value, part.mean_rrmse, yerr=part.sample_sd, marker="o",
                        linewidth=1.6, capsize=3, label=LABELS[dataset])
        ax.set_xlabel(parameter.replace("_", " ").title())
        ax.set_ylabel("Mean decoded readout RRMSE (lower is better)")
        ax.set_title(parameter.replace("_", " ").title() + " sensitivity")
        ax.grid(True, alpha=.25)
        ax.legend(frameon=False, ncols=2)
        fig.savefig(output / f"{parameter}.png", dpi=220)
        plt.close(fig)
    print(f"wrote {len(summary)} grouped rows and {len(PARAMETERS)} figures to {args.run}")


if __name__ == "__main__":
    main()
