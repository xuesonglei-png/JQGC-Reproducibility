"""Plot the ablation, sensitivity and pooling mechanism summary tables after a study."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.study_reporting import TABLES


DATASETS = {
    "photo": ("Photo", "#0072B2", "o"),
    "wikics": ("WikiCS", "#D55E00", "^"),
    "computers": ("Computers", "#009E73", "s"),
    "coauthor-cs": ("Coauthor-CS", "#CC79A7", "D"),
    "coauthor-physics": ("Coauthor-Physics", "#8C6400", "v"),
}
ABLATIONS = {
    "full": "Full",
    "no_mgc": "No MGC",
    "no_rn": "No RN",
    "no_se": "No SE",
    "no_hicr": "No HiCR",
    "fixed": "Fixed budget",
    "all_columns": "All columns",
    "no_edge_reweight": "No edge reweighting",
    "identity": "Identity graph",
}
PARAMETERS = {
    "levels": "Pooling layers",
    "keep_ratio": "Retention fraction per layer",
    "hicr_weight": "HiCR weight",
    "dim": "Embedding dimension",
    "fine_weight": "Fine-grained loss weight",
    "coarse_weight": "Coarse-grained loss weight",
}
GROUP_METRICS = {
    "mean_original_degree": "Mean degree in the original graph",
    "mean_original_feature_l2": "Mean original feature L2 norm",
    "mean_class_centroid_cosine": "Mean cosine to class centroid",
    "mean_local_same_class_fraction": "Mean same-class neighbour fraction",
    "mean_neighbours_in_same_pool_group": "Mean neighbours in the same pool group",
}
NEGATIVE_METRICS = {
    "false_negative_rate": "Retained × newly discarded",
    "training_negative_same_class_fraction": "Eligible training negative pairs",
}
NOTE = ("Each point averages the seed means, with available splits averaged within each seed.\n"
        "Bars show ±1 sample SD across seed means when two or more are available.")


def _load(folder, study):
    path = folder / f"{TABLES[study]}_summary.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["method"] == "project" and row["mean"] != ""]


def _series(ax, points, label, color, marker, *, scale=1., offset=0., connect=True):
    coordinates = sorted(points)
    line = "-" if connect else "none"
    ax.plot([x + offset for x in coordinates], [scale * float(points[x]["mean"]) for x in coordinates],
            linestyle=line, marker=marker, markersize=5, linewidth=1.2, label=label, color=color)
    repeated = [x for x in coordinates if points[x]["sd_across_seed_means"] != ""]
    if repeated:
        ax.errorbar([x + offset for x in repeated],
                    [scale * float(points[x]["mean"]) for x in repeated],
                    yerr=[scale * float(points[x]["sd_across_seed_means"]) for x in repeated],
                    fmt="none", capsize=2.5, linewidth=1, color=color)


def _save(fig, path, title):
    for ax in fig.axes:
        if ax.axison:
            ax.grid(axis="y", linewidth=.6, color="#D9D9D9")
            ax.set_axisbelow(True)
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
    fig.suptitle(title, fontsize=13)
    fig.text(.5, .015, NOTE, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .10, 1, .95))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=240, bbox_inches="tight")
    finally:
        plt.close(fig)


def _ablation(rows, output, fmt):
    scores = defaultdict(dict)
    for row in rows:
        if row["metric"] == "test_accuracy" and row["variant"] in ABLATIONS:
            scores[row["dataset"]][row["variant"]] = row
    datasets = [d for d in DATASETS if d in scores]
    variants = [v for v in ABLATIONS if any(v in scores[d] for d in datasets)]
    if not variants:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, d in enumerate(datasets):
        points = {j: scores[d][v] for j, v in enumerate(variants) if v in scores[d]}
        offset = (i - (len(datasets) - 1) / 2) * .14
        _series(ax, points, *DATASETS[d], scale=100, connect=False, offset=offset)
    ax.set_xticks(range(len(variants)), [ABLATIONS[v] for v in variants], rotation=20, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, ncol=min(3, len(datasets)))
    _save(fig, output / f"figure4_ablation.{fmt}", "Module and compression ablations")


def _sensitivity(rows, output, fmt):
    sweeps = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        param, _, value = row["variant"].partition("=")
        if param in PARAMETERS and row["metric"] == "validation_accuracy":
            sweeps[param][row["dataset"]][float(value)] = row
    panels = [("levels",), ("keep_ratio",), ("hicr_weight",), ("dim",), ("fine_weight", "coarse_weight")]
    for number, params in enumerate(panels, start=5):
        available = [p for p in params if sweeps[p]]
        if not available:
            continue
        fig, axes = plt.subplots(1, len(available), squeeze=False, sharey=True,
                                 figsize=(5 * len(available) + 1, 4.3))
        for ax, param in zip(axes[0], available):
            ticks = set()
            for dataset, style in DATASETS.items():
                points = sweeps[param].get(dataset)
                if points:
                    _series(ax, points, *style, scale=100)
                    ticks.update(points)
            if param == "hicr_weight":
                ax.set_xscale("symlog", linthresh=.1)
            ax.set_xticks(sorted(ticks), [f"{x:g}" for x in sorted(ticks)])
            ax.set_xlabel(PARAMETERS[param])
            ax.legend(frameon=False, fontsize=8)
        axes[0, 0].set_ylabel("Validation accuracy (%)")
        _save(fig, output / f"figure{number}_{'_'.join(params)}.{fmt}", "Parameter sensitivity")


def _mechanisms(rows, output, fmt):
    # Only pool_k stages enter layer comparisons. Compression has its own stage and population.
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    negatives = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["variant"] != "mechanism" or row["dataset"] not in DATASETS:
            continue
        match = re.fullmatch(r"pool_(\d+)\.(.+)", row["metric"])
        if not match:
            continue
        layer, suffix = int(match[1]), match[2]
        group, _, metric = suffix.partition(".")
        if group in ("retained", "discarded") and metric in GROUP_METRICS:
            groups[row["dataset"]][metric][group][layer] = row
        elif suffix in NEGATIVE_METRICS:
            negatives[suffix][row["dataset"]][layer] = row
    group_styles = {"retained": ("Retained", "#0072B2", "o"), "discarded": ("Newly discarded", "#D55E00", "^")}
    for dataset, metrics in groups.items():
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), squeeze=False)
        for ax, (metric, title) in zip(axes.flat, GROUP_METRICS.items()):
            ticks = set()
            for group, points in metrics.get(metric, {}).items():
                _series(ax, points, *group_styles[group])
                ticks.update(points)
            if not ticks:
                ax.set_axis_off()
                continue
            ax.set_xticks(sorted(ticks))
            ax.set_xlabel("Pooling layer")
            ax.set_title(title, fontsize=9)
            ax.legend(frameon=False, fontsize=8)
        axes.flat[-1].set_axis_off()
        _save(fig, output / f"figure10_pool_groups_{dataset}.{fmt}",
              f"Retained and newly discarded nodes on {DATASETS[dataset][0]}")
    available = [metric for metric in NEGATIVE_METRICS if negatives[metric]]
    if available:
        fig, axes = plt.subplots(1, len(available), squeeze=False, sharey=True,
                                 figsize=(5 * len(available) + 1, 4.3))
        for ax, metric in zip(axes[0], available):
            ticks = set()
            for dataset, style in DATASETS.items():
                points = negatives[metric].get(dataset)
                if points:
                    _series(ax, points, *style, scale=100)
                    ticks.update(points)
            ax.set_xticks(sorted(ticks))
            ax.set_title(NEGATIVE_METRICS[metric], fontsize=10)
            ax.set_xlabel("Pooling layer")
            ax.legend(frameon=False, fontsize=8)
        axes[0, 0].set_ylabel("Same-class pairs (%)")
        _save(fig, output / f"figure11_negative_pairs.{fmt}", "Class agreement among negative pairs")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="study output directory containing summary CSVs")
    parser.add_argument("--output", type=Path, help="figure directory (default: sibling of tables named figures)")
    parser.add_argument("--format", choices=("png", "pdf"), default="png")
    args = parser.parse_args(argv)
    ablation = _load(args.tables, "ablation")
    sensitivity = _load(args.tables, "sensitivity")
    if not (ablation or sensitivity):
        parser.error("no project ablation or sensitivity summary values in the supplied directory")
    output = args.output or (args.tables.parent / "figures")
    _ablation(ablation, output, args.format)
    _sensitivity(sensitivity, output, args.format)
    _mechanisms(sensitivity, output, args.format)


if __name__ == "__main__":
    main()
