"""Per-seed and per-split results, descriptive summaries, and matched method differences."""

from collections import defaultdict
import csv
from math import isfinite
from numbers import Integral
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory


TABLES = {
    "classification": "table4_classification",
    "clustering": "table5_clustering",
    "retrieval": "table6_retrieval",
    "ablation": "figure4_ablation",
    "pooling": "table8_pooling",
    "sensitivity": "figures5_11_sensitivity",
    "efficiency": "tableA1_efficiency",
}
GROUP_FIELDS = ("study", "dataset", "method", "variant", "metric")
RAW_FIELDS = (*GROUP_FIELDS, "seed", "split", "value")
PAIR_GROUP_FIELDS = ("study", "dataset", "metric", "left_method", "left_variant",
                     "right_method", "right_variant")
PAIR_FIELDS = (*PAIR_GROUP_FIELDS, "seed", "split", "left_value", "right_value", "difference")
STAT_FIELDS = ("mean", "sample_sd", "seeds_with_values", "sd_across_seed_means", "min", "max")


def _statistics(observations):
    """Weight seeds equally, then weight available splits equally within each seed.

    sample_sd describes the individual recorded observations. sd_across_seed_means
    describes the dispersion of seed averages after averaging their splits. With
    fewer than two values the corresponding sample SD is left empty.
    """
    values_by_seed = defaultdict(list)
    values = []
    for seed, value in observations:
        if value is not None:
            values_by_seed[seed].append(value)
            values.append(value)
    seed_means = [mean(group) for group in values_by_seed.values()]
    return {
        "mean": mean(seed_means) if seed_means else None,
        "sample_sd": stdev(values) if len(values) > 1 else None,
        "seeds_with_values": len(seed_means),
        "sd_across_seed_means": stdev(seed_means) if len(seed_means) > 1 else None,
        "min": min(values, default=None), "max": max(values, default=None),
    }


def _comparisons(study, methods):
    if study == "pooling":
        for method, variant in sorted(methods):
            if (method, variant) == ("project", "adaptive"):
                for other in sorted(pair for pair in methods if pair[0] == method and pair != (method, variant)):
                    yield (method, variant), other
            if variant.endswith("+hicr"):
                other = (method, variant.removesuffix("+hicr") + "-hicr")
                if other in methods:
                    yield (method, variant), other
        return
    if study in ("ablation", "sensitivity"):
        anchor = ("project", "full" if study == "ablation" else "default")
        others = sorted(pair for pair in methods if pair[0] == "project" and pair != anchor)
    elif study in ("clustering", "retrieval"):
        for method, variant in sorted(methods):
            if method == "project":
                for other in sorted(pair for pair in methods if pair[0] != method and pair[1] == variant):
                    yield (method, variant), other
        return
    elif study == "efficiency":
        anchor = ("project", "adaptive")
        controls = (("hard-lift", "adaptive"), ("project", "all_columns"),
                    ("full-diffusion", "default"))
        if anchor in methods:
            for other in controls:
                if other in methods:
                    yield anchor, other
        return
    else:
        anchor = ("project", "default")
        others = sorted(pair for pair in methods if pair[1] == "default" and pair != anchor)
    if anchor in methods:
        for other in others:
            yield anchor, other


def _run_order(run):
    seed, split = run
    return seed, -1 if split is None else split


def _write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class StudyReport:
    """Accumulate results. Calling save writes tables for every study with observations."""

    def __init__(self, out_path):
        self.folder = Path(out_path)
        self._studies = defaultdict(dict)

    def record(self, study, dataset, method, variant, seed, split, metric, value):
        if study not in TABLES:
            raise ValueError(f"unknown study {study!r}")
        if not all(isinstance(v, str) and v for v in (dataset, method, variant, metric)):
            raise ValueError("dataset, method, variant and metric must have names")
        if not isinstance(seed, Integral) or (split is not None and
                                              (not isinstance(split, Integral) or split < 0)):
            raise ValueError("expected an integer seed and a nonnegative split or None")
        if value is not None:
            value = float(value)
            if not isfinite(value):
                raise ValueError(f"{metric} is nonfinite; use None for an undefined observation")
        key = (dataset, method, variant, metric, int(seed), None if split is None else int(split))
        observations = self._studies[study]
        if key in observations and observations[key] != value:
            raise ValueError(f"conflicting records for {study} {key!r}")
        observations[key] = value

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        pairs, pair_summaries = [], []
        with TemporaryDirectory(dir=self.folder) as temporary:
            staging = Path(temporary)
            for study, filename in TABLES.items():
                observations = self._studies.get(study)
                if not observations:
                    continue
                indexed = defaultdict(lambda: defaultdict(dict))
                raw_rows, summaries = [], []
                for (dataset, method, variant, metric, seed, split), value in observations.items():
                    indexed[dataset, metric][method, variant][seed, split] = value
                for (dataset, metric), methods in sorted(indexed.items()):
                    group = {"study": study, "dataset": dataset, "metric": metric}
                    for (method, variant), by_run in sorted(methods.items()):
                        metadata = {**group, "method": method, "variant": variant}
                        for seed, split in sorted(by_run, key=_run_order):
                            raw_rows.append({**metadata, "seed": seed, "split": split,
                                             "value": by_run[seed, split]})
                        samples = [(seed, value) for (seed, _), value in by_run.items()]
                        summaries.append({**metadata, "rows": len(by_run),
                                          "values": sum(v is not None for _, v in samples),
                                          **_statistics(samples)})
                    for left, right in _comparisons(study, methods):
                        metadata = {**group, "left_method": left[0], "left_variant": left[1],
                                    "right_method": right[0], "right_variant": right[1]}
                        left_runs, right_runs = methods[left], methods[right]
                        shared = sorted(left_runs.keys() & right_runs.keys(), key=_run_order)
                        differences = []
                        for seed, split in shared:
                            a, b = left_runs[seed, split], right_runs[seed, split]
                            diff = None if a is None or b is None else a - b
                            pairs.append({**metadata, "seed": seed, "split": split,
                                          "left_value": a, "right_value": b, "difference": diff})
                            if diff is not None:
                                differences.append((seed, diff))
                        pair_summaries.append({**metadata, "left_rows": len(left_runs),
                                               "right_rows": len(right_runs), "shared_rows": len(shared),
                                               "valid_pairs": len(differences), **_statistics(differences)})
                _write(staging / f"{filename}.csv", RAW_FIELDS, raw_rows)
                _write(staging / f"{filename}_summary.csv",
                       (*GROUP_FIELDS, "rows", "values", *STAT_FIELDS), summaries)
            _write(staging / "paired_differences.csv", PAIR_FIELDS, pairs)
            _write(staging / "paired_summary.csv",
                   (*PAIR_GROUP_FIELDS, "left_rows", "right_rows", "shared_rows", "valid_pairs",
                    *STAT_FIELDS), pair_summaries)
            for path in staging.iterdir():
                path.replace(self.folder / path.name)
