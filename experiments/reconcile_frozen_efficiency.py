"""Attach verified offline budget timings to a completed frozen study."""

import argparse
import csv
import json
from pathlib import Path

from .run_representation_study import _json
from .study_reporting import StudyReport, TABLES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--adaptive-audit", type=Path, required=True)
    parser.add_argument("--all-columns-audit", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    audits = {
        "adaptive": json.loads(args.adaptive_audit.read_text(encoding="utf-8")),
        "all_columns": json.loads(args.all_columns_audit.read_text(encoding="utf-8")),
    }
    for audit in audits.values():
        if audit.get("status") != "complete":
            raise ValueError("budget timing audit is incomplete")
    for dataset in audits["adaptive"]["datasets"]:
        for seed, item in audits["adaptive"]["datasets"][dataset].items():
            if dataset not in audits["all_columns"]["datasets"] or seed not in audits["all_columns"]["datasets"][dataset]:
                raise ValueError(f"missing all-column timing audit for {dataset}/{seed}")
            for budget in ("adaptive", "all_columns", "identity"):
                path = root / dataset / f"seed-{seed}" / budget / "readouts.json"
                detail = json.loads(path.read_text(encoding="utf-8"))
                timing = detail["timing"]
                if budget == "adaptive":
                    offline = item["seconds"]
                elif budget == "all_columns":
                    offline = audits[budget]["datasets"][dataset][seed]["seconds"]
                else:
                    offline = 0.0
                timing["offline_budget_seconds"] = offline
                timing["end_to_end_including_budget_seconds"] = (
                    offline + timing["cached_input_load_seconds"] + timing["diffusion_seconds"]
                    + timing["linear_probe_and_calibration_seconds"])
                detail["timing"] = timing
                _json(path, detail)

    report = StudyReport(root / "tables")
    for study, stem in TABLES.items():
        path = root / "tables" / f"{stem}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                value = float(row["value"]) if row["value"] else None
                if study == "efficiency" and row["metric"] in {
                        "offline_budget_seconds", "end_to_end_including_budget_seconds"}:
                    if row["variant"] == "adaptive":
                        timing = json.loads((root / row["dataset"] / f"seed-{row['seed']}" / "adaptive" / "readouts.json").read_text(encoding="utf-8"))["timing"]
                        value = (timing["offline_budget_seconds"] if row["metric"] == "offline_budget_seconds"
                                 else timing["end_to_end_including_budget_seconds"])
                    elif row["variant"] == "all_columns":
                        timing = json.loads((root / row["dataset"] / f"seed-{row['seed']}" / "all_columns" / "readouts.json").read_text(encoding="utf-8"))["timing"]
                        value = (timing["offline_budget_seconds"] if row["metric"] == "offline_budget_seconds"
                                 else timing["end_to_end_including_budget_seconds"])
                report.record(study, row["dataset"], row["method"], row["variant"], int(row["seed"]),
                              None if not row["split"] else int(row["split"]), row["metric"], value)
    report.save()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["budget_timing_audits"] = {"adaptive": str(args.adaptive_audit),
                                       "all_columns": str(args.all_columns_audit)}
    manifest["efficiency_note"] = "End-to-end times include verified rerun offline budget selection, cached input load, frozen diffusion, and all 10 x 3 linear probe/calibration fits."
    _json(manifest_path, manifest)


if __name__ == "__main__":
    main()
