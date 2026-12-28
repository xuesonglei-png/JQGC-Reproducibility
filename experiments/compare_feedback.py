"""Reproduce the paired search comparison on two SNAP Facebook ego graphs.

Run from the repository root with python -m experiments.compare_feedback --output DIR.
The test set is opened only by the reporting stage of each completed search. Fixed
seed and tolerance lists keep exploratory legacy splits separate from the new splits.
"""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from urllib.request import urlopen

import torch

from graphcompress import Config, compress
from graphcompress.data import SNAP_SHA256, SNAP_URL, snap_ego_dataset


EGOS = (0, 698)
PREVIOUS_SEEDS = (17, 29, 43)
NEW_SEEDS = (71, 101)
ALL_SEEDS = PREVIOUS_SEEDS + NEW_SEEDS
LEAKAGE_CASE = (698, 101)
TEACHER_CHECK_SEEDS = (131, 197, 257)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def trace_summary(report):
    trace = report.get("feedback_trace", [])
    records = {candidate["candidate_id"]: candidate for candidate in report["candidates"]}
    accepted = [step["accepted_id"] for step in trace if step["accepted_id"] is not None]
    return {"iterations": len(trace), "accepted_ids": accepted,
            "accepted_actions": dict(Counter(records[key]["action"] for key in accepted)),
            "repair_proposals": dict(Counter(c["action"] for c in records.values()
                    if c.get("action") in ("repair_propagation", "restore_columns", "repair_ranking")))}


def measure(data, config, out):
    start = time.perf_counter()
    result = compress(data, config)
    seconds = time.perf_counter() - start
    graph_hash = sha256(result.graph).hexdigest()
    report = result.report
    report.update(seconds=seconds, graph_sha256=graph_hash)
    candidates, selected, full = report["candidates"], report["best"], report["full_graph"]
    if len(candidates) > config.max_evaluations:
        raise AssertionError("search exceeded the common unique-candidate evaluation budget")
    if selected["bytes"] != len(result.graph) or selected["bytes"] > full["bytes"]:
        raise AssertionError("selected graph size disagrees with the delivered package")
    if selected["validation_bce"] > full["validation_bce"] + config.eps_task + 1e-12:
        raise AssertionError("selected graph violates validation BCE constraint")
    if selected["message_error"] > config.eps_graph + 1e-12:
        raise AssertionError("selected graph violates the propagation constraint")
    if selected["validation_map"] < full["validation_map"] - config.eps_map - 1e-12:
        raise AssertionError("selected graph violates validation mAP constraint")
    if config.eps_teacher_rank is not None and selected["teacher_rank_error"] > config.eps_teacher_rank + 1e-12:
        raise AssertionError("selected graph violates the training-teacher rank constraint")

    out.mkdir()
    (out / "graph.npz").write_bytes(result.graph)
    save_json(out / "report.json", report)
    summary = {
        "search_mode": config.search_mode,
        "graph_sha256": graph_hash, "seconds": seconds, "unique_candidates": len(candidates),
        "feasible_candidates": sum(c["feasible"] for c in candidates), "search": report["search"],
        "trace_summary": trace_summary(report),
        "outcome": selected["outcome"], "balls": selected["balls"], "attributes": selected["features"],
        "edges": selected["edges"], "bytes": selected["bytes"], "byte_ratio": selected["byte_ratio"],
        "message_error": selected["message_error"],
        "eps_teacher_rank": config.eps_teacher_rank, "teacher_rank_error": selected["teacher_rank_error"],
        "validation_bce": selected["validation_bce"], "validation_map": selected["validation_map"],
        "test": selected["test"], "report": str(Path(out.name) / "report.json"),
    }
    return summary, full, report


def check_holdout(data, config, previous, previous_hash):
    changed = data.labels.copy()
    changed[data.test_mask] = 1. - changed[data.test_mask]
    replay = compress(replace(data, labels=changed), config)
    if sha256(replay.graph).hexdigest() != previous_hash:
        raise AssertionError("changing test labels affected the delivered graph")
    if replay.report["candidates"] != previous["candidates"]:
        raise AssertionError("changing test labels affected candidate evaluation")
    if replay.report.get("feedback_trace") != previous.get("feedback_trace"):
        raise AssertionError("changing test labels affected feedback decisions")
    return {"inverted_heldout_entries": int(data.test_mask.sum()), "graph_candidates_and_trace_identical": True}


def paired_differences(results, reference):
    baseline, feedback = results[reference], results["feedback"]
    return {"bytes": feedback["bytes"] - baseline["bytes"],
            "byte_ratio": feedback["byte_ratio"] - baseline["byte_ratio"],
            "validation_map": feedback["validation_map"] - baseline["validation_map"],
            "test_map": feedback["test"]["map"] - baseline["test"]["map"],
            "test_bce": feedback["test"]["bce"] - baseline["test"]["bce"],
            "seconds": feedback["seconds"] - baseline["seconds"]}


def matched_prefix_bytes(records, reference, full_bytes):
    """Best feasible bytes among each method's first shared number of unique packages."""
    shared_count = min(len(records["feedback"]), len(records[reference]))
    def best(mode):
        feasible = [c["bytes"] for c in records[mode][:shared_count] if c["feasible"]]
        return min([full_bytes, *feasible])
    return {"evaluations_each": shared_count, "feedback_bytes": best("feedback"),
            reference + "_bytes": best(reference)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local SHA-256-verified SNAP Facebook archive")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the paired runs")
    parser.add_argument("--teacher-check", action="store_true",
                        help="phase two: evaluate the fixed teacher-rank policy on three fresh seeds")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    if args.archive:
        content = args.archive.read_bytes()
    else:
        with urlopen(SNAP_URL, timeout=60) as response:
            content = response.read()
    if sha256(content).hexdigest() != SNAP_SHA256:
        parser.error("unexpected SHA-256 digest")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    # These are the historical protocol settings for the first ego, plus the
    # validation ranking tolerance fixed before any paired results were inspected.
    seeds = TEACHER_CHECK_SEEDS if args.teacher_check else ALL_SEEDS
    common = Config(node_ratios=(.65, 1.), feature_ratios=(.4,), edge_fractions=(0., 1.),
                    feature_rounds=2, eps_graph=.65, eps_task=.08, eps_map=.03, max_evaluations=27,
                    eps_teacher_rank=.20 if args.teacher_check else None)
    output = {"archive_sha256": SNAP_SHA256, "archive_url": SNAP_URL, "egos": EGOS,
              "experiment": "teacher_check" if args.teacher_check else "feedback_and_open_loop",
              "ego_0_previously_inspected_seeds": () if args.teacher_check else PREVIOUS_SEEDS,
              "new_predeclared_seeds": TEACHER_CHECK_SEEDS if args.teacher_check else NEW_SEEDS,
              "common_config": asdict(common),
              "endpoint": "actual delivered byte ratio subject to the specified accuracy and propagation constraints",
              "secondary_endpoints": ["test mAP", "test BCE", "work counts", "wall time"], "paired": []}
    for ego in EGOS:
        for seed in seeds:
            data = snap_ego_dataset(seed, ego, content=content)
            modes = ["grid", "feedback"]
            if args.teacher_check:
                modes.append("feedback_unprotected")
            elif seed in NEW_SEEDS:
                modes.append("open_loop")
            # Rotate mode order across splits to reduce cold-start timing bias.
            position = seeds.index(seed) % len(modes)
            modes = modes[position:] + modes[:position]
            pair = {"ego": ego, "seed": seed, "graph": {"nodes": len(data.features),
                    "attributes": data.features.shape[1], "edges": data.adjacency.nnz // 2,
                    "labels": data.labels.shape[1], "multilabel_nodes": int((data.labels.sum(axis=1) > 1).sum())},
                    "search_order": modes, "methods": {}}
            candidate_records = {}
            for mode in modes:
                name = f"ego-{ego}-seed-{seed}-{mode}"
                config = (replace(common, seed=seed, search_mode="feedback", eps_teacher_rank=None)
                          if mode == "feedback_unprotected" else replace(common, seed=seed, search_mode=mode))
                summary, full, report = measure(data, config, args.output / name)
                baseline = {k: v for k, v in full.items() if k != "teacher_rank_error"}
                if "full_graph" in pair and baseline != pair["full_graph"]:
                    raise AssertionError("paired searches differ in their uncompressed baseline")
                pair["full_graph"] = baseline
                pair["methods"][mode] = summary
                candidate_records[mode] = report["candidates"]
                leakage_case = (698, TEACHER_CHECK_SEEDS[-1]) if args.teacher_check else LEAKAGE_CASE
                if (ego, seed) == leakage_case and mode == "feedback":
                    pair["holdout_check"] = check_holdout(data, config, report, summary["graph_sha256"])
                print(f"{name}: {summary['byte_ratio']:.4f}, test mAP {summary['test']['map']:.4f}, "
                      f"{summary['unique_candidates']} candidates, {summary['seconds']:.2f}s", flush=True)
            for baseline_mode in (name for name in modes if name != "feedback"):
                pair["feedback_minus_" + baseline_mode] = paired_differences(pair["methods"], baseline_mode)
                pair["matched_prefix_" + baseline_mode] = matched_prefix_bytes(
                    candidate_records, baseline_mode, pair["full_graph"]["bytes"])
            output["paired"].append(pair)
            save_json(args.output / "summary.json", output)


if __name__ == "__main__":
    main()
