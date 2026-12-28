"""Measure missing offline budget timings and verify the stored choices."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_info, threadpool_limits

from graphcompress.benchmark_data import load_benchmark_graph
from graphcompress.representation_budget import (
    SELECTION_OBJECTIVE, SELECTION_PROTOCOL, select_budget, validate_budget_metadata)
from .run_representation_study import _json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--budget-root", type=Path, required=True)
    parser.add_argument("--policy", choices=("adaptive", "all_columns"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--readout-dim", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.readout_dim < 1 or args.output.exists():
        parser.error("choose positive dimensions and a new audit output")
    audit = {"status": "running", "selection_protocol": SELECTION_PROTOCOL,
             "selection_objective": SELECTION_OBJECTIVE, "policy": args.policy, "datasets": {},
             "timing_scope": "select_budget only; rerun without labels, verify the stored choice, then attach timing",
             "cpu_threads": args.cpu_threads}
    with threadpool_limits(limits=args.cpu_threads):
        audit["thread_pools"] = threadpool_info()
        for dataset in args.datasets:
            graph = load_benchmark_graph(dataset)
            audit["datasets"][dataset] = {}
            for seed in args.seeds:
                path = args.budget_root / dataset / f"seed-{seed}" / f"budget-{args.policy}" / "candidates.json"
                original = path.read_bytes()
                meta = json.loads(original)
                validate_budget_metadata(meta)
                stored = meta["candidates"][meta["selected_index"]]
                started = perf_counter()
                if args.readout_dim != meta["readout_dim"]:
                    raise ValueError("audit readout dimension differs from the stored budget")
                choice = select_budget(
                    graph.adjacency, graph.features, seed=seed, tolerance=meta["tolerance"],
                    policy=args.policy, merge_objective=meta["merge_objective"],
                    column_objective=meta["column_objective"],
                    multiview_width=meta["multiview_width"], readout_dim=meta["readout_dim"],
                    feedback_rounds=meta["feedback_rounds"])
                seconds = perf_counter() - started
                measured = choice.candidates[choice.chosen]
                keys = ("node_count", "column_count", "contrast_strength", "payload_bytes", "payload_ratio",
                        "full_attribute_two_anchor_readout_rrmse", "actual_total_input_file_bytes",
                        "merge_objective", "column_objective", "feedback_rounds",
                        "multiview_width", "readout_dim")
                for key in keys:
                    if stored[key] != measured[key]:
                        raise ValueError(f"budget changed at {dataset}/{seed}/{key}")
                if meta["selected_index"] != choice.chosen:
                    raise ValueError(f"selected index changed at {dataset}/{seed}")
                entry = {"seconds": seconds, "selected_index": choice.chosen,
                         "verified_fields": {key: stored[key] for key in keys}}
                audit["datasets"][dataset][str(seed)] = entry
                meta["seconds"] = seconds
                meta["timing_provenance"] = {"kind": "verified rerun", "audit": str(args.output),
                                             "selection_protocol": SELECTION_PROTOCOL}
                _json(path, meta)
                _json(args.output, audit)
                print(f"{dataset} seed {seed}: verified {args.policy}, {seconds:.2f}s", flush=True)
    audit["status"] = "complete"
    _json(args.output, audit)


if __name__ == "__main__":
    main()
