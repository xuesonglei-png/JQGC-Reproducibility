"""Prepare label-free representative graph choices for an encoder seed set."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse

from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.representation_budget import (
    FEEDBACK_ACCEPTANCE_RULE, FEEDBACK_REFINEMENT_SCOPE, SELECTION_OBJECTIVE,
    SELECTION_PROTOCOL, select_budget)


def _save_matrix(folder, name, matrix):
    if sparse.issparse(matrix):
        sparse.save_npz(folder / (name + ".npz"), matrix)
    else:
        np.save(folder / (name + ".npy"), matrix, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["photo", "wikics", "computers"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--policy", choices=("adaptive", "all_columns", "fixed"), default="adaptive")
    parser.add_argument("--merge-objective", choices=("spatial", "multiview"), default="multiview")
    parser.add_argument("--column-objective", choices=("raw_sse", "multiview_readout"),
                        default="multiview_readout")
    parser.add_argument("--anchor-fit-objective",
                        choices=("raw_sse", "equal_relative_view_error", "raw_sign_relative_error"),
                        default="raw_sse")
    parser.add_argument("--multiview-width", type=int, default=16)
    parser.add_argument("--feedback-rounds", type=int, default=1)
    parser.add_argument("--readout-dim", type=int, default=128)
    parser.add_argument("--tolerance", type=float, default=.35)
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"choose a new output directory: {args.output}")
    if (not np.isfinite(args.tolerance) or args.tolerance < 0
            or args.multiview_width < 1 or args.readout_dim < 1
            or args.feedback_rounds < 0):
        parser.error("tolerance must be nonnegative, dimensions positive and feedback rounds nonnegative")
    args.output.mkdir(parents=True)
    summary = {"selection_protocol": SELECTION_PROTOCOL, "selection_objective": SELECTION_OBJECTIVE,
               "feedback_selection_scope": FEEDBACK_REFINEMENT_SCOPE,
               "feedback_acceptance_rule": FEEDBACK_ACCEPTANCE_RULE,
               "policy": args.policy, "merge_objective": args.merge_objective,
               "column_objective": args.column_objective,
               "anchor_fit_objective": args.anchor_fit_objective,
               "feedback_rounds": args.feedback_rounds,
               "multiview_width": args.multiview_width, "readout_dim": args.readout_dim,
               "tolerance": args.tolerance, "datasets": {}}
    for dataset in args.datasets:
        graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root,
                                     wikics_file=args.wikics_file, seeds=range(10))
        summary["datasets"][dataset] = {}
        for seed in args.seeds:
            started = perf_counter()
            choice = select_budget(graph.adjacency, graph.features, seed=seed,
                                   tolerance=args.tolerance, policy=args.policy,
                                   merge_objective=args.merge_objective,
                                   column_objective=args.column_objective,
                                   multiview_width=args.multiview_width, readout_dim=args.readout_dim,
                                   feedback_rounds=args.feedback_rounds,
                                   anchor_fit_objective=args.anchor_fit_objective)
            seconds = perf_counter() - started
            selected = choice.candidates[choice.chosen]
            folder = args.output / dataset / f"seed-{seed}" / f"budget-{args.policy}"
            folder.mkdir(parents=True)
            with (folder / "candidates.json").open("w", encoding="utf-8") as stream:
                json.dump({"selection_protocol": SELECTION_PROTOCOL, "selection_objective": SELECTION_OBJECTIVE,
                           "feedback_selection": choice.feedback_selection,
                           "policy": args.policy, "merge_objective": args.merge_objective,
                           "column_objective": args.column_objective,
                           "anchor_fit_objective": args.anchor_fit_objective,
                           "feedback_rounds": args.feedback_rounds,
                           "multiview_width": args.multiview_width, "readout_dim": args.readout_dim,
                           "selected_index": choice.chosen, "seconds": seconds,
                           "tolerance": args.tolerance, "candidates": choice.candidates},
                          stream, ensure_ascii=False, indent=2, allow_nan=False)
            if choice.chosen:
                _save_matrix(folder, "adjacency", choice.graph.adjacency.astype(np.float32))
                _save_matrix(folder, "features", choice.graph.features)
                np.savez_compressed(folder / "maps.npz",
                                    owner=choice.graph.partition.owner.astype(np.int32),
                                    centers=choice.graph.partition.centers.astype(np.int32),
                                    columns=choice.graph.columns.astype(np.int32))
                choice.lift.save(folder / "lift.npz")
            summary["datasets"][dataset][str(seed)] = {
                "payload_ratio": selected["payload_ratio"],
                "file_bytes": selected["file_bytes"],  # quotient and maps, before adding the lift
                "actual_total_input_file_bytes": selected["actual_total_input_file_bytes"],
                "actual_lift_file_bytes": selected["actual_lift_file_bytes"],
                "file_ratio": selected["actual_file_ratio"],
                "actual_file_compression": selected["storage_pass"],
                "full_attribute_hard_max_readout_rrmse": selected["full_attribute_hard_max_readout_rrmse"],
                "full_attribute_two_anchor_max_readout_rrmse": selected["full_attribute_two_anchor_max_readout_rrmse"],
                "node_count": selected["node_count"],
                "column_count": selected["column_count"],
                "merge_objective": selected["merge_objective"],
                "column_objective": selected["column_objective"],
                "anchor_fit_objective": selected["anchor_fit_objective"],
                "feedback_rounds": selected["feedback_rounds"],
                "feedback_converged": selected["feedback_converged"],
                "feedback_final_partition_rebuilt": selected["feedback_final_partition_rebuilt"],
                "feedback_selection": choice.feedback_selection,
                "multiview_width": selected["multiview_width"],
                "readout_dim": selected["readout_dim"],
                "probe_readout_rrmse": selected["probe_readout_rrmse"],
                "full_attribute_two_anchor_readout_rrmse": selected["full_attribute_two_anchor_readout_rrmse"],
                "independent_probe_two_anchor_readout_rrmse": selected["audit_probe_two_anchor_readout_rrmse"],
                "selected_index": choice.chosen,
            }
            print(f"{dataset} seed {seed}: {selected['payload_ratio']:.3f} array, "
                  f"{selected['actual_file_ratio']:.3f} file, "
                  f"two-anchor fidelity {selected['full_attribute_two_anchor_max_readout_rrmse']}",
                  flush=True)
    with (args.output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
