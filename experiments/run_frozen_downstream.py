"""Evaluate the classification revision's frozen views on clustering and retrieval."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.anchor_interpolation import AnchorLift
from graphcompress.diffusion_readout import diffusion_readouts
from .representation_eval import cluster_nodes, retrieve_nodes
from .representation_plan import DATASETS
from .run_frozen_revision import load_representation_input
from .run_representation_study import _json
from .study_reporting import StudyReport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS[:3])
    parser.add_argument("--budget-root", type=Path, default=Path("runs/representation-budget-two-anchor-v2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--encoder-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--kmeans-repeats", type=int, default=10)
    parser.add_argument("--retrieval-block", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.dim, args.kmeans_repeats, args.retrieval_block, args.cpu_threads) < 1:
        parser.error("dimension, KMeans repeats, retrieval block and CPU threads must be positive")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.encoder_seeds)) != len(args.encoder_seeds):
        parser.error("datasets and seeds must be distinct")

    args.output.mkdir(parents=True, exist_ok=False)
    report = StudyReport(args.output / "tables")
    manifest = {"status": "running", "arguments": {k: str(v) if isinstance(v, Path) else v
                                                        for k, v in vars(args).items()},
                "view_policy": "evaluate all three frozen views individually without label-based selection",
                "decoder": "stored two-anchor map for compressed inputs",
                "timing_policy": "CPU wall time for cached input loading, all three diffusion views and all-node lift; "
                                 "probe and calibration timings are reported in the full revision-study run"}
    _json(args.output / "manifest.json", manifest)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            manifest["thread_pools"] = threadpool_info()
            for dataset in args.datasets:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file)
                (args.output / dataset).mkdir()
                for seed in args.encoder_seeds:
                    _evaluate(args, graph, seed, report)
                    report.save()
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="interrupted", error=str(exc))
        raise
    finally:
        _json(args.output / "manifest.json", manifest)


def _evaluate(args, graph, seed, report):
    dataset = graph.name
    budget = args.budget_root / dataset / f"seed-{seed}" / "budget-adaptive"
    metadata = json.loads((budget / "candidates.json").read_text(encoding="utf-8"))
    started = perf_counter()
    a, x, owner, chosen = load_representation_input(budget, graph, expected_readout_dim=args.dim)
    lift = AnchorLift.load(budget / "lift.npz", owner) if metadata["selected_index"] else None
    load_seconds = perf_counter() - started
    details = {}
    conditions = [("project", a, x, lift, load_seconds, chosen["payload_ratio"]),
                  ("full-diffusion", graph.adjacency, graph.features, None, 0., 1.)]
    # Alternate timing order across seeds to distribute process warm-up effects.
    if seed % 2:
        conditions.reverse()
    for method, adjacency, features, mapping, cached_load, payload_ratio in conditions:
        print(f"{dataset} seed {seed}: {method}", flush=True)
        started = perf_counter()
        views = diffusion_readouts(adjacency, features, dim=args.dim, seed=seed)
        diffusion_seconds = perf_counter() - started
        started = perf_counter()
        if mapping is not None:
            views = mapping.apply(views)
        lift_seconds = perf_counter() - started
        timing = {"cached_input_load_seconds": cached_load, "diffusion_seconds": diffusion_seconds,
                  "all_node_lift_seconds": lift_seconds, "diffusion_and_lift_seconds": diffusion_seconds + lift_seconds,
                  "offline_budget_seconds": metadata.get("seconds") if method == "project" else 0.,
                  "input_payload_ratio": payload_ratio}
        metrics = {}
        for name, embedding in views.items():
            clusters = cluster_nodes(embedding, graph.labels, seed=seed, repeats=args.kmeans_repeats)
            retrieval = retrieve_nodes(embedding, graph.labels, block_size=args.retrieval_block)
            for metric in ("nmi", "homogeneity"):
                report.record("clustering", dataset, method, name, seed, None, metric, clusters[metric])
            for metric in ("sim_at_5", "sim_at_10", "ambiguous_cutoff_fraction_at_5", "ambiguous_cutoff_fraction_at_10"):
                report.record("retrieval", dataset, method, name, seed, None, metric, retrieval[metric])
            metrics[name] = {"clustering": clusters, "retrieval": retrieval}
        details[method] = {"timing": timing, "views": metrics}
        del views, embedding
    _json(args.output / dataset / f"seed-{seed}.json", {"selected_budget": chosen, "conditions": details})


if __name__ == "__main__":
    main()
