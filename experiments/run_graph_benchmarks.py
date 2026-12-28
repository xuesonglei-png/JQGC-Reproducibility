"""Run the graph-compression experiment on benchmark node-classification splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from graphcompress.benchmark_data import (
    DEFAULT_GNNBENCH_ROOT,
    DEFAULT_WIKICS_FILE,
    load_benchmark_splits,
)
from graphcompress.pipeline import Config, compress


DEFAULT_DATASETS = ("photo", "wikics", "computers")
FAST_SPLITS = 3
FAST_EVALUATIONS = 12


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _split_summary(report):
    full = report["full_graph"]["test"]
    compressed = report["best"]["test"]
    return {
        "split_id": report["benchmark"]["split_id"],
        "test_nodes": full["observations"],
        "full_graph": {key: full[key] for key in ("accuracy", "micro_f1", "macro_f1", "map", "loss")},
        "compressed": {key: compressed[key] for key in ("accuracy", "micro_f1", "macro_f1", "map", "loss")},
        "bytes_fraction_of_full": report["best"]["byte_ratio"],
        "nodes_fraction_of_full": report["best"]["balls"] / report["full_graph"]["nodes"],
        "feature_fraction_of_full": report["best"]["features"] / report["full_graph"]["features"],
        "outcome": report["best"]["outcome"],
    }


def _aggregate(rows):
    metric_fields = ("accuracy", "micro_f1", "macro_f1", "map", "loss")
    aggregate = {}
    for method in ("full_graph", "compressed"):
        aggregate[method] = {}
        for field in metric_fields:
            values = [row[method][field] for row in rows]
            aggregate[method][field] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.,
            }
    for field in ("bytes_fraction_of_full", "nodes_fraction_of_full", "feature_fraction_of_full"):
        values = [row[field] for row in rows]
        aggregate["compressed"][field] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.,
        }
    # Pair within a split before averaging. Full-graph fallbacks stay in the denominator.
    paired = {}
    for field in metric_fields:
        differences = np.array([r["compressed"][field] - r["full_graph"][field] for r in rows])
        gains = -differences if field == "loss" else differences
        paired[field] = {
            "mean_compressed_minus_full": float(differences.mean()),
            "std_compressed_minus_full": float(differences.std(ddof=1)) if len(rows) > 1 else None,
            "improved_splits": int((gains > 0).sum()),
            "tied_splits": int((gains == 0).sum()),
            "declined_splits": int((gains < 0).sum()),
        }
    aggregate["paired"] = paired
    aggregate["splits_with_byte_savings"] = sum(r["bytes_fraction_of_full"] < 1 for r in rows)
    return aggregate


def run_dataset(name, splits, output, base_config, args, cpu_pool):
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    if splits[0].node_ids is not None:
        np.save(folder / "node_ids.npy", splits[0].node_ids, allow_pickle=False)
    def run_split(entry):
        index, split = entry
        config = replace(base_config, seed=(split.split_id if name == "wikics"
                                            else args.seeds[split.split_id]))
        print(f"{name} split {split.split_id} ({index}/{len(splits)}): "
              f"running on {config.device}, up to {config.max_evaluations} candidates", flush=True)
        started = perf_counter()
        result = compress(split.data, config, cpu_pool=cpu_pool)
        seconds = perf_counter() - started
        result.report["benchmark"] = {
            "dataset": name,
            "split_id": split.split_id,
            "protocol": split.protocol,
            "nodes_after_preprocessing": int(split.data.features.shape[0]),
            "source_node_ids_file": "../node_ids.npy" if split.node_ids is not None else None,
            "features": int(split.data.features.shape[1]),
            "classes": int(split.data.labels.shape[1]),
            "train_nodes": int(split.data.train_mask.any(axis=1).sum()),
            "validation_nodes": int(split.data.val_mask.any(axis=1).sum()),
            "stopping_nodes": (int(split.stopping_mask.sum()) if split.stopping_mask is not None else None),
            "test_nodes": int(split.data.test_mask.any(axis=1).sum()),
            "seed": config.seed,
            "device": config.device,
            "elapsed_seconds": seconds,
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if config.device == "cuda" else None,
            },
        }
        run_folder = folder / f"split-{split.split_id:02d}"
        run_folder.mkdir()
        (run_folder / "graph.npz").write_bytes(result.graph)
        _write_json(run_folder / "report.json", result.report)
        print(f"{name} split {split.split_id}: {result.report['best']['outcome']}, "
              f"{result.report['best']['byte_ratio']:.2%} bytes, "
              f"accuracy {result.report['best']['test']['accuracy']:.4f}, {seconds:.1f}s", flush=True)
        return _split_summary(result.report)

    entries = enumerate(splits, start=1)
    if args.jobs == 1:
        results = list(map(run_split, entries))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as workers:
            results = list(workers.map(run_split, entries))
    summary = {
        "dataset": name,
        "split_count": len(results),
        "device": base_config.device,
        "split_results": results,
        "aggregate": _aggregate(results),
    }
    _write_json(folder / "summary.json", summary)
    return summary


def _configure_torch():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _run_benchmark(name, config, args):
    if name == "wikics":
        splits = load_benchmark_splits(name, wikics_file=args.wikics_file or DEFAULT_WIKICS_FILE)
        splits = splits[:args.wikics_splits]
    else:
        splits = load_benchmark_splits(name, gnnbench_root=args.gnnbench_root or DEFAULT_GNNBENCH_ROOT,
                                       seeds=args.seeds)
    cpu_pool = (ThreadPoolExecutor(max_workers=args.cpu_workers)
                if args.cpu_workers > 1 else nullcontext())
    with cpu_pool as workers:
        return run_dataset(name, splits, args.output, config, args, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=(
        "photo", "wikics", "computers", "coauthor-cs", "coauthor-physics"),
        default=DEFAULT_DATASETS, help="defaults to Photo, WikiCS and Computers")
    parser.add_argument("--gnnbench-root", type=Path,
                        help="directory containing the four benchmark NPZ files")
    parser.add_argument("--wikics-file", type=Path, help="official WikiCS data.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--jobs", type=int, default=1, help="number of splits to run concurrently")
    parser.add_argument("--dataset-jobs", type=int, default=1,
                        help="number of datasets to run in separate processes")
    parser.add_argument("--cpu-workers", type=int, default=1,
                        help="workers per dataset for CPU merge, geometry, attribute and contrast scoring")
    parser.add_argument("--fast", action="store_true",
                        help="smoke test: use three splits, 12 evaluations per split, and disable contrast")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="random split seeds for Photo, Computers and Coauthor datasets")
    parser.add_argument("--wikics-splits", type=int, choices=range(1, 21), metavar="N",
                        help="use the first N official WikiCS splits (default: 20, or 3 with --fast)")
    parser.add_argument("--max-evaluations", type=int)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--gate-epochs", type=int, default=25)
    parser.add_argument("--eps-map", type=float)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output directory")
    if min(args.jobs, args.dataset_jobs, args.cpu_workers) < 1:
        parser.error("--jobs, --dataset-jobs and --cpu-workers must be positive")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("list each dataset at most once")
    if args.seeds is None:
        args.seeds = list(range(FAST_SPLITS if args.fast else 10))
    if args.wikics_splits is None:
        args.wikics_splits = FAST_SPLITS if args.fast else 20
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but the selected Python environment reports no GPU")
    defaults = Config()
    budget = args.max_evaluations
    if budget is None:
        budget = FAST_EVALUATIONS if args.fast else defaults.max_evaluations
    config = replace(defaults, device=args.device, max_evaluations=budget,
                     epochs=args.epochs, gate_epochs=args.gate_epochs, eps_map=args.eps_map,
                     contrast=0. if args.fast else defaults.contrast)
    args.output.mkdir(parents=True)
    if args.dataset_jobs == 1:
        _configure_torch()
        summaries = [_run_benchmark(name, config, args) for name in args.datasets]
    else:
        with ProcessPoolExecutor(max_workers=min(args.dataset_jobs, len(args.datasets)),
                                 initializer=_configure_torch) as workers:
            pending = [workers.submit(_run_benchmark, name, config, args) for name in args.datasets]
            summaries = [result.result() for result in pending]
    _write_json(args.output / "summary.json", {
        "datasets": summaries,
        "protocol": {
            "training_objective": "multiclass cross entropy",
            "ranking_scores": "row-softmax class probabilities for teacher preservation and class-wise AP",
            "small_dataset_default": list(DEFAULT_DATASETS),
            "large_datasets_explicitly_selectable_but_not_in_default_run": ["coauthor-cs", "coauthor-physics"],
            "test_labels": "used only after candidate selection",
            "baseline": "same-split full graph, same training objective and fixed epoch budget",
            "device": args.device,
            "fast": args.fast,
            "max_evaluations_per_split": config.max_evaluations,
            "contrast": config.contrast,
            "split_jobs": args.jobs,
            "dataset_jobs": args.dataset_jobs,
            "cpu_workers": args.cpu_workers,
        },
    })


if __name__ == "__main__":
    main()
