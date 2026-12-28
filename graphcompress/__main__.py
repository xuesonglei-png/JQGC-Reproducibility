"""Command-line entry point for the research implementation."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import platform
import time

import numpy as np
import scipy

import torch

from .data import demo_dataset, load_dataset, snap_ego_dataset, SNAP_SHA256, SNAP_URL
from .pipeline import Config, compress


def _ratios(text):
    try:
        return tuple(float(value) for value in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from error


def _teacher_tolerance(text):
    if text.lower() == "off":
        return None
    return float(text)


def _write_results(directory, result):
    """Publish graph and report together in a new run directory."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"output directory already exists: {directory}")
    result.report["graph_sha256"] = sha256(result.graph).hexdigest()
    with TemporaryDirectory(dir=directory.parent, prefix=".graphcompress-") as staging:
        prepared = Path(staging) / "run"
        prepared.mkdir()
        (prepared / "graph.npz").write_bytes(result.graph)
        (prepared / "report.json").write_text(json.dumps(result.report, ensure_ascii=False,
                                                         indent=2, allow_nan=False), encoding="utf-8")
        os.rename(prepared, directory)


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description="Connected representative graph and feature compression")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="input NPZ containing features, labels, masks and edges")
    source.add_argument("--demo", action="store_true", help="use deterministic synthetic multilabel data")
    source.add_argument("--snap-ego", action="store_true", help="download the pinned SNAP Facebook ego 0 graph")
    parser.add_argument("--output", type=Path, required=True, help="write graph.npz and report.json in this directory")
    parser.add_argument("--search-mode", choices=["feedback", "grid", "open_loop"], default=defaults.search_mode)
    parser.add_argument("--max-evaluations", type=int, default=defaults.max_evaluations,
                        help="maximum distinct compressed packages scored (identity excluded)")
    parser.add_argument("--eps-map", type=float, default=None, help="optional validation mAP loss tolerance")
    parser.add_argument("--eps-teacher-rank", type=_teacher_tolerance, default=defaults.eps_teacher_rank,
                        help="maximum propagated teacher top-decile ranking loss, or 'off'")
    parser.add_argument("--min-byte-saving", type=float, default=0., help="minimum required fractional byte saving")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=defaults.device,
                        help="compute device for classifier and attribute-gate fitting")
    for option in ("seed", "epochs", "gate_epochs", "hidden", "hops", "probe_dim", "restarts", "feature_rounds",
                   "negative_count", "medoid_iterations"):
        parser.add_argument("--" + option.replace("_", "-"), type=int, default=getattr(defaults, option))
    parser.add_argument("--eps-task", type=float, default=defaults.eps_task,
                        help="maximum validation-objective increase")
    for option in ("alpha", "eps_graph", "temperature", "contrast", "learning_rate", "sparsity"):
        parser.add_argument("--" + option.replace("_", "-"), type=float, default=getattr(defaults, option))
    for option in ("node_ratios", "feature_ratios", "edge_fractions"):
        parser.add_argument("--" + option.replace("_", "-"), type=_ratios, default=getattr(defaults, option),
                            help="proposal levels for the grid comparison")
    parser.add_argument("--medoid-limit", type=int, default=defaults.medoid_limit, help="0 for exhaustive medoid updates")
    parser.add_argument("--threads", type=int, default=1, help="number of PyTorch CPU threads")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"use a new output directory for this run: {args.output}")
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        options = {key: getattr(args, key) for key in Config.__dataclass_fields__}
        if options["medoid_limit"] == 0:
            options["medoid_limit"] = None
        config = Config(**options)
        if args.input is not None:
            data = load_dataset(args.input)
            metadata = {"kind": "npz", "path": str(args.input.resolve())}
        elif args.snap_ego:
            data = snap_ego_dataset(args.seed)
            metadata = {"kind": "SNAP Facebook ego 0, friends only", "url": SNAP_URL, "archive_sha256": SNAP_SHA256,
                        "split": "seeded 60/20/20 by node", "target": "membership in each listed circle"}
        else:
            data = demo_dataset(args.seed)
            metadata = {"kind": "synthetic", "split": "seeded 60/20/20 by node"}
        started = time.perf_counter()
        result = compress(data, config)
        result.report["runtime"] = {"seconds": time.perf_counter() - started, "threads": args.threads,
                                    "python": platform.python_version(), "numpy": np.__version__,
                                    "scipy": scipy.__version__, "torch": torch.__version__}
        result.report["dataset"] = metadata
        _write_results(args.output, result)
    except (ValueError, OSError, FloatingPointError) as error:
        parser.exit(1, f"graphcompress: {error}\n")
    best = result.report["best"]
    print(f"{best['outcome']}: {best['balls']} representatives, {best['features']} columns, "
          f"{best['bytes']} bytes ({best['byte_ratio']:.2%} of identity baseline)")
    print(f"Propagation error {best['message_error']:.4f}; validation BCE {best['validation_bce']:.4f}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
