"""Paired classification on label-free compressed features, using the original linear probe."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
import torch

from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.anchor_interpolation import AnchorLift
from graphcompress.diffusion_readout import diffusion_readouts
from graphcompress.representation_budget import validate_budget_metadata
from graphcompress.structure import Partition
from .frozen_readout import select_readout
from .representation_eval import score_nodes
from .run_representation_study import _json, _save_splits
from .representation_plan import DATASETS
from .study_reporting import StudyReport


def load_representation_input(folder, graph, *, expected_readout_dim=None, expected_merge_objective=None,
                              expected_column_objective=None, expected_feedback_rounds=None):
    meta = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
    validate_budget_metadata(meta, expected_readout_dim=expected_readout_dim,
                             expected_merge_objective=expected_merge_objective,
                             expected_column_objective=expected_column_objective,
                             expected_feedback_rounds=expected_feedback_rounds)
    selected = meta["candidates"][meta["selected_index"]]
    if selected["node_count"] > graph.features.shape[0] or selected["column_count"] > graph.features.shape[1]:
        raise ValueError("budget dimensions exceed the input graph dimensions")
    if meta["selected_index"] == 0:
        return graph.adjacency, graph.features, np.arange(graph.features.shape[0]), selected
    with np.load(folder / "maps.npz", allow_pickle=False) as maps:
        part = Partition(maps["centers"], maps["owner"])
        cols = maps["columns"]
    a = sparse.load_npz(folder / "adjacency.npz").tocsr()
    x = (sparse.load_npz(folder / "features.npz").tocsr() if (folder / "features.npz").is_file()
         else np.load(folder / "features.npy", allow_pickle=False))
    if (len(part.owner) != len(graph.node_ids) or x.shape != (selected["node_count"], selected["column_count"])
            or a.shape != (len(part.centers), len(part.centers)) or x.shape != (len(part.centers), len(cols))):
        raise ValueError("budget and graph rows have incompatible shapes")
    return a, x, part.owner, selected


def deployed_views(adjacency, features, owner, selected, budget_folder, *, dim, seed):
    """Use the very interpolation map whose bytes and distortion qualified the budget."""
    views = diffusion_readouts(adjacency, features, dim=dim, seed=seed)
    if selected.get("full_graph_control") or not selected.get("storage_pass"):
        return views
    return AnchorLift.load(budget_folder / "lift.npz", owner).apply(views)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS[:3])
    p.add_argument("--encoder-seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--split-seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--wiki-splits", nargs="+", type=int, choices=range(20), default=list(range(20)))
    p.add_argument("--wiki-split-protocol", choices=("official", "fresh-stratified"),
                   default="official")
    p.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    p.add_argument("--budget-root", type=Path, default=Path("runs/representation-budget-two-anchor-v2"))
    p.add_argument("--full-graph-control", action="store_true",
                   help="apply the same diffusion, probe and calibration to the uncompressed input graph")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--probe-epochs", type=int, default=300)
    p.add_argument("--dim", type=int, default=128)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = StudyReport(args.output / "tables")
    method = "full-diffusion" if args.full_graph_control else "project"
    manifest = {"status": "running", "arguments": {**{k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()}, "methods": [method]},
                "python": sys.executable, "torch": torch.__version__,
                "decoder": "stored two-anchor map for compressed inputs",
                "classification_protocol": "Frozen, label-free diffusion on the representative graph, "
                "with the reference linear probe and validation-based readout selection. Stratified splits "
                "also allow calibration of the class intercept; each fit receives only train and validation labels."}
    _json(args.output / "manifest.json", manifest)
    try:
        for dataset in args.datasets:
            graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file,
                                         seeds=args.split_seeds,
                                         wiki_split_protocol=args.wiki_split_protocol)
            splits = [s for s in graph.splits if dataset != "wikics" or s.index in args.wiki_splits]
            folder = args.output / dataset
            folder.mkdir()
            _save_splits(folder, graph, splits)
            for seed in args.encoder_seeds:
                budget = args.budget_root / dataset / f"seed-{seed}" / "budget-adaptive"
                if args.full_graph_control:
                    a, x = graph.adjacency, graph.features
                    owner = np.arange(x.shape[0])
                    chosen = {"full_graph_control": True, "payload_ratio": 1.,
                              "node_count": x.shape[0], "column_count": x.shape[1]}
                else:
                    a, x, owner, chosen = load_representation_input(budget, graph,
                                                                  expected_readout_dim=args.dim)
                readouts = deployed_views(a, x, owner, chosen, budget, dim=args.dim, seed=seed)
                run = folder / f"seed-{seed}"
                run.mkdir()
                _json(run / "budget.json", chosen)
                for split in splits:
                    name, logits, diagnostics = select_readout(readouts, None, split, graph.labels,
                                                              seed, args.device, args.probe_epochs, split.stopping_mask is None)
                    rows = np.flatnonzero(split.test_mask)
                    scores = score_nodes(logits, rows, graph.labels[rows])
                    for key in ("accuracy", "macro_f1", "map"):
                        report.record("classification", dataset, method, "default", seed, split.index,
                                      "test_" + key, scores[key])
                    _json(run / f"split-{split.index}.json", {"selected": name, "candidates": diagnostics,
                                                              "test_metrics": scores})
                print(f"{dataset} seed {seed}: {len(splits)} paired splits complete", flush=True)
                report.save()
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="interrupted", error=str(exc))
        raise
    finally:
        _json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
