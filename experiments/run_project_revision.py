"""Fit a compressed-graph encoder, select its frozen multiscale view on validation, then test once."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.preprocessing import normalize

from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.multiscale_representation import multiscale_views
from graphcompress.representation_budget import validate_budget_metadata
from graphcompress.pooling_representation import PoolConfig, fit_representation
from graphcompress.structure import Partition
from .representation_eval import score_nodes
from .study_reporting import StudyReport
from .run_representation_study import _save_splits, _json


def _candidate_views(views, hierarchical, owner):
    blocks = {key: normalize(np.asarray(value[owner], dtype=np.float32), norm="l2", axis=1)
              for key, value in views.items()}
    blocks["hierarchical"] = normalize(np.asarray(hierarchical[owner], dtype=np.float32), norm="l2", axis=1)
    layouts = (
        ("attribute",), ("near",), ("far",), ("topology",), ("local_kernel",),
        ("attribute", "near"), ("near", "far"), ("attribute", "near", "far"),
        ("near", "far", "local_kernel"), ("attribute", "near", "far", "local_kernel"),
        ("hierarchical",), ("hierarchical", "near"), ("hierarchical", "attribute", "near"),
        ("hierarchical", "near", "far", "local_kernel"),
        ("hierarchical", "attribute", "near", "far", "topology", "local_kernel"),
    )
    return {
        "+".join(layout): (blocks[layout[0]] if len(layout) == 1 else
                           np.concatenate([blocks[key] for key in layout], axis=1)
                           / np.sqrt(np.float32(len(layout))))
        for layout in layouts
    }


def _stack_candidate_views(candidates, device):
    names = list(candidates)
    max_width = max(value.shape[1] for value in candidates.values())
    bank = np.zeros((len(names), next(iter(candidates.values())).shape[0], max_width), dtype=np.float32)
    widths = []
    for index, value in enumerate(candidates.values()):
        widths.append(value.shape[1])
        bank[index, :, :value.shape[1]] = value
    return names, widths, torch.as_tensor(bank, device=device)


def _fit_probe_bank(names, widths, x, train_rows, labels, validation_rows, *, classes, epochs, seed,
                    device, stopping_rows=None):
    """Train independent linear heads in one batched optimizer and return validation logits.

    Amazon uses the same fixed 300-epoch probe as its reference study. WikiCS
    selects each candidate's checkpoint on its official stopping mask, leaving
    its validation mask untouched for view selection.
    """
    names = list(names)
    max_width = x.shape[2]
    train = torch.as_tensor(train_rows, device=device, dtype=torch.long)
    target = torch.as_tensor(labels[train_rows], device=device, dtype=torch.long)
    w = torch.zeros((len(names), max_width, classes), device=device)
    for index, width in enumerate(widths):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        initial = torch.empty((width, classes))
        torch.nn.init.xavier_uniform_(initial, generator=generator)
        w[index, :width] = initial.to(device)
    w = torch.nn.Parameter(w)
    bias = torch.nn.Parameter(torch.zeros((len(names), classes), device=device))
    optimizer = torch.optim.Adam(
        [{"params": [w], "weight_decay": 1e-4}, {"params": [bias]}], lr=.01
    )
    best_w, best_b = w.detach().clone(), bias.detach().clone()
    best_loss = torch.full((len(names),), torch.inf, device=device)
    best_epoch = torch.zeros(len(names), dtype=torch.long, device=device)
    last_best = torch.zeros_like(best_epoch)
    active = torch.ones(len(names), dtype=torch.bool, device=device)
    stop = None if stopping_rows is None else torch.as_tensor(stopping_rows, device=device, dtype=torch.long)
    train_x = x[:, train]
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = torch.bmm(train_x, w) + bias[:, None, :]
        losses = F.cross_entropy(logits.transpose(1, 2), target.expand(len(names), -1), reduction="none").mean(1)
        losses[~active] = 0
        losses.sum().backward()
        optimizer.step()
        if stop is not None:
            with torch.no_grad():
                stop_y = torch.as_tensor(labels[stopping_rows], device=device, dtype=torch.long)
                stop_logits = torch.bmm(x[:, stop], w) + bias[:, None, :]
                stop_losses = F.cross_entropy(
                    stop_logits.transpose(1, 2), stop_y.expand(len(names), -1), reduction="none"
                ).mean(1)
                improved = active & (stop_losses < best_loss)
                best_loss[improved] = stop_losses[improved]
                best_epoch[improved] = epoch
                last_best[improved] = epoch
                best_w[improved] = w.detach()[improved]
                best_b[improved] = bias.detach()[improved]
                active &= (epoch - last_best) < 30
                if not active.any():
                    break
    if stop is None:
        best_w, best_b = w.detach(), bias.detach()
        best_epoch.fill_(epochs)
    with torch.no_grad():
        val = torch.as_tensor(validation_rows, device=device, dtype=torch.long)
        logits = torch.bmm(x[:, val], best_w) + best_b[:, None, :]
        accuracy = (logits.argmax(2) == torch.as_tensor(
            labels[validation_rows], device=device).expand(len(names), -1)).float().mean(1)
    return names, accuracy.cpu().numpy(), best_w, best_b, x, {
        "epochs_budget": epochs,
        "selected_probe_epochs": best_epoch.cpu().tolist(),
        "checkpoint_rule": "official WikiCS stopping cross-entropy" if stop is not None else "fixed epochs",
        "linear_probe_learning_rate": .01,
        "linear_probe_weight_decay": 1e-4,
    }


def _run(args):
    reference = json.loads((args.reference / "manifest.json").read_text(encoding="utf-8"))
    if reference.get("status") != "complete":
        raise ValueError("reference classification must be complete")
    old = reference["arguments"]
    datasets, seeds = old["datasets"], old["encoder_seeds"]
    if args.datasets and set(args.datasets) != set(datasets):
        raise ValueError("this paired revision must use exactly the reference datasets")
    if args.encoder_seeds and set(args.encoder_seeds) != set(seeds):
        raise ValueError("this paired revision must use exactly the reference encoder seeds")
    if args.output is None:
        args.output = Path("runs") / ("representation-classification-revision-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    args.output.mkdir(parents=True, exist_ok=False)
    args.device = torch.device(args.device)
    if args.device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the selected environment")
    report = StudyReport(args.output / "tables")
    manifest = {
        "status": "running",
        "arguments": {**old, "methods": ["project"], "output": str(args.output), "device": str(args.device),
                      "epochs": args.epochs, "dim": args.dim, "lr": args.lr, "negatives": args.negatives,
                      "probe_epochs": args.probe_epochs, "reference": str(args.reference)},
        "classification_protocol": "Ablation on frozen hierarchical and multiscale graph representations. "
                                   "Validation accuracy selects the linear readout for each split.",
        "revision": {"budget_source": str(args.budget_root), "budget_policy": args.budget_policy, "views": []},
    }
    _json(args.output / "manifest.json", manifest)
    try:
        for dataset in datasets:
            graph = load_benchmark_graph(
                dataset, gnnbench_root=Path(old["gnnbench_root"]),
                wikics_file=Path(old["wikics_file"]), seeds=old["split_seeds"])
            splits = [split for split in graph.splits
                      if dataset != "wikics" or split.index in old["wiki_splits"]]
            dataset_dir = args.output / dataset
            dataset_dir.mkdir()
            _save_splits(dataset_dir, graph, splits)
            for seed in seeds:
                budget_dir = args.budget_root / dataset / f"seed-{seed}" / f"budget-{args.budget_policy}"
                meta = json.loads((budget_dir / "candidates.json").read_text(encoding="utf-8"))
                validate_budget_metadata(meta, expected_readout_dim=args.dim)
                choice = int(meta["selected_index"])
                if choice == 0:
                    raise ValueError(f"compressed-budget search selected the identity graph: {dataset}/seed-{seed}")
                with np.load(budget_dir / "maps.npz", allow_pickle=False) as maps:
                    owner = maps["owner"].astype(np.intp)
                    centers = maps["centers"].astype(np.intp)
                    columns = maps["columns"].astype(np.intp)
                adjacency = sparse.load_npz(budget_dir / "adjacency.npz").tocsr()
                sparse_features = budget_dir / "features.npz"
                dense_features = budget_dir / "features.npy"
                features = (sparse.load_npz(sparse_features).tocsr() if sparse_features.exists()
                            else np.load(dense_features, allow_pickle=False))
                if len(owner) != len(graph.node_ids) or len(centers) != adjacency.shape[0] or features.shape[0] != len(centers):
                    raise ValueError(f"compressed graph has incompatible node rows for {dataset}/seed-{seed}")
                Partition(centers, owner)  # Check the source-to-representative mapping.
                started = perf_counter()
                multiscale = multiscale_views(adjacency, features, dim=args.dim, seed=seed)
                encoder = fit_representation(adjacency, features, PoolConfig(
                    dim=args.dim, epochs=args.epochs, negatives=args.negatives, lr=args.lr),
                    seed=seed, device=args.device)
                candidates = _candidate_views(multiscale, encoder.embedding, owner)
                encoder_epoch_seconds = encoder.epoch_seconds
                view_widths = {name: value.shape[1] for name, value in candidates.items()}
                base_names, widths, bank = _stack_candidate_views(candidates, args.device)
                del candidates, multiscale, encoder
                candidate_folder = args.output / dataset / f"seed-{seed}"
                candidate_folder.mkdir()
                _json(candidate_folder / "encoding.json", {
                    "budget": meta["candidates"][choice],
                    "budget_independent_audit": {
                        "full_attribute_two_anchor_readout_rrmse": meta["candidates"][choice]["full_attribute_two_anchor_readout_rrmse"],
                        "independent_probe_two_anchor_readout_rrmse": meta["candidates"][choice]["audit_probe_two_anchor_readout_rrmse"],
                    },
                    "encoding_seconds": perf_counter() - started,
                    "encoder_training_seconds_per_epoch": encoder_epoch_seconds,
                    "candidate_view_widths": view_widths,
                    "candidate_views": "attribute, near and far graph diffusion, topology sketch, "
                                       "local Nyström kernel, project encoder and fixed concatenations",
                })
                manifest["revision"]["views"] = base_names
                for split in splits:
                    train_rows = np.flatnonzero(split.train_mask)
                    validation_rows = np.flatnonzero(split.validation_mask)
                    test_rows = np.flatnonzero(split.test_mask)
                    stop_rows = np.flatnonzero(split.stopping_mask) if split.stopping_mask is not None else None
                    names, val_accuracy, weights, bias, _, probe_meta = _fit_probe_bank(
                        base_names, widths, bank, train_rows, graph.labels, validation_rows,
                        classes=int(graph.labels[train_rows].max()) + 1, epochs=args.probe_epochs,
                        seed=seed, device=args.device, stopping_rows=stop_rows,
                    )
                    selected = int(np.argmax(val_accuracy))
                    with torch.no_grad():
                        rows = torch.as_tensor(test_rows, device=args.device, dtype=torch.long)
                        test_logits = (bank[selected, rows] @ weights[selected] + bias[selected]).cpu().numpy()
                    scores = score_nodes(test_logits, np.arange(len(test_rows)),
                                         graph.labels[test_rows])
                    variant = "default"
                    for metric in ("accuracy", "macro_f1", "map"):
                        report.record("classification", dataset, "project", variant, seed,
                                      split.index, f"test_{metric}", scores[metric])
                    for name, value in zip(names, val_accuracy):
                        report.record("sensitivity", dataset, "project", "validation_view",
                                      seed, split.index, f"validation_accuracy.{name}", float(value))
                    _json(candidate_folder / f"split-{split.index}.json", {
                        "split": split.index, "train_nodes": len(train_rows),
                        "validation_nodes": len(validation_rows), "test_nodes": len(test_rows),
                        "chosen_view": names[selected], "validation_accuracy": float(val_accuracy[selected]),
                        "test_metrics": scores, "probe": probe_meta,
                        "all_validation_accuracy": dict(zip(names, val_accuracy.tolist())),
                    })
                    print(f"{dataset} seed {seed} split {split.index}: {names[selected]}, "
                          f"validation {val_accuracy[selected]:.3f}, test {scores['accuracy']:.3f}", flush=True)
                report.save()
        manifest["status"] = "complete"
        _json(args.output / "manifest.json", manifest)
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="interrupted", error_type=type(error).__name__, error=str(error))
        _json(args.output / "manifest.json", manifest)
        report.save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("runs/representation-classification-small"))
    parser.add_argument("--budget-root", type=Path, default=Path("runs/representation-budget-two-anchor-v2"))
    parser.add_argument("--budget-policy", choices=("adaptive", "all_columns", "fixed"), default="adaptive")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--encoder-seeds", type=int, nargs="+")
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--negatives", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--probe-epochs", type=int, default=300)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
