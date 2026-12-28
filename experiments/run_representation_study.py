"""Five-graph transductive representation study. See REPRESENTATION_STUDY.md."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse
import sklearn
import torch

from graphcompress.benchmark_data import (DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE,
                                          NodeSplit, load_benchmark_graph)
from graphcompress.diffusion_readout import diffusion_readouts
from graphcompress.multiscale_probe import RIDGE_PENALTY, _unit_rows, fit_centered_ridge
from .frozen_readout import select_readout
from .frozen_calibration import calibrate_logits
from graphcompress.pooling_representation import fit_representation
from graphcompress.representation_budget import (
    FEEDBACK_ACCEPTANCE_RULE, FEEDBACK_REFINEMENT_SCOPE, SELECTION_OBJECTIVE,
    SELECTION_PROTOCOL, select_budget)
from .representation_baselines import fit_baseline
from .representation_eval import cluster_nodes, fit_linear_probe, pooling_diagnostics, retrieve_nodes, score_nodes
from .representation_plan import DATASETS, METHODS, STUDIES, build_plan
from .study_reporting import StudyReport


def _json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _save_matrix(folder, name, matrix):
    if sparse.issparse(matrix):
        sparse.save_npz(folder / (name + ".npz"), matrix)
    else:
        np.save(folder / (name + ".npy"), matrix, allow_pickle=False)


def _save_splits(folder, graph, splits):
    masks = {"source_node_ids": graph.node_ids}
    descriptions = []
    for split in splits:
        for key in ("train_mask", "validation_mask", "test_mask", "stopping_mask"):
            mask = getattr(split, key)
            if mask is not None:
                masks[f"split_{split.index}_{key}"] = np.flatnonzero(mask)
        descriptions.append({"split": split.index, "split_seed": split.seed, "protocol": split.protocol})
    np.savez_compressed(folder / "rows.npz", **masks)
    _json(folder / "graph.json", {"dataset": graph.name, "nodes": graph.features.shape[0],
                                  "features": graph.features.shape[1], "splits": descriptions})


def _reference_split(graph, repeat):
    """Pair one 10/10/80 stratified repeat with one encoder seed."""
    if graph.name == "wikics":
        matches = [split for split in graph.splits if split.index == repeat]
        if len(matches) != 1:
            raise ValueError(f"WikiCS official split {repeat} is unavailable")
        return matches[0]
    labels = np.asarray(graph.labels)
    rng = np.random.default_rng(repeat)
    train = np.zeros(labels.size, dtype=bool)
    validation = np.zeros(labels.size, dtype=bool)
    for label in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == label))
        n_train = max(1, int(np.floor(.10 * len(rows))))
        n_validation = max(1, int(np.floor(.10 * len(rows))))
        if n_train + n_validation >= len(rows):
            raise ValueError(f"class {label} is too small for a 10/10/80 split")
        train[rows[:n_train]] = True
        validation[rows[n_train:n_train + n_validation]] = True
    return NodeSplit(repeat, train, validation, ~(train | validation),
                     "stratified-10-10-80", repeat)


def _budget(folder, graph, policy, seed, args):
    started = perf_counter()
    choice = select_budget(graph.adjacency, graph.features, seed=seed,
                           tolerance=args.fidelity_tolerance, policy=policy,
                           merge_objective=args.merge_objective,
                           column_objective=args.column_objective,
                           multiview_width=args.multiview_width, readout_dim=args.dim,
                           feedback_rounds=args.feedback_rounds)
    seconds = perf_counter() - started
    folder.mkdir()
    selected = choice.graph
    _json(folder / "candidates.json", {"selection_protocol": SELECTION_PROTOCOL,
                                       "selection_objective": SELECTION_OBJECTIVE,
                                       "feedback_selection": choice.feedback_selection,
                                       "policy": policy, "merge_objective": args.merge_objective,
                                       "column_objective": args.column_objective,
                                       "feedback_rounds": args.feedback_rounds,
                                       "multiview_width": args.multiview_width, "readout_dim": args.dim,
                                       "selected_index": choice.chosen, "seconds": seconds,
                                       "tolerance": args.fidelity_tolerance,
                                       "candidates": choice.candidates})
    if choice.chosen != 0:
        _save_matrix(folder, "adjacency", selected.adjacency.astype(np.float32))
        _save_matrix(folder, "features", selected.features)
        np.savez_compressed(folder / "maps.npz", owner=selected.partition.owner.astype(np.int32),
                            centers=selected.partition.centers.astype(np.int32),
                            columns=selected.columns.astype(np.int32))
        choice.lift.save(folder / "lift.npz")
    return choice, seconds


def _class_scores(logits, split, labels, needs_test, needs_validation):
    scores = {}
    available = (("test", split.test_mask, needs_test), ("validation", split.validation_mask, needs_validation))
    for prefix, mask, required in available:
        if required:
            rows = np.flatnonzero(mask)
            values = score_nodes(logits, rows, labels[rows])
            scores.update({f"{prefix}_{key}": values[key] for key in ("accuracy", "macro_f1", "map")})
    return scores


def _timing(result, fit_seconds, budget_seconds, lift_seconds=0.):
    times = result.epoch_seconds
    steady = times[1:] if len(times) > 1 else times
    return {"epoch_seconds": float(np.mean(steady)) if steady else None,
            "median_epoch_seconds": float(np.median(steady)) if steady else None,
            "peak_cuda_allocated_bytes": result.peak_cuda_bytes,
            "budget_preparation_seconds": budget_seconds,
            "fit_wall_seconds": fit_seconds, "budget_plus_fit_seconds": budget_seconds + fit_seconds,
            "all_node_lift_seconds": lift_seconds,
            "budget_fit_lift_seconds": budget_seconds + fit_seconds + lift_seconds}


def _record(report, graph, method, seed, study, variant, metrics, split=None):
    for key, value in metrics.items():
        report.record(study, graph.name, method, variant, seed, split, key, value)


def _supervised(graph, splits, setting, entries, seed, folder, args, report):
    # The end-to-end classifier requires a separate fit on each training mask.
    studies = {study for study, _ in entries}
    classes = int(graph.labels.max()) + 1
    details, timings = [], []
    for split in splits:
        train = np.flatnonzero(split.train_mask)
        started = perf_counter()
        result = fit_baseline("gcn", graph.adjacency, graph.features, dim=setting.config.dim,
                              epochs=args.epochs, seed=seed, device=args.device, lr=args.lr,
                              supervised=(train, graph.labels[train], classes))
        timing = _timing(result, perf_counter() - started, 0.)
        timings.append(timing)
        detail = {"split": split.index, "epoch_seconds": result.epoch_seconds, "timing": timing,
                  "preparation_seconds": result.preparation_seconds}
        if "classification" in studies:
            logits = result.embedding
            if split.stopping_mask is None:
                validation = np.flatnonzero(split.validation_mask)
                logits, calibration = calibrate_logits(
                    logits, train, graph.labels[train], validation, graph.labels[validation])
            else:
                calibration = {"selection": "official WikiCS masks"}
            scores = _class_scores(logits, split, graph.labels, True, False)
            detail["calibration"] = calibration
            _record(report, graph, "gcn", seed, "classification", "default", scores, split.index)
            detail["scores"] = scores
        details.append(detail)
    if "efficiency" in studies:
        # Equal-weight mean of individual fits; retain the full per-fit timings below.
        values = {k: float(np.mean([t[k] for t in timings])) if timings[0][k] is not None else None
                  for k in timings[0]}
        _record(report, graph, "gcn", seed, "efficiency", "default", values)
    _json(folder / "fit.json", {"setting": asdict(setting), "seed": seed, "splits": details})


def _mechanism(graph, embedding, centers, layers, compressed, folder):
    # Translate each layer first into original graph rows, then into raw dataset IDs.
    levels = [centers[ids] for ids in layers]
    names = [f"pool_{index}" for index in range(1, len(levels) + 1)]
    if compressed:
        levels.insert(0, centers)
        names.insert(0, "compression")
    diagnostics = pooling_diagnostics(graph.adjacency, graph.features, embedding, graph.labels,
                                      levels, node_ids=graph.node_ids)
    metrics, ids_out = {}, {}
    center_labels = graph.labels[centers]
    classes = int(graph.labels.max()) + 1
    all_counts = np.bincount(center_labels, minlength=classes)
    for name, kept, detail in zip(names, levels, diagnostics["levels"]):
        detail["stage"] = name
        ids_out[name] = graph.node_ids[kept]
        for key in ("false_negative_rate", "retained_fraction_of_original", "retained_fraction_of_incoming"):
            metrics[f"{name}.{key}"] = detail[key]
        for group in ("retained", "discarded"):
            for key, value in detail[group].items():
                if key not in {"counts_by_class", "source_id_examples"}:
                    metrics[f"{name}.{group}.{key}"] = value
        if name.startswith("pool_"):
            # The full loss uses all encoder-input nodes outside the current selection as
            # eligible negatives, including nodes omitted in an earlier pooling layer.
            counts = np.bincount(graph.labels[kept], minlength=classes)
            denominator = len(kept) * (len(centers) - len(kept))
            rate = float(counts @ (all_counts - counts)) / denominator if denominator else None
            detail["training_negative_same_class_fraction"] = rate
            metrics[f"{name}.training_negative_same_class_fraction"] = rate
    np.savez_compressed(folder / "retained_source_ids.npz", **ids_out)
    _json(folder / "mechanism.json", diagnostics)
    return metrics


def _evaluate(graph, splits, embedding, setting, entries, seed, folder, args, report):
    studies = {study for study, _ in entries}
    if "clustering" in studies:
        clusters = cluster_nodes(embedding, graph.labels, seed=seed, repeats=args.kmeans_repeats)
        _json(folder / "kmeans.json", clusters)
        _record(report, graph, setting.method, seed, "clustering", "default",
                {k: clusters[k] for k in ("nmi", "homogeneity")})
    if "retrieval" in studies:
        neighbors = retrieve_nodes(embedding, graph.labels, block_size=args.retrieval_block)
        _record(report, graph, setting.method, seed, "retrieval", "default",
                {k: neighbors[k] for k in ("sim_at_5", "sim_at_10", "ambiguous_cutoff_fraction_at_5",
                                           "ambiguous_cutoff_fraction_at_10")})
    test = bool(studies & {"classification", "ablation", "pooling"})
    validation = any(s == "sensitivity" and v != "mechanism" for s, v in entries)
    if not (test or validation):
        return
    fits = []
    ridge = getattr(args, "baseline_probe", "adam-calibrated") == "unit-ridge"
    if ridge:
        embedding = _unit_rows(embedding)
    classes = int(graph.labels.max()) + 1
    for split in splits:
        train = np.flatnonzero(split.train_mask)
        if ridge:
            weight, intercept = fit_centered_ridge(embedding[train], graph.labels[train], num_classes=classes)
            logits = embedding @ weight + intercept
            info = {"model": "centered_one_hot_ridge", "penalty": RIDGE_PENALTY,
                    "normalization": "per_node_l2", "embedding_width": embedding.shape[1],
                    "train_nodes": len(train), "selection": "fixed penalty"}
            calibration = {"selection": "none"}
        else:
            stop = np.flatnonzero(split.stopping_mask) if split.stopping_mask is not None else None
            logits, info = fit_linear_probe(
                embedding, train, graph.labels[train], num_classes=classes,
                stop_rows=stop, stop_labels=graph.labels[stop] if stop is not None else None,
                epochs=args.probe_epochs, seed=seed, device=args.device)
            if split.stopping_mask is None:
                validation_rows = np.flatnonzero(split.validation_mask)
                logits, calibration = calibrate_logits(
                    logits, train, graph.labels[train], validation_rows, graph.labels[validation_rows])
            else:
                calibration = {"selection": "official WikiCS masks"}
        scores = _class_scores(logits, split, graph.labels, test, validation)
        fits.append({"split": split.index, "probe": info, "calibration": calibration, "scores": scores})
        for study, variant in entries:
            if study == "classification":
                metrics = {k: v for k, v in scores.items() if k.startswith("test_")}
            elif study in {"pooling", "ablation"}:
                metrics = {"test_accuracy": scores["test_accuracy"]}
            elif study == "sensitivity" and variant != "mechanism":
                metrics = {"validation_accuracy": scores["validation_accuracy"]}
            else:
                continue
            _record(report, graph, setting.method, seed, study, variant, metrics, split.index)
    _json(folder / "probes.json", fits)


def _unsupervised(graph, splits, setting, entries, seed, folder, args, report, budgets):
    cfg = setting.config
    choice, budget_seconds = None, 0.
    a, x = graph.adjacency, graph.features
    if setting.method == "project" or setting.budget != "identity":
        if setting.budget not in budgets:
            budgets[setting.budget] = _budget(folder.parent / ("budget-" + setting.budget),
                                               graph, setting.budget, seed, args)
        choice, budget_seconds = budgets[setting.budget]
        a, x = choice.graph.adjacency, choice.graph.features
    if setting.method == "project":
        diffusion_started = perf_counter()
        compact_views = diffusion_readouts(a, x, dim=cfg.dim, seed=seed)
        diffusion_seconds = perf_counter() - diffusion_started
        lift = choice.lift if choice.chosen else None
        lift_started = perf_counter()
        views = lift.apply(compact_views) if lift is not None else compact_views
        lift_seconds = perf_counter() - lift_started
        # Lifted and identity readouts are already in the original graph row order.
        read_owner = None
        split_records = []
        if ("classification", "default") in entries:
            for split in splits:
                selected_view, logits, candidates = select_readout(
                    views, read_owner, split, graph.labels, seed, args.device,
                    args.probe_epochs, split.stopping_mask is None)
                scores = _class_scores(logits, split, graph.labels, True, False)
                _record(report, graph, "project", seed, "classification", "default", scores, split.index)
                split_records.append({"split": split.index, "selected": selected_view,
                                      "candidates": candidates, "scores": scores})
                del logits
        if ("clustering", "default") in entries:
            clusters = cluster_nodes(views["raw_sign"], graph.labels, seed=seed,
                                     repeats=args.kmeans_repeats)
            _json(folder / "kmeans.json", clusters)
            _record(report, graph, "project", seed, "clustering", "default",
                    {key: clusters[key] for key in ("nmi", "homogeneity")})
        if ("retrieval", "default") in entries:
            retrieval = retrieve_nodes(views["raw_sign"], graph.labels,
                                       block_size=args.retrieval_block)
            _record(report, graph, "project", seed, "retrieval", "default",
                    {key: retrieval[key] for key in ("sim_at_5", "sim_at_10",
                     "ambiguous_cutoff_fraction_at_5", "ambiguous_cutoff_fraction_at_10")})
        selected = choice.candidates[choice.chosen]
        timing = {
            "epoch_seconds": None,
            "median_epoch_seconds": None,
            "peak_cuda_allocated_bytes": None,
            "budget_preparation_seconds": budget_seconds,
            "fit_wall_seconds": diffusion_seconds + lift_seconds,
            "budget_plus_fit_seconds": budget_seconds + diffusion_seconds + lift_seconds,
            "diffusion_seconds": diffusion_seconds,
            "all_node_lift_seconds": lift_seconds,
            "budget_fit_lift_seconds": budget_seconds + diffusion_seconds + lift_seconds,
            "input_payload_ratio": selected["payload_ratio"],
            "input_file_ratio": selected["actual_file_ratio"],
            "frozen_views_bytes": int(sum(view.nbytes for view in views.values())),
            "frozen_compact_views_bytes": int(sum(view.nbytes for view in compact_views.values())),
        }
        if ("efficiency", "default") in entries:
            _record(report, graph, "project", seed, "efficiency", "default", timing)
        if args.save_embeddings:
            for view_name, value in views.items():
                _save_matrix(folder, "classification_" + view_name, value)
        _json(folder / "fit.json", {
            "setting": asdict(setting), "seed": seed, "entries": entries,
            "chosen_budget": selected, "classification_readouts": split_records,
            "downstream_readout": "raw_sign", "timing": timing,
        })
        return
    started = perf_counter()
    if setting.method == "hpool-local":
        fit = fit_representation(a, x, cfg, seed=seed, device=args.device)
    else:
        fit = fit_baseline(setting.method, a, x, dim=cfg.dim, epochs=cfg.epochs,
                           seed=seed, device=args.device, lr=cfg.lr)
    wall = perf_counter() - started
    embedding, lift_seconds = fit.embedding, 0.
    if choice is not None and choice.chosen != 0:
        started = perf_counter()
        embedding = embedding[choice.graph.partition.owner]
        lift_seconds = perf_counter() - started
    timing = _timing(fit, wall, budget_seconds, lift_seconds)
    detail = {"setting": asdict(setting), "seed": seed, "entries": entries, "timing": timing,
              "epoch_seconds": fit.epoch_seconds, "embedding_shape": list(embedding.shape)}
    if hasattr(fit, "preparation_seconds"):
        detail["preparation_seconds"] = fit.preparation_seconds
    if hasattr(fit, "statistics"):
        detail["encoder"] = fit.statistics
    if choice is not None:
        selected = choice.candidates[choice.chosen]
        detail["chosen_budget"] = selected
        detail["budget_file"] = f"../budget-{setting.budget}/candidates.json"
        budget_metrics = {"input_payload_ratio": selected["payload_ratio"],
                          "input_file_ratio": selected["actual_file_ratio"],
                          "contrast_strength": selected["contrast_strength"],
                          "nodes_retained": selected["node_count"] / graph.features.shape[0],
                          "columns_retained": selected["column_count"] / graph.features.shape[1],
                          "full_attribute_hard_readout_rrmse": selected["full_attribute_hard_readout_rrmse"],
                          "full_attribute_two_anchor_readout_rrmse": selected["full_attribute_two_anchor_readout_rrmse"],
                          "audit_probe_hard_readout_rrmse": selected["audit_probe_hard_readout_rrmse"],
                          "audit_probe_two_anchor_readout_rrmse": selected["audit_probe_two_anchor_readout_rrmse"],
                          "used_original_input": int(choice.chosen == 0)}
        for study, variant in entries:
            if study in {"ablation", "classification"}:
                _record(report, graph, setting.method, seed, study, variant, budget_metrics)
    if ("efficiency", "default") in entries:
        _record(report, graph, setting.method, seed, "efficiency", "default", timing)
    if ("sensitivity", "mechanism") in entries:
        centers = np.arange(graph.features.shape[0]) if choice is None else choice.graph.partition.centers
        metrics = _mechanism(graph, embedding, centers, fit.kept_ids,
                             choice is not None and choice.chosen != 0, folder)
        _record(report, graph, setting.method, seed, "sensitivity", "mechanism", metrics)
    if args.save_embeddings:
        _save_matrix(folder, "embedding", embedding)
    _json(folder / "fit.json", detail)
    _evaluate(graph, splits, embedding, setting, entries, seed, folder, args, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS[:3])
    parser.add_argument("--studies", nargs="+", choices=(*STUDIES, "all"), default=["all"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--encoder-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split-seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--wiki-splits", type=int, nargs="+", choices=range(20), default=list(range(20)))
    parser.add_argument("--wiki-split-protocol", choices=("official", "fresh-stratified"),
                        default="official")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--probe-epochs", type=int, default=300)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--merge-objective", choices=("spatial", "multiview"), default="multiview")
    parser.add_argument("--column-objective", choices=("raw_sse", "multiview_readout"),
                        default="multiview_readout")
    parser.add_argument("--multiview-width", type=int, default=16)
    parser.add_argument("--feedback-rounds", type=int, default=1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--negatives", type=int, default=256, help="0 for the complete contrastive denominator")
    parser.add_argument("--kmeans-repeats", type=int, default=10)
    parser.add_argument("--retrieval-block", type=int, default=256)
    parser.add_argument("--fidelity-tolerance", type=float, default=.35)
    parser.add_argument("--baseline-probe", choices=("adam-calibrated", "unit-ridge"), default="adam-calibrated",
                        help="native embedding classifier; unit-ridge matches the depth-concatenation study")
    parser.add_argument("--save-embeddings", action="store_true")
    parser.add_argument("--paired-repeats", action="store_true",
                        help="pair each encoder seed with the same-index 10/10/80 split; WikiCS uses official masks")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.studies = STUDIES if "all" in args.studies else args.studies
    if args.baseline_probe == "unit-ridge" and (
            set(args.studies) != {"classification"} or set(args.methods) - {"dgi", "hpool-local"}):
        parser.error("unit-ridge requires --studies classification and native DGI or HPool-local embeddings")
    for values in (args.encoder_seeds, args.split_seeds, args.datasets, args.methods, args.wiki_splits):
        if len(values) != len(set(values)):
            parser.error("duplicate datasets, methods, seeds or split IDs")
    if any(v < 0 or v >= 2**32 for v in (*args.encoder_seeds, *args.split_seeds)):
        parser.error("seeds must be in [0, 2^32)")
    if args.paired_repeats and (args.encoder_seeds != args.split_seeds):
        parser.error("paired repeats require identical ordered encoder-seed and split-seed lists")
    if min(args.kmeans_repeats, args.probe_epochs, args.retrieval_block) < 1:
        parser.error("repeats, probe epochs and block size must be positive")
    if not np.isfinite(args.fidelity_tolerance) or args.fidelity_tolerance < 0:
        parser.error("fidelity tolerance must be finite and nonnegative")
    if args.feedback_rounds < 0:
        parser.error("feedback rounds must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in the selected Python environment")
    plan = build_plan(args.studies, args.methods, epochs=args.epochs, dim=args.dim,
                      negatives=args.negatives, lr=args.lr)
    if not plan:
        parser.error("no eligible method for the selected studies")
    folder = args.output or Path("runs") / ("representations-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        parser.error(f"choose an empty output directory to preserve existing results: {folder}")
    manifest = {"status": "running", "arguments": {k: str(v) if isinstance(v, Path) else v
                                                     for k, v in vars(args).items()},
                "budget_selection_protocol": SELECTION_PROTOCOL,
                "budget_selection_objective": SELECTION_OBJECTIVE,
                "budget_feedback_selection_scope": FEEDBACK_REFINEMENT_SCOPE,
                "budget_feedback_acceptance_rule": FEEDBACK_ACCEPTANCE_RULE,
                "budget_merge_objective": args.merge_objective,
                "budget_column_objective": args.column_objective,
                "budget_feedback_rounds": args.feedback_rounds,
                "budget_multiview_width": args.multiview_width,
                "budget_readout_dim": args.dim,
                "python": sys.executable, "platform": platform.platform(), "torch": torch.__version__,
                "cuda_version": torch.version.cuda, "numpy": np.__version__, "scipy": scipy.__version__,
                "baseline_calibration": ("Uncalibrated centered ridge with unit rows and fixed penalty 0.1."
                                         if args.baseline_probe == "unit-ridge" else
                                         "Stratified splits, including fresh WikiCS splits, use train/validation-only "
                                         "calibration. Official WikiCS masks use the stopping and validation sets "
                                         "without deployment-prior correction."),
                "sklearn": sklearn.__version__, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "paired_repeats_protocol": ("same-index encoder/split seed; class-stratified 10/10/80 masks for non-Wiki graphs; "
                                             "official same-index WikiCS masks"
                                             if args.paired_repeats else None),
                "settings": [{"id": i, **asdict(s), "reports": entries} for i, (s, entries) in enumerate(plan.items())]}
    _json(folder / "manifest.json", manifest)
    report = StudyReport(folder / "tables")
    try:
        for dataset in args.datasets:
            dataset_folder = folder / dataset
            dataset_folder.mkdir()
            graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file,
                                         seeds=args.split_seeds,
                                         wiki_split_protocol=args.wiki_split_protocol)
            if args.paired_repeats:
                available = {s.index: s for s in graph.splits}
                if dataset == "wikics" and not set(args.encoder_seeds).issubset(available):
                    raise ValueError("paired encoder seeds require their matching official WikiCS split IDs")
                splits = [(_reference_split(graph, seed) if dataset != "wikics" else available[seed])
                          for seed in args.encoder_seeds]
                graph = replace(graph, splits=tuple(splits))
            else:
                splits = [s for s in graph.splits if dataset != "wikics" or s.index in args.wiki_splits]
            _save_splits(dataset_folder, graph, splits)
            for seed in args.encoder_seeds:
                evaluation_graph = (replace(graph, splits=(next(s for s in splits if s.index == seed),))
                                    if args.paired_repeats else graph)
                seed_folder = dataset_folder / f"seed-{seed}"
                seed_folder.mkdir()
                budgets = {}
                for index, (setting, entries) in enumerate(plan.items()):
                    run = seed_folder / f"{index:03d}-{setting.method}"
                    run.mkdir()
                    print(f"{dataset}, seed {seed}, setting {index + 1}/{len(plan)}: {setting.method}", flush=True)
                    if setting.method == "gcn":
                        _supervised(evaluation_graph,
                                    list(evaluation_graph.splits) if args.paired_repeats else splits,
                                    setting, entries, seed, run, args, report)
                    else:
                        _unsupervised(evaluation_graph,
                                      list(evaluation_graph.splits) if args.paired_repeats else splits,
                                      setting, entries, seed, run, args, report, budgets)
                report.save()
                budgets.clear()
            del graph
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="interrupted", error_type=type(error).__name__, error=str(error))
        _json(folder / "manifest.json", manifest)
        report.save()
        raise
    manifest["status"] = "complete"
    _json(folder / "manifest.json", manifest)
    print(f"Saved study to {folder.resolve()}")


if __name__ == "__main__":
    main()

