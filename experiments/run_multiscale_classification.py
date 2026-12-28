"""Paired 0/2/4-hop readout classification under MULTISCALE_CLASSIFICATION_PROTOCOL.md."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import monotonic, sleep

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from graphcompress.anchor_interpolation import AnchorLift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.diffusion_readout import _project_features, depth_blocks_from_operator, normalized_symmetric_operator
from graphcompress.multiscale_probe import FUSIONS, RIDGE_PENALTY, fit_centered_ridge, fuse_depths, normalized_depths
from .representation_eval import score_nodes
from .representation_plan import DATASETS
from .run_frozen_revision import load_representation_input
from .run_matched_galerkin import _read_json, _write_csv, _write_json
from .run_representation_study import _save_splits


FULL, ANCHOR, GALERKIN = REPRESENTATIONS = ("full_graph_reference", "project_two_anchor", "degree_galerkin")
FIXED, EQUAL, CONCAT = FUSIONS
METRICS = ("test_accuracy", "test_macro_f1")
DIM = 128
PROTOCOL = "paired-diffusion-depth-classification-2026-12-09"
FIVE_GRAPH_MEAN = "five_graph_mean"
PHASES = {
    "development": ((0, 1, 2), tuple(range(20, 30)), Path("runs/paper-fivegraph-v7/budget-adaptive"),
                    Path("runs/paper-fivegraph-v9/matched-degree-galerkin"),
                    Path("runs/paper-fivegraph-v10/multiscale-development")),
    "confirmation": ((3, 4, 5), tuple(range(30, 40)), Path("runs/paper-fivegraph-v11/budget-adaptive"),
                     Path("runs/paper-fivegraph-v11/matched-codec-confirmation"),
                     Path("runs/paper-fivegraph-v11/multiscale-confirmation")),
}
PRIMARY = (ANCHOR, CONCAT, ANCHOR, FIXED)
CONTRASTS = tuple(
    (rep, method, rep, reference) for rep in REPRESENTATIONS
    for method, reference in ((CONCAT, FIXED), (CONCAT, EQUAL), (EQUAL, FIXED))
) + tuple(
    (rep, fusion, reference, fusion) for rep, reference in ((ANCHOR, FULL), (GALERKIN, FULL), (ANCHOR, GALERKIN))
    for fusion in FUSIONS
) + ((ANCHOR, CONCAT, FULL, FIXED), (ANCHOR, CONCAT, FULL, EQUAL))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_budget(folder, graph, wait_minutes):
    # The budget writer publishes the candidate record before the component files and the lift last.
    deadline = monotonic() + 60 * wait_minutes
    announced = False
    while True:
        try:
            meta = _read_json(folder / "candidates.json")
            selected = meta["candidates"][meta["selected_index"]]
            if (not meta["selected_index"] or
                    (folder / "lift.npz").stat().st_size == selected["actual_lift_file_bytes"]):
                break
        except (FileNotFoundError, ValueError):
            pass
        if monotonic() >= deadline:
            raise FileNotFoundError(f"frozen budget has not finished writing: {folder}")
        if not announced:
            print(f"Waiting for the frozen budget {folder}", flush=True)
            announced = True
        sleep(min(10, max(0, deadline - monotonic())))
    if (meta["policy"] != "adaptive" or meta["tolerance"] != .35 or meta["multiview_width"] != 16
            or meta.get("anchor_fit_objective", "raw_sse") != "raw_sse"
            or selected.get("anchor_fit_objective", "raw_sse") != "raw_sse"):
        raise ValueError(f"incompatible budget policy in {folder}")
    adjacency, features, owner, selected = load_representation_input(
        folder, graph, expected_readout_dim=DIM, expected_merge_objective="multiview",
        expected_column_objective="multiview_readout", expected_feedback_rounds=1)
    if meta["selected_index"]:
        with np.load(folder / "maps.npz", allow_pickle=False) as maps:
            centers, columns = maps["centers"], maps["columns"]
    else:
        centers, columns = np.arange(len(owner)), np.arange(graph.features.shape[1])
    return meta, selected, adjacency, features, owner, centers, columns


def archive_for_seed(root, graph, seed, budget_folder, selected_index):
    source = root / graph.name / f"seed-{seed}"
    if (source / "budget.json").is_file():
        info = _read_json(source / "budget.json")
        if (Path(info["budget_folder"]).resolve() != budget_folder.resolve()
                or info["selected_index"] != selected_index):
            raise ValueError(f"archive uses a different frozen budget: {source}")
        return source / "artifacts"
    if (source / "original").is_dir():
        info = _read_json(root / "manifest.json")
        args = info["arguments"]
        if (info.get("protocol") != "matched-lossless-quotient-storage-v1"
                or Path(args["budget_root"]).resolve() != budget_folder.parents[2].resolve()
                or graph.name not in args["datasets"] or seed not in args["encoder_seeds"]):
            raise ValueError(f"codec package uses a different frozen budget: {source}")
        return source / "original"
    return None


def archived_artifact(source, representation, graph, features, seed):
    if source is None or not (source / representation / "model.json").is_file():
        return None
    folder = source / representation
    metadata = _read_json(folder / "model.json")
    if (metadata["method"] != representation or metadata["readout_dim"] != DIM
            or metadata["readout_seed"] != seed or metadata["source_node_count"] != len(graph.node_ids)
            or metadata["source_feature_count"] != graph.features.shape[1]
            or tuple(metadata["feature_shape"]) != features.shape):
        raise ValueError(f"archive does not match the input coordinates: {folder}")
    return folder


def projection_basis(features, seed, archived, local):
    n, width = features.shape
    if width <= 1024:
        return None, None
    path = (archived if archived is not None else local) / "readout_basis.npy"
    if archived is not None or path.exists():
        basis = np.load(path, allow_pickle=False)
    else:
        _, basis = _project_features(features, DIM, seed)
        local.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, basis.astype(np.float32, copy=False), allow_pickle=False)
        temporary.replace(path)
    if (basis.dtype != np.float32 or basis.shape != (min(3 * DIM, width - 1, n - 1), width)
            or not np.isfinite(basis).all()):
        raise ValueError(f"invalid fitted feature projection: {path}")
    return basis, str(path)


def depth_blocks(rep, graph, seed, compact, archived, output, budget_folder, selected_index):
    adjacency, features, owner, centers, columns = compact
    if rep == FULL:
        adjacency, features = graph.adjacency, graph.features
    local = output / "artifacts" / rep
    quotient_path = lift_path = None
    if rep == GALERKIN:
        quotient_path = (archived if archived is not None else local) / "degree_quotient.npz"
        if archived is None and not quotient_path.exists():
            # source_features supplies X for the actual C.T @ X stored in the archive.
            quotient = DegreeQuotient.from_graph(graph.adjacency, features, owner, centers, columns,
                                                 graph.features.shape[1], source_features=graph.features)
            quotient.save(quotient_path)
            del quotient
        quotient = DegreeQuotient.load(quotient_path)
        if (quotient.feature_transform != "degree_galerkin" or quotient.source_feature_count != graph.features.shape[1]
                or not np.array_equal(quotient.owner, owner) or not np.array_equal(quotient.centers, centers)
                or not np.array_equal(quotient.columns, columns)):
            raise ValueError(f"degree-mass coordinates or maps differ from the frozen budget: {quotient_path}")
        features = quotient.features
    basis, basis_path = projection_basis(features, seed, archived, local)
    if rep == GALERKIN:
        blocks, _ = quotient.readouts(dim=DIM, seed=seed, basis=basis, mass_lift=True, depth_blocks=True)
    else:
        if basis is not None:
            projected = np.asarray(features @ basis.T, dtype=np.float32)
        else:
            projected = features.toarray() if sparse.issparse(features) else features
        blocks = depth_blocks_from_operator(normalized_symmetric_operator(adjacency), projected)
        if rep == ANCHOR and selected_index:
            lift_path = budget_folder / "lift.npz"
            lift = AnchorLift.load(lift_path, owner)
            if lift.tertiary is not None:
                raise ValueError(f"expected the frozen two-anchor decoder: {lift_path}")
            blocks = lift.apply(blocks)
    return blocks, {"readout_basis": basis_path, "degree_quotient": str(quotient_path) if quotient_path else None,
                    "anchor_lift": str(lift_path) if lift_path else None, "representative_count": int(features.shape[0]),
                    "stored_feature_count": int(features.shape[1]), "projected_width": int(blocks["raw_input"].shape[1])}


def scores_for_readout(graph, embedding):
    rows = []
    classes = int(graph.labels.max()) + 1
    for split in graph.splits:
        train = np.flatnonzero(split.train_mask)
        test = np.flatnonzero(split.test_mask)
        weight, intercept = fit_centered_ridge(embedding[train], graph.labels[train], num_classes=classes)
        scores = score_nodes(embedding @ weight + intercept, test, graph.labels[test])
        rows.append({"split": split.index, "split_seed": split.seed, "embedding_width": int(embedding.shape[1]),
                     "test_accuracy": scores["accuracy"], "test_macro_f1": scores["macro_f1"]})
    return rows


def run_seed(graph, seed, budget_root, archive_root, output, wait_minutes, manifest):
    folder = output / graph.name / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    budget_folder = budget_root / graph.name / f"seed-{seed}" / "budget-adaptive"
    meta, selected, *compact = read_budget(budget_folder, graph, wait_minutes)
    selected_index = meta["selected_index"]
    source = archive_for_seed(archive_root, graph, seed, budget_folder, selected_index)
    _write_json(folder / "budget.json", {
        "budget_folder": str(budget_folder), "selected_index": selected_index, "selected_candidate": selected,
        **{key: meta[key] for key in ("selection_protocol", "policy", "merge_objective", "column_objective",
                                     "feedback_rounds", "multiview_width", "readout_dim", "tolerance")},
        "anchor_fit_objective": meta.get("anchor_fit_objective", "raw_sse"),
    })
    for rep in REPRESENTATIONS:
        path = folder / f"{rep}.result.json"
        features = graph.features if rep == FULL else compact[1]
        archived = archived_artifact(source, rep, graph, features, seed)
        previous = _read_json(path) if path.is_file() else None
        # A concurrently published archive takes precedence on resume. Recompute all three
        # fused embeddings together when their projection or quotient provenance changes.
        if previous is not None and archived is not None:
            for field, needed, filename in (("readout_basis", features.shape[1] > 1024, "readout_basis.npy"),
                                            ("degree_quotient", rep == GALERKIN, "degree_quotient.npz")):
                if needed and Path(previous[field]).resolve() != (archived / filename).resolve():
                    previous = None
                    break
        if previous is None:
            blocks, coordinates = depth_blocks(rep, graph, seed, compact, archived, folder, budget_folder, selected_index)
            unit = normalized_depths(blocks)
            del blocks
            classification = []
            for fusion in FUSIONS:
                embedding = fuse_depths(unit, fusion)
                classification.extend({"fusion": fusion, **row} for row in scores_for_readout(graph, embedding))
                del embedding
            del unit
            _write_json(path, {"dataset": graph.name, "seed": seed, "representation": rep,
                               "selected_index": selected_index, **coordinates, "classification": classification})
            print(f"{graph.name} seed {seed} {rep}: {len(classification)} fits", flush=True)
        manifest["completed_representations"] += 1
        _write_json(output / "manifest.json", manifest)


def store_masks(graph, folder):
    folder.mkdir(exist_ok=True)
    mask_path = folder / "rows.npz"
    if not mask_path.exists() or not (folder / "graph.json").exists():
        _save_splits(folder, graph, graph.splits)
    with np.load(mask_path, allow_pickle=False) as masks:
        if not np.array_equal(masks["source_node_ids"], graph.node_ids):
            raise ValueError(f"saved source node IDs differ: {graph.name}")
        for split in graph.splits:
            if (not np.all(split.train_mask.astype(int) + split.validation_mask + split.test_mask == 1)
                    or not np.all(np.bincount(graph.labels[split.train_mask]) == 20)
                    or not np.all(np.bincount(graph.labels[split.validation_mask]) == 30)):
                raise ValueError(f"invalid class-stratified masks: {graph.name} split {split.seed}")
            for key in ("train_mask", "validation_mask", "test_mask"):
                if not np.array_equal(masks[f"split_{split.index}_{key}"], np.flatnonzero(getattr(split, key))):
                    raise ValueError(f"saved mask differs: {graph.name} split {split.seed} {key}")


def aggregate(output, seeds, splits):
    raw = []
    shape = (len(DATASETS), len(seeds), len(splits))
    grids = {(rep, fusion, metric): np.full(shape, np.nan) for rep in REPRESENTATIONS for fusion in FUSIONS
             for metric in METRICS}
    for g, dataset in enumerate(DATASETS):
        for e, seed in enumerate(seeds):
            for rep in REPRESENTATIONS:
                entry = _read_json(output / dataset / f"seed-{seed}" / f"{rep}.result.json")
                common = {key: entry[key] for key in ("dataset", "seed", "representation", "selected_index",
                                                       "representative_count", "stored_feature_count", "projected_width")}
                if (entry["dataset"], entry["seed"], entry["representation"]) != (dataset, seed, rep):
                    raise ValueError(f"result identity differs: {dataset} {seed} {rep}")
                for row in entry["classification"]:
                    s = splits.index(row["split_seed"])
                    fusion = row["fusion"]
                    if (row["split"] != s or row["embedding_width"] != entry["projected_width"] * (3 if fusion == CONCAT else 1)
                            or np.isfinite(grids[rep, fusion, METRICS[0]][g, e, s])):
                        raise ValueError(f"invalid or duplicate readout record: {dataset} {seed} {row}")
                    for metric in METRICS:
                        grids[rep, fusion, metric][g, e, s] = row[metric]
                    raw.append({**common, **row})
    for key, matrix in grids.items():
        if not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1:
            raise ValueError(f"incomplete or invalid classification grid: {key}")
    _write_csv(output / "classification.csv", raw)

    def summaries(common, values, field, reports):
        # Matrices are encoder x split. The synthetic final dataset is the unweighted graph average.
        means, by_seed, by_split = reports
        seed_means, split_means = values.mean(axis=1), values.mean(axis=0)
        means.append({**common, f"mean_{field}": float(values.mean()),
                      f"min_seed_mean_{field}": float(seed_means.min()), f"max_seed_mean_{field}": float(seed_means.max())})
        by_seed.extend({**common, "seed": seed, field: float(v)} for seed, v in zip(seeds, seed_means))
        by_split.extend({**common, "split": s, "split_seed": splits[s], field: float(v)}
                        for s, v in enumerate(split_means))

    absolute, paired = ([], [], []), ([], [], [])
    observations = []
    for key, matrix in list(grids.items()):
        grids[key] = np.concatenate((matrix, matrix.mean(axis=0, keepdims=True)), axis=0)
    for g, dataset in enumerate((*DATASETS, FIVE_GRAPH_MEAN)):
        for (rep, fusion, metric), grid in grids.items():
            summaries({"dataset": dataset, "representation": rep, "fusion": fusion, "metric": metric},
                      grid[g], "score", absolute)
        for rep, fusion, ref, ref_fusion in CONTRASTS:
            designation = "primary" if (rep, fusion, ref, ref_fusion) == PRIMARY else "secondary"
            for metric in METRICS:
                value, reference = grids[rep, fusion, metric][g], grids[ref, ref_fusion, metric][g]
                difference = value - reference
                common = {"dataset": dataset, "representation": rep, "fusion": fusion, "reference_representation": ref,
                          "reference_fusion": ref_fusion, "metric": metric,
                          "endpoint": designation if metric == "test_accuracy" else "secondary"}
                summaries(common, difference, "difference", paired)
                paired[0][-1].update(mean_value=float(value.mean()), mean_reference=float(reference.mean()))
                if dataset != FIVE_GRAPH_MEAN:
                    observations.extend({**common, "seed": seed, "split": s, "split_seed": split_seed,
                                         "value": float(value[e, s]), "reference": float(reference[e, s]),
                                         "difference": float(difference[e, s])}
                                        for e, seed in enumerate(seeds) for s, split_seed in enumerate(splits))
    _write_csv(output / "paired.csv", observations)
    for prefix, tables in (("classification", absolute), ("paired", paired)):
        for suffix, table in zip(("summary", "seed_means", "split_means"), tables):
            _write_csv(output / f"{prefix}_{suffix}.csv", table)
    return len(raw), len(observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-root", type=Path, help="alternate directory containing the frozen phase budgets")
    parser.add_argument("--output", type=Path, help="write this phase to a new run directory")
    parser.add_argument("--phase", required=True, choices=PHASES)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--wait-for-budgets-minutes", type=float, default=0.)
    parser.add_argument("--archive-root", type=Path, help="matched input artifacts for the same budget and seeds")
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run of this frozen phase")
    args = parser.parse_args()
    if args.cpu_threads < 1 or not np.isfinite(args.wait_for_budgets_minutes) or args.wait_for_budgets_minutes < 0:
        parser.error("supply a positive thread count and a finite nonnegative input wait time")
    seeds, splits, budget_root, default_archive, output = PHASES[args.phase]
    budget_root = args.budget_root or budget_root
    output = args.output or output
    archive_root = args.archive_root or default_archive
    config = {"phase": args.phase, "datasets": list(DATASETS), "encoder_seeds": list(seeds), "split_seeds": list(splits),
              "wiki_split_protocol": "fresh-stratified", "gnnbench_root": str(args.gnnbench_root),
              "wikics_file": str(args.wikics_file), "budget_root": str(budget_root), "archive_root": str(archive_root),
              "output": str(output), "dim": DIM, "cpu_threads": args.cpu_threads, "baseline_probe": "unit-ridge"}
    path = output / "manifest.json"
    if args.resume and path.exists():
        manifest = _read_json(path)
        previous_config = manifest["arguments"].copy()
        previous_archive = previous_config.pop("archive_root")
        scientific_config = {key: value for key, value in config.items() if key != "archive_root"}
        if scientific_config != previous_config or manifest["protocol_id"] != PROTOCOL:
            raise ValueError(f"existing run configuration differs: {path}")
        if previous_archive != str(archive_root):
            manifest.setdefault("previous_archive_roots", []).append(previous_archive)
        manifest["arguments"] = config
        manifest.pop("error", None)
        for key in ("completed_utc", "classification_rows", "paired_metric_rows"):
            manifest.pop(key, None)
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest = {"protocol_id": PROTOCOL, "protocol_file": "experiments/MULTISCALE_CLASSIFICATION_PROTOCOL.md",
                    "created_utc": utc_now(), "arguments": config, "python": sys.executable,
                    "device": "CPU (NumPy/SciPy centered ridge and graph operators)",
                    "representations": list(REPRESENTATIONS), "fusions": list(FUSIONS), "metrics": list(METRICS),
                    "ridge_penalty": RIDGE_PENALTY, "basis_rule": "reuse stored float32 basis; otherwise fit once on this input",
                    "readout": "L2 normalize each lifted 0/2/4-hop block, fuse, then L2 normalize each row",
                    "primary_contrast": list(PRIMARY), "primary_metric": "test_accuracy", "contrasts": list(CONTRASTS),
                    "paired_sign": "value minus reference", "grouping": "three encoder seeds per split, ten splits per encoder; five equal-weight graph means"}
    manifest.update(status="running", completed_representations=0)
    _write_json(path, manifest)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in DATASETS:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file,
                                             seeds=splits, train_per_class=20, validation_per_class=30,
                                             wiki_split_protocol="fresh-stratified")
                store_masks(graph, output / dataset)
                for seed in seeds:
                    run_seed(graph, seed, budget_root, archive_root, output, args.wait_for_budgets_minutes, manifest)
            fits, pairs = aggregate(output, seeds, splits)
        manifest.update(status="complete", completed_utc=utc_now(), classification_rows=fits, paired_metric_rows=pairs)
        print(f"Completed {args.phase}: {fits} classification rows, {pairs} paired metric rows in {output}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="interrupted", error=str(exc))
        raise
    finally:
        _write_json(path, manifest)


if __name__ == "__main__":
    main()
