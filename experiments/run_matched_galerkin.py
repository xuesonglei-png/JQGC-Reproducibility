"""Matched feature and propagation-operator study on the five frozen graph budgets."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
import torch

from graphcompress.anchor_interpolation import AnchorLift, fit_anchor_lift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.cluster_mean_storage import ClusterMeanStorage
from graphcompress.diffusion_readout import (
    READOUTS, _project_features, diffusion_readouts_with_basis,
    normalized_symmetric_operator, readouts_from_operator,
)
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.compile_quotient import save_galerkin_package as _save_degree_galerkin_artifact
from graphcompress.message_passing_quotient import message_passing_quotient
from graphcompress.structure import Partition
from .frozen_calibration import calibrate_logits
from .representation_eval import cluster_nodes, fit_linear_probe, retrieve_nodes, score_nodes
from .representation_plan import DATASETS
from .run_frozen_revision import load_representation_input
from .run_rate_distortion import decoded_rrmse
from .run_representation_study import _save_splits


READOUT_NAME = "raw_sign"
PROBE_EPOCHS = 300
METHODS = ("full_graph_reference", "project_representative", "project_two_anchor",
           "project_two_anchor_equal_relative", "project_two_anchor_raw_sign",
           "mean_project_graph", "mean_qsh", "degree_galerkin")
CORE_METHODS = ("full_graph_reference", "project_two_anchor", "mean_qsh", "degree_galerkin")
SYMMETRIC_CONTROL = "mean_symmetric_galerkin"
PROTOCOL_ID = "matched-quotient-fidelity-v4-equal-relative-anchor-fit"
COORDINATE_TOLERANCE = 5e-5
PAIRS = (
    ("mean_project_graph", "project_representative"),    # change only the representative attributes
    ("mean_qsh", "mean_project_graph"),                  # change only the propagation operator
    ("mean_qsh", "project_representative"),
    ("mean_qsh", "project_two_anchor"),                  # currently deployed frozen project decoder
    ("mean_qsh", "full_graph_reference"),
    ("project_two_anchor", "project_representative"),
    ("project_two_anchor", "full_graph_reference"),
    ("project_two_anchor_equal_relative", "project_two_anchor"),
    ("project_two_anchor_equal_relative", "full_graph_reference"),
    ("project_two_anchor_equal_relative", "degree_galerkin"),
    ("project_two_anchor_raw_sign", "project_two_anchor"),
    ("project_two_anchor_raw_sign", "full_graph_reference"),
    ("project_two_anchor_raw_sign", "degree_galerkin"),
    ("degree_galerkin", "mean_qsh"),
    ("degree_galerkin", "project_two_anchor"),
    ("degree_galerkin", "full_graph_reference"),
)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _load_budget(args, graph, seed):
    folder = args.budget_root / graph.name / f"seed-{seed}" / "budget-adaptive"
    meta = _read_json(folder / "candidates.json")
    adjacency, representative_features, owner, selected = load_representation_input(
        folder,
        graph,
        expected_readout_dim=args.dim,
        expected_merge_objective=args.merge_objective,
        expected_column_objective=args.column_objective,
        expected_feedback_rounds=args.feedback_rounds,
    )
    if meta["selected_index"] == 0:
        centers = np.arange(graph.features.shape[0], dtype=np.intp)
        columns = np.arange(graph.features.shape[1], dtype=np.intp)
    else:
        with np.load(folder / "maps.npz", allow_pickle=False) as maps:
            centers = maps["centers"].astype(np.intp, copy=False)
            columns = maps["columns"].astype(np.intp, copy=False)
    partition = Partition(centers, owner)
    if (adjacency.shape != (len(centers), len(centers))
            or representative_features.shape != (len(centers), len(columns))
            or len(owner) != graph.features.shape[0]):
        raise ValueError(f"{graph.name} seed {seed}: frozen budget dimensions do not match the input graph")
    return adjacency, representative_features, partition, columns, selected, meta, folder


def _make_operators(graph, owner, cluster_sizes):
    qsh = message_passing_quotient(graph.adjacency, owner).tocsr()
    root_sizes = np.sqrt(cluster_sizes.astype(np.float32))
    symmetric = (sparse.diags(root_sizes) @ qsh @ sparse.diags(1. / root_sizes)).tocsr()
    # The source is undirected. Average the two accumulation orders in float32.
    symmetric = ((symmetric + symmetric.T) * np.float32(0.5)).tocsr()
    symmetric.eliminate_zeros()
    symmetric.sort_indices()
    return qsh, symmetric, root_sizes


def _index_dtype(maximum):
    return np.int32 if maximum <= np.iinfo(np.int32).max else np.int64


def _save_feature_matrix(folder, features):
    path = folder / "features.npz"
    if sparse.issparse(features):
        sparse.save_npz(path, sparse.csr_matrix(features), compressed=True)
    else:
        np.savez_compressed(path, matrix_values=np.asarray(features, dtype=np.float32))
    return path


def _save_artifact(folder, *, method, operator_mode, operator, features, feature_storage,
                   basis, partition, columns, source_feature_count, readout_dim, seed,
                   feature_transform, lift=None):
    folder.mkdir(parents=True, exist_ok=True)
    operator_path = folder / ("adjacency.npz" if operator_mode == "adjacency" else "operator.npz")
    sparse.save_npz(operator_path, sparse.csr_matrix(operator), compressed=True)
    if feature_storage is None:
        feature_path = _save_feature_matrix(folder, features)
    else:
        feature_path = folder / "cluster_mean_storage.npz"
        feature_storage.save(feature_path)
    graph_files = [operator_path, feature_path]
    if partition is not None:
        identity_owner = np.array_equal(partition.owner, np.arange(len(partition.owner)))
        identity_columns = np.array_equal(columns, np.arange(source_feature_count))
        if not identity_owner or not identity_columns:
            maps_path = folder / "maps.npz"
            map_dtype = _index_dtype(max(len(partition.owner), len(partition.centers), source_feature_count))
            np.savez_compressed(maps_path, owner=partition.owner.astype(map_dtype, copy=False),
                                centers=partition.centers.astype(map_dtype, copy=False),
                                columns=columns.astype(map_dtype, copy=False))
            graph_files.append(maps_path)
    if lift is not None:
        lift_path = folder / "lift.npz"
        lift.save(lift_path)
        graph_files.append(lift_path)
    files = graph_files.copy()
    basis_bytes = 0
    if basis is not None:
        basis_path = folder / "readout_basis.npy"
        np.save(basis_path, basis.astype(np.float32, copy=False), allow_pickle=False)
        basis_bytes = basis_path.stat().st_size
        files.append(basis_path)
    metadata = {
        "format_version": 2, "method": method, "operator_mode": operator_mode,
        "readout": READOUT_NAME, "readout_dim": readout_dim, "readout_seed": seed,
        "feature_encoding": "cluster_mean_storage" if feature_storage is not None else (
            "scipy_csr_npz" if sparse.issparse(features) else "float32_matrix_values_npz"),
        "feature_storage_encoding": None if feature_storage is None else feature_storage.encoding,
        "feature_transform": feature_transform,
        "lift_fit_objective": (
            "equal_relative_view_error" if method == "project_two_anchor_equal_relative"
            else "raw_sign_relative_error" if method == "project_two_anchor_raw_sign"
            else "raw_sse" if lift is not None else None),
        "readout_basis_input": "stored features decoded to mathematical means or raw float32 rows before mass scaling",
        "decoder": "stored_anchor_lift" if lift is not None else ("hard_owner" if partition is not None else "identity"),
        "mass_coordinates": "multiply projected rows by sqrt(cluster_sizes) before propagation and divide afterwards"
            if method == SYMMETRIC_CONTROL else "none",
        "feature_shape": list(features.shape), "source_feature_count": int(source_feature_count),
        "source_node_count": len(partition.owner) if partition is not None else int(features.shape[0]),
        "representative_count": int(features.shape[0]), "component_files": [p.name for p in files],
    }
    metadata_path = folder / "model.json"
    _write_json(metadata_path, metadata)
    files.append(metadata_path)
    sizes = {p.name: int(p.stat().st_size) for p in files}
    return {
        "files": sizes, "graph_input_file_bytes": int(sum(sizes[p.name] for p in graph_files)),
        "feature_file_bytes": sizes[feature_path.name], "operator_file_bytes": sizes[operator_path.name],
        "fitted_basis_bytes": int(basis_bytes), "metadata_bytes": sizes[metadata_path.name],
        "file_bytes": int(sum(sizes.values())),
    }


def _score_splits(graph, embedding, splits, *, seed, device, epochs):
    records = []
    classes = int(graph.labels.max()) + 1
    for split in splits:
        train = np.flatnonzero(split.train_mask)
        validation = np.flatnonzero(split.validation_mask)
        test = np.flatnonzero(split.test_mask)
        stopping = None if split.stopping_mask is None else np.flatnonzero(split.stopping_mask)
        logits, probe = fit_linear_probe(
            embedding,
            train,
            graph.labels[train],
            num_classes=classes,
            stop_rows=stopping,
            stop_labels=None if stopping is None else graph.labels[stopping],
            epochs=epochs,
            device=device,
            seed=seed,
        )
        calibration = None
        if stopping is None:
            logits, calibration = calibrate_logits(
                logits, train, graph.labels[train], validation, graph.labels[validation]
            )
        scores = score_nodes(logits, test, graph.labels[test])
        records.append({
            "split": split.index,
            "split_seed": split.seed,
            "protocol": split.protocol,
            "test_accuracy": scores["accuracy"],
            "test_macro_f1": scores["macro_f1"],
            "test_map": scores["map"],
            "validation_accuracy": float(np.mean(logits[validation].argmax(axis=1) == graph.labels[validation])),
            "probe": probe,
            "calibration": calibration,
        })
    return records


def _compact_readouts(adjacency, projected_features):
    return readouts_from_operator(normalized_symmetric_operator(adjacency), projected_features)


def _measure(method, *, graph, splits, folder, readouts, basis, operator_mode, operator,
             features, feature_storage, partition, columns, feature_transform, lift,
             full_views, full_basis, dim, seed, device, probe_epochs,
             artifact_override=None, already_lifted=False):
    artifact = artifact_override
    if artifact is None:
        artifact = _save_artifact(
            folder / "artifacts" / method, method=method, operator_mode=operator_mode,
            operator=operator, features=features, feature_storage=feature_storage,
            basis=basis, partition=partition, columns=columns, source_feature_count=graph.features.shape[1],
            readout_dim=dim, seed=seed, feature_transform=feature_transform, lift=lift)
    owner = None if partition is None else partition.owner
    if owner is None:
        errors = dict.fromkeys(READOUTS, 0.)
        embedding = readouts[READOUT_NAME]
    elif already_lifted:
        identity_owner = np.arange(len(owner), dtype=np.int64)
        errors = decoded_rrmse(full_views, full_basis, readouts, basis, columns,
                               lift=None, owner=identity_owner)
        embedding = readouts[READOUT_NAME]
    else:
        errors = decoded_rrmse(full_views, full_basis, readouts, basis, columns, lift=lift, owner=owner)
        embedding = lift.apply(readouts[READOUT_NAME]) if lift is not None else readouts[READOUT_NAME][owner]
    return {
        "dataset": graph.name, "seed": seed, "method": method,
        "reference_only": method == "full_graph_reference", "operator_mode": operator_mode,
        "readout": READOUT_NAME, "embedding_width": int(embedding.shape[1]),
        "representative_count": int(len(partition.centers)) if partition is not None
            else int(readouts[READOUT_NAME].shape[0]), "feature_count": int(features.shape[1]),
        "feature_encoding": (feature_storage.encoding if feature_storage is not None else
                             "degree_quotient_float32" if method == "degree_galerkin" else None),
        "feature_transform": feature_transform, "decoded_readout_rrmse_to_full": errors,
        "serialized_model": artifact,
        "classification": _score_splits(graph, embedding, splits, seed=seed, device=device, epochs=probe_epochs),
        "clustering": cluster_nodes(embedding, graph.labels, seed=seed, repeats=10),
        "retrieval": retrieve_nodes(embedding, graph.labels),
    }


def _run_seed(args, graph, splits, seed, folder, manifest):
    adjacency, representative_features, partition, columns, selected, meta, budget_folder = _load_budget(args, graph, seed)
    means = ClusterMeanStorage.from_features(graph.features, partition.owner, columns)
    mean_features = means.decode()
    qsh, symmetric, root_sizes = _make_operators(graph, partition.owner, means.cluster_sizes)
    _write_json(folder / "budget.json", {
        "budget_folder": str(budget_folder), "selected_index": meta["selected_index"],
        "selection_protocol": meta["selection_protocol"], "merge_objective": meta["merge_objective"],
        "column_objective": meta["column_objective"],
        "anchor_fit_objective": meta.get("anchor_fit_objective", "raw_sse"),
        "feedback_rounds": meta["feedback_rounds"],
        "selected_candidate": selected, "cluster_mean_encoding": means.encoding,
    })
    start = perf_counter()
    full_views, full_basis = diffusion_readouts_with_basis(graph.adjacency, graph.features, dim=args.dim, seed=seed)
    full_seconds = perf_counter() - start
    common = dict(graph=graph, splits=splits, folder=folder, full_views=full_views, full_basis=full_basis,
                  dim=args.dim, seed=seed, device=args.device, probe_epochs=args.probe_epochs)

    def record(method, readout_seconds, *, setup_seconds=0., load_seconds=0.,
               serialized_readout_seconds=0., anchor_fit_seconds=None, artifact_override=None,
               already_lifted=False, **inputs):
        if method not in manifest["methods"]:
            return
        result = _measure(method, **common, artifact_override=artifact_override,
                          already_lifted=already_lifted, **inputs)
        result["readout_seconds"] = readout_seconds
        if setup_seconds:
            result["quotient_compile_seconds"] = setup_seconds
        if load_seconds:
            result["archive_load_seconds"] = load_seconds
        if serialized_readout_seconds:
            result["serialized_readout_seconds"] = serialized_readout_seconds
        if anchor_fit_seconds is not None:
            result["anchor_fit_seconds"] = anchor_fit_seconds
        _write_json(folder / f"{method}.result.json", result)
        manifest["completed_conditions"] += 1
        _write_json(args.output / "manifest.json", manifest)
        print(f"{graph.name} seed {seed}: {method} complete", flush=True)

    record("full_graph_reference", full_seconds, readouts=full_views, basis=full_basis, operator_mode="adjacency",
           operator=graph.adjacency, features=graph.features, feature_storage=None, partition=None,
           columns=np.arange(graph.features.shape[1]), feature_transform="original_X", lift=None)
    start = perf_counter()
    center_views, center_basis = diffusion_readouts_with_basis(adjacency, representative_features, dim=args.dim, seed=seed)
    center_seconds = perf_counter() - start
    center_inputs = dict(readouts=center_views, basis=center_basis, operator_mode="adjacency", operator=adjacency,
                         features=representative_features, feature_storage=None, partition=partition,
                         columns=columns, feature_transform="selected_center_features")
    record("project_representative", center_seconds, **center_inputs, lift=None)
    raw_anchor_fit_seconds = None
    if meta["selected_index"] and meta.get("anchor_fit_objective", "raw_sse") == "raw_sse":
        lift = AnchorLift.load(budget_folder / "lift.npz", partition.owner)
    elif meta["selected_index"]:
        fit_started = perf_counter()
        lift = fit_anchor_lift(
            graph.adjacency, graph.features, partition.owner, partition.centers, columns,
            seed=seed, compact_adjacency=adjacency, compact_features=representative_features,
            readout_dim=args.dim, fit_objective="raw_sse")
        raw_anchor_fit_seconds = perf_counter() - fit_started
    else:
        lift = None
    record("project_two_anchor", center_seconds, anchor_fit_seconds=raw_anchor_fit_seconds,
           **center_inputs, lift=lift)
    if args.method_set == "all":
        if meta["selected_index"]:
            fit_started = perf_counter()
            equal_relative_lift = fit_anchor_lift(
                graph.adjacency, graph.features, partition.owner, partition.centers, columns,
                seed=seed, compact_adjacency=adjacency, compact_features=representative_features,
                readout_dim=args.dim, fit_objective="equal_relative_view_error")
            equal_relative_fit_seconds = perf_counter() - fit_started
        else:
            equal_relative_lift = None
            equal_relative_fit_seconds = 0.
        record("project_two_anchor_equal_relative", center_seconds,
               anchor_fit_seconds=equal_relative_fit_seconds, **center_inputs,
               lift=equal_relative_lift)
        if meta["selected_index"]:
            fit_started = perf_counter()
            raw_sign_lift = fit_anchor_lift(
                graph.adjacency, graph.features, partition.owner, partition.centers, columns,
                seed=seed, compact_adjacency=adjacency, compact_features=representative_features,
                readout_dim=args.dim, fit_objective="raw_sign_relative_error")
            raw_sign_fit_seconds = perf_counter() - fit_started
        else:
            raw_sign_lift = None
            raw_sign_fit_seconds = 0.
        record("project_two_anchor_raw_sign", center_seconds,
               anchor_fit_seconds=raw_sign_fit_seconds, **center_inputs, lift=raw_sign_lift)
        del raw_sign_lift, equal_relative_lift
    del center_inputs, center_views, center_basis

    # Fit once to the unscaled cluster averages. All three mean-attribute operators
    # consequently see the same columns, singular vectors and latent coordinates.
    start = perf_counter()
    projected, mean_basis = _project_features(mean_features, args.dim, seed)
    projection_seconds = perf_counter() - start
    mean_inputs = dict(basis=mean_basis, features=mean_features, feature_storage=means, partition=partition,
                       columns=columns, feature_transform="cluster_mean_QX", lift=None)
    start = perf_counter()
    project_views = _compact_readouts(adjacency, projected)
    project_seconds = projection_seconds + perf_counter() - start
    record("mean_project_graph", project_seconds, readouts=project_views, operator_mode="adjacency",
           operator=adjacency, **mean_inputs)
    del project_views
    start = perf_counter()
    qsh_views = readouts_from_operator(qsh, projected)
    qsh_seconds = projection_seconds + perf_counter() - start

    # U = H M^(-1/2) is an orthonormal basis. For each polynomial readout p,
    # M^(-1/2) p(U^T S U) M^(1/2) QX equals p(QSH) QX in the QX coordinates.
    mass = root_sizes[:, None]
    symmetric_views = readouts_from_operator(symmetric, mass * projected)
    for view in symmetric_views.values():
        view /= mass
    equivalence = {}
    for name in READOUTS:
        exact_coordinate = qsh_views[name]
        numerical_difference = symmetric_views[name] - exact_coordinate
        rrmse = float(np.linalg.norm(numerical_difference) / max(float(np.linalg.norm(exact_coordinate)), 1e-12))
        equivalence[name] = {"relative_frobenius_difference": rrmse,
                             "max_absolute_difference": float(np.max(np.abs(numerical_difference)))}
    symmetric_artifact = _save_artifact(folder / "artifacts" / SYMMETRIC_CONTROL, method=SYMMETRIC_CONTROL,
        operator_mode="operator", operator=symmetric, features=mean_features, feature_storage=means,
        basis=mean_basis, partition=partition, columns=columns, source_feature_count=graph.features.shape[1],
        readout_dim=args.dim, seed=seed, feature_transform="M^(1/2) times projected QX; decode with M^(-1/2)")
    coordinate_pass = all(np.isfinite(item["relative_frobenius_difference"]) and
                          item["relative_frobenius_difference"] <= COORDINATE_TOLERANCE
                          for item in equivalence.values())
    _write_json(folder / "coordinate_equivalence.json", {
        "dataset": graph.name, "seed": seed, "method": SYMMETRIC_CONTROL, "reference_method": "mean_qsh",
        "scope": "all compact rows in common mean coordinates before the identical owner lift",
        "tolerance": COORDINATE_TOLERANCE, "passed": coordinate_pass,
        "readout_differences": equivalence, "serialized_model": symmetric_artifact,
    })
    if not coordinate_pass:
        raise ArithmeticError(f"{graph.name} seed {seed}: Galerkin coordinate discrepancy exceeds {COORDINATE_TOLERANCE}")
    del symmetric_views
    record("mean_qsh", qsh_seconds, readouts=qsh_views, operator_mode="operator", operator=qsh, **mean_inputs)

    start = perf_counter()
    degree_quotient = DegreeQuotient.from_graph(
        graph.adjacency, means, partition.owner, partition.centers, columns,
        graph.features.shape[1], source_features=graph.features)
    quotient_compile_seconds = perf_counter() - start
    start = perf_counter()
    _, degree_basis = degree_quotient.readouts(dim=args.dim, seed=seed, mass_lift=True)
    degree_seconds = perf_counter() - start
    degree_artifact_folder = folder / "artifacts" / "degree_galerkin"
    degree_artifact = _save_degree_galerkin_artifact(
        degree_artifact_folder, degree_quotient, degree_basis,
        readout_dim=args.dim, seed=seed)
    start = perf_counter()
    degree_quotient = DegreeQuotient.load(degree_artifact_folder / "degree_quotient.npz")
    archive_load_seconds = perf_counter() - start
    stored_basis_path = degree_artifact_folder / "readout_basis.npy"
    stored_basis = np.load(stored_basis_path, allow_pickle=False) if stored_basis_path.is_file() else None
    start = perf_counter()
    degree_views, loaded_basis = degree_quotient.readouts(
        dim=args.dim, seed=seed, mass_lift=True, basis=stored_basis)
    serialized_readout_seconds = perf_counter() - start
    stored_reference_basis = None if degree_basis is None else degree_basis.astype(np.float32, copy=False)
    if ((stored_reference_basis is None) != (loaded_basis is None)
            or (stored_reference_basis is not None
                and not np.array_equal(stored_reference_basis, loaded_basis))):
        raise ArithmeticError(f"{graph.name} seed {seed}: serialized feature basis changed on reload")
    record("degree_galerkin", degree_seconds, setup_seconds=quotient_compile_seconds,
           load_seconds=archive_load_seconds, serialized_readout_seconds=serialized_readout_seconds,
           artifact_override=degree_artifact, already_lifted=True,
           readouts=degree_views, basis=loaded_basis, operator_mode="degree_mass_galerkin",
           operator=degree_quotient.flow, features=degree_quotient.features,
           feature_storage=None, partition=partition, columns=columns,
           feature_transform="exact degree-mass Galerkin coordinates", lift=None)


def _collect_tables(output):
    classifications, clusterings, retrievals, storage, fidelity, coordinates = [], [], [], [], [], []
    storage_fields = ("graph_input_file_bytes", "feature_file_bytes", "operator_file_bytes",
                      "fitted_basis_bytes", "metadata_bytes", "file_bytes")
    for path in sorted(output.glob("*/seed-*/*.result.json")):
        result = _read_json(path)
        keys = {key: result[key] for key in ("dataset", "seed", "method")}
        for split in result["classification"]:
            classifications.append({**keys, **{key: split[key] for key in (
                "split", "split_seed", "test_accuracy", "test_macro_f1", "test_map", "validation_accuracy")}})
        clusterings.append({**keys, **{key: result["clustering"][key] for key in (
            "nmi", "nmi_std", "homogeneity", "homogeneity_std")}})
        retrievals.append({**keys, **{key: result["retrieval"][key] for key in (
            "sim_at_5", "sim_at_10", "ambiguous_cutoff_fraction_at_5", "ambiguous_cutoff_fraction_at_10")}})
        fidelity.append({**keys, **result["decoded_readout_rrmse_to_full"]})
        storage.append({**keys, **{key: result["serialized_model"][key] for key in storage_fields},
                        "readout_seconds": result["readout_seconds"],
                        "anchor_fit_seconds": result.get("anchor_fit_seconds"),
                        "feature_count": result["feature_count"],
                        "representative_count": result["representative_count"]})
    for path in sorted(output.glob("*/seed-*/coordinate_equivalence.json")):
        control = _read_json(path)
        for name, detail in control["readout_differences"].items():
            coordinates.append({"dataset": control["dataset"], "seed": control["seed"], "readout": name,
                                **detail, "tolerance": control["tolerance"], "passed": control["passed"]})
    _write_csv(output / "coordinate_equivalence.csv", coordinates)
    full_sizes = {(row["dataset"], row["seed"]): row for row in storage if row["method"] == "full_graph_reference"}
    for row in storage:
        full_size = full_sizes[(row["dataset"], row["seed"])]
        row["graph_input_file_ratio_to_full"] = row["graph_input_file_bytes"] / full_size["graph_input_file_bytes"]
        row["fitted_readout_package_ratio_to_full"] = row["file_bytes"] / full_size["file_bytes"]

    studies = (
        ("classification", classifications, ("test_accuracy", "test_macro_f1", "test_map")),
        ("clustering", clusterings, ("nmi", "homogeneity")),
        ("retrieval", retrievals, ("sim_at_5", "sim_at_10", "ambiguous_cutoff_fraction_at_10")),
        ("fidelity", fidelity, READOUTS),
        ("storage", storage, ("file_bytes", "graph_input_file_bytes", "graph_input_file_ratio_to_full")),
    )
    paired = []
    for study, rows, metrics in studies:
        _write_csv(output / f"{study}.csv", rows)
        datasets = sorted({(row["dataset"], row["seed"], row.get("split", "")) for row in rows})
        by_method = {(row["dataset"], row["seed"], row.get("split", ""), row["method"]): row for row in rows}
        for dataset, seed, split in datasets:
            for method, reference_method in PAIRS:
                key = (dataset, seed, split)
                if (*key, method) not in by_method or (*key, reference_method) not in by_method:
                    continue
                value, reference = by_method[(*key, method)], by_method[(*key, reference_method)]
                for metric in metrics:
                    paired.append({"study": study, "dataset": dataset, "seed": seed, "split": split,
                                   "split_seed": value.get("split_seed"), "method": method,
                                   "reference_method": reference_method, "metric": metric,
                                   "reference": reference[metric], "value": value[metric],
                                   "difference": value[metric] - reference[metric]})
    _write_csv(output / "paired.csv", paired)
    grouped = {}
    for row in paired:
        key = (row["study"], row["dataset"], row["method"], row["reference_method"], row["metric"])
        grouped.setdefault(key, {}).setdefault(row["seed"], []).append(row["difference"])
    summary = []
    for key, seed_values in sorted(grouped.items()):
        means = np.asarray([np.mean(values) for values in seed_values.values()], dtype=np.float64)
        summary.append({"study": key[0], "dataset": key[1], "method": key[2], "reference_method": key[3],
                        "metric": key[4], "seeds": len(means), "mean_difference": float(means.mean()),
                        "min_seed_mean": float(means.min()), "max_seed_mean": float(means.max()),
                        "positive_seed_means": int(np.count_nonzero(means > 0))})
    _write_csv(output / "paired_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="reuse complete graph/seed blocks from the same protocol")
    parser.add_argument("--wait-for-budgets", type=float, default=0., metavar="MINUTES")
    parser.add_argument("--method-set", choices=("all", "core"), default="all",
                        help="core pairs the full graph, frozen two-anchor, cluster mean QSH and degree Galerkin")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--encoder-seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--split-seeds", nargs="+", type=int, default=tuple(range(10, 20)))
    parser.add_argument("--wiki-split-protocol", choices=("official", "fresh-stratified"), default="official")
    parser.add_argument("--wiki-splits", nargs="+", type=int, default=None,
                        help="indices in the selected protocol; default uses every available mask")
    parser.add_argument("--budget-root", type=Path, default=Path("runs/paper-fivegraph-v7/budget-adaptive"))
    parser.add_argument("--merge-objective", choices=("spatial", "multiview"), default="multiview")
    parser.add_argument("--column-objective", choices=("raw_sse", "multiview_readout"), default="multiview_readout")
    parser.add_argument("--feedback-rounds", type=int, default=1)
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--output", type=Path, default=Path("runs/paper-fivegraph-v10/matched-equal-relative-lift"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--probe-epochs", type=int, default=PROBE_EPOCHS)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--evaluation-role", choices=("exploratory", "confirmation"),
                        default="exploratory")
    args = parser.parse_args()
    wiki_count = 20 if args.wiki_split_protocol == "official" else len(args.split_seeds)
    if args.wiki_splits is None:
        args.wiki_splits = list(range(wiki_count))

    if (len(set(args.datasets)) != len(args.datasets)
            or len(set(args.encoder_seeds)) != len(args.encoder_seeds)
            or len(set(args.split_seeds)) != len(args.split_seeds)
            or len(set(args.wiki_splits)) != len(args.wiki_splits)
            or any(index < 0 or index >= wiki_count for index in args.wiki_splits)
            or args.cpu_threads < 1 or args.probe_epochs < 1 or args.dim < 1
            or args.feedback_rounds < 0 or not np.isfinite(args.wait_for_budgets) or args.wait_for_budgets < 0
            or any(seed < 0 or seed >= 2**32 for seed in (*args.encoder_seeds, *args.split_seeds))):
        parser.error("supply unique datasets and seeds, positive dimensions and thread limits, and nonnegative feedback rounds")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("requested CUDA device is unavailable")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in ("resume", "wait_for_budgets")}
    config = json.loads(json.dumps(config))
    methods = METHODS if args.method_set == "all" else CORE_METHODS
    classification_protocol = [
        f"An Adam linear probe is fitted on frozen {READOUT_NAME} embeddings using identical node masks across methods."
    ]
    stratified_datasets = [name for name in args.datasets
                           if name != "wikics" or args.wiki_split_protocol == "fresh-stratified"]
    if stratified_datasets:
        classification_protocol.append(
            f"Datasets with fresh stratified splits ({', '.join(stratified_datasets)}) use the final probe epoch. "
            "Validation cross-entropy selects the temperature. EM estimates the target class prior from predictions "
            "on nodes outside the training and validation masks. Validation class recalls weighted by this prior "
            "select the strength of the class-prior correction to the logits."
        )
    if "wikics" in args.datasets and args.wiki_split_protocol == "official":
        classification_protocol.append(
            "WikiCS uses the official masks. Minimum stopping-mask cross-entropy selects the probe checkpoint. "
            "Validation and test scores use its unadjusted logits."
        )
    manifest = {
        "status": "running", "protocol_id": PROTOCOL_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "torch_version": str(torch.__version__),
        "device": str(torch.cuda.get_device_name(args.device)) if args.device.startswith("cuda") else "CPU",
        "arguments": config,
        "evaluation_role": args.evaluation_role,
        "methods": list(methods), "paired_contrasts": [pair for pair in PAIRS if all(m in methods for m in pair)],
        "equivalence_control": SYMMETRIC_CONTROL, "coordinate_relative_tolerance": COORDINATE_TOLERANCE,
        "operator_definitions": {
            "source": "S = D^(-1/2) (A + I) D^(-1/2)",
            "cluster_average": "Q = M^(-1) H^T",
            "qsh": "B = Q S H, applied directly without re-normalizing B",
            "symmetric_galerkin": "M^(-1/2) H^T S H M^(-1/2), derived by a mass similarity transform of B",
            "symmetric_galerkin_coordinates": "Fit SVD once on QX when required. Multiply those same projected rows by M^(1/2) before propagation and divide by M^(1/2) afterwards. This basis-change control duplicates QSH mathematically and is excluded from performance contrasts.",
            "degree_galerkin": "C = D^(1/2) H (H.T D H)^(-1/2), Xc = C.T X, Sc = C.T S C; propagate on Sc and decode with C.",
        },
        "feature_storage": "mean-based methods use per-cluster integer counts when lossless and float32 means otherwise; degree_galerkin stores float32 C.T@X coordinates",
        "classification_protocol": " ".join(classification_protocol),
        "mapping_protocol": "operator and feature ablations share the hard owner map; legacy project control uses its frozen raw-SSE two-anchor decoder; equal-relative project control refits only the two-anchor coefficients on the same partition, centers and columns; degree_galerkin uses its exact degree-mass Galerkin projection and lift",
        "anchor_lift_objective": "compare the frozen raw_sse map with two label-free refits on identical fixed graphs: equal_relative_view_error normalizes each readout by its full-graph Frobenius norm, while raw_sign_relative_error fits only the primary raw_sign view after the same normalization",
        "fidelity_protocol": "SGC2, SGC4 and fixed mixture are compared against the corresponding full-graph readout in original node and vocabulary coordinates, with separate SVD decoders and zero extension of omitted columns",
        "timing_scope": "feature projection and propagation; elapsed CPU time excludes budgeting, decoding, downstream fitting, serialization, and fidelity evaluation",
        "storage_protocol": "graph_input_file_bytes includes operator/adjacency, feature representation, maps and any lift. Baseline components use DEFLATE NPZ throughout. degree_galerkin uses its self-contained integer-flow NPZ with all maps, degrees and projected features. Fitted SVD basis NPY and model.json are separately measured and included only in file_bytes and fitted package ratios. No classifier weights or evaluation outputs enter either total. All byte counts are measured from saved files.",
        "completed_conditions": 0,
    }
    if args.resume:
        previous = _read_json(args.output / "manifest.json")
        if previous['arguments'] != config or previous['protocol_id'] != PROTOCOL_ID or previous['methods'] != list(methods):
            parser.error('resume requires matching protocol, methods, and arguments')
        manifest['created_utc'] = previous['created_utc']
    _write_json(args.output / "manifest.json", manifest)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = load_benchmark_graph(
                    dataset,
                    gnnbench_root=args.gnnbench_root,
                    wikics_file=args.wikics_file,
                    seeds=args.split_seeds,
                    wiki_split_protocol=args.wiki_split_protocol,
                )
                splits = tuple(
                    split for split in graph.splits
                    if dataset != "wikics" or split.index in args.wiki_splits
                )
                if dataset == "wikics" and {split.index for split in splits} != set(args.wiki_splits):
                    raise ValueError("requested WikiCS split indexes are unavailable under this protocol")
                dataset_folder = args.output / dataset
                dataset_folder.mkdir(exist_ok=args.resume)
                if args.resume and (dataset_folder / 'rows.npz').is_file():
                    with np.load(dataset_folder / 'rows.npz', allow_pickle=False) as saved:
                        if not np.array_equal(saved['source_node_ids'], graph.node_ids):
                            raise ValueError('source rows differ from the saved classification grid')
                        for split in splits:
                            for key in ('train_mask', 'validation_mask', 'test_mask', 'stopping_mask'):
                                mask = getattr(split, key)
                                if mask is not None and not np.array_equal(saved[f'split_{split.index}_{key}'], np.flatnonzero(mask)):
                                    raise ValueError('resume masks differ from the saved classification grid')
                else:
                    _save_splits(dataset_folder, graph, splits)
                for seed in args.encoder_seeds:
                    seed_folder = dataset_folder / f"seed-{seed}"
                    seed_folder.mkdir(exist_ok=args.resume)
                    if args.resume and all((seed_folder / f'{m}.result.json').is_file() for m in methods):
                        for m in methods:
                            result = _read_json(seed_folder / f'{m}.result.json')
                            if ((result['dataset'], result['seed'], result['method']) != (dataset, seed, m)
                                    or [s['split_seed'] for s in result['classification']] != [s.seed for s in splits]):
                                raise ValueError(f'incompatible result in {seed_folder}')
                        manifest['completed_conditions'] += len(methods)
                        _write_json(args.output / 'manifest.json', manifest)
                        continue
                    if args.wait_for_budgets:
                        from .measure_quotient_codec import _budget_metadata
                        _budget_metadata(args.budget_root / dataset / f'seed-{seed}' / 'budget-adaptive', args.wait_for_budgets)
                    _run_seed(args, graph, splits, seed, seed_folder, manifest)
        expected = len(args.datasets) * len(args.encoder_seeds) * len(methods)
        if manifest["completed_conditions"] != expected:
            raise RuntimeError(f"incomplete result grid: expected {expected} scores")
        _collect_tables(args.output)
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="interrupted", error=str(exc))
        raise
    finally:
        _write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()


