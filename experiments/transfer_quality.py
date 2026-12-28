"""Cross-fitted source-domain quality comparison. Does not load the official test split."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
import torch

from graphcompress.frozen_model import FrozenModel, fit_source_model, transition_matrix
from graphcompress.deploy import compile_artifacts
from graphcompress.learning import classification_metrics
from graphcompress.portable import SourcePolicy, fit_policy
from graphcompress.ppi_data import PPI_SHA256, PPI_URL, cached_archive, load_ppi
from graphcompress.serve import load_bundle
from graphcompress.transfer_operator import reweight_adjacency


MODES = ("original", "balanced", "contrast")
METRICS = ("micro_f1", "macro_f1", "map")
PAIRS = (("original", "balanced"), ("balanced", "contrast"), ("original", "contrast"))
ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_RELEASE = ROOT / "runs" / "ppi-release"
CODE_FILES = ("experiments/transfer_quality.py", "graphcompress/transfer_operator.py",
              "graphcompress/ppi_data.py", "graphcompress/frozen_model.py", "graphcompress/learning.py",
              "graphcompress/portable.py", "graphcompress/deploy.py", "graphcompress/exact_graph.py", "graphcompress/serve.py")
PROTOCOL = {
    "dataset": "Stanford GraphSAGE PPI; published GAT tissue grouping", "archive_url": PPI_URL, "archive_sha256": PPI_SHA256,
    "pool_graph_ids": list(range(1, 21)), "fold_rule": "(graph_id - 1) % 4, fixed before training",
    "outer_folds": [[i for i in range(1, 21) if (i-1) % 4 == f] for f in range(4)],
    "fits_per_mode_per_fold": 1, "source_train_per_fold": 15, "heldout_graphs_per_fold": 5,
    "training": {"seed": 17, "hidden": 64, "epochs": 20, "learning_rate": .005}, "threads": 1,
    "operators": {"original": "w_ij", "balanced": "w_ij/sqrt(d_i*d_j), d_i=sum_j w_ij before adding loops",
                  "contrast": "balanced_ij*exp(cos(x_i,x_j)), cosine=0 for zero-norm endpoints"},
    "inference": "append unit self loops and row-normalize the chosen operator for both GNN layers",
    "metrics": list(METRICS), "ap": "mean AP over label channels with any positive in each held-out tissue",
    "difference": "candidate minus reference, equally weighted tissues, no node pooling",
    "acceptance": {"min_mean_map_gain": .005, "min_mean_micro_f1_gain": 0., "each_fold_mean_map_gain_strictly_positive": True},
    "decision": "promote contrast only if both versus balanced and versus original pass; otherwise promote balanced if versus original passes; otherwise reuse original release",
    "post_selection": "refit selected improved branch once on all 20 training tissues; use A/X only of 21/22 to select fixed snapshot rank at logit tolerance 0.10",
    "external_confirmation": {"trigger": "only if an improved mode passes OOF gates",
                              "graphs": [21, 22], "reference": "frozen original 20-source-tissue classifier",
                              "decision": "recommend improved external quality only if each tissue has mAP gain > 0 and micro-F1 gain >= 0 on full predictions",
                              "label_order": "freeze modes, both source model and policy hashes, both graphs' full/snapshot hashes, then access 21/22 labels once to score; no tuning or fallback training"},
    "excluded_official_test_graph_ids": [23, 24],
}


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit_inputs(graphs, mode):
    items = []
    for graph in graphs:
        items.append(SimpleNamespace(graph_id=graph.graph_id, adjacency=reweight_adjacency(graph.adjacency, graph.features, mode),
                                     features=graph.features, labels=graph.labels))
    return items


def compare(by_graph, baseline, candidate):
    differences = {}
    for graph in sorted(by_graph):
        ref, cand = by_graph[graph][baseline], by_graph[graph][candidate]
        differences[graph] = {key: cand[key] - ref[key] for key in METRICS}
    def average(ids):
        return {key: float(np.mean([differences[g][key] for g in ids])) for key in METRICS}
    folds = [average(ids) for ids in PROTOCOL["outer_folds"]]
    mean = average(PROTOCOL["pool_graph_ids"])
    gates = {
        "mean_map": mean["map"] >= PROTOCOL["acceptance"]["min_mean_map_gain"],
        "mean_micro_f1": mean["micro_f1"] >= PROTOCOL["acceptance"]["min_mean_micro_f1_gain"],
        "positive_map_every_fold": all(fold["map"] > 0. for fold in folds),
    }
    return {"reference": baseline, "candidate": candidate, "mean_gain": mean, "fold_mean_gains": folds,
            "positive_graph_counts": {key: sum(x[key] > 0 for x in differences.values()) for key in METRICS},
            "zero_graph_counts": {key: sum(x[key] == 0 for x in differences.values()) for key in METRICS},
            "worst_graph_gains": {key: min(x[key] for x in differences.values()) for key in METRICS},
            "per_graph_gains": differences, "gates": gates, "passes": all(gates.values())}


def crossfit(train):
    by_graph = {g.graph_id: {} for g in train}
    fit_times = {}
    for mode in MODES:
        graphs = fit_inputs(train, mode)
        for fold, test_ids in enumerate(PROTOCOL["outer_folds"]):
            training = [g for g in graphs if g.graph_id not in test_ids]
            testing = [g for g in graphs if g.graph_id in test_ids]
            if len(training) != 15 or len(testing) != 5:
                raise ValueError("unexpected cross-fitting split")
            started = perf_counter()
            model = fit_source_model(training, **PROTOCOL["training"])
            fit_times[f"{mode}/fold-{fold}"] = perf_counter() - started
            for g in testing:
                logits = model.logits(transition_matrix(g.adjacency), g.features)
                observed = classification_metrics(logits, g.labels, np.ones(g.labels.shape, dtype=bool))
                by_graph[g.graph_id][mode] = {key: observed[key] for key in METRICS}
            print(f"Completed {mode} fold {fold + 1}/4", flush=True)
    comparisons = {f"{a}_to_{b}": compare(by_graph, a, b) for a, b in PAIRS}
    if comparisons["balanced_to_contrast"]["passes"] and comparisons["original_to_contrast"]["passes"]:
        selected = "contrast"
    elif comparisons["original_to_balanced"]["passes"]:
        selected = "balanced"
    else:
        selected = "original"
    averages = {mode: {key: float(np.mean([r[mode][key] for r in by_graph.values()]))
                       for key in METRICS} for mode in MODES}
    fold_averages = {mode: [{key: float(np.mean([by_graph[g][mode][key] for g in ids])) for key in METRICS}
                            for ids in PROTOCOL["outer_folds"]] for mode in MODES}
    return {"selected_mode": selected, "per_graph": by_graph, "mode_means": averages,
            "fold_mode_means": fold_averages, "comparisons": comparisons, "fit_seconds": fit_times}


def publish(output, selected, train, archive):
    if selected == "original":
        source = json.loads((ORIGINAL_RELEASE / "source_lock.json").read_text(encoding="utf-8"))
        model_path = ORIGINAL_RELEASE / "source-model.npz"
        policy_path = ORIGINAL_RELEASE / "policy.npz"
        if digest(model_path) != source["model_sha256"] or digest(policy_path) != source["policy_sha256"]:
            raise ValueError("previous original release files do not match their frozen receipt")
        model_sha = source["model_sha256"]
        rank_totals = source["calibration_projected_bytes_by_rank"]
    else:
        labeled = fit_inputs(train, selected)
        model = fit_source_model(labeled, **PROTOCOL["training"])
        model_path, policy_path = output / "quality-model.npz", output / "quality-policy.npz"
        model_sha = model.save(model_path)
        model = FrozenModel.load(model_path, expected_sha256=model_sha)
        validation = load_ppi("valid", archive)
        if [g.graph_id for g in validation] != [21, 22]:
            raise ValueError("unexpected source calibration graph IDs")
        def unlabeled(g, adjacency):
            return SimpleNamespace(adjacency=adjacency, features=g.features)
        policy, rank_totals = fit_policy([unlabeled(g, g.adjacency) for g in labeled],
                                         [unlabeled(g, reweight_adjacency(g.adjacency, g.features, selected)) for g in validation],
                                         model, model_sha, tolerance=.10)
        policy.save(policy_path)
    policy = SourcePolicy.load(policy_path)
    if policy.model_hash != model_sha:
        raise ValueError("released model does not match the snapshot policy")
    return {"selected_mode": selected, "operator": PROTOCOL["operators"][selected],
            "reused_previous_model_and_policy": selected == "original", "source_rank": len(policy.basis),
            "logit_tolerance": policy.tolerance, "model_sha256": model_sha, "policy_sha256": digest(policy_path),
            "model_path": Path(os.path.relpath(model_path, output)).as_posix(),
            "policy_path": Path(os.path.relpath(policy_path, output)).as_posix(),
            "source_calibration_projected_bytes_by_rank": rank_totals, "official_test_evaluated": False}


def confirmation(output, recipe, archive):
    selected = recipe["selected_mode"]
    if selected == "original":
        return {"performed": False, "reason": "no new mode passed source OOF gates", "recommend_quality_upgrade": False}
    original = json.loads((ORIGINAL_RELEASE / "source_lock.json").read_text(encoding="utf-8"))
    receipts = {
        "original": (ORIGINAL_RELEASE / "source-model.npz", ORIGINAL_RELEASE / "policy.npz",
                     original["model_sha256"], original["policy_sha256"]),
        selected: (output / recipe["model_path"], output / recipe["policy_path"], recipe["model_sha256"], recipe["policy_sha256"]),
    }
    valid = load_ppi("valid", archive)
    if [g.graph_id for g in valid] != [21, 22]:
        raise ValueError("external confirmation labels must belong only to official validation tissues")
    frozen, predictions = {}, {}
    for mode, (model_path, policy_path, model_hash, policy_hash) in receipts.items():
        if digest(policy_path) != policy_hash:
            raise ValueError("confirmation policy checksum mismatch")
        model = FrozenModel.load(model_path, expected_sha256=model_hash)
        policy = SourcePolicy.load(policy_path)
        frozen[mode] = {"model_sha256": model_hash, "policy_sha256": policy_hash, "graph_packages": {}}
        predictions[mode] = {}
        for g in valid:
            adjacency = reweight_adjacency(g.adjacency, g.features, mode)
            packets, _ = compile_artifacts(adjacency, g.features, model, policy)
            frozen[mode]["graph_packages"][g.graph_id] = {k: sha256(packets[k]).hexdigest() for k in ("full", "snapshot")}
            predictions[mode][g.graph_id] = {k: load_bundle(BytesIO(packets[k])).predict_logits() for k in ("full", "snapshot")}
    lock_path = output / "confirmation_lock.json"
    write_json(lock_path, {"models": frozen, "protocol_sha256": digest(output / "protocol.json"),
                           "recipe_sha256": digest(output / "recipe.json"),
                           "frozen_at_utc": datetime.now(timezone.utc).isoformat()})
    first_use = datetime.now(timezone.utc).isoformat()
    rows = {}
    for g in valid:
        labels = g.labels
        mask = np.ones_like(labels, dtype=bool)
        measures = {}
        for mode in receipts:
            measures[mode] = {}
            for k in ("full", "snapshot"):
                scores = classification_metrics(predictions[mode][g.graph_id][k], labels, mask)
                measures[mode][k] = {metric: scores[metric] for metric in METRICS}
        gains = {k: {metric: measures[selected][k][metric] - measures["original"][k][metric]
                     for metric in METRICS} for k in ("full", "snapshot")}
        rows[g.graph_id] = {"measures": measures, "gains": gains, "passed": gains["full"]["map"] > 0 and gains["full"]["micro_f1"] >= 0}
    return {"performed": True, "selected_mode": selected, "lock_sha256": digest(lock_path), "validation_label_first_scored_utc": first_use,
            "graphs": rows, "recommend_quality_upgrade": all(row["passed"] for row in rows.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "ppi-quality")
    parser.add_argument("--archive", type=Path, help="local verified official archive")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh output directory to preserve existing results")
    args.output.mkdir(parents=True)
    code = {path: digest(ROOT / path) for path in CODE_FILES}
    write_json(args.output / "protocol.json", {**PROTOCOL, "code_sha256": code})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive = args.archive or cached_archive()
    train = load_ppi("train", archive)
    if [g.graph_id for g in train] != PROTOCOL["pool_graph_ids"]:
        raise ValueError("official training tissue IDs differ from preregistration")
    result = crossfit(train)
    if any(digest(ROOT / path) != value for path, value in code.items()):
        raise ValueError("quality implementation changed after protocol registration")
    write_json(args.output / "summary.json", {**result, "protocol_sha256": digest(args.output / "protocol.json"),
                                              "interpretation": "overlapping training folds; these 20 out-of-fold scores select a branch. A separate locked confirmation uses only 21/22 if the OOF gates pass; official test labels 23/24 are excluded",
                                              "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__}})
    recipe = publish(args.output, result["selected_mode"], train, archive)
    write_json(args.output / "recipe.json", {**recipe, "protocol_sha256": digest(args.output / "protocol.json"),
                                             "quality_report_sha256": digest(args.output / "summary.json")})
    print(f"Quality recipe frozen: {result['selected_mode']}", flush=True)
    confirmed = confirmation(args.output, recipe, archive)
    write_json(args.output / "confirmation.json", confirmed)
    print(f"External quality upgrade confirmed: {confirmed['recommend_quality_upgrade']}", flush=True)


if __name__ == "__main__":
    main()
