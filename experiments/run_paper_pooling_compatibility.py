"""Compare five learned center selectors with the connected multiview partition."""

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import torch

from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.attribute_decoder import fit_attribute_decoders
from graphcompress.benchmark_data import (DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE,
                                          NodeSplit, load_benchmark_graph)
from graphcompress.pooling_representation import PoolConfig, fit_representation
from graphcompress.representation_graph import RepresentativeGraph, RepresentativeHierarchy, _edge_variants
from graphcompress.structure import Partition, _assign
from experiments.representation_plan import DATASETS
from experiments.run_matched_pooling import _score
from experiments.run_representation_study import _save_splits


POOLERS = ("random", "topk", "gpool", "mvpool", "sag")
STRATEGIES = (*POOLERS, "connected_multiview")
NODE_RATE = 0.70
FEATURE_RATE = 0.75
READOUT_DIM = 128


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _connected_partition(adjacency, candidate_centers, target_count):
    n = adjacency.shape[0]
    _, components = connected_components(adjacency, directed=False, return_labels=True)
    centers = list(dict.fromkeys(int(i) for i in candidate_centers))
    for component in np.unique(components):
        members = np.flatnonzero(components == component)
        if not any(components[c] == component for c in centers):
            degree = np.asarray(adjacency[members].sum(axis=1)).ravel()
            centers.append(int(members[np.argmax(degree)]))
    if len(centers) > target_count:
        required = []
        for component in np.unique(components):
            required.append(next(center for center in centers if components[center] == component))
        chosen = set(required)
        centers = required + [c for c in centers if c not in chosen][:target_count-len(required)]
    elif len(centers) < target_count:
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        candidates = sorted((i for i in range(n) if i not in set(centers)),
                            key=lambda i: (-degree[i], i))
        centers.extend(candidates[:target_count-len(centers)])
    centers = np.asarray(sorted(centers), dtype=np.intp)
    lengths = sparse.csr_matrix(adjacency, dtype=np.float64)
    lengths.data[:] = 1.0
    owner, _ = _assign(lengths, centers)
    return Partition(centers, owner)


def _project_graph(graph, seed):
    tree = RepresentativeHierarchy(
        graph.adjacency, graph.features, (NODE_RATE,), seed,
        merge_objective="multiview", column_objective="multiview_readout",
        multiview_width=16, multiview_readout_dim=READOUT_DIM, feedback_rounds=0)
    quotient = tree.variants(NODE_RATE, FEATURE_RATE, (0.0,))[0.0]
    return tree, quotient


def _pool_partitions(graph, seed, device):
    config_base = dict(propagation="gcn", levels=1, keep_ratio=NODE_RATE,
                       dim=READOUT_DIM, epochs=100, lr=.001, negatives=256)
    partitions = {}
    target = max(1, int(np.ceil(graph.features.shape[0] * NODE_RATE)))
    for strategy in POOLERS:
        started = perf_counter()
        result = fit_representation(graph.adjacency, graph.features,
                                    config=PoolConfig(pool=strategy, **config_base),
                                    seed=seed, device=device)
        if not result.kept_ids:
            raise ValueError(f"{strategy}: the encoder returned no center selection")
        partitions[strategy] = _connected_partition(graph.adjacency, result.kept_ids[0], target)
        print(f"  selector {strategy}: {len(partitions[strategy].centers)} centers, "
              f"{perf_counter()-started:.1f}s", flush=True)
        del result
    return partitions


def _quotient_from_partition(graph, tree, partition):
    node_count = len(partition.centers)
    columns = tree._columns_for_partition(partition, node_count, FEATURE_RATE)
    features = (graph.features[partition.centers][:, columns].tocsr()
                if sparse.issparse(graph.features)
                else graph.features[np.ix_(partition.centers, columns)])
    variants = _edge_variants(tree.looped, partition, tree.merge_probe, features,
                              columns, (0.0,))
    return variants[0.0]


def _evaluate(graph, quotient, seed, device, destination):
    destination.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    model = DegreeQuotient.from_graph(
        graph.adjacency, quotient.features, quotient.partition.owner,
        quotient.partition.centers, quotient.columns, graph.features.shape[1],
        source_features=graph.features)
    model.save(destination / 'degree_quotient.npz')
    _, decoder = fit_attribute_decoders(graph.features, quotient.columns)
    decoder.save(destination / 'shared_plus_four.npz')
    fit_seconds = perf_counter() - started
    started = perf_counter()
    views, basis = model.readouts(dim=READOUT_DIM, seed=seed)
    if basis is not None:
        np.save(destination / 'readout_basis.npy', basis, allow_pickle=False)
    embedding = views['raw_sign']
    readout_seconds = perf_counter() - started
    scored = _score(graph, embedding, seed, device)
    return {
        "splits": scored,
        "split_count": len(scored),
        "mean_test_accuracy": float(np.mean([x["test_accuracy"] for x in scored])),
        "sd_test_accuracy": float(np.std([x["test_accuracy"] for x in scored], ddof=1)) if len(scored) > 1 else 0.0,
        "mean_test_macro_f1": float(np.mean([x["test_macro_f1"] for x in scored])),
        "representative_count": len(quotient.partition.centers),
        "representative_fraction": len(quotient.partition.centers) / graph.features.shape[0],
        "feature_count": len(quotient.columns), "feature_fraction": len(quotient.columns) / graph.features.shape[1],
        "decoder_fit_seconds": fit_seconds, "readout_seconds": readout_seconds,
    }


def _reference_split(graph, repeat):
    if graph.name == "wikics":
        matches = [split for split in graph.splits if split.index == repeat]
        if len(matches) != 1:
            raise ValueError(f"WikiCS official split {repeat} is unavailable")
        return matches[0]
    labels = np.asarray(graph.labels)
    classes = np.unique(labels)
    rng = np.random.default_rng(repeat)
    train_mask = np.zeros(labels.size, dtype=bool)
    validation_mask = np.zeros(labels.size, dtype=bool)
    for label in classes:
        rows = rng.permutation(np.flatnonzero(labels == label))
        train_count = max(1, int(np.floor(.10 * len(rows))))
        validation_count = max(1, int(np.floor(.10 * len(rows))))
        if train_count + validation_count >= len(rows):
            raise ValueError(f"class {label} is too small for a stratified 10/10/80 split")
        train_mask[rows[:train_count]] = True
        validation_mask[rows[train_count:train_count + validation_count]] = True
    return NodeSplit(repeat, train_mask, validation_mask,
                     ~(train_mask | validation_mask), "stratified-10-10-80", repeat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=tuple(range(20)),
                        help="repeat IDs; also control the learned selector and probe initialization")
    parser.add_argument("--wiki-split-protocol", choices=("official", "fresh-stratified"), default="official")
    parser.add_argument("--wiki-splits", nargs="+", type=int, choices=range(20), default=tuple(range(20)))
    parser.add_argument("--gnnbench-root", type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument("--wikics-file", type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action='store_true')
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds):
        parser.error("datasets and seeds must be unique")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest = {
        "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable, "torch": str(torch.__version__),
        "device": (torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU"),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "strategies": STRATEGIES, "node_retention_target": NODE_RATE,
        "feature_retention_target": FEATURE_RATE,
        "protocol_id": "pool-centers-degree-galerkin-v3",
        "readout": "degree-Galerkin lifted raw_sign; native retained columns or SVD with dim parameter 128 (up to 384 components)",
        "attribute_decoder": "shared_plus_four, ridge=.001, fitted on zero-hop attributes and archived for all strategies; classification uses native retained coordinates matching the paper's main classifier",
        "pooler": "local HPoolGCL-guided implementation; one 70% selection layer, 100 unsupervised epochs, GCN propagation",
        "partition_adapter": "selected centers extended to one per connected component, then deterministic unweighted multi-source shortest-path assignment",
        "classification": "20 repeat IDs; non-Wiki graphs use class-stratified 10%/10%/80% masks; WikiCS repeat IDs select official masks; 300-epoch linear probe and train/validation calibration",
        "completed_graph_seeds": []}
    manifest_path = args.output / 'manifest.json'
    if args.resume:
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        old_args = {k:v for k,v in previous['arguments'].items() if k != 'resume'}
        new_args = json.loads(json.dumps({k:v for k,v in manifest['arguments'].items() if k != 'resume'}))
        if old_args != new_args or previous.get('protocol_id') != manifest['protocol_id']:
            raise ValueError('resume arguments or protocol mismatch')
    _json(manifest_path, manifest)
    csv_path = args.output / "conditions.csv"
    fields = ["dataset", "seed", "strategy", "split_count", "mean_test_accuracy", "sd_test_accuracy",
              "mean_test_macro_f1", "representative_count", "representative_fraction", "feature_count",
              "feature_fraction", "decoder_fit_seconds", "readout_seconds"]
    torch.set_num_threads(args.cpu_threads)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        stream.flush()
        try:
            with threadpool_limits(limits=args.cpu_threads):
                for dataset in args.datasets:
                    graph = load_benchmark_graph(
                        dataset, gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file,
                        seeds=tuple(range(20)), wiki_split_protocol=args.wiki_split_protocol)
                    if dataset == "wikics" and not set(args.wiki_splits).issubset(
                            {split.index for split in graph.splits}):
                        raise ValueError("requested WikiCS official split IDs are unavailable")
                    for seed in args.seeds:
                        split = _reference_split(graph, seed)
                        if dataset == "wikics" and seed not in args.wiki_splits:
                            raise ValueError(f"repeat {seed} is excluded by --wiki-splits")
                        evaluation_graph = replace(graph, splits=(split,))
                        output_seed = args.output / dataset / f"seed-{seed}"
                        output_seed.mkdir(parents=True, exist_ok=True)
                        _save_splits(output_seed, evaluation_graph, evaluation_graph.splits)
                        if args.resume and all((output_seed / (s+'.json')).is_file() for s in STRATEGIES):
                            for strategy in STRATEGIES:
                                record = json.loads((output_seed / (strategy+'.json')).read_text(encoding='utf-8'))
                                writer.writerow({k:record[k] for k in fields})
                            stream.flush()
                            manifest['completed_graph_seeds'].append({'dataset':dataset,'seed':seed,'resumed':True})
                            _json(manifest_path, manifest)
                            continue
                        print(f"{dataset} seed {seed}: building matched center selectors", flush=True)
                        started = perf_counter()
                        np.random.seed(seed)
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        tree, project_graph = _project_graph(evaluation_graph, seed)
                        partitions = _pool_partitions(evaluation_graph, seed, torch.device(args.device))
                        partitions["connected_multiview"] = project_graph.partition
                        for strategy in STRATEGIES:
                            result_path = output_seed / f"{strategy}.json"
                            if args.resume and result_path.is_file():
                                record = json.loads(result_path.read_text(encoding="utf-8"))
                            else:
                                quotient = (project_graph if strategy == "connected_multiview"
                                            else _quotient_from_partition(evaluation_graph, tree, partitions[strategy]))
                                result = _evaluate(evaluation_graph, quotient, seed, torch.device(args.device), output_seed / strategy)
                                record = {"dataset": dataset, "seed": seed, "strategy": strategy, **result}
                                _json(result_path, record)
                            writer.writerow({k: record[k] for k in fields})
                            stream.flush()
                            print(f"  {strategy}: acc={result['mean_test_accuracy']:.4f} "
                                  f"({result['sd_test_accuracy']:.4f}), reps={result['representative_fraction']:.3f}, "
                                  f"cols={result['feature_fraction']:.3f}", flush=True)
                        manifest["completed_graph_seeds"].append({"dataset": dataset, "seed": seed,
                                                                  "seconds": perf_counter()-started})
                        _json(args.output / "manifest.json", manifest)
            manifest["status"] = "complete"
        except BaseException as exc:
            manifest.update(status="interrupted", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
            _json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
