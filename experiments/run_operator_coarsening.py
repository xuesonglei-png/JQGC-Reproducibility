"""Compare symmetric quotient diffusion with a message-passing quotient on five graphs."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.diffusion_readout import diffusion_readouts_with_basis, operator_readouts_with_basis
from graphcompress.message_passing_quotient import cluster_average, message_passing_quotient
from graphcompress.representation_graph import RepresentativeHierarchy
from .representation_plan import DATASETS
from .run_rate_distortion import RATES, decoded_rrmse
from .run_representation_study import _json, _save_splits
from .run_matched_pooling import _matrix_bytes, _score, _write_csv


def run_seed(args, graph, seed, folder):
    started = perf_counter()
    full, full_basis = diffusion_readouts_with_basis(graph.adjacency, graph.features, dim=128, seed=seed)
    full_diffusion_seconds = perf_counter() - started
    base_full = _score(graph, full["raw_sign"], seed, args.device)
    hierarchy = RepresentativeHierarchy(graph.adjacency, graph.features, [n for n, _ in RATES], seed)
    conditions = []
    for node_fraction, column_fraction in RATES:
        compact = hierarchy.variants(node_fraction, column_fraction, (0.,))[0.]
        owner, columns = compact.partition.owner, compact.columns
        projected_features = cluster_average(graph.features, owner, columns)
        propagation = message_passing_quotient(graph.adjacency, owner)
        started = perf_counter()
        symmetric, symmetric_basis = diffusion_readouts_with_basis(
            compact.adjacency, compact.features, dim=128, seed=seed)
        symmetric_seconds = perf_counter() - started
        started = perf_counter()
        projected, basis = operator_readouts_with_basis(propagation, projected_features, dim=128, seed=seed)
        operator_seconds = perf_counter() - started
        errors = decoded_rrmse(full, full_basis, projected, basis, columns, None, owner)
        scores = _score(graph, projected['raw_sign'][owner], seed, args.device)
        matrix_bytes = _matrix_bytes(propagation) + _matrix_bytes(projected_features)
        file_folder = folder / f'n{round(100 * node_fraction)}c{round(100 * column_fraction)}'
        file_folder.mkdir(exist_ok=True)
        from scipy import sparse
        from .run_anchor_interpolation import _matrix_filesize
        sparse.save_npz(file_folder / 'propagation.npz', propagation, compressed=True)
        if hasattr(projected_features, 'tocsr'):
            sparse.save_npz(file_folder / 'features.npz', projected_features.tocsr(), compressed=True)
        else:
            np.save(file_folder / 'features.npy', projected_features, allow_pickle=False)
        np.savez_compressed(file_folder / 'maps.npz', owner=owner.astype(np.int32),
                            centers=compact.partition.centers.astype(np.int32),
                            columns=columns.astype(np.int32))
        file_bytes = sum(path.stat().st_size for path in file_folder.iterdir() if path.is_file())
        conditions.append({'node_fraction': node_fraction, 'column_fraction': column_fraction,
            'nodes': len(compact.partition.centers), 'columns': len(columns),
            'nonzero_features': int(projected_features.nnz) if hasattr(projected_features, 'nnz')
                else int(np.count_nonzero(projected_features)),
            'array_bytes': matrix_bytes + 4 * (owner.size + len(compact.partition.centers) + len(columns)),
            'file_bytes': file_bytes, 'readout_rrmse': errors,
            'test_accuracy': float(np.mean([item['test_accuracy'] for item in scores])),
            'paired_accuracy_differences': [
                {'split': a['split'], 'difference': a['test_accuracy'] - b['test_accuracy']}
                for a, b in zip(scores, base_full)],
            'paired_accuracy_difference': float(np.mean([a['test_accuracy'] - b['test_accuracy']
                                                for a, b in zip(scores, base_full)])),
            'symmetric_readout_rrmse_to_full': decoded_rrmse(
                full, full_basis, symmetric, symmetric_basis, columns, None, owner),
            'operator_bytes': _matrix_bytes(propagation),
            'mean_feature_nonzeros': int(projected_features.nnz) if hasattr(projected_features, 'nnz')
                else int(np.count_nonzero(projected_features)),
            'operator_nnz': int(propagation.nnz), 'full_diffusion_seconds': full_diffusion_seconds,
            'symmetric_diffusion_seconds': symmetric_seconds, 'operator_diffusion_seconds': operator_seconds,
            'scores': scores})
        print(f'{graph.name} seed {seed} n{round(node_fraction*100)}c{round(column_fraction*100)} '
              f'operator file ratio {file_bytes / _full_file_bytes(graph):.3f}', flush=True)
    return {'dataset': graph.name, 'seed': seed, 'conditions': conditions}


def _full_file_bytes(graph):
    from .run_anchor_interpolation import _matrix_filesize
    return _matrix_filesize(graph.adjacency) + _matrix_filesize(graph.features)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', choices=DATASETS, nargs='+', default=DATASETS)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--device', default='cuda')
    p.add_argument('--cpu-threads', type=int, default=3)
    p.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    p.add_argument('--output', type=Path, default=Path('runs/representation-operator-coarsening-v1'))
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    manifest_path = args.output / 'manifest.json'
    full_sizes = {}
    if args.resume and (not manifest_path.is_file() or json.loads(manifest_path.read_text())['arguments'] != settings):
        p.error('resume requires matching run parameters')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest = {'status': 'running', 'arguments': settings, 'rates': RATES,
        'operator': 'S_c = Q D^-1/2(A+I)D^-1/2 H, with Q the cluster mean and H the owner lift.',
        'readout': 'One shared unsupervised SVD basis per graph condition, fixed 0.1/0.4/0.5 mixture. '
                   'Labels are used only by the fixed linear probe and final scores.',
        'comparisons': 'Same greedy partition and original feature-column set as the symmetric quotient. '
                       'Only representative feature pooling and the propagation operator change.',
        'completed': []}
    _json(manifest_path, manifest)
    torch.set_num_threads(args.cpu_threads)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root,
                                              wikics_file=args.wikics_file)
                target = args.output / dataset
                target.mkdir(exist_ok=True)
                _save_splits(target, graph, graph.splits)
                full_file_bytes = _full_file_bytes(graph)
                full_array_bytes = _matrix_bytes(graph.adjacency) + _matrix_bytes(graph.features)
                full_sizes[dataset] = (full_array_bytes, full_file_bytes)
                for seed in args.seeds:
                    seed_folder = target / f'seed-{seed}'
                    seed_folder.mkdir(exist_ok=True)
                    output = seed_folder / 'results.json'
                    if args.resume and output.is_file():
                        result = json.loads(output.read_text())
                    else:
                        result = run_seed(args, graph, seed, seed_folder)
                        _json(output, result)
                    rows, pairs = [], []
                    for result_path in sorted(args.output.glob('*/seed-*/results.json')):
                        saved = json.loads(result_path.read_text(encoding='utf-8'))
                        if saved['dataset'] not in full_sizes:
                            saved_graph = load_benchmark_graph(saved['dataset'],
                                gnnbench_root=args.gnnbench_root, wikics_file=args.wikics_file)
                            full_sizes[saved['dataset']] = (
                                _matrix_bytes(saved_graph.adjacency) + _matrix_bytes(saved_graph.features),
                                _full_file_bytes(saved_graph))
                        saved_full_array, saved_full_file = full_sizes[saved['dataset']]
                        for condition in saved['conditions']:
                            name = f"n{round(condition['node_fraction']*100)}c{round(condition['column_fraction']*100)}"
                            rows.append({'dataset': saved['dataset'], 'seed': saved['seed'], 'condition': name,
                                'node_fraction': condition['node_fraction'], 'column_fraction': condition['column_fraction'],
                                'nodes': condition['nodes'], 'columns': condition['columns'],
                                'array_ratio': condition['array_bytes'] / saved_full_array,
                                'file_ratio': condition['file_bytes'] / saved_full_file,
                                'operator_nnz': condition['operator_nnz'],
                                'nonzero_features': condition['nonzero_features'],
                                'raw_sign_rrmse': condition['readout_rrmse']['raw_sign'],
                                'symmetric_raw_sign_rrmse': condition['symmetric_readout_rrmse_to_full']['raw_sign'],
                                'accuracy': condition['test_accuracy'],
                                'paired_accuracy_difference': condition['paired_accuracy_difference']})
                            for pair in condition['paired_accuracy_differences']:
                                pairs.append({'dataset': saved['dataset'], 'seed': saved['seed'],
                                    'condition': name, **pair})
                    _write_csv(args.output / 'operator_curve.csv', rows)
                    _write_csv(args.output / 'paired_accuracy.csv', pairs)
                    manifest['completed'].append([dataset, seed])
                    _json(manifest_path, manifest)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status='interrupted', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        _json(manifest_path, manifest)


if __name__ == '__main__':
    main()
