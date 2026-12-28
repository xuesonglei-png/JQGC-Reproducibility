"""Fixed rate/distortion curves for the two-anchor quotient and the full diffusion control."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
import torch

from graphcompress.anchor_interpolation import fit_anchor_lift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.diffusion_readout import diffusion_readouts_with_basis
from graphcompress.representation_graph import RepresentativeHierarchy
from .representation_plan import DATASETS
from .run_anchor_interpolation import _matrix_filesize
from .run_matched_pooling import _matrix_bytes, _score, _write_csv
from .run_representation_study import _json, _save_matrix, _save_splits

# Common to all graphs and seeds. The experiment reports every cut, including identity.
RATES = ((.95, .95), (.80, .75), (.65, .60))


def decoded_rrmse(full_views, full_basis, views, basis, columns, lift=None, owner=None):
    """Compare the actual readouts after decoding to original attribute coordinates.

    Rows of a local SVD decoder are placed at their original column indices.
    Use the two decoder Gram matrices and their cross-Gram matrix to avoid
    materializing a nodes-by-original-vocabulary dense matrix on Coauthor.
    """
    full_basis = None if full_basis is None else np.asarray(full_basis, dtype=np.float64)
    basis = None if basis is None else np.asarray(basis, dtype=np.float64)
    full_gram = None if full_basis is None else full_basis @ full_basis.T
    small_gram = None if basis is None else basis @ basis.T
    cross = None if full_basis is None else full_basis[:, columns]
    if basis is not None and cross is not None:
        cross = cross @ basis.T
    errors = {}
    for name, original in full_views.items():
        small = lift.apply(views[name]) if lift is not None else views[name][owner]
        total, difference = 0., 0.
        for i in range(0, len(small), 1024):
            x = original[i:i + 1024].astype(np.float64)
            y = small[i:i + 1024].astype(np.float64)
            projected = x[:, columns] if cross is None else x @ cross
            if full_basis is None and basis is not None:
                projected = projected @ basis.T
            full_energy = np.einsum('ij,ij->', x if full_gram is None else x @ full_gram, x)
            small_energy = np.einsum('ij,ij->', y if small_gram is None else y @ small_gram, y)
            total += full_energy
            difference += full_energy + small_energy - 2 * np.einsum('ij,ij->', projected, y)
        errors[name] = float(np.sqrt(max(difference, 0.) / max(total, 1e-24)))
    return errors


def run_seed(args, graph, seed, target, full_bytes, full_file_bytes, splits):
    started = perf_counter()
    full, decoder = diffusion_readouts_with_basis(graph.adjacency, graph.features, dim=args.dim, seed=seed)
    full_seconds = perf_counter() - started
    result = {'dataset': graph.name, 'seed': seed, 'full_array_bytes': full_bytes,
              'full_file_bytes': full_file_bytes, 'conditions': []}
    start_probe = perf_counter()
    points = _score(graph, full['raw_sign'], seed, args.device, splits)
    result['conditions'].append({'condition': 'identity', 'node_fraction': 1., 'column_fraction': 1.,
        'nodes': len(graph.node_ids), 'columns': graph.features.shape[1], 'array_bytes': full_bytes,
        'file_bytes': full_file_bytes, 'rrmse': dict.fromkeys(full, 0.), 'splits': points,
        'diffusion_seconds': full_seconds, 'probe_scoring_seconds': perf_counter() - start_probe})
    start = perf_counter()
    hierarchy = RepresentativeHierarchy(
        graph.adjacency, graph.features, [r for r, _ in RATES], seed,
        merge_objective=args.merge_objective, column_objective=args.column_objective,
        multiview_width=args.multiview_width, multiview_readout_dim=args.dim,
        feedback_rounds=args.feedback_rounds)
    result['shared_hierarchy_seconds'] = perf_counter() - start
    for node_fraction, column_fraction in RATES:
        name = f'n{round(100 * node_fraction)}c{round(100 * column_fraction)}'
        folder = target / name
        folder.mkdir(exist_ok=True)
        start = perf_counter()
        compact = hierarchy.variants(node_fraction, column_fraction, (0.,))[0.]
        owner, centers = compact.partition.owner, compact.partition.centers
        columns = compact.columns
        cut_seconds = perf_counter() - start
        start = perf_counter()
        lift = fit_anchor_lift(graph.adjacency, graph.features, owner, centers, columns, seed=seed,
                               compact_adjacency=compact.adjacency, compact_features=compact.features, readout_dim=args.dim)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        _save_matrix(folder, 'adjacency', compact.adjacency)
        _save_matrix(folder, 'features', compact.features)
        np.savez_compressed(folder / 'maps.npz', owner=owner.astype(np.int32), centers=centers.astype(np.int32),
                            columns=columns.astype(np.int32))
        lift.save(folder / 'lift.npz')
        serial_seconds = perf_counter() - start
        file_bytes = sum((folder / file).stat().st_size for file in ('adjacency.npz', 'maps.npz', 'lift.npz',
                         'features.npz' if sparse.issparse(compact.features) else 'features.npy'))
        array_bytes = (_matrix_bytes(compact.features) + _matrix_bytes(compact.adjacency)
                       + 4 * (owner.size + centers.size + columns.size) + lift.nbytes)
        start = perf_counter()
        views, basis = diffusion_readouts_with_basis(compact.adjacency, compact.features, dim=args.dim, seed=seed)
        diffusion_seconds = perf_counter() - start
        errors = decoded_rrmse(full, decoder, views, basis, columns, lift)
        start = perf_counter()
        mixed = lift.apply(views['raw_sign'])
        apply_seconds = perf_counter() - start
        start = perf_counter()
        scores = _score(graph, mixed, seed, args.device, splits)
        result['conditions'].append({'condition': name, 'node_fraction': node_fraction,
            'column_fraction': column_fraction, 'nodes': len(centers), 'columns': len(columns),
            'merge_objective': args.merge_objective, 'column_objective': args.column_objective,
            'feedback_rounds': compact.feedback_rounds,
            'feedback_converged': compact.feedback_converged,
            'array_bytes': array_bytes, 'file_bytes': file_bytes, 'rrmse': errors, 'splits': scores,
            'cut_seconds': cut_seconds, 'fit_map_seconds': fit_seconds, 'serialization_seconds': serial_seconds,
            'diffusion_seconds': diffusion_seconds, 'apply_seconds': apply_seconds,
            'probe_scoring_seconds': perf_counter() - start})
        print(graph.name, seed, name, f'file ratio {file_bytes / full_file_bytes:.3f}', flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', choices=DATASETS, nargs='+', default=DATASETS)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--split-seeds', type=int, nargs='+', default=list(range(20, 30)),
                   help='fresh stratified NPZ split seeds for Amazon and Coauthor graphs')
    p.add_argument('--wiki-splits', type=int, nargs='+', choices=range(20), default=list(range(20)))
    p.add_argument('--wiki-split-protocol', choices=('official', 'fresh-stratified'), default='official')
    p.add_argument('--device', default='cuda')
    p.add_argument('--cpu-threads', type=int, default=3)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--merge-objective', choices=('spatial', 'multiview'), default='multiview')
    p.add_argument('--column-objective', choices=('raw_sse', 'multiview_readout'),
                   default='multiview_readout')
    p.add_argument('--feedback-rounds', type=int, default=1)
    p.add_argument('--multiview-width', type=int, default=16)
    p.add_argument('--output', type=Path, default=Path('runs/representation-rate-distortion-v1'))
    p.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if (len(args.datasets) != len(set(args.datasets)) or len(args.seeds) != len(set(args.seeds))
            or len(args.split_seeds) != len(set(args.split_seeds))
            or len(args.wiki_splits) != len(set(args.wiki_splits))
            or min((*args.seeds, *args.split_seeds)) < 0 or args.cpu_threads < 1
            or args.multiview_width < 1 or args.dim < 1 or args.feedback_rounds < 0):
        p.error('invalid dataset list, seed list or thread count')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    settings = json.loads(json.dumps(settings))
    protocol_id = 'fixed-rate-two-anchor-fresh-splits-v2'
    manifest_path = args.output / 'manifest.json'
    if args.resume and (not manifest_path.is_file()
            or json.loads(manifest_path.read_text())['arguments'] != settings
            or json.loads(manifest_path.read_text()).get('protocol_id') != protocol_id):
        p.error('resume requires a matching run and rate-distortion protocol')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest = {'status': 'running', 'arguments': settings, 'protocol_id': protocol_id, 'rates': RATES, 'python': sys.executable,
        'dim': args.dim, 'sketch_dim': 128, 'contrast_strength': 0., 'probe_epochs': 300,
        'representative_merge_objective': args.merge_objective,
        'attribute_column_objective': args.column_objective,
        'multiview_probe_width': args.multiview_width,
        'multiview_readout_dim': args.dim, 'feedback_rounds': args.feedback_rounds,
        'protocol': 'Fixed mixed readout, zero contrast, two-anchor lift, same three cuts on every graph. '
        'Amazon, Coauthor, and WikiCS use fresh stratified splits. WikiCS uses the declared split protocol and split IDs in the manifest. '
        'The multiview merge objective also controls center alignment and edge contrast. Attribute columns use either the legacy degree-weighted raw-feature SSE or an equal-view normalized multiview readout-reduction score. Readout column scores depend on the partition. The feedback arm first selects columns, rebuilds the fixed-count partition using those columns, and rescales columns under the updated partition for the requested number of rounds. Test labels only score fixed conditions. Exact decoded readout RRMSE and serialized bytes are the final budget gates. '
        'No SVD fit/decoder is included in graph input storage for either side; the diffusion routine fits SVD from that input. '
        'Full input is serialized as CSR NPZ and CSR NPZ or float32 NPY. Quotients add maps and lift. '
        'Each cut shares the cost of constructing one hierarchy. Timings under concurrent load are descriptive.',
        'completed': []}
    _json(manifest_path, manifest)
    rows, pairs = [], []
    torch.set_num_threads(args.cpu_threads)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root,
                                             wikics_file=args.wikics_file, seeds=args.split_seeds,
                                             wiki_split_protocol=args.wiki_split_protocol)
                splits = [split for split in graph.splits
                          if dataset != 'wikics' or split.index in args.wiki_splits]
                folder = args.output / dataset
                folder.mkdir(exist_ok=True)
                _save_splits(folder, graph, splits)
                full_bytes = _matrix_bytes(graph.adjacency) + _matrix_bytes(graph.features)
                full_file_bytes = _matrix_filesize(graph.adjacency) + _matrix_filesize(graph.features)
                for seed in args.seeds:
                    target = folder / f'seed-{seed}'
                    target.mkdir(exist_ok=True)
                    path = target / 'curve.json'
                    if args.resume and path.is_file():
                        result = json.loads(path.read_text())
                    else:
                        result = run_seed(args, graph, seed, target, full_bytes, full_file_bytes, splits)
                        _json(path, result)
                    baseline = {s['split']: s['test_accuracy'] for s in result['conditions'][0]['splits']}
                    for item in result['conditions']:
                        metadata = {'dataset': dataset, 'seed': seed, 'condition': item['condition']}
                        rows.append({**metadata, 'node_fraction': item['node_fraction'], 'column_fraction': item['column_fraction'],
                    'merge_objective': item.get('merge_objective', args.merge_objective),
                    'column_objective': item.get('column_objective', args.column_objective),
                    'feedback_rounds': item.get('feedback_rounds', 0),
                    'feedback_converged': item.get('feedback_converged'),
                            'nodes': item['nodes'], 'columns': item['columns'], 'array_bytes': item['array_bytes'],
                            'file_bytes': item['file_bytes'], 'array_ratio': item['array_bytes'] / full_bytes,
                            'file_ratio': item['file_bytes'] / full_file_bytes, **item['rrmse'],
                            'test_accuracy': np.mean([r['test_accuracy'] for r in item['splits']])})
                        pairs.extend({**metadata, 'merge_objective': args.merge_objective,
                            'column_objective': args.column_objective, 'feedback_rounds': args.feedback_rounds,
                            'split': r['split'], 'project_accuracy': r['test_accuracy'],
                            'identity_accuracy': baseline[r['split']], 'difference': r['test_accuracy'] - baseline[r['split']]}
                            for r in item['splits'])
                    _write_csv(args.output / 'rate_by_seed.csv', rows)
                    _write_csv(args.output / 'paired_accuracy.csv', pairs)
                    manifest['completed'].append([dataset, seed])
                    _json(manifest_path, manifest)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status='interrupted', error=str(error))
        raise
    finally:
        _json(manifest_path, manifest)


if __name__ == '__main__':
    main()


