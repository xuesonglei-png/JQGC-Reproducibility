"""Compare hard, two-anchor, and three-anchor lifts at fixed quotient rates."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse
from threadpoolctl import threadpool_limits
import sklearn
import torch

from graphcompress.anchor_interpolation import AnchorLift, fit_anchor_lift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.diffusion_readout import READOUTS, diffusion_readouts_with_basis
from graphcompress.representation_graph import RepresentativeHierarchy
from .representation_plan import DATASETS
from .representation_eval import cluster_nodes, retrieve_nodes
from .run_matched_pooling import _score
from .run_rate_distortion import decoded_rrmse


PROTOCOL_ID = 'fixed-rate-hard-two-three-anchor-v3'
SOURCE_PROTOCOL_ID = 'fixed-rate-two-anchor-fresh-splits-v2'
SOURCE_ENCODER_SEEDS = (0, 1, 2)
SOURCE_SPLIT_SEEDS = tuple(range(20, 30))
RATES = ((0.95, 0.95), (0.80, 0.75), (0.65, 0.60))
METHODS = ('hard', 'two_anchor', 'three_anchor')
PAIRS = (('two_anchor', 'hard'), ('three_anchor', 'hard'), ('three_anchor', 'two_anchor'))


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _save_matrix(folder, name, matrix):
    if sparse.issparse(matrix):
        sparse.save_npz(folder / (name + '.npz'), matrix, compressed=True)
    else:
        np.save(folder / (name + '.npy'), np.asarray(matrix), allow_pickle=False)


def _matrix_file_bytes(matrix):
    from io import BytesIO

    stream = BytesIO()
    if sparse.issparse(matrix):
        sparse.save_npz(stream, sparse.csr_matrix(matrix), compressed=True)
    else:
        np.save(stream, np.asarray(matrix), allow_pickle=False)
    return stream.tell()


def _condition_name(rate):
    node_fraction, column_fraction = rate
    return f'n{round(100 * node_fraction)}c{round(100 * column_fraction)}'


def _validate_source(manifest, source):
    arguments = manifest.get('arguments', {})
    expected_rates = tuple(tuple(rate) for rate in manifest.get('rates', ()))
    if (manifest.get('status') != 'complete'
            or manifest.get('protocol_id') != SOURCE_PROTOCOL_ID
            or tuple(arguments.get('datasets', ())) != DATASETS
            or tuple(arguments.get('seeds', ())) != SOURCE_ENCODER_SEEDS
            or tuple(arguments.get('split_seeds', ())) != SOURCE_SPLIT_SEEDS
            or arguments.get('wiki_split_protocol') != 'fresh-stratified'
            or expected_rates != RATES):
        raise ValueError(f'{source} is not the completed fixed-rate v2 source')
    expected = {(dataset, seed) for dataset in DATASETS for seed in SOURCE_ENCODER_SEEDS}
    completed = {tuple(item) for item in manifest.get('completed', ())}
    if completed != expected:
        raise ValueError('source manifest does not contain all 15 completed dataset/seed runs')
    return arguments


def _verify_source_nodes(source_dataset, graph):
    with np.load(source_dataset / 'rows.npz', allow_pickle=False) as rows:
        if not np.array_equal(rows['source_node_ids'], graph.node_ids):
            raise ValueError(f'{graph.name}: cached source node IDs differ from the current graph')


def _same_matrix(left, right):
    if left.shape != right.shape or sparse.issparse(left) != sparse.issparse(right):
        return False
    if sparse.issparse(left):
        left = sparse.csr_matrix(left, dtype=np.float32)
        right = sparse.csr_matrix(right, dtype=np.float32)
        left.sum_duplicates()
        right.sum_duplicates()
        left.sort_indices()
        right.sort_indices()
        return (left != right).nnz == 0
    return np.array_equal(left, right)


def _load_cached_quotient(folder, graph):
    adjacency_path = folder / 'adjacency.npz'
    maps_path = folder / 'maps.npz'
    sparse_features_path = folder / 'features.npz'
    dense_features_path = folder / 'features.npy'
    if not adjacency_path.is_file() or not maps_path.is_file():
        raise FileNotFoundError(f'incomplete cached quotient at {folder}')
    if sparse_features_path.is_file() == dense_features_path.is_file():
        raise ValueError(f'{folder}: expected exactly one compact feature file')
    adjacency = sparse.load_npz(adjacency_path).tocsr().astype(np.float32)
    features = (sparse.load_npz(sparse_features_path).tocsr().astype(np.float32)
                if sparse_features_path.is_file() else np.load(dense_features_path, allow_pickle=False))
    with np.load(maps_path, allow_pickle=False) as maps:
        owner = np.asarray(maps['owner'])
        centers = np.asarray(maps['centers'])
        columns = np.asarray(maps['columns'])
    if (adjacency.shape != (len(centers), len(centers))
            or features.shape != (len(centers), len(columns))
            or owner.shape != (len(graph.node_ids),)
            or not np.array_equal(owner[centers], np.arange(len(centers)))
            or columns.ndim != 1 or not columns.size
            or columns.min() < 0 or columns.max() >= graph.features.shape[1]):
        raise ValueError(f'{folder}: cached quotient maps and matrices disagree')
    return adjacency, features, owner, centers, columns


def _check_cached_condition(source_folder, graph, compact, condition, seed):
    cached_curve = _read(source_folder / f'seed-{seed}' / 'curve.json')
    points = {item['condition']: item for item in cached_curve['conditions']}
    if condition not in points:
        raise ValueError(f'{graph.name} seed {seed}: cached curve is missing {condition}')
    cached = _load_cached_quotient(source_folder / f'seed-{seed}' / condition, graph)
    adjacency, features, owner, centers, columns = cached
    if (not np.array_equal(compact.partition.owner, owner)
            or not np.array_equal(compact.partition.centers, centers)
            or not np.array_equal(compact.columns, columns)
            or not _same_matrix(compact.adjacency, adjacency)
            or not _same_matrix(compact.features, features)
            or len(centers) != points[condition]['nodes']
            or len(columns) != points[condition]['columns']):
        raise ValueError(f'{graph.name} seed {seed} {condition}: rebuilt quotient differs from v7 cache')
    return cached


def _save_compact_graph(folder, compact):
    _save_matrix(folder, 'adjacency', compact.adjacency.astype(np.float32))
    _save_matrix(folder, 'features', compact.features)
    np.savez_compressed(folder / 'maps.npz',
                        owner=compact.partition.owner.astype(np.int32),
                        centers=compact.partition.centers.astype(np.int32),
                        columns=compact.columns.astype(np.int32))
    feature_name = 'features.npz' if sparse.issparse(compact.features) else 'features.npy'
    base_paths = (folder / 'adjacency.npz', folder / 'maps.npz', folder / feature_name)
    return sum(path.stat().st_size for path in base_paths)


def _evaluate_condition(args, graph, seed, condition, compact, condition_output,
                        full_file_bytes, splits, full_views, full_basis,
                        full_diffusion_seconds, cached_quotient=None):
    condition_output.mkdir(parents=True, exist_ok=True)
    base_file_bytes = _save_compact_graph(condition_output, compact)
    owner = compact.partition.owner
    centers = compact.partition.centers
    columns = compact.columns
    cached_folder = cached_quotient[0] if cached_quotient is not None else None

    started = perf_counter()
    compact_views, compact_basis = diffusion_readouts_with_basis(
        compact.adjacency, compact.features, dim=args.dim, seed=seed)
    compact_diffusion_seconds = perf_counter() - started
    map_paths = {
        'two_anchor': condition_output / 'two_anchor_lift.npz',
        'three_anchor': condition_output / 'three_anchor_lift.npz',
    }
    map_fit_seconds = {}
    if args.resume and map_paths['two_anchor'].is_file():
        two_anchor = AnchorLift.load(map_paths['two_anchor'], owner)
        map_fit_seconds['two_anchor'] = None
    elif cached_folder is not None and (cached_folder / 'lift.npz').is_file():
        shutil.copyfile(cached_folder / 'lift.npz', map_paths['two_anchor'])
        two_anchor = AnchorLift.load(map_paths['two_anchor'], owner)
        map_fit_seconds['two_anchor'] = 0.
    else:
        started = perf_counter()
        two_anchor = fit_anchor_lift(
            graph.adjacency, graph.features, owner, centers, columns, seed=seed,
            compact_adjacency=compact.adjacency, compact_features=compact.features,
            sketch_dim=args.sketch_dim, readout_dim=args.dim, anchor_count=2)
        map_fit_seconds['two_anchor'] = perf_counter() - started
        two_anchor.save(map_paths['two_anchor'])

    if args.resume and map_paths['three_anchor'].is_file():
        three_anchor = AnchorLift.load(map_paths['three_anchor'], owner)
        map_fit_seconds['three_anchor'] = None
    else:
        started = perf_counter()
        three_anchor = fit_anchor_lift(
            graph.adjacency, graph.features, owner, centers, columns, seed=seed,
            compact_adjacency=compact.adjacency, compact_features=compact.features,
            sketch_dim=args.sketch_dim, readout_dim=args.dim, anchor_count=3,
            max_pair_candidates=args.max_pair_candidates)
        map_fit_seconds['three_anchor'] = perf_counter() - started
        three_anchor.save(map_paths['three_anchor'])

    lifts = {'hard': None, 'two_anchor': two_anchor, 'three_anchor': three_anchor}
    lifted_views = {
        method: ({name: values[owner] for name, values in compact_views.items()}
                 if lift is None else lift.apply(compact_views))
        for method, lift in lifts.items()
    }
    classifications, transfer_metrics = {}, {}
    for method, views in lifted_views.items():
        scores = _score(graph, views['raw_sign'], seed, args.device, splits=splits)
        for point, split in zip(scores, splits):
            point['split_seed'] = split.seed
        classifications[method] = scores
        transfer_metrics[method] = {
            'decoded_readout_rrmse': decoded_rrmse(
                full_views, full_basis, compact_views, compact_basis, columns,
                lift=lifts[method], owner=owner),
            'clustering_raw_sign': cluster_nodes(
                views['raw_sign'], graph.labels, seed=seed, repeats=args.kmeans_repeats),
            'retrieval_raw_sign': retrieve_nodes(
                views['raw_sign'], graph.labels, block_size=args.retrieval_block),
            'label_scope': 'all_graph_nodes_posthoc_descriptive_only',
        }

    map_file_bytes = {
        'hard': 0,
        'two_anchor': map_paths['two_anchor'].stat().st_size,
        'three_anchor': map_paths['three_anchor'].stat().st_size,
    }
    return {
        'dataset': graph.name, 'encoder_seed': seed, 'condition': condition,
        'node_count': int(len(centers)), 'column_count': int(len(columns)),
        'full_graph_file_bytes': int(full_file_bytes),
        'base_quotient_graph_maps_file_bytes': int(base_file_bytes),
        'full_diffusion_seconds': full_diffusion_seconds,
        'compact_diffusion_seconds': compact_diffusion_seconds,
        'map_fit_seconds': map_fit_seconds,
        'three_anchor_changed_nodes': int(three_anchor.rows.size),
        'three_anchor_fit_error': float(three_anchor.fit_error),
        'three_anchor_hard_fit_error': float(three_anchor.hard_fit_error),
        'methods': {
            method: {
                'lift_file_bytes': int(map_file_bytes[method]),
                'graph_maps_lift_file_bytes': int(base_file_bytes + map_file_bytes[method]),
                'file_ratio_to_full_graph': (base_file_bytes + map_file_bytes[method]) / full_file_bytes,
                'splits': classifications[method],
                'transfer_metrics': transfer_metrics[method],
            }
            for method in METHODS
        },
    }


def _flatten_results(records):
    metric_rows, paired_rows, condition_rows = [], [], []
    transfer_rows, paired_transfer_rows = [], []
    for record in records:
        keys = {name: record[name] for name in ('dataset', 'encoder_seed', 'condition')}
        for method in METHODS:
            result = record['methods'][method]
            condition_rows.append({**keys, 'method': method, 'node_count': record['node_count'],
                                   'column_count': record['column_count'],
                                   'lift_file_bytes': result['lift_file_bytes'],
                                   'graph_maps_lift_file_bytes': result['graph_maps_lift_file_bytes'],
                                   'full_graph_file_bytes': record['full_graph_file_bytes'],
                                   'file_ratio_to_full_graph': result['file_ratio_to_full_graph'],
                                   'two_anchor_fit_seconds': record['map_fit_seconds']['two_anchor'],
                                   'three_anchor_fit_seconds': record['map_fit_seconds']['three_anchor'],
                                   'three_anchor_fit_error': record['three_anchor_fit_error']})
            for split in result['splits']:
                metric_rows.append({**keys, 'method': method, 'split': split['split'],
                                    'split_seed': split['split_seed'],
                                    'validation_accuracy': split['validation_accuracy'],
                                    'test_accuracy': split['test_accuracy'],
                                    'test_macro_f1': split['test_macro_f1'],
                                    'test_map': split['test_map'],
                                    'test_metric_role': 'descriptive_only',
                                    'lift_file_bytes': result['lift_file_bytes'],
                                    'graph_maps_lift_file_bytes': result['graph_maps_lift_file_bytes']})
            transfer = result['transfer_metrics']
            clustering = transfer['clustering_raw_sign']
            retrieval = transfer['retrieval_raw_sign']
            transfer_rows.append({
                **keys, 'method': method, 'label_scope': transfer['label_scope'],
                **{f'decoded_rrmse_{view}': transfer['decoded_readout_rrmse'][view]
                   for view in READOUTS},
                'raw_sign_clustering_nmi': clustering['nmi'],
                'raw_sign_clustering_nmi_std': clustering['nmi_std'],
                'raw_sign_clustering_homogeneity': clustering['homogeneity'],
                'raw_sign_clustering_homogeneity_std': clustering['homogeneity_std'],
                'raw_sign_retrieval_sim_at_5': retrieval['sim_at_5'],
                'raw_sign_retrieval_sim_at_10': retrieval['sim_at_10'],
                'raw_sign_retrieval_ambiguous_fraction_at_5': retrieval['ambiguous_cutoff_fraction_at_5'],
                'raw_sign_retrieval_ambiguous_fraction_at_10': retrieval['ambiguous_cutoff_fraction_at_10'],
            })
        by_method = {method: {item['split']: item for item in record['methods'][method]['splits']}
                     for method in METHODS}
        for left, right in PAIRS:
            left_result = record['methods'][left]
            right_result = record['methods'][right]
            for split_id in sorted(by_method[left]):
                left_split, right_split = by_method[left][split_id], by_method[right][split_id]
                paired_rows.append({**keys, 'split': split_id, 'split_seed': left_split['split_seed'],
                                    'candidate_method': left, 'reference_method': right,
                                    'validation_accuracy_difference': (
                                        left_split['validation_accuracy'] - right_split['validation_accuracy']),
                                    'test_accuracy_difference': (
                                        left_split['test_accuracy'] - right_split['test_accuracy']),
                                    'test_macro_f1_difference': (
                                        left_split['test_macro_f1'] - right_split['test_macro_f1']),
                                    'test_map_difference': left_split['test_map'] - right_split['test_map'],
                                    'lift_file_bytes_difference': (
                                        left_result['lift_file_bytes'] - right_result['lift_file_bytes']),
                                    'graph_maps_lift_file_bytes_difference': (
                                        left_result['graph_maps_lift_file_bytes']
                                        - right_result['graph_maps_lift_file_bytes'])})
            left_transfer = left_result['transfer_metrics']
            right_transfer = right_result['transfer_metrics']
            left_cluster, right_cluster = (left_transfer['clustering_raw_sign'],
                                           right_transfer['clustering_raw_sign'])
            left_retrieval, right_retrieval = (left_transfer['retrieval_raw_sign'],
                                               right_transfer['retrieval_raw_sign'])
            paired_transfer_rows.append({
                **keys, 'candidate_method': left, 'reference_method': right,
                **{f'decoded_rrmse_{view}_difference': (
                    left_transfer['decoded_readout_rrmse'][view]
                    - right_transfer['decoded_readout_rrmse'][view]) for view in READOUTS},
                'raw_sign_clustering_nmi_difference': left_cluster['nmi'] - right_cluster['nmi'],
                'raw_sign_clustering_homogeneity_difference': (
                    left_cluster['homogeneity'] - right_cluster['homogeneity']),
                'raw_sign_retrieval_sim_at_5_difference': (
                    left_retrieval['sim_at_5'] - right_retrieval['sim_at_5']),
                'raw_sign_retrieval_sim_at_10_difference': (
                    left_retrieval['sim_at_10'] - right_retrieval['sim_at_10']),
                'raw_sign_retrieval_ambiguous_fraction_at_5_difference': (
                    left_retrieval['ambiguous_cutoff_fraction_at_5']
                    - right_retrieval['ambiguous_cutoff_fraction_at_5']),
                'raw_sign_retrieval_ambiguous_fraction_at_10_difference': (
                    left_retrieval['ambiguous_cutoff_fraction_at_10']
                    - right_retrieval['ambiguous_cutoff_fraction_at_10']),
            })
    return condition_rows, metric_rows, paired_rows, transfer_rows, paired_transfer_rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/paper-fivegraph-v7/rate-distortion-fresh'))
    parser.add_argument('--output', type=Path, default=Path('runs/paper-fivegraph-v7/anchor-count-comparison-v3'))
    parser.add_argument('--encoder-seeds', type=int, nargs='+', default=None)
    parser.add_argument('--split-seeds', type=int, nargs='+', default=None,
                        help='ten stratified split seeds for NPZ graphs and fresh-stratified WikiCS')
    parser.add_argument('--wiki-split-protocol', choices=('fresh-stratified', 'official'), default=None)
    parser.add_argument('--merge-objective', choices=('spatial', 'multiview'), default=None)
    parser.add_argument('--column-objective', choices=('raw_sse', 'multiview_readout'), default=None)
    parser.add_argument('--feedback-rounds', type=int, default=None)
    parser.add_argument('--multiview-width', type=int, default=None)
    parser.add_argument('--dim', type=int, default=None)
    parser.add_argument('--device', default=None, help='defaults to the device recorded by the fixed-rate source run')
    parser.add_argument('--cpu-threads', type=int, default=None,
                        help='defaults to the thread count recorded by the fixed-rate source run')
    parser.add_argument('--max-pair-candidates', type=int, default=16,
                        help='label-free shortlist size used by the three-anchor optimizer')
    parser.add_argument('--kmeans-repeats', type=int, default=10)
    parser.add_argument('--retrieval-block', type=int, default=256)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source = args.source.resolve()
    source_manifest_path = source / 'manifest.json'
    if not source_manifest_path.is_file():
        parser.error(f'missing fixed-rate source manifest at {source_manifest_path}')
    source_manifest = _read(source_manifest_path)
    source_arguments = _validate_source(source_manifest, source)

    encoder_seeds = tuple(source_arguments['seeds'] if args.encoder_seeds is None else args.encoder_seeds)
    split_seeds = tuple(source_arguments['split_seeds'] if args.split_seeds is None else args.split_seeds)
    wiki_split_protocol = args.wiki_split_protocol or source_arguments['wiki_split_protocol']
    merge_objective = args.merge_objective or source_arguments['merge_objective']
    column_objective = args.column_objective or source_arguments['column_objective']
    feedback_rounds = (source_arguments['feedback_rounds'] if args.feedback_rounds is None
                       else args.feedback_rounds)
    multiview_width = (source_arguments['multiview_width'] if args.multiview_width is None
                       else args.multiview_width)
    dim = int(source_manifest['dim'] if args.dim is None else args.dim)
    device = args.device or source_arguments['device']
    cpu_threads = source_arguments['cpu_threads'] if args.cpu_threads is None else args.cpu_threads
    if (not encoder_seeds or len(set(encoder_seeds)) != len(encoder_seeds)
            or min(encoder_seeds) < 0 or max(encoder_seeds) >= 2**32
            or len(split_seeds) != 10 or len(set(split_seeds)) != 10
            or min(split_seeds) < 0 or max(split_seeds) >= 2**32
            or feedback_rounds < 0 or multiview_width < 1 or dim < 1
            or cpu_threads < 1 or args.max_pair_candidates < 2
            or args.kmeans_repeats < 1 or args.retrieval_block < 1):
        parser.error('invalid seed, split, dimension, feedback, thread, or pair-candidate setting')
    if device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')

    output = args.output.resolve()
    settings = {
        'source': str(source), 'source_protocol': source_manifest['protocol_id'],
        'datasets': list(DATASETS), 'encoder_seeds': list(encoder_seeds),
        'split_seeds': list(split_seeds), 'wiki_split_protocol': wiki_split_protocol,
        'wiki_splits': (list(range(10)) if wiki_split_protocol == 'fresh-stratified' else list(range(20))),
        'merge_objective': merge_objective, 'column_objective': column_objective,
        'feedback_rounds': feedback_rounds, 'multiview_width': multiview_width, 'dim': dim,
        'device': device, 'cpu_threads': cpu_threads, 'max_pair_candidates': args.max_pair_candidates,
        'kmeans_repeats': args.kmeans_repeats, 'retrieval_block': args.retrieval_block,
        'methods': list(METHODS), 'validation_role': 'probe stopping or calibration and reported diagnostic',
        'test_role': 'split-level classification score reported descriptively after all choices are locked',
        'transfer_metric_scope': 'all-node post-hoc labels for clustering/retrieval; no metric tunes the maps',
    }
    manifest_path = output / 'manifest.json'
    if args.resume:
        if not manifest_path.is_file():
            parser.error('resume requires an existing comparison manifest')
        manifest = _read(manifest_path)
        if manifest.get('protocol_id') != PROTOCOL_ID or manifest.get('arguments') != settings:
            parser.error('resume requires matching source, model, split, device, and method settings')
    else:
        if output.exists() and any(output.iterdir()):
            parser.error(f'output directory is not empty: {output}')
        output.mkdir(parents=True, exist_ok=True)
        manifest = {'status': 'running', 'protocol_id': PROTOCOL_ID, 'arguments': settings,
                    'source_manifest': str(source_manifest_path),
                    'protocol': 'Rebuild each fixed-rate quotient from the original graph with the declared seed and v7 merge/column/feedback settings. Compare hard, two-anchor, and three-anchor lifts on identical graphs and columns. Map fitting is label-free. Report decoded full-attribute RRMSE for raw_sgc2/raw_sgc4/raw_sign. Report raw_sign clustering and exact retrieval with all-node labels only as post-hoc descriptive metrics. Classification uses split-specific raw_sign probes, validation calibration/stopping, and test accuracy, macro-F1, and mAP after choices are locked. No test metric selects settings. Each byte count measures saved quotient adjacency, feature matrix, map arrays, and lift NPZ.',
                    'completed_conditions': [], 'versions': {'python': sys.version,
                        'numpy': np.__version__, 'scipy': scipy.__version__,
                        'sklearn': sklearn.__version__, 'torch': str(torch.__version__)}}
        _write_json(manifest_path, manifest)

    args.device, args.dim = device, dim
    args.sketch_dim = int(source_manifest['sketch_dim'])
    args.max_pair_candidates = int(args.max_pair_candidates)
    args.merge_objective, args.column_objective = merge_objective, column_objective
    args.feedback_rounds, args.multiview_width = feedback_rounds, multiview_width
    torch.set_num_threads(cpu_threads)
    completed = set(manifest.get('completed_conditions', ()))
    records = []
    source_settings_match = (
        merge_objective == source_arguments['merge_objective']
        and column_objective == source_arguments['column_objective']
        and feedback_rounds == source_arguments['feedback_rounds']
        and multiview_width == source_arguments['multiview_width']
        and dim == source_arguments['dim'])
    try:
        with threadpool_limits(limits=cpu_threads):
            for dataset in DATASETS:
                graph = load_benchmark_graph(
                    dataset, gnnbench_root=source_arguments['gnnbench_root'],
                    wikics_file=source_arguments['wikics_file'], seeds=split_seeds,
                    wiki_split_protocol=wiki_split_protocol)
                expected_split_count = (len(split_seeds) if wiki_split_protocol == 'fresh-stratified'
                                        or dataset != 'wikics' else 20)
                if len(graph.splits) != expected_split_count:
                    raise ValueError(f'{dataset}: split count differs from the requested protocol')
                _verify_source_nodes(source / dataset, graph)
                full_file_bytes = (_matrix_file_bytes(graph.adjacency)
                                   + _matrix_file_bytes(graph.features))
                for seed in encoder_seeds:
                    hierarchy = None
                    full_readouts = None
                    for rate in RATES:
                        condition = _condition_name(rate)
                        key = f'{dataset}:{seed}:{condition}'
                        condition_output = output / dataset / f'seed-{seed}' / condition
                        record_path = condition_output / 'result.json'
                        if args.resume and key in completed and record_path.is_file():
                            record = _read(record_path)
                            records.append(record)
                            continue
                        if hierarchy is None:
                            hierarchy = RepresentativeHierarchy(
                                graph.adjacency, graph.features, [rate[0] for rate in RATES], seed,
                                merge_objective=merge_objective, column_objective=column_objective,
                                multiview_width=multiview_width, multiview_readout_dim=dim,
                                feedback_rounds=feedback_rounds)
                        compact = hierarchy.variants(rate[0], rate[1], (0.,))[0.]
                        cached_quotient = None
                        if seed in SOURCE_ENCODER_SEEDS and source_settings_match:
                            source_dataset = source / dataset
                            source_folder = source_dataset / f'seed-{seed}' / condition
                            cached_quotient = _check_cached_condition(
                                source_dataset, graph, compact, condition, seed)
                            cached_quotient = (source_folder, *cached_quotient)
                        if full_readouts is None:
                            full_started = perf_counter()
                            full_views, full_basis = diffusion_readouts_with_basis(
                                graph.adjacency, graph.features, dim=dim, seed=seed)
                            full_diffusion_seconds = perf_counter() - full_started
                            full_readouts = (full_views, full_basis, full_diffusion_seconds)
                        record = _evaluate_condition(
                            args, graph, seed, condition, compact, condition_output,
                            full_file_bytes, graph.splits, *full_readouts,
                            cached_quotient=cached_quotient)
                        _write_json(record_path, record)
                        records.append(record)
                        completed.add(key)
                        manifest['completed_conditions'] = sorted(completed)
                        _write_json(manifest_path, manifest)
                        print(f'{key}: three-anchor map {record["methods"]["three_anchor"]["lift_file_bytes"]} bytes',
                              flush=True)
        condition_rows, metric_rows, paired_rows, transfer_rows, paired_transfer_rows = _flatten_results(records)
        _write_csv(output / 'condition_sizes.csv', condition_rows)
        _write_csv(output / 'split_metrics.csv', metric_rows)
        _write_csv(output / 'paired_differences.csv', paired_rows)
        _write_csv(output / 'transfer_metrics.csv', transfer_rows)
        _write_csv(output / 'paired_transfer_differences.csv', paired_transfer_rows)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        manifest['status'] = 'interrupted'
        manifest['error'] = str(error)
        raise
    finally:
        _write_json(manifest_path, manifest)


if __name__ == '__main__':
    main()
