"""Paired evaluation of two-anchor interpolation on five transductive graph benchmarks."""

import argparse
from io import BytesIO
import json
from shutil import copyfile
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse
import sklearn
from threadpoolctl import threadpool_limits
import torch

from graphcompress.anchor_interpolation import AnchorLift, READOUTS, fit_anchor_lift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.diffusion_readout import diffusion_readouts
from graphcompress.representation_budget import validate_budget_metadata
from .frozen_readout import select_readout
from .representation_eval import cluster_nodes, retrieve_nodes, score_nodes
from .representation_plan import DATASETS
from .run_frozen_revision import load_representation_input
from .run_representation_study import _json, _save_splits
from .study_reporting import StudyReport

SMALL = set(DATASETS[:3])
SMALL_RUN = Path('runs/representation-frozen-exact')
SMALL_FULL = Path('runs/representation-frozen-full-control')
SMALL_DOWNSTREAM = Path('runs/representation-frozen-other-small')
LARGE_RUN = Path('runs/representation-frozen-large-revision-v1')
LARGE_DOWNSTREAM = Path('runs/representation-frozen-large-downstream-v1')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _compatible(root, args, seed, dataset):
    manifest = _read(root / 'manifest.json')
    settings = manifest['arguments']
    if (manifest['status'] != 'complete' or seed not in settings['encoder_seeds']
            or dataset not in settings['datasets'] or settings['dim'] != args.dim
            or settings.get('probe_epochs', args.probe_epochs) != args.probe_epochs
            or settings.get('kmeans_repeats', 10) != 10 or settings.get('retrieval_block', 256) != 256):
        raise ValueError(f'incompatible historical control at {root}/{dataset}/seed-{seed}')


def _check_splits(root, graph):
    with np.load(root / graph.name / 'rows.npz', allow_pickle=False) as saved:
        if not np.array_equal(saved['source_node_ids'], graph.node_ids):
            raise ValueError(f'source node IDs differ for {root}/{graph.name}')
        for split in graph.splits:
            for name in ('train_mask', 'validation_mask', 'test_mask', 'stopping_mask'):
                key = f'split_{split.index}_{name}'
                mask = getattr(split, name)
                if ((mask is None) != (key not in saved)
                        or (mask is not None and not np.array_equal(saved[key], np.flatnonzero(mask)))):
                    raise ValueError(f'historical split mismatch at {root}/{graph.name}/{key}')


def _existing_classification(graph, seed):
    dataset = graph.name
    conditions = {}
    for condition in ('hard-lift', 'full-diffusion'):
        hard = condition == 'hard-lift'
        if dataset in SMALL:
            source = SMALL_RUN if hard else SMALL_FULL
            directory = source / dataset / f'seed-{seed}'
            details = [_read(directory / f'split-{s.index}.json') for s in graph.splits]
            conditions[condition] = {s.index: {'readout': record['selected'], 'metrics': record['test_metrics']}
                                     for s, record in zip(graph.splits, details)}
        else:
            budget = 'adaptive' if hard else 'identity'
            path = LARGE_RUN / dataset / f'seed-{seed}' / budget / 'readouts.json'
            conditions[condition] = {s['split']: {'readout': s['selected_readout'],
                                      'metrics': s['views'][s['selected_readout']]['test_metrics']}
                                     for s in _read(path)['splits']}
    return conditions


def _matrix_filesize(matrix):
    stream = BytesIO()
    if sparse.issparse(matrix):
        sparse.save_npz(stream, matrix, compressed=True)
    else:
        np.save(stream, matrix, allow_pickle=False)
    return stream.tell()


def _record(report, result):
    dataset, seed = result['dataset'], result['seed']
    for item in result['splits']:
        split = item['split']
        for method, record in item['methods'].items():
            for metric in ('accuracy', 'macro_f1', 'map'):
                report.record('classification', dataset, method, 'default', seed, split,
                              'test_' + metric, record['metrics'][metric])
            if method != 'full-diffusion':
                variant = 'full' if method == 'project' else 'hard_owner'
                report.record('ablation', dataset, 'project', variant, seed, split,
                              'test_accuracy', record['metrics']['accuracy'])
        validation = item['validation']
        for name, record in validation.items():
            report.record('sensitivity', dataset, 'project', name, seed, split,
                          'validation_accuracy', record['validation_accuracy'])
        chosen = item['methods']['project']['readout']
        report.record('sensitivity', dataset, 'project', 'default', seed, split,
                      'validation_accuracy', validation[chosen]['validation_accuracy'])
    for method, views in result['downstream'].items():
        for name, values in views.items():
            for metric in ('nmi', 'homogeneity'):
                report.record('clustering', dataset, method, name, seed, None, metric, values['clustering'][metric])
            for metric in ('sim_at_5', 'sim_at_10', 'ambiguous_cutoff_fraction_at_5',
                           'ambiguous_cutoff_fraction_at_10'):
                report.record('retrieval', dataset, method, name, seed, None, metric, values['retrieval'][metric])
    legacy_storage_metrics = {
        'full_graph_array_bytes', 'hard_graph_array_bytes', 'added_map_raw_bytes',
        'full_graph_file_bytes', 'hard_graph_file_bytes', 'added_map_file_bytes',
        'input_payload_ratio', 'input_file_ratio',
    }
    for metric, value in result['cost'].items():
        if metric in legacy_storage_metrics:
            continue
        if metric.startswith('hard_lift_'):
            method, variant = 'hard-lift', 'adaptive'
            report_metric = metric.removeprefix('hard_lift_')
        elif metric.startswith('full_diffusion_'):
            method, variant = 'full-diffusion', 'default'
            report_metric = metric.removeprefix('full_diffusion_')
        else:
            method, variant, report_metric = 'project', 'adaptive', metric
        report.record('efficiency', dataset, method, variant, seed, None, report_metric, value)


def _evaluate(args, graph, seed, archive_file_bytes):
    dataset = graph.name
    budget_root = args.budget_root_small if dataset in SMALL else args.budget_root_large
    folder = budget_root / dataset / f'seed-{seed}' / 'budget-adaptive'
    downstream_root = SMALL_DOWNSTREAM if dataset in SMALL else LARGE_DOWNSTREAM
    recompute_hard = args.recompute_hard_lift or args.recompute_controls
    previous = None
    historical = {}
    if not args.recompute_controls:
        sources = (SMALL_RUN, SMALL_FULL, SMALL_DOWNSTREAM) if dataset in SMALL else (LARGE_RUN, LARGE_DOWNSTREAM)
        for source in sources:
            _compatible(source, args, seed, dataset)
        previous = _read(downstream_root / dataset / f'seed-{seed}.json')
        historical = _existing_classification(graph, seed)

    started = perf_counter()
    meta = _read(folder / 'candidates.json')
    validate_budget_metadata(meta, expected_readout_dim=args.dim,
                             expected_merge_objective=args.merge_objective,
                             expected_column_objective=args.column_objective,
                             expected_feedback_rounds=args.feedback_rounds)
    a, x, owner, budget = load_representation_input(folder, graph, expected_readout_dim=args.dim,
                                           expected_merge_objective=args.merge_objective,
                                           expected_column_objective=args.column_objective,
                                           expected_feedback_rounds=args.feedback_rounds)
    if meta['multiview_width'] != args.multiview_width:
        raise ValueError(f'{dataset} seed {seed}: budget multiview width differs from the requested width')
    if meta['selected_index'] == 0:
        centers, columns = np.arange(len(owner)), np.arange(x.shape[1])
    else:
        with np.load(folder / 'maps.npz', allow_pickle=False) as maps:
            centers, columns = maps['centers'], maps['columns']
    load_seconds = perf_counter() - started
    if not recompute_hard and previous is not None:
        expected_selection = {'selection_protocol': meta['selection_protocol'],
                              'merge_objective': meta['merge_objective'],
                              'column_objective': meta['column_objective'],
                              'feedback_rounds': meta['feedback_rounds'],
                              'multiview_width': meta['multiview_width'],
                              'readout_dim': meta['readout_dim']}
        if previous.get('budget_selection') != expected_selection:
            raise ValueError(f'{dataset} seed {seed}: historical controls use a different budget protocol')
        expected = previous['selected_budget']
        for key in ('node_count', 'column_count', 'payload_bytes', 'contrast_strength',
                    'merge_objective', 'column_objective', 'feedback_rounds',
                    'multiview_width', 'readout_dim',
                    'full_attribute_two_anchor_readout_rrmse'):
            if key not in expected or key not in budget or expected[key] != budget[key]:
                raise ValueError(f'{dataset} seed {seed}: historical budget mismatch {key}')

    run = args.output / dataset / f'seed-{seed}'
    run.mkdir(exist_ok=True)
    print(f'{dataset} seed {seed}: evaluating frozen interpolation', flush=True)
    path = run / 'lift.npz'
    selected_map = folder / 'lift.npz'
    # The exact deployed lift was fitted and charged during v7 selection. Refitting
    # it with another BLAS/thread setting can change the map after the fidelity gate.
    reuse_selected = bool(meta['selected_index'] and args.sketch_dim == 128)
    fit_seconds = write_seconds = map_load_seconds = 0.
    if reuse_selected:
        started = perf_counter()
        copyfile(selected_map, path)
        write_seconds = perf_counter() - started
        started = perf_counter()
        lift = AnchorLift.load(path, owner)
        map_load_seconds = perf_counter() - started
        if path.stat().st_size != budget['actual_lift_file_bytes']:
            raise ValueError('the selected lift size differs from the budget record')
    elif meta['selected_index']:
        started = perf_counter()
        lift = fit_anchor_lift(graph.adjacency, graph.features, owner, centers, columns, seed=seed,
                               compact_adjacency=a, compact_features=x, sketch_dim=args.sketch_dim,
                               readout_dim=args.dim)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        lift.save(path)
        write_seconds = perf_counter() - started
        started = perf_counter()
        lift = AnchorLift.load(path, owner)
        map_load_seconds = perf_counter() - started
    else:
        lift = None  # identity serves original node rows, with no correction map on disk
    started = perf_counter()
    compact = diffusion_readouts(a, x, dim=args.dim, seed=seed)
    diffusion_seconds = perf_counter() - started
    compact_bytes = sum(z.nbytes for z in compact.values())
    hard_views = ({name: values[owner] for name, values in compact.items()}
                  if recompute_hard else None)
    started = perf_counter()
    views = lift.apply(compact) if lift is not None else compact
    apply_seconds = perf_counter() - started
    del compact

    method_views = {'project': views}
    if recompute_hard:
        method_views['hard-lift'] = hard_views
    full_diffusion_seconds = None
    if args.recompute_controls:
        started = perf_counter()
        method_views['full-diffusion'] = diffusion_readouts(
            graph.adjacency, graph.features, dim=args.dim, seed=seed)
        full_diffusion_seconds = perf_counter() - started

    splits = []
    identity = np.arange(len(graph.node_ids))
    probe_seconds = dict.fromkeys(method_views, 0.)
    probe_peaks = dict.fromkeys(method_views, 0 if args.device.startswith('cuda') else None)
    for split in graph.splits:
        test = np.flatnonzero(split.test_mask)
        methods = {method: rows[split.index] for method, rows in historical.items()}
        validation_methods = {}
        for method, current_views in method_views.items():
            if args.device.startswith('cuda'):
                torch.cuda.synchronize(args.device)
                torch.cuda.reset_peak_memory_stats(args.device)
            started = perf_counter()
            name, logits, diagnostics = select_readout(
                current_views, identity, split, graph.labels, seed, args.device,
                args.probe_epochs, split.stopping_mask is None)
            methods[method] = {'readout': name, 'metrics': score_nodes(logits, test, graph.labels[test])}
            validation_methods[method] = diagnostics
            if args.device.startswith('cuda'):
                torch.cuda.synchronize(args.device)
                probe_peaks[method] = max(probe_peaks[method], torch.cuda.max_memory_allocated(args.device))
            probe_seconds[method] += perf_counter() - started
            del logits
        splits.append({'split': split.index, 'methods': methods,
                       'validation': validation_methods.get('project'),
                       'validation_methods': validation_methods})

    downstream = {}
    if previous is not None:
        downstream['hard-lift'] = previous['conditions']['project']['views']
        downstream['full-diffusion'] = previous['conditions']['full-diffusion']['views']
    print(f'{dataset} seed {seed}: {len(splits)} splits scored, evaluating exact neighbors', flush=True)
    clustering_seconds, retrieval_seconds = {}, {}
    for method, current_views in method_views.items():
        downstream[method] = {}
        clustering_seconds[method], retrieval_seconds[method] = 0., 0.
        for name in args.downstream_views:
            started = perf_counter()
            clusters = cluster_nodes(current_views[name], graph.labels, seed=seed, repeats=10)
            clustering_seconds[method] += perf_counter() - started
            started = perf_counter()
            retrieval = retrieve_nodes(current_views[name], graph.labels, block_size=256)
            retrieval_seconds[method] += perf_counter() - started
            downstream[method][name] = {'clustering': clusters, 'retrieval': retrieval}

    full_raw = meta['candidates'][0]['payload_bytes']
    if meta['selected_index']:
        files = [folder / 'adjacency.npz', folder / 'maps.npz',
                 folder / ('features.npz' if sparse.issparse(x) else 'features.npy')]
        base_file = sum(f.stat().st_size for f in files)
    else:
        base_file = archive_file_bytes
    added_file = path.stat().st_size if lift is not None else 0
    added_raw = lift.nbytes if lift is not None else 0
    cost = {'full_graph_array_bytes': full_raw, 'hard_graph_array_bytes': budget['payload_bytes'],
            'added_map_raw_bytes': added_raw, 'full_graph_file_bytes': archive_file_bytes,
            'hard_graph_file_bytes': base_file, 'added_map_file_bytes': added_file,
            'input_payload_ratio': (budget['payload_bytes'] + added_raw) / full_raw,
            'input_file_ratio': (base_file + added_file) / archive_file_bytes,
            'budget_graph_load_seconds': load_seconds, 'offline_budget_seconds': meta.get('seconds'),
            'map_fit_seconds': fit_seconds, 'map_write_seconds': write_seconds,
            'map_load_seconds': map_load_seconds, 'diffusion_seconds': diffusion_seconds,
            'all_node_lift_seconds': apply_seconds,
            'linear_probe_and_scoring_seconds': probe_seconds['project'],
            'peak_cuda_probe_allocated_bytes': probe_peaks['project'],
            'clustering_seconds': clustering_seconds['project'],
            'retrieval_seconds': retrieval_seconds['project'], 'frozen_compact_views_bytes': compact_bytes,
            'frozen_all_node_views_bytes': sum(z.nbytes for z in views.values()),
            'serialized_file_bytes': int(base_file + added_file),
            'serialized_file_ratio': (base_file + added_file) / archive_file_bytes}
    if 'hard-lift' in method_views:
        cost['hard_lift_serialized_file_bytes'] = int(base_file)
        cost['hard_lift_serialized_file_ratio'] = base_file / archive_file_bytes
    if 'full-diffusion' in method_views:
        cost['full_diffusion_serialized_file_bytes'] = int(archive_file_bytes)
    for method, prefix in (('hard-lift', 'hard_lift_'), ('full-diffusion', 'full_diffusion_')):
        if method in method_views:
            cost[prefix + 'linear_probe_and_scoring_seconds'] = probe_seconds[method]
            cost[prefix + 'peak_cuda_probe_allocated_bytes'] = probe_peaks[method]
            cost[prefix + 'clustering_seconds'] = clustering_seconds[method]
            cost[prefix + 'retrieval_seconds'] = retrieval_seconds[method]
            if method == 'hard-lift':
                cost[prefix + 'end_to_end_classification_seconds'] = (
                    (cost['offline_budget_seconds'] or 0.) + load_seconds + diffusion_seconds + probe_seconds[method])
            elif full_diffusion_seconds is not None:
                cost[prefix + 'end_to_end_classification_seconds'] = (
                    full_diffusion_seconds + probe_seconds[method])
    if full_diffusion_seconds is not None:
        cost['full_diffusion_diffusion_seconds'] = full_diffusion_seconds
    if cost['offline_budget_seconds'] is not None:
        cost['end_to_end_classification_seconds'] = (cost['offline_budget_seconds'] + load_seconds + fit_seconds
            + write_seconds + map_load_seconds + diffusion_seconds + apply_seconds + probe_seconds['project'])
    return {'dataset': dataset, 'seed': seed, 'budget_source': str(folder), 'budget': budget,
            'budget_selection': {'selection_protocol': meta['selection_protocol'],
                                 'merge_objective': meta['merge_objective'],
                                 'column_objective': meta['column_objective'],
                                 'feedback_rounds': meta['feedback_rounds'],
                                 'multiview_width': meta['multiview_width'],
                                 'readout_dim': meta['readout_dim']}, 'cost': cost,
            'fit': {'reused_budget_lift': reuse_selected, 'changed_nodes': int(lift.rows.size) if lift is not None else 0, 'noncenters': len(owner) - len(centers),
                    'hard_sketch_rrmse': lift.hard_fit_error if lift is not None else 0.,
                    'interpolated_sketch_rrmse': lift.fit_error if lift is not None else 0.,
                    'view_widths': {name: z.shape[1] for name, z in views.items()}},
            'splits': splits, 'downstream': downstream}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    p.add_argument('--encoder-seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--split-seeds', type=int, nargs='+', default=list(range(20, 30)),
                   help='fresh stratified split seeds for NPZ and, when selected, WikiCS')
    p.add_argument('--wiki-split-protocol', choices=('official', 'fresh-stratified'), default='official')
    p.add_argument('--wiki-splits', type=int, nargs='+', choices=range(20), default=list(range(20)))
    p.add_argument('--budget-root-small', type=Path, default=Path('runs/representation-budget-two-anchor-v2'))
    p.add_argument('--budget-root-large', type=Path, default=Path('runs/representation-budget-two-anchor-v2'))
    p.add_argument('--merge-objective', choices=('spatial', 'multiview'), default='multiview')
    p.add_argument('--column-objective', choices=('raw_sse', 'multiview_readout'),
                   default='multiview_readout')
    p.add_argument('--multiview-width', type=int, default=16)
    p.add_argument('--feedback-rounds', type=int, default=1)
    p.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    p.add_argument('--output', type=Path, default=Path('runs/representation-anchor-interpolation-fresh-splits-v1'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--cpu-threads', type=int, default=6)
    p.add_argument('--sketch-dim', type=int, default=128)
    p.add_argument('--downstream-views', choices=READOUTS, nargs='+', default=list(READOUTS),
                   help='prespecified frozen readouts for clustering/retrieval; classification uses all readouts')
    p.add_argument('--tolerance', type=float, default=.35, help='required cached fidelity gate')
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--probe-epochs', type=int, default=300)
    p.add_argument('--recompute-hard-lift', action='store_true',
                   help='recompute the hard-owner control from the supplied budget')
    p.add_argument('--recompute-controls', action=argparse.BooleanOptionalAction, default=True,
                   help='evaluate project, hard-lift, and full graph on the supplied splits')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    recompute_hard = args.recompute_hard_lift or args.recompute_controls
    if (any(len(x) != len(set(x)) for x in (args.datasets, args.encoder_seeds, args.split_seeds, args.wiki_splits, args.downstream_views))
            or args.cpu_threads < 1 or args.multiview_width < 1 or args.dim < 1
            or args.feedback_rounds < 0 or not np.isfinite(args.tolerance) or args.tolerance < 0
            or any(not 0 <= seed < 2**32
                                           for seed in (*args.encoder_seeds, *args.split_seeds))):
        p.error('dataset and 32-bit encoder/split IDs must be unique and thread count positive')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA is unavailable')
    settings = {k: str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v
                for k, v in vars(args).items() if k != 'resume'}
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = args.output / 'manifest.json'
    if args.resume and (not manifest_path.is_file() or _read(manifest_path)['arguments'] != settings):
        p.error('resume requires a matching protocol')
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    manifest = {'status': 'running', 'arguments': settings, 'python': sys.executable,
                'versions': {'torch': str(torch.__version__), 'numpy': np.__version__,
                             'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
                'device_name': torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else 'CPU',
                'budget_selection': {'merge_objective': args.merge_objective,
                                     'column_objective': args.column_objective,
                                     'feedback_rounds': args.feedback_rounds,
                                     'multiview_width': args.multiview_width,
                                     'readout_dim': args.dim},
                'method': 'project = unchanged adaptive representative graph and compact diffusion, common convex two-anchor lift. Actual centers retain their embedding. Test labels are used solely for scoring.',
                'controls': ('project, hard-lift and full-diffusion are all recomputed from the supplied budget and graph.'
                             if args.recompute_controls else
                             'historical hard-lift and full-graph controls are reused unless hard-lift recomputation is requested. Exact historical masks are checked.'),
                'historical_sources': [] if args.recompute_controls else [str(v) for v in (SMALL_RUN, SMALL_FULL, SMALL_DOWNSTREAM, LARGE_RUN, LARGE_DOWNSTREAM)],
                'primary': 'raw_sign mixed view for clustering and all-query exact cosine retrieval. Validation-selected readout for classification. Additional frozen readouts are listed in downstream_views.',
                'storage': 'Input graph array bytes include base maps and additional lift arrays and diagnostics. File bytes use actual compressed CSR/NPY + maps + lift.npz versus full adjacency and attributes serialized with identical codecs. No identity maps charged to full graph.',
                'timing': 'Budget preparation includes compilation of the accepted map. With sketch_dim=128 the archived map is loaded, so incremental compilation is zero. File copying, loading, diffusion, lifting and probes are reported separately. Elapsed times reflect concurrent workloads.',
                'completed': [], 'budget_selections': {}}
    _json(manifest_path, manifest)
    report = StudyReport(args.output / 'tables')
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root,
                                             wikics_file=args.wikics_file, seeds=args.split_seeds,
                                             wiki_split_protocol=args.wiki_split_protocol)
                if dataset == 'wikics':
                    graph = type(graph)(graph.name, graph.adjacency, graph.features, graph.labels,
                                        graph.node_ids, tuple(s for s in graph.splits
                                        if s.index in args.wiki_splits))
                if dataset == 'wikics' and {s.index for s in graph.splits} != set(args.wiki_splits):
                    raise ValueError('requested WikiCS split indexes are unavailable under this protocol')
                if not args.recompute_controls:
                    sources = (SMALL_RUN, SMALL_FULL) if dataset in SMALL else (LARGE_RUN,)
                    for root in sources:
                        _check_splits(root, graph)
                directory = args.output / dataset
                directory.mkdir(exist_ok=True)
                if args.resume and (directory / 'rows.npz').is_file():
                    _check_splits(args.output, graph)
                _save_splits(directory, graph, graph.splits)
                size = _matrix_filesize(graph.adjacency) + _matrix_filesize(graph.features)
                for seed in args.encoder_seeds:
                    budget_folder = (args.budget_root_small if dataset in SMALL else args.budget_root_large) / dataset / f'seed-{seed}' / 'budget-adaptive'
                    budget_meta = _read(budget_folder / 'candidates.json')
                    validate_budget_metadata(budget_meta, expected_readout_dim=args.dim,
                                             expected_merge_objective=args.merge_objective,
                                           expected_column_objective=args.column_objective,
                                           expected_feedback_rounds=args.feedback_rounds)
                    if budget_meta.get('policy') != 'adaptive' or budget_meta.get('tolerance') != args.tolerance:
                        raise ValueError(f'{dataset} seed {seed}: expected an adaptive budget at the requested tolerance')
                    if budget_meta['multiview_width'] != args.multiview_width:
                        raise ValueError(f'{dataset} seed {seed}: budget multiview width differs from the requested width')
                    budget_selection = {'selection_protocol': budget_meta['selection_protocol'],
                                        'merge_objective': budget_meta['merge_objective'],
                                        'column_objective': budget_meta['column_objective'],
                                        'feedback_rounds': budget_meta['feedback_rounds'],
                                        'multiview_width': budget_meta['multiview_width'],
                                        'readout_dim': budget_meta['readout_dim']}
                    manifest['budget_selections'][f'{dataset}/seed-{seed}'] = budget_selection
                    result_path = directory / f'seed-{seed}' / 'paired.json'
                    if args.resume and result_path.is_file():
                        result = _read(result_path)
                        if (result.get('budget_selection') != budget_selection
                                or result.get('budget') != budget_meta['candidates'][budget_meta['selected_index']]):
                            raise ValueError(f'{dataset} seed {seed}: saved result uses a different budget protocol')
                        cost_fields = result.get('cost', {})
                        needs_timing_repair = (
                            'serialized_file_bytes' not in cost_fields
                            or (recompute_hard and (
                                'hard_lift_linear_probe_and_scoring_seconds' not in cost_fields
                                or 'hard_lift_serialized_file_bytes' not in cost_fields))
                            or (args.recompute_controls and (
                                'full_diffusion_linear_probe_and_scoring_seconds' not in cost_fields
                                or 'full_diffusion_serialized_file_bytes' not in cost_fields)))
                        if needs_timing_repair:
                            result = _evaluate(args, graph, seed, size)
                            _json(result_path, result)
                    else:
                        result = _evaluate(args, graph, seed, size)
                        _json(result_path, result)
                    _record(report, result)
                    report.save()
                    manifest['completed'].append([dataset, seed])
                    _json(manifest_path, manifest)
                    print(f'{dataset} seed {seed}: paired metrics saved', flush=True)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        _json(manifest_path, manifest)


if __name__ == '__main__':
    main()
