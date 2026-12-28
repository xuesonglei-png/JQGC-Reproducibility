"""Paired pooling and feature controls on the fifteen frozen representative budgets."""

import argparse
from collections import defaultdict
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

from graphcompress.anchor_interpolation import AnchorLift, READOUTS, fit_anchor_lift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.diffusion_readout import diffusion_readouts
from graphcompress.pooling_controls import matched_graph, serialized_payload_bytes
from graphcompress.representation_graph import RepresentativeGraph
from graphcompress.structure import Partition
from .frozen_calibration import calibrate_logits
from .representation_eval import fit_linear_probe, score_nodes
from .representation_plan import DATASETS
from .run_frozen_revision import load_representation_input
from .run_representation_study import _json, _save_splits


STRATEGIES = ('project_zero', 'random_connected', 'heavy_edge', 'random_columns')
AUDIT_STREAMS = (94011, 94012)
AUDIT_DIM = 32
FIT_DIM = 128
READOUT_DIM = 128
PROBE_EPOCHS = 300


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _matrix_bytes(matrix):
    if sparse.issparse(matrix):
        return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    return matrix.nbytes


def _load_budget(args, graph, seed):
    root = args.large_budget if graph.name.startswith('coauthor-') else args.small_budget
    folder = root / graph.name / f'seed-{seed}' / 'budget-adaptive'
    meta = _read(folder / 'candidates.json')
    a, x, owner, selected = load_representation_input(folder, graph, expected_readout_dim=READOUT_DIM,
                                                  expected_merge_objective=args.merge_objective,
                                                  expected_column_objective=args.column_objective,
                                                  expected_feedback_rounds=args.feedback_rounds)
    if meta.get('policy') != 'adaptive' or meta.get('tolerance') != args.tolerance:
        raise ValueError(f'{graph.name} seed {seed}: cached policy or tolerance mismatch')
    if meta['multiview_width'] != args.multiview_width:
        raise ValueError(f'{graph.name} seed {seed}: budget multiview width differs from the requested width')
    if meta['selected_index'] == 0:
        centers, columns = np.arange(x.shape[0]), np.arange(x.shape[1])
    else:
        with np.load(folder / 'maps.npz', allow_pickle=False) as maps:
            centers, columns = maps['centers'], maps['columns']
    return RepresentativeGraph(a, x, Partition(centers, owner), columns), selected, folder, meta


def _audit_targets(graph, seed):
    targets = {}
    for stream in AUDIT_STREAMS:
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
        directions = rng.standard_normal((graph.features.shape[1], AUDIT_DIM), dtype=np.float32)
        directions /= np.sqrt(np.float32(AUDIT_DIM))
        sketch = graph.features @ directions
        targets[stream] = (directions, diffusion_readouts(graph.adjacency, sketch, dim=AUDIT_DIM, seed=seed))
    return targets


def _audit(graph, compact, targets, lift, seed):
    result = []
    masks = {'all': slice(None)}
    center = np.zeros(len(graph.node_ids), dtype=bool)
    center[compact.partition.centers] = True
    masks.update(centers=center, noncenters=~center)
    if graph.name == 'coauthor-physics':
        degree = np.asarray(graph.adjacency.sum(axis=1)).ravel()
        cutoff = np.quantile(degree, .75)
        masks.update(degree_top_quartile=degree >= cutoff, degree_below_top_quartile=degree < cutoff)
    for stream, (directions, full_views) in targets.items():
        sketch = compact.features @ directions[compact.columns]
        views = diffusion_readouts(compact.adjacency, sketch, dim=AUDIT_DIM, seed=seed)
        for how in ('hard', 'two_anchor'):
            for name in READOUTS:
                lifted = views[name][compact.partition.owner] if how == 'hard' else lift.apply(views[name])
                error = lifted - full_views[name]
                row_error = np.einsum('ij,ij->i', error, error, dtype=np.float64)
                row_norm = np.einsum('ij,ij->i', full_views[name], full_views[name], dtype=np.float64)
                for group, rows in masks.items():
                    denominator = float(row_norm[rows].sum())
                    if not denominator:
                        continue
                    result.append({'stream': stream, 'lift': how, 'view': name, 'group': group,
                                   'node_count': int(row_norm[rows].size),
                                   'rrmse': float(np.sqrt(row_error[rows].sum() / denominator))})
    return result


def _map(args, graph, compact, strategy, selected, folder, target_folder, seed):
    shared = args.anchor_run / graph.name / f'seed-{seed}'
    manifest = args.anchor_run / 'manifest.json'
    source = shared / 'lift.npz'
    matches_saved = strategy == 'project_cached_contrast' or (strategy == 'project_zero' and selected['contrast_strength'] == 0.)
    chosen_map = folder / 'lift.npz'
    if matches_saved and chosen_map.is_file():
        # Use the exact map charged and accepted by the selector. Its fitting cost
        # is already included in budget_search_seconds_reference.
        if chosen_map.stat().st_size != selected['actual_lift_file_bytes']:
            raise ValueError('the selected lift size differs from the budget record')
        return AnchorLift.load(chosen_map, compact.partition.owner), {
            'source': str(chosen_map), 'fit_seconds': 0., 'fit_reused': True,
            'file_bytes': chosen_map.stat().st_size}
    if matches_saved and source.is_file() and (shared / 'paired.json').is_file() and manifest.is_file():
        previous = _read(shared / 'paired.json')
        config = _read(manifest)['arguments']
        if (config.get('sketch_dim') == FIT_DIM and previous['seed'] == seed and previous['dataset'] == graph.name
                and Path(previous['budget_source']).resolve() == folder.resolve()
                and previous['budget'] == selected):
            lift = AnchorLift.load(source, compact.partition.owner)
            return lift, {'source': str(source), 'fit_seconds': previous['cost']['map_fit_seconds'],
                          'fit_reused': True, 'file_bytes': source.stat().st_size}
    started = perf_counter()
    lift = fit_anchor_lift(graph.adjacency, graph.features, compact.partition.owner,
                           compact.partition.centers, compact.columns, seed=seed, sketch_dim=FIT_DIM,
                           compact_adjacency=compact.adjacency, compact_features=compact.features, readout_dim=READOUT_DIM)
    seconds = perf_counter() - started
    path = target_folder / f'{strategy}-lift.npz'
    lift.save(path)
    return AnchorLift.load(path, compact.partition.owner), {'source': str(path), 'fit_seconds': seconds,
                          'fit_reused': False, 'file_bytes': path.stat().st_size}


def _score(graph, embedding, seed, device, splits=None):
    result = []
    for split in graph.splits if splits is None else splits:
        train, val, test = (np.flatnonzero(x) for x in (split.train_mask, split.validation_mask, split.test_mask))
        stop = None if split.stopping_mask is None else np.flatnonzero(split.stopping_mask)
        logits, probe = fit_linear_probe(embedding, train, graph.labels[train], num_classes=int(max(graph.labels[train])) + 1,
                                        stop_rows=stop, stop_labels=None if stop is None else graph.labels[stop],
                                        epochs=PROBE_EPOCHS, device=device, seed=seed)
        calibration = None
        if split.stopping_mask is None:
            logits, calibration = calibrate_logits(logits, train, graph.labels[train], val, graph.labels[val])
        scores = score_nodes(logits, test, graph.labels[test])
        result.append({'split': split.index, 'test_accuracy': scores['accuracy'],
                       'test_macro_f1': scores['macro_f1'], 'test_map': scores['map'], 'probe': probe,
                       'validation_accuracy': float((logits[val].argmax(1) == graph.labels[val]).mean()),
                       'calibration': calibration})
    return result


def _condition(args, graph, seed, strategy, reference, selected, folder, meta, targets,
               target_folder, splits):
    started = perf_counter()
    cached = strategy == 'project_cached_contrast' or (strategy == 'project_zero' and selected['contrast_strength'] == 0.)
    compact = reference if cached else matched_graph(
        graph.adjacency, graph.features, reference.partition.centers, reference.partition.owner, reference.columns,
        strategy=strategy, seed=seed)
    construction = perf_counter() - started
    if compact.features.shape != reference.features.shape or len(compact.partition.owner) != len(graph.node_ids):
        raise ValueError('the matched control changed its node or column count')
    raw = {'adjacency': _matrix_bytes(compact.adjacency), 'features': _matrix_bytes(compact.features),
           'maps': 4 * (len(compact.partition.owner) + len(compact.partition.centers) + len(compact.columns))}
    file_size = serialized_payload_bytes(compact)
    lift, map_info = _map(args, graph, compact, strategy, selected, folder, target_folder, seed)
    start_audit = perf_counter()
    fidelity = _audit(graph, compact, targets, lift, seed)
    audit_seconds = perf_counter() - start_audit
    start_diffusion = perf_counter()
    embedding = diffusion_readouts(compact.adjacency, compact.features, dim=READOUT_DIM, seed=seed)['raw_sign']
    diffusion_seconds = perf_counter() - start_diffusion
    scores, costs = {}, {}
    for how in ('hard', 'two_anchor'):
        started = perf_counter()
        lifted = embedding[compact.partition.owner] if how == 'hard' else lift.apply(embedding)
        lift_seconds = perf_counter() - started
        started = perf_counter()
        scores[how] = _score(graph, lifted, seed, args.device, splits=splits)
        if args.device.startswith('cuda'):
            torch.cuda.synchronize(args.device)
        probe_seconds = perf_counter() - started
        costs[how] = {'array_bytes': int(sum(raw.values()) + (0 if how == 'hard' else lift.nbytes)),
                      'file_bytes': int(file_size['total_bytes'] + (0 if how == 'hard' else map_info['file_bytes'])),
                      'apply_seconds': lift_seconds, 'probe_calibration_scoring_seconds': probe_seconds}
        del lifted
    return {'dataset': graph.name, 'seed': seed, 'strategy': strategy,
            'budget_selection': {'selection_protocol': meta['selection_protocol'],
                                 'merge_objective': meta['merge_objective'],
                                 'column_objective': meta['column_objective'],
                                 'feedback_rounds': meta['feedback_rounds'],
                                 'multiview_width': meta['multiview_width'],
                                 'readout_dim': meta['readout_dim']},
            'node_count': len(graph.node_ids),
            'representative_count': len(compact.partition.centers), 'column_count': len(compact.columns),
            'view_width': embedding.shape[1], 'undirected_edges': compact.adjacency.nnz // 2,
            'contrast_strength': selected['contrast_strength'] if strategy == 'project_cached_contrast' else 0.,
            'budget_index': meta['selected_index'], 'selected_budget': selected,
            'budget_root': str(folder), 'full_array_bytes': meta['candidates'][0]['payload_bytes'],
            'budget_search_seconds_reference': meta.get('seconds'), 'budget_graph_reused': cached,
            'graph_construction_seconds': construction, 'graph_array_bytes': raw, 'graph_file_bytes': file_size,
            'diffusion_seconds': diffusion_seconds, 'audit_seconds': audit_seconds, 'fidelity': fidelity,
            'two_anchor_map': {**map_info, 'changed_nodes': len(lift.rows), 'map_array_bytes': lift.nbytes,
                               'fit_hard_error': lift.hard_fit_error, 'fit_two_anchor_error': lift.fit_error},
            'classifications': scores, 'costs': costs}


def _write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _tables(output):
    fidelity, scores, cost_rows = [], [], []
    for path in sorted(output.glob('*/seed-*/*.json')):
        rec = _read(path)
        keys = {k: rec[k] for k in ('dataset', 'seed', 'strategy')}
        for point in rec['fidelity']:
            fidelity.append({**keys, **point})
        for lift, splits in rec['classifications'].items():
            for point in splits:
                scores.append({**keys, 'lift': lift, **{k: point[k] for k in ('split', 'test_accuracy',
                    'test_macro_f1', 'test_map', 'validation_accuracy')}})
        for lift, values in rec['costs'].items():
            cost_rows.append({**keys, 'lift': lift, **{k: rec[k] for k in ('node_count', 'representative_count',
                'column_count', 'view_width', 'undirected_edges', 'contrast_strength')}, **values,
                'full_array_bytes': rec['full_array_bytes'], 'array_ratio_to_full': values['array_bytes'] / rec['full_array_bytes'],
                'graph_construction_seconds': rec['graph_construction_seconds'], 'diffusion_seconds': rec['diffusion_seconds'],
                'map_fit_seconds': rec['two_anchor_map']['fit_seconds'] if lift == 'two_anchor' else 0.})
    for name, rows in (('fidelity', fidelity), ('classification', scores), ('cost', cost_rows)):
        _write_csv(output / (name + '.csv'), rows)
    pairs = []
    groups = ((scores, ('lift', 'split'), ('test_accuracy', 'test_macro_f1', 'test_map')),
              (fidelity, ('lift', 'stream', 'view', 'group'), ('rrmse',)),
              (cost_rows, ('lift',), ('array_bytes', 'file_bytes', 'array_ratio_to_full')))
    for rows, extra, metrics in groups:
        key = ('dataset', 'seed', *extra)
        reference = {tuple(row[k] for k in key): row for row in rows if row['strategy'] == 'project_zero'}
        for row in rows:
            if row['strategy'] == 'project_zero':
                continue
            base = reference.get(tuple(row[k] for k in key))
            if base is None:
                continue
            for metric in metrics:
                pairs.append({'dataset': row['dataset'], 'seed': row['seed'], 'control': row['strategy'], 'lift': row['lift'],
                              'split': row.get('split', ''), 'stream': row.get('stream', ''), 'view': row.get('view', ''),
                              'group': row.get('group', ''), 'metric': metric, 'project_zero': base[metric],
                              'control_value': row[metric], 'project_minus_control': base[metric] - row[metric]})
    _write_csv(output / 'paired.csv', pairs)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in pairs:
        group = tuple(row[k] for k in ('dataset', 'control', 'lift', 'view', 'group', 'metric'))
        grouped[group][row['seed']].append(row['project_minus_control'])
    summary = []
    for key, by_seed in sorted(grouped.items()):
        means = [np.mean(values) for values in by_seed.values()]
        summary.append({**dict(zip(('dataset', 'control', 'lift', 'view', 'group', 'metric'), key)),
                        'seeds': len(means), 'observations': sum(len(v) for v in by_seed.values()),
                        'mean_project_minus_control': np.mean(means), 'min_seed_mean': min(means),
                        'max_seed_mean': max(means), 'positive_seed_means': int(np.count_nonzero(np.array(means) > 0))})
    _write_csv(output / 'paired_summary.csv', summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    p.add_argument('--seeds', nargs='+', type=int, default=(0, 1, 2))
    p.add_argument('--split-seeds', nargs='+', type=int, default=tuple(range(20, 30)),
                   help='fresh stratified split seeds for NPZ and, when selected, WikiCS')
    p.add_argument('--wiki-split-protocol', choices=('official', 'fresh-stratified'), default='official')
    p.add_argument('--wiki-splits', nargs='+', type=int, choices=range(20), default=tuple(range(20)))
    p.add_argument('--small-budget', type=Path, default=Path('runs/representation-budget-two-anchor-v2'))
    p.add_argument('--large-budget', type=Path, default=Path('runs/representation-budget-two-anchor-v2'))
    p.add_argument('--merge-objective', choices=('spatial', 'multiview'), default='multiview')
    p.add_argument('--column-objective', choices=('raw_sse', 'multiview_readout'),
                   default='multiview_readout')
    p.add_argument('--multiview-width', type=int, default=16)
    p.add_argument('--feedback-rounds', type=int, default=1)
    p.add_argument('--anchor-run', type=Path, default=Path('runs/representation-anchor-interpolation-v1'))
    p.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    p.add_argument('--output', type=Path, default=Path('runs/matched-pooling-v1'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--tolerance', type=float, default=.35, help='required cached fidelity gate')
    p.add_argument('--cpu-threads', type=int, default=3)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if (len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.split_seeds)) != len(args.split_seeds) or args.cpu_threads < 1
            or len(set(args.wiki_splits)) != len(args.wiki_splits)
            or not np.isfinite(args.tolerance) or args.tolerance < 0
            or args.multiview_width < 1 or args.feedback_rounds < 0
            or any(not 0 <= seed < 2**32 for seed in (*args.seeds, *args.split_seeds))):
        p.error('supply distinct datasets, unique 32-bit encoder and split seeds, and a positive thread limit')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('requested CUDA device is unavailable')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    config = json.loads(json.dumps(config))
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        manifest = _read(manifest_path)
        if config != manifest['arguments']:
            raise ValueError('resume requires the original arguments')
    else:
        manifest = {'arguments': config, 'created_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.executable,
                    'torch_version': str(torch.__version__), 'device': str(torch.cuda.get_device_name(args.device)) if args.device.startswith('cuda') else 'CPU',
                    'strategies': list(STRATEGIES),
                    'budget_selection_policy': {'merge_objective': args.merge_objective,
                                               'column_objective': args.column_objective,
                                               'feedback_rounds': args.feedback_rounds,
                                               'multiview_width': args.multiview_width,
                                               'readout_dim': READOUT_DIM},
                    'budget_selections': {}, 'fit_sketch_dim': FIT_DIM, 'fit_stream': 91873,
                    'audit_dim': AUDIT_DIM, 'audit_streams': AUDIT_STREAMS, 'readout_dim_parameter': READOUT_DIM,
                    'probe_epochs': PROBE_EPOCHS, 'completed_conditions': 0,
                    'metric_scopes': {'classification': 'raw_sign frozen readout, paired within lift and split',
                                      'fidelity': 'independent raw-input Gaussian sketches, separate from deployed SVD fidelity',
                                      'size': 'equal representative and attribute counts, observed serialized bytes',
                                      'timing': 'shared hardware; zero incremental map fit when loading a selected map'},
                    'protocol': 'Original cached node and column counts for each graph/seed; three zero-contrast alternatives and original zero-contrast pooling. Add the cached positive contrast only where selected, with fixed ownership and columns. All strategies use the same two-anchor algorithm and original-node masks. Two independent 32-dimensional Gaussian input sketches shared across all strategies test the actual symmetric diffusion on a common attribute space; unretained columns contribute zero. Report all-node and partition-specific errors. Classification fixes the local/2/4 mixture 0.1/0.4/0.5 and uses the original probe and validation calibration. Degrees for the Physics upper quartile are full-graph weighted degrees including ties at the 75th percentile. Counts are matched, byte budgets are observed. Times use shared hardware; storage counts float32/int32 graph buffers, compressed adjacency/maps and sparse features, NPY dense features, and saved lift maps.'}
    manifest.setdefault('budget_selections', {})
    manifest.update(status='running')
    _json(manifest_path, manifest)
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root,
                                             wikics_file=args.wikics_file, seeds=args.split_seeds,
                                             wiki_split_protocol=args.wiki_split_protocol)
                splits = tuple(s for s in graph.splits
                               if dataset != 'wikics' or s.index in args.wiki_splits)
                if dataset == 'wikics' and {s.index for s in splits} != set(args.wiki_splits):
                    raise ValueError('requested WikiCS split indexes are unavailable under this protocol')
                output = args.output / dataset
                output.mkdir(exist_ok=True)
                _save_splits(output, graph, splits)
                for seed in args.seeds:
                    target_folder = output / f'seed-{seed}'
                    target_folder.mkdir(exist_ok=True)
                    reference, selected, folder, meta = _load_budget(args, graph, seed)
                    budget_selection = {'selection_protocol': meta['selection_protocol'],
                                        'merge_objective': meta['merge_objective'],
                                        'column_objective': meta['column_objective'],
                                        'feedback_rounds': meta['feedback_rounds'],
                                        'multiview_width': meta['multiview_width'],
                                        'readout_dim': meta['readout_dim']}
                    manifest['budget_selections'][f'{dataset}/seed-{seed}'] = budget_selection
                    targets = _audit_targets(graph, seed)
                    conditions = list(STRATEGIES)
                    if selected['contrast_strength'] != 0.:
                        conditions.append('project_cached_contrast')
                    for strategy in conditions:
                        path = target_folder / f'{strategy}.json'
                        if path.is_file():
                            existing = _read(path)
                            if (existing.get('budget_selection') != budget_selection
                                    or existing.get('selected_budget') != selected
                                    or existing.get('budget_index') != meta['selected_index']
                                    or existing.get('strategy') != strategy
                                    or existing.get('dataset') != dataset or existing.get('seed') != seed):
                                raise ValueError(f'{dataset} seed {seed}: saved condition uses a different budget protocol')
                        else:
                            print(f'{dataset} seed {seed}: {strategy}', flush=True)
                            rec = _condition(args, graph, seed, strategy, reference, selected, folder,
                                             meta, targets, target_folder, splits)
                            _json(path, rec)
                        manifest['last_condition'] = [dataset, seed, strategy]
                        manifest['completed_conditions'] = sum(1 for _ in args.output.glob('*/seed-*/*.json'))
                        _json(manifest_path, manifest)
                    _tables(args.output)
        manifest.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat())
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error=repr(exc))
        raise
    finally:
        _json(manifest_path, manifest)


if __name__ == '__main__':
    main()
