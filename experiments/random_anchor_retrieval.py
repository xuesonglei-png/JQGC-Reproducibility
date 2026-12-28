"""Matched-storage control for the choice of the second representative."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from graphcompress.anchor_interpolation import AnchorLift
from graphcompress.representation_budget import validate_budget_metadata
from graphcompress.benchmark_data import load_benchmark_graph
from graphcompress.diffusion_readout import diffusion_readouts
from .representation_eval import retrieve_nodes
from .run_anchor_interpolation import SMALL, _check_splits
from .run_frozen_revision import load_representation_input
from .run_representation_study import _json
from .study_reporting import StudyReport


def _neighbor_overlap(reference, candidate, query_rows, block_size=128):
    """Expected top-k overlap with independent uniform tie-breaking at each cutoff."""
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    reference = reference / np.maximum(np.linalg.norm(reference, axis=1, keepdims=True), 1e-12)
    candidate = candidate / np.maximum(np.linalg.norm(candidate, axis=1, keepdims=True), 1e-12)
    query_rows = np.asarray(query_rows, dtype=np.int64)
    overlap = {k: 0. for k in (5, 10) if k < len(reference)}
    for first in range(0, len(query_rows), block_size):
        query_block = query_rows[first:first + block_size]
        reference_scores = reference[query_block] @ reference.T
        candidate_scores = candidate[query_block] @ candidate.T
        for offset, query in enumerate(query_block):
            reference_row = reference_scores[offset]
            candidate_row = candidate_scores[offset]
            reference_row[query] = -np.inf
            candidate_row[query] = -np.inf
            for k in overlap:
                reference_cutoff = np.partition(reference_row, len(reference) - k)[len(reference) - k]
                candidate_cutoff = np.partition(candidate_row, len(candidate) - k)[len(candidate) - k]
                reference_above = np.flatnonzero(reference_row > reference_cutoff)
                candidate_above = np.flatnonzero(candidate_row > candidate_cutoff)
                reference_tied = np.flatnonzero(reference_row == reference_cutoff)
                candidate_tied = np.flatnonzero(candidate_row == candidate_cutoff)
                reference_slots = k - len(reference_above)
                candidate_slots = k - len(candidate_above)
                expected_intersection = len(np.intersect1d(reference_above, candidate_above))
                expected_intersection += (len(np.intersect1d(reference_above, candidate_tied))
                                          * candidate_slots / len(candidate_tied))
                expected_intersection += (len(np.intersect1d(reference_tied, candidate_above))
                                          * reference_slots / len(reference_tied))
                expected_intersection += (len(np.intersect1d(reference_tied, candidate_tied))
                                          * reference_slots * candidate_slots
                                          / (len(reference_tied) * len(candidate_tied)))
                overlap[k] += expected_intersection / k
    return {f'full_diffusion_neighbor_overlap_at_{k}': value / len(query_rows)
            for k, value in overlap.items()}


def _random_anchors(lift, adjacency, seed, repeat=0):
    """Uniform local endpoint per changed row, retaining learned interpolation mass."""
    generator = np.random.default_rng(np.random.SeedSequence([seed, 89113, repeat]))
    secondary = np.empty_like(lift.secondary)
    for i, row in enumerate(lift.rows):
        primary = lift.owner[row]
        adjacent = adjacency.indices[adjacency.indptr[primary]:adjacency.indptr[primary + 1]]
        possible = np.unique(adjacent[adjacent != primary])
        if not len(possible):
            raise ValueError('a changed row has no adjacent quotient representative')
        secondary[i] = generator.choice(possible)
    # The fitting objective has not been measured for this control. This object
    # lives only in memory; the serialization below contains no fit diagnostic.
    return replace(lift, secondary=secondary, fit_error=np.nan)


def _aggregate_repeat_metrics(records):
    if not records:
        return {}
    result = dict(records[0])
    for key, value in records[0].items():
        if isinstance(value, (int, float, np.integer, np.floating)) and value is not None:
            values = np.asarray([record[key] for record in records], dtype=np.float64)
            result[key] = float(values.mean())
            result[f'{key}_repeat_sd'] = float(values.std(ddof=1)) if len(values) > 1 else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/representation-anchor-interpolation-fresh-splits-v1'))
    parser.add_argument('--output', type=Path, default=Path('runs/representation-anchor-random-control-v2'))
    parser.add_argument('--random-repeats', type=int, default=20,
                        help='independent endpoint assignments per encoder seed')
    parser.add_argument('--overlap-query-limit', type=int, default=512,
                        help='fixed number of changed-node queries for repeated neighbor-overlap estimates')
    args = parser.parse_args()
    if args.random_repeats < 1 or args.overlap_query_limit < 1:
        parser.error('repeat count and overlap query limit must be positive')
    source_manifest = json.loads((args.source / 'manifest.json').read_text(encoding='utf-8'))
    if source_manifest['status'] != 'complete':
        parser.error('the paired source run must be complete')
    config = source_manifest['arguments']
    if not config.get('recompute_controls', False):
        parser.error('the source checkpoint must contain freshly recomputed project, hard-lift, and full-graph controls')
    args.output.mkdir(parents=True, exist_ok=False)
    report = StudyReport(args.output / 'tables')
    manifest = {'status': 'running', 'paired_source': str(args.source), 'random_repeats': args.random_repeats,
                'overlap_query_limit': args.overlap_query_limit, 'protocol':
                'All original row IDs, primary representatives, corrected rows and fp16 coefficients are held fixed. '
                'For each replicate, replace each fitted endpoint with an independent uniform draw from adjacent '
                'quotient representatives, including the fitted endpoint if sampled. Every assignment has the same '
                'raw map-array bytes as the fitted map. Global retrieval is reported for the first random assignment. '
                'Repeated same-class retrieval and full-diffusion neighbor overlap use a fixed, graph-only random sample '
                'of changed-node queries and search all graph nodes. '
                'Repeated full-diffusion neighbor overlap uses the same query sample '
                'and averages exact neighbors over uniform cutoff ties. Replicates are averaged within each encoder seed '
                'so assignments are not counted as independent encoder runs.', 'completed': []}
    _json(args.output / 'manifest.json', manifest)
    try:
        with threadpool_limits(limits=config['cpu_threads']):
            for dataset in config['datasets']:
                graph = load_benchmark_graph(dataset, gnnbench_root=config['gnnbench_root'],
                    wikics_file=config['wikics_file'], seeds=config.get('split_seeds', range(10)))
                _check_splits(args.source, graph)
                (args.output / dataset).mkdir()
                root = Path(config['budget_root_small'] if dataset in SMALL else config['budget_root_large'])
                for seed in config['encoder_seeds']:
                    run = args.source / dataset / f'seed-{seed}'
                    saved = json.loads((run / 'paired.json').read_text(encoding='utf-8'))
                    folder = root / dataset / f'seed-{seed}' / 'budget-adaptive'
                    budget_metadata = json.loads((folder / 'candidates.json').read_text(encoding='utf-8'))
                    validate_budget_metadata(budget_metadata, expected_readout_dim=config["dim"])
                    if (saved.get('dataset') != dataset or saved.get('seed') != seed
                            or Path(saved.get('budget_source', '')).resolve() != folder.resolve()):
                        raise ValueError(f'{dataset} seed {seed}: paired result does not match its budget checkpoint')
                    adjacency, features, owner, budget = load_representation_input(folder, graph, expected_readout_dim=config["dim"])
                    required_budget_fields = ('payload_bytes', 'node_count', 'column_count',
                        'full_attribute_two_anchor_readout_rrmse', 'actual_total_input_file_bytes')
                    if any(key not in budget for key in required_budget_fields):
                        raise ValueError(f'{dataset} seed {seed}: source budget lacks full-attribute metadata')
                    if budget != saved.get('budget'):
                        raise ValueError(f'{dataset} seed {seed}: saved and loaded graph budgets differ')
                    if (adjacency.shape[0] != budget['node_count']
                            or features.shape[0] != budget['node_count']
                            or features.shape[1] != budget['column_count']):
                        raise ValueError(f'{dataset} seed {seed}: saved graph dimensions disagree with the selected budget')
                    lift = AnchorLift.load(run / 'lift.npz', owner)
                    compact = diffusion_readouts(adjacency, features, dim=config['dim'], seed=seed)['raw_sign']
                    project = lift.apply(compact)
                    hard_lift = compact[owner]
                    full_diffusion = diffusion_readouts(graph.adjacency, graph.features,
                                                        dim=config['dim'], seed=seed)['raw_sign']
                    query_rows = lift.rows.astype(np.int64, copy=False)
                    methods = {key: saved['downstream'][key]['raw_sign']['retrieval']
                               for key in ('hard-lift', 'project', 'full-diffusion')}
                    query_methods = {}
                    overlap_rows = np.empty(0, dtype=np.int64)
                    random_assignment_diagnostics = None
                    random_control_status = 'evaluated'
                    if len(query_rows):
                        rng = np.random.default_rng(np.random.SeedSequence([seed, 220241]))
                        overlap_rows = query_rows if len(query_rows) <= args.overlap_query_limit else np.sort(
                            rng.choice(query_rows, args.overlap_query_limit, replace=False))
                        base_query_metrics = {}
                        for name, embedding in {'project': project, 'hard-lift': hard_lift,
                                                'full-diffusion': full_diffusion}.items():
                            retrieval = retrieve_nodes(embedding, graph.labels, block_size=256, query_rows=overlap_rows)
                            overlap = _neighbor_overlap(full_diffusion, embedding, overlap_rows)
                            base_query_metrics[name] = {'same_class_retrieval': retrieval,
                                                        'full_diffusion_neighbor_overlap': overlap}
                        repeat_query_metrics = []
                        repeat_overlaps = []
                        random_global_metrics = None
                        agrees = []
                        for repeat in range(args.random_repeats):
                            control = _random_anchors(lift, adjacency, seed, repeat)
                            if lift.nbytes != control.nbytes:
                                raise ValueError('control and selected maps use different raw storage')
                            random_secondary = control.apply(compact)
                            if repeat == 0:
                                random_global_metrics = retrieve_nodes(random_secondary, graph.labels, block_size=256)
                            repeat_query_metrics.append(retrieve_nodes(
                                random_secondary, graph.labels, block_size=256, query_rows=overlap_rows))
                            repeat_overlaps.append(_neighbor_overlap(full_diffusion, random_secondary, overlap_rows))
                            agrees.append(int((lift.secondary == control.secondary).sum()))
                        aggregate_query = _aggregate_repeat_metrics(repeat_query_metrics)
                        aggregate_overlap = _aggregate_repeat_metrics(repeat_overlaps)
                        query_methods = dict(base_query_metrics)
                        query_methods['random-secondary'] = {
                            'same_class_retrieval': aggregate_query,
                            'full_diffusion_neighbor_overlap': aggregate_overlap}
                        methods['random-secondary'] = random_global_metrics
                        random_assignment_diagnostics = {
                            'fitted_agrees_with_random_rows_mean': float(np.mean(agrees)),
                            'fitted_agrees_with_random_rows_sd': float(np.std(agrees, ddof=1)) if len(agrees) > 1 else None,
                            'same_class_retrieval_by_repeat': repeat_query_metrics,
                            'full_diffusion_neighbor_overlap_by_repeat': repeat_overlaps}
                    else:
                        random_control_status = 'not_applicable_identity_budget'
                    for name, result in methods.items():
                        for metric in ('sim_at_5', 'sim_at_10', 'ambiguous_cutoff_fraction_at_5',
                                       'ambiguous_cutoff_fraction_at_10'):
                            report.record('retrieval', dataset, name, 'raw_sign', seed, None,
                                          metric, result[metric])
                    for name, result in query_methods.items():
                        retrieval = result['same_class_retrieval']
                        for metric in ('sim_at_5', 'sim_at_10', 'ambiguous_cutoff_fraction_at_5',
                                       'ambiguous_cutoff_fraction_at_10'):
                            report.record('retrieval', dataset, name, 'changed_nodes', seed, None,
                                          metric, retrieval[metric])
                        for metric, value in result['full_diffusion_neighbor_overlap'].items():
                            if metric.endswith('_repeat_sd'):
                                continue
                            report.record('retrieval', dataset, name, 'changed_nodes', seed, None, metric, value)
                    _json(args.output / dataset / f'seed-{seed}.json', {
                        'dataset': dataset, 'seed': seed, 'map_raw_bytes': lift.nbytes,
                        'random_repeats': args.random_repeats, 'random_control_status': random_control_status,
                        'changed_rows': len(query_rows), 'overlap_query_rows': overlap_rows.tolist(),
                        'metrics': methods, 'changed_node_query_rows': query_rows.tolist(),
                        'changed_node_query_metrics': query_methods,
                        'random_assignment_diagnostics': random_assignment_diagnostics})
                    manifest['completed'].append([dataset, seed])
                    report.save()
                    _json(args.output / 'manifest.json', manifest)
                    status = (f'{args.random_repeats} endpoint assignments complete' if random_control_status == 'evaluated'
                              else 'endpoint control skipped for identity budget')
                    print(f'{dataset} seed {seed}: {status}', flush=True)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error=str(exc))
        raise
    finally:
        _json(args.output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
