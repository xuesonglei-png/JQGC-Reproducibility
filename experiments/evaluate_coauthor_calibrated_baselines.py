"""Evaluate saved Amazon and Coauthor reference models on the same test masks.

Unsupervised references are scored on the original frozen embedding with the
project's probe and prior calibration. A separate variant adds the project's
three diffusion views. Supervised GCN retains its trained classification head.
The downstream evaluations always use the original frozen embeddings.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from graphcompress.benchmark_data import load_benchmark_graph
from graphcompress.diffusion_readout import diffusion_readouts
from .compare_classification_revision import _paired_test_sizes
from .frozen_calibration import calibrate_logits
from .frozen_readout import select_readout
from .representation_baselines import fit_baseline
from .representation_eval import cluster_nodes, retrieve_nodes, score_nodes
from .run_representation_study import _json, _save_splits
from .study_reporting import StudyReport


UNSUPERVISED = ("hpool-local", "dgi", "grace-block", "svd", "spectral", "features")


def _load_embedding(folder):
    if (folder / 'embedding.npy').is_file():
        return np.load(folder / 'embedding.npy', allow_pickle=False, mmap_mode='r')
    return sparse.load_npz(folder / 'embedding.npz').tocsr()


def _record_classification(report, graph, seed, split, method, variant, logits):
    rows = np.flatnonzero(split.test_mask)
    values = score_nodes(logits, rows, graph.labels[rows])
    for name in ('accuracy', 'macro_f1', 'map'):
        report.record('classification', graph.name, method, variant, seed, split.index,
                      'test_' + name, values[name])
    return values


def _gcn(args, graph, seed, report):
    details = []
    for split in graph.splits:
        train = np.flatnonzero(split.train_mask)
        val = np.flatnonzero(split.validation_mask)
        start = perf_counter()
        classes = int(graph.labels[train].max()) + 1
        model = fit_baseline('gcn', graph.adjacency, graph.features, dim=args.dim,
                             epochs=args.epochs, seed=seed, device=args.device, lr=args.lr,
                             supervised=(train, graph.labels[train], classes))
        logits, info = calibrate_logits(model.embedding, train, graph.labels[train], val, graph.labels[val])
        scores = _record_classification(report, graph, seed, split, 'gcn', 'default', logits)
        details.append({'split': split.index, 'calibration': info, 'test': scores,
                        'total_seconds': perf_counter() - start,
                        'preparation_seconds': model.preparation_seconds,
                        'train_seconds': sum(model.epoch_seconds), 'peak_cuda_bytes': model.peak_cuda_bytes})
    return details


def _unsupervised(args, graph, seed, method, embedding, report, reference_cache):
    if embedding.shape[0] != len(graph.node_ids):
        raise ValueError(f'{graph.name}/{seed}/{method} has misaligned embeddings')
    owner = np.arange(len(graph.node_ids))
    details = {'embedding_shape': list(embedding.shape), 'splits': []}
    if 'classification' in args.studies:
        variants = {'default': {'native': embedding}}
        if args.extra_diffusion:
            start = perf_counter()
            variants['extra-diffusion'] = diffusion_readouts(graph.adjacency, embedding, dim=args.dim, seed=seed)
            details['extra_diffusion_seconds'] = perf_counter() - start
        for split in graph.splits:
            row = {'split': split.index}
            for variant, views in variants.items():
                start = perf_counter()
                name, logits, diagnostics = select_readout(views, owner, split, graph.labels, seed,
                                                            args.device, args.probe_epochs, True)
                scores = _record_classification(report, graph, seed, split, method, variant, logits)
                row[variant] = {'selected': name, 'views': diagnostics, 'test': scores,
                                'probe_calibration_score_seconds': perf_counter() - start}
            details['splits'].append(row)
    if 'clustering' in args.studies:
        start = perf_counter()
        clusters = cluster_nodes(embedding, graph.labels, seed=seed, repeats=10)
        details['clustering_seconds'] = perf_counter() - start
        details['clustering'] = clusters
        for metric in ('nmi', 'homogeneity'):
            report.record('clustering', graph.name, method, 'default', seed, None, metric, clusters[metric])
    if 'retrieval' in args.studies:
        # Raw features have neither randomized encoding nor a randomized retrieval metric.
        # Only this condition is reused across seeds, never an estimated or projected representation.
        if method == 'features' and 'features' in reference_cache:
            neighbors = reference_cache['features']
            details['retrieval_reuse'] = 'identical original attributes on this graph'
        else:
            start = perf_counter()
            neighbors = retrieve_nodes(embedding, graph.labels, block_size=256)
            details['retrieval_seconds'] = perf_counter() - start
            if method == 'features':
                reference_cache[method] = neighbors
        details['retrieval'] = neighbors
        for metric in ('sim_at_5', 'sim_at_10', 'ambiguous_cutoff_fraction_at_5', 'ambiguous_cutoff_fraction_at_10'):
            report.record('retrieval', graph.name, method, 'default', seed, None, metric, neighbors[metric])
    return details


def _project_records(report, project_root, graph, seeds):
    split_ids = {s.index for s in graph.splits}
    for seed in seeds:
        for budget, method in (('adaptive', 'project'), ('identity', 'full-diffusion')):
            path = project_root / graph.name / f'seed-{seed}' / budget / 'readouts.json'
            runs = json.loads(path.read_text(encoding='utf-8'))['splits']
            if {r['split'] for r in runs} != split_ids or len(runs) != len(split_ids):
                raise ValueError(f'Incomplete source split schedule in {path}')
            for r in runs:
                scores = r['views'][r['selected_readout']]['test_metrics']
                for name in ('accuracy', 'macro_f1', 'map'):
                    report.record('classification', graph.name, method, 'default', seed, r['split'],
                                  'test_' + name, scores[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=Path('runs/coauthor-reference-classification-v2'))
    parser.add_argument('--project-root', type=Path, default=Path('runs/representation-frozen-large-revision-v1'))
    parser.add_argument('--studies', nargs='+', choices=('classification', 'clustering', 'retrieval'),
                        default=('classification', 'clustering', 'retrieval'))
    parser.add_argument('--extra-diffusion', action='store_true',
                        help='Additionally diffuse each baseline embedding using the three project readouts.')
    parser.add_argument('--cpu-threads', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.output.exists():
        parser.error('provide a positive thread count and a new output directory')
    if args.extra_diffusion and 'classification' not in args.studies:
        parser.error('--extra-diffusion requires classification')
    reference = json.loads((args.run_root / 'manifest.json').read_text(encoding='utf-8'))
    source = reference['arguments']
    if reference['status'] != 'complete' or not source['save_embeddings']:
        parser.error('the source must be a completed baseline run with saved embeddings')
    if not set(source['datasets']).issubset({'photo', 'computers', 'coauthor-cs', 'coauthor-physics'}):
        parser.error('this paired prior-calibration protocol requires stratified Amazon or Coauthor splits')
    setting_ids = {setting['method']: setting['id'] for setting in reference['settings']}
    if not set((*UNSUPERVISED, 'gcn')).issubset(setting_ids):
        parser.error('the source is missing reference methods')
    if 'classification' in args.studies:
        project_manifest = json.loads((args.project_root / 'manifest.json').read_text(encoding='utf-8'))
        if project_manifest['status'] != 'complete':
            parser.error('project results must be complete')
        project = project_manifest['arguments']
        for field in ('encoder_seeds', 'split_seeds', 'dim', 'probe_epochs'):
            if source[field] != project[field]:
                parser.error(f'classification protocol mismatch: {field}')
    for key in ('lr', 'epochs', 'dim', 'probe_epochs', 'device'):
        setattr(args, key, source[key])
    args.output.mkdir(parents=True)
    start = perf_counter()
    manifest = {'status': 'running', 'start_utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv,
                'python': sys.executable, 'reference_run': str(args.run_root), 'project_run': str(args.project_root),
                'source_arguments': source, 'studies': args.studies, 'extra_diffusion': args.extra_diffusion,
                'cpu_threads': args.cpu_threads, 'test_sets_previously_exposed': True,
                'protocol': 'Native frozen embeddings with project linear probe and stratified validation calibration. '
                            'The optional extra-diffusion variant applies the project diffusion pipeline to full-graph '
                            'baseline embeddings. GCN retains its supervised head and uses the same calibration. '
                            'KMeans and exact all-node cosine retrieval use native embeddings only.', 'completed': []}
    _json(args.output / 'manifest.json', manifest)
    results = StudyReport(args.output / 'tables')
    torch.set_num_threads(args.cpu_threads)
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for ds in source['datasets']:
                graph = load_benchmark_graph(ds, gnnbench_root=Path(source['gnnbench_root']), seeds=source['split_seeds'])
                ds_folder = args.output / ds
                ds_folder.mkdir()
                _save_splits(ds_folder, graph, graph.splits)
                _paired_test_sizes(args.output, args.run_root, ds)
                if 'classification' in args.studies:
                    _paired_test_sizes(args.output, args.project_root, ds)
                    _project_records(results, args.project_root, graph, source['encoder_seeds'])
                cache = {}
                for seed in source['encoder_seeds']:
                    folder = ds_folder / f'seed-{seed}'
                    folder.mkdir()
                    if 'classification' in args.studies:
                        print(f'{ds} seed {seed} gcn calibrated', flush=True)
                        _json(folder / 'gcn.json', _gcn(args, graph, seed, results))
                    for method in UNSUPERVISED:
                        print(f'{ds} seed {seed} {method}', flush=True)
                        input_folder = args.run_root / ds / folder.name / f'{setting_ids[method]:03d}-{method}'
                        embedding = _load_embedding(input_folder)
                        details = _unsupervised(args, graph, seed, method, embedding, results, cache)
                        _json(folder / f'{method}.json', details)
                    manifest['completed'].append({'dataset': ds, 'seed': seed})
                    results.save()
                    _json(args.output / 'manifest.json', manifest)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        manifest['wall_seconds'] = perf_counter() - start
        _json(args.output / 'manifest.json', manifest)
        results.save()


if __name__ == '__main__':
    main()
