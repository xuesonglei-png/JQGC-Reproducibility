"""Label-free attribute decoding and matched partition controls for a deployable diffusion quotient."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter, sleep

import numpy as np
from threadpoolctl import threadpool_limits

from graphcompress.attribute_decoder import AttributeDecoder, fit_attribute_decoders
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.diffusion_readout import READOUTS, diffusion_readouts_with_basis
from graphcompress.pooling_controls import matched_graph
from .measure_quotient_codec import _budget_metadata
from .representation_plan import DATASETS
from .run_matched_galerkin import _load_budget, _save_degree_galerkin_artifact, _write_csv, _write_json
from .run_rate_distortion import decoded_rrmse


STRATEGIES = ('project', 'random_connected', 'heavy_edge', 'random_columns')
MODES = ('zero', 'shared_direction', 'shared_plus_four')


def wait_for_files(files, minutes):
    """Wait for the producer's final, atomically published per-seed files."""
    deadline = monotonic() + 60 * minutes
    while True:
        missing = next((path for path in files if not path.is_file()), None)
        if missing is None:
            return
        left = deadline - monotonic()
        if left <= 0:
            raise FileNotFoundError(f'upstream experiment has not finished writing {missing}')
        sleep(min(10., left))


def _decoded_errors(full, full_basis, small, basis, columns, decoder):
    # Relocate the compact basis into the source vocabulary. For small inputs the
    # basis is exactly the identity. Only the omitted columns change between arms.
    if decoder is None:
        aligned, placed = basis, columns
    else:
        if not np.array_equal(decoder.columns, columns):
            raise ValueError('decoded feature order disagrees with the quotient')
        latent = np.eye(len(columns), dtype=np.float64) if basis is None else basis.astype(np.float64)
        aligned = decoder.decode(latent)
        placed = np.arange(decoder.source_width)
    return decoded_rrmse(full, full_basis, small, aligned, placed, owner=np.arange(len(next(iter(full.values())))))


def _run_seed(args, graph, seed, destination):
    budget = args.budget_root / graph.name / f'seed-{seed}' / 'budget-adaptive'
    _budget_metadata(budget, args.wait_for_budgets)
    _, features, partition, columns, _, meta, budget = _load_budget(args, graph, seed)
    full, full_basis = diffusion_readouts_with_basis(graph.adjacency, graph.features, dim=args.dim, seed=seed)
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    decoders = {}
    for strategy in args.strategies:
        if strategy == 'project':
            part, cols, compact = partition, columns, features
        else:
            control = matched_graph(graph.adjacency, graph.features, partition.centers, partition.owner,
                                    columns, strategy=strategy, seed=seed)
            part, cols, compact = control.partition, control.columns, control.features
        if len(part.centers) != len(partition.centers) or len(cols) != len(columns):
            raise ValueError('matched partition control changed the node or feature budget')
        folder = destination / strategy
        folder.mkdir(exist_ok=True)
        started = perf_counter()
        quotient = DegreeQuotient.from_graph(graph.adjacency, compact, part.owner, part.centers,
                    cols, graph.features.shape[1], source_features=graph.features)
        _, fitted_basis = quotient.readouts(dim=args.dim, seed=seed)
        pack = _save_degree_galerkin_artifact(folder, quotient, fitted_basis, readout_dim=args.dim, seed=seed)
        del quotient
        source_seconds = perf_counter() - started
        start = perf_counter()
        restored = DegreeQuotient.load(folder / 'degree_quotient.npz')
        basis = np.load(folder / 'readout_basis.npy', allow_pickle=False) if fitted_basis is not None else None
        views, basis = restored.readouts(dim=args.dim, seed=seed, basis=basis)
        cold_seconds = perf_counter() - start
        cache_key = tuple(map(int, cols))
        if cache_key not in decoders:
            start = perf_counter()
            shared, local = fit_attribute_decoders(graph.features, cols)
            decoders[cache_key] = (shared, local, perf_counter() - start)
        shared, local, fit_seconds = decoders[cache_key]
        for mode, model in zip(MODES, (None, shared, local)):
            decoder_bytes = 0
            if model is not None and len(model.omitted):
                artifact = folder / (mode + '.npz')
                decoder_bytes = model.save(artifact)
                loaded = AttributeDecoder.load(artifact)
            else:
                loaded = None
            start = perf_counter()
            errors = _decoded_errors(full, full_basis, views, basis, cols, loaded)
            records.append({'dataset': graph.name, 'seed': seed, 'strategy': strategy, 'decoder': mode,
                            'selected_index': meta['selected_index'], 'nodes': len(part.owner),
                            'representatives': len(part.centers), 'source_columns': graph.features.shape[1],
                            'retained_columns': len(cols), 'graph_input_bytes': pack['graph_input_file_bytes'],
                            'fitted_readout_bytes': pack['file_bytes'], 'decoder_bytes': decoder_bytes,
                            'fitted_package_bytes': pack['file_bytes'] + decoder_bytes,
                            'compile_and_save_seconds': source_seconds, 'cold_readout_seconds': cold_seconds,
                            'decoder_fit_both_modes_seconds': fit_seconds, 'evaluate_error_seconds': perf_counter() - start,
                            **errors})
        del views, restored, basis
        print(f'{graph.name} / {seed} / {strategy}', flush=True)
    _write_json(destination / 'conditions.json', {'budget': str(budget), 'records': records})
    return records


def _summarize(output, records):
    _write_csv(output / 'conditions.csv', records)
    summary = []
    for group in dict.fromkeys((r['dataset'], r['strategy'], r['decoder']) for r in records):
        dataset, strategy, decoder = group
        items = [r for r in records if (r['dataset'], r['strategy'], r['decoder']) == group]
        row = {'dataset': dataset, 'strategy': strategy, 'decoder': decoder, 'seeds': len(items)}
        for metric in (*READOUTS, 'graph_input_bytes', 'decoder_bytes', 'fitted_package_bytes'):
            values = [item[metric] for item in items]
            row.update({metric: float(np.mean(values)), 'min_' + metric: min(values), 'max_' + metric: max(values)})
        summary.append(row)
    _write_csv(output / 'summary.csv', summary)
    comparisons = []
    index = {(r['dataset'], r['seed'], r['strategy'], r['decoder']): r for r in records}
    for r in records:
        dataset, seed, strategy, decoder = (r[k] for k in ('dataset', 'seed', 'strategy', 'decoder'))
        alternatives = [(strategy, 'zero')] if decoder != 'zero' else []
        if decoder == 'shared_plus_four':
            alternatives.append((strategy, 'shared_direction'))
        if strategy == 'project':
            alternatives.extend((other, decoder) for other in STRATEGIES[1:] if (dataset, seed, other, decoder) in index)
        for ref_strategy, ref_decoder in alternatives:
            reference = index[(dataset, seed, ref_strategy, ref_decoder)]
            comparisons.append({'dataset': dataset, 'seed': seed, 'strategy': strategy, 'decoder': decoder,
                                'reference_strategy': ref_strategy, 'reference_decoder': ref_decoder,
                                **{metric + '_difference': r[metric] - reference[metric] for metric in
                                   (*READOUTS, 'decoder_bytes', 'fitted_package_bytes')}})
    _write_csv(output / 'paired.csv', comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--evaluation-role', choices=('development', 'confirmation'), required=True)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--strategies', nargs='+', choices=STRATEGIES, default=STRATEGIES)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    p.add_argument('--wait-for-budgets', type=float, default=0., metavar='MINUTES')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if (min(args.seeds) < 0 or args.wait_for_budgets < 0 or not np.isfinite(args.wait_for_budgets) or args.cpu_threads < 1 or args.dim < 1 or any(
            len(set(v)) != len(v) for v in (args.seeds, args.datasets, args.strategies))):
        p.error('expected unique graph conditions and positive dimensions')
    args.merge_objective, args.column_objective, args.feedback_rounds = 'multiview', 'multiview_readout', 1
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ('resume', 'wait_for_budgets')}
    settings = json.loads(json.dumps(settings))
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = args.output / 'manifest.json'
    if args.resume and (not manifest_path.is_file() or json.loads(manifest_path.read_text(encoding='utf-8'))['arguments'] != settings):
        p.error('resume requires the existing matching protocol')
    manifest = {'status': 'running', 'arguments': settings, 'python': sys.executable,
                'protocol': 'zero-hop-direction-plus-four-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'completed_dataset_seeds': 0, 'modes': MODES, 'ridge': .001, 'neighbors': 4,
                'reference': 'original full-graph fixed diffusion representation back-projected to the source vocabulary',
                'fit': 'only zero-hop unlabeled attributes, no downstream views, propagation targets or masks',
                'storage': 'a frozen readout package plus the standalone decoder file (includes its column index); classifier excluded'}
    _write_json(manifest_path, manifest)
    records = []
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root,
                                             wikics_file=args.wikics_file, seeds=(0,))
                for seed in args.seeds:
                    dest = args.output / dataset / f'seed-{seed}'
                    completed = dest / 'conditions.json'
                    group = (json.loads(completed.read_text(encoding='utf-8'))['records']
                             if args.resume and completed.is_file() else _run_seed(args, graph, seed, dest))
                    if len(group) != len(MODES) * len(args.strategies):
                        raise ValueError(f'incomplete conditions for {dataset} seed {seed}')
                    records.extend(group)
                    _summarize(args.output, records)
                    manifest['completed_dataset_seeds'] += 1
                    _write_json(manifest_path, manifest)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error=str(exc))
        raise
    finally:
        _write_json(manifest_path, manifest)


if __name__ == '__main__':
    main()
