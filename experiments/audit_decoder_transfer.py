"""Descriptive transfer audit for the frozen attribute model on held-out rows and graph filters."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from graphcompress.attribute_decoder import AttributeDecoder, fit_attribute_decoders
from graphcompress.quotient_inference import load_package
from .representation_plan import DATASETS
from .run_attribute_recovery import _decoded_errors, wait_for_files
from .run_matched_galerkin import _write_csv, _write_json


def filters(operator, x):
    one = operator @ x
    two = operator @ one
    three = operator @ two
    return {'one_hop': one, 'three_hop': three, 'highpass': x - one,
            'centered_mix': .1 * x + .4 * two + .5 * (operator @ three)}


def holdout_views(model, basis, seed, held, direction):
    views, _ = model.readouts(dim=128, seed=seed, basis=basis, readout_function=filters)
    mix = views['centered_mix']
    # Subtract the graph's dominant stationary row component before restricting to the held-out rows.
    component = direction @ mix
    result = {name: matrix[held] for name, matrix in views.items()}
    result['centered_mix'] -= np.outer(direction[held], component).astype(np.float32)
    return result


def omitted_error(source, held, columns, omitted, decoder):
    target_energy, residual_energy = 0., 0.
    for offset in range(0, len(held), 192):
        rows = source[held[offset:offset+192]]
        truth, retained = rows[:, omitted], rows[:, columns]
        if sparse.issparse(truth):
            truth, retained = truth.toarray(), retained.toarray()
        target_energy += np.einsum('ij,ij->', truth, truth, dtype=np.float64)
        delta = truth if decoder is None else truth - decoder.predict_omitted(retained)
        residual_energy += np.einsum('ij,ij->', delta, delta, dtype=np.float64)
    return np.sqrt(residual_energy / target_energy) if target_energy else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('runs/paper-fivegraph-v11'))
    p.add_argument('--output', type=Path, default=Path('runs/paper-fivegraph-v11/decoder-transfer-audit'))
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--wait-for-inputs', type=float, default=0., metavar='MINUTES')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.cpu_threads < 1 or not np.isfinite(args.wait_for_inputs) or args.wait_for_inputs < 0:
        p.error('CPU thread count must be positive')
    import json
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest = {'status':'running', 'protocol':'heldout-regression-and-filters-v1', 'role':'additional descriptive',
                'source':str(args.run), 'completed_seeds':0, 'cpu_threads':args.cpu_threads,
                'fit_rows':'80 percent simple random, fixed generator SeedSequence([70391, seed])',
                'score_rows':'other rows, per graph and seed; the graph budget and fitted SVD remain transductive'}
    record = args.output / 'manifest.json'
    if args.resume:
        previous = json.loads(record.read_text(encoding='utf-8'))
        if any(previous[k] != manifest[k] for k in ('source','protocol','cpu_threads')):
            p.error('incompatible existing run')
    _write_json(record, manifest)
    rows = []
    try:
        with threadpool_limits(args.cpu_threads):
            for dataset in DATASETS:
                for seed in (3,4,5):
                    location = Path(dataset, f'seed-{seed}')
                    folder = args.output / location
                    folder.mkdir(parents=True, exist_ok=True)
                    finished = folder / 'metrics.json'
                    if args.resume and finished.is_file():
                        group = json.loads(finished.read_text(encoding='utf-8'))
                    else:
                        baseline = args.run/'matched-codec-confirmation'/location/'full_graph_reference'
                        artifacts = args.run/'attribute-confirmation'/location/'project'
                        wait_for_files([baseline / 'model.json', artifacts.parent / 'conditions.json'], args.wait_for_inputs)
                        original, fb, _, _ = load_package(baseline)
                        quotient, basis, _, _ = load_package(artifacts)
                        n = len(quotient.owner)
                        rng = np.random.default_rng(np.random.SeedSequence([70391,seed]))
                        held = np.sort(rng.choice(n, size=max(1,n//5), replace=False))
                        train = np.setdiff1d(np.arange(n), held)
                        np.save(folder/'holdout_rows.npy', held.astype(np.int32), allow_pickle=False)
                        direction = np.sqrt(original.degrees.astype(np.float64))
                        direction /= np.linalg.norm(direction)
                        full = holdout_views(original, fb, seed, held, direction)
                        views = holdout_views(quotient, basis, seed, held, direction)
                        shared, local = fit_attribute_decoders(original.features[train], quotient.columns)
                        omitted = local.omitted
                        group = []
                        for key, model, fit_rows in (('zero',None,0),('shared_80pct',shared,len(train)),
                                                     ('local_80pct',local,len(train)),('local_all',None,n)):
                            if key == 'local_all' and len(omitted):
                                model = AttributeDecoder.load(artifacts/'shared_plus_four.npz')
                            elif model is not None:
                                model.save(folder/(key+'.npz'))
                                model = AttributeDecoder.load(folder/(key+'.npz'))
                            group.append(dict(dataset=dataset, seed=seed, decoder=key, fit_rows=fit_rows,
                                held_rows=len(held), missing_columns=len(omitted),
                                zero_hop_omitted_rrmse=omitted_error(original.features, held, quotient.columns, omitted, model),
                                **_decoded_errors(full, fb, views, basis, quotient.columns, model)))
                        _write_json(finished, group)
                    rows.extend(group)
                    manifest['completed_seeds'] += 1
                    _write_csv(args.output/'conditions.csv', rows)
                    _write_json(record, manifest)
                    print(f'{dataset} seed {seed} complete', flush=True)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status='interrupted', error=str(error))
        raise
    finally:
        _write_json(record, manifest)


if __name__ == '__main__':
    main()
