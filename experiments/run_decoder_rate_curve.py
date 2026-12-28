"""Fixed-budget Galerkin and attribute decoder sensitivity on the unaltered development grid."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from graphcompress.attribute_decoder import AttributeDecoder, fit_attribute_decoders
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.diffusion_readout import diffusion_readouts_with_basis
from graphcompress.structure import Partition
from .representation_plan import DATASETS
from .run_attribute_recovery import _decoded_errors
from .run_matched_galerkin import _save_degree_galerkin_artifact, _write_csv, _write_json
from .run_rate_distortion import RATES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cuts', type=Path, default=Path('runs/paper-fivegraph-v7/rate-distortion-fresh'))
    p.add_argument('--output', type=Path, default=Path('runs/paper-fivegraph-v10/decoder-rate-sensitivity'))
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    p.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    args = p.parse_args()
    import json
    source = json.loads((args.cuts / 'manifest.json').read_text(encoding='utf-8'))
    if (source['status'] != 'complete' or source['arguments']['dim'] != 128 or
            not np.array_equal(source['rates'], RATES) or args.cpu_threads < 1):
        p.error('expected the completed fixed 128-dimensional, three-cut development grid')
    args.output.mkdir(parents=True)
    rows = []
    manifest = {'status': 'running', 'role': 'development', 'maps_source': str(args.cuts),
                'datasets': DATASETS, 'seeds': [0,1,2], 'rates': RATES, 'dim': 128,
                'decoder': 'shared_plus_four, ridge 0.001', 'completed_graph_seeds': 0}
    _write_json(args.output / 'manifest.json', manifest)
    try:
        with threadpool_limits(args.cpu_threads):
            for dataset in DATASETS:
                graph = load_benchmark_graph(dataset, seeds=(0,), gnnbench_root=args.gnnbench_root,
                                             wikics_file=args.wikics_file)
                for seed in manifest['seeds']:
                    full, fb = diffusion_readouts_with_basis(graph.adjacency, graph.features, dim=128, seed=seed)
                    for node_fraction, column_fraction in RATES:
                        cut = f'n{round(100 * node_fraction)}c{round(100 * column_fraction)}'
                        location = Path(dataset, f'seed-{seed}', cut)
                        with np.load(args.cuts / location / 'maps.npz', allow_pickle=False) as data:
                            part = Partition(data['centers'], data['owner'])
                            cols = data['columns']
                        folder = args.output / location
                        folder.mkdir(parents=True)
                        compact = graph.features[part.centers][:, cols]
                        quotient = DegreeQuotient.from_graph(graph.adjacency, compact, part.owner, part.centers,
                                                cols, graph.features.shape[1], source_features=graph.features)
                        _, basis = quotient.readouts(dim=128, seed=seed)
                        package = _save_degree_galerkin_artifact(folder, quotient, basis, readout_dim=128, seed=seed)
                        quotient = DegreeQuotient.load(folder / 'degree_quotient.npz')
                        if basis is not None:
                            basis = np.load(folder / 'readout_basis.npy', allow_pickle=False)
                        views, basis = quotient.readouts(dim=128, seed=seed, basis=basis)
                        _, decoder = fit_attribute_decoders(graph.features, cols)
                        size = decoder.save(folder / 'shared_plus_four.npz')
                        decoder = AttributeDecoder.load(folder / 'shared_plus_four.npz')
                        for mode, model in (('zero', None), ('shared_plus_four', decoder)):
                            rows.append(dict(dataset=dataset, seed=seed, cut=cut, decoder=mode,
                                node_fraction=node_fraction, column_fraction=column_fraction,
                                representatives=len(part.centers), retained_columns=len(cols),
                                graph_input_bytes=package['graph_input_file_bytes'],
                                fitted_package_bytes=package['file_bytes'] + (size if model else 0),
                                **_decoded_errors(full, fb, views, basis, cols, model)))
                        del quotient, views
                    manifest['completed_graph_seeds'] += 1
                    _write_csv(args.output / 'conditions.csv', rows)
                    _write_json(args.output / 'manifest.json', manifest)
                    print(f'{dataset} seed {seed} complete', flush=True)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error=str(exc))
        raise
    finally:
        _write_json(args.output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
