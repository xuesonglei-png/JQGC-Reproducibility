"""Score the released seed-3 raw_sign outputs against the matched full graphs, over every scalar."""

import argparse
import csv
from importlib import import_module, util
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits


DATASETS = ('photo', 'wikics', 'computers', 'coauthor-cs', 'coauthor-physics')
SEED = 3
VIEW = 'raw_sign'
TOLERANCE = 2e-5


def release_runtime(root):
    # Relative imports resolve inside the ZIP's code tree even if the repository package is loaded.
    name = root.name
    spec = util.spec_from_file_location(name, root / 'graphcompress/__init__.py')
    package = util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return import_module(f'{name}.quotient_inference')


def confirmation_scores(run):
    with (run / 'deployed-comparison/conditions.csv').open(encoding='utf-8', newline='') as source:
        rows = [row for row in csv.DictReader(source) if int(row['seed']) == SEED
                and row['method'] == 'degree_galerkin' and row['decoder'] == 'shared_plus_four']
    scores = {row['dataset']: float(row[VIEW]) for row in rows}
    if (len(rows) != len(DATASETS) or scores.keys() != set(DATASETS)
            or not all(math.isfinite(value) and value >= 0 for value in scores.values())):
        raise ValueError('expected one finite confirmation score per graph')
    return scores


def readout_blocks(runtime, folder, method, shape, block_rows):
    graph, basis, lift, meta = runtime.load_package(folder)
    if ((meta['method'], meta['readout'], meta['readout_seed']) != (method, VIEW, SEED)
            or (len(graph.owner), graph.source_feature_count) != shape):
        raise ValueError(f'incompatible fitted model or output shape in {folder}')
    decoder = None
    if method == 'degree_galerkin':
        spec = meta['attribute_decoder']
        if meta['format_version'] != 2 or spec != {'required': True, 'mode': 'shared_plus_four', 'file': 'shared_plus_four.npz'}:
            raise ValueError(f'expected a fitted four-column decoder in {folder}')
        decoder = runtime.AttributeDecoder.load(folder / spec['file'])
    elif not (np.array_equal(graph.owner, np.arange(shape[0])) and np.array_equal(graph.columns, np.arange(shape[1]))):
        raise ValueError(f'full graph must preserve every row and column in {folder}')
    embedding = runtime.package_readouts(graph, basis, lift, meta)[VIEW]
    return runtime.vocabulary_blocks(embedding, basis, graph, decoder, block_rows=block_rows)


def score_graph(root, run, runtime, package, expected, block_rows):
    dataset = package['dataset']
    folder = root / 'packages' / dataset
    shape = tuple(package['output_shape'])
    if (package['seed'] != SEED or package['package'] != f'packages/{dataset}' or package['node_id_file'] != 'node_ids.npy'
            or len(shape) != 2 or min(shape) < 1):
        raise ValueError(f'{dataset}: expected a nonempty seed-3 model in the release')
    ids = np.load(folder / 'node_ids.npy', allow_pickle=False)
    with np.load(run / 'matched-confirmation' / dataset / 'rows.npz', allow_pickle=False) as rows:
        if (ids.shape != (shape[0],) or ids.dtype.kind not in 'iu' or np.unique(ids).size != shape[0]
                or not np.array_equal(ids, rows['source_node_ids'])):
            raise ValueError(f'{dataset}: output node IDs differ from the confirmation rows')
    reference = run / 'matched-codec-confirmation' / dataset / f'seed-{SEED}' / 'full_graph_reference'
    predicted = readout_blocks(runtime, folder, 'degree_galerkin', shape, block_rows)
    target = readout_blocks(runtime, reference, 'full_graph_reference', shape, block_rows)
    error_energy = target_energy = 0.
    covered = scalars = 0
    for (first, block), (ref_first, ref_block) in zip(predicted, target, strict=True):
        block_shape = (min(block_rows, shape[0] - covered), shape[1])
        if first != covered or ref_first != covered or not block.size or block.shape != block_shape or ref_block.shape != block_shape:
            raise ValueError(f'{dataset}: readout blocks do not cover the same ordered coordinates')
        truth = np.asarray(ref_block, dtype=np.float64)
        difference = np.subtract(block, truth, dtype=np.float64)
        error_energy += float(np.einsum('ij,ij->', difference, difference))
        target_energy += float(np.einsum('ij,ij->', truth, truth))
        covered += len(block)
        scalars += block.size
    if (covered != shape[0] or scalars != shape[0] * shape[1] or not math.isfinite(error_energy)
            or not math.isfinite(target_energy) or target_energy <= 0):
        raise ValueError(f'{dataset}: incomplete, nonfinite, or zero-energy score')
    score = math.sqrt(error_energy / target_energy)
    delta = score - expected
    if not math.isfinite(delta) or abs(delta) > TOLERANCE:
        raise ValueError(f'{dataset}: replay {score:.12g} differs from confirmation {expected:.12g} by {delta:.3g}')
    return dict(dataset=dataset, seed=SEED, view=VIEW, source_nodes=covered, source_features=shape[1],
                scored_scalars=scalars, source_node_ids_match=True, release_rrmse=score,
                confirmation_rrmse=expected, difference=delta, absolute_difference=abs(delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/paper-fivegraph-v11'))
    parser.add_argument('--archive', type=Path, help='defaults to release/five-graph-quotients.zip under --run')
    parser.add_argument('--output', type=Path, help='defaults to release/full_graph_replay.csv under --run')
    parser.add_argument('--block-rows', type=int, default=256)
    parser.add_argument('--cpu-threads', type=int, default=2)
    args = parser.parse_args()
    if min(args.block_rows, args.cpu_threads) < 1:
        parser.error('block size and CPU thread count must be positive')
    archive = args.archive or args.run / 'release/five-graph-quotients.zip'
    output = args.output or args.run / 'release/full_graph_replay.csv'
    expected = confirmation_scores(args.run)
    with TemporaryDirectory(prefix='quotient_replay_') as temporary:
        root = Path(temporary)
        with ZipFile(archive) as distribution:
            distribution.extractall(root)
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        packages = {entry['dataset']: entry for entry in manifest['packages']}
        if (manifest['format'] != 'five-graph-quotient-release-v1' or manifest['seed'] != SEED
                or packages.keys() != set(DATASETS) or len(manifest['packages']) != len(DATASETS)):
            raise ValueError('expected one seed-3 release package for each of the five graphs')
        runtime = release_runtime(root)
        results = []
        with threadpool_limits(args.cpu_threads):
            for dataset in DATASETS:
                row = score_graph(root, args.run, runtime, packages[dataset], expected[dataset], args.block_rows)
                results.append(row)
                print(f"{dataset}: {row['scored_scalars']:,} values, RRMSE={row['release_rrmse']:.10f}, "
                      f"difference={row['difference']:+.3g}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        with pending.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
