"""Compare identical attribute decoders on three frozen quotients, and measure warm deployment cost."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from graphcompress.attribute_decoder import AttributeDecoder
from graphcompress.diffusion_readout import READOUTS
from graphcompress.quotient_inference import DECODERS, load_package, package_readouts, vocabulary_blocks
from .representation_plan import DATASETS
from .run_attribute_recovery import _decoded_errors, wait_for_files
from .run_matched_galerkin import _write_csv, _write_json


METHODS = ('full_graph_reference', 'project_two_anchor', 'mean_qsh', 'degree_galerkin')


def _peak_rss():
    try:
        import psutil
        info = psutil.Process().memory_info()
        if hasattr(info, 'peak_wset'):
            return info.peak_wset
    except ImportError:
        pass
    import platform
    if platform.system() == 'Windows':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        *[(key, ctypes.c_size_t) for key in ('PeakWorkingSetSize', 'WorkingSetSize',
                          'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                          'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                        ctypes.byref(counters), counters.cb):
            raise OSError('cannot read peak process working set')
        return int(counters.PeakWorkingSetSize)
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if platform.system() == 'Darwin' else rss * 1024)


def _decoder(directory, mode, graph):
    if mode == 'zero' or len(graph.columns) == graph.source_feature_count:
        return None, 0
    file = directory / (mode + '.npz')
    return AttributeDecoder.load(file), file.stat().st_size


def _profile(args, dataset, seed, method, mode):
    folder = args.codec / dataset / f'seed-{seed}' / method
    directory = args.attributes / dataset / f'seed-{seed}' / 'project'
    start = perf_counter()
    graph, basis, lift, metadata = load_package(folder)
    decoder, _ = _decoder(directory, mode, graph)
    load_seconds = perf_counter() - start
    samples = []
    for iteration in range(4):
        start = perf_counter()
        views = package_readouts(graph, basis, lift, metadata)
        propagated = perf_counter()
        total_rows = 0
        finite = 0.
        for _, block in vocabulary_blocks(views['raw_sign'], basis, graph, decoder):
            total_rows += block.shape[0]
            finite += float(np.sum(block, dtype=np.float64))
        if total_rows != len(graph.owner) or not np.isfinite(finite):
            raise ArithmeticError('incomplete or nonfinite deployment output')
        finished = perf_counter()
        if iteration:
            samples.append((propagated - start, finished - propagated, finished - start))
        del views, block
    return dict(dataset=dataset, seed=seed, method=method, decoder=mode, load_seconds=load_seconds,
                warm_propagation_seconds=median(t[0] for t in samples),
                warm_decode_consume_seconds=median(t[1] for t in samples),
                warm_total_seconds=median(t[2] for t in samples), peak_process_rss_bytes=_peak_rss(),
                warm_repetitions=len(samples), cpu_threads=args.cpu_threads,
                source_nodes=len(graph.owner), output_width=graph.source_feature_count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--codec', type=Path, default=Path('runs/paper-fivegraph-v11/matched-codec-confirmation'))
    p.add_argument('--attributes', type=Path, default=Path('runs/paper-fivegraph-v11/attribute-confirmation'))
    p.add_argument('--output', type=Path, default=Path('runs/paper-fivegraph-v11/deployed-comparison'))
    p.add_argument('--seeds', nargs='+', type=int, default=(3, 4, 5))
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    p.add_argument('--cpu-threads', type=int, default=3)
    p.add_argument('--wait-for-inputs', type=float, default=0., metavar='MINUTES')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--profile', nargs=4, metavar=('DATASET', 'SEED', 'METHOD', 'DECODER'), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.cpu_threads < 1 or not np.isfinite(args.wait_for_inputs) or args.wait_for_inputs < 0 or any(len(v) != len(set(v)) for v in (args.seeds, args.datasets)):
        p.error('expected positive thread count and distinct graph conditions')
    if args.profile:
        dataset, seed, method, mode = args.profile
        if dataset not in DATASETS or method not in METHODS or mode not in DECODERS:
            p.error('unknown deployment condition')
        with threadpool_limits(args.cpu_threads):
            print(json.dumps(_profile(args, dataset, int(seed), method, mode), allow_nan=False))
        return
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ('resume', 'profile', 'wait_for_inputs')}
    args.output.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = args.output / 'manifest.json'
    if args.resume and json.loads(manifest_path.read_text(encoding='utf-8'))['arguments'] != json.loads(json.dumps(settings)):
        p.error('resume requires identical settings')
    manifest = {'status': 'running', 'arguments': settings, 'protocol': 'shared-column-decoder-on-three-quotients-v1',
                'reference': 'fitted matched-codec full graph decoded in the source vocabulary', 'completed_seeds': 0,
                'timing': 'fresh CPU process per method and seed, one warm-up then median of three repetitions, '
                          'all three views propagated and the mixed full-vocabulary result consumed in row blocks; '
                          'OS file cache may be warm; peak process RSS includes Python and imports; no classifier or output file writing'}
    _write_json(manifest_path, manifest)
    rows, timing = [], []
    try:
        with threadpool_limits(args.cpu_threads):
            for dataset in args.datasets:
                for seed in args.seeds:
                    completed = args.output / f'{dataset}-{seed}.json'
                    if args.resume and completed.is_file():
                        saved = json.loads(completed.read_text(encoding='utf-8'))
                    else:
                        group, costs = [], []
                        base = args.codec / dataset / f'seed-{seed}'
                        directory = args.attributes / dataset / f'seed-{seed}' / 'project'
                        wait_for_files([directory.parent / 'conditions.json', *[base / m / 'model.json' for m in METHODS]],
                                       args.wait_for_inputs)
                        full_graph, full_basis, full_lift, full_meta = load_package(base / METHODS[0])
                        full = package_readouts(full_graph, full_basis, full_lift, full_meta)
                        for method in METHODS:
                            folder = base / method
                            nbytes = sum(path.stat().st_size for path in folder.iterdir() if path.is_file())
                            if method == METHODS[0]:
                                modes = ('zero',)
                                graph, basis, views = full_graph, full_basis, full
                            else:
                                graph, basis, lift, info = load_package(folder)
                                views = package_readouts(graph, basis, lift, info)
                                modes = DECODERS
                            for mode in modes:
                                decoder, decoder_bytes = _decoder(directory, mode, graph)
                                errors = (dict.fromkeys(READOUTS, 0.) if method == METHODS[0] else
                                          _decoded_errors(full, full_basis, views, basis, graph.columns, decoder))
                                group.append(dict(dataset=dataset, seed=seed, method=method, decoder=mode,
                                                  package_bytes=nbytes + decoder_bytes, decoder_bytes=decoder_bytes, **errors))
                                if mode == ('zero' if method == METHODS[0] else 'shared_plus_four'):
                                    child = subprocess.run([sys.executable, '-m', 'experiments.compare_deployed_operators',
                                        '--codec', str(args.codec), '--attributes', str(args.attributes), '--cpu-threads',
                                        str(args.cpu_threads), '--profile', dataset, str(seed), method, mode],
                                        check=True, capture_output=True, text=True)
                                    costs.append(json.loads(child.stdout))
                            del views, graph, basis
                        del full, full_graph
                        saved = {'conditions': group, 'timings': costs}
                        _write_json(completed, saved)
                    rows.extend(saved['conditions'])
                    timing.extend(saved['timings'])
                    _write_csv(args.output / 'conditions.csv', rows)
                    _write_csv(args.output / 'efficiency.csv', timing)
                    manifest['completed_seeds'] += 1
                    _write_json(manifest_path, manifest)
                    print(f'{dataset} seed {seed} complete', flush=True)
        manifest['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status='interrupted', error=str(error))
        raise
    finally:
        _write_json(manifest_path, manifest)


if __name__ == '__main__':
    main()
