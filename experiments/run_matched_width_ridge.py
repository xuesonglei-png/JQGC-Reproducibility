"""Post hoc 128-channel raw SIGN and native external node-classification comparison."""

import argparse
from pathlib import Path
import sys
from time import monotonic, perf_counter, sleep

import numpy as np
from scipy import sparse
import sklearn
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from graphcompress.anchor_interpolation import AnchorLift
from graphcompress.benchmark_data import load_benchmark_graph
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.diffusion_readout import normalized_symmetric_operator, readouts_from_operator
from graphcompress.multiscale_probe import RIDGE_PENALTY, _unit_rows
from .pair_external_classification import _check_masks
from .representation_plan import DATASETS
from .run_matched_galerkin import _read_json, _write_json, _write_csv
from .run_multiscale_classification import (
    ANCHOR, DIM, FIVE_GRAPH_MEAN, FULL, GALERKIN, METRICS, PHASES, REPRESENTATIONS, archive_for_seed,
    archived_artifact, projection_basis, read_budget, scores_for_readout, store_masks, utc_now,
)


SEEDS, SPLITS, BUDGET_ROOT, ARCHIVE_ROOT, _ = PHASES['confirmation']
WIDTH = 128
EXTERNAL = ('dgi', 'hpool-local')
METHODS = (*REPRESENTATIONS, *EXTERNAL)
PAIRS = tuple((method, peer) for method in REPRESENTATIONS for peer in EXTERNAL) + (
    (GALERKIN, FULL), (ANCHOR, FULL), (GALERKIN, ANCHOR),
)
PROTOCOL = 'post-hoc-raw-sign-128-unit-ridge-v1'
DEFAULT_OUT = Path('runs/paper-fivegraph-v11/matched-width-ridge')
DEFAULT_EXTERNAL = Path('runs/paper-fivegraph-v11/external-ridge-confirmation')


def validate_external(root):
    manifest = _read_json(root / 'manifest.json')
    cfg = manifest['arguments']
    if (manifest['status'] != 'complete' or cfg['baseline_probe'] != 'unit-ridge'
            or cfg['dim'] != WIDTH or set(cfg['methods']) != set(EXTERNAL)
            or tuple(cfg['encoder_seeds']) != SEEDS or tuple(cfg['split_seeds']) != SPLITS
            or cfg['wiki_split_protocol'] != 'fresh-stratified' or set(cfg['datasets']) != set(DATASETS)):
        raise ValueError(f'incompatible external run: {root}')
    settings = {s['method']: s['id'] for s in manifest['settings']}
    if set(settings) != set(EXTERNAL):
        raise ValueError('external setting identifiers differ')
    return cfg, settings


def external_results(graph, seed, masks, root, settings):
    records = []
    for method in EXTERNAL:
        path = root / graph.name / f'seed-{seed}' / f'{settings[method]:03d}-{method}' / 'probes.json'
        fits = _read_json(path)
        if len(fits) != len(SPLITS) or {r['split'] for r in fits} != set(masks):
            raise ValueError(f'incomplete external fits: {path}')
        for row in fits:
            probe, split = row['probe'], row['split']
            if (probe['embedding_width'] != WIDTH or probe['penalty'] != RIDGE_PENALTY
                    or probe['model'] != 'centered_one_hot_ridge' or probe['normalization'] != 'per_node_l2'
                    or probe['train_nodes'] != int(graph.splits[split].train_mask.sum())
                    or row['calibration']['selection'] != 'none'):
                raise ValueError(f'external fit does not use the paired protocol: {path} split {split}')
            records.append({'dataset': graph.name, 'seed': seed, 'method': method, 'split': split,
                            'split_seed': masks[split], 'embedding_width': WIDTH,
                            **{metric: row['scores'][metric] for metric in METRICS}})
    return records


def raw_sign(rep, graph, seed, compact, artifact, budget, selected_index):
    adjacency, features, owner, centers, columns = compact
    if rep == FULL:
        adjacency, features = graph.adjacency, graph.features
    basis, basis_path = projection_basis(features, seed, artifact, artifact)
    if rep == GALERKIN:
        # Each archived basis belongs to its own stored coordinates, including C.T @ X here.
        quotient = DegreeQuotient.load(artifact / 'degree_quotient.npz')
        if (quotient.feature_transform != 'degree_galerkin' or not np.array_equal(quotient.owner, owner)
                or not np.array_equal(quotient.centers, centers) or not np.array_equal(quotient.columns, columns)):
            raise ValueError(f'archived Galerkin partition differs: {artifact}')
        views, _ = quotient.readouts(dim=DIM, seed=seed, mass_lift=True, basis=basis)
        raw = views['raw_sign']
    else:
        if basis is not None:
            projected = np.asarray(features @ basis.T, dtype=np.float32)
        else:
            projected = features.toarray() if sparse.issparse(features) else features
        raw = readouts_from_operator(normalized_symmetric_operator(adjacency), projected)['raw_sign']
        if rep == ANCHOR and selected_index:
            raw = AnchorLift.load(budget / 'lift.npz', owner).apply(raw)
    return raw, basis_path


def run_seed(graph, seed, args, masks, settings):
    folder = args.output / graph.name / f'seed-{seed}'
    folder.mkdir(exist_ok=True)
    budget = args.budget_root / graph.name / f'seed-{seed}' / 'budget-adaptive'
    meta, selected, *compact = read_budget(budget, graph, args.wait_minutes)
    rows, costs = external_results(graph, seed, masks, args.external_root, settings), []
    for rep in REPRESENTATIONS:
        result_path = folder / f'{rep}.result.json'
        if not result_path.exists():
            # The codec writer publishes the original model metadata last; consume that exact deployment artifact.
            end = monotonic() + 60 * args.wait_minutes
            features = graph.features if rep == FULL else compact[1]
            while True:
                source = archive_for_seed(args.archive_root, graph, seed, budget, meta['selected_index'])
                artifact = archived_artifact(source, rep, graph, features, seed)
                if artifact is not None:
                    break
                if monotonic() >= end:
                    raise FileNotFoundError(f'waiting for archived {graph.name}/{seed}/{rep} under {args.archive_root}')
                sleep(min(10, max(0, end - monotonic())))
            start = perf_counter()
            raw, source_basis = raw_sign(rep, graph, seed, compact, artifact, budget, meta['selected_index'])
            readout_seconds = perf_counter() - start
            source_width = raw.shape[1]
            basis_path = None
            fit_seconds = 0.
            if source_width > WIDTH:
                svd = TruncatedSVD(n_components=WIDTH, algorithm='randomized', n_iter=5, n_oversamples=10,
                                   power_iteration_normalizer='auto', random_state=seed)
                start = perf_counter()
                embedding = svd.fit_transform(raw)
                fit_seconds = perf_counter() - start
                basis_path = folder / f'{rep}.width128_basis.npy'
                np.save(basis_path, svd.components_.astype(np.float32, copy=False), allow_pickle=False)
                del svd, raw
            elif source_width == WIDTH:
                embedding = raw
            else:
                raise ValueError(f'{rep} source width {source_width} is below the specified 128-channel input')
            start = perf_counter()
            embedding = _unit_rows(embedding)
            normalization_seconds = perf_counter() - start
            start = perf_counter()
            results = scores_for_readout(graph, embedding)
            probe_seconds = perf_counter() - start
            cost = {'dataset': graph.name, 'seed': seed, 'method': rep, 'source_node_count': len(graph.node_ids),
                    'stored_nodes': features.shape[0], 'stored_vocabulary_width': features.shape[1],
                    'selected_index': meta['selected_index'], 'budget_nodes': selected['node_count'],
                    'budget_columns': selected['column_count'], 'raw_sign_width': source_width, 'output_width': WIDTH,
                    'svd_fitted': basis_path is not None, 'readout_seconds': readout_seconds,
                    'svd_fit_transform_seconds': fit_seconds, 'row_normalization_seconds': normalization_seconds,
                    'probe_10_splits_seconds': probe_seconds, 'svd_basis_parameters': source_width * WIDTH if basis_path else 0,
                    'svd_basis_file_bytes': basis_path.stat().st_size if basis_path else 0,
                    'svd_basis_file': str(basis_path) if basis_path else None,
                    'source_readout_basis': source_basis, 'source_archive': str(artifact)}
            _write_json(result_path, {'cost': cost, 'classification': results})
            print(f'{graph.name} seed {seed} {rep}: {source_width} to {WIDTH}, {len(results)} splits', flush=True)
        result = _read_json(result_path)
        costs.append(result['cost'])
        rows.extend({'dataset': graph.name, 'seed': seed, 'method': rep, **r} for r in result['classification'])
    return rows, costs


def tables(output, rows, costs):
    by_method = {method: np.full((len(DATASETS), len(SEEDS), len(SPLITS), len(METRICS)), np.nan) for method in METHODS}
    for r in rows:
        key = DATASETS.index(r['dataset']), SEEDS.index(r['seed']), SPLITS.index(r['split_seed'])
        if r['split'] != key[2] or r['embedding_width'] != WIDTH or np.isfinite(by_method[r['method']][key]).any():
            raise ValueError(f'invalid or duplicate classification record {r}')
        by_method[r['method']][key] = [r[m] for m in METRICS]
    if any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 for a in by_method.values()):
        raise ValueError('incomplete or nonfinite paired classification grid')
    _write_csv(output / 'classification.csv', rows)
    _write_csv(output / 'svd_costs.csv', costs)
    cost_summary = []
    for dataset in (*DATASETS, FIVE_GRAPH_MEAN):
        for method in REPRESENTATIONS:
            selected = [c for c in costs if c['method'] == method and (dataset == FIVE_GRAPH_MEAN or c['dataset'] == dataset)]
            seconds = [c['svd_fit_transform_seconds'] for c in selected]
            sizes = [c['svd_basis_file_bytes'] for c in selected]
            cost_summary.append({'dataset': dataset, 'method': method, 'encoder_inputs': len(selected),
                                 'mean_svd_seconds': float(np.mean(seconds)), 'min_svd_seconds': min(seconds),
                                 'max_svd_seconds': max(seconds), 'mean_svd_basis_file_bytes': float(np.mean(sizes)),
                                 'total_svd_basis_file_bytes': sum(sizes)})
    _write_csv(output / 'svd_cost_summary.csv', cost_summary)
    summary, per_seed, per_split, paired, absolute = [], [], [], [], []
    for method, scores in list(by_method.items()):
        by_method[method] = np.concatenate((scores, scores.mean(axis=0, keepdims=True)), axis=0)
    for g, dataset in enumerate((*DATASETS, FIVE_GRAPH_MEAN)):
        for method in METHODS:
            for m, metric in enumerate(METRICS):
                absolute.append({'dataset': dataset, 'method': method, 'metric': metric,
                                 'mean_score': float(by_method[method][g, :, :, m].mean())})
        for method, ref in PAIRS:
            for m, metric in enumerate(METRICS):
                a = by_method[method][g, :, :, m]
                b = by_method[ref][g, :, :, m]
                d = a - b
                common = {'dataset': dataset, 'method': method, 'reference_method': ref, 'metric': metric}
                seed_means = d.mean(axis=1)
                summary.append({**common, 'mean_score': float(a.mean()), 'mean_reference': float(b.mean()),
                                'mean_difference': float(d.mean()), 'min_seed_mean_difference': float(seed_means.min()),
                                'max_seed_mean_difference': float(seed_means.max())})
                per_seed.extend({**common, 'seed': s, 'score': float(a[i].mean()), 'reference': float(b[i].mean()),
                                 'difference': float(seed_means[i])} for i, s in enumerate(SEEDS))
                per_split.extend({**common, 'split': j, 'split_seed': s, 'score': float(a[:, j].mean()),
                                  'reference': float(b[:, j].mean()), 'difference': float(d[:, j].mean())}
                                 for j, s in enumerate(SPLITS))
                if dataset != FIVE_GRAPH_MEAN:
                    for i, seed in enumerate(SEEDS):
                        paired.extend({**common, 'seed': seed, 'split': j, 'split_seed': s, 'score': float(a[i, j]),
                                       'reference': float(b[i, j]), 'difference': float(d[i, j])}
                                      for j, s in enumerate(SPLITS))
    for name, records in (('classification_summary', absolute), ('paired', paired), ('paired_summary', summary),
                          ('paired_seed_means', per_seed), ('paired_split_means', per_split)):
        _write_csv(output / f'{name}.csv', records)
    write_report(output, summary, per_seed, costs)
    return len(paired)


def write_report(output, summary, per_seed, costs):
    """Report both endpoints for every graph, every registered external comparison, and each encoder mean."""
    names = {FULL: '全图', ANCHOR: '旧双锚', GALERKIN: 'Galerkin', 'dgi': 'DGI', 'hpool-local': 'HPool-local',
             'photo': 'Photo', 'wikics': 'WikiCS', 'computers': 'Computers', 'coauthor-cs': 'Coauthor-CS',
             'coauthor-physics': 'Coauthor-Physics', FIVE_GRAPH_MEAN: '五图等权'}
    contrasts = tuple((method, peer) for method in (GALERKIN, FULL, ANCHOR) for peer in EXTERNAL)
    headings = [f'{names[m]} − {names[r]}' for m, r in contrasts]
    def header(label, cells):
        return ['| ' + ' | '.join((label, *cells)) + ' |', '| ' + ' | '.join(['---'] * (len(cells) + 1)) + ' |']

    lines = ['# 128 维同宽分类的事后诊断', '',
             '本次事后分析使用五图的编码种子 3、4、5 和划分种子 30–39。每类 20 个训练节点，预留 30 个验证节点，其余节点用于测试。已将每次划分的原节点编号和三组掩码与外部基线逐项核对。', '',
             '全图、旧双锚、Galerkin 先按原始权重 0.1、0.4、0.5 混合零、二、四跳输出。保留原解码器，在所有原节点的混合表示上无标签拟合一次 128 维随机截断 SVD。DGI 与 HPool-local 取已完成的原生 128 维岭结果。五种方法均按行 L2 归一化，使用相同的 0.1 岭惩罚、未惩罚截距和训练行。', '',
             '每个单元格按“准确率 / 宏 F1”列出配对差，单位为百分点。正值表示列名中前一个方法得分更高。每个图内对三种编码和十次划分等权。', '',
             *header('图', headings)]
    for table, index_name, indices in ((summary, 'dataset', (*DATASETS, FIVE_GRAPH_MEAN)), (per_seed, 'seed', SEEDS)):
        if index_name == 'seed':
            lines.extend(['', '下表按编码种子分别对十次划分和五张图等权。', '', *header('编码种子', headings)])
            table = [r for r in table if r['dataset'] == FIVE_GRAPH_MEAN]
        indexed = {(r[index_name], r['method'], r['reference_method'], r['metric']):
                   float(r['mean_difference'] if index_name == 'dataset' else r['difference']) for r in table}
        for key in indices:
            cells = [' / '.join(f'{100 * indexed[key, m, ref, metric]:+.2f}' for metric in METRICS)
                     for m, ref in contrasts]
            lines.append('| ' + ' | '.join((names.get(key, str(key)), *cells)) + ' |')
    lines.extend(['', '全图、旧双锚和 Galerkin 均在 CPU 上运行额外的 128 维 SVD。下表计时包含拟合和将节点矩阵投影到 128 维，使用两个 CPU 线程，区间覆盖该方法的 15 个图和编码种子组合。额外基文件为 float32 NPY，大小包含文件头。每次拟合跨十个划分复用。外部方法直接使用已有的 128 维结果，额外 SVD 次数和基文件字节均为零。', '',
                  *header('表示', ['混合表示输入维度', '每次 SVD 秒数（均值与范围）', '每个基文件 KiB 范围', '累计 SVD 秒数'])])
    for method in (GALERKIN, FULL, ANCHOR):
        selected = [r for r in costs if r['method'] == method]
        widths = [int(r['raw_sign_width']) for r in selected]
        sizes = [int(r['svd_basis_file_bytes']) / 1024 for r in selected]
        seconds = [float(r['svd_fit_transform_seconds']) for r in selected]
        lines.append(f'| {names[method]} | {min(widths)}–{max(widths)} | {np.mean(seconds):.3f}（{min(seconds):.3f}–{max(seconds):.3f}） | {min(sizes):.1f}–{max(sizes):.1f} | {sum(seconds):.2f} |')
    lines.extend(['', '逐划分原始分数见 `classification.csv`。配对差、每个图的编码种子均值及划分均值分别在 `paired.csv`、`paired_seed_means.csv` 和 `paired_split_means.csv`。每一项 SVD 的实测耗时、基矩阵路径和字节数见 `svd_costs.csv`。', ''])
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--external-root', type=Path, default=DEFAULT_EXTERNAL)
    parser.add_argument('--archive-root', type=Path, default=ARCHIVE_ROOT)
    parser.add_argument('--budget-root', type=Path, default=BUDGET_ROOT)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--wait-minutes', type=float, default=0.)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.cpu_threads < 1 or not np.isfinite(args.wait_minutes) or args.wait_minutes < 0:
        parser.error('invalid thread limit or archive wait duration')
    ext, settings = validate_external(args.external_root)
    config = {'datasets': list(DATASETS), 'encoder_seeds': list(SEEDS), 'split_seeds': list(SPLITS),
              'width': WIDTH, 'ridge_penalty': RIDGE_PENALTY, 'methods': list(METHODS), 'metrics': list(METRICS),
              'budget_root': str(args.budget_root), 'archive_root': str(args.archive_root),
              'external_root': str(args.external_root), 'cpu_threads': args.cpu_threads}
    path = args.output / 'manifest.json'
    if args.resume and path.is_file():
        manifest = _read_json(path)
        if manifest['arguments'] != config or manifest['protocol_id'] != PROTOCOL:
            raise ValueError('existing diagnostic configuration differs')
        manifest.pop('error', None)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest = {'protocol_id': PROTOCOL, 'study_role': 'post_hoc_width_diagnostic_on_confirmation_graphs_and_masks',
                    'created_utc': utc_now(), 'arguments': config, 'contrasts': list(PAIRS), 'python': sys.executable,
                    'sklearn': sklearn.__version__, 'readout': 'original raw_sign with weights 0.1, 0.4, 0.5 before any normalization of a hop; deployed decoder lifts to all source rows',
                    'svd': 'Uncentered randomized TruncatedSVD on all unlabeled node rows of each graph, method, and encoder seed, fit once and shared across all ten splits. Width 128, five power iterations, ten extra samples, auto power normalization and random_state=encoder seed.',
                    'probe': 'L2-normalize each 128-channel node row; centered unscaled one-hot ridge loss with penalty 0.1, unpenalized intercept, train rows only and argmax prediction.',
                    'external': 'Native 128-wide DGI and HPool-local embeddings use their completed unit-ridge split-level fit values. Stored source node IDs and all train, validation, test rows must match elementwise.',
                    'cost_scope': 'readout_seconds starts with in-memory benchmark and budget arrays and includes applicable fitted basis or degree-archive loading, deployed propagation and lift. Additional svd_fit_transform_seconds measures randomized SVD fitting and projection on CPU but excludes basis serialization, unit normalization and the ridge fits. External methods require zero extra SVD fits and basis bytes; their original encoder training is outside this accounting.',
                    'aggregation': 'Paired within dataset, encoder seed and split. Summarize ten split means over three seeds, three encoder means over ten splits and the equal-weight average of five graph means.'}
    manifest.update(status='running', completed_dataset_seeds=0)
    _write_json(path, manifest)
    all_rows, all_costs = [], []
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in DATASETS:
                graph = load_benchmark_graph(dataset, seeds=SPLITS, wiki_split_protocol='fresh-stratified',
                                             gnnbench_root=ext['gnnbench_root'], wikics_file=ext['wikics_file'])
                store_masks(graph, args.output / dataset)
                masks = _check_masks(args.output, args.external_root, dataset, SPLITS)
                for seed in SEEDS:
                    rows, costs = run_seed(graph, seed, args, masks, settings)
                    all_rows.extend(rows)
                    all_costs.extend(costs)
                    manifest['completed_dataset_seeds'] += 1
                    _write_json(path, manifest)
            pairs = tables(args.output, all_rows, all_costs)
        manifest.update(status='complete', completed_utc=utc_now(), classifications=len(all_rows),
                        paired_metric_records=pairs, fitted_svd_count=sum(c['svd_fitted'] for c in all_costs))
        print(f'Completed post hoc width diagnostic: {len(all_rows)} classification rows and {pairs} pairs', flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error=str(exc))
        raise
    finally:
        _write_json(path, manifest)


if __name__ == '__main__':
    main()
