"""Measure the same frozen inputs before and after applying matched lossless encoding."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from graphcompress.anchor_interpolation import AnchorLift
from graphcompress.benchmark_data import DEFAULT_GNNBENCH_ROOT, DEFAULT_WIKICS_FILE, load_benchmark_graph
from graphcompress.cluster_mean_storage import ClusterMeanStorage
from graphcompress.comparison_quotient import ComparisonQuotient
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.diffusion_readout import _project_features
from graphcompress.message_passing_quotient import message_passing_quotient
from graphcompress.representation_budget import validate_budget_metadata
from graphcompress.structure import Partition
from .representation_plan import DATASETS
from .run_matched_galerkin import _save_artifact, _save_degree_galerkin_artifact


FULL = 'full_graph_reference'
DEGREE = 'degree_galerkin'
QSH = 'mean_qsh'
ANCHOR = 'project_two_anchor'
METHODS = (FULL, ANCHOR, QSH, DEGREE)
PROTOCOL = 'matched-lossless-quotient-storage-v1'


def _json_read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _json_write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _csv_write(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _budget_metadata(folder, wait_minutes):
    deadline = monotonic() + 60 * wait_minutes
    announced = False
    while True:
        try:
            meta = _json_read(folder / 'candidates.json')
            validate_budget_metadata(meta)
            if not meta['selected_index']:
                return meta
            picked = meta['candidates'][meta['selected_index']]
            # The budget writer emits its JSON first and writes the lift last.
            # Its selected candidate records the exact sum of the four saved files.
            features = folder / 'features.npz'
            if not features.exists():
                features = folder / 'features.npy'
            paths = (folder / 'adjacency.npz', features, folder / 'maps.npz', folder / 'lift.npz')
            if sum(p.stat().st_size for p in paths) == picked['actual_total_input_file_bytes']:
                return meta
            pending = ValueError('frozen budget files differ from their recorded total size')
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            pending = exc
        if not wait_minutes or monotonic() >= deadline or (folder.parents[2] / 'summary.json').is_file():
            raise pending
        if not announced:
            print(f'Waiting for {folder} ({pending})', flush=True)
            announced = True
        sleep(min(10, max(0, deadline - monotonic())))


def _copy_file(source, target):
    # Every package is independently usable and charged at its full file sizes.
    if target.is_file() and source.samefile(target):
        return
    with TemporaryDirectory(dir=target.parent) as staging:
        staged = Path(staging) / target.name
        try:
            os.link(source, staged)
        except OSError:
            shutil.copyfile(source, staged)
        staged.replace(target)


def _features_from_artifact(folder, meta):
    if meta['feature_encoding'] == 'cluster_mean_storage':
        return ClusterMeanStorage.load(folder / 'cluster_mean_storage.npz').decode()
    if meta['feature_encoding'] == 'scipy_csr_npz':
        return sparse.load_npz(folder / 'features.npz').tocsr()
    if meta['feature_encoding'] != 'float32_matrix_values_npz':
        raise ValueError(f'unknown feature encoding in {folder}')
    with np.load(folder / 'features.npz', allow_pickle=False) as data:
        return data['matrix_values']


def _check_matrix(left, right, name):
    if sparse.issparse(left) and sparse.issparse(right):
        # Sorting changes sparse storage order only. Compare per-coordinate IEEE bits.
        left, right = left.tocsr(copy=True), right.tocsr(copy=True)
        for matrix in (left, right):
            matrix.sum_duplicates()
            matrix.sort_indices()
        same = (left.shape == right.shape and np.array_equal(left.indptr, right.indptr)
                and np.array_equal(left.indices, right.indices) and left.dtype == right.dtype
                and np.array_equal(left.data.view(np.uint8), right.data.view(np.uint8)))
    else:
        same = (not sparse.issparse(left) and not sparse.issparse(right) and left.shape == right.shape
                and left.dtype == right.dtype and np.array_equal(np.ascontiguousarray(left).view(np.uint8),
                                                                  np.ascontiguousarray(right).view(np.uint8)))
    if not same:
        raise ArithmeticError(f'lossless package changed {name}')


def _basis(features, dim, seed):
    if features.shape[1] <= 1024 or features.shape[0] == 1:
        return None
    return _project_features(features, dim, seed)[1]


def _save_originals(folder, graph, budget, budget_meta, seed):
    """Materialize actual v9-format deployment files directly from a new frozen budget."""
    n, p = graph.features.shape
    if budget_meta['selected_index']:
        with np.load(budget / 'maps.npz', allow_pickle=False) as data:
            part, columns = Partition(data['centers'], data['owner']), data['columns']
        center_a = sparse.load_npz(budget / 'adjacency.npz').tocsr()
        center_x = (sparse.load_npz(budget / 'features.npz').tocsr() if (budget / 'features.npz').is_file()
                    else np.load(budget / 'features.npy', allow_pickle=False))
        lift = AnchorLift.load(budget / 'lift.npz', part.owner)
    else:
        part = Partition(np.arange(n), np.arange(n))
        columns, center_a, center_x, lift = np.arange(p), graph.adjacency, graph.features, None
    dim = budget_meta['readout_dim']
    common = dict(source_feature_count=p, readout_dim=dim, seed=seed)
    _save_artifact(folder / FULL, method=FULL, operator_mode='adjacency', operator=graph.adjacency,
                   features=graph.features, feature_storage=None, basis=_basis(graph.features, dim, seed),
                   partition=None, columns=np.arange(p), feature_transform='original_X', **common)
    _save_artifact(folder / ANCHOR, method=ANCHOR, operator_mode='adjacency', operator=center_a,
                   features=center_x, feature_storage=None, basis=_basis(center_x, dim, seed),
                   partition=part, columns=columns, feature_transform='selected_center_features', lift=lift, **common)
    means = ClusterMeanStorage.from_features(graph.features, part.owner, columns)
    feature_means = means.decode()
    _save_artifact(folder / QSH, method=QSH, operator_mode='operator',
                   operator=message_passing_quotient(graph.adjacency, part.owner),
                   features=feature_means, feature_storage=means, basis=_basis(feature_means, dim, seed),
                   partition=part, columns=columns, feature_transform='cluster_mean_QX', **common)
    quotient = DegreeQuotient.from_graph(graph.adjacency, means, part.owner, part.centers, columns,
                                         p, source_features=graph.features)
    _save_degree_galerkin_artifact(folder / DEGREE, quotient, _basis(quotient.features, dim, seed),
                                   readout_dim=dim, seed=seed)


def _full_input(source, target):
    meta = _json_read(source / 'model.json')
    adjacency = sparse.load_npz(source / 'adjacency.npz')
    features = _features_from_artifact(source, meta)
    n, p = features.shape
    ids, columns = np.arange(n), np.arange(p)
    q = DegreeQuotient.from_graph(adjacency, features, ids, ids, columns, p)
    q.save(target)
    restored = DegreeQuotient.load(target)
    if not (np.array_equal(restored.owner, ids) and np.array_equal(restored.centers, ids)
            and np.array_equal(restored.columns, columns) and restored.source_feature_count == p):
        raise ArithmeticError('full graph identity maps changed on disk')
    _check_matrix(q.flow, restored.flow, 'full graph looped unit adjacency')
    _check_matrix(features, restored.features, 'full graph attributes')


def _archive_bytes(path):
    """Count compressed NPY member bodies and the remaining ZIP container bytes separately."""
    sizes = dict(feature=0, connectivity=0, maps=0, degrees=0, format=0)
    with ZipFile(path) as archive:
        for member in archive.infolist():
            name = Path(member.filename).stem
            if name.startswith('feature_') and name != 'feature_transform':
                group = 'feature'
            elif name.startswith(('edge_', 'flow_')) or name in ('diagonal', 'reverse_xor'):
                group = 'connectivity'
            elif name in ('owner', 'centers', 'columns'):
                group = 'maps'
            elif name == 'degrees':
                group = 'degrees'
            elif name in ('version', 'dimensions', 'feature_transform', 'directed_operator'):
                group = 'format'
            else:
                raise ValueError(f'unrecognized deployment archive member {member.filename}')
            sizes[group] += member.compress_size
    archive_bytes = path.stat().st_size
    return {'matched_archive_bytes': archive_bytes,
            **{f'matched_{name}_member_bytes': size for name, size in sizes.items()},
            'matched_zip_overhead_bytes': archive_bytes - sum(sizes.values())}


def _measure(method, source, output, identity_input, seed, expected_maps):
    meta = _json_read(source / 'model.json')
    if meta['method'] != method or meta['readout_seed'] != seed or meta['readout'] != 'raw_sign':
        raise ValueError(f'{source} does not match the requested method and seed')
    output.mkdir(parents=True)
    parts = list(meta['component_files'])
    if len(set(parts)) != len(parts) or any(Path(name).name != name for name in parts):
        raise ValueError(f'invalid component list in {source}')
    basis_name = 'readout_basis.npy'
    basis_bytes = 0
    if basis_name in parts:
        parts.remove(basis_name)
        _copy_file(source / basis_name, output / basis_name)
        basis_bytes = (output / basis_name).stat().st_size
    original_graph_bytes = sum((source / name).stat().st_size for name in parts)
    original_meta_bytes = (source / 'model.json').stat().st_size
    input_file = output / 'graph_input.npz'
    n, m = meta['source_node_count'], meta['representative_count']
    p, k = meta['source_feature_count'], meta['feature_shape'][1]
    if method == FULL:
        if (m, k) != (n, p):
            raise ValueError('full graph dimensions do not match its source')
        _copy_file(identity_input, input_file)
        codec = 'degree_quotient_v2'
    elif method == DEGREE:
        original = source / 'degree_quotient.npz'
        _copy_file(original, input_file)
        restored = DegreeQuotient.load(input_file)
        if (restored.features.shape != (m, k) or restored.source_feature_count != p
                or len(restored.owner) != n or restored.feature_transform != 'degree_galerkin'):
            raise ValueError(f'{source} is not the matched degree-mass projection')
        _check_maps((restored.owner, restored.centers, restored.columns), expected_maps)
        codec = 'degree_quotient_v2'
    else:
        if 'maps.npz' in parts:
            with np.load(source / 'maps.npz', allow_pickle=False) as maps:
                owner, centers, columns = maps['owner'], maps['centers'], maps['columns']
        else:
            owner, centers, columns = np.arange(n), np.arange(m), np.arange(k)
        _check_maps((owner, centers, columns), expected_maps)
        directed = method == QSH
        if meta['operator_mode'] != ('operator' if directed else 'adjacency'):
            raise ValueError(f'{source} has incompatible propagation semantics')
        operator = sparse.load_npz(source / ('operator.npz' if directed else 'adjacency.npz'))
        features = _features_from_artifact(source, meta)
        compact = ComparisonQuotient(operator, features, owner, centers, columns, p, directed)
        compact.save(input_file)
        restored = ComparisonQuotient.load(input_file)
        _check_matrix(operator, restored.operator, 'operator')
        _check_matrix(features, restored.features, 'attributes')
        _check_maps((restored.owner, restored.centers, restored.columns), expected_maps)
        if restored.directed_operator != directed or restored.source_feature_count != p:
            raise ArithmeticError('decoded operator mode or vocabulary dimension changed')
        codec = 'comparison_quotient_v1'
    lift_bytes = 0
    if 'lift.npz' in parts:
        if method != ANCHOR or meta.get('lift_fit_objective', 'raw_sse') != 'raw_sse':
            raise ValueError(f'{source} has incompatible anchor coefficients')
        _copy_file(source / 'lift.npz', output / 'lift.npz')
        saved_lift = AnchorLift.load(output / 'lift.npz', expected_maps[0])
        if saved_lift.tertiary is not None:
            raise ValueError(f'{source} did not use the requested two-anchor lift')
        lift_bytes = (output / 'lift.npz').stat().st_size
    elif method == ANCHOR and n != m:
        raise ValueError(f'{source} lacks its two-anchor lift')
    archive_bytes = _archive_bytes(input_file)
    graph_bytes = archive_bytes['matched_archive_bytes'] + lift_bytes
    parameters = {'codec': codec, 'method': method, 'graph_input': input_file.name,
                  'readout': meta['readout'], 'readout_dim': meta['readout_dim'], 'readout_seed': seed,
                  'readout_basis': basis_name if basis_bytes else None, 'lift': 'lift.npz' if lift_bytes else None}
    _json_write(output / 'model.json', parameters)
    meta_bytes = (output / 'model.json').stat().st_size
    original_bytes = original_graph_bytes + basis_bytes + original_meta_bytes
    matched_bytes = graph_bytes + basis_bytes + meta_bytes
    return {'method': method, 'source_nodes': n, 'source_features': p, 'representatives': m, 'columns': k,
            'original_graph_bytes': original_graph_bytes, 'matched_graph_bytes': graph_bytes,
            'graph_savings_from_recoding_bytes': original_graph_bytes - graph_bytes,
            **archive_bytes, 'lift_bytes': lift_bytes, 'fitted_basis_bytes': basis_bytes,
            'original_metadata_bytes': original_meta_bytes, 'matched_metadata_bytes': meta_bytes,
            'original_package_bytes': original_bytes, 'matched_package_bytes': matched_bytes,
            'package_savings_from_recoding_bytes': original_bytes - matched_bytes}


def _check_maps(actual, expected):
    if any(not np.array_equal(left, right) for left, right in zip(actual, expected, strict=True)):
        raise ArithmeticError('partition or column map differs from the frozen budget')


def _tables(output, rows):
    paired = []
    for row in rows:
        key = row['dataset'], row['seed']
        for ref in (FULL, ANCHOR, QSH):
            if ref == row['method']:
                continue
            baseline = next(other for other in rows if (other['dataset'], other['seed']) == key and other['method'] == ref)
            contrast = {k: row[k] for k in ('dataset', 'seed', 'method')}
            contrast['reference_method'] = ref
            for scope in ('graph', 'package'):
                old = row[f'original_{scope}_bytes'] / baseline[f'original_{scope}_bytes']
                matched = row[f'matched_{scope}_bytes'] / baseline[f'matched_{scope}_bytes']
                contrast[f'original_{scope}_ratio'] = old
                contrast[f'matched_{scope}_ratio'] = matched
                contrast[f'{scope}_ratio_change'] = matched - old
            paired.append(contrast)
    metrics = tuple(key for key in paired[0] if key.endswith(('_ratio', '_change')))
    summary = []
    for dataset, method, reference in dict.fromkeys((r['dataset'], r['method'], r['reference_method']) for r in paired):
        subset = [r for r in paired if (r['dataset'], r['method'], r['reference_method']) == (dataset, method, reference)]
        summary.append({'dataset': dataset, 'method': method, 'reference_method': reference, 'seeds': len(subset),
                        **{f'mean_{key}': np.mean([r[key] for r in subset]) for key in metrics},
                        'max_matched_graph_ratio': max(r['matched_graph_ratio'] for r in subset),
                        'max_matched_package_ratio': max(r['matched_package_ratio'] for r in subset)})
    _csv_write(output / 'sizes.csv', rows)
    _csv_write(output / 'paired_ratios.csv', paired)
    _csv_write(output / 'summary.csv', summary)


def _write_full_adjacency(source, output):
    """Additional full reference using the identical encoder employed for both controls."""
    adjacency = sparse.load_npz(source / 'adjacency.npz').tocsr()
    features = _features_from_artifact(source, _json_read(source / 'model.json'))
    n, p = features.shape
    ids, columns = np.arange(n), np.arange(p)
    direct = ComparisonQuotient(adjacency, features, ids, ids, columns, p, False)
    direct.save(output)
    restored = ComparisonQuotient.load(output)
    _check_maps((restored.owner, restored.centers, restored.columns), (ids, ids, columns))
    _check_matrix(restored.operator, adjacency, 'full reference adjacency')
    _check_matrix(restored.features, features, 'full reference attributes')
    if restored.source_feature_count != p or restored.directed_operator:
        raise ArithmeticError('full reference semantics changed')


def _reference_encodings(output, dataset, seeds, matched_root):
    dataset_path = output / dataset
    first_seed = f'seed-{seeds[0]}'
    source = ((matched_root / dataset / first_seed / 'artifacts') if matched_root
              else (dataset_path / first_seed / 'original'))
    shared = dataset_path / 'full_graph_adjacency_input.npz'
    _write_full_adjacency(source / FULL, shared)
    result = []
    for seed in seeds:
        source = dataset_path / f'seed-{seed}' / FULL
        alternate = source.with_name('full_graph_reference_adjacency')
        alternate.mkdir(exist_ok=True)
        parameters = _json_read(source / 'model.json')
        parameters['codec'] = 'comparison_quotient_v1'
        _copy_file(shared, alternate / parameters['graph_input'])
        if parameters['readout_basis']:
            name = parameters['readout_basis']
            _copy_file(source / name, alternate / name)
        _json_write(alternate / 'model.json', parameters)
        for folder in (source, alternate):
            meta = _json_read(folder / 'model.json')
            graph_bytes = (folder / meta['graph_input']).stat().st_size
            basis_bytes = (folder / meta['readout_basis']).stat().st_size if meta['readout_basis'] else 0
            meta_bytes = (folder / 'model.json').stat().st_size
            result.append({'dataset': dataset, 'seed': seed, 'full_reference_codec': meta['codec'],
                           'graph_bytes': graph_bytes, 'basis_bytes': basis_bytes, 'metadata_bytes': meta_bytes,
                           'package_bytes': graph_bytes + basis_bytes + meta_bytes,
                           'package_directory': folder.relative_to(output).as_posix()})
    return result


def _paper_report(output, config, summary, comparisons, paired):
    if len(config['encoder_seeds']) < 2:
        return
    selected = [r for r in summary if r['method'] == DEGREE]
    seeds = '、'.join(map(str, config['encoder_seeds']))
    names = {'photo': 'Amazon Photo', 'wikics': 'WikiCS', 'computers': 'Amazon Computers',
             'coauthor-cs': 'Coauthor-CS', 'coauthor-physics': 'Coauthor-Physics'}
    lines = ['# 冻结图预算的无损物理编码对照', '',
             f'编码器种子为 {seeds}。每个方法使用对应种子冻结的节点、属性和读出参数。表内均值先按同图同种子计算字节比，再对种子取算术均值。', '',
             '## 度加权 Galerkin 的相对体积', '',
             '各列为度加权 Galerkin 体积除以列标题中的对照体积，单位为 %。原图采用相同的整数流编码及恒等分区。前两列中的 ± 为编码器种子的样本标准差，以百分点计。', '',
             '| 数据集 | 图输入 / 原图 | 图与读出包 / 原图 | 图输入 / 旧双锚 | 图与读出包 / 旧双锚 | 图输入 / 均值 QSH | 图与读出包 / 均值 QSH |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in selected:
        fields = [names.get(r['dataset'], r['dataset'])]
        for reference in ('degree_codec_full', ANCHOR, QSH):
            for scope in ('graph', 'package'):
                suffix = f'{scope}_ratio_to_{reference}'
                value = f"{100 * r['mean_' + suffix]:.2f}"
                if reference == 'degree_codec_full':
                    value += f" ± {100 * r['sd_' + suffix]:.2f}"
                fields.append(value)
        lines.append('| ' + ' | '.join(fields) + ' |')
    lines += ['', '## 原图编码方式对分母的影响', '',
              '同一原图另用与旧双锚和 QSH 共用的邻接编码写盘。它保存严格上三角的列号增量，单位边权可用一个常数。逐图两种原图文件都经回读核对。', '',
              '| 数据集 | 原图整数流编码字节 | 原图邻接编码字节 | 度加权图输入 / 邻接编码原图（%） | 度加权图与读出包 / 邻接编码原图（%） |',
              '|---|---:|---:|---:|---:|']
    for r in selected:
        refs = {x['full_reference_codec']: x['graph_bytes'] for x in comparisons if x['dataset'] == r['dataset']}
        lines.append(f"| {names.get(r['dataset'], r['dataset'])} | {refs['degree_quotient_v2']:,} | "
                     f"{refs['comparison_quotient_v1']:,} | {100 * r['mean_graph_ratio_to_adjacency_codec_full']:.2f} | "
                     f"{100 * r['mean_package_ratio_to_adjacency_codec_full']:.2f} |")
    lines += ['', '## 文件边界与复核', '',
              '图输入计入完整 NPZ、归属与列映射，以及旧双锚的第二锚位置和权重文件。度加权方法还计入恢复原节点幅值所需的度数。恒等映射可由维度直接恢复。图与读出包在图输入上加方法配置和实际保存的浮点投影基，统计止于冻结表示。每份报表按可独立部署的文件长度计费，共用的硬链接也全额计入。', '',
              '逐条件字节数和成员分解见 `sizes.csv`，完整原图的两种编码见 `full_reference_encodings.csv`。`matched_*_member_bytes` 计入各数组及其 NPY 头部的压缩体长，`matched_zip_overhead_bytes` 计入容器余量。二者相加即图归档文件字节，再加 `lift_bytes` 即图输入。`paired_ratios.csv` 提供方法间的配对比值，`full_reference_ratios.csv` 和 `paper_summary.csv` 分别给出两种原图分母的逐种子比值与汇总。', '']
    if paired:
        lines += [f"与主实验核对 {paired['conditions_verified']} 个条件的原始输入和部署总字节，并逐字节比对 "
                  f"{paired['graph_input_files_exact']} 个图输入文件。所有 {paired['bases_verified']} 个非空投影基均来自实际评测的部署文件，逐位复核见 `paired_artifact_verification.csv`。", '']
    (output / 'storage_report.md').write_text('\n'.join(lines), encoding='utf-8')


def _equal_files(first, second):
    if first.stat().st_size != second.stat().st_size:
        return False
    with first.open('rb') as left, second.open('rb') as right:
        while True:
            block = left.read(1 << 20)
            if block != right.read(1 << 20):
                return False
            if not block:
                return True


def _align_paired_artifacts(output, fitted_root, rows, source_root):
    """Use the exact readout bases that produced the independently evaluated results."""
    fitted_manifest = _json_read(fitted_root / 'manifest.json')
    if fitted_manifest['status'] != 'complete':
        raise ValueError(f'paired readout run still has status {fitted_manifest["status"]}')
    checks = []
    for row in rows:
        dataset, seed, method = row['dataset'], row['seed'], row['method']
        run = fitted_root / dataset / f'seed-{seed}'
        fitted = run / 'artifacts' / method
        seed_folder = output / dataset / f'seed-{seed}'
        local = (source_root / dataset / f'seed-{seed}' / 'artifacts' / method if source_root
                 else seed_folder / 'original' / method)
        deploy = seed_folder / method
        model = _json_read(fitted / 'model.json')
        if (model['method'], model['readout_seed']) != (method, seed) or not _equal_files(
                fitted / 'model.json', local / 'model.json'):
            raise ValueError(f'{fitted} and the measured source have different method metadata')
        stats = _json_read(run / (method + '.result.json'))['serialized_model']
        for local_key, fitted_key in (('original_graph_bytes', 'graph_input_file_bytes'),
                                      ('original_package_bytes', 'file_bytes'),
                                      ('fitted_basis_bytes', 'fitted_basis_bytes')):
            if row[local_key] != stats[fitted_key]:
                raise ArithmeticError(f'{fitted} differs in {fitted_key}')
        measured_files = 0
        same_basis = None
        for name in model['component_files']:
            if name != 'readout_basis.npy':
                if not _equal_files(fitted / name, local / name):
                    raise ArithmeticError(f'{fitted / name} differs from the frozen graph input')
                measured_files += 1
                continue
            a = np.load(local / name, mmap_mode='r', allow_pickle=False)
            b = np.load(fitted / name, mmap_mode='r', allow_pickle=False)
            if a.shape != b.shape or a.dtype != b.dtype or b.dtype != np.float32:
                raise ArithmeticError(f'{fitted / name} differs from the measured basis shape or dtype')
            del a, b
            same_basis = _equal_files(local / name, fitted / name)
            if not source_root:
                _copy_file(fitted / name, local / name)
            _copy_file(fitted / name, deploy / name)
            if not _equal_files(fitted / name, deploy / name):
                raise ArithmeticError(f'{deploy} did not retain the paired readout basis')
        packaged_bytes = sum(p.stat().st_size for p in deploy.iterdir() if p.is_file())
        if packaged_bytes != row['matched_package_bytes']:
            raise ArithmeticError(f'{deploy} differs from its measured deployment total')
        checks.append({'dataset': dataset, 'seed': seed, 'method': method,
                       'paired_input_files_compared': measured_files, 'paired_input_files_identical': True,
                       'graph_bytes': stats['graph_input_file_bytes'], 'package_bytes': stats['file_bytes'],
                       'basis_bytes': row['fitted_basis_bytes'], 'independent_basis_identical_before_alignment': same_basis,
                       'paired_basis_identical_after_alignment': True if row['fitted_basis_bytes'] else None})
    _csv_write(output / 'paired_artifact_verification.csv', checks)
    return checks


def write_paper_summary(output, *, fitted_root=None):
    """Summarize a measured run without fitting or changing any candidate or readout."""
    manifest = _json_read(output / 'manifest.json')
    config = manifest['arguments']
    seeds = config['encoder_seeds']
    matched_root = Path(config['matched_root']) if config['matched_root'] else None
    with (output / 'sizes.csv').open(newline='', encoding='utf-8') as stream:
        rows = [{k: v if k in ('dataset', 'method') else int(v) for k, v in row.items()}
                for row in csv.DictReader(stream)]
    keyed = {(r['dataset'], r['seed'], r['method']): r for r in rows}
    expected = {(d, s, m) for d in config['datasets'] for s in seeds for m in METHODS}
    if len(keyed) != len(rows) or set(keyed) != expected:
        raise ValueError('physical sizes do not cover the declared graph, seed and method grid')
    paired_source = matched_root if fitted_root is None else Path(fitted_root)
    if paired_source is not None:
        checks = _align_paired_artifacts(output, paired_source, rows, matched_root)
        manifest['paired_artifacts'] = {'source': str(paired_source), 'conditions_verified': len(checks),
                                        'graph_input_files_exact': sum(r['paired_input_files_compared'] for r in checks),
                                        'bases_verified': sum(bool(r['basis_bytes']) for r in checks),
                                        'procedure': 'Compare graph-file and metadata contents and both physical totals against the independent readout run. Copy each actual fitted readout NPY from that run into the deployment package and check by direct file comparison.'}
    identities, paired_references, summary = [], [], []
    for dataset in config['datasets']:
        comparisons = _reference_encodings(output, dataset, seeds, matched_root)
        identities.extend(comparisons)
        refs = {(r['seed'], r['full_reference_codec']): r for r in comparisons}
        for reference in comparisons:
            for method in METHODS:
                seed = reference['seed']
                row = keyed[dataset, seed, method]
                paired_references.append({'dataset': dataset, 'seed': seed, 'method': method,
                                          'full_reference_codec': reference['full_reference_codec'],
                                          **{f'{scope}_ratio': row[f'matched_{scope}_bytes'] / reference[f'{scope}_bytes']
                                             for scope in ('graph', 'package')}})
        for method in METHODS:
            method_rows = [keyed[dataset, s, method] for s in seeds]
            values = {'dataset': dataset, 'method': method, 'seeds': len(seeds)}
            for size in ('matched_graph_bytes', 'matched_package_bytes', 'fitted_basis_bytes'):
                values['mean_' + size] = np.mean([r[size] for r in method_rows])
            for scope in ('graph', 'package'):
                for name, codec in (('degree_codec_full', 'degree_quotient_v2'),
                                    ('adjacency_codec_full', 'comparison_quotient_v1')):
                    ratios = [r['matched_' + scope + '_bytes'] / refs[r['seed'], codec][scope + '_bytes']
                              for r in method_rows]
                    values[f'mean_{scope}_ratio_to_{name}'] = np.mean(ratios)
                    values[f'sd_{scope}_ratio_to_{name}'] = np.std(ratios, ddof=1) if len(ratios) > 1 else None
                for name in (ANCHOR, QSH):
                    values[f'mean_{scope}_ratio_to_{name}'] = np.mean([
                        r[f'matched_{scope}_bytes'] / keyed[dataset, r['seed'], name][f'matched_{scope}_bytes']
                        for r in method_rows])
            summary.append(values)
    _csv_write(output / 'full_reference_encodings.csv', identities)
    _csv_write(output / 'full_reference_ratios.csv', paired_references)
    _csv_write(output / 'paper_summary.csv', summary)
    _paper_report(output, config, summary, identities, manifest.get('paired_artifacts'))
    manifest.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
                    alternate_full_reference='Additional identity-adjacency packages use the same adjacency encoder as both controls. The primary reference uses the degree encoder with identity clusters, storing the same original graph and features.',
                    measured_packages=len(rows), alternate_full_packages=len(identities) // 2)
    _json_write(output / 'manifest.json', manifest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-root', type=Path, default=Path('runs/paper-fivegraph-v7/budget-adaptive'))
    parser.add_argument('--matched-root', type=Path,
                        help='reuse existing v9-format artifacts; omit to compile from the budgets and source graphs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--encoder-seeds', type=int, nargs='+', default=(0, 1, 2))
    parser.add_argument('--gnnbench-root', type=Path, default=DEFAULT_GNNBENCH_ROOT)
    parser.add_argument('--wikics-file', type=Path, default=DEFAULT_WIKICS_FILE)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--wait-for-budgets', metavar='MINUTES', type=float, default=0,
                        help='maximum time to wait per seed for an in-progress budget writer (default: 0)')
    args = parser.parse_args()
    if (len(set(args.datasets)) != len(args.datasets) or len(set(args.encoder_seeds)) != len(args.encoder_seeds)
            or any(s < 0 or s >= 2**32 for s in args.encoder_seeds) or args.cpu_threads < 1):
        parser.error('provide unique datasets and unsigned 32-bit seeds plus a positive CPU thread count')
    if not np.isfinite(args.wait_for_budgets) or args.wait_for_budgets < 0:
        parser.error('--wait-for-budgets must be a finite nonnegative number of minutes')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output / 'manifest.json'
    manifest = {'protocol': PROTOCOL, 'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
                'python': sys.executable, 'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'methods': METHODS, 'completed_dataset_seeds': 0,
                'encoding': 'DEFLATE NPZ and reversible graph-specific structure. Full graph uses the degree codec on identity clusters, unit edges and original attributes. Degree uses the unchanged integer flow package. Both controls use row counts, strict upper edge gaps, narrow exact indices and shared feature codecs. Both directed QSH weights are reconstructed exactly using a cluster-size reverse prediction and its IEEE residual. Anchor maps are included. All reported bytes are stat sizes of saved files.',
                'scope': 'Graph input includes attributes, connectivity and all decoding maps. Deployment total also includes a manifest and the original float32 SVD basis where the frozen readout uses one. A shared full input is charged at its complete size for every condition. No fitted probes included.',
                'component_accounting': 'Compressed NPY-member lengths from the ZIP directory sum to the graph archive size after adding measured ZIP overhead. Map members are owner, centers and columns, with an identity implicit when omitted. Per-source degrees for degree-mass lifting are listed separately. The independent anchor lift is charged in full at its physical file size. A raw-SSE lift is used for project_two_anchor.',
                'validation': 'Input arrays of the re-encoded controls are compared per coordinate on all measured graphs. Degree archives are copied without modification and loaded with their native decoder. Source rows are dataset-local benchmark order.'}
    _json_write(manifest_path, manifest)
    rows = []
    try:
        with threadpool_limits(limits=args.cpu_threads):
            for dataset in args.datasets:
                graph = None
                dataset_folder = args.output / dataset
                dataset_folder.mkdir()
                identity_path = dataset_folder / 'full_graph_input.npz'
                for seed in args.encoder_seeds:
                    budget = args.budget_root / dataset / f'seed-{seed}' / 'budget-adaptive'
                    budget_meta = _budget_metadata(budget, args.wait_for_budgets)
                    picked = budget_meta['candidates'][budget_meta['selected_index']]
                    if budget_meta.get('anchor_fit_objective', 'raw_sse') != 'raw_sse' and not args.matched_root:
                        raise ValueError('compiling the legacy anchor control requires its raw_sse budget lift')
                    seed_output = dataset_folder / f'seed-{seed}'
                    seed_output.mkdir()
                    if args.matched_root:
                        source = args.matched_root / dataset / f'seed-{seed}' / 'artifacts'
                        provenance = _json_read(source.parent / 'budget.json')
                        if provenance['selected_index'] != budget_meta['selected_index']:
                            raise ValueError(f'{source} was produced from a different budget candidate')
                    else:
                        source = seed_output / 'original'
                        if graph is None:
                            graph = load_benchmark_graph(dataset, gnnbench_root=args.gnnbench_root,
                                                         wikics_file=args.wikics_file, seeds=(0,))
                        _save_originals(source, graph, budget, budget_meta, seed)
                    if budget_meta['selected_index']:
                        with np.load(budget / 'maps.npz', allow_pickle=False) as data:
                            mappings = data['owner'], data['centers'], data['columns']
                    else:
                        ids = np.arange(picked['node_count'])
                        mappings = ids, ids, np.arange(picked['column_count'])
                    if not identity_path.exists():
                        _full_input(source / FULL, identity_path)
                    for method in METHODS:
                        measurement = _measure(method, source / method, seed_output / method, identity_path, seed, mappings)
                        if (method != FULL and (measurement['representatives'], measurement['columns'])
                                != (picked['node_count'], picked['column_count'])):
                            raise ValueError(f'{dataset}/{seed}/{method} dimensions differ from its budget')
                        rows.append({'dataset': dataset, 'seed': seed, **measurement})
                    _tables(args.output, rows)
                    manifest['completed_dataset_seeds'] += 1
                    _json_write(manifest_path, manifest)
                    print(f'{dataset} seed {seed} complete', flush=True)
        write_paper_summary(args.output)
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status='interrupted', error=str(exc))
        _json_write(manifest_path, manifest)
        raise


if __name__ == '__main__':
    main()
