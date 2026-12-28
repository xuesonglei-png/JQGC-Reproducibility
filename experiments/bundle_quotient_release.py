"""Bundle the five fitted confirmation quotients, source row IDs and their CPU inference code."""

import argparse
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np

from graphcompress.attribute_decoder import AttributeDecoder
from graphcompress.compile_quotient import _finalize_standalone_manifest


DATASETS = ('photo', 'wikics', 'computers', 'coauthor-cs', 'coauthor-physics')
SEED = 3
METHOD = 'degree_galerkin'
DECODER = 'shared_plus_four.npz'
RUNTIME = ('__init__', 'quotient_inference', 'degree_quotient', 'comparison_quotient', 'attribute_decoder',
           'diffusion_readout', 'cluster_mean_storage', 'anchor_interpolation', 'serve')
REQUIREMENTS = 'numpy>=1.24\nscipy>=1.10\n'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def stage_dataset(run, stage, dataset, paper):
    name = f'seed-{SEED}'
    matched = run / 'matched-confirmation' / dataset
    source = matched / name / 'artifacts' / METHOD
    attributes = run / 'attribute-confirmation' / dataset / name / 'project' / DECODER
    target = stage / 'packages' / dataset
    target.mkdir(parents=True)
    result = read_json(matched / name / (METHOD + '.result.json'))
    metadata = read_json(source / 'model.json')
    n, p = metadata['source_node_count'], metadata['source_feature_count']
    m, k = metadata['feature_shape']
    if ((result['dataset'], result['seed'], result['method']) != (dataset, SEED, METHOD)
            or (metadata['method'], metadata['readout_seed'], metadata['representative_count']) != (METHOD, SEED, m)):
        raise ValueError(f'{dataset}: inconsistent fitted artifact')
    graph = source / 'degree_quotient.npz'
    with np.load(graph, allow_pickle=False) as archive:
        dimensions = tuple(map(int, archive['dimensions']))
        columns = archive['columns'] if 'columns' in archive else np.arange(k)
    decoder = AttributeDecoder.load(attributes)
    if dimensions != (n, m, p, k) or decoder.source_width != p or not np.array_equal(decoder.columns, columns):
        raise ValueError(f'{dataset}: graph and decoder have incompatible column maps')
    sources = {'degree_quotient.npz': graph, DECODER: attributes}
    components = ['degree_quotient.npz']
    basis_shape = None
    if k > 1024 and m > 1:
        basis_file = source / 'readout_basis.npy'
        basis = np.load(basis_file, mmap_mode='r', allow_pickle=False)
        basis_shape = list(basis.shape)
        if basis.dtype != np.float32 or basis_shape != [min(3 * metadata['readout_dim'], k - 1, m - 1), k]:
            raise ValueError(f'{dataset}: fitted basis dimensions disagree with the evaluated model')
        del basis
        sources[basis_file.name] = basis_file
        components.append(basis_file.name)
    if metadata['component_files'] != components or result['serialized_model']['files'] != {
            f: (source / f).stat().st_size for f in [*components, 'model.json']}:
        raise ValueError(f'{dataset}: graph or basis differs from its measured component list')
    if attributes.stat().st_size != int(paper['decoder_bytes']):
        raise ValueError(f'{dataset}: decoder size differs from the measured paper package')
    for filename, original in sources.items():
        link_or_copy(original, target / filename)
    shutil.copyfile(source / 'model.json', target / 'model.json')
    sizes = _finalize_standalone_manifest(target)
    row_source = matched / 'rows.npz'
    with np.load(row_source, allow_pickle=False) as rows:
        ids = rows['source_node_ids']
    if ids.shape != (n,) or ids.dtype.kind not in 'iu' or ids.min() < 0 or np.unique(ids).size != n:
        raise ValueError(f'{dataset}: invalid original node IDs')
    np.save(target / 'node_ids.npy', ids, allow_pickle=False)
    release_files = {f: (target / f).stat().st_size for f in [*components, DECODER, 'model.json']}
    if sum(release_files.values()) != sizes['package_bytes']:
        raise ValueError(f'{dataset}: incomplete release component accounting')
    compact_dir = run / 'matched-codec-confirmation' / dataset / name / METHOD
    compact_meta = read_json(compact_dir / 'model.json')
    paper_files = [compact_meta['graph_input'], 'model.json']
    if compact_meta['readout_basis']:
        paper_files.append(compact_meta['readout_basis'])
    measured = sum((compact_dir / f).stat().st_size for f in paper_files) + sizes['decoder_bytes']
    if measured != int(paper['package_bytes']):
        raise ValueError(f'{dataset}: compact package bytes disagree with the paper measurement')
    return {'dataset': dataset, 'seed': SEED, 'package': f'packages/{dataset}', 'format_version': 2,
            'output_shape': [n, p], 'retained_shape': [m, k], 'basis_shape': basis_shape,
            'model_file_bytes': release_files, 'release_model_bytes': sizes['package_bytes'],
            'paper_compact_package_bytes': measured, 'node_id_file': 'node_ids.npy',
            'node_id_bytes': (target / 'node_ids.npy').stat().st_size,
            'node_ids_identity': bool(np.array_equal(ids, np.arange(n))),
            'model_sources': {f: path.relative_to(run).as_posix() for f, path in sources.items()},
            'row_source': row_source.relative_to(run).as_posix(), 'row_source_key': 'source_node_ids'}


def readme(packages):
    text = '''# 五张图的度加权 Galerkin 推理包

每张图取确认实验的第一个编码种子 3。使用 64 位 Python 3.10 或更新版本。

1. 解压并进入发布目录。

   ```sh
   python -m zipfile -e five-graph-quotients.zip five-graph-quotients
   cd five-graph-quotients
   ```

2. 安装 CPU 推理依赖。

   ```sh
   python -m pip install -r requirements.txt
   ```

3. 选择下表中的图目录，指定一个新的输出文件。以 Photo 为例。

   ```sh
   python -m graphcompress.quotient_inference packages/photo --view raw_sign --output photo-raw_sign.npy
   ```

`raw_sign` 在零跳、二跳、四跳上使用 0.1、0.4、0.5 的固定权重。还可以指定 `raw_sgc2` 或 `raw_sgc4`。清单决定默认的原属性列解码器。输出为按原属性列排列的 float32 数组。`node_ids.npy[i]` 给出输出第 i 行在原始数据中的节点行号，索引从零开始。每个目录都保存从本图确认记录提取的编号表。

| 图目录 | 输出节点 × 原属性 | 代表点 × 保留属性 | 论文紧凑包 B | 发布模型 B | 额外节点 ID B |
|---|---:|---:|---:|---:|---:|
'''
    for pkg in packages:
        n, p = pkg['output_shape']
        m, k = pkg['retained_shape']
        text += (f"| `{pkg['package']}` | {n:,} × {p:,} | {m:,} × {k:,} | {pkg['paper_compact_package_bytes']:,} "
                 f"| {pkg['release_model_bytes']:,} | {pkg['node_id_bytes']:,} |\n")
    return text + '''
两种模型字节数都计入商图、所需的拟合投影基和共享方向加四列的解码表。论文计入实验紧凑清单，发布模型计入独立 v2 清单。原始节点编号、共享推理源码、使用说明与外层 ZIP 单独计量。Coauthor 的投影基取自主确认实验评测的文件。`manifest.json` 给出逐文件字节和来源。ZIP 采用存储模式，各成员保持原始文件长度。输出数组在执行命令时生成。
'''


def check_archive(archive_file, stage, run, packages):
    with ZipFile(archive_file) as archive:
        expected = {p.relative_to(stage).as_posix(): p.stat().st_size for p in stage.rglob('*') if p.is_file()}
        actual = {entry.filename: entry.file_size for entry in archive.infolist()}
        if actual != expected or len(actual) != len(archive.infolist()):
            raise ValueError('ZIP member names or bytes differ from the staged release')
        if json.loads(archive.read('manifest.json'))['packages'] != packages:
            raise ValueError('packaged manifest differs from the validated model inventory')
        for pkg in packages:
            prefix = pkg['package'] + '/'
            meta = json.loads(archive.read(prefix + 'model.json'))
            if (meta['format_version'] != 2 or meta['attribute_decoder'].get('file') != DECODER
                    or meta['attribute_decoder'].get('required') is not True
                    or set(meta['component_files']) != set(pkg['model_sources'])):
                raise ValueError(f'{prefix}incomplete v2 decoder declaration')
            for filename, src in pkg['model_sources'].items():
                with archive.open(prefix + filename) as stored, (run / src).open('rb') as original:
                    while block := original.read(1 << 20):
                        if block != stored.read(len(block)):
                            raise ValueError(f'{prefix}{filename} differs from {src}')
                    if stored.read(1):
                        raise ValueError(f'{prefix}{filename} has extra bytes')
            ids = np.load(BytesIO(archive.read(prefix + 'node_ids.npy')), allow_pickle=False)
            with np.load(run / pkg['row_source'], allow_pickle=False) as rows:
                if not np.array_equal(ids, rows[pkg['row_source_key']]):
                    raise ValueError(f'{prefix}node IDs differ from the source graph rows')
        return archive_file.stat().st_size - sum(actual.values())


def build(run, output):
    if output.exists():
        raise FileExistsError(f'choose a new ZIP path: {output}')
    matched = read_json(run / 'matched-confirmation/manifest.json')
    if (matched['status'] != 'complete' or matched['evaluation_role'] != 'confirmation'
            or matched['arguments']['encoder_seeds'][0] != SEED
            or set(matched['arguments']['datasets']) != set(DATASETS)):
        raise ValueError('expected completed five-graph confirmation with seed 3 first')
    for folder in ('matched-codec-confirmation', 'attribute-confirmation', 'deployed-comparison'):
        if read_json(run / folder / 'manifest.json')['status'] != 'complete':
            raise ValueError(f'incomplete evidence: {folder}')
    with (run / 'deployed-comparison/conditions.csv').open(encoding='utf-8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if int(r['seed']) == SEED and r['method'] == METHOD
                and r['decoder'] == 'shared_plus_four']
    paper = {r['dataset']: r for r in rows}
    if len(rows) != len(DATASETS) or set(paper) != set(DATASETS):
        raise ValueError('incomplete measured package grid for the release')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.quotient-release-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'contents'
        packages = [stage_dataset(run, stage, ds, paper[ds]) for ds in DATASETS]
        code_dir = stage / 'graphcompress'
        code_dir.mkdir()
        source_dir = Path(__file__).resolve().parents[1] / 'graphcompress'
        for module in RUNTIME:
            link_or_copy(source_dir / (module + '.py'), code_dir / (module + '.py'))
        (stage / 'requirements.txt').write_bytes(REQUIREMENTS.encode())
        (stage / 'README.md').write_bytes(readme(packages).encode('utf-8'))
        totals = {'release_model_bytes': sum(p['release_model_bytes'] for p in packages),
                  'extra_node_id_bytes': sum(p['node_id_bytes'] for p in packages),
                  'cpu_source_bytes': sum(p.stat().st_size for p in code_dir.iterdir()),
                  'readme_and_requirements_bytes': sum((stage / name).stat().st_size for name in ('README.md', 'requirements.txt'))}
        manifest = {'format': 'five-graph-quotient-release-v1', 'seed': SEED, 'runtime': 'Python 3.10+, NumPy, SciPy',
                    'stored_members': True, 'packages': packages, 'bytes_excluding_manifest_and_zip_headers': totals.copy()}
        manifest_path = stage / 'manifest.json'
        manifest_path.write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
        archive_file = Path(temporary) / 'release.zip'
        with ZipFile(archive_file, 'w') as archive:
            for path in sorted(p for p in stage.rglob('*') if p.is_file()):
                # ZIP_STORED, a fixed timestamp and a stable member order keep the outer packaging reproducible.
                info = ZipInfo(path.relative_to(stage).as_posix())
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                with path.open('rb') as src, archive.open(info, 'w') as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
        totals['manifest_bytes'] = manifest_path.stat().st_size
        totals['zip_header_and_directory_bytes'] = check_archive(archive_file, stage, run, packages)
        zip_bytes = archive_file.stat().st_size
        if sum(totals.values()) != zip_bytes:
            raise ValueError('model, node ID, runtime and container byte totals do not reconcile')
        if os.name == 'nt':
            archive_file.rename(output)
        else:
            os.link(archive_file, output)
    return {'output': str(output), 'zip_bytes': zip_bytes, **totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/paper-fivegraph-v11'))
    parser.add_argument('--output', type=Path, help='new ZIP path; defaults to the release directory under --run')
    args = parser.parse_args()
    output = args.output or args.run / 'release/five-graph-quotients.zip'
    print(json.dumps(build(args.run, output), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
