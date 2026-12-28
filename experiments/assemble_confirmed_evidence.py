"""Build paper tables from completed, seed-matched five-graph measurements."""

import argparse
import csv
import json
import os
from urllib.parse import quote
from zipfile import ZipFile
from pathlib import Path
from statistics import mean

from .representation_plan import DATASETS
from .run_matched_galerkin import _write_csv


NAMES = {'photo': 'Photo', 'wikics': 'WikiCS', 'computers': 'Computers',
         'coauthor-cs': 'Coauthor-CS', 'coauthor-physics': 'Coauthor-Physics'}
SEEDS = (3, 4, 5)
FULL, ANCHOR, QSH, DEG = ('full_graph_reference', 'project_two_anchor', 'mean_qsh', 'degree_galerkin')
LOCAL = 'shared_plus_four'


def read_csv(file):
    with file.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def js(file):
    return json.loads(file.read_text(encoding='utf-8'))


def unique(rows, **criteria):
    selected = [r for r in rows if all(str(r[k]) == str(v) for k, v in criteria.items())]
    if len(selected) != 1:
        raise ValueError(f'expected one row for {criteria}, got {len(selected)}')
    return selected[0]


def chart_results(output, by_graph, observations):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    datasets = [row['dataset'] for row in by_graph]
    fig, (partition, recovery, size) = plt.subplots(
        1, 3, figsize=(12.2, 3.8), sharey=True, layout='constrained',
        gridspec_kw={'width_ratios': (1.2, 1.25, 1)},
    )
    panels = [
        (partition, [('heavy_edge_local', 'Heavy-edge partition', '#687582', 'o'),
                     ('partition_project_local', 'Project partition', '#00796B', 's')]),
        (recovery, [('degree_zero', 'Zero extension', '#687582', 'o'),
                    ('degree_shared', 'Shared direction', '#AB5618', '^'),
                    ('degree_local', 'Shared + up to 4 columns', '#00796B', 's')]),
    ]
    for ax, series in panels:
        for y, row in enumerate(by_graph):
            seeds = [v for v in observations if v['dataset'] == row['dataset']]
            ax.hlines(y, row[series[-1][0]], row[series[0][0]], color='.78', lw=1, zorder=0)
            for i, (key, label, color, marker) in enumerate(series):
                offset = y + (i - (len(series) - 1) / 2) * .14
                values = [v[key] for v in seeds]
                ax.hlines(offset, min(values), max(values), color=color, lw=1.6)
                ax.scatter(row[key], offset, s=26, color=color, marker=marker,
                           label=label if y == 0 else None, zorder=3)
        ax.set(xlabel='Mixed propagation RRMSE', xlim=(0, None))
        ax.legend(loc='upper left', bbox_to_anchor=(0, -.20), frameon=False, fontsize=8)
    partition.set(yticks=range(len(datasets)), yticklabels=[NAMES[k] for k in datasets],
                  title='A   Matched partitions')
    partition.invert_yaxis()
    recovery.set_title('B   Attribute recovery')
    for y, row in enumerate(by_graph):
        values = [v['package_ratio'] for v in observations if v['dataset'] == row['dataset']]
        size.hlines(y, min(values), max(values), color='#405E9F', lw=2)
        size.scatter(row['package_ratio'], y, color='#405E9F', s=26)
    size.axvline(1., ls='--', color='.45', lw=1)
    size.set(xlabel='Fitted package / compact full graph', title='C   Stored bytes',
             xlim=(0, max(1.06, max(q['package_ratio'] for q in observations) * 1.08)))
    size.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax in (partition, recovery, size):
        ax.grid(axis='x', color='.89', lw=.6)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(output/'fidelity_storage.pdf', bbox_inches='tight')
    fig.savefig(output/'fidelity_storage.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('runs/paper-fivegraph-v11'))
    p.add_argument('--development', type=Path, default=Path('runs/paper-fivegraph-v10'))
    p.add_argument('--output', type=Path, help='defaults to the paper directory under --run')
    args = p.parse_args()
    r, d = args.run, args.development
    if args.output is None:
        args.output = r / 'paper'
    for folder in (r/'deployed-comparison', r/'attribute-confirmation', r/'matched-confirmation',
                   r/'matched-codec-confirmation', r/'external-confirmation', r/'multiscale-confirmation',
                   r/'external-ridge-confirmation', r/'external-geometry', r/'matched-width-ridge', r/'decoder-transfer-audit', d/'decoder-rate-sensitivity',
                   d/'matched-anchor-objectives-exploratory'):
        if js(folder/'manifest.json')['status'] != 'complete':
            raise ValueError(f'run is incomplete: {folder}')
    args.output.mkdir(parents=True, exist_ok=True)
    dep = read_csv(r/'deployed-comparison/conditions.csv')
    attrs = read_csv(r/'attribute-confirmation/conditions.csv')
    full_sizes = read_csv(r/'matched-codec-confirmation/full_reference_encodings.csv')
    codec_sizes = read_csv(r/'matched-codec-confirmation/sizes.csv')
    costs = read_csv(r/'deployed-comparison/efficiency.csv')
    class_rows = read_csv(r/'matched-confirmation/classification.csv') + read_csv(r/'external-confirmation/classification.csv')
    expected_masks = {str(i): seed for i, seed in enumerate(range(30, 40))}
    for name in ('external-confirmation', 'external-ridge-confirmation'):
        audit = js(r/name/'paired_project_mask_audit.json')
        if (set(audit['datasets']) != set(DATASETS) or set(audit['encoder_seeds']) != set(SEEDS)
                or any(audit['split_seeds_by_graph'].get(g) != expected_masks for g in DATASETS)):
            raise ValueError('external pair audit has a different graph, seed or split grid')
    main_scores, geometry, storage = [], [], []
    peer_geometry = r/'external-geometry/tables'
    for dataset in DATASETS:
        for method in (FULL, ANCHOR, QSH, DEG, 'dgi', 'hpool-local', 'gcn'):
            grid = [row for row in class_rows if row['method'] == method and row['dataset'] == dataset]
            if (len(grid) != 30 or {(int(row['seed']), int(row['split_seed'])) for row in grid}
                    != {(s, split) for s in SEEDS for split in range(30,40)}):
                raise ValueError(f'incomplete classification grid on {dataset}/{method}')
            a = {'dataset': dataset, 'method': method}
            for metric in ('test_accuracy', 'test_macro_f1'):
                per_seed = [mean(float(row[metric]) for row in grid if int(row['seed']) == s) for s in SEEDS]
                a[metric] = mean(per_seed)
                a[metric + '_min_seed_mean'], a[metric + '_max_seed_mean'] = min(per_seed), max(per_seed)
            main_scores.append(a)
        for study, peerfile, metrics in (('clustering','table5_clustering.csv', ('nmi','homogeneity')),
                                        ('retrieval','table6_retrieval.csv', ('sim_at_5','sim_at_10'))):
            native = read_csv(r/'matched-confirmation'/f'{study}.csv')
            peers = read_csv(peer_geometry/peerfile)
            for method in (FULL, ANCHOR, QSH, DEG, 'dgi', 'hpool-local'):
                for metric in metrics:
                    values = [(float(unique(native, dataset=dataset, seed=seed, method=method)[metric])
                               if method not in ('dgi','hpool-local') else
                               float(unique(peers, dataset=dataset, seed=seed, method=method, variant='default', metric=metric)['value']))
                              for seed in SEEDS]
                    geometry.append(dict(dataset=dataset, method=method, metric=metric,
                                         mean=mean(values), min_seed=min(values), max_seed=max(values)))
        for seed in SEEDS:
            cut = js(r/'budget-adaptive'/dataset/f'seed-{seed}'/'budget-adaptive/candidates.json')
            graph = js(r/'matched-confirmation'/dataset/'graph.json')
            chosen = cut['candidates'][cut['selected_index']]
            ref_sizes = [unique(full_sizes, dataset=dataset, seed=seed, full_reference_codec=s)
                         for s in ('degree_quotient_v2','comparison_quotient_v1')]
            def entry(method, mode):
                return unique(dep, dataset=dataset, seed=seed, method=method, decoder=mode)
            def err(method, mode, metric='raw_sign'):
                return float(entry(method, mode)[metric])
            new = entry(DEG, LOCAL)
            package_bytes = int(new['package_bytes'])
            byte_info = unique(codec_sizes, dataset=dataset, seed=seed, method=DEG)
            decoder_bytes = int(new['decoder_bytes'])
            attr_check = unique(attrs, dataset=dataset, seed=seed, strategy='project', decoder=LOCAL)
            if abs(float(attr_check['raw_sign']) - err(DEG,LOCAL)) > 2e-5:
                raise ValueError(f'independently saved evaluation inputs differ on {dataset}/{seed}')
            best_full = min(int(ref['package_bytes']) for ref in ref_sizes)
            best_input = min(int(ref['graph_bytes']) for ref in ref_sizes)
            feedback = cut['feedback_selection']
            if feedback['selected_candidate_index'] != cut['selected_index']:
                raise ValueError(f'inconsistent final budget on {dataset}/{seed}')
            stats = dict(dataset=dataset, seed=seed, selected_index=cut['selected_index'], budget_seconds=cut['seconds'],
                         source_nodes=graph['nodes'], representatives=chosen['node_count'], source_columns=graph['features'],
                         retained_columns=chosen['column_count'], node_fraction=chosen['node_count']/graph['nodes'],
                         column_fraction=chosen['column_count']/graph['features'],
                         feedback_selected=bool(feedback['selected_from_refinement']),
                         budget_parent_bytes=feedback['parent_total_input_file_bytes'],
                         budget_selected_bytes=chosen['actual_total_input_file_bytes'],
                         feedback_byte_reduction=(1 - chosen['actual_total_input_file_bytes'] /
                                                  feedback['parent_total_input_file_bytes']),
                         selected_contrast_weight=chosen['contrast_strength'],
                         partition_project_local=float(attr_check['raw_sign']),
                         quotient_build_seconds=float(attr_check['compile_and_save_seconds']),
                         decoder_fit_seconds=float(attr_check['decoder_fit_both_modes_seconds']),
                         anchor_zero=err(ANCHOR,'zero'), qsh_zero=err(QSH,'zero'),
                         relative_reduction_from_anchor_zero=1-err(DEG,'zero')/err(ANCHOR,'zero'),
                         degree_zero=err(DEG,'zero'), degree_shared=err(DEG,'shared_direction'), degree_local=err(DEG,LOCAL),
                         anchor_local=err(ANCHOR,LOCAL), qsh_local=err(QSH,LOCAL), degree_local_sgc2=err(DEG,LOCAL,'raw_sgc2'),
                         degree_local_sgc4=err(DEG,LOCAL,'raw_sgc4'), relative_reduction_from_degree_zero=1-err(DEG,LOCAL)/err(DEG,'zero'),
                         input_with_decoder=int(byte_info['matched_graph_bytes'])+decoder_bytes,
                         decoder_bytes=decoder_bytes, package_bytes=package_bytes, best_full_input_bytes=best_input,
                         best_full_package_bytes=best_full, input_ratio=(int(byte_info['matched_graph_bytes'])+decoder_bytes)/best_input,
                         package_ratio=package_bytes/best_full, package_ratio_to_full_degree_codec=package_bytes/int(ref_sizes[0]['package_bytes']))
            for strategy in ('random_connected', 'heavy_edge', 'random_columns'):
                alternative = unique(attrs, dataset=dataset, seed=seed, strategy=strategy, decoder=LOCAL)
                stats[strategy + '_local'] = float(alternative['raw_sign'])
                stats['package_ratio_to_' + strategy] = int(attr_check['fitted_package_bytes']) / int(alternative['fitted_package_bytes'])
                stats['error_reduction_vs_' + strategy] = 1. - float(attr_check['raw_sign']) / float(alternative['raw_sign'])
            for method, prefix in ((FULL,'full'),(DEG,'degree')):
                cost = unique(costs, dataset=dataset, seed=seed, method=method)
                stats[prefix + '_load_seconds'] = float(cost['load_seconds'])
                stats[prefix + '_warm_seconds'] = float(cost['warm_total_seconds'])
                stats[prefix + '_peak_process_mib'] = int(cost['peak_process_rss_bytes']) / 2**20
            storage.append(stats)
    _write_csv(args.output/'classification.csv', main_scores)
    _write_csv(args.output/'geometry.csv', geometry)
    _write_csv(args.output/'seed_outcomes.csv', storage)
    by_graph = []
    for dataset in DATASETS:
        group = [x for x in storage if x['dataset'] == dataset]
        row = {'dataset':dataset}
        for key in group[0]:
            if key in ('dataset', 'selected_index', 'seed'):
                continue
            values = [item[key] for item in group]
            row[key] = mean(values)
            if key in ('degree_zero','degree_local','package_ratio','relative_reduction_from_degree_zero',
                        'error_reduction_vs_heavy_edge'):
                row['min_' + key], row['max_' + key] = min(values), max(values)
        by_graph.append(row)
    _write_csv(args.output/'five_graph_outcomes.csv', by_graph)
    lines = ['# 五图七类实验结果', '',
             '开发使用编码种子 0–2 和划分种子 20–29。确认使用编码种子 3–5 和划分种子 30–39。每类训练 20 个节点、验证 30 个，其余为测试节点。WikiCS 使用自定义分层划分。编码器只使用本图拓扑与属性，五图分别拟合。除另有标注，分类先平均同一编码种子的十个划分，再等权平均三个编码种子。十次重划分共享许多测试节点，15 组观测来自五张已知图。以下报告传导实验的描述性差异。', '',
             '## 联合预算实际保留了多少节点和属性', '',
             '预算只读取拓扑和属性。按旧双锚的三种读出误差上限 0.35 筛选候选，再对初选方案尝试一次结构与属性反馈，按相同规则重新验收。新商图固定使用这一切分。反馈采纳次数表示精炼方案在原预算准则下胜出。', '',
             '| 数据集 | 代表数 / 原节点数 | 保留列 / 原列数 | 选中压缩预算 | 采纳反馈精炼 |',
             '|---|---:|---:|---:|---:|']
    def observed_range(group, key):
        values = [s[key] for s in group]
        return str(min(values)) if min(values) == max(values) else f'{min(values)}–{max(values)}'

    for q in by_graph:
        group = [s for s in storage if s['dataset'] == q['dataset']]
        chosen_count = sum(s['selected_index'] != 0 for s in group)
        accepted_count = sum(s['feedback_selected'] for s in group)
        lines.append(f"| {NAMES[q['dataset']]} | {observed_range(group, 'representatives')} / {q['source_nodes']} | {observed_range(group, 'retained_columns')} / {q['source_columns']} | {chosen_count}/{len(group)} | {accepted_count}/{len(group)} |")
    accepted = sum(s['feedback_selected'] for s in storage)
    shrink = [q['feedback_byte_reduction'] for q in by_graph]
    original_edges = sum(s['selected_contrast_weight'] == 0 for s in storage)
    lines += ['', f'反馈在 {accepted}/{len(storage)} 个配对中被采纳。相对反馈前的初选包，按旧双锚实际输入字节计算，三种子均值的逐图降幅为 {min(shrink):.3%}–{max(shrink):.3%}。旧预算中对比调权强度为零的最终方案有 {original_edges}/{len(storage)} 个。部署商图从原始单位边权重新汇总流量。', '',
             '## 算子与属性解码的消融', '',
             '![同规模分区、属性恢复及完整包体积，点为三种子均值，误差线为种子范围](fidelity_storage.png)', '',
             '[矢量图 PDF](fidelity_storage.pdf) · [逐图均值](five_graph_outcomes.csv) · [逐种子数值](seed_outcomes.csv)', '',
             '预先指定的主对照冻结代表分区与属性列，比较度加权 Galerkin 和旧双锚在遗漏列补零时的表现。误差为输出与全图参照之差的 Frobenius 范数除以参照范数，越低越好。混合读出权重为零跳 0.1、二跳 0.4、四跳 0.5。两个 Coauthor 图的参照将全图截断 SVD 读出回投至词表，其余三图直接使用全图原属性扩散。', '',
             '| 数据集 | 旧双锚补零 | Galerkin 补零 | 仅共享方向 | 共享方向加四列 | 相对补零降幅 | 解码表 KiB | 完整包 / 紧凑全图 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for q in by_graph:
        lines.append(f"| {NAMES[q['dataset']]} | {q['anchor_zero']:.4f} | {q['degree_zero']:.4f} | {q['degree_shared']:.4f} | {q['degree_local']:.4f} | {q['relative_reduction_from_degree_zero']:.1%} | {q['decoder_bytes']/1024:.1f} | {q['package_ratio']:.1%} |")
    cs = unique(by_graph, dataset='coauthor-cs')
    physics = unique(by_graph, dataset='coauthor-physics')
    worst_final = max(max(s[key] for key in ('degree_local','degree_local_sgc2','degree_local_sgc4')) for s in storage)
    lines += ['', '体积分母逐种子取两套能无损存储同一全图的编码中较小的完整包。分子包括图、节点到商图的映射、保留列、所需的 SVD 基、元数据和解码表。分类头、外部数据集 ID 对照、运行代码与输出矩阵另计。两种全图参照使用相同开销口径。', '',
             f"剔除拟合基与元数据，只计图输入和属性解码表时，Coauthor-CS 与 Physics 分别占相应紧凑全图输入的 {cs['input_ratio']:.1%}、{physics['input_ratio']:.1%}。两个宽词表图的部署体积节省主要来自保留列较少，使已拟合投影基变窄。", '',
             f'在 15 份选定的部署包上，二跳、四跳和混合读出的 45 个相对误差最大为 {worst_final:.4f}。预算原先使用旧双锚判据筛选，本项复核衡量最终商图与列恢复组合的实际误差。[逐种子误差与字节](seed_outcomes.csv)', '',
             '## 同规模分区与属性选择', '',
             '前三项将同一解码表交给不同商图。项目分区同时利用拓扑和无标签属性，随机连通与重边只用拓扑，并沿用项目保留的列。归一化重边按原边权除以两端度数乘积的平方根排序，依次收缩相邻区域。随机列保留项目分区和相同列数，按相同步骤重拟合解码表。表内为混合读出误差。', '',
             '| 数据集 | 旧双锚 | 均值 QSH | 项目 Galerkin | 随机连通合并 | 归一化重边 | 随机列 |', '|---|---:|---:|---:|---:|---:|---:|']
    for q in by_graph:
        seq = ['anchor_local','qsh_local','degree_local','random_connected_local','heavy_edge_local','random_columns_local']
        lines.append('| '+NAMES[q['dataset']]+' | '+' | '.join(f'{q[k]:.4f}' for k in seq)+' |')
    lines += ['', '下表以相同代表数、相同保留列以及同一商图编码测量项目分区相对归一化重边分区的差别。每图先计算同种子之比，再取均值。', '',
              '| 数据集 | 相对重边的混合误差降幅 | 三个种子的降幅范围 | 完整包 / 重边包 |', '|---|---:|---:|---:|']
    for q in by_graph:
        lines.append(f"| {NAMES[q['dataset']]} | {q['error_reduction_vs_heavy_edge']:.1%} | {q['min_error_reduction_vs_heavy_edge']:.1%}–{q['max_error_reduction_vs_heavy_edge']:.1%} | {q['package_ratio_to_heavy_edge']:.1%} |")
    column_wins = sum(q['error_reduction_vs_random_columns'] > 0. for q in storage)
    lines += ['', f'同分区以项目选列替换随机等量选列，在 {column_wins}/{len(storage)} 个配对中降低混合传播误差。分区的实际字节仍随商图边数、属性分布和映射编码变化。', '',
             '## 节点分类', '', '每格依次给出准确率和宏 F1（%）。冻结扩散、DGI 和 HPoolGCL 本地适配（HPool-local）使用相同的 300 轮 Adam 线性分类头和验证集先验校准。项目保留原生表示宽度，两个无监督外部方法为 128 维，监督 GCN 端到端拟合。分类、聚类和检索都使用提升回原节点的潜在表示，遗漏列解码表仅参加原词表恢复。HPool-local 每层最多采 256 个负节点，固定训练 100 轮。[本地实现与原论文协议差异](../external-confirmation/comparison_protocol.md)', '',
             '| 数据集 | Galerkin | 全图扩散 | 旧双锚 | 均值 QSH | DGI | HPool-local | 监督 GCN |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    classification_order = (DEG, FULL, ANCHOR, QSH, 'dgi', 'hpool-local', 'gcn')
    for dataset in (*DATASETS, 'five_graph_mean'):
        row = []
        for method in classification_order:
            group = [v for v in main_scores if v['method'] == method and
                     (v['dataset'] == dataset or dataset == 'five_graph_mean')]
            acc = 100 * mean(v['test_accuracy'] for v in group)
            f1 = 100 * mean(v['test_macro_f1'] for v in group)
            row.append(f'{acc:.2f} / {f1:.2f}')
        lines.append('| '+NAMES.get(dataset,'五图等权')+' | '+' | '.join(row)+' |')
    peer_accuracy = read_csv(r/'external-confirmation/highest_external_accuracy_by_graph.csv')
    external_best = [unique(peer_accuracy, dataset=g, method=DEG) for g in DATASETS]
    deltas = [float(row['accuracy_difference']) for row in external_best]
    peer_names = {'gcn':'监督 GCN', 'dgi':'DGI', 'hpool-local':'HPool-local'}
    peers = '、'.join(dict.fromkeys(peer_names[row['baseline']] for row in external_best))
    named_deltas = '、'.join(f"{NAMES[g]} {100 * delta:+.2f}" for g, delta in zip(DATASETS, deltas))
    lines += ['', f'按各图平均准确率取最高外部参照（本次为{peers}），Galerkin 的配对差依次为 {named_deltas} 个百分点，五图等权为 {100 * mean(deltas):+.2f} 个百分点。[逐图配对与胜负](../external-confirmation/highest_external_accuracy_by_graph.csv)', '',
             '多尺度消融先按行归一化每一跳，再比较固定加权、等权和深度拼接，三者共用只拟合训练标签的岭分类器（惩罚 0.1）。[多尺度配对差](../multiscale-confirmation/paired_summary.csv) · [原生宽度同分类头的外部配对](../external-ridge-confirmation/paired_project_summary.csv)', '',
             '## 聚类与检索', '', '每格依次为 NMI、同质性、Sim@5、Sim@10。各图使用原类别数运行十次单起点 K-means。检索采用精确余弦最近邻，剔除查询节点，对边界并列取均匀破平局的期望。', '',
             '| 数据集 | Galerkin | 全图扩散 | DGI | HPool-local |', '|---|---:|---:|---:|---:|']
    for dataset in DATASETS:
        vals = []
        for method in (DEG,FULL,'dgi','hpool-local'):
            vals.append(' / '.join(f"{unique(geometry,dataset=dataset,method=method,metric=k)['mean']:.3f}" for k in ('nmi','homogeneity','sim_at_5','sim_at_10')))
        lines.append('| '+NAMES[dataset]+' | '+' | '.join(vals)+' |')
    paired_geometry = read_csv(peer_geometry/'paired_summary.csv')
    for peer, label, metrics in [('hpool-local', 'HPool-local', ('nmi', 'homogeneity')),
                                 ('dgi', 'DGI', ('sim_at_5', 'sim_at_10'))]:
        metric_names = dict(nmi='NMI', homogeneity='同质性', sim_at_5='Sim@5', sim_at_10='Sim@10')
        comparisons = []
        for metric in metrics:
            differences = [float(unique(paired_geometry, dataset=g, left_method=DEG,
                                        right_method=peer, metric=metric)['mean']) for g in DATASETS]
            comparisons.append(f'{metric_names[metric]} 在 {sum(v > 0 for v in differences)}/5 张图上提高，五图等权差为 {mean(differences):+.3f}')
        lines += ['', f'相对 {label}，' + '。'.join(comparisons) + '。']
    lines += ['', '这两项任务使用各方法的原生表示宽度。分数取值为 0–1。[全部外部几何配对](../external-geometry/tables/paired_summary.csv)', '',
             '## 联合预算的敏感性', '', '每档使用相同开发种子 0–2。三档同时改变节点和属性保留率，每格为采用四列解码后的混合传播误差。结果反映两个预算一起收紧时的变化。', '',
             '| 数据集 | 留 95% 节点、95% 列 | 留 80% 节点、75% 列 | 留 65% 节点、60% 列 |', '|---|---:|---:|---:|']
    rates = read_csv(d/'decoder-rate-sensitivity/conditions.csv')
    for dataset in DATASETS:
        values = [mean(float(unique(rates, dataset=dataset, seed=seed, cut=cut, decoder=LOCAL)['raw_sign']) for seed in range(3)) for cut in ('n95c95','n80c75','n65c60')]
        lines.append('| '+NAMES[dataset]+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines += ['', '## 运行代价', '',
             '以下记录分别来自预算筛选、冻结商图构造与保存、零跳解码器拟合以及包加载。四列模型和共享方向模型在同一次拟合中生成。各项单独计时。', '',
             '| 数据集 | 预算筛选秒 | 商图构造与保存秒 | 两个解码器拟合秒 | 项目包加载秒 | 全图包加载秒 |', '|---|---:|---:|---:|---:|---:|']
    for q in by_graph:
        lines.append(f"| {NAMES[q['dataset']]} | {q['budget_seconds']:.1f} | {q['quotient_build_seconds']:.2f} | {q['decoder_fit_seconds']:.2f} | {q['degree_load_seconds']:.3f} | {q['full_load_seconds']:.3f} |")
    lines += ['', '热时延计入加载后的三种传播视图，以及对混合读出全词表输出的逐块解码和求和。每个方法和种子在独立 CPU 进程使用两个线程，预热一次，取三次计时的中位数，再对种子平均。落盘写出另有开销。全图计时采用整数流编码，体积对照取两种编码中较小者。峰值为含解释器和库的进程峰值工作集。', '',
             '| 数据集 | 项目热读出秒 | 全图热读出秒 | 项目峰值 MiB | 全图峰值 MiB |', '|---|---:|---:|---:|---:|']
    for q in by_graph:
        lines.append(f"| {NAMES[q['dataset']]} | {q['degree_warm_seconds']:.3f} | {q['full_warm_seconds']:.3f} | {q['degree_peak_process_mib']:.0f} | {q['full_peak_process_mib']:.0f} |")
    warm_wins = sum(q['degree_warm_seconds'] < q['full_warm_seconds'] for q in storage)
    memory_wins = [NAMES[q['dataset']] for q in by_graph if q['degree_peak_process_mib'] < q['full_peak_process_mib']]
    gpu_costs = read_csv(peer_geometry/'tableA1_efficiency_summary.csv')
    gpu = js(r/'external-geometry/manifest.json')['gpu']
    lines += ['', f'项目包热读出用时在 {warm_wins}/{len(storage)} 个配对中低于全图。图均峰值内存较低的图为 {"、".join(memory_wins) or "零张"}。并发作业会影响单机计时。', '',
             f'DGI 和 HPool-local 在 {gpu} 上各训练 100 轮。下表为跳过首轮后的平均每轮时间与 PyTorch 训练峰值已分配显存，对三个种子等权。', '',
             '| 数据集 | DGI 毫秒/轮 | HPool-local 毫秒/轮 | DGI 显存 MiB | HPool-local 显存 MiB |', '|---|---:|---:|---:|---:|']
    for dataset in DATASETS:
        values = [float(unique(gpu_costs, dataset=dataset, method=method, variant='default', metric=metric)['mean']) * scale
                  for metric, scale in [('epoch_seconds', 1000), ('peak_cuda_allocated_bytes', 1 / 2**20)]
                  for method in ['dgi', 'hpool-local']]
        lines.append('| ' + NAMES[dataset] + ' | ' + ' | '.join(f'{v:.1f}' for v in values) + ' |')
    lines += ['', '项目 CPU 部署和外部 GPU 训练分别计量不同阶段。[外部逐种子训练时间与 GPU 显存](../external-geometry/tables/tableA1_efficiency.csv)', '',
             '## 原始记录', '', '- [相同掩码的项目与外部分类配对差](../external-confirmation/paired_project_summary.csv)',
             '- [三种算子共享解码表的逐种子结果](../deployed-comparison/conditions.csv)',
             '- [同规模池化与属性配对](../attribute-confirmation/paired.csv)',
             '- [各方法原始文件字节及编码归因](../matched-codec-confirmation/paper_summary.csv)',
             '- [三档预算的全部正负结果](../../paper-fivegraph-v10/decoder-rate-sensitivity/conditions.csv)',
             '- [开发集三种锚点目标的配对结果](../../paper-fivegraph-v10/matched-anchor-objectives-exploratory/paired_summary.csv)',
             '- [外部方法逐种子聚类与检索对照](../external-geometry/tables/paired_differences.csv)']
    width = read_csv(r/'matched-width-ridge/paired_summary.csv')
    depth = unique(read_csv(r/'multiscale-confirmation/paired_summary.csv'), dataset='five_graph_mean',
                   representation=ANCHOR, fusion='depth_concatenation', reference_representation=ANCHOR,
                   reference_fusion='fixed_mixture', metric='test_accuracy')
    lines += ['', '## 128 维同宽同分类头（事后诊断）', '',
              '对同一批确认图与划分追加同宽诊断。全图和项目的原混合表示按图无标签拟合 128 维截断 SVD，与 DGI、HPool-local 的原生 128 维表示同样按行归一化，使用相同训练行的岭分类器。额外 SVD 耗时和基文件字节单列。表内为准确率，差值单位为百分点。[同宽实验记录](../matched-width-ridge/report.md)', '',
              '| 数据集 | Galerkin 准确率 | 相对 HPool-local | 相对 DGI | 相对同宽全图 |', '|---|---:|---:|---:|---:|']
    for dataset in (*DATASETS, 'five_graph_mean'):
        paired = [unique(width, dataset=dataset, method=DEG, reference_method=peer, metric='test_accuracy')
                  for peer in ('hpool-local','dgi',FULL)]
        scores = ' | '.join(f"{100 * float(row['mean_difference']):+.2f}" for row in paired)
        lines.append(f"| {NAMES.get(dataset,'五图等权')} | {float(paired[0]['mean_score']):.2%} | {scores} |")
    lines += ['', f"在预先指定的旧双锚读出消融中，将同一旧双锚表示的固定归一化混合改为深度拼接，五图等权准确率变化为 {100*float(depth['mean_difference']):+.2f} 个百分点，详细配对见[多尺度实验](../multiscale-confirmation/paired_summary.csv)。"]
    audit_rows = read_csv(r/'decoder-transfer-audit/conditions.csv')
    transfer = []
    for dataset in DATASETS:
        for mode in ('zero', 'shared_80pct', 'local_80pct', 'local_all'):
            observations = [unique(audit_rows,dataset=dataset,seed=seed,decoder=mode) for seed in SEEDS]
            transfer.append({'dataset':dataset, 'decoder':mode, **{k: mean(float(row[k]) for row in observations)
                for k in ('zero_hop_omitted_rrmse', 'one_hop', 'three_hop', 'highpass', 'centered_mix')}})
    _write_csv(args.output/'heldout_rows.csv', transfer)
    lines += ['', '## 留出节点与新读出（补充诊断）', '',
              '每份图随机保留 20% 节点用于检验列解码器，仅以其余 80% 节点零跳属性估计回归系数。下表每格为补零与四列解码的配对均值。零跳只评遗漏列，其他读出评全词表。扣平稳分量列对全图与商图都减去原图平方根度方向上的投影，再评留出节点。预算、图和 SVD 仍使用全图属性。', '',
              '| 数据集 | 零跳遗漏列 | 一跳 | 三跳 | 高通 I−S | 扣平稳分量的混合读出 |', '|---|---:|---:|---:|---:|---:|']
    for dataset in DATASETS:
        zero = unique(transfer, dataset=dataset, decoder='zero')
        fit = unique(transfer, dataset=dataset, decoder='local_80pct')
        lines.append('| '+NAMES[dataset]+' | '+' | '.join(f'{zero[k]:.3f} → {fit[k]:.3f}'
                     for k in ('zero_hop_omitted_rrmse','one_hop','three_hop','highpass','centered_mix'))+' |')
    physics = unique(transfer, dataset='coauthor-physics', decoder='local_80pct')
    zero = unique(transfer, dataset='coauthor-physics', decoder='zero')
    lines += ['', f"Physics 的留出节点零跳遗漏列误差从 {zero['zero_hop_omitted_rrmse']:.3f} 升至 {physics['zero_hop_omitted_rrmse']:.3f}。该图的主要收益来自分区。"]
    archive = r/'release/five-graph-quotients.zip'
    replay = r/'release/full_graph_replay.csv'
    if replay.is_file() and archive.is_file():
        with ZipFile(archive) as bundle:
            manifest = json.loads(bundle.read('manifest.json'))
        measurements = read_csv(replay)
        if len(measurements) != len(DATASETS):
            raise ValueError('expected one release replay per graph')
        nodes = sum(int(row['source_nodes']) for row in measurements)
        count = sum(int(row['scored_scalars']) for row in measurements)
        worst = max(float(row['absolute_difference']) for row in measurements)
        lines += ['', '## 五图 CPU 推理交付', '',
                  f'每张图取第一个确认种子 {SEEDS[0]}。发布 ZIP 共 {archive.stat().st_size:,} 字节，含五份模型、源节点编号、Python 推理代码和中文说明，解压后只依赖 NumPy 与 SciPy。', '',
                  '| 数据集 | 发布模型字节 | 另计源节点 ID 字节 | 全节点混合读出误差 |', '|---|---:|---:|---:|']
        for dataset in DATASETS:
            row = unique(measurements, dataset=dataset, seed=SEEDS[0], view='raw_sign')
            package = unique(manifest['packages'], dataset=dataset, seed=SEEDS[0])
            if (row['source_node_ids_match'] != 'True' or package['output_shape'] !=
                    [int(row['source_nodes']), int(row['source_features'])]):
                raise ValueError(f'deployed node IDs or shape differ on {dataset}')
            lines.append(f"| {NAMES[dataset]} | {package['release_model_bytes']:,} | {package['node_id_bytes']:,} | {float(row['release_rrmse']):.6f} |")
        lines += ['', f'用 ZIP 自带源码和模型重放 {nodes:,} 个原节点的 {count:,} 个传播输出值，以匹配的全图为参照重新评分。与归档确认表相比，逐图 RRMSE 的最大绝对差为 {worst:.2e}。发布清单显式列出必需的属性解码器，因此比论文紧凑清单略大。[五图发布包](../release/five-graph-quotients.zip) · [逐图重放结果](../release/full_graph_replay.csv)']
    chart_results(args.output, by_graph, storage)
    reductions = [q['relative_reduction_from_degree_zero'] for q in by_graph]
    seed_wins = sum(q['degree_local'] < q['degree_zero'] for q in storage)
    degree_seed_wins = sum(q['degree_zero'] < q['anchor_zero'] for q in storage)
    primary_reductions = [q['relative_reduction_from_anchor_zero'] for q in by_graph]
    common_wins = sum(q['degree_local'] < q['qsh_local'] for q in by_graph)
    compressed = sum(q['package_ratio'] < 1. for q in storage)
    best = sum(unique(main_scores,dataset=g,method=DEG)['test_accuracy'] >= max(
        unique(main_scores,dataset=g,method=m)['test_accuracy'] for m in (FULL, ANCHOR, QSH, 'dgi','hpool-local','gcn')) for g in DATASETS)
    heavy_wins = sum(q['error_reduction_vs_heavy_edge'] > 0. for q in storage)
    heavy_deltas = [q['error_reduction_vs_heavy_edge'] for q in by_graph]
    alternative = min(by_graph, key=lambda q: q['relative_reduction_from_degree_zero'])
    lines[2:2] = [
        f'预先指定的算子对照中，在相同分区、列和补零规则下，用度加权 Galerkin 替换旧双锚在 {degree_seed_wins}/{len(storage)} 个图与种子组合上降低了混合传播误差。每图平均相对降幅为 {min(primary_reductions):.1%}–{max(primary_reductions):.1%}。', '',
        f'固定每图代表数、保留属性列、商图算子构造规则和解码规则后，以项目分区替换归一化重边分区，在 {heavy_wins}/15 个图与种子组合中降低了混合传播误差。各图平均相对降幅为 {min(heavy_deltas):.1%} 至 {max(heavy_deltas):.1%}。', '',
        f'同分区、同选列下，零跳属性解码相对 Galerkin 补零在 {seed_wins}/15 个图与编码种子组合中降低了混合传播误差。五图中平均降幅最大为 {max(reductions):.1%}，最小为 {min(reductions):.1%}（{NAMES[alternative["dataset"]]}）。完整部署包计入映射、所需投影基和解码表后，在 {compressed}/{len(storage)} 个配对中小于两种紧凑全图编码中较小的一种。', '',
        f'三种商图共用解码表时，Galerkin 的混合传播误差在 {common_wins}/5 张图上低于均值 QSH。主分类表共列七种方法，Galerkin 的图平均准确率在 {best}/5 张图上最高。', '']

    # Keep links valid when the confirmation, development and paper directories are moved independently.
    def relative_folder(folder):
        try:
            target = Path(os.path.relpath(folder.resolve(), args.output.resolve()))
        except ValueError:  # Windows outputs on a different drive have no relative path.
            target = folder.resolve()
        return quote(target.as_posix(), safe='/:') + '/'

    report = '\n'.join(lines) + '\n'
    report = report.replace('](../../paper-fivegraph-v10/', '](@development@/').replace('](../', '](@confirmation@/')
    report = report.replace('@development@/', relative_folder(d)).replace('@confirmation@/', relative_folder(r))
    (args.output/'五图七类实验结果.md').write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
