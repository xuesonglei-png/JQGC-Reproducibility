"""Build a reviewable report without treating unfinished or superseded runs as data."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path('runs/real-supplement-20261215')
NAMES={'photo':'Photo','wikics':'WikiCS','computers':'Computers','coauthor-cs':'CS','coauthor-physics':'Physics'}

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def main():
    output=ROOT/'verified-report';output.mkdir(exist_ok=True)
    statuses=[]
    expected={'reference-baselines-supported20':700,'galerkin-pooling-reference20':100,
              'galerkin-single-factor':225,'extended-neural-reference20':400,'geometry-local':90,
              'ssge-reference20':100}
    for dataset in NAMES:expected[f'walks-{dataset}-reference20-v2']=40
    for name,total in expected.items():
        path=ROOT/name/'manifest.json'
        if not path.exists():continue
        m=json.loads(path.read_text(encoding='utf-8'))
        n=len(m.get('completed_graph_seeds',m.get('completed',[])))
        if name=='reference-baselines-supported20':
            n=sum(1 for _ in (ROOT/name).glob('*/seed-*/*/fit.json'))
        statuses.append({'run':name,'status':m['status'],'completed':n,'expected':total,'error':m.get('error','')})
    write_csv(output/'run_status.csv',statuses)

    raw=[]
    roots=['reference-baselines-supported20','extended-neural-reference20','ssge-reference20']+[f'walks-{d}-reference20-v2' for d in NAMES]
    for name in roots:
        path=ROOT/name/'tables/table4_classification.csv'
        if path.exists():
            for r in csv.DictReader(path.open(encoding='utf-8-sig')):
                raw.append({**r,'run':name})
    write_csv(output/'classification_raw.csv',raw)
    groups={}
    for r in raw:
        groups.setdefault((r['dataset'],r['method'],r['metric']),[]).append(float(r['value']))
    summary=[{'dataset':d,'method':m,'metric':metric,'repeats':len(v),'mean':mean(v),
        'sample_sd':stdev(v) if len(v)>1 else None} for (d,m,metric),v in groups.items()]
    write_csv(output/'classification_summary.csv',summary)

    sensitivity=[]
    for p in (ROOT/'galerkin-single-factor').glob('*/seed-*/*/result.json'):
        r=json.loads(p.read_text(encoding='utf-8'))
        sensitivity.append({k:r[k] for k in ['dataset','seed','factor','value','test_accuracy','test_macro_f1',
                                             'rrmse_fixed_full_raw_sign','representatives','columns','total_seconds']})
    write_csv(output/'single_factor_raw.csv',sensitivity)
    sensitivity_summary=[]
    for factor in dict.fromkeys(r['factor'] for r in sensitivity):
      for dataset in NAMES:
        for value in sorted({r['value'] for r in sensitivity if r['factor']==factor}):
          group=[r for r in sensitivity if r['factor']==factor and r['dataset']==dataset and r['value']==value]
          if not group:continue
          row={'factor':factor,'dataset':dataset,'value':value,'seeds':len(group)}
          for metric in ['test_accuracy','rrmse_fixed_full_raw_sign']:
            vals=[r[metric] for r in group];row[metric]=mean(vals);row[metric+'_sd']=stdev(vals) if len(vals)>1 else float('nan')
          sensitivity_summary.append(row)
      for metric in ['test_accuracy','rrmse_fixed_full_raw_sign']:
        fig,ax=plt.subplots(figsize=(7.1,4.2),layout='constrained')
        for dataset in NAMES:
          rows=sorted([r for r in sensitivity_summary if r['factor']==factor and r['dataset']==dataset],key=lambda r:r['value'])
          if rows:ax.errorbar([r['value'] for r in rows],[r[metric] for r in rows],
              yerr=[r[metric+'_sd'] for r in rows],marker='o',capsize=3,label=NAMES[dataset])
        state=next((r['status'] for r in statuses if r['run']=='galerkin-single-factor'),'not-started')
        ax.set(xlabel=factor.replace('_',' '),ylabel='Test accuracy' if metric=='test_accuracy' else 'RRMSE to fixed full raw_SIGN',
               title='Complete measurements' if state=='complete' else 'Partial measurements - run in progress')
        ax.grid(alpha=.2);ax.legend(frameon=False,ncols=2)
        fig.savefig(output/f'{factor}_{metric}.png',dpi=180);plt.close(fig)
    write_csv(output/'single_factor_summary.csv',sensitivity_summary)

    lines=['# 真实补测运行记录','',
      '此目录只汇总修正后的 Galerkin 实验与可追溯本地基线。所有数字来自训练/计算输出；没有填补尚未完成的单元格。',
      '', '## 实验状态','', '|运行|状态|完成 / 计划|','|---|---|---|']
    for r in statuses:lines.append(f'|{r["run"]}|{r["status"]}|{r["completed"]} / {r["expected"]}|')
    lines+=['','## 协议与解释边界','',
      '- 表10：度质量 Galerkin 传播；每种中心选择策略均保存商图、投影基与共享属性解码器。分类使用与原论文主分类实验相同的原生保留属性/SVD坐标。',
      '- 五种池化器是项目本地实现；MVPool 是注意力融合近似，不能标成原作者完整复现。',
      '- 参考分类：重复种子 0–19；非 Wiki 图按类分层 10%/10%/80%；WikiCS 使用相应官方划分。',
      '- BGRL/CCA-SSG/GAT/GraphSAGE 是记录了配置的本地适配；BGRL 使用 1000 轮预算，原作者示例默认 10000 轮。因此不宣称复现参考论文已发表分数。',
      '- 单因素：3 个编码种子；节点率、属性率、草图宽度固定其他配置，传播误差始终相对同一个完整图 raw_SIGN。视图数实际改变部署混合，候选对比强度实际重跑预算选择器。',
      '- 多任务并行期间的耗时只作运行诊断，不可填充独占 GPU 效率对照表。',
      '- `pooling-compatibility-reference20` 和 `single-factor-sensitivity-v2` 使用旧双锚实现，已撤销填表资格。对应图13只是改变平均误差范围，不能当作模型敏感性。',
      '- 未完成的原版 HPoolGCL、ConGCL/HCL 等仍留空；本地 HPool-local、GRACE-block 不能冒充对应官方方法。',
      '', '## 审计资料','',
      '逐次记录在各运行目录的 manifest.json、result.json、training.json、rows.npz、checkpoint 及 *.log；primary_sources 记录官方仓库 commit；数学核验记录在 mathematical_validation.json 和 retrieval_validation.json。',
      '', '合并分类明细：classification_raw.csv；统计：classification_summary.csv；单因素原始数据：single_factor_raw.csv；单因素统计：single_factor_summary.csv。']
    (output/'补测说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('status report:',output,'classification rows:',len(raw),'sensitivity rows:',len(sensitivity))

if __name__=='__main__':main()
