"""Full-node clustering and exact cosine retrieval, including expected cutoff ties."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import torch

from graphcompress.benchmark_data import load_benchmark_graph
from graphcompress.pooling_representation import PoolConfig, fit_representation
from experiments.representation_baselines import fit_baseline
from experiments.representation_eval import cluster_nodes
from experiments.representation_plan import DATASETS
from experiments.run_paper_single_factor_sensitivity import _json
from experiments.study_reporting import StudyReport


def retrieve_gpu(embedding, labels, block=256):
    # Keep every node as query and candidate. Normalize as in the repository's
    # CPU evaluator, then use the GPU only for the all-pairs dot products.
    source=normalize(embedding.astype(np.float32,copy=False),axis=1,norm='l2')
    if sparse.issparse(source):source=source.toarray()
    x=torch.as_tensor(source,device='cuda');y=torch.as_tensor(labels,device='cuda')
    counts={5:0.,10:0.};ties={5:0,10:0};n=len(y)
    with torch.no_grad():
      for first in range(0,n,block):
        last=min(n,first+block);scores=x[first:last]@x.T
        scores[torch.arange(last-first,device='cuda'),torch.arange(first,last,device='cuda')]=-torch.inf
        top=scores.topk(10,dim=1).values
        same=y[first:last,None]==y[None,:]
        for k in (5,10):
          cutoff=top[:,k-1,None];above=scores>cutoff;equal=scores==cutoff
          used=above.sum(1);remaining=k-used
          n_ties=equal.sum(1)
          expected=(above&same).sum(1)+(equal&same).sum(1)*remaining/n_ties
          counts[k]+=float(expected.double().sum())
          ties[k]+=int((n_ties>remaining).sum())
    return {'queries':n,'candidate_nodes':n,'self_excluded':True,
      'tie_break':'expected same-class hits over uniform cutoff ties',
      'engine':'full-node blockwise GPU float32 cosine dot product; no approximate nearest neighbors or query sampling',
      **{f'sim_at_{k}':counts[k]/(k*n) for k in counts},
      **{f'ambiguous_cutoff_fraction_at_{k}':ties[k]/n for k in counts}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--seeds',type=int,nargs='+',default=[3,4,5])
    p.add_argument('--methods',nargs='+',default=['features','svd','spectral','dgi','grace-block','hpool-local'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--cpu-threads',type=int,default=2)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=args.resume)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='resume'}
    settings=json.loads(json.dumps(settings));mp=args.output/'manifest.json'
    if args.resume and json.loads(mp.read_text(encoding='utf-8'))['arguments']!=settings:
        raise ValueError('resume configuration differs')
    manifest={'status':'running','arguments':settings,'completed':[],
      'protocol':'native embeddings; full nodes; 10 single-start k-means initializations per encoder seed; exact full-node GPU cosine retrieval; source labels used only for scoring'}
    _json(mp,manifest);report=StudyReport(args.output/'tables');torch.set_num_threads(args.cpu_threads)
    root=Path('runs/real-supplement-20261215')
    try:
      with threadpool_limits(args.cpu_threads):
        for dataset in args.datasets:
          graph=load_benchmark_graph(dataset,seeds=(0,))
          for seed in args.seeds:
            for method in args.methods:
              folder=args.output/dataset/f'seed-{seed}'/method;folder.mkdir(parents=True,exist_ok=True)
              path=folder/'result.json'
              if args.resume and path.is_file():result=json.loads(path.read_text(encoding='utf-8'))
              else:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                t=perf_counter();source=None
                if method in ('bgrl','cca-ssg'):
                    source=root/'extended-neural-reference20'/dataset/f'seed-{seed}'/method/'output.npy'
                elif method in ('deepwalk','node2vec'):
                    source=root/f'walks-{dataset}-reference20-v2'/dataset/f'seed-{seed}'/method/'output.npy'
                if source is not None:
                    if not source.is_file():raise FileNotFoundError(f'encoder producer has not yet finished: {source}')
                    embedding=np.load(source,allow_pickle=False)
                elif method=='hpool-local':
                    fitted=fit_representation(graph.adjacency,graph.features,
                        config=PoolConfig(propagation='gcn',epochs=100,dim=128,negatives=256),seed=seed,device='cuda')
                    embedding=fitted.embedding
                else:
                    fitted=fit_baseline(method,graph.adjacency,graph.features,
                        dim=128,epochs=100,seed=seed,device='cuda',lr=.001)
                    embedding=fitted.embedding
                clustering=cluster_nodes(embedding,graph.labels,seed=seed,repeats=10)
                retrieval=retrieve_gpu(embedding,graph.labels)
                result={'dataset':dataset,'method':method,'seed':seed,'clustering':clustering,
                    'retrieval':retrieval,'embedding_source':str(source) if source else 'fresh label-free fit from current source',
                    'embedding_shape':list(embedding.shape),'seconds':perf_counter()-t}
                _json(path,result);del embedding;torch.cuda.empty_cache()
                print(f'{dataset} {seed} {method}: NMI {clustering["nmi"]:.4f}, Sim@5 {retrieval["sim_at_5"]:.4f}',flush=True)
              for metric in ('nmi','homogeneity'):
                report.record('clustering',dataset,method,'verified',seed,None,metric,result['clustering'][metric])
              for metric in ('sim_at_5','sim_at_10'):
                report.record('retrieval',dataset,method,'verified',seed,None,metric,result['retrieval'][metric])
              report.save();manifest['completed'].append([dataset,seed,method]);_json(mp,manifest)
      manifest['status']='complete'
    except BaseException as e:
      manifest.update(status='interrupted',error=repr(e));raise
    finally:_json(mp,manifest);report.save()

if __name__=='__main__':main()
