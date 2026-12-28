"""Real OGBN-Arxiv measurements on the official time split, with archived outputs."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
import torch

from graphcompress.benchmark_data import BenchmarkGraph,NodeSplit
from graphcompress.degree_quotient import DegreeQuotient
from graphcompress.attribute_decoder import fit_attribute_decoders
from graphcompress.representation_budget import select_budget
from graphcompress.pooling_representation import PoolConfig,fit_representation
from experiments.representation_baselines import fit_baseline
from experiments.representation_eval import score_nodes
from experiments.run_extended_baselines import fit_neural,fit_walk,CONFIGS
from experiments.run_ssge_baseline import fit as fit_ssge,CONFIG as SSGE_CONFIG
from experiments.run_matched_pooling import _score
from experiments.run_representation_study import _save_splits
from experiments.run_paper_single_factor_sensitivity import _json
from experiments.study_reporting import StudyReport

ROOT=Path('runs/real-supplement-20261215')
METHODS=('features','node2vec','gcn','gat','dgi','bgrl','cca-ssg','ssge','hpool-local','degree-galerkin')

def load_arxiv():
    raw=ROOT/'arxiv-data/unpacked/arxiv/raw'
    features=pd.read_csv(raw/'node-feat.csv.gz',header=None).to_numpy(np.float32)
    labels=pd.read_csv(raw/'node-label.csv.gz',header=None).to_numpy().ravel().astype(np.int64)
    edges=pd.read_csv(raw/'edge.csv.gz',header=None).to_numpy(np.int64)
    n=len(features)
    a=sparse.csr_matrix((np.ones(len(edges),np.float32),(edges[:,0],edges[:,1])),shape=(n,n))
    a=a.maximum(a.T);a.setdiag(0);a.eliminate_zeros();a.data[:]=1;a.sort_indices()
    masks=[]
    for kind in ['train','valid','test']:
        rows=pd.read_csv(ROOT/f'arxiv-data/unpacked/arxiv/split/time/{kind}.csv.gz',header=None).to_numpy().ravel()
        mask=np.zeros(n,bool);mask[rows]=True;masks.append(mask)
    counts=np.sum(masks,axis=0)
    if not np.all(counts==1):raise ValueError('official OGB masks overlap or fail to cover every node')
    split=NodeSplit(0,*masks,'official OGB time split',None)
    return BenchmarkGraph('ogbn-arxiv',a,features,labels,np.arange(n),tuple([split]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(20)))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--cpu-threads',type=int,default=3)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=args.resume)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='resume'}
    settings=json.loads(json.dumps(settings));mp=args.output/'manifest.json'
    if args.resume and json.loads(mp.read_text(encoding='utf-8'))['arguments']!=settings:
        raise ValueError('resume configuration differs')
    graph=load_arxiv();_save_splits(args.output,graph,graph.splits)
    metadata={'nodes':len(graph.node_ids),'features':graph.features.shape[1],
        'classes':int(graph.labels.max())+1,'undirected_edges':graph.adjacency.nnz//2,
        'split_sizes':{k:int(getattr(graph.splits[0],k).sum()) for k in ['train_mask','validation_mask','test_mask']}}
    manifest={'status':'running','arguments':settings,'graph':metadata,'completed':[],
      'protocol':'all original nodes retained for scoring; unit edges symmetrized and loops removed before normalized propagation; official time split; new local baseline adaptations, not copied published scores',
      'extended_configs':CONFIGS,'ssge_config':SSGE_CONFIG,'gcn_dgi_epochs':100,
      'project':'label-free adaptive selector followed by C.T S C degree-Galerkin; shared-plus-four decoder archived; native mixed readout classification as in main paper'}
    _json(mp,manifest);report=StudyReport(args.output/'tables');torch.set_num_threads(args.cpu_threads)
    print(metadata,flush=True)
    try:
      with threadpool_limits(args.cpu_threads):
        for seed in args.seeds:
          for method in args.methods:
            folder=args.output/f'seed-{seed}'/method;folder.mkdir(parents=True,exist_ok=True);path=folder/'result.json'
            if args.resume and path.is_file():result=json.loads(path.read_text(encoding='utf-8'))
            else:
              t=perf_counter();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
              print(f'arxiv seed {seed}: {method}',flush=True)
              training={}
              if method=='node2vec':embedding,training=fit_walk(graph,method,seed,folder)
              elif method in ('gat','bgrl','cca-ssg'):embedding,training=fit_neural(graph,method,seed,folder)
              elif method=='ssge':embedding,training=fit_ssge(graph,method,seed,folder)
              elif method=='hpool-local':
                result_fit=fit_representation(graph.adjacency,graph.features,
                    config=PoolConfig(propagation='gcn',epochs=100,dim=128,negatives=256),seed=seed,device='cuda')
                embedding=result_fit.embedding;training={'epoch_seconds':result_fit.epoch_seconds,'statistics':result_fit.statistics}
              elif method=='degree-galerkin':
                choice=select_budget(graph.adjacency,graph.features,seed=seed)
                compact=choice.graph
                _json(folder/'selector.json',{'selected_index':choice.chosen,'candidates':choice.candidates,'feedback_selection':choice.feedback_selection})
                model=DegreeQuotient.from_graph(graph.adjacency,compact.features,compact.partition.owner,compact.partition.centers,
                    compact.columns,graph.features.shape[1],source_features=graph.features)
                model.save(folder/'degree_quotient.npz')
                _,decoder=fit_attribute_decoders(graph.features,compact.columns);decoder.save(folder/'shared_plus_four.npz')
                views,basis=model.readouts(dim=128,seed=seed);embedding=views['raw_sign']
                if basis is not None:np.save(folder/'basis.npy',basis,allow_pickle=False)
                training={'selected_index':choice.chosen,'representatives':len(compact.partition.centers),'columns':len(compact.columns)}
              else:
                supervised=None
                if method=='gcn':
                    train=np.flatnonzero(graph.splits[0].train_mask)
                    supervised=(train,graph.labels[train],int(graph.labels.max())+1)
                fitted=fit_baseline(method,graph.adjacency,graph.features,dim=128,epochs=100,seed=seed,
                                    device='cuda',supervised=supervised,lr=.001)
                embedding=fitted.embedding;training={'epoch_seconds':fitted.epoch_seconds,'peak_cuda_allocated_bytes':fitted.peak_cuda_bytes}
              if method in ('gat','gcn'):
                test=np.flatnonzero(graph.splits[0].test_mask)
                scored=score_nodes(embedding,test,graph.labels[test]);scores={f'test_{k}':scored[k] for k in ['accuracy','macro_f1','map']}
              else:scores=_score(graph,embedding,seed,'cuda')[0]
              if sparse.issparse(embedding):sparse.save_npz(folder/'output.npz',embedding)
              else:np.save(folder/'output.npy',embedding,allow_pickle=False)
              _json(folder/'training.json',training)
              result={'method':method,'seed':seed,'scores':scores,'seconds':perf_counter()-t,'output_shape':list(embedding.shape)}
              _json(path,result);del embedding;torch.cuda.empty_cache()
            for metric in ['test_accuracy','test_macro_f1','test_map']:
                report.record('classification','ogbn-arxiv',method,'local-adaptation',seed,0,metric,result['scores'][metric])
            manifest['completed'].append([seed,method]);_json(mp,manifest);report.save()
      manifest['status']='complete'
    except BaseException as e:
      manifest.update(status='interrupted',error=repr(e));raise
    finally:_json(mp,manifest);report.save()

if __name__=='__main__':main()
