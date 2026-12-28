"""Auditable local adaptations of additional graph baselines.

Configurations are frozen before running. These are new local measurements, not
reproductions of the HPoolGCL paper's published baseline scores.
"""
import argparse
import copy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

DEPS=Path(__file__).resolve().parents[1]/'runs/real-supplement-20261215/python_deps'
sys.path.insert(0,str(DEPS))
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from graphcompress.benchmark_data import load_benchmark_graph
from graphcompress.pooling_representation import _prepare_inputs, _propagator
from experiments.representation_baselines import _drop_edges
from experiments.representation_plan import DATASETS
from experiments.run_representation_study import _reference_split, _save_splits
from experiments.run_matched_pooling import _score
from experiments.run_paper_single_factor_sensitivity import _json
from experiments.study_reporting import StudyReport

METHODS=('deepwalk','node2vec','gat','graphsage','bgrl','cca-ssg')
CONFIGS={
 'deepwalk':{'dim':128,'walks_per_node':10,'walk_length':40,'window':5,'epochs':5,'sg':1,'hs':1,'negative':0,'workers':1},
 'node2vec':{'dim':128,'walks_per_node':10,'walk_length':80,'window':10,'epochs':1,'sg':1,'hs':0,'negative':5,'workers':1,'p':1.,'q':1.},
 'gat':{'epochs':200,'hidden_per_head':8,'heads':8,'dropout':.6,'lr':.005,'weight_decay':.0005},
 'graphsage':{'epochs':200,'hidden':128,'dropout':.5,'lr':.01,'weight_decay':.0005},
 'bgrl':{'epochs':1000,'dim':128,'predictor_hidden':512,'lr':.001,'weight_decay':1e-5,'warmup':50,'ema_base':.99,'edge_drop':[.2,.3],'feature_drop':[.2,.3]},
 'cca-ssg':{'epochs':100,'dim':128,'lr':.001,'lambda':.001,'edge_drop':[.2,.2],'feature_drop':[.2,.2]},
}

def stable_hash(word):
    return int.from_bytes(hashlib.sha256(word.encode()).digest()[:8],'little')

class Walks:
    def __init__(self,indices,tokens):self.indices,self.tokens=indices,tokens
    def __iter__(self):
        for row in self.indices:yield [self.tokens[i] for i in row]

def fit_walk(graph,method,seed,folder):
    from gensim.models import Word2Vec
    cfg=CONFIGS[method];rng=np.random.default_rng(seed);a=graph.adjacency
    n=a.shape[0];walks=np.empty((n*cfg['walks_per_node'],cfg['walk_length']),np.int32)
    # p=q=1 is the official node2vec default and gives a uniform unbiased walk.
    # All preprocessed five-graph benchmarks have no isolated vertices.
    t=perf_counter()
    walks[:,0]=np.concatenate([rng.permutation(n) for _ in range(cfg['walks_per_node'])])
    degree=np.diff(a.indptr)
    for step in range(1,cfg['walk_length']):
        previous=walks[:,step-1];counts=degree[previous];moving=counts>0
        offsets=rng.integers(0,np.maximum(counts,1))
        walks[:,step]=previous
        walks[moving,step]=a.indices[a.indptr[previous[moving]]+offsets[moving]]
    corpus=Walks(walks,[str(i) for i in range(n)])
    model=Word2Vec(vector_size=cfg['dim'],window=cfg['window'],min_count=0,
        workers=1,sg=1,hs=cfg['hs'],negative=cfg['negative'],seed=seed,hashfxn=stable_hash,
        sorted_vocab=1,sample=.001)
    model.build_vocab(corpus)
    events=[]
    for epoch in range(cfg['epochs']):
        t0=perf_counter();model.train(corpus,total_examples=len(walks),epochs=1,compute_loss=True)
        events.append({'epoch':epoch+1,'seconds':perf_counter()-t0,'loss':float(model.get_latest_training_loss())})
    embedding=np.stack([model.wv[str(i)] for i in range(n)])
    model.save(str(folder/'word2vec.model'))
    return embedding,{'training_epochs':events,'wall_seconds':perf_counter()-t,
        'walk_sha256':hashlib.sha256(walks.tobytes()).hexdigest(),'walk_shape':list(walks.shape),
        'walk_generator':'vectorized-uniform-v1',
        'peak_cuda_allocated_bytes':None,'implementation':'gensim skip-gram; uniform walks (node2vec p=q=1)'}

class SparseGCN(nn.Module):
    def __init__(self,p,d,bgrl=False):
        super().__init__();self.w1=nn.Linear(p,d,bias=False);self.w2=nn.Linear(d,d,bias=False)
        self.b1=nn.Parameter(torch.zeros(d));self.b2=nn.Parameter(torch.zeros(d))
        self.bn1=nn.BatchNorm1d(d,momentum=.99) if bgrl else nn.Identity()
        self.bn2=nn.BatchNorm1d(d,momentum=.99) if bgrl else nn.Identity()
        self.act1=nn.PReLU() if bgrl else nn.ReLU()
        self.act2=nn.PReLU() if bgrl else nn.Identity()
    def forward(self,x,op,mask=None):
        w=self.w1.weight.T
        if mask is not None:w=w*mask[:,None]
        h=self.act1(self.bn1(torch.sparse.mm(op,x@w)+self.b1))
        return self.act2(self.bn2(torch.sparse.mm(op,self.w2(h))+self.b2))

class MeanSAGE(nn.Module):
    def __init__(self,p,d,c):
        super().__init__();self.n1=nn.Linear(p,d);self.r1=nn.Linear(p,d,bias=False)
        self.n2=nn.Linear(d,c);self.r2=nn.Linear(d,c,bias=False)
    def forward(self,x,op):
        # Amean @ (X W) = (Amean @ X) W, avoiding E x original_vocab messages.
        h=F.relu(torch.sparse.mm(op,x@self.n1.weight.T)+self.n1.bias+x@self.r1.weight.T)
        h=F.dropout(h,p=.5,training=self.training)
        return torch.sparse.mm(op,h@self.n2.weight.T)+self.n2.bias+self.r2(h)

class GAT(nn.Module):
    def __init__(self,p,c):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.c1=GATConv(p,8,heads=8,dropout=.6)
        self.c2=GATConv(64,c,heads=1,concat=False,dropout=.6)
    def forward(self,x,edges):
        x=F.dropout(x,p=.6,training=self.training)
        return self.c2(F.dropout(F.elu(self.c1(x,edges)),p=.6,training=self.training),edges)

def sync():torch.cuda.synchronize()

def fit_neural(graph,method,seed,folder):
    cfg=CONFIGS[method];device='cuda';x,edges,weights=_prepare_inputs(graph.adjacency,graph.features,device)
    op=_propagator(edges,weights,x.shape[0],'gcn')[0]
    rng=torch.Generator(device=device).manual_seed(seed)
    epochs=[];t=perf_counter();torch.cuda.reset_peak_memory_stats()
    if method in ('gat','graphsage'):
        split=graph.splits[0];train=np.flatnonzero(split.train_mask);val=np.flatnonzero(split.validation_mask)
        tr=torch.as_tensor(train,device=device);vr=torch.as_tensor(val,device=device)
        y=torch.as_tensor(graph.labels,device=device,dtype=torch.long)
        classes=int(graph.labels.max())+1
        if method=='gat':
            model=GAT(x.shape[1],classes).to(device);inputs=x.to_dense() if x.is_sparse_csr else x
            operator=edges
        else:
            model=MeanSAGE(x.shape[1],128,classes).to(device);inputs=x
            deg=np.asarray(graph.adjacency.sum(1)).ravel()
            mean=sparse.diags(1./np.maximum(deg,1))@graph.adjacency
            coo=mean.tocoo();operator=torch.sparse_coo_tensor(np.stack([coo.row,coo.col]),coo.data,
                size=mean.shape,device=device,dtype=torch.float32).coalesce()
        opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        best=-1.;selected=None;selected_epoch=None
        for epoch in range(cfg['epochs']):
            sync();t0=perf_counter();model.train();opt.zero_grad(set_to_none=True)
            logits=model(inputs,operator);loss=F.cross_entropy(logits[tr],y[tr]);loss.backward();opt.step();sync()
            duration=perf_counter()-t0
            model.eval()
            with torch.no_grad():
                prediction=model(inputs,operator)
                va=float((prediction[vr].argmax(1)==y[vr]).float().mean())
            if va>best:
                best=va;selected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};selected_epoch=epoch+1
            epochs.append({'epoch':epoch+1,'loss':float(loss.detach()),'seconds':duration,'validation_accuracy':va})
        model.load_state_dict(selected);model.eval()
        with torch.no_grad():embedding=model(inputs,operator).cpu().numpy()
        info={'selected_epoch':selected_epoch,'selection':'validation_accuracy_only','output':'class_logits'}
    else:
        dim=cfg['dim'];bgrl=method=='bgrl';model=SparseGCN(x.shape[1],dim,bgrl=bgrl).to(device)
        predictor=None;target=None
        if bgrl:
            predictor=nn.Sequential(nn.Linear(dim,512),nn.PReLU(),nn.Linear(512,dim)).to(device)
            target=SparseGCN(x.shape[1],dim,bgrl=True).to(device)
            for parameter in target.parameters():parameter.requires_grad=False
        parameters=list(model.parameters())+([] if predictor is None else list(predictor.parameters()))
        opt=(torch.optim.AdamW(parameters,lr=cfg['lr'],weight_decay=cfg['weight_decay']) if bgrl
             else torch.optim.Adam(parameters,lr=cfg['lr']))
        upper_mask=edges[0]<edges[1];upper=edges[:,upper_mask];uw=weights[upper_mask]
        for epoch in range(cfg['epochs']):
            sync();t0=perf_counter();model.train();opt.zero_grad(set_to_none=True)
            ops=[];masks=[]
            for e,f in zip(cfg['edge_drop'],cfg['feature_drop']):
                ops.append(_drop_edges(upper,uw,x.shape[0],e,rng))
                masks.append(torch.rand(x.shape[1],device=device,generator=rng)>=f)
            z1,z2=[model(x,o,m) for o,m in zip(ops,masks)]
            if bgrl:
                if epoch<cfg['warmup']:lr=cfg['lr']*(epoch+1)/cfg['warmup']
                else:lr=.5*cfg['lr']*(1+math.cos(math.pi*(epoch-cfg['warmup'])/(cfg['epochs']-cfg['warmup'])))
                for group in opt.param_groups:group['lr']=lr
                with torch.no_grad():t1,t2=[target(x,o,m).detach() for o,m in zip(ops,masks)]
                loss=2-F.cosine_similarity(predictor(z1),t2).mean()-F.cosine_similarity(predictor(z2),t1).mean()
            else:
                z1=(z1-z1.mean(0))/z1.std(0).clamp_min(1e-8)
                z2=(z2-z2.mean(0))/z2.std(0).clamp_min(1e-8)
                cross=z1.T@z2/len(z1);c1=z1.T@z1/len(z1);c2=z2.T@z2/len(z2)
                eye=torch.eye(dim,device=device)
                loss=-cross.diagonal().sum()+cfg['lambda']*((eye-c1).square().sum()+(eye-c2).square().sum())
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward();opt.step()
            if bgrl:
                mm=1-(1-cfg['ema_base'])*.5*(1+math.cos(math.pi*epoch/cfg['epochs']))
                with torch.no_grad():
                    for q,k in zip(model.parameters(),target.parameters()):k.mul_(mm).add_(q,alpha=1-mm)
            sync();epochs.append({'epoch':epoch+1,'loss':float(loss.detach()),'seconds':perf_counter()-t0})
        model.eval()
        with torch.no_grad():embedding=model(x,op).cpu().numpy()
        info={'selection':'fixed_unsupervised_epochs','output':'embedding'}
    torch.save({'model':model.state_dict(),'config':cfg,'seed':seed},folder/'encoder.pt')
    return embedding,{'training_epochs':epochs,'wall_seconds':perf_counter()-t,
        'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),**info}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(20)))
    p.add_argument('--cpu-threads',type=int,default=3)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=args.resume)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='resume'}
    settings=json.loads(json.dumps(settings));mp=args.output/'manifest.json'
    if args.resume:
        old=json.loads(mp.read_text(encoding='utf-8'))
        if old['arguments']!=settings or old['configs']!=CONFIGS:raise ValueError('resume configuration mismatch')
    manifest={'status':'running','arguments':settings,'configs':CONFIGS,'torch':str(torch.__version__),
        'python':sys.executable,'created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'local adaptations on the same processed graphs; supervised validation selects checkpoints; no test-based epoch selection; BGRL uses a 1000-epoch local compute budget rather than original 10000 epochs',
        'timing_scope':'training step only, CUDA synchronized; concurrent-load timing is descriptive and not eligible for isolated efficiency comparisons',
        'completed':[]}
    _json(mp,manifest);report=StudyReport(args.output/'tables');torch.set_num_threads(args.cpu_threads)
    try:
      with threadpool_limits(args.cpu_threads):
        for dataset in args.datasets:
          graph=load_benchmark_graph(dataset,seeds=tuple(range(20)),wiki_split_protocol='official')
          for seed in args.seeds:
            split=_reference_split(graph,seed);evaluation=replace(graph,splits=(split,))
            seed_folder=args.output/dataset/f'seed-{seed}';seed_folder.mkdir(parents=True,exist_ok=True)
            _save_splits(seed_folder,evaluation,evaluation.splits)
            for method in args.methods:
              folder=seed_folder/method;folder.mkdir(exist_ok=True);path=folder/'result.json'
              if args.resume and path.is_file():result=json.loads(path.read_text(encoding='utf-8'))
              else:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                print(f'{dataset} repeat {seed}: {method}',flush=True)
                embedding,training=(fit_walk(evaluation,method,seed,folder) if method in ('deepwalk','node2vec') else fit_neural(evaluation,method,seed,folder))
                if method in ('gat','graphsage'):
                    from experiments.representation_eval import score_nodes
                    metrics=score_nodes(embedding,np.flatnonzero(split.test_mask),graph.labels[split.test_mask])
                    scores={'test_accuracy':metrics['accuracy'],'test_macro_f1':metrics['macro_f1'],'test_map':metrics['map']}
                else:scores=_score(evaluation,embedding,seed,'cuda')[0]
                np.save(folder/'output.npy',embedding,allow_pickle=False)
                _json(folder/'training.json',training)
                result={'dataset':dataset,'method':method,'seed':seed,'split':seed,
                    'config':CONFIGS[method],'scores':scores,'training_file':'training.json','output_shape':list(embedding.shape)}
                _json(path,result);del embedding
                torch.cuda.empty_cache()
              for metric in ('test_accuracy','test_macro_f1','test_map'):
                report.record('classification',dataset,method,'local-adaptation',seed,seed,metric,result['scores'][metric])
              report.save();manifest['completed'].append([dataset,seed,method]);_json(mp,manifest)
      manifest['status']='complete'
    except BaseException as e:
      manifest.update(status='interrupted',error=repr(e));raise
    finally:_json(mp,manifest);report.save()

if __name__=='__main__':main()
