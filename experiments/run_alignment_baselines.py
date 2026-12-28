"""Local sparse-input ports of AFGRL and iGCL/IDGCL with explicit compute budgets.

Primary implementations are pinned under primary_sources. This driver does not
use their evaluation loops, which can select a checkpoint from downstream scores.
"""
import copy
import math
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments import run_extended_baselines as runner
from graphcompress.pooling_representation import _prepare_inputs,_propagator

CONFIGS={
 'afgrl':{'epochs':500,'dim':128,'predictor_hidden':512,'lr':.001,'ema_base':.9,
          'topk':4,'centroids':100,'kmeans_repeats':5,'kmeans_iterations':20,
          'source':'Namkyeong/AFGRL, pinned primary_sources/afgrl_tree.json',
          'adaptation':'128-dimensional one-layer GCN, 500 local-budget epochs instead of the original 5000-epoch CLI default; exact blockwise nearest neighbors, original FAISS CPU k-means criterion'},
 'igcl-local':{'epochs':1000,'dim':128,'predictor_hidden':512,'lr':.001,'ema_base':.9,
          'topk':6,'lambda':.005,
          'source':'lehaifeng/T-GCN/iGCL/src/IDGCL.py, pinned primary_sources/igcl_tree.json',
          'adaptation':'128-dimensional one-layer GCN instead of 1024; sparse positive-neighbor ranking with dense-zero fallback on exact zero ties; original covariance alignment objective'}
}

class OneGCN(nn.Module):
    def __init__(self,p,d):
        super().__init__();self.linear=nn.Linear(p,d,bias=False);self.bias=nn.Parameter(torch.zeros(d))
        self.bn=nn.BatchNorm1d(d,momentum=.01);self.act=nn.PReLU()
        nn.init.xavier_uniform_(self.linear.weight)
    def forward(self,x,op):return self.act(self.bn(torch.sparse.mm(op,x@self.linear.weight.T)+self.bias))

def id_loss(x,y,pairs,lam):
    x=(x-x.mean(0))/x.std(0).clamp_min(1e-8)
    y=(y-y.mean(0))/y.std(0).clamp_min(1e-8)
    loss=x.new_zeros(());eye=torch.eye(x.shape[1],device=x.device)
    valid=0
    for left,right in pairs:
        if not len(left):continue
        a,b=x[left],y[right];n=len(a)
        c=a.T@b/n;c1=a.T@a/n;c2=b.T@b/n
        loss+=-c.diagonal().sum()+lam*((eye-c1).square().sum()+(eye-c2).square().sum())
        valid+=1
    return loss/valid

def choose_pairs(graph,student,teacher,method,cfg,epoch):
    n,d=student.shape;device=student.device
    a=graph.adjacency.tocsr();unit1=F.normalize(student,dim=1);unit2=F.normalize(teacher,dim=1)
    if method=='afgrl':
        import faiss
        faiss.omp_set_num_threads(2)
        labels=[];values=np.ascontiguousarray(unit2.cpu().numpy(),dtype=np.float32)
        for k in range(cfg['kmeans_repeats']):
            km=faiss.Kmeans(d,cfg['centroids'],niter=cfg['kmeans_iterations'],gpu=False,seed=1234+k)
            km.train(values);labels.append(km.index.search(values,1)[1][:,0])
        clusters=torch.as_tensor(np.stack(labels),device=device)
        selected=[]
        for start in range(0,n,256):
            stop=min(n,start+256);sim=unit1[start:stop]@unit2.T
            local=torch.arange(stop-start,device=device);row=torch.arange(start,stop,device=device)
            sim[local,row]+=10
            ids=sim.topk(cfg['topk'],dim=1).indices
            selected.append(ids)
        ids=torch.cat(selected);row=torch.arange(n,device=device)
        rows_np=np.repeat(np.arange(n),cfg['topk']);cols_np=ids.cpu().numpy().ravel()
        local=np.asarray(a[rows_np,cols_np]).ravel().reshape(n,cfg['topk'])>0
        local=torch.as_tensor(local,device=device)|(ids==row[:,None])
        globality=(clusters[:,row,None]==clusters[:,ids]).any(dim=0)
        valid=local|globality;left=row[:,None].expand_as(ids)
        return [(left[valid],ids[valid])]
    # Original iGCL initializes non-edge scores to zero, then intersects its
    # top-k selection with adjacency. Preserve this detail exactly.
    # Only strictly positive edges can outrank the many zero-valued nonedges.
    # If an actual edge has an exact zero score, retain the original dense
    # criterion for that row to preserve its tie behavior.
    coo=(a+sparse_eye(n)).tocoo()
    row_index=torch.as_tensor(coo.row.astype(np.int64),device=device)
    col_index=torch.as_tensor(coo.col.astype(np.int64),device=device)
    scores=torch.empty(len(coo.row),device=device)
    for first in range(0,len(coo.row),65536):
        sl=slice(first,first+65536)
        scores[sl]=(unit1[row_index[sl]]*unit2[col_index[sl]]).sum(1)
    looped=coo.tocsr();ptr=looped.indptr;degrees=np.diff(ptr)
    # COO above follows CSR addition's sorted row/column order.
    slots=torch.arange(len(coo.row),device=device)-torch.as_tensor(ptr[:-1],device=device)[row_index]
    output=[([],[]) for _ in range(cfg['topk']-1)]
    for start in range(0,n,256):
        stop=min(n,start+256);row=torch.arange(start,stop,device=device)
        sl=slice(ptr[start],ptr[stop]);width=max(cfg['topk']-1,int(degrees[start:stop].max()))
        packed=torch.zeros((stop-start,width),device=device)
        candidate=torch.full((stop-start,width),-1,device=device,dtype=torch.long)
        packed[row_index[sl]-start,slots[sl]]=scores[sl]
        candidate[row_index[sl]-start,slots[sl]]=col_index[sl]
        values,positions=packed.topk(cfg['topk']-1,dim=1)
        ids=candidate.gather(1,positions);valid=(values>0)&(ids>=0)
        zero_rows=torch.unique(row_index[sl][scores[sl]==0])-start
        if len(zero_rows):
            adjacency=torch.as_tensor(a[start:stop][zero_rows.cpu().numpy()].toarray(),device=device)>0
            adjacency[torch.arange(len(zero_rows),device=device),row[zero_rows]]=True
            dense=(unit1[start:stop][zero_rows]@unit2.T)*adjacency
            exact=dense.topk(cfg['topk']-1,dim=1).indices
            ids[zero_rows]=exact;valid[zero_rows]=adjacency.gather(1,exact)
        for k in range(cfg['topk']-1):
            output[k][0].append(row[valid[:,k]]);output[k][1].append(ids[:,k][valid[:,k]])
    all_nodes=torch.arange(n,device=device)
    return [(all_nodes,all_nodes)]+[(torch.cat(l),torch.cat(r)) for l,r in output]

def sparse_eye(n):
    from scipy import sparse
    return sparse.eye(n,format='csr',dtype=np.float32)

def fit(graph,method,seed,folder):
    cfg=CONFIGS[method];x,edge,weights=_prepare_inputs(graph.adjacency,graph.features,'cuda')
    op=_propagator(edge,weights,x.shape[0],'gcn')[0]
    student=OneGCN(x.shape[1],cfg['dim']).cuda();teacher=copy.deepcopy(student)
    for parameter in teacher.parameters():parameter.requires_grad=False
    predictor=nn.Sequential(nn.Linear(cfg['dim'],cfg['predictor_hidden']),nn.BatchNorm1d(cfg['predictor_hidden']),
                            nn.PReLU(),nn.Linear(cfg['predictor_hidden'],cfg['dim'])).cuda()
    opt=torch.optim.AdamW(list(student.parameters())+list(predictor.parameters()),lr=cfg['lr'],weight_decay=1e-5)
    events=[];t=perf_counter();torch.cuda.reset_peak_memory_stats()
    for epoch in range(cfg['epochs']):
        torch.cuda.synchronize();t0=perf_counter();student.train();predictor.train();opt.zero_grad(set_to_none=True)
        online=student(x,op);pred=predictor(online)
        with torch.no_grad():
            target=teacher(x,op);pairs=choose_pairs(graph,online.detach(),target,method,cfg,epoch)
        if method=='afgrl':
            l,r=pairs[0]
            loss=(2-2*F.cosine_similarity(pred[l],target[r])+2-2*F.cosine_similarity(pred[r],target[l])).mean()
        else:loss=id_loss(pred,target,pairs,cfg['lambda'])
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite alignment objective')
        loss.backward();opt.step()
        beta=1-(1-cfg['ema_base'])*.5*(1+math.cos(math.pi*epoch/cfg['epochs']))
        with torch.no_grad():
            for online_p,target_p in zip(student.parameters(),teacher.parameters()):target_p.mul_(beta).add_(online_p,alpha=1-beta)
        torch.cuda.synchronize()
        events.append({'epoch':epoch+1,'loss':float(loss.detach()),'seconds':perf_counter()-t0,
                       'positive_pairs':[len(l) for l,r in pairs]})
        if (epoch+1)%50==0:print(f'  {method} epoch {epoch+1}/{cfg["epochs"]}: loss {float(loss.detach()):.6f}',flush=True)
    student.eval()
    with torch.no_grad():embedding=student(x,op).cpu().numpy()
    torch.save({'model':student.state_dict(),'config':cfg,'seed':seed},folder/'encoder.pt')
    return embedding,{'training_epochs':events,'wall_seconds':perf_counter()-t,
                      'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),'selection':'fixed unsupervised local budget'}

if __name__=='__main__':
    import argparse,sys
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument('--training-epochs',type=int)
    overrides,remaining=pre.parse_known_args()
    if overrides.training_epochs is not None:
        if overrides.training_epochs<1:raise ValueError('epochs must be positive')
        CONFIGS={method:{**cfg,'epochs':overrides.training_epochs,
                         'epoch_override':True} for method,cfg in CONFIGS.items()}
    sys.argv=[sys.argv[0],*remaining]
    runner.METHODS=tuple(CONFIGS)
    runner.CONFIGS={**runner.CONFIGS,**CONFIGS}
    runner.fit_neural=fit
    runner.main()
