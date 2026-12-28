"""Sparse-input port of the official SSGE invariance/Wasserstein objective."""
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments import run_extended_baselines as runner
from graphcompress.pooling_representation import _prepare_inputs, _propagator
from experiments.representation_baselines import _drop_edges

CONFIG={'epochs':80,'dim':256,'lr':.001,'weight_decay':1e-5,
        'lambda':.1,'edge_drop':.3,'feature_drop':.1,
        'source':'Cloudy1225/SSGE, pinned tree in primary_sources/ssge_tree.json',
        'adaptation':'PyTorch sparse normalization replaces DGL; shared benchmark masks; native features; CS uses the original MLP branch'}

class SparseMLP(nn.Module):
    def __init__(self,p):
        super().__init__();self.l1=nn.Linear(p,256);self.bn=nn.BatchNorm1d(256);self.l2=nn.Linear(256,256)
    def forward(self,x,op,mask=None):
        w=self.l1.weight.T
        if mask is not None:w=w*mask[:,None]
        return self.l2(F.elu(self.bn(x@w+self.l1.bias)))

def fit(graph,method,seed,folder):
    x,edges,weights=_prepare_inputs(graph.adjacency,graph.features,'cuda')
    op=_propagator(edges,weights,x.shape[0],'gcn')[0]
    model=(SparseMLP(x.shape[1]) if graph.name=='coauthor-cs' else runner.SparseGCN(x.shape[1],256)).cuda()
    if graph.name!='coauthor-cs':model.act1=nn.ELU()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-5)
    mask=edges[0]<edges[1];upper=edges[:,mask];uw=weights[mask]
    rng=torch.Generator(device='cuda').manual_seed(seed)
    t=perf_counter();events=[];torch.cuda.reset_peak_memory_stats()
    for epoch in range(80):
        torch.cuda.synchronize();t0=perf_counter();model.train();opt.zero_grad(set_to_none=True)
        views=[]
        for _ in range(2):
            augmented=_drop_edges(upper,uw,x.shape[0],.3,rng)
            keep=torch.rand(x.shape[1],generator=rng,device='cuda')>=.1
            z=model(x,augmented,keep);z=(z-z.mean(0))/z.std(0).clamp_min(1e-8);views.append(z)
        z1,z2=views;inv=-(z1*z2).sum()/len(z1)
        uni=[]
        for z in views:
            values=torch.linalg.eigvalsh(z.T@z/(len(z)-1));uni.append(-2*values.clamp_min(1e-8).sqrt().sum())
        loss=inv+.1*.5*(uni[0]+uni[1])
        if not torch.isfinite(loss):raise FloatingPointError('SSGE nonfinite objective')
        loss.backward();opt.step();torch.cuda.synchronize()
        events.append({'epoch':epoch+1,'loss':float(loss.detach()),'seconds':perf_counter()-t0,
                       'invariance':float(inv.detach()),'uniformity':float((.5*(uni[0]+uni[1])).detach())})
    model.eval()
    with torch.no_grad():embedding=model(x,op).cpu().numpy()
    torch.save({'model':model.state_dict(),'config':CONFIG,'seed':seed},folder/'encoder.pt')
    return embedding,{'training_epochs':events,'wall_seconds':perf_counter()-t,
                     'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),
                     'selection':'fixed unsupervised epochs','output':'embedding'}

if __name__=='__main__':
    runner.METHODS=('ssge',)
    runner.CONFIGS={**runner.CONFIGS,'ssge':CONFIG}
    runner.fit_neural=fit
    runner.main()
