"""Same-input baselines for the single-label representation benchmark."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import torch
from torch import nn
from torch.nn import functional as F

from graphcompress.pooling_representation import _prepare_inputs, _propagator


@dataclass
class BaselineResult:
    embedding: np.ndarray | sparse.csr_matrix
    epoch_seconds: list
    peak_cuda_bytes: int | None
    preparation_seconds: float = 0.


def _drop_edges(upper, weights, n, drop_rate, rng):
    keep = torch.rand(upper.shape[1], device=upper.device, generator=rng) >= drop_rate
    kept = upper[:, keep]
    kept_weights = weights[keep]
    edge = torch.cat((kept, kept.flip((0,))), dim=1)
    return _propagator(edge, kept_weights.repeat(2), n, "gcn")[0]


class Encoder(nn.Module):
    def __init__(self, p, d):
        super().__init__()
        self.first, self.second = nn.Linear(p, d, bias=False), nn.Linear(d, d, bias=False)
        self.activate = nn.PReLU()

    def project(self, x, keep_columns=None):
        # X diag(mask) W = X (diag(mask) W). This masks features without
        # materializing a dense N-by-F view of a sparse bag-of-words matrix.
        weights = self.first.weight.T
        if keep_columns is not None:
            weights = weights * keep_columns[:, None]
        return x @ weights

    def forward(self, projected, op):
        h = self.activate(torch.sparse.mm(op, projected))
        return torch.sparse.mm(op, self.second(h))


def _grace_loss(z1, z2, rng, block=256, temperature=.5):
    # Two-view NT-Xent within randomly assigned groups; all nodes contribute.
    order = torch.randperm(len(z1), device=z1.device, generator=rng)
    total = z1.new_zeros(())
    for ids in order.split(block):
        z = F.normalize(torch.cat([z1[ids], z2[ids]]), dim=1)
        similarity = (z @ z.T) / temperature
        diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
        positive = (torch.arange(len(z), device=z.device) + len(ids)) % len(z)
        total = total + F.cross_entropy(similarity.masked_fill(diagonal, -torch.inf), positive, reduction="sum")
    return total / (2 * len(z1))


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_baseline(method, adjacency, features, *, dim, epochs, seed, device, supervised=None, lr=.001):
    """supervised is (training row indices, their class IDs, class count) for GCN only.

    Preparation includes input conversion, operators, parameter initialization
    and optimizer construction, or the entire non-neural transform for SVD.
    Neural epoch timings and allocated CUDA peak span optimizer steps only.
    """
    started = perf_counter()
    if method not in {"features", "svd", "spectral", "gcn", "dgi", "grace-block"}:
        raise ValueError(f"unsupported baseline: {method}")
    if (method == "gcn") != (supervised is not None):
        raise ValueError("only supervised GCN accepts training labels")
    if method == "features":
        return BaselineResult(features, [], None, perf_counter() - started)
    if method in {"svd", "spectral"}:
        matrix = features
        if method == "spectral":
            looped = adjacency + sparse.eye(adjacency.shape[0], dtype=np.float32, format="csr")
            inv_degree = sparse.diags(np.asarray(looped.sum(axis=1)).ravel() ** -.5)
            matrix = (inv_degree @ looped @ inv_degree).tocsr()
        rank = min(dim, min(matrix.shape) - 1)
        compact = TruncatedSVD(n_components=rank, random_state=seed).fit_transform(matrix)
        return BaselineResult(compact, [], None, perf_counter() - started)
    device = torch.device(device)
    x, edges, edge_weights = _prepare_inputs(adjacency, features, device)
    op = _propagator(edges, edge_weights, x.shape[0], "gcn")[0]
    if method == "grace-block":
        undirected = edges[0] < edges[1]
        upper, weights = edges[:, undirected], edge_weights[undirected]
        del undirected
    del edges, edge_weights
    if method == "gcn":
        rows, targets, classes = supervised
        train = torch.as_tensor(rows, device=device, dtype=torch.long)
        y = torch.as_tensor(targets, device=device, dtype=torch.long)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = Encoder(x.shape[1], dim)
        if method == "gcn":
            head = nn.Linear(dim, classes)
        elif method == "dgi":
            head = nn.Linear(dim, dim, bias=False)
        else:
            head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, dim))
    model, head = model.to(device), head.to(device)
    optimizer = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=lr)
    rng = torch.Generator(device=device).manual_seed(seed)
    _sync(device)
    preparation = perf_counter() - started
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(epochs):
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if method == "grace-block":
            def view(edge_rate, column_rate):
                keep = torch.rand(x.shape[1], device=device, generator=rng) >= column_rate
                graph = _drop_edges(upper, weights, x.shape[0], edge_rate, rng)
                return head(model(model.project(x, keep), graph))
            loss = _grace_loss(view(.2, .2), view(.3, .3), rng)
        else:
            projected = model.project(x)
            positive = model(projected, op)
            if method == "dgi":
                # Linear projection commutes with permuting input rows.
                shuffled = torch.randperm(x.shape[0], device=device, generator=rng)
                negative = model(projected[shuffled], op)
                readout = head(torch.sigmoid(positive.mean(0)))
                loss = (F.softplus(-(positive @ readout)).mean() + F.softplus(negative @ readout).mean()) / 2
                del negative, readout, shuffled
            else:
                loss = F.cross_entropy(head(positive[train]), y)
            del positive, projected
        loss.backward()
        optimizer.step()
        del loss
        _sync(device)
        times.append(perf_counter() - start)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    with torch.no_grad():
        model.eval()
        result = model(model.project(x), op)
        if method == "gcn":
            result = head(result)
        return BaselineResult(result.cpu().numpy(), times, peak, preparation)
