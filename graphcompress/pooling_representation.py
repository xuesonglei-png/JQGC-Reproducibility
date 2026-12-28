"""Unsupervised, hierarchical node representations for the five-graph benchmark.

The MGC/HiCR objectives and ablations follow Eqs. (3)–(8) of HPoolGCL.
The supplied repository omits its custom pooling layer. This implementation
uses induced subgraphs and a differentiable score gate on retained features.
MVPool is a local attention fusion of degree, feature and agreement views.
The project variant changes the propagation operator to degree-balanced
random-walk propagation. All pools share the same full-resolution encoder.
"""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PoolConfig:
    pool: str = "sag"
    propagation: str = "balanced"
    ablation: str = "full"
    levels: int = 2
    keep_ratio: float = .7
    dim: int = 128
    hicr_weight: float = 1.
    fine_weight: float = 1.
    coarse_weight: float = 1.
    temperature: float = .5
    epochs: int = 100
    lr: float = .001
    negatives: int = 256  # 0 uses every eligible negative, evaluated in tiles.

    def __post_init__(self):
        if self.pool not in ("sag", "random", "topk", "gpool", "mvpool"):
            raise ValueError(f"unsupported pooling policy: {self.pool}")
        if self.propagation not in ("balanced", "gcn"):
            raise ValueError(f"unsupported propagation: {self.propagation}")
        if self.ablation not in ("full", "no_mgc", "no_rn", "no_se", "no_hicr"):
            raise ValueError(f"unsupported ablation: {self.ablation}")
        if (not all(isinstance(i, int) for i in (self.levels, self.dim, self.epochs, self.negatives))
                or self.levels < 0 or self.dim < 1 or self.epochs < 1 or self.negatives < 0):
            raise ValueError("invalid level count, width, epochs or negative count")
        if not 0 < self.keep_ratio < 1 or not all(math.isfinite(x) and x > 0
                                                  for x in (self.lr, self.temperature)):
            raise ValueError("invalid retention ratio, learning rate or temperature")
        if not all(math.isfinite(x) and x >= 0 for x in
                   (self.hicr_weight, self.fine_weight, self.coarse_weight)):
            raise ValueError("loss weights must be finite and nonnegative")
        coarse = self.levels and self.ablation != "no_mgc" and self.coarse_weight
        hicr = self.levels and self.ablation != "no_hicr" and self.hicr_weight
        if not (self.fine_weight or coarse or hicr):
            raise ValueError("the configuration disables every training loss")


@dataclass
class PoolResult:
    embedding: np.ndarray
    kept_ids: tuple[np.ndarray, ...]
    statistics: dict
    epoch_seconds: list[float]
    peak_cuda_bytes: int | None


def _prepare_inputs(adjacency, features, device):
    adjacency = sparse.csr_matrix(adjacency, dtype=np.float32, copy=True)
    adjacency.sum_duplicates()
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    n = adjacency.shape[0]
    if (n < 2 or adjacency.shape != (n, n) or adjacency.diagonal().any()
            or not np.isfinite(adjacency.data).all() or (adjacency.data <= 0).any()
            or (adjacency != adjacency.T).nnz):
        raise ValueError("expected an undirected positive, loop-free adjacency")
    if len(features.shape) != 2 or features.shape[0] != n or features.shape[1] < 1:
        raise ValueError("features must have one row per node")
    if sparse.issparse(features):
        raw = features.tocsr().astype(np.float32)
        if not np.isfinite(raw.data).all():
            raise ValueError("features must be finite")
        x = torch.sparse_csr_tensor(raw.indptr.astype(np.int64), raw.indices.astype(np.int64),
                                    raw.data, size=raw.shape, device=device)
    else:
        raw = np.asarray(features, dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("features must be finite")
        x = torch.as_tensor(raw, device=device)
    coo = adjacency.tocoo(copy=False)
    edge = torch.as_tensor(np.stack((coo.row, coo.col)), dtype=torch.long, device=device)
    weight = torch.as_tensor(coo.data, device=device)
    return x, edge, weight


def _propagator(edge, weight, n, mode):
    row, col = edge
    degree = weight.new_zeros(n).index_add_(0, row, weight)
    if mode == "balanced":
        # Apply the project's degree correction before adding unit self-loops.
        weight = weight / torch.sqrt(degree[row] * degree[col])
    idx = torch.arange(n, device=weight.device)
    links = torch.cat((edge, torch.stack((idx, idx))), dim=1)
    weights = torch.cat((weight, weight.new_ones(n)))
    mass = weight.new_zeros(n).index_add_(0, links[0], weights)
    if mode == "balanced":
        weights = weights / mass[links[0]]
    else:
        weights = weights * mass[links[0]].rsqrt() * mass[links[1]].rsqrt()
    op = torch.sparse_coo_tensor(links, weights, (n, n), device=weight.device).coalesce()
    return op, degree


def _induce(edge, weight, n, keep):
    local = keep.new_full((n,), -1)
    local[keep] = torch.arange(len(keep), device=keep.device)
    ends = local[edge]
    used = (ends >= 0).all(dim=0)
    return ends[:, used], weight[used]


class _PoolScores(nn.Module):
    def __init__(self, policy, width, dim):
        super().__init__()
        self.policy = policy
        if policy != "random":
            self.direction = nn.Parameter(torch.empty(width if policy == "topk" else dim))
            nn.init.normal_(self.direction)
        if policy == "mvpool":
            self.attention = nn.Linear(3, 3)

    def forward(self, features, ids, h, op, degree, rng):
        if self.policy == "random":
            return torch.randperm(len(ids), device=h.device, generator=rng)
        direction = F.normalize(self.direction, dim=0)[:, None]
        if self.policy == "topk":
            return (features @ direction).flatten()[ids]
        projected = (h @ direction).flatten()
        if self.policy == "gpool":
            return projected
        if self.policy == "sag":
            return torch.sparse.mm(op, projected[:, None]).flatten()
        neighbors = torch.sparse.mm(op, h)
        agreement = F.cosine_similarity(neighbors, h)
        views = torch.stack((projected, torch.log1p(degree), agreement), dim=1)
        views = (views - views.mean(0)) / views.std(0, unbiased=False).clamp_min(1e-6)
        return (self.attention(views).softmax(1) * views).sum(1)


class _Hierarchy(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Linear(width, cfg.dim, bias=False)
        self.norm = nn.BatchNorm1d(cfg.dim)
        self.activation = nn.PReLU()
        self.projectors = nn.ModuleList(nn.Sequential(nn.Linear(cfg.dim, 2 * cfg.dim),
                                                      nn.BatchNorm1d(2 * cfg.dim), nn.PReLU(),
                                                      nn.Linear(2 * cfg.dim, cfg.dim))
                                        for _ in range(cfg.levels + 1))
        self.pools = nn.ModuleList(_PoolScores(cfg.pool, width, cfg.dim) for _ in range(cfg.levels))

    def forward(self, x, edge, weights, initial, rng):
        cfg = self.cfg
        linear = x @ self.encoder.weight.T
        ids = torch.arange(x.shape[0], device=x.device)
        op, degree = initial
        parent_ids, hidden, keep_rows, degrees = [ids], [], [], []
        projected = linear
        for level in range(cfg.levels + 1):
            propagated = torch.sparse.mm(op, projected)
            if level:
                # Coarse graphs have different feature moments. Use their own
                # transductive batch statistics with the shared learned affine
                # transform. Only full-resolution observations update the
                # buffers used to export the full-resolution embeddings.
                normalized = F.batch_norm(propagated, None, None, self.norm.weight,
                                          self.norm.bias, training=True, eps=self.norm.eps)
            else:
                normalized = self.norm(propagated)
            h = self.activation(normalized)
            hidden.append(h)
            degrees.append(degree)
            if level == cfg.levels:
                break
            score = self.pools[level](x, ids, h, op, degree, rng)
            count = _keep_count(len(ids), cfg.keep_ratio)
            # Stable order resolves ties by the original row ID.
            keep = torch.argsort(score, descending=True, stable=True)[:count].sort().values
            edge, weights = _induce(edge, weights, len(ids), keep)
            keep_rows.append(keep)
            ids = ids[keep]
            parent_ids.append(ids)
            projected = linear[ids]
            if cfg.pool != "random":
                # The score must affect the graph loss through more than a hard
                # sort. Unit-centered gates preserve scale at a neutral score.
                projected = projected * (2 * score[keep].sigmoid())[:, None]
            op, degree = _propagator(edge, weights, count, cfg.propagation)
        return hidden, parent_ids, keep_rows, degrees


def _keep_count(n, ratio):
    if n < 3:
        raise ValueError("pooling needs at least three parent nodes to retain two and discard one")
    return max(2, min(n - 1, math.ceil(n * ratio)))


def _hicr(parent, child, keep):
    var_loss = F.mse_loss(parent.var(0), child.var(0))
    selected = parent[keep]
    centered = selected - selected.mean(0)
    cross = (centered.T @ (child - child.mean(0))) / (len(parent) - 1)
    return var_loss + cross.square().mean()


def _info_nce(q, target, ids, negative_ids, temperature, extra):
    """Log-sum-exp over a frozen target bank, with bounded forward/backward memory.

    For each normalized query the derivative is (softmax-weighted target -
    positive target) / temperature. Computing that first derivative directly
    avoids retaining every pairwise score tensor for the backward pass.
    If 'extra' is set, the last sampled negative replaces a sampled self ID.
    """
    with torch.no_grad():
        gradients = torch.empty_like(q)
        total = q.new_zeros(())
        for first in range(0, len(q), 512):
            rows = slice(first, first + 512)
            query, anchors = q[rows], ids[rows]
            positive = target[anchors]
            pos_score = (query * positive).sum(1) / temperature
            maximum = pos_score
            mass = torch.ones_like(maximum)
            weighted = positive.clone()
            replace = torch.zeros_like(anchors, dtype=torch.bool)
            for start in range(0, len(negative_ids), 1024):
                key_ids = negative_ids[start:start + 1024]
                keys = target[key_ids]
                scores = (query @ keys.T) / temperature
                own_id = anchors[:, None] == key_ids[None, :]
                scores.masked_fill_(own_id, -torch.inf)
                replace |= own_id.any(1)
                larger = torch.maximum(maximum, scores.amax(1))
                left = (maximum - larger).exp()
                right = (scores - larger[:, None]).exp()
                mass = mass * left + right.sum(1)
                weighted = weighted * left[:, None] + right @ keys
                maximum = larger
            if extra is not None:
                key = target[extra]
                score = ((query * key).sum(1) / temperature).masked_fill(~replace, -torch.inf)
                larger = torch.maximum(maximum, score)
                left, right = (maximum - larger).exp(), (score - larger).exp()
                mass = mass * left + right
                weighted = weighted * left[:, None] + right[:, None] * key
                maximum = larger
            total += (maximum - pos_score + mass.log()).sum()
            gradients[rows] = (weighted / mass[:, None] - positive) / (temperature * len(q))
    return total / len(q) + ((q - q.detach()) * gradients).sum()


def _coarse_loss(q, target, ids, cfg, rng):
    if cfg.ablation == "no_rn":
        return -(q * target[ids]).sum(dim=1).mean() / cfg.temperature
    if cfg.ablation == "no_se":
        # All nodes except the positive are eligible under instance discrimination.
        candidates = torch.arange(len(target), device=q.device)
    else:
        discarded = torch.ones(len(target), dtype=torch.bool, device=q.device)
        discarded[ids] = False
        candidates = torch.where(discarded)[0]
    extra = None
    if cfg.negatives and cfg.negatives < len(candidates):
        ordered = torch.randperm(len(candidates), device=q.device, generator=rng)
        if cfg.ablation == "no_se":
            extra = candidates[ordered[cfg.negatives]]
        candidates = candidates[ordered[:cfg.negatives]]
    return _info_nce(q, target, ids, candidates, cfg.temperature, extra)


def _loss(net, hidden, ids, rows, target, cfg, rng):
    q = F.normalize(net.projectors[0](hidden[0]), dim=1)
    # Eq. 3 differs from negative cosine / tau by a constant log(N).
    fine = -(q * target).sum(1).mean() / cfg.temperature
    coarse, hicr = fine.new_zeros(()), fine.new_zeros(())
    for level, keep in enumerate(rows, start=1):
        if cfg.ablation != "no_mgc" and cfg.coarse_weight:
            proj = F.normalize(net.projectors[level](hidden[level]), dim=1)
            coarse = coarse + _coarse_loss(proj, target, ids[level], cfg, rng) / len(rows)
        if cfg.ablation != "no_hicr" and cfg.hicr_weight:
            hicr = hicr + _hicr(hidden[level - 1], hidden[level], keep) / len(rows)
    total = cfg.fine_weight * fine + cfg.coarse_weight * coarse + cfg.hicr_weight * hicr
    return total, (fine.detach(), coarse.detach(), hicr.detach())


def fit_representation(adjacency, features, config, *, seed, device):
    """Fit from topology/features only and return original-order embeddings and pool assignments."""
    device = torch.device(device)
    x, edge, weights = _prepare_inputs(adjacency, features, device)
    n = x.shape[0]
    for _ in range(config.levels):
        n = _keep_count(n, config.keep_ratio)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        net = _Hierarchy(x.shape[1], config)
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=config.lr, weight_decay=1e-5)
    initial = _propagator(edge, weights, x.shape[0], config.propagation)
    pool_rng = torch.Generator(device=device).manual_seed(seed)
    negative_rng = torch.Generator(device=device).manual_seed(seed + 1)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    target, last_loss = None, None
    times = []
    for epoch in range(config.epochs):
        started = perf_counter()
        opt.zero_grad(set_to_none=True)
        hidden, ids, rows, degrees = net(x, edge, weights, initial, pool_rng)
        current = F.normalize(hidden[0].detach(), dim=1)
        loss, terms = _loss(net, hidden, ids, rows, current if target is None else target,
                            config, negative_rng)
        loss.backward()
        if epoch + 1 == config.epochs:
            scorer_gradient_norms = []
            for pool in net.pools:
                values = [p.grad.detach().square().sum() for p in pool.parameters() if p.grad is not None]
                scorer_gradient_norms.append(torch.stack(values).sum().sqrt() if values else None)
        opt.step()
        target, last_loss = current, loss.detach()
        del hidden, ids, rows, degrees, loss
        if cuda:
            torch.cuda.synchronize(device)
        times.append(perf_counter() - started)
    peak = int(torch.cuda.max_memory_allocated(device)) if cuda else None
    if not torch.isfinite(last_loss).item():
        raise FloatingPointError("nonfinite final unsupervised objective")
    net.eval()
    pool_rng.manual_seed(seed)
    with torch.no_grad():
        hidden, ids, rows, degrees = net(x, edge, weights, initial, pool_rng)
        embedding = hidden[0].cpu().numpy()
        if not np.isfinite(embedding).all():
            raise FloatingPointError("nonfinite full-resolution embedding")
        layers = []
        for parent, keep, degree, grad_norm in zip(ids, rows, degrees, scorer_gradient_norms):
            mask = torch.zeros(len(parent), device=device, dtype=torch.bool)
            mask[keep] = True
            layers.append({"retained": len(keep), "discarded": len(parent) - len(keep),
                           "scorer_last_step_gradient_l2": grad_norm.item() if grad_norm is not None else None,
                           "retained_mean_parent_weighted_degree": degree[mask].mean().item(),
                           "discarded_mean_parent_weighted_degree": degree[~mask].mean().item()})
    statistics = {"implementation": "local hierarchical contrastive encoder with differentiable pool gates",
                  "operator_source": "local implementation guided by HPoolGCL paper and released loss functions",
                  "operator_scope": "induced downsampling only",
                  "learnable_pool": config.pool != "random" and config.levels > 0,
                  "score_learning": ("uniform resampling each epoch with no scorer parameters"
                                     if config.pool == "random" else
                                     "retained features are multiplied by 2*sigmoid(score) before propagation; "
                                     "coarse contrast supplies gradients to the scorer with HiCR disabled"),
                  "target_update": "previous step's detached full-resolution normalized embedding",
                  "negative_cap": config.negatives, "final_training_loss": last_loss.item(),
                  "final_unweighted_loss_terms": dict(zip(("fine", "coarse", "hicr"),
                                                          (t.item() for t in terms))),
                  "layers": layers, "embedding_bytes": embedding.nbytes,
                  "pool_description": {"sag": "SAGPool-style one-hop graph propagation of learned embedding scores",
                                       "random": "uniform subset without replacement from the parent graph",
                                       "topk": "Table 8 feature-based TopK ranking with a learned unit raw-feature direction",
                                       "gpool": "gPool-style projection of graph embeddings onto a learned unit vector",
                                       "mvpool": "MVPool approximation using per-node attention over learned projection, "
                                                 "log weighted degree and neighbor feature agreement"}[config.pool]}
    return PoolResult(embedding, tuple(level.cpu().numpy() for level in ids[1:]), statistics, times, peak)
