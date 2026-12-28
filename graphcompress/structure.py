"""Connected representatives and mass-preserving coarsening of undirected graphs."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import DisjointSet
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.special import expit


class CoarseFlowOverflow(FloatingPointError):
    """This partition aggregates more flow than a float64 deployment can store."""


@dataclass(frozen=True)
class Partition:
    centers: np.ndarray
    owner: np.ndarray
    history: tuple[dict, ...] = ()

    def __post_init__(self):
        centers, owner = np.asarray(self.centers), np.asarray(self.owner)
        for array in (centers, owner):
            if array.ndim != 1 or array.dtype.kind not in "iu" or not array.size:
                raise ValueError("centers and owner must be nonempty integer vectors")
        if (centers.min() < 0 or centers.max() >= owner.size or owner.min() < 0
                or owner.max() >= centers.size
                or not np.array_equal(owner[centers], np.arange(centers.size))):
            raise ValueError("each center must belong to its own ball")
        object.__setattr__(self, "centers", centers.astype(np.intp, copy=False))
        object.__setattr__(self, "owner", owner.astype(np.intp, copy=False))


def make_metric(adjacency, transition, standardized, features, alpha, *, cpu_pool=None):
    """Compute path lengths on the original support and the two-view embedding."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    features = np.asarray(features)
    standardized = np.asarray(standardized)
    if (features.ndim != 1 or features.dtype.kind not in "iu" or not features.size
            or features.min() < 0 or features.max() >= standardized.shape[1]
            or np.unique(features).size != features.size):
        raise ValueError("features must contain distinct valid column indices")
    selected = standardized[:, features].astype(np.float64, copy=False)
    if cpu_pool is None:
        embedding = np.column_stack((selected, transition @ selected))
    else:
        selected = np.ascontiguousarray(selected)
        embedding = np.empty((len(selected), 2 * len(features)))
        embedding[:, :len(features)] = selected

        def propagate(start):
            rows = slice(start, start + 256)
            embedding[rows, len(features):] = transition[rows] @ selected

        list(cpu_pool.map(propagate, range(0, len(selected), 256)))
    upper = sparse.triu(adjacency, k=1, format="coo")
    upper.eliminate_zeros()
    distances = np.empty(upper.nnz, dtype=np.float64)
    # A block bounds temporary allocation on wide, sparse graphs.
    block_size = max(1, 1_000_000 // embedding.shape[1])
    def measure(start):
        sl = slice(start, start + block_size)
        distances[sl] = np.linalg.norm(embedding[upper.row[sl]] - embedding[upper.col[sl]], axis=1)

    starts = range(0, upper.nnz, block_size)
    distribute = map if cpu_pool is None else cpu_pool.map
    for _ in distribute(measure, starts):
        pass
    if upper.nnz:
        distances = alpha + (1 - alpha) * distances / max(distances.mean(), 1e-12)
    lengths = sparse.csr_matrix((distances, (upper.row, upper.col)), shape=adjacency.shape)
    return (lengths + lengths.T).tocsr(), embedding


def _assign(lengths, centers):
    """Multi-source shortest paths, with source node ID as the deterministic tie key."""
    n = lengths.shape[0]
    distance = np.full(n, np.inf)
    owner = np.full(n, -1, dtype=np.intp)
    queue = []
    for ball, center in enumerate(centers):
        distance[center], owner[center] = 0.0, ball
        heappush(queue, (0.0, int(center), int(center), ball))
    while queue:
        cost, source, node, ball = heappop(queue)
        if cost != distance[node] or ball != owner[node]:
            continue
        for edge in range(lengths.indptr[node], lengths.indptr[node + 1]):
            neighbor = lengths.indices[edge]
            proposed = cost + lengths.data[edge]
            if proposed < distance[neighbor] or (
                proposed == distance[neighbor] and source < centers[owner[neighbor]]
            ):
                distance[neighbor], owner[neighbor] = proposed, ball
                heappush(queue, (proposed, source, neighbor, ball))
    if (owner < 0).any():
        raise ValueError("every connected component needs a center")
    return owner, distance


def _medoid(lengths, members, old, limit):
    """Read distances on the *full* graph even when comparing only ball members."""
    if members.size == 1:
        return int(old)
    candidates = members
    if limit is not None and members.size > limit:
        # Spaced member IDs make the candidate cap deterministic. Always include old.
        candidates = members[np.linspace(0, members.size - 1, num=limit, dtype=int)]
    candidates = np.concatenate(([old], candidates[candidates != old]))
    best, best_cost = int(old), np.inf
    # Batch a few runs for speed; never allocate an N by N distance matrix.
    batch = max(1, min(16, 1_000_000 // lengths.shape[0]))
    for start in range(0, len(candidates), batch):
        sources = candidates[start:start + batch]
        distances = dijkstra(lengths, directed=False, indices=sources)
        totals = distances[:, members].sum(axis=1)
        idx = int(np.argmin(totals))
        if totals[idx] < best_cost:
            best, best_cost = int(sources[idx]), float(totals[idx])
    return best


def fit_partition(lengths, count, seed, max_iter=12, candidate_limit=16):
    """Seed per component, then alternate global shortest-path assignment and medoids."""
    lengths = sparse.csr_matrix(lengths)
    n = lengths.shape[0]
    if (n == 0 or lengths.shape != (n, n) or not np.isfinite(lengths.data).all()
            or (lengths.data <= 0).any() or (lengths != lengths.T).nnz):
        raise ValueError("lengths must be a nonempty symmetric graph with positive edge lengths")
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= n:
        raise ValueError("invalid center count")
    if max_iter < 0 or (candidate_limit is not None and candidate_limit < 1):
        raise ValueError("invalid iteration or medoid candidate limit")
    if count == n:
        return Partition(np.arange(n), np.arange(n))
    component_count, component = connected_components(lengths, directed=False)
    if count < component_count:
        raise ValueError(f"at least {component_count} centers required for full coverage")
    rng = np.random.default_rng(seed)
    members_by_component = np.split(np.argsort(component, kind="stable"),
                                    np.cumsum(np.bincount(component))[:-1])
    centers = [int(rng.choice(members)) for members in members_by_component]
    if len(centers) < count:
        nearest = dijkstra(lengths, directed=False, indices=centers, min_only=True)
        while len(centers) < count:
            weights = np.square(nearest / nearest.max())
            new_center = int(rng.choice(n, p=weights / weights.sum()))
            centers.append(new_center)
            nearest = np.minimum(nearest, dijkstra(lengths, directed=False, indices=new_center))
    centers = np.sort(centers)
    owner, _ = _assign(lengths, centers)
    for _ in range(max_iter):
        groups = np.split(np.argsort(owner, kind="stable"), np.cumsum(np.bincount(owner))[:-1])
        updated = np.array([_medoid(lengths, nodes, old, candidate_limit)
                            for nodes, old in zip(groups, centers)])
        if np.array_equal(updated, centers):
            break
        centers = updated
        owner, _ = _assign(lengths, centers)
    return Partition(centers, owner)


def _small_ball_cut(sizes):
    values, freqs = np.unique(sizes, return_counts=True)
    if values.size == 1:
        return None
    counts = freqs.cumsum()[:-1]
    sums = np.cumsum(freqs * np.log(values))
    left_mean = sums[:-1] / counts
    right_mean = (sums[-1] - sums[:-1]) / (freqs.sum() - counts)
    between = counts * (freqs.sum() - counts) * (left_mean - right_mean) ** 2
    return values[np.argmax(between)]


def merge_small(lengths, partition, *, candidate_limit=16):
    """Propose a single Otsu-nominated absorption by an adjacent ball."""
    centers, owner = partition.centers, partition.owner
    sizes = np.bincount(owner)
    cutoff = _small_ball_cut(sizes)
    if cutoff is None:
        return None
    for source in np.lexsort((centers, sizes)):
        if sizes[source] > cutoff:
            break
        nodes = np.flatnonzero(owner == source)
        neighbors = np.unique(owner[lengths[nodes].indices])
        allowed = neighbors[(neighbors != source) & (sizes[neighbors] >= sizes[source])]
        if not allowed.size:
            continue
        distance = dijkstra(lengths, directed=False, indices=centers[source])
        destination = allowed[np.lexsort((centers[allowed], distance[centers[allowed]]))[0]]
        merged = np.flatnonzero((owner == destination) | (owner == source))
        new_center = _medoid(lengths, merged, centers[destination], candidate_limit)
        new_centers = centers.copy()
        new_centers[destination] = new_center
        new_owner = np.where(owner == source, destination, owner)
        new_owner -= new_owner > source
        event = {"operation": "merge", "source_center": int(centers[source]),
                 "target_center": int(centers[destination]), "new_center": new_center,
                 "absorbed": nodes.tolist()}
        return Partition(np.delete(new_centers, source), new_owner, partition.history + (event,))
    return None


def split_ball(lengths, partition, ball_id, *, candidate_limit=16):
    """Propose two connected children using a two-source search in the induced graph."""
    if not 0 <= ball_id < len(partition.centers):
        raise ValueError("invalid ball id")
    nodes = np.flatnonzero(partition.owner == ball_id)
    if nodes.size < 2:
        return None
    induced = lengths[nodes][:, nodes].tocsr()
    local_center = int(np.searchsorted(nodes, partition.centers[ball_id]))
    dist = dijkstra(induced, directed=False, indices=local_center)
    second = int(np.argmax(dist))
    local_owner, _ = _assign(induced, np.array([local_center, second]))
    old_child = nodes[local_owner == 0]
    new_child = nodes[local_owner == 1]
    new_owner = partition.owner.copy()
    new_owner[new_child] = partition.centers.size
    first_center = _medoid(lengths, old_child, nodes[local_center], candidate_limit)
    second_center = _medoid(lengths, new_child, nodes[second], candidate_limit)
    new_centers = np.append(partition.centers, second_center)
    new_centers[ball_id] = first_center
    event = {"operation": "split", "source_center": int(partition.centers[ball_id]),
             "child_centers": [first_center, second_center], "new_child": new_child.tolist()}
    return Partition(new_centers, new_owner, partition.history + (event,))


def _edge_support(flow, fraction):
    edges = sparse.triu(flow, k=1, format="coo")
    if fraction == 1 or edges.nnz == 0:
        return edges.row, edges.col, edges.data
    order = np.lexsort((edges.col, edges.row, -edges.data))
    sets = DisjointSet(range(flow.shape[0]))
    tree, surplus = [], []
    for idx in order:
        if sets.merge(int(edges.row[idx]), int(edges.col[idx])):
            tree.append(idx)
        else:
            surplus.append(idx)
    selected = np.array(tree + surplus[:int(np.floor(len(surplus) * fraction))], dtype=np.intp)
    return edges.row[selected], edges.col[selected], edges.data[selected]


def _retained_weights(looped, partition, embedding, left, right, weights, strength, count, temp, *, cpu_pool=None):
    absorbed = [node for event in partition.history for node in event.get("absorbed", ())]
    pool = np.setdiff1d(np.asarray(absorbed, dtype=np.intp), partition.centers)
    if not pool.size or count == 0:
        return weights
    if pool[0] < 0 or pool[-1] >= partition.owner.size:
        raise ValueError("absorption history contains an invalid node id")
    _, component = connected_components(looped, directed=False)
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    unit = np.divide(embedding, norm, out=np.zeros_like(embedding, dtype=float), where=norm > 0)
    centers = partition.centers
    directions = np.concatenate((left, right))
    targets = np.concatenate((right, left))
    sort = np.argsort(directions, kind="stable")
    groups = np.split(sort, np.cumsum(np.bincount(directions, minlength=centers.size))[:-1])
    rho = np.ones(directions.size)
    def reweight(entry):
        ball, indices = entry
        if not indices.size:
            return
        eligible = pool[(component[pool] == component[centers[ball]]) & (partition.owner[pool] != ball)]
        if not eligible.size:
            return
        similarities = unit[eligible] @ unit[centers[ball]]
        # Identical scores contribute identical mass, independent of which tied node is used.
        top = np.partition(similarities, -min(count, similarities.size))[-count:]
        largest = top.max()
        positive = unit[centers[targets[indices]]] @ unit[centers[ball]]
        with np.errstate(over="ignore", under="ignore"):
            log_mass = np.log(np.exp((top - largest) / temp).sum())
            rho[indices] = expit((positive - largest) / temp - log_mass)

    # The groups contain disjoint positions in rho, so each worker can publish
    # its weights without affecting another ball's inputs or reduction order.
    if cpu_pool is None:
        for entry in enumerate(groups):
            reweight(entry)
    else:
        for _ in cpu_pool.map(reweight, enumerate(groups)):
            pass
    pair_mean = (rho[:left.size] + rho[left.size:]) * 0.5
    return weights * ((1.0 - strength) + strength * pair_mean)


def build_coarse(looped, partition, embedding, edge_fraction=1., contrast=0.,
                 negative_count=4, temperature=.5, *, cpu_pool=None):
    """Return symmetric coarse flow and its row-stochastic propagation operator.

    edge_fraction interpolates between the maximum spanning forest and all cross edges.
    Contrast is edge-local: one positive competes against eligible absorbed nodes.
    """
    if (not 0 <= edge_fraction <= 1 or not 0 <= contrast < 1
            or not isinstance(negative_count, (int, np.integer)) or negative_count < 0
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("invalid sparsification or contrast parameters")
    n, m = partition.owner.size, partition.centers.size
    looped = sparse.csr_matrix(looped, dtype=np.float64)
    embedding = np.asarray(embedding, dtype=np.float64)
    if looped.shape != (n, n) or embedding.ndim != 2 or embedding.shape[0] != n:
        raise ValueError("looped adjacency, embedding and ownership sizes must agree")
    if (not np.isfinite(looped.data).all() or (looped.data < 0).any()
            or not np.all(looped.diagonal() == 1) or (looped != looped.T).nnz):
        raise ValueError("looped adjacency must be finite, symmetric, nonnegative and include unit self-loops")
    assignment = sparse.csr_matrix((np.ones(n), (np.arange(n), partition.owner)), shape=(n, m))
    flow = (assignment.T @ looped @ assignment).tocsr()
    if not np.isfinite(flow.data).all():
        raise CoarseFlowOverflow("coarse flow exceeds the float64 range")
    if (flow != flow.T).nnz:
        # Summation order can differ by direction. Average without forming x + y,
        # which can overflow even if either direction and its midpoint are finite.
        upper = sparse.triu(flow, k=1, format="csr")
        reverse = sparse.triu(flow.T, k=1, format="csr")
        upper = upper + (reverse - upper) * .5
        flow = (upper + upper.T + sparse.diags(flow.diagonal())).tocsr()
    left, right, weights = _edge_support(flow, edge_fraction)
    if contrast and left.size:
        weights = _retained_weights(looped, partition, embedding, left, right, weights,
                                    contrast, negative_count, temperature, cpu_pool=cpu_pool)
    outer = sparse.csr_matrix((weights, (left, right)), shape=(m, m))
    flow_out = (outer + outer.T).tocsr()
    # Subtract per edge before summing. Taking the difference of two entire
    # row sums loses small self-loops and discarded edges beside large outflow.
    with np.errstate(over="ignore"):
        flow_out.setdiag(np.asarray((flow - flow_out).sum(axis=1)).ravel())
    flow_out.sort_indices()
    with np.errstate(over="ignore"):
        mass = np.asarray(flow_out.sum(axis=1)).ravel()
    if not np.isfinite(mass).all():
        raise CoarseFlowOverflow("coarse row mass exceeds the float64 range")
    return flow_out, flow_out.multiply((1 / mass)[:, None]).tocsr()
