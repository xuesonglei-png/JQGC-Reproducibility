"""Connected proposals using the degree-weighted, zero-hop probe error."""

from heapq import heapify, heappop, heappush

import numpy as np
from scipy import sparse

from .structure import Partition, _assign


def _inputs(partition, probe, degree):
    probe = np.asarray(probe, dtype=np.float64)
    degree = np.asarray(degree, dtype=np.float64)
    n = partition.owner.size
    if (probe.ndim != 2 or probe.shape[0] != n or not probe.shape[1]
            or not np.isfinite(probe).all() or degree.shape != (n,)
            or not np.isfinite(degree).all() or (degree <= 0).any()):
        raise ValueError("expected finite per-node probes and positive finite node masses")
    # Common factors do not affect the ordering of centers or merge costs.
    scale = np.max(np.abs(probe))
    signals = probe / scale if scale > 0 else probe
    return signals, degree / degree.max()


def _members(partition):
    ordered = np.argsort(partition.owner, kind="stable")
    return np.split(ordered, np.cumsum(np.bincount(partition.owner))[:-1])


def _closest(nodes, probe, mean, preferred):
    """Return closest probe to a centroid, retaining the incumbent on ties."""
    delta = probe[nodes] - mean
    squared = np.einsum("ij,ij->i", delta, delta)
    first = int(np.argmin(squared))  # nodes are in ascending original index order
    if preferred is not None:
        old = int(np.searchsorted(nodes, preferred))
        if old < nodes.size and nodes[old] == preferred and squared[old] == squared[first]:
            first = old
    return int(nodes[first]), float(squared[first])


def align_centers(partition, probe, degree):
    """Exactly minimize zero-hop SSE over real representatives for fixed ownership."""
    probe, weights = _inputs(partition, probe, degree)
    centers = partition.centers.copy()
    for ball, nodes in enumerate(_members(partition)):
        if nodes.size > 1:
            local = weights[nodes]
            mean = np.average(probe[nodes], axis=0, weights=local / local.max())
            centers[ball], _ = _closest(nodes, probe, mean, centers[ball])
    return Partition(centers, partition.owner, partition.history)


def refine_partition(lengths, partition, probe, degree):
    """Reassign in the new attribute metric from the inherited, component-covering anchors."""
    owner, _ = _assign(lengths, partition.centers)
    return align_centers(Partition(partition.centers, owner, partition.history), probe, degree)


def merge_batch(adjacency, partition, probe, degree, target_count, *, cpu_pool=None):
    """Greedily contract the adjacent pair with least true-anchor zero-hop SSE change.

    The score is the Ward increment plus the merged centroid's discretization
    cost, minus the two previous discretization costs. Each merged anchor is a
    member of its ball. A component's last ball has no legal neighbor and survives.
    """
    if not isinstance(target_count, (int, np.integer)) or target_count < 1:
        raise ValueError("target_count must be a positive integer")
    if target_count >= partition.centers.size:
        return align_centers(partition, probe, degree)
    probe, degree = _inputs(partition, probe, degree)
    groups = _members(partition)
    sizes = np.array([len(nodes) for nodes in groups])
    count = len(groups)
    centers = partition.centers.copy()
    mass = np.array([degree[nodes].sum() for nodes in groups])
    means = np.array([np.average(probe[nodes], axis=0, weights=degree[nodes] / degree[nodes].max())
                      for nodes in groups])
    penalty = np.zeros(count)
    for ball, nodes in enumerate(groups):
        centers[ball], squared = _closest(nodes, probe, means[ball], centers[ball])
        penalty[ball] = mass[ball] * squared

    history = list(partition.history)
    changed = np.flatnonzero(centers != partition.centers)
    if changed.size:
        history.append({"operation": "align_centers", "balls": changed.tolist(),
                        "old_centers": partition.centers[changed].tolist(),
                        "new_centers": centers[changed].tolist()})

    n = partition.owner.size
    if adjacency.shape != (n, n):
        raise ValueError("adjacency and ownership have incompatible sizes")
    edges = sparse.triu(adjacency, k=1, format="coo")
    edges.eliminate_zeros()
    neighborhoods = [set() for _ in groups]
    for left, right in zip(partition.owner[edges.row], partition.owner[edges.col]):
        if left != right:
            neighborhoods[left].add(right)
            neighborhoods[right].add(left)

    version = np.zeros(count, dtype=np.int64)

    def proposal(a, b):
        a, b = sorted((a, b))
        total = mass[a] + mass[b]
        difference = means[b] - means[a]
        mean = means[a] + difference * (mass[b] / total)
        ward = mass[b] * (mass[a] / total) * np.dot(difference, difference)
        # Absorb the smaller region, making history storage bounded by N log N.
        target, source = (a, b) if groups[a].size >= groups[b].size else (b, a)
        ca, sa = _closest(groups[target], probe, mean, centers[target])
        cb, sb = _closest(groups[source], probe, mean, None)
        center = ca if (sa, ca != centers[target], ca) <= (sb, True, cb) else cb
        cost = ward + total * min(sa, sb) - penalty[a] - penalty[b]
        return (float(cost), a, b, int(version[a]), int(version[b]), target, source, center)

    def score_pairs(pairs):
        left, right = np.sort(np.asarray(pairs), axis=1).T
        left_is_target = sizes[left] >= sizes[right]
        target = np.where(left_is_target, left, right)
        source = np.where(left_is_target, right, left)
        total = mass[left] + mass[right]
        delta = means[right] - means[left]
        centroid = means[left] + delta * (mass[right] / total)[:, None]
        ward = mass[right] * (mass[left] / total) * np.array([np.dot(row, row) for row in delta])

        # Find the nearest actual member among both balls. At exact ties the
        # target's previous center comes first, followed by original node ID.
        member_count = sizes[target] + sizes[source]
        starts = np.r_[0, np.cumsum(member_count[:-1])]
        pair_id = np.repeat(np.arange(len(pairs)), member_count)
        members = np.concatenate([np.concatenate((groups[a], groups[b])) for a, b in zip(target, source)])
        residual = probe[members] - centroid[pair_id]
        squared = np.einsum("ij,ij->i", residual, residual)
        closest = np.minimum.reduceat(squared, starts)
        incumbent = centers[target][pair_id]
        keys = np.where(members == incumbent, -1, members)
        tied = np.where(squared == closest[pair_id], keys, partition.owner.size)
        chosen = np.minimum.reduceat(tied, starts)
        center = np.where(chosen == -1, centers[target], chosen)
        cost = ward + total * closest - penalty[left] - penalty[right]
        return list(zip(cost.tolist(), left.tolist(), right.tolist(), version[left].tolist(),
                        version[right].tolist(), target.tolist(), source.tolist(), center.tolist()))

    def proposals(pairs):
        if cpu_pool is None:
            for a, b in pairs:
                yield proposal(a, b)
            return
        # Bound the member-by-probe temporary for each batch even when balls
        # become large late in the contraction.
        max_members = max(1, 262_144 // probe.shape[1])
        blocks, block, members = [], [], 0
        for a, b in pairs:
            pair_members = sizes[a] + sizes[b]
            if block and (len(block) == 256 or members + pair_members > max_members):
                blocks.append(block)
                block, members = [], 0
                if len(blocks) == 32:
                    for scored in cpu_pool.map(score_pairs, blocks):
                        yield from scored
                    blocks.clear()
            block.append((a, b))
            members += pair_members
        if block:
            blocks.append(block)
        if len(blocks) == 1:
            if len(blocks[0]) == 1:
                yield proposal(*blocks[0][0])
            else:
                yield from score_pairs(blocks[0])
        elif blocks:
            for scored in cpu_pool.map(score_pairs, blocks):
                yield from scored

    queue = list(proposals((a, b) for a in range(count) for b in neighborhoods[a] if a < b))
    heapify(queue)
    remaining = count
    while queue and remaining > target_count:
        _, a, b, va, vb, target, source, center = heappop(queue)
        if version[a] != va or version[b] != vb:
            continue
        total = mass[a] + mass[b]
        mean = means[a] + (means[b] - means[a]) * (mass[b] / total)
        history.append({"operation": "merge", "source_center": int(centers[source]),
                        "target_center": int(centers[target]), "new_center": center,
                        "absorbed": groups[source].tolist()})
        groups[target] = np.sort(np.concatenate((groups[target], groups[source])))
        groups[source] = None
        sizes[target] += sizes[source]
        sizes[source] = 0
        centers[target], means[target], mass[target] = center, mean, total
        delta = probe[center] - mean
        penalty[target] = total * np.dot(delta, delta)
        version[a] += 1
        version[b] += 1
        neighbors = (neighborhoods[a] | neighborhoods[b]) - {a, b}
        for neighbor in neighbors:
            neighborhoods[neighbor].discard(source)
            neighborhoods[neighbor].add(target)
        neighborhoods[source].clear()
        neighborhoods[target] = neighbors
        for candidate in proposals((target, neighbor) for neighbor in neighbors):
            heappush(queue, candidate)
        remaining -= 1

    owner = np.empty(n, dtype=np.intp)
    active = [ball for ball in range(count) if groups[ball] is not None]
    for ball, previous in enumerate(active):
        owner[groups[previous]] = ball
    return Partition(centers[active], owner, tuple(history))
