"""Frozen, label-free node features fitted to a weighted representative graph."""

import numpy as np
from scipy import linalg, sparse
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_info, threadpool_limits


def _attribute_input(features, dim, seed):
    if sparse.issparse(features):
        x = sparse.csr_matrix(features, dtype=np.float32, copy=True)
        x.sum_duplicates()
        x.eliminate_zeros()
        if not np.isfinite(x.data).all():
            raise ValueError("features contain nonfinite values")
        frequency = np.bincount(x.indices, minlength=x.shape[1])
        idf = 1 + np.log((1 + x.shape[0]) / (1 + frequency))
        x.data *= idf[x.indices].astype(np.float32)
    else:
        x = np.array(features, dtype=np.float32, copy=True, order="C")
        if not np.isfinite(x).all():
            raise ValueError("features contain nonfinite values")
        x -= x.mean(axis=0)
    x = normalize(x, norm="l2", axis=1, copy=False)
    # Diffuse all dimensions on graphs with moderate input width. Limit the
    # dense working set on high-dimensional bag-of-words graphs.
    if x.shape[1] > max(1024, 4 * dim):
        width = min(x.shape[0], x.shape[1], max(384, 3 * dim))
        left, sigma, _ = randomized_svd(x, n_components=width, n_iter=4, random_state=seed)
        return np.asarray(left * sigma, dtype=np.float32, order="C")
    return x.toarray() if sparse.issparse(x) else x


def _coordinates(x, dim):
    # Partial whitening limits the dominance of frequent directions without
    # magnifying numerically null dimensions. Each view has unit row norm.
    centered = x - x.mean(axis=0)
    width = min(dim, *centered.shape)
    gram = centered.T @ centered
    values, basis = linalg.eigh(gram, subset_by_index=(len(gram) - width, len(gram) - 1),
                                check_finite=False)
    floor = max(float(values[-1]) * 1e-4, 1e-12)
    z = centered @ (basis[:, ::-1] / np.maximum(values[::-1], floor) ** .25)
    return normalize(np.ascontiguousarray(z, dtype=np.float32), copy=False)


def _operators(adjacency):
    a = sparse.csr_matrix(adjacency, dtype=np.float32, copy=True)
    a.sum_duplicates()
    if not np.isfinite(a.data).all() or (a.data < 0).any() or (a != a.T).nnz:
        raise ValueError("expected a finite nonnegative undirected adjacency")
    a.setdiag(0)
    a.eliminate_zeros()
    degree = np.asarray(a.sum(axis=1)).ravel()
    inverse = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
    # A fixed lazy probability keeps weakly weighted coarse graphs from being
    # overwhelmed by the artificial unit self-loop used by a GCN.
    stay = np.where(degree > 0, .15, 1.).astype(np.float32)
    walk = (sparse.diags(stay) + sparse.diags(.85 * inverse) @ a).tocsr()
    d = sparse.diags(np.sqrt(inverse))
    symmetric = (sparse.diags(stay) + .85 * (d @ a @ d)).tocsr()
    return walk, symmetric


def _attribute_views(x, walk, dim):
    views = {"attribute": _coordinates(x, dim)}
    h = x
    far = np.zeros_like(x)
    for hop in range(1, 9):
        h = walk @ h
        if hop == 1:
            near = h
        elif hop == 2:
            views["near"] = _coordinates(.5 * (near + h), dim)
            del near
        elif hop in (3, 5, 8):
            far += h / 3
    views["far"] = _coordinates(far, dim)
    return views


def _topology_view(operator, dim, rng):
    # A random sketch of weighted random-walk neighbourhoods. The symmetric
    # normalization controls hub magnitude in the propagated random signals.
    width = min(operator.shape[0], max(96, 2 * dim))
    h = rng.standard_normal((operator.shape[0], width), dtype=np.float32)
    mixed = np.zeros_like(h)
    for hop in range(1, 9):
        h = operator @ h
        if hop in (2, 4, 8):
            mixed += normalize(h, copy=True) / 3
    return _coordinates(mixed, dim)


def _local_kernel(near, far, dim, rng):
    # Landmark Nyström approximation to exp(-2 ||u-v||²), where u contains
    # equally weighted unit near and far features. The landmarks are unlabeled.
    u = np.column_stack([near, far]) / np.sqrt(np.float32(2))
    nodes = u.shape[0]
    landmark_ids = rng.choice(nodes, size=min(nodes, 3 * dim), replace=False)
    landmarks = u[landmark_ids]
    square_norm = np.sum(u * u, axis=1)
    landmark_norm = square_norm[landmark_ids]

    def kernel(rows, norms):
        distance = np.maximum(norms[:, None] + landmark_norm - 2 * (rows @ landmarks.T), 0.)
        return np.exp(-2 * distance)

    landmark_kernel = kernel(landmarks, landmark_norm)
    rank = min(len(landmarks), dim)
    bounds = (len(landmarks) - rank, len(landmarks) - 1)
    eig, basis = linalg.eigh(landmark_kernel, subset_by_index=bounds, check_finite=False)
    transform = basis / np.sqrt(np.maximum(eig, max(float(eig[-1]) * 1e-6, 1e-10)))
    output = np.empty((nodes, rank), dtype=np.float32)
    for first in range(0, nodes, 1024):
        rows = slice(first, first + 1024)
        output[rows] = kernel(u[rows], square_norm[rows]) @ transform
    output -= output.mean(axis=0)
    return normalize(output, copy=False)


def multiscale_views(adjacency, features, *, dim, seed):
    """Return attribute, near, far, topology and local_kernel views in input row order.

    All five blocks are float32 with at most dim channels. Callers lift the final
    fused embedding to original node rows using the stored ownership map.
    """
    if not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("dim must be a positive integer")
    if len(features.shape) != 2 or min(features.shape) < 1 or adjacency.shape != (features.shape[0],) * 2:
        raise ValueError("a square adjacency and aligned nonempty node features are required")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1501]))
    # Respect an outer single-threaded experiment. Cap local covariance and
    # eigensolver parallelism to avoid oversubscription across encoder seeds.
    threads = min([4] + [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"])
    with threadpool_limits(limits=threads, user_api="blas"):
        walk, symmetric = _operators(adjacency)
        x = _attribute_input(features, dim, seed)
        views = _attribute_views(x, walk, dim)
        views["topology"] = _topology_view(symmetric, dim, rng)
        views["local_kernel"] = _local_kernel(views["near"], views["far"], dim, rng)
    return views
