"""Frozen diffusion readouts on a supplied message-passing operator."""

import numpy as np
from scipy import sparse


READOUTS = ("raw_sgc2", "raw_sgc4", "raw_sign")


def _project_features(features, dim, seed):
    n, d = features.shape
    if min(n, d, dim) < 1:
        raise ValueError("invalid feature or embedding dimensions")
    x = features.astype(np.float32, copy=False)
    basis = None
    # A single node has no directions to truncate. Keep its original coordinates.
    if d > 1024 and n > 1:
        from sklearn.decomposition import TruncatedSVD

        svd = TruncatedSVD(n_components=min(3 * dim, d - 1, n - 1), random_state=seed)
        x = svd.fit_transform(x)
        basis = svd.components_
    elif sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32), basis


def normalized_symmetric_operator(adjacency):
    """Add self-loops, then apply symmetric degree normalization."""
    graph = sparse.csr_matrix(adjacency, dtype=np.float32)
    looped = graph + sparse.eye(graph.shape[0], format="csr", dtype=np.float32)
    degree = np.asarray(looped.sum(axis=1)).ravel()
    inverse = np.divide(1., np.sqrt(degree), where=degree > 0,
                        out=np.zeros_like(degree, dtype=np.float32))
    scale = sparse.diags(inverse)
    return (scale @ looped @ scale).tocsr()


def depth_blocks_from_operator(operator, features):
    """Return zero-, two- and four-hop features in the coordinates of the supplied operator."""
    x = np.asarray(features, dtype=np.float32)
    operator = sparse.csr_matrix(operator, dtype=np.float32)
    if x.ndim != 2 or operator.shape != (x.shape[0], x.shape[0]):
        raise ValueError("operator and feature rows must have matching dimensions")
    near = operator @ (operator @ x)
    far = operator @ (operator @ near)
    return {"raw_input": x, "raw_sgc2": near, "raw_sgc4": far}


def readouts_from_operator(operator, features):
    """Compute the project's two-, four-hop and mixed readouts on one operator."""
    blocks = depth_blocks_from_operator(operator, features)
    x, near, far = blocks["raw_input"], blocks["raw_sgc2"], blocks["raw_sgc4"]
    return {"raw_sgc2": near, "raw_sgc4": far,
            "raw_sign": .1 * x + .4 * near + .5 * far}


def diffusion_readouts(adjacency, features, *, dim, seed):
    """Return two-hop, four-hop and mixed readouts on a symmetrically normalized graph."""
    n, _ = features.shape
    if adjacency.shape != (n, n):
        raise ValueError("invalid graph dimensions")
    x, _ = _project_features(features, dim, seed)
    operator = normalized_symmetric_operator(adjacency)
    return readouts_from_operator(operator, x)


def diffusion_readouts_with_basis(adjacency, features, *, dim, seed):
    """Also return the SVD decoder, or None for original-column readouts."""
    n, _ = features.shape
    if adjacency.shape != (n, n):
        raise ValueError("invalid graph dimensions")
    x, basis = _project_features(features, dim, seed)
    operator = normalized_symmetric_operator(adjacency)
    return readouts_from_operator(operator, x), basis


def operator_readouts_with_basis(operator, features, *, dim, seed):
    """Apply the same SGC2/SGC4 mixture to an already-normalized directed operator."""
    n, _ = features.shape
    operator = sparse.csr_matrix(operator, dtype=np.float32)
    if operator.shape != (n, n) or not np.isfinite(operator.data).all():
        raise ValueError("operator must be finite and match the feature rows")
    x, basis = _project_features(features, dim, seed)
    return readouts_from_operator(operator, x), basis
