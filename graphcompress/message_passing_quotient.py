"""Galerkin-style quotient features and directed message-passing operator."""

import numpy as np
from scipy import sparse


def cluster_average(features, owner, columns):
    """Apply QX to selected attributes, where Q averages rows in each cluster."""
    owner = np.asarray(owner, dtype=np.intp)
    columns = np.asarray(columns, dtype=np.intp)
    if (owner.ndim != 1 or not owner.size or owner.min() < 0
            or columns.ndim != 1 or not columns.size or columns.min() < 0
            or columns.max() >= features.shape[1] or owner.shape[0] != features.shape[0]):
        raise ValueError("invalid ownership or selected attribute columns")
    cluster_count = int(owner.max()) + 1
    counts = np.bincount(owner, minlength=cluster_count).astype(np.float32)
    if (counts == 0).any():
        raise ValueError("every representative must own at least one source node")
    membership = sparse.csr_matrix((np.ones(len(owner), dtype=np.float32),
                                    (np.arange(len(owner)), owner)),
                                   shape=(len(owner), cluster_count))
    averaging = (sparse.diags(1. / counts) @ membership.T).tocsr()
    selected = features[:, columns]
    if sparse.issparse(selected):
        return (averaging @ selected).tocsr().astype(np.float32)
    return np.asarray(averaging @ np.asarray(selected, dtype=np.float32), dtype=np.float32)


def message_passing_quotient(adjacency, owner):
    """Return Q S H for S=D^-1/2(A+I)D^-1/2 and H's hard owner map.

    The result intentionally remains directed. Re-symmetrizing it changes the
    compressed message-passing operator and invalidates this projection.
    """
    adjacency = sparse.csr_matrix(adjacency, dtype=np.float32)
    owner = np.asarray(owner, dtype=np.intp)
    if (adjacency.shape[0] != adjacency.shape[1] or owner.shape != (adjacency.shape[0],)
            or owner.size == 0 or owner.min() < 0 or not np.isfinite(adjacency.data).all()
            or (adjacency.data < 0).any()):
        raise ValueError("expected a finite nonnegative graph and a valid owner map")
    cluster_count = int(owner.max()) + 1
    counts = np.bincount(owner, minlength=cluster_count).astype(np.float32)
    if (counts == 0).any():
        raise ValueError("every representative must own at least one source node")
    membership = sparse.csr_matrix((np.ones(len(owner), dtype=np.float32),
                                    (np.arange(len(owner)), owner)),
                                   shape=(len(owner), cluster_count))
    looped = adjacency + sparse.eye(len(owner), dtype=np.float32, format="csr")
    degree = np.asarray(looped.sum(axis=1)).ravel()
    inverse = np.divide(1., np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    normalized = (sparse.diags(inverse) @ looped @ sparse.diags(inverse)).tocsr()
    averaging = (sparse.diags(1. / counts) @ membership.T).tocsr()
    return (averaging @ normalized @ membership).tocsr().astype(np.float32)
