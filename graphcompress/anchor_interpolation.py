"""Compile a shared sparse convex lift for frozen graph embeddings, without labels."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, islice
from pathlib import Path

import numpy as np
from scipy import sparse

from .diffusion_readout import READOUTS, _project_features, diffusion_readouts


def _index_dtype(count):
    return np.uint16 if count <= 2 ** 16 else np.uint32


@dataclass(frozen=True)
class AnchorLift:
    """Sparse corrections to a compressed graph's existing hard owner map."""

    owner: np.ndarray
    rows: np.ndarray
    secondary: np.ndarray
    weights: np.ndarray
    hard_fit_error: float
    fit_error: float
    tertiary: np.ndarray | None = None
    tertiary_weights: np.ndarray | None = None

    def __post_init__(self):
        third_arrays_valid = ((self.tertiary is None and self.tertiary_weights is None)
                              or (self.tertiary is not None and self.tertiary_weights is not None
                                  and self.tertiary.ndim == 1 and self.tertiary.dtype.kind in 'iu'
                                  and self.tertiary.shape == self.rows.shape
                                  and self.tertiary_weights.shape == self.rows.shape
                                  and self.tertiary_weights.dtype.kind == 'f'
                                  and np.isfinite(self.tertiary_weights).all()
                                  and np.all((self.tertiary_weights >= 0)
                                             & (self.tertiary_weights <= 1))))
        if (self.owner.ndim != 1 or not self.owner.size or self.owner.dtype.kind not in 'iu'
                or self.owner.min() < 0 or self.rows.dtype.kind not in 'iu'
                or self.secondary.dtype.kind not in 'iu' or self.rows.ndim != 1
                or self.secondary.shape != self.rows.shape or self.weights.shape != self.rows.shape
                or np.any(self.rows[1:] <= self.rows[:-1])
                or (self.rows.size and (self.rows.min() < 0 or self.rows.max() >= len(self.owner)
                                        or self.secondary.min() < 0 or self.secondary.max() > self.owner.max()))
                or not np.isfinite(self.weights).all() or np.any((self.weights <= 0) | (self.weights > 1))
                or not third_arrays_valid):
            raise ValueError('invalid anchor map')
        if self.tertiary is not None:
            if (self.rows.size and (self.tertiary.min() < 0 or self.tertiary.max() > self.owner.max())
                    or np.any(self.weights.astype(np.float64)
                              + self.tertiary_weights.astype(np.float64) > 1)
                    or np.any((self.tertiary_weights > 0) & (self.tertiary == self.owner[self.rows]))
                    or np.any((self.weights > 0) & (self.tertiary_weights > 0)
                              & (self.tertiary == self.secondary))):
                raise ValueError('invalid three-anchor coefficients')

    @property
    def nbytes(self):
        # The map archive includes two float64 fit diagnostics, but not the base owner map.
        size = self.rows.nbytes + self.secondary.nbytes + self.weights.nbytes + 16
        if self.tertiary is not None:
            size += self.tertiary.nbytes + self.tertiary_weights.nbytes
        return size

    def apply(self, compact):
        """Lift a quotient matrix or dictionary of views with one linear operator."""
        if isinstance(compact, dict):
            return {name: self.apply(matrix) for name, matrix in compact.items()}
        compact = np.asarray(compact, dtype=np.float32)
        if compact.ndim != 2 or self.owner.max() >= len(compact):
            raise ValueError('owner and quotient embedding have incompatible dimensions')
        result = compact[self.owner]
        primary = result[self.rows]
        weight = self.weights.astype(np.float32)[:, None]
        lifted = primary + weight * (compact[self.secondary] - primary)
        if self.tertiary is not None:
            third_weight = self.tertiary_weights.astype(np.float32)[:, None]
            lifted += third_weight * (compact[self.tertiary] - primary)
        result[self.rows] = lifted
        return result

    def save(self, path):
        arrays = dict(rows=self.rows, secondary=self.secondary, weights=self.weights,
                      fit_errors=np.array([self.hard_fit_error, self.fit_error], dtype=np.float64))
        if self.tertiary is not None:
            arrays['tertiary'] = self.tertiary
            arrays['tertiary_weights'] = self.tertiary_weights
        with Path(path).open('wb') as stream:
            np.savez_compressed(stream, **arrays)

    @classmethod
    def load(cls, path, owner):
        with np.load(path, allow_pickle=False) as values:
            hard_error, fitted_error = values['fit_errors']
            tertiary = values['tertiary'] if 'tertiary' in values.files else None
            tertiary_weights = values['tertiary_weights'] if 'tertiary_weights' in values.files else None
            return cls(np.asarray(owner), values['rows'], values['secondary'], values['weights'],
                       float(hard_error), float(fitted_error), tertiary, tertiary_weights)


def _quantize_simplex_weights(first, second):
    """Store feasible neighbor coefficients in fp16 without exceeding unit mass."""
    first = np.clip(np.asarray(first, dtype=np.float64), 0., 1.)
    second = np.clip(np.asarray(second, dtype=np.float64), 0., 1.)
    total = first + second
    over = total > 1.
    first[over] /= total[over]
    second[over] /= total[over]
    first = first.astype(np.float16)
    second = second.astype(np.float16)
    remaining = 1. - first.astype(np.float64)
    second = np.minimum(second.astype(np.float64), remaining).astype(np.float16)
    over = first.astype(np.float64) + second.astype(np.float64) > 1.
    if np.any(over):
        second[over] = np.nextafter(second[over], np.zeros(np.count_nonzero(over), dtype=np.float16))
    return first, second


def _pair_gain(dot_first, dot_second, gram_first, gram_second, gram_cross, first, second):
    return (2. * dot_first * first + 2. * dot_second * second
            - gram_first * first ** 2 - 2. * gram_cross * first * second
            - gram_second * second ** 2)


def _best_pair_weights(dot_first, dot_second, gram_first, gram_second, gram_cross):
    """Optimize each triangle's outer edge and interior for a row-by-pair block."""
    eps = np.finfo(np.float64).eps
    edge_length = gram_first - 2. * gram_cross + gram_second
    edge_scale = np.maximum(np.maximum(gram_first, gram_second), np.maximum(np.abs(gram_cross), 1e-24))
    first_edge = np.divide(dot_first - dot_second - gram_cross + gram_second, edge_length,
                           out=np.zeros_like(dot_first), where=edge_length > eps * edge_scale)
    first_edge = np.clip(first_edge, 0., 1.)
    second_edge = 1. - first_edge
    edge_gain = _pair_gain(dot_first, dot_second, gram_first, gram_second, gram_cross,
                          first_edge, second_edge)

    determinant = gram_first * gram_second - gram_cross ** 2
    determinant_scale = np.maximum(np.maximum(gram_first * gram_second, gram_cross ** 2), 1e-24)
    nonsingular = determinant > eps * determinant_scale
    first_inside = np.divide(dot_first * gram_second - dot_second * gram_cross, determinant,
                             out=np.zeros_like(dot_first), where=nonsingular)
    second_inside = np.divide(dot_second * gram_first - dot_first * gram_cross, determinant,
                              out=np.zeros_like(dot_second), where=nonsingular)
    valid = (nonsingular & (first_inside >= -1e-12) & (second_inside >= -1e-12)
             & (first_inside + second_inside <= 1. + 1e-12))
    inside_gain = _pair_gain(dot_first, dot_second, gram_first, gram_second, gram_cross,
                             first_inside, second_inside)
    use_inside = valid & (inside_gain > edge_gain)
    return (np.where(use_inside, np.clip(first_inside, 0., 1.), first_edge),
            np.where(use_inside, np.clip(second_inside, 0., 1.), second_edge))


@lru_cache(maxsize=16)
def _shortlist_pairs(count):
    return np.triu_indices(count, k=1)


def _pair_blocks(count):
    if count <= 16:
        yield _shortlist_pairs(count)
        return
    # Larger or unlimited shortlists use the same lexicographic order and bounded blocks.
    pairs = combinations(range(count), 2)
    while block := list(islice(pairs, 128)):
        yield np.asarray(block, dtype=np.intp).T


def _improve_with_pairs(candidates, direction, dot, group, gain, secondary, weights,
                        tertiary, tertiary_weights):
    """Update the quantized one-neighbor solution only for strictly better pairs."""
    if len(candidates) < 2:
        return
    gram = np.einsum('id,jd->ij', direction, direction, dtype=np.float64)
    for first_ids, second_ids in _pair_blocks(len(candidates)):
        gram_first = gram[first_ids, first_ids]
        gram_second = gram[second_ids, second_ids]
        gram_cross = gram[first_ids, second_ids]
        for start in range(0, len(group), 128):
            stop = min(start + 128, len(group))
            dot_first = dot[start:stop, first_ids]
            dot_second = dot[start:stop, second_ids]
            first, second = _best_pair_weights(dot_first, dot_second, gram_first, gram_second, gram_cross)
            first, second = _quantize_simplex_weights(first, second)
            pair_gain = _pair_gain(dot_first, dot_second, gram_first, gram_second, gram_cross,
                                   first.astype(np.float64), second.astype(np.float64))
            # argmax takes the first pair within a block. Strict comparison retains
            # the one-neighbor result and earlier blocks on exactly equal gains.
            winner = np.argmax(pair_gain, axis=1)
            block_gain = pair_gain[np.arange(stop - start), winner]
            rows = np.flatnonzero(block_gain > gain[start:stop])
            selected = winner[rows]
            graph_rows = group[start + rows]
            gain[start + rows] = block_gain[rows]
            secondary[graph_rows] = candidates[first_ids[selected]]
            weights[graph_rows] = first[rows, selected]
            tertiary[graph_rows] = candidates[second_ids[selected]]
            tertiary_weights[graph_rows] = second[rows, selected]


def _coarse_adjacency(adjacency, owner, m):
    """Construct a zero-contrast quotient if a weighted quotient is not supplied."""
    n = len(owner)
    membership = sparse.csr_matrix((np.ones(n, np.float32), (np.arange(n), owner)), shape=(n, m))
    looped = sparse.csr_matrix(adjacency, dtype=np.float32) + sparse.eye(n, format='csr', dtype=np.float32)
    flow = (membership.T @ looped @ membership).tocsr()
    scale = sparse.diags(flow.diagonal() ** -.5)
    upper = sparse.triu(scale @ flow @ scale, k=1, format='csr')
    return (upper + upper.T).tocsr()


def fit_anchor_lift(adjacency, features, owner, centers, columns, *, seed,
                    compact_adjacency=None, compact_features=None, sketch_dim=128, readout_dim=128,
                    anchor_count=2, max_pair_candidates=16, fit_objective="raw_sse"):
    """Fit one convex lift shared by all readouts. Hold the actual centers fixed.

    In a common Gaussian sketch of the full attribute space, approximate each
    noncenter's two-hop, four-hop and mixed full-graph signals by interpolating
    between quotient signals at its owner and neighboring representatives.
    With ``equal_relative_view_error``, normalize each readout view by its own
    full-graph Frobenius norm before fitting. With ``raw_sign_relative_error``,
    fit only the normalized raw-SIGN view used by the primary node classifier.
    The optimizer evaluates actual
    deployable fp16 coefficients, including the hard assignment as a feasible
    fallback. Compilation uses original A and X. Loading and applying the map
    need only the quotient vectors and owner map.
    """
    owner, centers, columns = (np.asarray(vector) for vector in (owner, centers, columns))
    n, p = features.shape
    m = len(centers)
    if (any(v.ndim != 1 or v.dtype.kind not in 'iu' or not len(v) for v in (owner, centers, columns))
            or owner.shape != (n,) or owner.min() < 0 or owner.max() >= m
            or centers.min() < 0 or centers.max() >= n or columns.min() < 0 or columns.max() >= p
            or not np.array_equal(owner[centers], np.arange(m)) or np.unique(columns).size != len(columns)
            or adjacency.shape != (n, n) or not 1 <= sketch_dim <= 1024
            or readout_dim < 1 or anchor_count not in (2, 3)
            or fit_objective not in {"raw_sse", "equal_relative_view_error", "raw_sign_relative_error"}
            or (max_pair_candidates is not None
                and (not isinstance(max_pair_candidates, (int, np.integer))
                     or max_pair_candidates < 2))):
        raise ValueError('invalid graph, maps or sketch dimension')
    if compact_adjacency is None:
        compact_adjacency = _coarse_adjacency(adjacency, owner, m)
    if compact_features is None:
        compact_features = features[centers][:, columns]
    if compact_adjacency.shape != (m, m) or compact_features.shape != (m, len(columns)):
        raise ValueError('quotient dimensions disagree with the maps')

    rng = np.random.default_rng(np.random.SeedSequence([seed, 91873]))
    directions = rng.standard_normal((p, sketch_dim), dtype=np.float32) / np.sqrt(np.float32(sketch_dim))

    # Deployment applies a separate SVD to each stored feature matrix when its
    # width exceeds 1024. Reconstruct those exact low-rank signals into the
    # original selected-column coordinates before applying a shared sketch.
    full_projected = compact_projected = None
    full_basis = compact_basis = None
    if p > 1024:
        full_projected, full_basis = _project_features(features, readout_dim, seed)
        full_sketch = full_projected @ (full_basis @ directions)
    else:
        full_sketch = np.asarray(features @ directions, dtype=np.float32)
    if len(columns) > 1024:
        compact_projected, compact_basis = _project_features(compact_features, readout_dim, seed)
        compact_sketch = compact_projected @ (compact_basis @ directions[columns])
    else:
        compact_sketch = np.asarray(compact_features @ directions[columns], dtype=np.float32)

    fine_views = diffusion_readouts(adjacency, full_sketch, dim=sketch_dim, seed=seed)
    coarse_views = diffusion_readouts(compact_adjacency, compact_sketch, dim=sketch_dim, seed=seed)
    if fit_objective in {"equal_relative_view_error", "raw_sign_relative_error"}:
        objective_views = ("raw_sign",) if fit_objective == "raw_sign_relative_error" else READOUTS
        view_scales = {
            name: max(float(np.linalg.norm(fine_views[name])), 1e-12)
            for name in objective_views
        }
        target = np.concatenate(
            [fine_views[name] / view_scales[name] for name in objective_views], axis=1)
        anchors = np.concatenate(
            [coarse_views[name] / view_scales[name] for name in objective_views], axis=1)
    else:
        target = np.concatenate([fine_views[name] for name in READOUTS], axis=1)
        anchors = np.concatenate([coarse_views[name] for name in READOUTS], axis=1)
    del fine_views, coarse_views, full_sketch, compact_sketch, directions
    del full_projected, compact_projected, full_basis, compact_basis

    residual = target - anchors[owner]
    scale = max(float(np.einsum('ij,ij->', target, target, dtype=np.float64)), 1e-24)
    hard_squared = float(np.einsum('ij,ij->', residual, residual, dtype=np.float64))
    improvement = 0.
    secondary = owner.astype(np.intp, copy=True)
    weights = np.zeros(n, dtype=np.float16)
    tertiary = owner.astype(np.intp, copy=True) if anchor_count == 3 else None
    tertiary_weights = np.zeros(n, dtype=np.float16) if anchor_count == 3 else None
    noncenter = np.ones(n, dtype=bool)
    noncenter[centers] = False
    rows = np.flatnonzero(noncenter)
    order = rows[np.argsort(owner[rows], kind='stable')]
    offsets = np.r_[0, np.cumsum(np.bincount(owner[rows].astype(np.intp), minlength=m))]
    quotient = sparse.csr_matrix(compact_adjacency)
    for primary in np.flatnonzero(np.diff(offsets)):
        group = order[offsets[primary]:offsets[primary + 1]]
        candidates = np.unique(quotient.indices[quotient.indptr[primary]:quotient.indptr[primary + 1]])
        candidates = candidates[candidates != primary]
        if not len(candidates):
            continue
        direction = anchors[candidates] - anchors[primary]
        length = np.einsum('ij,ij->i', direction, direction, dtype=np.float64)
        dot = np.einsum('id,jd->ij', residual[group], direction, dtype=np.float64)
        w = np.divide(dot, length, out=np.zeros_like(dot), where=length > 0.)
        w = np.clip(w, 0., 1.).astype(np.float16).astype(np.float64)
        gains = w * (2. * dot - w * length)
        best = gains.argmax(axis=1)
        best_gain = gains[np.arange(len(group)), best]
        use = best_gain > 0.
        secondary[group[use]] = candidates[best[use]]
        weights[group[use]] = w[np.flatnonzero(use), best[use]]
        if anchor_count == 2:
            improvement += best_gain[use].sum()
            continue

        if max_pair_candidates is not None and len(candidates) > max_pair_candidates:
            candidate_score = gains.sum(axis=0)
            selected = np.lexsort((candidates, -candidate_score))[:max_pair_candidates]
            pair_candidates = candidates[selected]
            pair_direction = direction[selected]
            pair_dot = dot[:, selected]
        else:
            pair_candidates = candidates
            pair_direction = direction
            pair_dot = dot

        _improve_with_pairs(pair_candidates, pair_direction, pair_dot, group, best_gain,
                            secondary, weights, tertiary, tertiary_weights)
        improvement += best_gain.sum()

    if tertiary_weights is not None:
        # A quantized simplex point can lie entirely on the second neighbor.
        # Store that neighbor in the required positive secondary slot.
        only_tertiary = (weights == 0) & (tertiary_weights > 0)
        secondary[only_tertiary] = tertiary[only_tertiary]
        weights[only_tertiary] = tertiary_weights[only_tertiary]
        tertiary[only_tertiary] = owner[only_tertiary]
        tertiary_weights[only_tertiary] = 0
    changed = np.flatnonzero(weights > 0)
    has_tertiary = tertiary_weights is not None and np.any(tertiary_weights[changed] > 0)
    return AnchorLift(owner, changed.astype(_index_dtype(n)), secondary[changed].astype(_index_dtype(m)),
                      weights[changed], float(np.sqrt(hard_squared / scale)),
                      float(np.sqrt(max(0., hard_squared - improvement) / scale)),
                      tertiary[changed].astype(_index_dtype(m)) if has_tertiary else None,
                      tertiary_weights[changed] if has_tertiary else None)
