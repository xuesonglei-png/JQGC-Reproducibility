import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra

from graphcompress.structure import (
    CoarseFlowOverflow, Partition, _assign, _medoid, build_coarse, fit_partition,
    make_metric, merge_small, split_ball,
)


def graph(n, pairs, weights=None):
    rows, cols = np.asarray(pairs, dtype=int).reshape((-1, 2)).T
    values = np.ones(rows.size) if weights is None else np.array(weights)
    upper = sparse.csr_matrix((values, (rows, cols)), shape=(n, n))
    return (upper + upper.T).tocsr()


def check_partition(adjacency, part):
    assert np.array_equal(part.owner[part.centers], np.arange(part.centers.size))
    for ball in range(part.centers.size):
        nodes = np.flatnonzero(part.owner == ball)
        assert connected_components(adjacency[nodes][:, nodes], directed=False)[0] == 1


def test_metric_uses_current_columns_and_preserves_support():
    a = graph(4, [(0, 1), (1, 2)])
    looped = a + sparse.eye(4)
    p = looped.multiply(1 / np.asarray(looped.sum(axis=1))).tocsr()
    x = np.array([[1., 0.], [1., 0.], [1., 4.], [1., -1.]])
    const, h = make_metric(a, p, x, [0], .5)
    np.testing.assert_allclose(h, np.ones((4, 2)))
    np.testing.assert_allclose(const.data, .5)
    metric, h = make_metric(a, p, x, [1], .5)
    np.testing.assert_allclose(h[:, 1], p @ x[:, 1])
    assert metric[0, 1] < metric[1, 2]
    assert (metric != metric.T).nnz == 0 and metric.nnz == a.nnz


def test_component_coverage_isolates_ties_and_seed_reproducibility():
    a = graph(8, [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6)])
    owner, _ = _assign(a, np.array([4, 0, 5, 7]))
    assert owner[2] == 1  # equal distance, lower original center node wins
    with pytest.raises(ValueError, match="at least 3"):
        fit_partition(a, 2, 11)
    out = fit_partition(a, 4, 11)
    again = fit_partition(a, 4, 11)
    np.testing.assert_array_equal(out.owner, again.owner)
    assert 7 in out.centers
    check_partition(a, out)
    out = fit_partition(sparse.csr_matrix((3, 3)), 3, 0)
    np.testing.assert_array_equal(out.owner, [0, 1, 2])


def test_exact_medoid_uses_paths_outside_ball_and_keeps_old_ties():
    # ca, cb = 4, ax, bx = 1, xt = 4. The shorter a-b path exits the ball of c.
    a = graph(5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)], [4, 4, 1, 1, 4])
    members = np.array([0, 1, 2])
    assert _medoid(a, members, 0, None) == 1
    assert _medoid(a, members, 2, None) == 2
    assert _medoid(a[members][:, members], members, 0, None) == 0
    part = fit_partition(a, 2, 44, candidate_limit=None)
    nearest = dijkstra(a, indices=part.centers)
    np.testing.assert_allclose(nearest.min(axis=0), nearest[part.owner, np.arange(5)])


def test_connected_split_and_adjacent_merge_history():
    a = graph(7, [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6)])
    initial = Partition(np.array([0, 2, 5]), np.array([0, 1, 1, 1, 1, 2, 2]))
    merged = merge_small(a, initial)
    assert merged is not None and merged.centers.size == 2
    assert merged.history[0]["absorbed"] == [0]
    check_partition(a, merged)
    split = split_ball(a, merged, merged.owner[0])
    assert split.centers.size == 3 and split.history[0] == merged.history[0]
    check_partition(a, split)
    assert split_ball(a, initial, 0) is None
    assert merge_small(a, Partition(np.arange(7), np.arange(7))) is None


def test_four_node_flow_and_contrast():
    a = graph(4, [(0, 1), (1, 2), (2, 3)])
    part = Partition(np.array([0, 3]), np.array([0, 0, 1, 1]),
                     ({"operation": "merge", "absorbed": [1, 2]},))
    looped = a + sparse.eye(4)
    flow, p = build_coarse(looped, part, np.ones((4, 1)))
    np.testing.assert_allclose(flow.toarray(), [[4, 1], [1, 4]])
    np.testing.assert_allclose(p.toarray(), [[.8, .2], [.2, .8]])
    adjusted, p2 = build_coarse(looped, part, np.ones((4, 1)), contrast=.5)
    np.testing.assert_allclose(adjusted.toarray(), [[4.25, .75], [.75, 4.25]])
    np.testing.assert_allclose(p2.toarray(), [[.85, .15], [.15, .85]])


def test_edge_local_denominator_and_negative_eligibility():
    # Ball 0 has two positive neighbors; pool node 1 belongs to ball 0, node 5 is
    # in another component, node 0 is a final center. Only other balls may use node 1.
    a = graph(6, [(0, 1), (1, 2), (1, 3), (4, 5)])
    part = Partition(np.array([0, 2, 3, 4]), np.array([0, 0, 1, 2, 3, 3]),
                     ({"operation": "merge", "absorbed": [0, 1, 5]},))
    looped = a + sparse.eye(6)
    flow, p = build_coarse(looped, part, np.zeros((6, 2)), contrast=.5)
    assert flow[0, 1] == flow[0, 2] == .875  # mean of rho=1 at ball 0 and rho=1/2 at ball 1/2
    assert p[3, 3] == 1.
    np.testing.assert_allclose(np.asarray(p.sum(axis=1)), 1.)
    # Without eligible negatives, two positive neighbors must not compete with one another.
    no_pool = Partition(part.centers, part.owner)
    flow2, _ = build_coarse(looped, no_pool, np.zeros((6, 2)), contrast=.9)
    assert flow2[0, 1] == flow2[0, 2] == 1.
    # With two positives and one eligible equally scored negative, each directional rho is 1/2.
    changed = np.array([0, 1, 1, 2, 3, 3])
    pool = Partition(np.array([0, 2, 3, 4]), changed, ({"operation": "merge", "absorbed": [1]},))
    a2 = graph(6, [(0, 2), (0, 3), (1, 2), (4, 5)])
    f, _ = build_coarse(a2 + sparse.eye(6), pool, np.ones((6, 2)), contrast=.5)
    assert f[0, 1] == .875 and f[0, 2] == .75


def test_sparsification_retains_mass_and_maximum_forest():
    a = graph(5, [(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)], [2, 3, 1, 5, 4])
    part = Partition(np.arange(5), np.arange(5))
    looped = a + sparse.eye(5)
    adjacency, transition = build_coarse(looped, part, np.zeros((5, 2)), edge_fraction=0)
    assert sparse.triu(adjacency, k=1).nnz == 3
    assert adjacency[2, 3] == 5 and adjacency[1, 3] == 4 and adjacency[0, 1] == 2
    assert connected_components(adjacency, directed=False)[0] == 2
    np.testing.assert_allclose(adjacency.sum(axis=1), looped.sum(axis=1))
    np.testing.assert_allclose(transition.sum(axis=1), np.ones((5, 1)))


def test_mixed_weight_scales_preserve_self_loops_and_discarded_edges():
    large = 1e308
    looped = graph(3, [(0, 1), (0, 2), (1, 2)], [large, 2., 1.]) + sparse.eye(3)
    part = Partition(np.arange(3), np.arange(3))
    x = np.zeros((3, 2))
    a, _ = build_coarse(looped, part, x)
    np.testing.assert_array_equal(a.toarray(), looped.toarray())

    a, p = build_coarse(looped, part, x, edge_fraction=0.)
    np.testing.assert_array_equal(a.diagonal(), [1., 2., 2.])
    assert a[0, 1] == large and a[1, 2] == 0.
    restored = a.multiply((1 / np.asarray(a.sum(axis=1)).ravel())[:, None]).tocsr()
    np.testing.assert_array_equal(p.toarray(), restored.toarray())
    assert np.isfinite(p.data).all() and np.all(p.diagonal() > 0)


def test_unrepresentable_coarse_mass_is_rejected():
    looped = graph(3, [(0, 1), (0, 2)], [1e308, 1e308]) + sparse.eye(3)
    part = Partition(np.arange(3), np.arange(3))
    with pytest.raises(CoarseFlowOverflow, match="float64 range"):
        build_coarse(looped, part, np.zeros((3, 1)))


def test_exact_medoid_option_applies_to_merge_and_split():
    n = 65
    lengths = graph(n, [(u, u + 1) for u in range(n - 1)])
    two = Partition(np.array([0, 1]), np.r_[0, np.ones(n - 1, dtype=int)])
    merged = merge_small(lengths, two, candidate_limit=None)
    np.testing.assert_array_equal(merged.centers, [32])
    one = Partition(np.array([0]), np.zeros(n, dtype=int))
    split = split_ball(lengths, one, 0, candidate_limit=None)
    assert split.centers[0] == 16 and split.centers[1] in (48, 49)
    check_partition(lengths, split)
