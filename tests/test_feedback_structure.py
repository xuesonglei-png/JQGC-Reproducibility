import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from graphcompress.feedback_structure import align_centers, merge_batch, refine_partition
from graphcompress.structure import Partition, fit_partition


def path(lengths):
    return sparse.diags([lengths, lengths], [-1, 1], format="csr")


def zero_hop_sse(partition, probe, degree):
    residual = probe - probe[partition.centers][partition.owner]
    return (degree[:, None] * residual**2).sum()


def test_inherited_path_median_and_optimal_zero_hop_anchor_differ():
    lengths = path([1., 1.])
    # Unit path lengths force the path 1-median to be node 1.
    parent = fit_partition(lengths, 1, seed=19, candidate_limit=None)
    assert parent.centers.tolist() == [1]
    probe = np.array([[0.], [10.], [0.]])
    degree = np.array([2., 3., 2.])  # original path with unit self-loops
    aligned = align_centers(parent, probe, degree)
    assert aligned.centers.tolist() == [0]
    assert zero_hop_sse(parent, probe, degree) == 400
    assert zero_hop_sse(aligned, probe, degree) == 300
    np.testing.assert_array_equal(aligned.owner, parent.owner)
    # The equal-valued second optimal representative remains the incumbent on ties.
    tied = Partition(np.array([2]), parent.owner)
    np.testing.assert_array_equal(align_centers(tied, probe, degree).centers, [2])


def test_real_anchor_cost_can_favor_a_different_merge_from_ward():
    adjacency = path(np.ones(6))
    features = np.array([[-6.], [-6.], [4.], [-1.], [1.], [1.], [3.]])
    parent = Partition(np.array([0, 3, 5]), np.array([0, 0, 0, 1, 1, 2, 2]))
    degree = np.ones(7)
    # Centroid-only Ward costs are 8.53 for (0,1) and 4.00 for (1,2).
    # Optimizing over real members yields SSE changes of -25 and 0 respectively.
    merged = merge_batch(adjacency, parent, features, degree, 2)
    np.testing.assert_array_equal(merged.owner, [0, 0, 0, 0, 0, 1, 1])
    assert zero_hop_sse(merged, features, degree) - zero_hop_sse(parent, features, degree) == -25
    assert merged.history[-1]["absorbed"] == [3, 4]


def test_batch_contracts_only_connected_balls_with_replayable_history():
    adjacency = sparse.block_diag([path([1., 1., 1., 1.]), path([1.]), sparse.eye(1)], format="csr")
    probe = np.array([[0.], [0.], [0.], [1.], [1.], [-1.], [-1.], [4.]])
    degree = np.ones(8)
    original = Partition(np.arange(8), np.arange(8), ({"operation": "prior"},))
    out = merge_batch(adjacency, original, probe, degree, 4)
    assert out.centers.size == 4 and len(out.history) == 5
    assert out.history[0] == original.history[0]
    assert zero_hop_sse(out, probe, degree) == 0
    balls = {i: {i} for i in range(8)}
    for entry in out.history[1:]:
        source = balls.pop(entry["source_center"])
        target = balls.pop(entry["target_center"])
        assert source == set(entry["absorbed"])
        assert adjacency[list(source)][:, list(target)].count_nonzero() > 0
        balls[entry["new_center"]] = source | target
    for index, center in enumerate(out.centers):
        nodes = np.flatnonzero(out.owner == index)
        assert balls[center] == set(nodes)
        assert connected_components(adjacency[nodes][:, nodes], directed=False)[0] == 1
    floor = merge_batch(adjacency, out, probe, degree, 1)
    assert floor.centers.size == 3 and 7 in floor.centers


def test_refinement_uses_parents_anchors_and_updated_lengths():
    parent = Partition(np.array([0, 4]), np.array([0, 0, 0, 1, 1]), ({"operation": "prior"},))
    probe = np.arange(5.)[:, None]
    degree = np.ones(5)
    near_left = refine_partition(path([1., 1., 1., 1.]), parent, probe, degree)
    near_right = refine_partition(path([1., 4., 1., 1.]), parent, probe, degree)
    assert near_left.owner[2] == 0 and near_right.owner[2] == 1
    assert near_right.history == parent.history
    np.testing.assert_array_equal(parent.centers, [0, 4])
