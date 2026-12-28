import numpy as np
import pytest
from scipy import sparse

from graphcompress.structure import Partition
from graphcompress.task_signal import TaskRankingCheck


def test_changed_scores_can_fail_ranking_with_unchanged_graph_and_partition():
    p = sparse.eye(4, format="csr")
    part = Partition(np.arange(4), np.arange(4))
    teacher = np.array([[4.], [4.], [2.], [-1.]])
    check = TaskRankingCheck(teacher, p, np.array([True]), hops=2)
    assert check.active_labels_per_hop == [1, 1, 1]
    assert check.measure(part, p, teacher.copy()) == [0., 0., 0.]
    assert check.worst_ball(part, p, -teacher, hop=0) is None
    # Both tied maxima are positives. Reversing their rank puts them last and
    # in a single score group, which has precision 2/4 at its recall jump.
    assert check.measure(part, p, -teacher) == pytest.approx([.5, .5, .5])


def test_multiclass_teacher_normalizes_across_all_classes_before_support_filter():
    op = sparse.eye(3, format="csr")
    part = Partition(np.arange(3), np.arange(3))
    teacher = np.array([[20., 30.], [3., 1.], [12., 13.]])
    check = TaskRankingCheck(teacher, op, np.array([True, False]), hops=1, task="multiclass")
    assert check.active_labels_per_hop == [1, 1]
    np.testing.assert_array_equal(check.targets[0][1][:, 0], [False, True, False])
    shifted = teacher + np.array([[150.], [-100.], [50.]])
    assert check.measure(part, op, shifted) == pytest.approx([0., 0.])


def test_shared_ball_scores_are_tied_and_macro_ignores_unsupported_labels():
    p = sparse.eye(4, format="csr")
    part = Partition(np.array([0, 2]), np.array([0, 0, 1, 1]))
    op = sparse.eye(2, format="csr")
    teacher = np.array([[3., 1., 0.], [2., 1., 1.], [1., 1., 2.], [0., 1., 3.]])
    check = TaskRankingCheck(teacher, p, np.array([True, True, False]), hops=1)
    assert check.active_labels_per_hop == [1, 1]
    assert check.measure(part, op, teacher[part.centers]) == pytest.approx([.5, .5])
    assert check.worst_ball(part, op, teacher[part.centers], hop=1) == 0


def test_all_nodes_tied_after_diffusion_or_all_labels_unsupported_are_vacuous():
    p = sparse.csr_matrix(np.full((3, 3), 1 / 3))
    part = Partition(np.arange(3), np.arange(3))
    teacher = np.array([[1., 0.], [2., 0.], [3., 0.]])
    check = TaskRankingCheck(teacher, p, np.array([True, True]), hops=1)
    assert check.active_labels_per_hop == [1, 0]
    assert check.measure(part, p, -teacher) == pytest.approx([2/3, 0.])
    unsupported = TaskRankingCheck(teacher, p, np.array([False, False]), hops=1)
    assert unsupported.active_labels_per_hop == [0, 0]
    assert unsupported.measure(part, p, -teacher) == [0., 0.]


def test_node_attributions_sum_to_macro_ap_deficit_at_tied_thresholds():
    n = 6
    part = Partition(np.array([0, 2, 4]), np.repeat(np.arange(3), 2))
    teacher = np.array([[6., 1.], [5., 2.], [4., 3.], [3., 4.], [2., 5.], [1., 6.]])
    student = np.array([[3., 1.], [3., 3.], [1., 1.]])
    full_op, op = sparse.eye(n, format="csr"), sparse.eye(3, format="csr")
    check = TaskRankingCheck(teacher, full_op, np.ones(2, dtype=bool), 1, top_fraction=1/3)
    deficits = check._node_errors(student[part.owner], check.targets[0][1])
    # Label 0's two positives enter in a tied group of four (precision 2/4);
    # label 1's two positives enter in the last tied group (precision 2/6).
    np.testing.assert_allclose(deficits, [1/8, 1/8, 0, 0, 1/6, 1/6])
    assert check.measure(part, op, student) == pytest.approx([7/12, 7/12])
    assert check.worst_ball(part, op, student, hop=1) == 2
    assert check.worst_ball(part, op, teacher[part.centers], hop=0) is None
    with pytest.raises(ValueError, match="hop"):
        check.worst_ball(part, op, student, hop=2)
