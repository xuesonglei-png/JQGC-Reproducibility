import numpy as np

from graphcompress.learning import classification_metrics, observed_loss


def test_multiclass_scores_use_argmax_accuracy_and_cross_entropy():
    labels = np.eye(3)[[0, 1, 2, 0]]
    logits = np.array([[3., 1., 0.], [1., 3., 0.], [0., 1., 3.], [1., 3., 0.]])
    mask = np.array([True, True, True, True])

    metrics = classification_metrics(logits, labels, mask, task="multiclass")

    assert metrics["accuracy"] == 0.75
    assert metrics["micro_f1"] == metrics["accuracy"]
    assert metrics["observations"] == 4
    assert 0. <= metrics["map"] <= 1.
    assert observed_loss(logits, labels, mask, task="multiclass") > 0.


def test_multiclass_scores_respect_node_evaluation_mask():
    labels = np.eye(2)[[0, 1, 0]]
    logits = np.array([[0., 1.], [0., 1.], [5., 0.]])
    mask = np.array([False, True, True])

    metrics = classification_metrics(logits, labels, mask, task="multiclass")

    assert metrics["accuracy"] == 1.
    assert metrics["observations"] == 2


def test_multiclass_scores_and_loss_ignore_per_node_offsets():
    labels = np.eye(2)[[1, 0, 1]]
    logits = np.array([[0., 1.], [2., 0.], [0., 2.]])
    mask = np.ones(3, dtype=bool)
    shifted = logits + np.array([[10.], [100.], [-100.]])

    for values in (logits, shifted):
        assert classification_metrics(values, labels, mask, task="multiclass")["map"] == 1.
    np.testing.assert_allclose(observed_loss(shifted, labels, mask, "multiclass"),
                               observed_loss(logits, labels, mask, "multiclass"))
    tied = np.full_like(logits, 1e16)
    np.testing.assert_allclose(observed_loss(tied, labels, mask, "multiclass"), np.log(2))


def test_macro_f1_includes_false_positive_only_classes():
    labels = np.eye(3)[[0, 0]]
    logits = np.array([[1., 0., 0.], [0., 2., 0.]])
    metric = classification_metrics(logits, labels, np.ones(2, dtype=bool), "multiclass")
    np.testing.assert_allclose(metric["macro_f1"], 1 / 3)
