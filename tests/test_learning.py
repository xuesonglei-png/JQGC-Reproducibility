import numpy as np
import pytest
from scipy import sparse
import torch

from graphcompress.learning import (
    _HardConcrete, aggregate_labels, attribute_gains, classification_metrics,
    observed_bce, rank_features, train_classifier,
)


def test_label_aggregation_equals_original_observed_bce_with_missing_targets():
    owners = np.array([0, 0, 0, 1])
    labels = np.array([[1, np.nan], [0, 0], [1, 1], [np.nan, 0]])
    mask = np.isfinite(labels)
    targets, counts = aggregate_labels(owners, 2, labels, mask)
    logits = np.array([[1.5, -1.0], [-2.0, 3.0]])
    np.testing.assert_equal(counts, [[3, 2], [0, 1]])
    np.testing.assert_allclose(targets, [[2/3, .5], [np.nan, 0]], equal_nan=True)
    known = counts > 0
    losses = np.logaddexp(0, logits[known]) - targets[known] * logits[known]
    assert np.average(losses, weights=counts[known]) == pytest.approx(
        observed_bce(logits[owners], labels, mask))
    labels[~mask] = 1
    later, _ = aggregate_labels(owners, 2, labels, mask)
    np.testing.assert_allclose(later, targets, equal_nan=True)


def test_gains_for_duplicate_features_and_for_no_structural_supervision():
    adjacency = sparse.csr_matrix([[2., 1.], [1., 2.]])
    features = np.array([[0., 0., 0.], [1., 1., 0.]])
    targets, counts = np.array([[0., np.nan], [1., 0.]]), np.array([[1, 0], [1, 7]])
    inner, outer = attribute_gains(adjacency, features, targets, counts)
    np.testing.assert_allclose(inner, 0.)
    np.testing.assert_allclose(outer, [1-np.exp(-.5), 1-np.exp(-.5), 0])
    single_inner, single_outer = attribute_gains(adjacency, features[:, :1], targets, counts)
    np.testing.assert_allclose(single_inner, single_outer)
    for gain in attribute_gains(sparse.eye(2), features, targets, counts):
        np.testing.assert_equal(gain, np.zeros(3))


def test_weighted_gains_match_direct_label_by_label_subset_score():
    adjacency = sparse.csr_matrix([[1., 2., 1.], [2., 1., 3.], [1., 3., 1.]])
    features = np.array([[0., 1.], [2., .3], [.2, -.5]])
    counts = np.array([[4, 0, 0], [2, 7, 0], [1, 2, 1]])
    targets = np.array([[.25, np.nan, np.nan], [1., 1/7, np.nan], [0., .5, 1.]])

    def score(subset):
        discrepancies = []
        for label in range(3):
            total, numerator = 0., 0.
            for left, right in [(0, 1), (0, 2), (1, 2)]:
                weight = adjacency[left, right] * min(counts[left, label], counts[right, label])
                if not weight:
                    continue
                distances = np.abs(features[left, subset] - features[right, subset])
                kernel = np.exp(-.5 * np.max(distances, initial=0.)**2)
                total += weight
                numerator += weight * abs(targets[left, label] - targets[right, label]) * kernel
            if total:
                discrepancies.append(numerator / total)
        return 1 - np.mean(discrepancies)

    inner, outer = attribute_gains(adjacency, features, targets, counts)
    np.testing.assert_allclose(inner, [score([0, 1]) - score([1-j]) for j in range(2)])
    np.testing.assert_allclose(outer, [score([j]) - score([]) for j in range(2)])


@pytest.mark.parametrize("edge_weight, observations", [(1e308, 1), (1e308, 3), (2**62, 4)])
def test_large_flow_and_counts_preserve_relative_supervision(edge_weight, observations):
    pair = np.array([[1, edge_weight], [edge_weight, 1]])
    adjacency = sparse.block_diag((pair, pair), format="csr")
    features = np.arange(4.)[:, None]
    targets = np.array([[0.], [1.], [1.], [0.]])
    counts = np.full((4, 1), observations)
    for gain in attribute_gains(adjacency, features, targets, counts):
        np.testing.assert_allclose(gain, [1 - np.exp(-.5)])


def test_observed_bce_mean_stays_finite_for_extreme_finite_losses():
    logits = np.array([[1e308], [1e308], [-1e308]])
    labels = np.zeros_like(logits)
    assert observed_bce(logits, labels, [1, 1, 1]) == pytest.approx((2/3) * 1e308)


def test_hard_concrete_has_zero_mass_and_differentiable_expected_count():
    gates = _HardConcrete(np.zeros(20000))
    sample = gates.sample(torch.Generator().manual_seed(13))
    probabilities = gates.probabilities()
    observed_frequency = (sample > 0).double().mean().item()
    assert observed_frequency == pytest.approx(probabilities[0].item(), abs=.015)
    assert (sample == 0).any() and (sample == 1).any()
    (sample.mean() + probabilities.mean()).backward()
    assert torch.all(gates.log_alpha.grad > 0)


def test_supervised_training_and_gate_ranking_are_reproducible():
    operator = sparse.eye(6)
    x = np.array([[-2, 0], [-1, 0], [-3, 0], [1, 0], [3, 0], [2, 0]], dtype=float)
    targets = (x[:, :1] > 0).astype(float)
    counts = np.ones_like(targets, dtype=int)
    options = dict(seed=7, hidden=8, epochs=24, learning_rate=.07)
    logits = train_classifier(operator, x, targets, counts, **options)
    assert observed_bce(logits, targets, counts) < .4
    np.testing.assert_equal(logits, train_classifier(operator, x, targets, counts, **options))
    options.update(epochs=5, sparsity=.01)
    probabilities = rank_features(operator, operator, x, x, targets, counts, **options)
    np.testing.assert_equal(probabilities,
                            rank_features(operator, operator, x, x, targets, counts, **options))
    assert probabilities.shape == (2,) and np.all((0 < probabilities) & (probabilities < 1))


def test_f1_and_average_precision_handle_tied_scores_and_missing_labels():
    logits = np.array([[1., -1., np.nan], [1., -1., np.nan], [-1., -1., np.nan]])
    labels = np.array([[1., 0., np.nan], [0., 0., np.nan], [1., 0., np.nan]])
    mask = np.isfinite(labels)
    result = classification_metrics(logits, labels, mask)
    assert result["map"] == pytest.approx((.5 + 2/3) / 2)
    assert result["ap_labels"] == 1 and result["observed_labels"] == 2
    assert result["macro_f1"] == .25 and result["micro_f1"] == .5
    assert classification_metrics(logits[::-1], labels[::-1], mask[::-1]) == result
    mask[:, 0] = False
    assert classification_metrics(logits, labels, mask)["map"] is None
    with pytest.raises(ValueError, match="at least one"):
        observed_bce(logits, labels, np.zeros_like(mask))
