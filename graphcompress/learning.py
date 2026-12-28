"""Training-only ball supervision, attribute gates, and held-out evaluation."""

import math

import numpy as np
from scipy import sparse
from scipy.special import log_softmax
import torch
from torch import nn
from torch.nn import functional as functional


def _observations(labels, mask):
    labels = np.asarray(labels, dtype=np.float64)
    if labels.ndim != 2 or min(labels.shape) < 1:
        raise ValueError("labels must have shape (nodes, labels)")
    mask = np.asarray(mask)
    if mask.ndim == 1 and mask.size == len(labels):
        mask = np.broadcast_to(mask[:, None], labels.shape)
    if mask.shape != labels.shape or not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must be a node mask or a binary node-label mask")
    mask = mask.astype(bool, copy=False)
    if not np.isin(labels[mask], [0, 1]).all():
        raise ValueError("observed labels must be binary")
    return labels, mask


def aggregate_labels(owner, ball_count, labels, train_mask):
    """Aggregate separately for every label; unobserved ball targets are NaN."""
    labels, mask = _observations(labels, train_mask)
    owner = np.asarray(owner)
    if (owner.shape != (len(labels),) or not np.issubdtype(owner.dtype, np.integer)
            or ball_count < 1 or (owner < 0).any() or (owner >= ball_count).any()):
        raise ValueError("owner must contain one valid ball id per node")
    counts = np.zeros((ball_count, labels.shape[1]), dtype=np.int64)
    positives = np.zeros_like(counts, dtype=np.float64)
    nodes, columns = np.nonzero(mask)
    np.add.at(counts, (owner[nodes], columns), 1)
    np.add.at(positives, (owner[nodes], columns), labels[nodes, columns])
    targets = np.full(positives.shape, np.nan)
    np.divide(positives, counts, out=targets, where=counts > 0)
    return targets, counts


def _training_targets(targets, counts):
    targets = np.asarray(targets, dtype=np.float64)
    counts = np.asarray(counts)
    if targets.ndim != 2 or targets.shape != counts.shape or min(targets.shape) < 1:
        raise ValueError("targets and counts must have the same nonempty matrix shape")
    if not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any():
        raise ValueError("counts must be nonnegative integers")
    observed = counts > 0
    if not observed.any():
        raise ValueError("at least one training observation is required")
    if not ((targets[observed] >= 0) & (targets[observed] <= 1)).all():
        raise ValueError("observed ball targets must be probabilities")
    # Selection precedes multiplication, since zero times NaN remains NaN.
    return np.where(observed, targets, 0.0), counts


def _features(features, rows):
    features = np.asarray(features, dtype=np.float64)
    if (features.ndim != 2 or features.shape[0] != rows or not features.shape[1]
            or not np.isfinite(features).all()):
        raise ValueError("features must be a finite ball-by-attribute matrix")
    return features


def attribute_gains(adjacency, standardized_features, targets, counts, bandwidth=1., *, cpu_pool=None):
    """Return leave-one-out gains at the full set and addition gains at the empty set.

    No edge with two training observations for the same label gives neutral gains.
    Label-specific denominators are accumulated before averaging over labels.
    """
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    targets, counts = _training_targets(targets, counts)
    features = _features(standardized_features, len(targets))
    adjacency = sparse.csr_matrix(adjacency, dtype=np.float64)
    if adjacency.shape != (len(targets), len(targets)):
        raise ValueError("adjacency and target dimensions disagree")
    if not np.isfinite(adjacency.data).all() or (adjacency.data < 0).any():
        raise ValueError("attribute scoring requires finite nonnegative edge weights")
    edges = sparse.triu(adjacency, k=1, format="coo")
    rows, cols = edges.row, edges.col
    coefficient = np.zeros(len(edges.data), dtype=np.float64)
    supported_labels = 0
    for label in range(counts.shape[1]):
        observations = np.minimum(counts[rows, label], counts[cols, label])
        with np.errstate(over="ignore"):
            weights = edges.data * observations
            total = weights.sum()
        if np.isinf(total):
            # Only relative weights enter Γ. Scale *supported* edges so a huge
            # unobserved edge cannot erase a different label's entire denominator.
            active = observations > 0
            weights = np.zeros(len(edges.data), dtype=np.float64)
            weights[active] = (edges.data[active] / edges.data[active].max()) * observations[active]
            total = weights.sum()
        if total > 0:
            discrepancy = np.abs(targets[rows, label] - targets[cols, label])
            coefficient += (weights / total) * discrepancy
            supported_labels += 1
    feature_count = features.shape[1]
    inner, outer = np.zeros(feature_count), np.zeros(feature_count)
    if not supported_labels:
        return inner, outer
    # With sparse training masks most edges contribute exactly zero to every gain.
    active = coefficient > 0
    rows, cols = rows[active], cols[active]
    coefficient = coefficient[active] / supported_labels

    # A unique largest distance controls the deletion gain. Keeping the top
    # two distances handles ties (including duplicated columns) without p^2 work.
    chunk_size = max(1, 131072 // feature_count)

    def score(section):
        distances = np.abs(features[rows[section]] - features[cols[section]]) / bandwidth
        weights = coefficient[section]
        kernel_losses = -np.expm1(-0.5 * distances**2)
        outer_delta = (weights[:, None] * kernel_losses).sum(axis=0)
        leader = np.argmax(distances, axis=1)
        top = distances[np.arange(len(distances)), leader]
        runner_up = (np.partition(distances, -2, axis=1)[:, -2]
                     if feature_count > 1 else np.zeros_like(top))
        gain = np.exp(-0.5 * runner_up**2) - np.exp(-0.5 * top**2)
        return outer_delta, leader, weights * gain

    distribute = map if cpu_pool is None else cpu_pool.map
    for start in range(0, len(rows), 64 * chunk_size):
        sections = (slice(offset, offset + chunk_size)
                    for offset in range(start, min(len(rows), start + 64 * chunk_size), chunk_size))
        for outer_delta, leader, inner_delta in distribute(score, sections):
            outer += outer_delta
            np.add.at(inner, leader, inner_delta)
    return inner, outer


class _HardConcrete(nn.Module):
    lower, upper, temperature = -0.1, 1.1, 2.0 / 3.0

    def __init__(self, initial_logits):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.as_tensor(initial_logits, dtype=torch.float64))

    def probabilities(self):
        shift = self.temperature * math.log(-self.lower / self.upper)
        return torch.sigmoid(self.log_alpha - shift)

    def sample(self, generator):
        uniform = torch.rand(self.log_alpha.shape, generator=generator, dtype=self.log_alpha.dtype).to(
            self.log_alpha.device)
        epsilon = torch.finfo(uniform.dtype).eps
        soft = torch.sigmoid((torch.logit(uniform.clamp(epsilon, 1 - epsilon))
                              + self.log_alpha) / self.temperature)
        return (soft * (self.upper - self.lower) + self.lower).clamp(0, 1)


class _Classifier(nn.Module):
    def __init__(self, input_size, hidden, label_count, generator):
        super().__init__()
        self.weight1 = nn.Parameter(torch.empty(input_size, hidden, dtype=torch.float64))
        self.weight2 = nn.Parameter(torch.empty(hidden, label_count, dtype=torch.float64))
        self.bias1 = nn.Parameter(torch.zeros(hidden, dtype=torch.float64))
        self.bias2 = nn.Parameter(torch.zeros(label_count, dtype=torch.float64))
        nn.init.xavier_uniform_(self.weight1, generator=generator)
        nn.init.xavier_uniform_(self.weight2, generator=generator)

    def forward(self, propagated_features, transition):
        hidden = torch.relu(propagated_features @ self.weight1 + self.bias1)
        return torch.sparse.mm(transition, hidden) @ self.weight2 + self.bias2


def _fit(transition, features, targets, counts, *, seed, epochs, hidden, learning_rate,
         gates=None, sparsity=0., task="multilabel", device="cpu"):
    if epochs < 1 or hidden < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, hidden width, and learning rate must be positive")
    targets, counts = _training_targets(targets, counts)
    if task not in {"multilabel", "multiclass"}:
        raise ValueError("task must be multilabel or multiclass")
    if task == "multiclass" and (not (counts == counts[:, :1]).all()
                                or not np.allclose(targets[counts[:, 0] > 0].sum(axis=1), 1.)):
        raise ValueError("multiclass ball targets require whole-node counts and unit probability mass")
    features = _features(features, len(targets))
    matrix = sparse.csr_matrix(transition, dtype=np.float64)
    if (matrix.shape != (len(targets), len(targets)) or (matrix.data < 0).any()
            or not np.allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.)):
        raise ValueError("transition must be a square row-stochastic matrix on the balls")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.stack((coo.row, coo.col)).astype(np.int64))
    operator = torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data),
                                       size=matrix.shape, check_invariants=True).coalesce().to(device)
    if device.type == "cpu":
        # Preserve the established CPU arithmetic path for existing callers.
        inputs = torch.from_numpy(matrix @ features)
    else:
        # Column gates commute with propagation. Keep aggregation and classifier
        # work on the GPU rather than transferring the dense feature matrix back.
        inputs = torch.sparse.mm(operator, torch.from_numpy(features).to(device))
    expected = torch.from_numpy(targets).to(device)
    if task == "multiclass":
        row_counts = counts.sum(axis=1, dtype=np.float64)
        weights = torch.from_numpy(row_counts / row_counts.sum()).to(device)
    else:
        weights = torch.from_numpy(counts / counts.sum(dtype=np.float64)).to(device)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    model = _Classifier(features.shape[1], hidden, targets.shape[1], generator).to(device)
    if gates is not None:
        gates = gates.to(device)
    parameters = list(model.parameters())
    if gates is not None:
        parameters.extend(gates.parameters())
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        gated_inputs = inputs if gates is None else inputs * gates.sample(generator)
        logits = model(gated_inputs, operator)
        if task == "multiclass":
            per_row_loss = -(expected * functional.log_softmax(logits, dim=1)).sum(dim=1)
            loss = (per_row_loss * weights).sum()
        else:
            loss = (functional.binary_cross_entropy_with_logits(
                logits, expected, reduction="none") * weights).sum()
        if gates is not None:
            loss = loss + sparsity * gates.probabilities().sum()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        result = model(inputs, operator) if gates is None else gates.probabilities()
    array = result.detach().cpu().numpy().copy()
    if not np.isfinite(array).all():
        raise FloatingPointError("training produced nonfinite logits or activation probabilities")
    return array


def train_classifier(transition, features, targets, counts, *, seed, epochs, hidden, learning_rate,
                     task="multilabel", device="cpu"):
    """Fit a fresh two-layer propagation classifier on the delivered hard columns."""
    return _fit(transition, features, targets, counts, seed=seed, epochs=epochs,
                hidden=hidden, learning_rate=learning_rate, task=task, device=device)


def rank_features(transition, adjacency, raw_center_features, standardized_center_features,
                  targets, counts, *, seed, epochs, hidden, learning_rate, sparsity, bandwidth=1.,
                  task="multilabel", device="cpu", cpu_pool=None):
    """Train gates on all attributes and return deterministic activation probabilities."""
    if not np.isfinite(sparsity) or sparsity < 0:
        raise ValueError("sparsity penalty must be finite and nonnegative")
    if np.shape(raw_center_features) != np.shape(standardized_center_features):
        raise ValueError("raw and standardized center feature shapes differ")
    inner, outer = attribute_gains(adjacency, standardized_center_features, targets,
                                   counts, bandwidth=bandwidth, cpu_pool=cpu_pool)
    gains = (inner + outer) / 2
    spread = np.ptp(gains)
    initial = (2 * (gains - gains.min()) / spread - 1
               if spread > 1e-12 else np.zeros_like(gains))
    return _fit(transition, raw_center_features, targets, counts, seed=seed, epochs=epochs,
                hidden=hidden, learning_rate=learning_rate, gates=_HardConcrete(initial),
                sparsity=sparsity, task=task, device=device)


def _evaluation_arrays(logits, labels, mask):
    labels, mask = _observations(labels, mask)
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != labels.shape or not np.isfinite(logits[mask]).all():
        raise ValueError("one finite logit is required for each observed target")
    if not mask.any():
        raise ValueError("at least one evaluation observation is required")
    return logits, labels, mask


def observed_bce(logits, labels, mask):
    logits, labels, mask = _evaluation_arrays(logits, labels, mask)
    signed_logits = (1 - 2 * labels[mask]) * logits[mask]
    losses = np.logaddexp(0., signed_logits)
    with np.errstate(over="ignore"):
        mean = losses.mean()
    if np.isinf(mean):
        largest = losses.max()
        mean = (losses / largest).mean() * largest
    return float(mean)


def observed_loss(logits, labels, mask, task="multilabel"):
    """Evaluate the objective used by the corresponding node-classification task."""
    if task == "multilabel":
        return observed_bce(logits, labels, mask)
    if task != "multiclass":
        raise ValueError("task must be multilabel or multiclass")
    logits, labels, mask = _evaluation_arrays(logits, labels, mask)
    log_probabilities, truth = _multiclass_rows(logits, labels, mask)
    return float(-log_probabilities[np.arange(len(truth)), truth].mean())


def _multiclass_rows(logits, labels, mask):
    selected = mask[:, 0]
    if not np.all(mask == mask[:, :1]) or not np.all(labels[selected].sum(axis=1) == 1):
        raise ValueError("multiclass evaluation requires one-hot labels and whole-node masks")
    return log_softmax(logits[selected], axis=1), labels[selected].argmax(axis=1)


def _average_precision(scores, positives):
    """Threshold-grouped average precision is invariant to permutations of ties."""
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    cumulative = np.cumsum(positives[order])
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    correct = cumulative[ends]
    new_positives = np.diff(np.r_[0, correct])
    return (new_positives * correct / (ends + 1)).sum() / correct[-1]


def classification_metrics(logits, labels, mask, task="multilabel"):
    """Return multilabel threshold scores or multiclass accuracy and class macro-F1."""
    logits, labels, mask = _evaluation_arrays(logits, labels, mask)
    if task == "multiclass":
        log_probabilities, truth = _multiclass_rows(logits, labels, mask)
        predicted = log_probabilities.argmax(axis=1)
        classes = labels.shape[1]
        true_count = np.bincount(truth, minlength=classes)
        predicted_count = np.bincount(predicted, minlength=classes)
        correct = np.bincount(truth[truth == predicted], minlength=classes)
        f1 = np.divide(2 * correct, true_count + predicted_count, out=np.zeros(classes, dtype=float),
                       where=(true_count + predicted_count) > 0)
        aps = [_average_precision(log_probabilities[:, j], truth == j)
               for j in np.flatnonzero(true_count)]
        accuracy = float(np.mean(truth == predicted))
        return {
            "accuracy": accuracy,
            "micro_f1": accuracy,
            "macro_f1": float(f1[(true_count + predicted_count) > 0].mean()),
            "map": float(np.mean(aps)) if aps else None,
            "observed_labels": int(np.count_nonzero(true_count)),
            "ap_labels": len(aps),
            "observations": len(truth),
        }
    if task != "multilabel":
        raise ValueError("task must be multilabel or multiclass")
    predicted = (logits >= 0) & mask
    positives = (labels == 1) & mask
    correct = np.sum(predicted & positives, axis=0)
    denominator = predicted.sum(axis=0) + positives.sum(axis=0)
    per_label_f1 = np.divide(2 * correct, denominator, out=np.zeros(len(correct)),
                             where=denominator > 0)
    supported = mask.any(axis=0)
    aps = [_average_precision(logits[mask[:, j], j], positives[mask[:, j], j])
           for j in np.flatnonzero(positives.any(axis=0))]
    return {
        "micro_f1": float(2 * correct.sum() / denominator.sum()) if denominator.sum() else 0.,
        "macro_f1": float(per_label_f1[supported].mean()),
        "map": float(np.mean(aps)) if aps else None,
        "observed_labels": int(supported.sum()),
        "ap_labels": len(aps),
        "observations": int(mask.sum()),
    }
