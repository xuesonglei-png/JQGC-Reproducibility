"""Task-specific preservation of the full model's high-response node sets."""

import numpy as np
from scipy.special import expit, softmax


class TaskRankingCheck:
    """Compare student scores to a fixed teacher ranking at each diffusion hop.

    AP is averaged over training-supported labels with a nontrivial teacher
    target at the current hop. No annotation of the evaluation nodes is used.
    """

    def __init__(self, full_logits, transition, supported_labels, hops, top_fraction=.1, *,
                 task="multilabel"):
        logits = np.asarray(full_logits, dtype=np.float64)
        support = np.asarray(supported_labels)
        if logits.ndim != 2 or min(logits.shape) < 1 or not np.isfinite(logits).all():
            raise ValueError("full_logits must be a finite nonempty node-label matrix")
        if support.dtype != bool or support.shape != (logits.shape[1],):
            raise ValueError("supported_labels must be a Boolean mask over labels")
        if not isinstance(hops, (int, np.integer)) or hops < 0 or not 0 < top_fraction <= 1:
            raise ValueError("hops must be nonnegative and top_fraction in (0, 1]")
        if task not in {"multilabel", "multiclass"}:
            raise ValueError("task must be multilabel or multiclass")
        self.task = task
        self.nodes, self.labels = logits.shape
        if transition.shape != (self.nodes, self.nodes):
            raise ValueError("full graph operator has incompatible dimensions")
        self.support = np.flatnonzero(support)
        self.targets = []
        self.active_labels_per_hop = []
        scores = self._class_scores(logits)
        top_count = int(np.ceil(top_fraction * self.nodes))
        for hop in range(hops + 1):
            if hop:
                scores = transition @ scores
            if not np.isfinite(scores).all():
                raise FloatingPointError("nonfinite teacher diffusion scores")
            cutoffs = np.partition(scores, self.nodes - top_count, axis=0)[self.nodes - top_count]
            targets = scores >= cutoffs
            active = np.flatnonzero(~targets.all(axis=0))
            self.targets.append((active, targets[:, active]))
            self.active_labels_per_hop.append(int(active.size))

    def _class_scores(self, logits):
        if self.task == "multiclass":
            return softmax(logits, axis=1)[:, self.support]
        return expit(logits[:, self.support])

    def _student_scores(self, partition, op, ball_logits):
        logits = np.asarray(ball_logits, dtype=np.float64)
        balls = partition.centers.size
        if (partition.owner.shape != (self.nodes,) or logits.shape != (balls, self.labels)
                or op.shape != (balls, balls) or not np.isfinite(logits).all()):
            raise ValueError("invalid student logits, partition or propagation operator")
        scores = self._class_scores(logits)
        for hop, (active, _) in enumerate(self.targets):
            if hop:
                scores = op @ scores
            if not np.isfinite(scores).all():
                raise FloatingPointError("nonfinite student diffusion scores")
            yield scores[:, active][partition.owner]

    @staticmethod
    def _node_errors(scores, targets):
        """Allocate each AP deficit to teacher positives at its tied score threshold."""
        nodes, labels = targets.shape
        errors = np.zeros(nodes, dtype=float)
        for j in range(labels):
            order = np.argsort(-scores[:, j], kind="stable")
            ranked = scores[order, j]
            positives = targets[order, j]
            cumulative = np.cumsum(positives)
            ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
            precision = cumulative[ends] / (ends + 1)
            group_deficit = np.repeat(1. - precision, np.diff(np.r_[-1, ends]))
            # Summing over all positives gives 1 - AP for this label. Tied
            # positives have identical attribution regardless of node ID.
            errors[order[positives]] += group_deficit[positives] / (int(cumulative[-1]) * labels)
        return errors

    def measure(self, partition, op, ball_logits):
        """Return one minus tie-grouped macro AP for each hop, or zero if vacuous."""
        scores = self._student_scores(partition, op, ball_logits)
        return [float(np.clip(self._node_errors(at_hop, targets).sum(), 0., 1.))
                for at_hop, (_, targets) in zip(scores, self.targets)]

    def worst_ball(self, partition, op, ball_logits, hop):
        """Identify the splittable ball contributing most to the specified ranking loss."""
        if not isinstance(hop, (int, np.integer)) or not 0 <= hop < len(self.targets):
            raise ValueError("ranking hop is outside the configured range")
        scores = self._student_scores(partition, op, ball_logits)
        for _ in range(hop):
            next(scores)
        errors = self._node_errors(next(scores), self.targets[hop][1])
        totals = np.bincount(partition.owner, weights=errors, minlength=partition.centers.size)
        totals[np.bincount(partition.owner) < 2] = 0
        ball = int(np.argmax(totals))
        return ball if totals[ball] > 0 else None
