"""Finite joint search over connected partitions, hard columns and edge budgets."""

from dataclasses import asdict, dataclass
from io import BytesIO
from hashlib import sha256

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.special import entr

from .data import Dataset, graph_archive, load_compressed
from .learning import (aggregate_labels, classification_metrics, observed_bce, observed_loss,
                       rank_features, train_classifier)
from .feedback import State, run_feedback
from .task_signal import TaskRankingCheck
from .structure import CoarseFlowOverflow, Partition, build_coarse, fit_partition, make_metric, merge_small, split_ball


@dataclass(frozen=True)
class Config:
    seed: int = 17
    node_ratios: tuple = (.25, .6)
    feature_ratios: tuple = (.35, .7)
    edge_fractions: tuple = (0., 1.)
    contrast: float = .5
    negative_count: int = 4
    temperature: float = .5
    alpha: float = .5
    eps_graph: float = .65
    eps_task: float = .08
    epochs: int = 40
    gate_epochs: int = 25
    hidden: int = 24
    learning_rate: float = .02
    sparsity: float = .001
    hops: int = 2
    probe_dim: int = 24
    restarts: int = 1
    feature_rounds: int = 2
    medoid_limit: int | None = 16
    medoid_iterations: int = 8
    search_mode: str = "feedback"
    max_evaluations: int = 48
    eps_map: float | None = None
    min_byte_saving: float = 0.
    eps_teacher_rank: float | None = .20
    device: str = "cpu"

    def __post_init__(self):
        if self.search_mode not in ("feedback", "open_loop", "grid"):
            raise ValueError("search_mode must be feedback, open_loop or grid")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if self.eps_map is not None and not 0 <= self.eps_map <= 1:
            raise ValueError("eps_map must be a loss tolerance in [0, 1]")
        if self.eps_teacher_rank is not None and not 0 <= self.eps_teacher_rank <= 1:
            raise ValueError("eps_teacher_rank must be in [0, 1] or None")
        if not 0 <= self.min_byte_saving <= 1:
            raise ValueError("min_byte_saving must be in [0, 1]")
        for key in ("node_ratios", "feature_ratios"):
            values = getattr(self, key)
            if not values or not all(0 < x <= 1 for x in values):
                raise ValueError(f"{key} must contain ratios in (0, 1]")
        if not self.edge_fractions or not all(0 <= f <= 1 for f in self.edge_fractions):
            raise ValueError("edge_fractions must be in [0, 1]")
        for key in ("epochs", "gate_epochs", "hidden", "probe_dim", "restarts", "feature_rounds", "max_evaluations"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not 0 < self.alpha <= 1 or not 0 <= self.contrast < 1:
            raise ValueError("invalid path or contrast weight")
        if not all(np.isfinite(x) and x >= 0 for x in (self.eps_graph, self.eps_task, self.sparsity)):
            raise ValueError("tolerances and sparsity must be finite and nonnegative")
        if not all(np.isfinite(x) and x > 0 for x in (self.temperature, self.learning_rate)):
            raise ValueError("temperature and learning rate must be finite and positive")
        for key in ("negative_count", "medoid_iterations", "seed", "hops"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if self.medoid_limit is not None and (not isinstance(self.medoid_limit, int) or self.medoid_limit < 1):
            raise ValueError("medoid_limit must be positive or None")


def _standardize_features(features):
    """Remove true constants and compute z-scores even at extreme finite scales."""
    constant = features.min(axis=0) == features.max(axis=0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mean, scale = features.mean(axis=0), features.std(axis=0)
        ordinary = ~constant & np.isfinite(mean) & np.isfinite(scale) & (scale >= np.sqrt(np.finfo(float).tiny))
        result = np.zeros_like(features, dtype=np.float64)
        result[:, ordinary] = (features[:, ordinary] - mean[ordinary]) / scale[ordinary]
    unusual = ~(constant | ordinary)
    if unusual.any():
        columns = features[:, unusual]
        scaled = columns / np.abs(columns).max(axis=0)
        result[:, unusual] = (scaled - scaled.mean(axis=0)) / scaled.std(axis=0)
    return result


class PropagationCheck:
    def __init__(self, transition, degree, standardized, config):
        rng = np.random.default_rng(config.seed)
        phi = standardized
        self.projected = phi.shape[1] > config.probe_dim
        if self.projected:
            projection = rng.normal(size=(phi.shape[1], config.probe_dim)) / np.sqrt(config.probe_dim)
            phi = phi @ projection
        self.added_probe = len(phi) > 1 and not np.any(phi.var(axis=0) > 1e-14)
        if self.added_probe:
            phi = np.column_stack((phi, rng.normal(size=len(phi))))
        self.variance = float(phi.var(axis=0).mean())
        self.transition = transition
        # Rescale both weighted norms and the absolute epsilon by the same
        # factor. A finite row mass need not imply a finite sum over all rows.
        degree_scale = degree.max()
        self.degree = degree / degree_scale
        self.signals = [phi]
        for _ in range(config.hops):
            self.signals.append(transition @ self.signals[-1])
        self.denominator = np.sqrt(np.sum(self.degree[:, None] * phi**2)) + 1e-12 / np.sqrt(degree_scale)

    def measure(self, partition, coarse):
        signal = self.signals[0][partition.centers]
        errors = []
        for hop, original in enumerate(self.signals):
            if hop:
                signal = coarse @ signal
            difference = original - signal[partition.owner]
            norm = np.sqrt(np.sum(self.degree[:, None] * difference**2))
            errors.append(float(norm / self.denominator))
        if not np.isfinite(errors).all():
            raise FloatingPointError("propagation error is not finite")
        return errors

    def operator_error(self, partition, coarse):
        owner = partition.owner
        assignment = sparse.csr_matrix((np.ones(len(owner)), (np.arange(len(owner)), owner)),
                                       shape=(len(owner), len(partition.centers)))
        diff = self.transition @ assignment - coarse[owner]
        return float(np.asarray(abs(diff).sum(axis=1)).max())


def _partition_options(lengths, base, train_targets, counts, probe, degree, medoid_limit):
    yield "median", base
    merged = merge_small(lengths, base, candidate_limit=medoid_limit)
    if merged is not None:
        yield "merge", merged
    sizes = np.bincount(base.owner)
    if sizes.max() <= 1:
        return
    rates = np.nan_to_num(train_targets)
    entropy = ((entr(rates) + entr(1 - rates)) * counts).sum(axis=1)
    observed = counts.sum(axis=1)
    np.divide(entropy, observed, out=entropy, where=observed > 0)
    residual = (probe - probe[base.centers][base.owner])**2
    # Predictive conflict and zero-hop distortion both nominate connected splits.
    # The zero-hop constraint sums squared residuals with original node mass.
    mismatch = np.bincount(base.owner, weights=degree * residual.mean(axis=1))
    score = entropy / np.log(2) + mismatch / max(mismatch.max(), 1e-12)
    score[sizes < 2] = -np.inf
    yield "split", split_ball(lengths, base, int(np.argmax(score)), candidate_limit=medoid_limit)


@dataclass
class SearchResult:
    graph: bytes
    report: dict


def compress(data: Dataset, config=Config(), *, cpu_pool=None):
    n, p = data.features.shape
    full_columns = np.arange(p)
    looped = (data.adjacency + sparse.eye(n, format="csr")).tocsr()
    with np.errstate(over="ignore"):
        degree = np.asarray(looped.sum(axis=1)).ravel()
    if not np.isfinite(degree).all():
        raise ValueError("an original node's total edge weight exceeds the float64 range")
    transition = looped.multiply((1 / degree)[:, None]).tocsr()
    components, _ = connected_components(data.adjacency, directed=False)
    standardized = _standardize_features(data.features)
    check = PropagationCheck(transition, degree, standardized, config)
    train_params = dict(seed=config.seed, hidden=config.hidden, learning_rate=config.learning_rate,
                        task=data.task, device=config.device)
    identity = Partition(np.arange(n), np.arange(n))
    full_targets, full_counts = aggregate_labels(identity.owner, n, data.labels, data.train_mask)
    full_logits = train_classifier(transition, data.features, full_targets, full_counts,
                                   epochs=config.epochs, **train_params)
    baseline_loss = observed_loss(full_logits, data.labels, data.val_mask, data.task)
    baseline_bce = observed_bce(full_logits, data.labels, data.val_mask)
    baseline_map = classification_metrics(full_logits, data.labels, data.val_mask, data.task)["map"]
    teacher = None
    if config.eps_teacher_rank is not None:
        supported = ((data.labels == 1) & data.train_mask).any(axis=0)
        teacher = TaskRankingCheck(full_logits, transition, supported, config.hops, task=data.task)
    if config.eps_map is not None and baseline_map is None:
        raise ValueError("validation mAP requires at least one observed positive validation label")
    best_graph = graph_archive(looped, data.features, full_targets, full_counts, identity, full_columns)
    full_bytes = len(best_graph)
    edge_count = data.adjacency.nnz // 2
    records = []
    best_record = None
    best_logits = full_logits
    best_history = ()
    full_record = {"candidate_id": 0, "bytes": full_bytes, "validation_bce": baseline_bce,
                   "validation_loss": baseline_loss,
                   "validation_map": baseline_map, "message_error": 0., "feasible": True, "status": "feasible",
                   "teacher_rank_error": 0. if teacher is not None else None}
    evaluated = {sha256(best_graph).digest(): full_record}
    overflowed = []
    work = {"classifier_fits": 1, "gate_fits": 0}
    trace = []

    def rank(op, a, x, z, y, counts):
        work["gate_fits"] += 1
        return rank_features(op, a, x, z, y, counts, epochs=config.gate_epochs,
                             sparsity=config.sparsity, cpu_pool=cpu_pool, **train_params)

    def geometry(columns):
        return make_metric(data.adjacency, transition, standardized, columns, config.alpha,
                           cpu_pool=cpu_pool)

    def evaluate(partition, columns, adjacency, operator, targets, counts, spec):
        nonlocal best_graph, best_record, best_logits, best_history
        rows = data.features[np.ix_(partition.centers, columns)]
        encoded = graph_archive(adjacency, rows, targets, counts, partition, columns)
        fingerprint = sha256(encoded).digest()
        if fingerprint in evaluated:
            return evaluated[fingerprint]
        hops = check.measure(partition, operator)
        m = len(partition.centers)
        edges = (adjacency.nnz - m) // 2
        rec = {**spec, "candidate_id": len(records) + 1, "balls": m, "columns": columns.tolist(), "edges": edges,
               "bytes": len(encoded), "byte_ratio": len(encoded) / full_bytes,
               "node_ratio": m / n, "feature_ratio": len(columns) / p,
               "edge_ratio": edges / edge_count if edge_count else None,
               "hop_errors": hops, "message_error": max(hops), "validation_bce": None,
               "validation_bce_increase": None, "validation_loss": None, "validation_loss_increase": None,
               "validation_map": None, "validation_map_loss": None,
               "teacher_rank_error": None, "teacher_rank_by_hop": None, "teacher_repair_ball": None,
               "feasible": False}
        records.append(rec)
        evaluated[fingerprint] = rec
        if max(hops) > config.eps_graph:
            rec["status"] = "exceeds_propagation_tolerance"
            return rec
        work["classifier_fits"] += 1
        logits = train_classifier(operator, rows, targets, counts, epochs=config.epochs, **train_params)
        lifted = logits[partition.owner]
        val = observed_loss(lifted, data.labels, data.val_mask, data.task)
        val_bce = observed_bce(lifted, data.labels, data.val_mask)
        val_map = classification_metrics(lifted, data.labels, data.val_mask, data.task)["map"]
        map_loss = baseline_map - val_map if baseline_map is not None else None
        if teacher is not None:
            direct = teacher.measure(partition, operator, logits)
            rec.update(teacher_rank_by_hop=direct, teacher_rank_error=max(direct))
            if max(direct) > config.eps_teacher_rank:
                rec["teacher_repair_ball"] = teacher.worst_ball(partition, operator, logits, int(np.argmax(direct)))
        increase = val - baseline_loss
        status = "feasible"
        if increase > config.eps_task:
            status = "exceeds_task_tolerance"
        elif config.eps_map is not None and map_loss > config.eps_map:
            status = "exceeds_map_tolerance"
        elif teacher is not None and rec["teacher_rank_error"] > config.eps_teacher_rank:
            status = "exceeds_teacher_rank_tolerance"
        feasible = status == "feasible"
        rec.update(validation_bce=val_bce, validation_bce_increase=val_bce-baseline_bce,
                   validation_loss=val, validation_loss_increase=increase, validation_map=val_map,
                   validation_map_loss=map_loss, feasible=feasible, status=status)
        # Identity wins ties in byte count; among genuine compressions prefer lower val BCE.
        improves_parent = config.search_mode != "feedback" or len(encoded) < spec["parent_bytes"]
        if feasible and improves_parent and 1 - len(encoded) / full_bytes >= config.min_byte_saving and (len(encoded) < len(best_graph) or
                         (best_record is not None and len(encoded) == len(best_graph)
                          and val < best_record["validation_loss"])):
            best_graph, best_record, best_logits, best_history = encoded, rec, logits, partition.history
        return rec

    def run_grid():
        initial_counts = sorted({max(components, int(np.ceil(n * ratio))) for ratio in config.node_ratios})
        feature_sizes = sorted({max(1, int(np.ceil(p * ratio))) for ratio in config.feature_ratios})
        for restart in range(config.restarts):
            seed = config.seed + restart
            for count in initial_counts:
                frontier = [full_columns]
                seen_columns = set()
                for round_index in range(config.feature_rounds + 1):
                    next_frontier = []
                    for columns in frontier:
                        key = tuple(columns)
                        if key in seen_columns:
                            continue
                        seen_columns.add(key)
                        lengths, embedding = geometry(columns)
                        base = fit_partition(lengths, count, seed, max_iter=config.medoid_iterations,
                                             candidate_limit=config.medoid_limit)
                        base_targets, base_counts = aggregate_labels(base.owner, len(base.centers),
                                                                    data.labels, data.train_mask)
                        gate_parent = None
                        parent_key = None
                        for name, part in _partition_options(lengths, base, base_targets, base_counts, check.signals[0],
                                                             check.degree, config.medoid_limit):
                            if part is base:
                                targets, counts = base_targets, base_counts
                            else:
                                targets, counts = aggregate_labels(part.owner, len(part.centers), data.labels, data.train_mask)
                            for fraction in config.edge_fractions:
                                strengths = (0., config.contrast) if name == "merge" and config.contrast > 0 else (0.,)
                                for strength in strengths:
                                    spec = {"partition": name, "initial_balls": count, "seed": seed,
                                            "feature_round": round_index, "edge_fraction": fraction,
                                            "contrast": strength}
                                    try:
                                        a, op = build_coarse(looped, part, embedding, fraction, strength,
                                                             config.negative_count, config.temperature, cpu_pool=cpu_pool)
                                    except CoarseFlowOverflow as exc:
                                        overflowed.append({**spec, "columns": columns.tolist(), "reason": str(exc)})
                                        continue
                                    if len(records) >= config.max_evaluations:
                                        return "evaluation_budget"
                                    record = evaluate(part, columns, a, op, targets, counts, spec)
                                    if record["feasible"]:
                                        quality = (record["bytes"], record["validation_loss"])
                                        if parent_key is None or quality < parent_key:
                                            parent_key = quality
                                            gate_parent = (part, a, op, targets, counts)
                        # A bounded expansion: p -> requested sizes -> one re-ranked same-size swap per branch.
                        if round_index < config.feature_rounds and p > 1:
                            if len(records) >= config.max_evaluations:
                                return "evaluation_budget"
                            if gate_parent is None:
                                try:
                                    a, op = build_coarse(looped, base, embedding)
                                    gate_parent = (base, a, op, base_targets, base_counts)
                                except CoarseFlowOverflow:
                                    gate_parent = (identity, looped, transition, full_targets, full_counts)
                            parent, a, op, targets, counts = gate_parent
                            probs = rank(op, a, data.features[parent.centers], standardized[parent.centers], targets, counts)
                            order = np.lexsort((full_columns, -probs))
                            sizes = feature_sizes if round_index == 0 else [len(columns)]
                            next_frontier.extend(np.sort(order[:size]) for size in sizes)
                    frontier = next_frontier
                    if not frontier:
                        break
        return "grid_exhausted"

    if config.search_mode == "grid":
        stop_reason = run_grid()
    else:
        def score(part, columns, embedding, fraction, strength, spec):
            try:
                a, op = build_coarse(looped, part, embedding, fraction, strength,
                                     config.negative_count, config.temperature, cpu_pool=cpu_pool)
            except CoarseFlowOverflow as exc:
                overflowed.append({**spec, "columns": columns.tolist(), "reason": str(exc)})
                return None
            targets, counts = aggregate_labels(part.owner, len(part.centers), data.labels, data.train_mask)
            rec = evaluate(part, columns, a, op, targets, counts, spec)
            return State(part, columns, fraction, strength, a, op, targets, counts, rec)

        def order(state):
            anchors = state.part.centers
            probabilities = rank(state.op, state.adjacency, data.features[anchors], standardized[anchors],
                                 state.targets, state.counts)
            return np.lexsort((full_columns, -probabilities))

        initial = State(identity, full_columns, 1., 0., looped, transition, full_targets, full_counts, full_record)
        trace, stop_reason = run_feedback(initial, data.adjacency, check, components, config, geometry,
                                          order, score, lambda: len(records), cpu_pool=cpu_pool)

    _, final_op, arrays = load_compressed(BytesIO(best_graph))
    selected = Partition(arrays["centers"], arrays["owner"], best_history)
    predictions = best_logits[selected.owner]
    test = None
    baseline_test = None
    if data.test_mask.any():
        test = classification_metrics(predictions, data.labels, data.test_mask, data.task)
        test["bce"] = observed_bce(predictions, data.labels, data.test_mask)
        test["loss"] = observed_loss(predictions, data.labels, data.test_mask, data.task)
        baseline_test = classification_metrics(full_logits, data.labels, data.test_mask, data.task)
        baseline_test["bce"] = observed_bce(full_logits, data.labels, data.test_mask)
        baseline_test["loss"] = observed_loss(full_logits, data.labels, data.test_mask, data.task)
    final_hops = check.measure(selected, final_op)
    cross = sparse.triu(final_op, k=1, format="coo")
    counts = arrays["counts"]
    support = [int(np.count_nonzero((counts[cross.row, j] > 0) & (counts[cross.col, j] > 0)))
               for j in range(counts.shape[1])]
    train_positives = ((data.labels == 1) & data.train_mask).sum(axis=0)
    positive_labels = train_positives[train_positives > 0]
    rare = ((train_positives > 0) & (train_positives <= np.quantile(positive_labels, .25))
            if positive_labels.size else np.zeros_like(train_positives, dtype=bool))
    # Define rarity from training counts; test labels enter only the final outcome diagnostics.
    if data.task == "multiclass":
        test_classes = data.labels.argmax(axis=1)
        rare_nodes = np.isin(test_classes, np.flatnonzero(rare)) & data.test_mask.any(axis=1)
        rare_count = int(rare_nodes.sum())
        predicted_classes = predictions.argmax(axis=1)
        recalled = int(np.count_nonzero(rare_nodes & (test_classes == predicted_classes)))
    else:
        test_positives = (data.labels[:, rare] == 1) & data.test_mask[:, rare]
        rare_count = int(test_positives.sum())
        recalled = int(((predictions[:, rare] >= 0) & test_positives).sum())
    diagnostics = {"double_observed_edges_per_label": support, "mean_self_retention": float(final_op.diagonal().mean()),
                   "no_train_positive_labels": np.flatnonzero(train_positives == 0).tolist(),
                   "rare_labels_by_train_positive_count": np.flatnonzero(rare).tolist(),
                   "rare_test_positives": rare_count, "rare_test_recall": recalled / rare_count if rare_count else None}
    summary = {"outcome": "compressed" if best_record else "full_graph_fallback",
               "bytes": len(best_graph), "byte_ratio": len(best_graph) / full_bytes, "balls": len(selected.centers),
               "features": len(arrays["columns"]), "edges": (final_op.nnz - len(selected.centers)) // 2,
               "message_error": max(final_hops), "hop_errors": final_hops,
               "operator_error": check.operator_error(selected, final_op),
               "task": data.task, "device": config.device,
               "validation_bce": baseline_bce if best_record is None else best_record["validation_bce"],
               "validation_loss": baseline_loss if best_record is None else best_record["validation_loss"],
               "validation_map": baseline_map if best_record is None else best_record["validation_map"],
               "teacher_rank_error": (full_record if best_record is None else best_record)["teacher_rank_error"],
               "test": test, "candidate": best_record, "history": list(best_history), "diagnostics": diagnostics}
    report = {"config": asdict(config), "full_graph": {"nodes": n, "features": p, "labels": data.labels.shape[1],
              "edges": edge_count, "components": int(components), "bytes": full_bytes,
              "task": data.task, "validation_bce": baseline_bce, "validation_loss": baseline_loss,
              "validation_map": baseline_map,
              "teacher_rank_error": full_record["teacher_rank_error"], "test": baseline_test},
              "probe": {"dimension": check.signals[0].shape[1], "projected": check.projected,
                        "added_nonconstant_signal": check.added_probe, "mean_column_variance": check.variance},
              "best": summary, "candidates": records, "unrepresentable_proposals": overflowed,
              "task_signal": {"enabled": teacher is not None, "top_fraction": .1,
                              "active_labels_per_hop": teacher.active_labels_per_hop if teacher is not None else None},
              "feedback_trace": trace, "search": {**work, "unique_evaluations": len(records),
                                                  "budget": config.max_evaluations, "stop_reason": stop_reason}}
    return SearchResult(best_graph, report)
