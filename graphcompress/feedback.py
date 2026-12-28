"""Feedback search on inherited graph states and an acceptance-blind ablation."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .feedback_structure import align_centers, merge_batch, refine_partition
from .structure import Partition, split_ball


@dataclass
class State:
    part: Partition
    columns: np.ndarray
    fraction: float
    strength: float
    adjacency: sparse.csr_matrix
    op: sparse.csr_matrix
    targets: np.ndarray
    counts: np.ndarray
    record: dict


def _residual_ball(state, check, hop):
    """Largest ball contribution to the squared error at the offending hop."""
    signal = check.signals[0][state.part.centers]
    for _ in range(hop):
        signal = state.op @ signal
    owner = state.part.owner
    squared = np.sum((check.signals[hop] - signal[owner]) ** 2, axis=1)
    contribution = np.bincount(owner, weights=check.degree * squared)
    splittable = np.bincount(owner) > 1
    if not splittable.any():
        return None
    contribution[~splittable] = -np.inf
    return int(np.argmax(contribution))


def _fixed_fraction(index):
    """Breadth-first dyadic proposal schedule, independent of all measurements."""
    level = index.bit_length()
    return (2 * (index - 2 ** (level - 1)) + 1) / 2 ** level


def run_feedback(initial, adjacency, check, components, config, geometry, order, score, used, *, cpu_pool=None):
    parent = initial
    adaptive = config.search_mode == "feedback"
    step = {"nodes": .5, "features": .5, "edges": .5}
    trace = []
    probe, degree = check.signals[0], check.degree
    for iteration in range(1, 2 * config.max_evaluations + 1):
        if used() >= config.max_evaluations:
            return trace, "evaluation_budget"
        if not adaptive:
            parent = initial
            step = dict.fromkeys(step, _fixed_fraction(iteration))
        start = used()
        part, columns = parent.part, parent.columns
        m, d = len(part.centers), len(columns)
        attempts = []
        trials = {}
        best = None
        parent_id = parent.record["candidate_id"]
        spec = {"parent_id": parent_id, "parent_bytes": parent.record["bytes"], "iteration": iteration}
        # Step sizes are fractions of removable resources, not target compression ratios.
        remove_nodes = min(m - components, max(1, int(np.ceil(step["nodes"] * (m - components)))))
        remove_features = min(d - 1, max(1, int(np.ceil(step["features"] * (d - 1)))))
        edge_fraction = max(0., parent.fraction - step["edges"])
        lengths, embedding = geometry(columns)

        def attempt(action, partition, selected, emb, fraction, strength, cause=None):
            nonlocal best
            if used() >= config.max_evaluations:
                return None
            info = {**spec, "action": action, "derived_from": cause,
                    "repair_of": cause if action in ("repair_propagation", "restore_columns", "repair_ranking") else None,
                    "edge_fraction": fraction, "contrast": strength}
            state = score(partition, selected, emb, fraction, strength, info)
            if state is None:
                attempts.append({**info, "candidate_id": None, "bytes": None, "feasible": False,
                                 "status": "unrepresentable_flow"})
                return None
            rec = state.record
            attempts.append({**info, **{k: rec.get(k) for k in
                             ("candidate_id", "feasible", "bytes", "status", "message_error",
                              "validation_loss", "validation_bce", "validation_map", "teacher_rank_error")}})
            trials[action] = state
            if rec["feasible"] and rec["bytes"] < parent.record["bytes"]:
                validation = rec.get("validation_loss", rec["validation_bce"])
                prior_validation = (best.record.get("validation_loss", best.record["validation_bce"])
                                   if best is not None else None)
                quality = (rec["bytes"], validation)
                if best is None or quality < (best.record["bytes"], prior_validation):
                    best = state
            return state

        def delete_columns(base, keep, action, fraction, cause=None, ranked=None):
            if used() >= config.max_evaluations:
                return None
            ranked = order(base) if ranked is None else ranked
            chosen = np.sort(ranked[np.isin(ranked, columns)][:keep])
            new_lengths, new_embedding = geometry(chosen)
            updated = refine_partition(new_lengths, base.part, probe, degree)
            return attempt(action, updated, chosen, new_embedding, fraction, base.strength, cause)

        # Siblings share a measured parent. The joint proposal first contracts
        # that parent, learns column utilities on the contracted graph, then
        # reassigns nodes in the retained-column metric from its inherited anchors.
        merged = None
        if remove_nodes:
            merged_part = merge_batch(adjacency, part, probe, degree, m - remove_nodes, cpu_pool=cpu_pool)
            merged = attempt("merge", merged_part, columns, embedding, parent.fraction, parent.strength)
        if remove_features and used() < config.max_evaluations:
            delete_columns(parent, d - remove_features, "delete_columns", parent.fraction)
        if remove_nodes and remove_features and merged is not None:
            delete_columns(merged, d - remove_features, "merge_and_delete", parent.fraction,
                           merged.record["candidate_id"])
        if parent.fraction > 0 and used() < config.max_evaluations:
            attempt("thin_edges", part, columns, embedding, edge_fraction, parent.strength)
        if merged is not None and edge_fraction < parent.fraction and used() < config.max_evaluations:
            attempt("merge_and_thin", merged.part, columns, embedding, edge_fraction, parent.strength,
                    merged.record["candidate_id"])
        if config.contrast and merged is not None and used() < config.max_evaluations:
            attempt("contrast_merge", merged.part, columns, embedding, parent.fraction,
                    config.contrast, merged.record["candidate_id"])

        if adaptive:
            joint = trials.get("merge_and_delete")
            failed = next((s for s in (joint, merged) if s is not None
                           and s.record["status"] == "exceeds_propagation_tolerance"), None)
            if failed is not None and used() < config.max_evaluations:
                hop = int(np.argmax(failed.record["hop_errors"]))
                ball = _residual_ball(failed, check, hop)
                if ball is not None:
                    child_lengths, child_embedding = geometry(failed.columns)
                    child = split_ball(child_lengths, failed.part, ball, candidate_limit=config.medoid_limit)
                    child = align_centers(child, probe, degree)
                    attempt("repair_propagation", child, failed.columns, child_embedding, failed.fraction,
                            failed.strength, failed.record["candidate_id"])
            # Restore some removed columns when the deployed classifier lost
            # prediction quality. Relearn ranks on the failed graph before refitting.
            failed = next((s for s in (joint, trials.get("delete_columns")) if s is not None and
                           s.record["status"] in ("exceeds_task_tolerance", "exceeds_map_tolerance",
                                                  "exceeds_teacher_rank_tolerance")), None)
            if failed is not None and used() < config.max_evaluations:
                omitted = d - len(failed.columns)
                if omitted >= 2:
                    ranking = order(failed)
                    available = ranking[np.isin(ranking, columns) & ~np.isin(ranking, failed.columns)]
                    restored = np.sort(np.r_[failed.columns, available[:(omitted + 1) // 2]])
                    restored_lengths, restored_embedding = geometry(restored)
                    repaired = refine_partition(restored_lengths, failed.part, probe, degree)
                    attempt("restore_columns", repaired, restored, restored_embedding, failed.fraction,
                            failed.strength, failed.record["candidate_id"])
            if merged is not None and merged.record.get("teacher_repair_ball") is not None and used() < config.max_evaluations:
                child = split_ball(lengths, merged.part, merged.record["teacher_repair_ball"],
                                   candidate_limit=config.medoid_limit)
                child = align_centers(child, probe, degree)
                attempt("repair_ranking", child, columns, embedding, merged.fraction, merged.strength,
                        merged.record["candidate_id"])

        accepted = best if adaptive else None
        trace.append({"parent_id": parent_id, "accepted_id": accepted.record["candidate_id"] if accepted else None,
                      "steps": step.copy(), "attempts": attempts})
        if used() >= config.max_evaluations:
            return trace, "evaluation_budget"
        if adaptive:
            for dimension, action in (("nodes", "merge"), ("features", "delete_columns"), ("edges", "thin_edges")):
                trial = trials.get(action)
                if trial is None or not trial.record["feasible"] or trial.record["bytes"] >= parent.record["bytes"]:
                    step[dimension] /= 2
            if accepted is not None:
                parent = accepted
            elif remove_nodes <= 1 and remove_features <= 1 and (
                    parent.fraction == 0 or step["edges"] * adjacency.nnz <= 1):
                return trace, "no_feasible_improvement"
        elif start == used() and iteration >= config.max_evaluations:
            return trace, "fixed_schedule_exhausted"
    return trace, "proposal_round_limit"
