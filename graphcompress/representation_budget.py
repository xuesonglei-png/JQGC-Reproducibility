"""Select representative graphs by decoded readout fidelity and serialized size."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from scipy import sparse

from .anchor_interpolation import AnchorLift, fit_anchor_lift
from .diffusion_readout import (
    READOUTS, diffusion_readouts_with_basis, normalized_symmetric_operator, readouts_from_operator)
from .representation_graph import RepresentativeGraph, RepresentativeHierarchy
from .structure import Partition


SELECTION_PROTOCOL = "decoded-two-anchor-multiview-feedback-v7-consistent-partition"
FEEDBACK_REFINEMENT_SCOPE = (
    "one post-search refinement of the lowest-byte initial feasible candidate when both nodes and columns are reduced"
)
FEEDBACK_ACCEPTANCE_RULE = (
    "the refined candidate must pass the same full-attribute decoded two-anchor readout-fidelity and "
    "strict storage gates; it replaces the current choice only when exact total file bytes improve, "
    "with decoded error as a tie-break"
)
SELECTION_OBJECTIVE = (
    "minimize actual serialized quotient plus fitted two-anchor map bytes subject to deployed "
    "two-, four-hop, and mixed-readout RRMSE tolerance; the Gaussian probe is ordering-only; "
    "refine only the initial smallest feasible candidate for the requested structure/column feedback "
    "rounds, materialize the final partition from its final columns, and reapply the same exact "
    "fidelity and storage gates; use the selected merge and readout-column objectives; labels are excluded"
)


def validate_budget_metadata(metadata, *, expected_readout_dim=None, expected_merge_objective=None,
                             expected_column_objective=None, expected_feedback_rounds=None):
    """Reject cached budgets made with a different fidelity or selection objective."""
    if metadata.get("selection_protocol") != SELECTION_PROTOCOL:
        raise ValueError(
            "budget was not created with the current decoded two-anchor protocol; "
            "prepare a fresh budget directory"
        )
    if metadata.get("selection_objective") != SELECTION_OBJECTIVE:
        raise ValueError("budget metadata does not match the current selection objective")
    feedback_selection = metadata.get("feedback_selection")
    if (not isinstance(feedback_selection, dict)
            or feedback_selection.get("scope") != FEEDBACK_REFINEMENT_SCOPE
            or feedback_selection.get("acceptance_rule") != FEEDBACK_ACCEPTANCE_RULE):
        raise ValueError("budget metadata is missing the current feedback-selection record")
    if metadata.get("merge_objective") not in {"spatial", "multiview"}:
        raise ValueError("budget metadata is missing a supported merge objective")
    if metadata.get("column_objective") not in {"raw_sse", "multiview_readout"}:
        raise ValueError("budget metadata is missing a supported column objective")
    if metadata.get("anchor_fit_objective", "raw_sse") not in {
            "raw_sse", "equal_relative_view_error", "raw_sign_relative_error"}:
        raise ValueError("budget metadata is missing a supported anchor-fit objective")
    if not isinstance(metadata.get("multiview_width"), int) or metadata["multiview_width"] < 1:
        raise ValueError("budget metadata is missing a valid multiview width")
    if not isinstance(metadata.get("readout_dim"), int) or metadata["readout_dim"] < 1:
        raise ValueError("budget metadata is missing a valid readout dimension")
    if (not isinstance(metadata.get("feedback_rounds"), int)
            or metadata["feedback_rounds"] < 0):
        raise ValueError("budget metadata is missing a valid feedback round count")
    if expected_readout_dim is not None and metadata["readout_dim"] != expected_readout_dim:
        raise ValueError("budget readout dimension differs from the downstream readout dimension")
    if (expected_merge_objective is not None
            and metadata["merge_objective"] != expected_merge_objective):
        raise ValueError("budget merge objective differs from the requested merge objective")
    if (expected_column_objective is not None
            and metadata["column_objective"] != expected_column_objective):
        raise ValueError("budget column objective differs from the requested column objective")
    if (expected_feedback_rounds is not None
            and metadata["feedback_rounds"] != expected_feedback_rounds):
        raise ValueError("budget feedback rounds differ from the requested feedback rounds")


@dataclass
class BudgetChoice:
    graph: RepresentativeGraph
    candidates: list
    chosen: int
    lift: AnchorLift | None = None
    feedback_selection: dict | None = None


def _balanced_walk(adjacency):
    """Compatibility wrapper for the operator used by deployed readouts."""
    return normalized_symmetric_operator(adjacency)


def _payload_bytes(matrix):
    # These five inputs use float32 values, with int32 CSR indices.
    if sparse.issparse(matrix):
        return 4 * (2 * matrix.nnz + matrix.shape[0] + 1)
    return 4 * int(np.prod(matrix.shape))


def _matrix_file_bytes(matrix):
    stream = BytesIO()
    if sparse.issparse(matrix):
        sparse.save_npz(stream, sparse.csr_matrix(matrix), compressed=True)
    else:
        np.save(stream, np.asarray(matrix), allow_pickle=False)
    return stream.tell()


def _graph_file_bytes(graph):
    """Size of a non-identity candidate as actually saved, including its column map."""
    size = _matrix_file_bytes(graph.adjacency) + _matrix_file_bytes(graph.features)
    # A columns-only cut still writes maps.npz even if every node is its own representative.
    stream = BytesIO()
    np.savez_compressed(stream, owner=graph.partition.owner.astype(np.int32),
                        centers=graph.partition.centers.astype(np.int32),
                        columns=graph.columns.astype(np.int32))
    size += stream.tell()
    return int(size)


def _lift_file_bytes(lift):
    """Measure the exact NPZ written by AnchorLift.save without a temporary file."""
    arrays = dict(rows=lift.rows, secondary=lift.secondary, weights=lift.weights,
                  fit_errors=np.array([lift.hard_fit_error, lift.fit_error], dtype=np.float64))
    if lift.tertiary is not None:
        arrays['tertiary'] = lift.tertiary
        arrays['tertiary_weights'] = lift.tertiary_weights
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.tell()


def _lift_file_bytes_upper_bound(graph):
    """Bound the uncompressed map payload plus ZIP/NPY headers and deflate overhead."""
    noncenters = len(graph.partition.owner) - len(graph.partition.centers)
    row_width = 2 if len(graph.partition.owner) <= 2 ** 16 else 4
    anchor_width = 2 if len(graph.partition.centers) <= 2 ** 16 else 4
    raw_payload = noncenters * (row_width + anchor_width + 2) + 16
    return int(np.ceil(raw_payload * 1.02) + 4096)


def _probe_scales(reference):
    return {name: max(float(np.linalg.norm(value)), 1e-12)
            for name, value in reference.items()}


def _relative_readout_errors(reference, estimate, scales):
    return {name: float(np.linalg.norm(estimate[name] - reference[name]) / scales[name])
            for name in READOUTS}


class _FidelityProbe:
    """Gaussian attribute sketch evaluated on the deployed diffusion operator."""

    def __init__(self, operator, features, seed, stream_id):
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream_id]))
        self.directions = rng.standard_normal((features.shape[1], 32)).astype(np.float32) / np.sqrt(np.float32(32))
        signals = features @ self.directions
        self.target = readouts_from_operator(operator, signals)
        self.scales = _probe_scales(self.target)

    def project(self, graph):
        return np.asarray(graph.features @ self.directions[graph.columns], dtype=np.float32)

    def errors(self, graph, projection, lift=None):
        estimate = readouts_from_operator(_balanced_walk(graph.adjacency), projection)
        if lift is None:
            estimate = {name: value[graph.partition.owner] for name, value in estimate.items()}
        else:
            estimate = lift.apply(estimate)
        return _relative_readout_errors(self.target, estimate, self.scales)


def _decoded_readout_errors(reference, reference_basis, estimate, estimate_basis,
                            columns, owner, lift):
    """Compare deployed readouts after mapping both SVD spaces to original columns."""
    reference_basis = None if reference_basis is None else np.asarray(reference_basis, dtype=np.float64)
    estimate_basis = None if estimate_basis is None else np.asarray(estimate_basis, dtype=np.float64)
    reference_gram = None if reference_basis is None else reference_basis @ reference_basis.T
    estimate_gram = None if estimate_basis is None else estimate_basis @ estimate_basis.T
    if reference_basis is None:
        cross = None if estimate_basis is None else estimate_basis
    elif estimate_basis is None:
        cross = reference_basis[:, columns]
    else:
        cross = reference_basis[:, columns] @ estimate_basis.T

    totals = {name: np.zeros(2, dtype=np.float64) for name in READOUTS}
    for name in READOUTS:
        decoded = lift.apply(estimate[name]) if lift is not None else estimate[name][owner]
        for start in range(0, len(decoded), 1024):
            stop = min(start + 1024, len(decoded))
            original = np.asarray(reference[name][start:stop], dtype=np.float64)
            compressed = np.asarray(decoded[start:stop], dtype=np.float64)
            if cross is None:
                projected = original[:, columns]
            elif reference_basis is None:
                projected = original[:, columns] @ cross.T
            else:
                projected = original @ cross
            full_energy = original if reference_gram is None else original @ reference_gram
            estimate_energy = compressed if estimate_gram is None else compressed @ estimate_gram
            totals[name][0] += np.einsum("ij,ij->", full_energy, original, dtype=np.float64)
            totals[name][1] += np.einsum("ij,ij->", full_energy, original, dtype=np.float64)
            totals[name][0] += np.einsum("ij,ij->", estimate_energy, compressed, dtype=np.float64)
            totals[name][0] -= 2 * np.einsum("ij,ij->", projected, compressed, dtype=np.float64)
    return {name: float(np.sqrt(max(total[0], 0.)) / max(np.sqrt(total[1]), 1e-12))
            for name, total in totals.items()}


class _FullAttributeFidelity:
    """Measure actual deployed SVD readouts after hard or two-anchor row decoding."""

    def __init__(self, adjacency, features, *, dim, seed):
        self.reference, self.reference_basis = diffusion_readouts_with_basis(
            adjacency, features, dim=dim, seed=seed)
        self.dim, self.seed = dim, seed

    def readouts(self, graph):
        return diffusion_readouts_with_basis(
            graph.adjacency, graph.features, dim=self.dim, seed=self.seed)

    def errors(self, graph, lift=None, estimate=None):
        if estimate is None:
            estimate = self.readouts(graph)
        estimate_values, estimate_basis = estimate
        return _decoded_readout_errors(self.reference, self.reference_basis, estimate_values,
                                       estimate_basis, graph.columns, graph.partition.owner, lift)


def _evaluate_cut(variants, probe, nodes, columns, stage, total_bytes, total_file_bytes, tolerance,
                  merge_objective, column_objective, multiview_width):
    shared = next(iter(variants.values()))  # Common partition and columns for all edge strengths.
    selected = shared.columns
    projection = probe.project(shared)
    mappings = len(shared.partition.owner) + len(shared.partition.centers) + len(selected)
    common_bytes = _payload_bytes(shared.features) + 4 * mappings
    for strength, graph in variants.items():
        probe_errors = probe.errors(graph, projection)
        probe_max = max(probe_errors.values())
        payload = int(_payload_bytes(graph.adjacency) + common_bytes)
        graph_file_bytes = _graph_file_bytes(graph)
        lift_upper = _lift_file_bytes_upper_bound(graph)
        total_input_file_bytes_upper = graph_file_bytes + lift_upper
        report = {
            "requested_nodes": nodes,
            "requested_columns": columns,
            "node_count": len(graph.partition.centers),
            "column_count": len(selected),
            "payload_bytes": payload,
            "payload_ratio": payload / total_bytes,
            "file_bytes": graph_file_bytes,
            "lift_file_bytes_upper_bound": lift_upper,
            "total_input_file_bytes_upper_bound": total_input_file_bytes_upper,
            "file_ratio": total_input_file_bytes_upper / total_file_bytes,
            "contrast_strength": strength,
            "merge_objective": merge_objective,
            "column_objective": column_objective,
            "feedback_rounds": graph.feedback_rounds,
            "feedback_converged": graph.feedback_converged,
            "feedback_final_partition_rebuilt": graph.feedback_final_partition_rebuilt,
            "multiview_width": multiview_width,
            "probe_readout_rrmse": probe_errors,
            "probe_max_readout_rrmse": probe_max,
            "probe_pass": probe_max <= tolerance,
            "full_attribute_hard_readout_rrmse": None,
            "full_attribute_hard_max_readout_rrmse": None,
            "full_attribute_two_anchor_readout_rrmse": None,
            "full_attribute_two_anchor_max_readout_rrmse": None,
            "audit_probe_hard_readout_rrmse": None,
            "audit_probe_two_anchor_readout_rrmse": None,
            "actual_lift_file_bytes": None,
            "actual_total_input_file_bytes": None,
            "actual_file_ratio": None,
            "hard_fidelity_pass": False,
            "two_anchor_fidelity_pass": False,
            "storage_pass": False,
            "feasible": False,
            "refinement_stage": stage,
        }
        yield graph, report


def select_budget(adjacency, features, *, seed, tolerance=.35, policy="adaptive",
                  merge_objective="multiview", column_objective="multiview_readout",
                  multiview_width=16, readout_dim=128, feedback_rounds=1,
                  anchor_fit_objective="raw_sse", contrast_strengths=(0., .25)):
    """Select the smallest stored quotient and fitted two-anchor map under a label-free gate.

    A common Gaussian sketch provides a cheap first-stage screen. The method then
    evaluates the deployed SVD readouts in a shared original-feature coordinate system,
    fits each surviving two-anchor map, and checks decoded fidelity and exact file size.
    Hard-owner decoded fidelity is recorded as a diagnostic and does not exclude a
    candidate that the two-anchor decoder can recover.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid propagation error tolerance")
    contrast_strengths = tuple(contrast_strengths)
    if (not contrast_strengths or len(set(contrast_strengths)) != len(contrast_strengths)
            or any(not np.isfinite(value) or not 0 <= value < 1 for value in contrast_strengths)):
        raise ValueError('contrast strengths must be distinct finite values in [0, 1)')
    n, p = features.shape
    if (merge_objective not in {"spatial", "multiview"}
            or column_objective not in {"raw_sse", "multiview_readout"}
            or multiview_width < 1 or readout_dim < 1
            or anchor_fit_objective not in {"raw_sse", "equal_relative_view_error", "raw_sign_relative_error"}
            or not isinstance(feedback_rounds, (int, np.integer)) or feedback_rounds < 0):
        raise ValueError("invalid selection objective, feedback rounds or readout dimension")
    if adjacency.shape != (n, n) or min(n, p) < 1:
        raise ValueError("adjacency and feature dimensions do not match")
    identity = RepresentativeGraph(adjacency, features, Partition(np.arange(n), np.arange(n)), np.arange(p))
    total_bytes = int(_payload_bytes(adjacency) + _payload_bytes(features))
    total_file_bytes = _matrix_file_bytes(adjacency) + _matrix_file_bytes(features)
    zero_errors = dict.fromkeys(READOUTS, 0.)
    reference = {
        "requested_nodes": 1., "requested_columns": 1., "node_count": n, "column_count": p,
        "payload_bytes": total_bytes, "payload_ratio": 1., "file_bytes": total_file_bytes,
        "lift_file_bytes_upper_bound": 0, "total_input_file_bytes_upper_bound": total_file_bytes,
        "file_ratio": 1., "actual_lift_file_bytes": 0, "actual_total_input_file_bytes": total_file_bytes,
        "actual_file_ratio": 1., "contrast_strength": 0., "feasible": True,
        "merge_objective": merge_objective, "column_objective": column_objective,
        "anchor_fit_objective": anchor_fit_objective,
        "feedback_rounds": 0, "feedback_converged": None,
        "feedback_final_partition_rebuilt": False,
        "multiview_width": multiview_width,
        "readout_dim": readout_dim,
        "probe_readout_rrmse": zero_errors, "probe_max_readout_rrmse": 0., "probe_pass": True,
        "full_attribute_hard_readout_rrmse": zero_errors,
        "full_attribute_hard_max_readout_rrmse": 0.,
        "full_attribute_two_anchor_readout_rrmse": zero_errors,
        "full_attribute_two_anchor_max_readout_rrmse": 0.,
        "audit_probe_hard_readout_rrmse": zero_errors,
        "audit_probe_two_anchor_readout_rrmse": zero_errors,
        "hard_fidelity_pass": True, "two_anchor_fidelity_pass": True, "storage_pass": False,
    }
    reports = [reference]
    feedback_selection = {
        "scope": FEEDBACK_REFINEMENT_SCOPE,
        "acceptance_rule": FEEDBACK_ACCEPTANCE_RULE,
        "requested_rounds": int(feedback_rounds),
        "attempted": False,
        "accepted": False,
        "decision": "not_started",
        "parent_candidate_index": None,
        "refinement_candidate_index": None,
        "selected_candidate_index": 0,
        "selected_from_refinement": False,
    }
    if policy == "identity":
        feedback_selection["decision"] = "identity_policy"
        return BudgetChoice(identity, reports, 0, feedback_selection=feedback_selection)
    if policy not in {"adaptive", "fixed", "all_columns", "no_edge_reweight"}:
        raise ValueError("unknown compression policy")

    operator = normalized_symmetric_operator(adjacency)
    probe = _FidelityProbe(operator, features, seed, stream_id=7301)
    full = _FullAttributeFidelity(adjacency, features, dim=readout_dim, seed=seed)
    stages = [[(.65, .60), (.80, .75), (.90, .90)],
              [(.90, .97), (.95, .90), (.95, .96), (.975, .85), (.98, .98)],
              [(.95, 1.), (1., .95), (.99, .99)],
              [(.99, 1.), (1., .99), (.995, .995), (.999, .999)]]
    if policy == "fixed":
        stages = [[(.8, .75)]]
    if policy == "all_columns":
        stages = [[(.65, 1.), (.80, 1.), (.90, 1.)], [(.95, 1.), (.98, 1.), (.99, 1.), (.999, 1.)]]
    strengths = contrast_strengths if policy in {"adaptive", "all_columns"} else (0.,)

    fractions = {nodes for stage in stages for nodes, _ in stage}
    hierarchy = RepresentativeHierarchy(adjacency, features, fractions, seed,
                                        merge_objective=merge_objective,
                                        column_objective=column_objective,
                                        multiview_width=multiview_width,
                                        multiview_readout_dim=readout_dim, feedback_rounds=0)
    eligible = []
    for stage, grid in enumerate(stages):
        for nodes, columns in grid:
            variants = hierarchy.variants(nodes, columns, strengths)
            for graph, report in _evaluate_cut(variants, probe, nodes, columns, stage,
                                                total_bytes, total_file_bytes, tolerance,
                                                merge_objective, column_objective, multiview_width):
                report["readout_dim"] = readout_dim
                report["anchor_fit_objective"] = anchor_fit_objective
                report["hard_storage_lower_bound_pass"] = report["file_bytes"] < total_file_bytes
                report["feasible"] = False
                if report["hard_storage_lower_bound_pass"]:
                    eligible.append((graph, report))
                reports.append(report)

    # The sketch orders candidates but cannot veto them. Check every candidate
    # that could beat the current exact serialized-size bound.
    eligible.sort(key=lambda item: (item[1]["file_bytes"],
                                    item[1]["probe_max_readout_rrmse"]))
    best_choice = None

    def assess_candidate(graph, report):
        estimate = full.readouts(graph)
        hard_errors = full.errors(graph, estimate=estimate)
        hard_max = max(hard_errors.values())
        report["full_attribute_hard_readout_rrmse"] = hard_errors
        report["full_attribute_hard_max_readout_rrmse"] = hard_max
        report["hard_fidelity_pass"] = hard_max <= tolerance
        lift = fit_anchor_lift(adjacency, features, graph.partition.owner,
                               graph.partition.centers, graph.columns, seed=seed,
                               compact_adjacency=graph.adjacency,
                               compact_features=graph.features,
                               readout_dim=readout_dim,
                               fit_objective=anchor_fit_objective)
        errors = full.errors(graph, lift, estimate)
        error_max = max(errors.values())
        lift_bytes = _lift_file_bytes(lift)
        total_input_file_bytes = report["file_bytes"] + lift_bytes
        report["full_attribute_two_anchor_readout_rrmse"] = errors
        report["full_attribute_two_anchor_max_readout_rrmse"] = error_max
        report["actual_lift_file_bytes"] = lift_bytes
        report["actual_total_input_file_bytes"] = total_input_file_bytes
        report["actual_file_ratio"] = total_input_file_bytes / total_file_bytes
        report["two_anchor_fidelity_pass"] = error_max <= tolerance
        report["storage_pass"] = total_input_file_bytes < total_file_bytes
        report["feasible"] = bool(report["two_anchor_fidelity_pass"] and report["storage_pass"])
        return total_input_file_bytes, error_max, graph, report, lift

    for graph, report in eligible:
        if best_choice is not None and report["file_bytes"] > best_choice[0]:
            break
        candidate = assess_candidate(graph, report)
        if report["feasible"] and (best_choice is None or candidate[:2] < best_choice[:2]):
            best_choice = candidate

    if best_choice is None:
        feedback_selection["decision"] = "no_initial_feasible_candidate"
        return BudgetChoice(identity, reports, 0, feedback_selection=feedback_selection)

    previous_graph, previous_report = best_choice[2], best_choice[3]
    parent_index = next(index for index, item in enumerate(reports) if item is previous_report)
    feedback_selection["parent_candidate_index"] = parent_index
    feedback_selection["parent_total_input_file_bytes"] = previous_report["actual_total_input_file_bytes"]

    if not feedback_rounds:
        feedback_selection["decision"] = "feedback_rounds_zero"
    elif previous_report["requested_nodes"] >= 1. or previous_report["requested_columns"] >= 1.:
        feedback_selection["decision"] = "initial_choice_has_no_joint_reduction"
    else:
        feedback_selection["attempted"] = True
        node_fraction = previous_report["requested_nodes"]
        feature_fraction = previous_report["requested_columns"]
        strength = previous_report["contrast_strength"]
        feedback_graph = hierarchy.variants(
            node_fraction, feature_fraction, (strength,), feedback_rounds=feedback_rounds)[strength]
        for graph, report in _evaluate_cut(
                {strength: feedback_graph}, probe, node_fraction, feature_fraction,
                "feedback_refinement", total_bytes, total_file_bytes, tolerance,
                merge_objective, column_objective, multiview_width):
            refinement_index = len(reports)
            report["readout_dim"] = readout_dim
            report["anchor_fit_objective"] = anchor_fit_objective
            report["feedback_rounds_requested"] = feedback_rounds
            report["feedback_parent_index"] = parent_index
            report["feedback_candidate_selected"] = False
            report["hard_storage_lower_bound_pass"] = report["file_bytes"] < total_file_bytes
            report["feasible"] = False
            if report["hard_storage_lower_bound_pass"]:
                candidate = assess_candidate(graph, report)
                if report["feasible"] and candidate[:2] < best_choice[:2]:
                    best_choice = candidate
                    feedback_selection["accepted"] = True
                    feedback_selection["decision"] = "accepted_improved_exact_objective"
                    report["feedback_candidate_selected"] = True
                elif report["feasible"]:
                    feedback_selection["decision"] = "feasible_without_objective_improvement"
                elif not report["storage_pass"]:
                    feedback_selection["decision"] = "rejected_exact_storage_gate"
                else:
                    feedback_selection["decision"] = "rejected_decoded_fidelity_gate"
            else:
                feedback_selection["decision"] = "rejected_serialized_size_lower_bound"
            reports[parent_index]["feedback_refinement_candidate_index"] = refinement_index
            reports[parent_index]["feedback_refinement_decision"] = feedback_selection["decision"]
            reports[parent_index]["feedback_refinement_selected"] = report["feedback_candidate_selected"]
            reports.append(report)
            feedback_selection["refinement_candidate_index"] = refinement_index
            feedback_selection["candidate_feasible"] = bool(report["feasible"])

    if best_choice is not None:
        _, _, best, selected_report, fitted = best_choice
        chosen = next(index for index, report in enumerate(reports) if report is selected_report)
        feedback_selection["selected_candidate_index"] = chosen
        feedback_selection["selected_from_refinement"] = (
            selected_report.get("refinement_stage") == "feedback_refinement")
        audit = _FidelityProbe(operator, features, seed, stream_id=7302)
        audit_projection = audit.project(best)
        hard_audit = audit.errors(best, audit_projection)
        selected_report["audit_probe_hard_readout_rrmse"] = hard_audit
        selected_report["audit_probe_two_anchor_readout_rrmse"] = audit.errors(
            best, audit_projection, fitted)
        return BudgetChoice(best, reports, chosen, fitted, feedback_selection)
    return BudgetChoice(identity, reports, 0, feedback_selection=feedback_selection)
