"""Acceptance, state inheritance and held-out isolation in budget feedback search."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import torch
from scipy import sparse

from graphcompress import Config, compress, load_compressed
from graphcompress.data import Dataset, demo_dataset
from graphcompress.structure import Partition


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture(scope="module")
def data():
    return demo_dataset(17)


@pytest.fixture(scope="module")
def config():
    return Config(search_mode="feedback", max_evaluations=26, eps_graph=3., eps_teacher_rank=None,
                  eps_task=3., eps_map=1., epochs=3, gate_epochs=2, hidden=6, seed=17)


@pytest.fixture(scope="module")
def result(data, config):
    return compress(data, config)


def test_accepted_states_become_parents_and_strictly_reduce_deployed_bytes(config, result):
    report = result.report
    trace = report["feedback_trace"]
    current_id = trace[0]["parent_id"]
    current_bytes = report["full_graph"]["bytes"]
    records = {record["candidate_id"]: record for record in report["candidates"]}
    accepted = []
    for step in trace:
        assert step["parent_id"] == current_id
        for proposal in step["attempts"]:
            assert proposal["parent_id"] == current_id
        chosen = step["accepted_id"]
        if chosen is None:
            continue
        assert any(p["candidate_id"] == chosen and p["feasible"] for p in step["attempts"])
        record = records[chosen]
        assert record["bytes"] < current_bytes
        assert record["message_error"] <= config.eps_graph
        assert record["validation_bce"] - report["full_graph"]["validation_bce"] <= config.eps_task
        assert report["full_graph"]["validation_map"] - record["validation_map"] <= config.eps_map
        accepted.append(chosen)
        current_id, current_bytes = chosen, record["bytes"]
    assert len(accepted) >= 2
    assert report["best"]["candidate"]["candidate_id"] == current_id
    assert len(result.graph) == current_bytes


@pytest.mark.parametrize("mode", ["feedback", "open_loop", "grid"])
def test_unique_candidate_budget_is_respected(mode, data, config):
    maximum = 3
    report = compress(data, replace(config, search_mode=mode, max_evaluations=maximum)).report
    records = report["candidates"]
    assert 0 < len(records) <= maximum
    assert len({r["candidate_id"] for r in records}) == len(records)


def test_unreachable_minimum_byte_saving_returns_identity_even_with_quality_feasible_proposals(data, config):
    result = compress(data, replace(config, min_byte_saving=.999, max_evaluations=10))
    full, best = result.report["full_graph"], result.report["best"]
    # The requested package would have to be smaller than its required NPZ headers.
    assert any(r["message_error"] <= config.eps_graph and r["validation_bce"] is not None
               and r["validation_bce"] <= full["validation_bce"] + config.eps_task
               and r["bytes"] < full["bytes"] for r in result.report["candidates"])
    assert best["outcome"] == "full_graph_fallback"
    assert len(result.graph) == full["bytes"]
    _, _, arrays = load_compressed(BytesIO(result.graph))
    np.testing.assert_array_equal(arrays["owner"], np.arange(len(data.features)))
    np.testing.assert_array_equal(arrays["columns"], np.arange(data.features.shape[1]))


def test_feedback_search_does_not_read_test_labels_to_generate_or_select_proposals(data, config):
    config = replace(config, eps_teacher_rank=.2, max_evaluations=12)
    result = compress(data, config)
    changed = data.labels.copy()
    changed[data.test_mask] = 1 - changed[data.test_mask]
    rerun = compress(replace(data, labels=changed), config)
    assert rerun.graph == result.graph
    assert rerun.report["feedback_trace"] == result.report["feedback_trace"]
    assert rerun.report["candidates"] == result.report["candidates"]


def test_requested_map_constraint_requires_observed_validation_positives(data, config):
    labels = data.labels.copy()
    labels[data.val_mask] = 0.
    with pytest.raises(ValueError, match=r"(?i)(positive|mAP|average precision)"):
        compress(replace(data, labels=labels), config)


def test_propagation_repair_splits_the_failed_graphs_worst_hop_ball(monkeypatch, config):
    from graphcompress import feedback
    chain = sparse.diags([np.ones(7)] * 2, offsets=[-1, 1], format="csr")
    x = np.array([10., 13., 10., 10., 100., 100., 10., 10.])[:, None]
    group = Partition(np.array([0, 2, 4, 6]), np.repeat(np.arange(4), 2))
    labels = (np.arange(8) % 2)[:, None]
    example = Dataset(chain, x, labels, np.arange(8) < 3, (np.arange(8) >= 3) & (np.arange(8) < 6),
                      np.arange(8) >= 6)
    monkeypatch.setattr(feedback, "merge_batch", lambda *args, **kwargs: group)
    split, calls = feedback.split_ball, []

    def capture_split(lengths, partition, ball_id, **kwargs):
        calls.append((partition, ball_id))
        return split(lengths, partition, ball_id, **kwargs)

    monkeypatch.setattr(feedback, "split_ball", capture_split)
    report = compress(example, replace(config, hops=1, eps_graph=.20, contrast=0.,
                                       max_evaluations=4)).report
    repair = next(a for t in report["feedback_trace"] for a in t["attempts"]
                  if a["action"] == "repair_propagation")
    failed = next(r for r in report["candidates"] if r["candidate_id"] == repair["repair_of"])
    assert failed["status"] == "exceeds_propagation_tolerance"
    assert failed["hop_errors"] == pytest.approx([.02776584, .25906520])
    # At hop zero only ball 0 is heterogeneous; at hop one ball 1 contributes
    # the most because only one of its two members borders the high-valued ball.
    assert calls and calls[0][0] is group and calls[0][1] == 1
    repaired = next(r for r in report["candidates"] if r["candidate_id"] == repair["candidate_id"])
    assert repaired["balls"] == failed["balls"] + 1 and repaired["feasible"]
    assert repaired["message_error"] == pytest.approx(.1762152862)


def test_task_repair_retrains_on_restored_physical_columns(monkeypatch, data, config):
    from graphcompress import pipeline
    widths = []

    def classifier(operator, features, targets, counts, **kwargs):
        widths.append(features.shape[1])
        # A high constant logit has a large validation penalty when columns
        # are cut by half. Restoring some columns should trigger a fresh fit.
        return np.full_like(targets, 40. if features.shape[1] <= 5 else 0.)

    monkeypatch.setattr(pipeline, "train_classifier", classifier)
    report = compress(data, replace(config, eps_task=.001, contrast=0., max_evaluations=9)).report
    trained = [r for r in report["candidates"] if r["validation_bce"] is not None]
    assert widths == [data.features.shape[1]] + [len(r["columns"]) for r in trained]
    repair = next(a for t in report["feedback_trace"] for a in t["attempts"] if a["action"] == "restore_columns")
    failed = next(r for r in trained if r["candidate_id"] == repair["repair_of"])
    repaired = next(r for r in trained if r["candidate_id"] == repair["candidate_id"])
    assert failed["status"] == "exceeds_task_tolerance"
    assert set(failed["columns"]) < set(repaired["columns"]) < set(range(data.features.shape[1]))
    assert repaired["validation_bce"] < failed["validation_bce"] and repaired["feasible"]


def test_equal_bytes_child_cannot_replace_the_accepted_parent_during_publication(monkeypatch, config):
    from graphcompress import pipeline
    n = 6
    graph = sparse.diags([np.ones(n - 1)] * 2, offsets=[-1, 1], format="csr")
    x = (np.arange(n) + .5)[:, None]
    problem = Dataset(graph, x, np.zeros((n, 1)), np.arange(n) < 2,
                      (np.arange(n) >= 2) & (np.arange(n) < 4), np.arange(n) >= 4)
    owner = np.repeat(np.arange(3), 2)
    accepted = Partition(np.array([0, 2, 4]), owner)
    equal_size = Partition(np.array([1, 3, 5]), owner)

    def fit(operator, features, targets, counts, **kwargs):
        return np.full_like(targets, 1. if len(features) == 3 and features[0, 0] == .5 else 0.)

    def two_trials(initial, adjacency, check, components, cfg, geometry, order, score, used, *, cpu_pool=None):
        columns = initial.columns
        _, embedding = geometry(columns)
        first = score(accepted, columns, embedding, 1., 0.,
                      {"parent_id": 0, "parent_bytes": initial.record["bytes"], "action": "merge"})
        second = score(equal_size, columns, embedding, 1., 0.,
                       {"parent_id": first.record["candidate_id"], "parent_bytes": first.record["bytes"],
                        "action": "repair_propagation"})
        assert first.record["feasible"] and second.record["feasible"]
        assert first.record["bytes"] == second.record["bytes"] < initial.record["bytes"]
        assert second.record["validation_bce"] < first.record["validation_bce"]
        trace = [{"parent_id": 0, "accepted_id": first.record["candidate_id"], "attempts": [first.record]},
                 {"parent_id": first.record["candidate_id"], "accepted_id": None, "attempts": [second.record]}]
        return trace, "no_feasible_improvement"

    monkeypatch.setattr(pipeline, "train_classifier", fit)
    monkeypatch.setattr(pipeline, "run_feedback", two_trials)
    run = compress(problem, replace(config, eps_map=None))
    assert run.report["best"]["candidate"]["candidate_id"] == run.report["feedback_trace"][0]["accepted_id"]
    _, _, arrays = load_compressed(BytesIO(run.graph))
    np.testing.assert_array_equal(arrays["centers"], accepted.centers)
