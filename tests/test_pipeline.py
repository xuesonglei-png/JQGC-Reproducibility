"""End-to-end checks for candidate selection, holdouts and the deployment artifact."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch

from graphcompress.data import Dataset, graph_archive, load_compressed, load_dataset
from graphcompress.structure import Partition
from graphcompress.learning import aggregate_labels, observed_bce, train_classifier
from graphcompress.pipeline import Config, PropagationCheck, _partition_options, _standardize_features, compress


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def problem():
    n = 14
    upper = sparse.diags([np.ones(n - 1), np.full(n - 2, .35)], offsets=[1, 2],
                         shape=(n, n), format="csr")
    x = np.column_stack([np.arange(n, dtype=float), np.cos(np.arange(n)), np.arange(n) % 4])
    labels = np.column_stack((np.arange(n) % 3 == 0, np.arange(n) >= 7)).astype(float)
    train = np.zeros_like(labels, dtype=bool)
    train[[0, 2, 5, 8, 11]] = True
    train[5, 1] = False
    val = np.zeros_like(train)
    val[[3, 6, 9]] = True
    test = np.zeros_like(train)
    test[[1, 4, 7, 10, 12]] = True
    labels[~(train | val | test)] = np.nan
    return Dataset(upper + upper.T, x, labels, train, val, test)


@pytest.fixture(scope="module")
def config():
    return Config(search_mode="grid", eps_teacher_rank=None, seed=3, epochs=2, gate_epochs=2, hidden=5, node_ratios=(.35,),
                  feature_ratios=(.5,), feature_rounds=1, medoid_iterations=2, hops=2,
                  eps_graph=10., eps_task=10.)


@pytest.fixture(scope="module")
def result(problem, config):
    return compress(problem, config)


def test_least_feasible_bytes_and_hard_graph_roundtrip(problem, config, result, tmp_path):
    report = result.report
    best = report["best"]
    assert best["outcome"] == "compressed" and best["features"] < problem.features.shape[1]
    feasible = [item for item in report["candidates"]
                if item["message_error"] <= config.eps_graph and item["validation_bce"] is not None
                and item["validation_bce"] - report["full_graph"]["validation_bce"] <= config.eps_task]
    assert best["bytes"] == min([report["full_graph"]["bytes"]] + [item["bytes"] for item in feasible])
    assert best["candidate"] in feasible
    path = tmp_path / "compressed.npz"
    path.write_bytes(result.graph)
    assert path.stat().st_size == best["bytes"]
    a, op, arrays = load_compressed(path)
    owner, centers, columns = arrays["owner"], arrays["centers"], arrays["columns"]
    np.testing.assert_array_equal(owner[centers], np.arange(best["balls"]))
    np.testing.assert_array_equal(arrays["features"], problem.features[np.ix_(centers, columns)])
    expected, counts = aggregate_labels(owner, len(centers), problem.labels, problem.train_mask)
    np.testing.assert_allclose(arrays["targets"], expected, equal_nan=True)
    np.testing.assert_array_equal(arrays["counts"], counts)
    assert (a != a.T).nnz == 0 and (a.diagonal() > 0).all()
    np.testing.assert_allclose(op.sum(axis=1), 1.)
    logits = train_classifier(op, arrays["features"], arrays["targets"], arrays["counts"],
                              seed=config.seed, epochs=config.epochs, hidden=config.hidden,
                              learning_rate=config.learning_rate)
    assert observed_bce(logits[owner], problem.labels, problem.val_mask) == pytest.approx(best["validation_bce"])
    assert observed_bce(logits[owner], problem.labels, problem.test_mask) == pytest.approx(best["test"]["bce"])


def test_test_labels_and_unobserved_entries_do_not_select_the_graph(problem, config, result):
    # Preserve the held-out label distribution while reassigning labels across test nodes.
    changed = problem.labels.copy()
    for j in range(changed.shape[1]):
        mask = problem.test_mask[:, j]
        changed[mask, j] = np.roll(changed[mask, j], 1)
    assert not np.array_equal(changed[problem.test_mask], problem.labels[problem.test_mask])
    changed[~(problem.train_mask | problem.val_mask | problem.test_mask)] = 1.
    rerun = compress(replace(problem, labels=changed), config)
    assert rerun.graph == result.graph
    assert rerun.report["candidates"] == result.report["candidates"]
    assert rerun.report["best"]["candidate"] == result.report["best"]["candidate"]


def test_zero_error_tolerance_returns_full_graph(problem, config):
    strict = replace(config, eps_graph=0., eps_task=0.)
    outcome = compress(problem, strict)
    r = outcome.report
    assert r["candidates"] and all(c["message_error"] > 0 for c in r["candidates"])
    assert all(c["status"] == "exceeds_propagation_tolerance" for c in r["candidates"])
    best = r["best"]
    assert best["outcome"] == "full_graph_fallback" and best["bytes"] == r["full_graph"]["bytes"]
    assert best["message_error"] == pytest.approx(0., abs=1e-14)
    assert best["operator_error"] == pytest.approx(0., abs=1e-14)
    _, _, arrays = load_compressed(BytesIO(outcome.graph))
    np.testing.assert_array_equal(arrays["owner"], np.arange(len(problem.features)))
    np.testing.assert_array_equal(arrays["columns"], np.arange(problem.features.shape[1]))


def test_constant_features_trigger_a_fixed_informative_probe(problem, config):
    fixed = replace(problem, features=np.full((len(problem.features), 2), 3.))
    strict = replace(config, eps_graph=0.)
    run = compress(fixed, strict)
    assert run.report["probe"]["added_nonconstant_signal"]
    assert run.report["probe"]["mean_column_variance"] > 0
    assert all(candidate["hop_errors"][0] > 0 for candidate in run.report["candidates"])
    assert run.report["best"]["outcome"] == "full_graph_fallback"


def test_constant_columns_cannot_relax_zero_hop_acceptance(config):
    n = 8
    x = np.column_stack((np.arange(n), np.full((n, 16), .1)))
    z = _standardize_features(x)
    np.testing.assert_array_equal(z[:, 1:], 0.)
    singleton = Partition(np.array([0]), np.zeros(n, dtype=int))
    for features in (z, z[:, :1]):
        check = PropagationCheck(sparse.eye(n), np.ones(n), features, replace(config, hops=0))
        error, = check.measure(singleton, sparse.eye(1))
        assert error == pytest.approx(np.sqrt(10/3))
        assert error > .65


@pytest.mark.parametrize("magnitude", [1e-210, 1e200, 1e308])
def test_z_score_is_invariant_to_extreme_finite_units(magnitude):
    x = np.array([[-1.], [0.], [1.]])
    np.testing.assert_allclose(_standardize_features(x * magnitude), _standardize_features(x), atol=1e-14)


def test_large_row_masses_and_unrepresentable_partition(config):
    # The original nodes have finite degree, but putting the heavy edge inside
    # one ball would require a stored self-loop of more than 1e308 + 1e308.
    a = sparse.csr_matrix([[0., 1e308, 0.], [1e308, 0., 1.], [0., 1., 0.]])
    data = Dataset(a, np.array([[-1.], [1.], [0.]]), np.array([[0.], [1.], [0.]]),
                   [1, 0, 0], [0, 1, 0], [0, 0, 1])
    cf = replace(config, node_ratios=(.33, 1.), eps_graph=0., eps_task=0., hops=0)
    check = PropagationCheck(sparse.eye(2), np.full(2, 1e308), np.array([[-1.], [1.]]), cf)
    pt = Partition(np.array([0]), np.array([0, 0]))
    assert check.measure(pt, sparse.eye(1))[0] == pytest.approx(np.sqrt(2))
    result = compress(data, cf)
    assert result.report["unrepresentable_proposals"]
    assert result.report["best"]["outcome"] == "full_graph_fallback"
    assert result.report["best"]["message_error"] == 0
    bad = replace(data, adjacency=sparse.csr_matrix([[0., 1e308, 1e308], [1e308, 0., 0.], [1e308, 0., 0.]]))
    with pytest.raises(ValueError, match="original node"):
        compress(bad, cf)


def test_deduplicated_restart_reuses_the_same_feasible_gate_parent(monkeypatch, config):
    import graphcompress.pipeline as pipeline
    from graphcompress.data import demo_dataset
    fit, rank = pipeline.fit_partition, pipeline.rank_features
    parents = []

    def identical_centers(lengths, count, seed, **kwargs):
        return fit(lengths, count, 17, **kwargs)

    def capture_parent(operator, adjacency, features, *args, **kwargs):
        parents.append((adjacency.toarray(), features.copy()))
        return rank(operator, adjacency, features, *args, **kwargs)

    monkeypatch.setattr(pipeline, "fit_partition", identical_centers)
    monkeypatch.setattr(pipeline, "rank_features", capture_parent)
    cfg = replace(config, restarts=2, node_ratios=(.25,), medoid_iterations=8)
    run = compress(demo_dataset(), cfg)
    assert len(parents) == 2
    assert all(record["seed"] == cfg.seed for record in run.report["candidates"])
    for first, second in zip(*parents):
        np.testing.assert_array_equal(first, second)


def test_split_uses_degree_weighted_zero_hop_contribution():
    path = sparse.diags([np.ones(3)] * 2, offsets=[1, -1], format="csr")
    part = Partition(np.array([0, 2]), np.array([0, 0, 1, 1]))
    phi = np.array([[0.], [2.], [0.], [1.]])
    # Ball 0 has greater unweighted residual; ball 1 contributes more to E_msg.
    options = dict(_partition_options(path, part, np.zeros((2, 1)), np.ones((2, 1)),
                                      phi, np.array([1., 1., 1., 10.]), None))
    assert options["split"].history[-1]["source_center"] == 2


@pytest.mark.parametrize("binary", [True, False])
def test_lossless_feature_storage_preserves_rare_columns_and_padding(binary):
    x = np.zeros((7, 123))
    x[0, -1] = 1 if binary else -2.125
    partition = Partition(np.arange(7), np.arange(7))
    labels = np.ones((7, 1))
    blob = graph_archive(sparse.eye(7, format="csr"), x, labels, labels.astype(int),
                         partition, np.arange(x.shape[1]))
    with np.load(BytesIO(blob)) as data:
        assert ("feature_bits" if binary else "feature_data") in data.files
    _, _, arrays = load_compressed(BytesIO(blob))
    np.testing.assert_array_equal(arrays["features"], x)


@pytest.mark.parametrize("edge_list,components", [([], 6), ([(0, 1), (1, 2), (3, 4)], 3)])
def test_input_edge_list_isolates_and_component_floor(tmp_path, config, edge_list, components):
    n = 6
    path = tmp_path / "input.npz"
    x = np.column_stack((np.arange(n), np.ones(n))).astype(float)
    np.savez(path, edges=np.array(edge_list, dtype=int).reshape(-1, 2), features=x,
             labels=np.array([[1, 0], [1, 0], [1, 1], [0, 1], [1, 1], [0, 0]]),
             train_mask=np.array([1, 0, 0, 1, 0, 1]), val_mask=np.array([0, 1, 0, 0, 0, 0]),
             test_mask=np.array([0, 0, 1, 0, 1, 0]))
    data = load_dataset(path)
    run = compress(data, replace(config, node_ratios=(.1,)))
    assert run.report["full_graph"]["components"] == components
    a, p, arrays = load_compressed(BytesIO(run.graph))
    owner = arrays["owner"]
    assert np.unique(owner).size >= components
    assert connected_components(a, directed=False)[0] == components
    for ball in range(a.shape[0]):
        members = np.flatnonzero(owner == ball)
        assert connected_components(data.adjacency[members][:, members], directed=False)[0] == 1
    np.testing.assert_allclose(p.sum(axis=1), 1.)
    if not edge_list:
        np.testing.assert_array_equal(p.toarray(), np.eye(n))
        assert all(c["edge_ratio"] is None for c in run.report["candidates"])
