import hashlib
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest
from scipy import sparse

from graphcompress import ppi_data


def _toy_release(path):
    nodes, edges = [], []
    for group in range(24):
        flags = {"test": group >= 22, "val": 20 <= group < 22}
        members = [1000 + 3 * group + i for i in range(3)]
        nodes.extend([{"id": node, **flags} for node in members])
        edges.extend([{"source": members[0], "target": other} for other in members[1:]])
        edges.append({"source": members[0], "target": members[0]})
    nodes.append({"id": 2000, "test": True, "val": False})
    feature_rows = np.arange(len(nodes))[::-1]
    mapping = {str(row["id"]): int(index) for row, index in zip(nodes, feature_rows)}
    features = np.zeros((len(nodes), 50))
    for node in nodes:
        features[mapping[str(node["id"])], 0] = node["id"]
    buffer = BytesIO()
    np.save(buffer, features, allow_pickle=False)
    with ZipFile(path, "w") as archive:
        archive.writestr("ppi/ppi-G.json", json.dumps({"nodes": nodes, "links": edges, "directed": False}))
        archive.writestr("ppi/ppi-id_map.json", json.dumps(mapping))
        archive.writestr("ppi/ppi-feats.npy", buffer.getvalue())
        # Deliberately omit labels. A deployment loader must still expose A/X.


def test_release_split_edges_alignment_and_blind_inputs(tmp_path, monkeypatch):
    path = tmp_path / "release.zip"
    _toy_release(path)
    monkeypatch.setattr(ppi_data, "PPI_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    for split, expected in (("train", range(1, 21)), ("val", range(21, 23)), ("test", range(23, 25))):
        graphs = ppi_data.load_ppi(split, path)
        assert [g.graph_id for g in graphs] == list(expected)
        for g in graphs:
            assert g.adjacency.nnz == 4 and not g.adjacency.diagonal().any()
            assert (g.adjacency != g.adjacency.T).nnz == 0
            np.testing.assert_array_equal(g.features[:, 0], g.node_ids)
    assert 2000 in graphs[0].node_ids and 2000 not in graphs[1].node_ids
    with pytest.raises(KeyError, match="class_map"):
        _ = graphs[0].labels
    path.write_bytes(path.read_bytes() + b"extra byte")
    with pytest.raises(ValueError, match="SHA-256"):
        ppi_data.load_ppi("test", path)


def test_cross_split_edge_is_rejected_before_partition():
    adjacency = sparse.csr_matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    with pytest.raises(ValueError, match="crosses an official"):
        ppi_data._group_nodes(adjacency, np.array([0, 0, 2]), (1, 21, 23), (0, 0, 0))


def test_training_excludes_heldout_label_values(tmp_path, monkeypatch):
    path = tmp_path / "release.zip"
    _toy_release(path)
    raw = {str(i): [i % 2] + [0] * 120 for i in range(1000, 1072)}
    raw["2000"] = ["poisoned-test-label"] * 121
    with ZipFile(path, "a") as archive:
        archive.writestr("ppi/ppi-class_map.json", json.dumps(raw))
    monkeypatch.setattr(ppi_data, "PPI_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    g = ppi_data.load_ppi("train", path)[0]
    np.testing.assert_array_equal(g.labels[:, 0], g.node_ids % 2)
    heldout = ppi_data.load_ppi("test", path)[0]
    with pytest.raises(ValueError):
        _ = heldout.labels
