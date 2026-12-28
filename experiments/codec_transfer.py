"""Compare exact graph codecs on every published SNAP Facebook ego network."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen

import numpy as np
from scipy import sparse

from graphcompress.data import SNAP_SHA256, SNAP_URL
from graphcompress.exact_graph import encode_exact_graph, load_exact_graph
from graphcompress.frozen_model import FrozenModel


def read_graph(archive, ego):
    prefix = f"facebook/{ego}"
    rows = np.loadtxt(archive.extractfile(prefix + ".feat"), dtype=np.int64, ndmin=2)
    node_ids = rows[:, 0].copy()
    indices = {node: i for i, node in enumerate(node_ids)}
    if len(indices) != len(rows) or not np.isin(rows[:, 1:], [0, 1]).all():
        raise ValueError(f"invalid feature table for ego {ego}")
    features = rows[:, 1:].astype(np.uint8)
    links = np.loadtxt(archive.extractfile(prefix + ".edges"), dtype=np.int64, ndmin=2)
    pairs = {tuple(sorted((indices[u], indices[v]))) for u, v in links if u != v}
    edge = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    upper = sparse.csr_matrix((np.ones(len(edge), dtype=np.uint8), (edge[:, 0], edge[:, 1])),
                              shape=(len(rows), len(rows)))
    return node_ids, (upper + upper.T).tocsr(), features


def measure(ego, node_ids, adjacency, features):
    # Feature alphabets are graph-specific. Use a dimension-compatible dummy
    # head so both real serializers include exactly the same model entries.
    zeros = np.zeros(1, dtype=np.float32)
    model = FrozenModel(np.zeros((features.shape[1], 1), dtype=np.float32), zeros,
                        zeros.reshape(1, 1), zeros)
    payload = {codec: encode_exact_graph(adjacency, features, model, codec)
               for codec in ("csr", "delta", "auto")}
    verified = {}
    for codec, blob in payload.items():
        a, x, m = load_exact_graph(BytesIO(blob))
        verified[codec] = bool(a.shape == adjacency.shape and a.dtype == adjacency.dtype
                               and (a != adjacency).nnz == 0 and x.dtype == features.dtype
                               and np.array_equal(x, features) and m.to_bytes() == model.to_bytes())
        if not verified[codec]:
            raise ValueError(f"lossless round trip failed on ego {ego} for {codec}")
    selected = min(("csr", "delta"), key=lambda k: len(payload[k]))
    if payload["auto"] != payload[selected]:
        raise ValueError(f"auto failed to select the smaller bundle on ego {ego}")
    # Provide identical external-node mapping accounting for both codecs. The
    # graph itself indexes .feat rows; callers can recover SNAP friend IDs.
    sidecar = BytesIO()
    np.save(sidecar, node_ids, allow_pickle=False)
    id_bytes = len(sidecar.getvalue())
    sidecar.seek(0)
    if not np.array_equal(np.load(sidecar, allow_pickle=False), node_ids):
        raise ValueError("external node id round trip failed")
    sizes = {codec: len(blob) for codec, blob in payload.items()}
    return {"ego": ego, "nodes": len(node_ids), "undirected_edges": adjacency.nnz // 2,
            "feature_columns": features.shape[1], "npz_bytes": sizes,
            "node_ids_npy_bytes": id_bytes, "selected_codec": selected,
            "auto_saved_bytes": sizes["csr"] - sizes["auto"],
            "auto_saving_with_ids": 1. - (sizes["auto"] + id_bytes) / (sizes["csr"] + id_bytes),
            "exact_roundtrips": verified, "node_ids_exact": True}


def run(content):
    if sha256(content).hexdigest() != SNAP_SHA256:
        raise ValueError("SNAP archive checksum differs from the pinned release")
    unique_ids = set()
    graph_results = []
    with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
        egos = sorted(int(match.group(1)) for name in archive.getnames()
                      if (match := re.fullmatch(r"facebook/(\d+)\.feat", name)))
        if len(egos) != 10 or len(set(egos)) != 10:
            raise ValueError("expected all ten SNAP Facebook ego graphs")
        for ego in egos:
            ids, a, x = read_graph(archive, ego)
            unique_ids.update(ids)
            graph_results.append(measure(ego, ids, a, x))
    size = {k: sum(g["npz_bytes"][k] for g in graph_results) for k in ("csr", "delta", "auto")}
    id_bytes = sum(g["node_ids_npy_bytes"] for g in graph_results)
    with_ids = {k: value + id_bytes for k, value in size.items()}
    gains = [g["auto_saved_bytes"] for g in graph_results]
    return {"dataset": "Stanford SNAP Facebook ego networks",
            "archive_url": SNAP_URL, "archive_sha256": SNAP_SHA256,
            "scope": "Graph codec transfer only. No labels, learned model, task metrics or graph coarsening.",
            "graph_definition": "Rows and binary columns follow each .feat table. Undirected non-loop edges from .edges are deduplicated. Isolates retained. Ego centers and ego-center links are not appended.",
            "accounting": "Actual compressed NPZ bytes with identical feature and frozen zero-model entries per competing codec. Hidden and output width are one. Second comparison adds identical int64 .npy SNAP row-to-ID tables.",
            "comparison": "Both codecs store the same upper triangle, narrow row counts, lossless features and DEFLATE container. CSR stores narrow absolute column IDs, delta stores narrow successive gaps. Auto picks the smaller NPZ from these two.",
            "graphs": graph_results, "totals": {
                "graphs": len(graph_results), "distinct_friend_ids": len(unique_ids),
                "node_appearances": sum(g["nodes"] for g in graph_results),
                "edge_occurrences": sum(g["undirected_edges"] for g in graph_results),
                "exact_graph_roundtrips": 3 * len(graph_results), "exact_id_roundtrips": len(graph_results),
                "npz_bytes": size, "node_ids_npy_bytes": id_bytes, "bytes_with_ids": with_ids,
                "auto_saved_bytes": sum(gains), "weighted_npz_saving": 1. - size["auto"] / size["csr"],
                "weighted_saving_with_ids": 1. - with_ids["auto"] / with_ids["csr"],
                "mean_graph_saving_with_ids": sum(g["auto_saving_with_ids"] for g in graph_results) / len(graph_results),
                "smaller": sum(v > 0 for v in gains), "equal": sum(v == 0 for v in gains),
                "larger": sum(v < 0 for v in gains)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="offline facebook.tar.gz from SNAP")
    parser.add_argument("--output", type=Path, default=Path("runs/transfer-snap-codec.json"))
    args = parser.parse_args()
    if args.archive:
        content = args.archive.read_bytes()
    else:
        with urlopen(SNAP_URL, timeout=60) as response:
            content = response.read()
    report = run(content)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
