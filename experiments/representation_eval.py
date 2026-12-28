"""Downstream evaluation for a fixed node embedding. All row indices refer to the input graph."""

import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import homogeneity_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize
import torch
import torch.nn.functional as F

from graphcompress.learning import classification_metrics


def _matrix(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    x = value.tocsr() if sparse.issparse(value) else np.asarray(value)
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype.kind not in "biuf":
        raise ValueError("expected a nonempty real node-by-channel matrix")
    return x


def _rows(selection, n):
    selection = np.asarray(selection)
    if selection.dtype.kind == "b" and selection.shape == (n,):
        selection = np.flatnonzero(selection)
    if (selection.ndim != 1 or selection.dtype.kind not in "iu"
            or (selection < 0).any() or (selection >= n).any()
            or len(np.unique(selection)) != len(selection)):
        raise ValueError("expected distinct, in-range row indices or a whole-node mask")
    return selection.astype(np.int64, copy=False)


def _labels(values, n, classes=None):
    values = np.asarray(values)
    if values.ndim == 2:
        if (values.shape[0] != n or values.shape[1] == 0 or not np.isin(values, (0, 1)).all()
                or not (values.sum(axis=1) == 1).all()):
            raise ValueError("expected a single one-hot class per selected node")
        values = values.argmax(axis=1)
    if values.shape != (n,) or values.dtype.kind not in "iu" or (values < 0).any():
        raise ValueError("supply class ids aligned to the selected rows")
    if classes is not None and (values >= classes).any():
        raise ValueError("class id is outside the configured output space")
    return values.astype(np.int64, copy=False)


def _dense_rows(x, rows):
    part = x[rows]
    if sparse.issparse(part):
        part = part.toarray()
    return np.asarray(part, dtype=np.float32, order="C")


def fit_linear_probe(embeddings, train_rows, train_labels, *, num_classes, stop_rows=None,
                     stop_labels=None, epochs=300, patience=30, lr=.01, weight_decay=1e-4,
                     seed=0, device="cpu"):
    """Fit one affine head on frozen embeddings and return all-node logits plus fit metadata.

    train_labels and stop_labels contain only the labels for the supplied rows. The
    optional stopping set selects the earliest minimum cross-entropy checkpoint.
    Without a stopping set the final fixed-budget epoch is used.
    """
    x = _matrix(embeddings)
    if (num_classes < 2 or epochs < 1 or patience < 1 or not np.isfinite(lr) or lr <= 0
            or not np.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("invalid linear-probe configuration")
    train_rows = _rows(train_rows, x.shape[0])
    if not len(train_rows) or (stop_rows is None) != (stop_labels is None):
        raise ValueError("supply a nonempty training set and paired stopping rows/labels")
    y = torch.as_tensor(_labels(train_labels, len(train_rows), num_classes), device=device)
    train_x = torch.from_numpy(_dense_rows(x, train_rows)).to(device)
    if stop_rows is not None:
        stop_rows = _rows(stop_rows, x.shape[0])
        if not len(stop_rows) or np.intersect1d(train_rows, stop_rows).size:
            raise ValueError("stopping and training rows must be nonempty and disjoint")
        stop_y = torch.as_tensor(_labels(stop_labels, len(stop_rows), num_classes), device=device)
        stop_x = torch.from_numpy(_dense_rows(x, stop_rows)).to(device)

    # A local generator avoids perturbing the encoder seed or the next probe.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.empty((x.shape[1], num_classes), dtype=torch.float32)
    torch.nn.init.xavier_uniform_(initial, generator=generator)
    weight = torch.nn.Parameter(initial.to(device))
    bias = torch.nn.Parameter(torch.zeros(num_classes, device=device))
    optimizer = torch.optim.Adam([{"params": [weight], "weight_decay": weight_decay},
                                  {"params": [bias]}], lr=lr)
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(train_x @ weight + bias, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite probe training loss")
        loss.backward()
        optimizer.step()
        if stop_rows is not None:
            with torch.no_grad():
                current = float(F.cross_entropy(stop_x @ weight + bias, stop_y).item())
                if not np.isfinite(current):
                    raise FloatingPointError("nonfinite probe stopping loss")
                if current < best_loss:
                    best_loss, best_epoch = current, epoch
                    best_weight = weight.detach().clone()
                    best_bias = bias.detach().clone()
                elif epoch - best_epoch >= patience:
                    break
    if stop_rows is None:
        best_weight, best_bias, best_epoch = weight.detach(), bias.detach(), epochs
    logits = np.empty((x.shape[0], num_classes), dtype=np.float32)
    with torch.no_grad():
        for first in range(0, x.shape[0], 1024):
            rows = slice(first, first + 1024)
            block = torch.from_numpy(_dense_rows(x, rows)).to(device)
            logits[rows] = (block @ best_weight + best_bias).cpu().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError("nonfinite probe predictions")
    return logits, {
        "seed": int(seed), "epochs_executed": epoch, "selected_epoch": best_epoch,
        "selection": "stopping_cross_entropy" if stop_rows is not None else "fixed_epochs",
        "stopping_loss": best_loss if stop_rows is not None else None,
        "train_nodes": len(train_rows), "stopping_nodes": 0 if stop_rows is None else len(stop_rows),
        "learning_rate": lr, "weight_decay": weight_decay, "patience": patience,
        "epochs_budget": epochs,
    }


def score_nodes(logits, rows, labels):
    """Score a frozen head on a specified subset. One-vs-rest AP ranks softmax scores."""
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("expected multiclass node logits")
    indices = _rows(rows, len(logits))
    if not len(indices):
        raise ValueError("a scoring set must contain at least one node")
    y = _labels(labels, len(indices), logits.shape[1])
    one_hot = np.eye(logits.shape[1])[y]
    values = np.asarray(logits[indices], dtype=np.float64)
    log_prob = values - logsumexp(values, axis=1, keepdims=True)
    scores = classification_metrics(log_prob, one_hot, np.ones(len(y), dtype=bool), task="multiclass")
    scores["loss"] = -float(log_prob[np.arange(len(y)), y].mean())
    return scores


def cluster_nodes(embeddings, labels, *, seed=0, repeats=10):
    """K-means on L2-normalized rows, using the known class count and independent starts."""
    x = normalize(_matrix(embeddings), norm="l2", axis=1)
    y = _labels(labels, x.shape[0])
    classes = len(np.unique(y))
    if repeats < 1 or not isinstance(repeats, int):
        raise ValueError("the number of clustering repeats must be a positive integer")
    runs = []
    for i in range(repeats):
        run_seed = (int(seed) + i) % (2**32)
        labels_km = KMeans(n_clusters=classes, init="k-means++", n_init=1,
                           random_state=run_seed, algorithm="lloyd").fit_predict(x)
        runs.append({
            "seed": run_seed,
            "nmi": float(normalized_mutual_info_score(y, labels_km, average_method="arithmetic")),
            "homogeneity": float(homogeneity_score(y, labels_km)),
        })
    result = {"nodes": len(y), "clusters": classes, "repeats": repeats, "runs": runs,
              "n_init_per_repeat": 1}
    for key in ("nmi", "homogeneity"):
        values = [run[key] for run in runs]
        result[key] = float(np.mean(values))
        result[f"{key}_std"] = float(np.std(values, ddof=1)) if repeats > 1 else None
    return result


def retrieve_nodes(embeddings, labels, *, block_size=256, query_rows=None):
    """Exact cosine retrieval, averaging over uniform tie-breaking at the cutoff.

    When query_rows is supplied, rank every graph node as a candidate for only
    those distinct query nodes. The default retains the all-node evaluation.
    """
    x = normalize(_matrix(embeddings).astype(np.float32, copy=False), norm="l2", axis=1)
    y = _labels(labels, x.shape[0])
    if block_size < 1:
        raise ValueError("retrieval block_size must be positive")
    queries = np.arange(len(y)) if query_rows is None else _rows(query_rows, len(y))
    if not len(queries):
        raise ValueError("retrieval requires at least one query node")
    ks = (5, 10)
    counts = {k: 0. for k in ks if k < len(y)}
    tied_queries = dict.fromkeys(counts, 0)
    if counts:
        ranks = [len(y) - k for k in counts]
        for first in range(0, len(queries), block_size):
            query_block = queries[first:first + block_size]
            similarities = x[query_block] @ x.T
            if sparse.issparse(similarities):
                similarities = similarities.toarray()
            for offset, scores in enumerate(similarities):
                query = query_block[offset]
                scores[query] = -np.inf
                cutoffs = np.partition(scores, ranks)[ranks]
                for k, cutoff in zip(counts, cutoffs):
                    above = np.flatnonzero(scores > cutoff)
                    ties = np.flatnonzero(scores == cutoff)
                    remaining = k - len(above)
                    counts[k] += np.count_nonzero(y[above] == y[query]) + remaining * np.mean(y[ties] == y[query])
                    tied_queries[k] += int(len(ties) > remaining)
    return {
        "queries": len(queries), "candidate_nodes": len(y),
        "tie_break": "expected same-class hits over uniform cutoff ties",
        "block_size": int(block_size),
        **{f"sim_at_{k}": counts[k] / (k * len(queries)) if k in counts else None for k in ks},
        **{f"ambiguous_cutoff_fraction_at_{k}": tied_queries[k] / len(queries) if k in counts else None for k in ks},
    }


def _row_norms(x):
    if sparse.issparse(x):
        return np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64))


def pooling_diagnostics(adjacency, features, embeddings, labels, retained_layers, *, node_ids=None):
    """Characterize retained and newly discarded nodes within each incoming level.

    Levels contain input graph row indices. The negative-pair statistic is the
    same-class fraction of the retained x newly discarded Cartesian product.
    Labels are descriptive and enter only after the encoder and pool are frozen.
    """
    a = sparse.csr_matrix(adjacency, copy=True)
    x, z = _matrix(features), _matrix(embeddings)
    n = x.shape[0]
    if a.shape != (n, n) or z.shape[0] != n:
        raise ValueError("graph, features, and embeddings must share node order")
    y = _labels(labels, n)
    unique_labels, class_pos = np.unique(y, return_inverse=True)
    ids = np.arange(n) if node_ids is None else np.asarray(node_ids)
    if ids.shape != (n,) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != n:
        raise ValueError("expected one distinct source node id per input row")
    a.sum_duplicates()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)
    degrees = np.diff(a.indptr)
    edge_rows = np.repeat(np.arange(n), degrees)
    same_edges = y[edge_rows] == y[a.indices]
    same = np.bincount(edge_rows, weights=same_edges, minlength=n)
    homophily = np.divide(same, degrees, where=degrees > 0, out=np.zeros(n, dtype=np.float64))
    raw_norms = _row_norms(x)
    # Unit embedding rows let a class centroid's dot product measure alignment.
    unit = normalize(z.astype(np.float32, copy=False))
    alignment = np.zeros(n, dtype=np.float32)
    for k in range(len(unique_labels)):
        rows = np.flatnonzero(class_pos == k)
        centre = np.asarray(unit[rows].mean(axis=0)).ravel()
        length = np.linalg.norm(centre)
        if length > 0:
            alignment[rows] = np.asarray(unit[rows] @ (centre / length)).ravel()

    def group(rows, membership):
        counts = np.bincount(class_pos[rows], minlength=len(unique_labels))
        connected = rows[degrees[rows] > 0]
        return {
            "nodes": len(rows), "counts_by_class": counts.tolist(),
            "mean_original_degree": float(degrees[rows].mean()) if len(rows) else None,
            "mean_original_feature_l2": float(raw_norms[rows].mean()) if len(rows) else None,
            "mean_class_centroid_cosine": float(alignment[rows].mean()) if len(rows) else None,
            "mean_local_same_class_fraction": float(homophily[connected].mean()) if len(connected) else None,
            "nonisolated_nodes": len(connected),
            "source_id_examples": ids[rows[np.argsort(ids[rows])[:8]]].tolist(),
            "mean_neighbours_in_same_pool_group": float((a[rows] @ membership).mean()) if len(rows) else None,
        }

    previous = np.arange(n)
    levels = []
    for depth, retained in enumerate(retained_layers, start=1):
        kept = _rows(retained, n)
        if np.setdiff1d(kept, previous).size:
            raise ValueError(f"layer {depth} includes a node absent from its parent level")
        discarded = np.setdiff1d(previous, kept)
        memberships = np.zeros(n, dtype=np.int32)
        memberships[kept] = 1
        retained_summary = group(kept, memberships)
        memberships.fill(0)
        memberships[discarded] = 1
        discarded_summary = group(discarded, memberships)
        pairs = len(kept) * len(discarded)
        false_negatives = sum(k * d for k, d in zip(retained_summary["counts_by_class"],
                                                     discarded_summary["counts_by_class"]))
        levels.append({
            "level": depth, "incoming_nodes": len(previous),
            "retained_fraction_of_incoming": len(kept) / len(previous) if len(previous) else None,
            "retained_fraction_of_original": len(kept) / n,
            "retained": retained_summary, "discarded": discarded_summary,
            "retained_discarded_pairs": pairs, "same_class_pairs": false_negatives,
            "false_negative_rate": false_negatives / pairs if pairs else None,
        })
        previous = kept
    return {"nodes": n, "class_ids": unique_labels.tolist(), "levels": levels,
            "pair_population": "all retained x newly discarded nodes within each layer",
            "neighbourhood": "original input adjacency, excluding self loops",
            "class_centroid": "mean of unit embedding rows of every node in that class"}
