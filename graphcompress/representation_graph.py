"""Label-free, fixed-budget connected representatives and real feature columns."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.utils.sparsefuncs import mean_variance_axis
from threadpoolctl import threadpool_limits

from .diffusion_readout import _project_features, normalized_symmetric_operator
from .feedback_structure import align_centers, merge_batch
from .structure import Partition, build_coarse


@dataclass
class RepresentativeGraph:
    adjacency: sparse.csr_matrix
    features: np.ndarray | sparse.csr_matrix
    partition: Partition
    columns: np.ndarray
    feedback_rounds: int = 0
    feedback_converged: bool | None = None
    feedback_final_partition_rebuilt: bool = False


def _spatial_probe(features, columns, op, seed, width=16):
    """Project standardized columns without centering a sparse matrix in memory."""
    rng = np.random.default_rng(seed)
    # A column has the same random direction before and after feature reduction.
    directions = rng.standard_normal((features.shape[1], width)).astype(np.float32)
    probe = np.zeros((features.shape[0], width), dtype=np.float32)
    for start in range(0, len(columns), 64):
        group = columns[start:start + 64]
        block = features[:, group]
        if sparse.issparse(block):
            mean, variance = mean_variance_axis(block, axis=0)
            weights = directions[group] / np.maximum(np.sqrt(variance), 1e-7)[:, None]
            weights[variance == 0] = 0
            probe += block @ weights - mean @ weights
        else:
            block = (block - block.mean(0)) / np.maximum(block.std(0), 1e-7)
            probe += block @ directions[group]
    return np.column_stack([probe, op @ probe])


def _multiview_probe(base_features, operator, seed, width=16):
    """Build a shared sketch of deployed X, S²X and S⁴X feature signals."""
    if width < 1:
        raise ValueError("multiview probe width must be positive")
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((base_features.shape[1], width)).astype(np.float32)
    directions /= np.sqrt(np.float32(width))
    projected = np.asarray(base_features @ directions, dtype=np.float32)
    two_hop = operator @ (operator @ projected)
    four_hop = operator @ (operator @ two_hop)
    views = (projected, two_hop, four_hop)
    weights = (0.1, 0.4, 0.5)
    normalized = []
    for view, weight in zip(views, weights):
        norm = np.sqrt(np.einsum("ij,ij->", view, view, dtype=np.float64))
        if norm > 0:
            view = view / np.float32(norm)
        else:
            view = np.zeros_like(view)
        normalized.append(np.sqrt(np.float32(weight)) * view)
    return np.column_stack(normalized)


def _readout_column_scores(features, operator, partitions, column_weights):
    """Score columns by normalized multiview readout error reduction.

    The full-graph S², S⁴ and mixed signals are computed in bounded column
    blocks. For each fixed partition, lifting the corresponding full-graph
    signal at its real centers gives a label-free anchor reconstruction proxy.
    Retention utility is the equal-view reduction in squared error relative to
    omitting that column. The score depends on the fixed partition and source
    graph, not on the merge-objective name, so identical partitions receive the
    same scores across structural modes. When deployment uses truncated SVD,
    per-column scores are weighted by full-input SVD leverage. The exact
    deployed quotient and decoded full-attribute fidelity remain the final gate.
    """
    n, feature_count = features.shape
    names = ("raw_sgc2", "raw_sgc4", "raw_sign")
    partition_items = list(partitions.items())
    gains = {count: np.zeros((len(names), feature_count), dtype=np.float64)
             for count, _ in partition_items}
    energies = np.zeros((len(names), feature_count), dtype=np.float64)
    block_width = max(1, min(64, 1_048_576 // n))

    for first in range(0, feature_count, block_width):
        last = min(first + block_width, feature_count)
        block = features[:, first:last]
        if sparse.issparse(block):
            block = block.toarray()
        block = np.asarray(block, dtype=np.float32)
        two_hop = operator @ (operator @ block)
        four_hop = operator @ (operator @ two_hop)
        views = (two_hop, four_hop, .1 * block + .4 * two_hop + .5 * four_hop)
        weights = np.asarray(column_weights[first:last], dtype=np.float64)

        for view_index, view in enumerate(views):
            column_energy = np.einsum("ij,ij->j", view, view, dtype=np.float64)
            energies[view_index, first:last] = column_energy * weights
            for count, partition in partition_items:
                anchor = view[partition.centers]
                estimate = anchor[partition.owner]
                residual = view - estimate
                residual_energy = np.einsum("ij,ij->j", residual, residual, dtype=np.float64)
                gains[count][view_index, first:last] = (column_energy - residual_energy) * weights

    scores = {}
    for count, _ in partition_items:
        normalized = np.divide(gains[count], energies.sum(axis=1, keepdims=True),
                               out=np.zeros_like(gains[count]),
                               where=energies.sum(axis=1, keepdims=True) > 0)
        scores[count] = normalized.mean(axis=0)
    return scores


def _select_readout_columns(scores, fraction):
    feature_count = len(scores)
    count = min(feature_count, max(1, int(np.ceil(fraction * feature_count))))
    selected = np.argsort(-scores, kind="stable")[:count]
    return np.sort(selected)


def _choose_columns(features, partition, mass, fraction):
    # For a fixed partition, keeping the largest reductions in weighted error
    # is optimal for this additive reconstruction objective and column budget.
    p = features.shape[1]
    count = min(p, max(1, int(np.ceil(fraction * p))))
    if count == p:
        return np.arange(p)
    improvement = np.empty(p, dtype=np.float64)
    centers_per_node = partition.centers[partition.owner]
    for start in range(0, p, 64):
        stop = min(start + 64, p)
        x = features[:, start:stop]
        if sparse.issparse(x):
            x = x.toarray()
        means = np.average(x, axis=0, weights=mass)
        centered = x - means
        variability = np.einsum("i,ij,ij->j", mass, centered, centered)
        deviation = x - x[centers_per_node]
        error = np.einsum("i,ij,ij->j", mass, deviation, deviation)
        improvement[start:stop] = variability - error
    return np.sort(np.argsort(-improvement, kind="stable")[:count])


class RepresentativeHierarchy:
    """Fit connected representatives under a selectable label-free signal objective.

    ``spatial`` preserves the existing standardized zero/one-hop merge signal.
    ``multiview`` uses the deployed normalized-operator X, S²X and S⁴X signals
    for merges, center alignment and edge contrast. The independent
    ``multiview_readout`` column objective ranks attributes by their normalized
    full-graph readout error reduction under a fixed center assignment.
    """

    def __init__(self, adjacency, features, node_fractions, seed, *,
                 merge_objective="spatial", column_objective="raw_sse",
                 multiview_width=16, multiview_readout_dim=128, feedback_rounds=0):
        if merge_objective not in {"spatial", "multiview"}:
            raise ValueError("merge_objective must be 'spatial' or 'multiview'")
        if column_objective not in {"raw_sse", "multiview_readout"}:
            raise ValueError("column_objective must be 'raw_sse' or 'multiview_readout'")
        if (multiview_width < 1 or multiview_readout_dim < 1
                or not isinstance(feedback_rounds, (int, np.integer)) or feedback_rounds < 0):
            raise ValueError("multiview dimensions must be positive and feedback rounds nonnegative")
        self.seed = seed
        self.merge_objective = merge_objective
        self.column_objective = column_objective
        self.multiview_width = multiview_width
        self.multiview_readout_dim = multiview_readout_dim
        self.feedback_rounds = int(feedback_rounds)
        if sparse.issparse(features):
            self.features = sparse.csr_matrix(features, dtype=np.float32, copy=False)
            self.by_column = self.features.tocsc()
        else:
            self.features = self.by_column = np.asarray(features, dtype=np.float32)
        n, p = self.features.shape
        self.adjacency = sparse.csr_matrix(adjacency, dtype=np.float32)
        self.looped = (self.adjacency + sparse.eye(n, format="csr")).tocsr()
        self.mass = np.asarray(self.looped.sum(axis=1)).ravel()
        self.op = self.looped.multiply((1. / self.mass)[:, None]).tocsr().astype(np.float32)
        self.full_probe = _spatial_probe(self.by_column, np.arange(p), self.op, seed)
        needs_deployed_views = (merge_objective == "multiview"
                                or column_objective == "multiview_readout")
        deployed_operator = normalized_symmetric_operator(adjacency) if needs_deployed_views else None
        self.deployed_operator = deployed_operator
        readout_base = self.features
        column_weights = np.ones(p, dtype=np.float64)
        if p > 1024 and needs_deployed_views:
            readout_base, basis = _project_features(self.features, multiview_readout_dim, seed)
            if column_objective == "multiview_readout":
                column_weights = np.einsum("ij,ij->j", basis, basis, dtype=np.float64)
            del basis
        self.column_weights = column_weights
        if merge_objective == "multiview":
            self.merge_probe = _multiview_probe(
                readout_base, deployed_operator, seed, width=multiview_width)
            # The deployed readout distortion gives every node equal weight.
            self.merge_mass = np.ones(n, dtype=np.float32)
        else:
            self.merge_probe = self.full_probe
            self.merge_mass = self.mass
        del readout_base
        components = connected_components(adjacency, directed=False, return_labels=False)
        self.counts = {f: max(components, int(np.ceil(n * f))) for f in node_fractions}
        targets = set(self.counts.values())
        ids = np.arange(n)
        singleton = Partition(ids, ids)
        final = merge_batch(adjacency, singleton, self.merge_probe, self.merge_mass, min(targets))
        self.partitions = {n: singleton, len(final.centers): final}
        # A merge's absorbed list contains every member of its source ball.
        # Replaying that list reproduces the same connected partition and anchors
        # as stopping the original greedy search early at each intermediate cut.
        slots, centers = ids.copy(), ids.copy()
        count = n
        for index, event in enumerate(final.history):
            if event["operation"] != "merge":
                continue
            target = slots[event["target_center"]]
            slots[event["absorbed"]] = target
            centers[target] = event["new_center"]
            count -= 1
            if count in targets and count not in self.partitions:
                active, owner = np.unique(slots, return_inverse=True)
                self.partitions[count] = Partition(centers[active], owner.ravel(), final.history[:index + 1])
        if column_objective == "multiview_readout":
            required = {count: self.partitions[count] for count in set(self.counts.values())}
            self.column_scores = _readout_column_scores(
                self.features, deployed_operator, required, column_weights)
        else:
            self.column_scores = {}

    def _columns_for_partition(self, partition, node_count, feature_fraction):
        if self.column_objective == "multiview_readout":
            if partition is self.partitions.get(node_count):
                scores = self.column_scores[node_count]
            else:
                scores = _readout_column_scores(
                    self.features, self.deployed_operator, {node_count: partition}, self.column_weights)
                scores = scores[node_count]
            return _select_readout_columns(scores, feature_fraction)
        return _choose_columns(self.by_column, partition, self.mass, feature_fraction)

    def _partition_for_columns(self, node_count, columns):
        if self.merge_objective == "multiview":
            selected = (self.features[:, columns] if sparse.issparse(self.features)
                        else self.features[:, columns])
            readout_features, _ = _project_features(
                selected, self.multiview_readout_dim, self.seed)
            probe = _multiview_probe(
                readout_features, self.deployed_operator, self.seed, width=self.multiview_width)
            mass = np.ones(self.features.shape[0], dtype=np.float32)
        else:
            probe = _spatial_probe(self.by_column, columns, self.op, self.seed)
            mass = self.mass
        ids = np.arange(self.features.shape[0])
        partition = merge_batch(self.adjacency, Partition(ids, ids), probe, mass, node_count)
        return partition, probe, mass

    def _feedback_partition(self, node_count, feature_fraction, partition, columns, max_rounds):
        converged = False
        completed_rounds = 0
        for _ in range(max_rounds):
            partition, probe, mass = self._partition_for_columns(node_count, columns)
            updated_columns = self._columns_for_partition(partition, node_count, feature_fraction)
            completed_rounds += 1
            if np.array_equal(columns, updated_columns):
                columns = updated_columns
                converged = True
                break
            columns = updated_columns

        final_partition_rebuilt = False
        if completed_rounds and not converged:
            # The last column update happened after the last partition was built.
            # Materialize the returned partition and its probe from those columns.
            partition, probe, mass = self._partition_for_columns(node_count, columns)
            final_partition_rebuilt = True
        elif completed_rounds == 0:
            probe = self.merge_probe if self.merge_objective == "multiview" else self.full_probe
            mass = self.merge_mass if self.merge_objective == "multiview" else self.mass
        return (partition, columns, probe, mass, completed_rounds, converged,
                final_partition_rebuilt)

    def variants(self, node_fraction, feature_fraction, strengths, *, feedback_rounds=None):
        node_count = self.counts[node_fraction]
        if feedback_rounds is None:
            feedback_rounds = self.feedback_rounds
        if not isinstance(feedback_rounds, (int, np.integer)) or feedback_rounds < 0:
            raise ValueError("feedback rounds must be a nonnegative integer")
        part = self.partitions[node_count]
        columns = self._columns_for_partition(part, node_count, feature_fraction)
        feedback_converged = None
        feedback_final_partition_rebuilt = False
        completed_rounds = 0
        if feedback_rounds and feature_fraction < 1.:
            (part, columns, structural_probe, center_mass, completed_rounds, feedback_converged,
             feedback_final_partition_rebuilt) = self._feedback_partition(
                 node_count, feature_fraction, part, columns, feedback_rounds)
        else:
            structural_probe = self.merge_probe if self.merge_objective == "multiview" else None
            center_mass = self.merge_mass if self.merge_objective == "multiview" else self.mass
        reduced_probe = (self.full_probe if len(columns) == self.features.shape[1]
                         else _spatial_probe(self.by_column, columns, self.op, self.seed))
        if structural_probe is None:
            structural_probe = reduced_probe
        part = align_centers(part, structural_probe, center_mass)
        features = self.features
        selected = (features[part.centers][:, columns].tocsr() if sparse.issparse(features)
                    else features[np.ix_(part.centers, columns)])
        return _edge_variants(self.looped, part, structural_probe, selected, columns, strengths,
                              feedback_rounds=completed_rounds,
                              feedback_converged=feedback_converged,
                              feedback_final_partition_rebuilt=feedback_final_partition_rebuilt)


def _edge_variants(looped, part, reduced_probe, selected, columns, strengths, *,
                   feedback_rounds=0, feedback_converged=None,
                   feedback_final_partition_rebuilt=False):
    graphs = {}
    for strength in strengths:
        if strength:
            # A relocated center changes which original nodes are now absorbed.
            # Supply build_coarse the final noncenters, including former centers.
            # Preserve the fitted partition's actual history in the result.
            absorbed = np.setdiff1d(np.arange(len(part.owner)), part.centers, assume_unique=True)
            weight_partition = Partition(part.centers, part.owner, ({"absorbed": absorbed},))
            # _retained_weights uses one small matrix/vector product per ball.
            with threadpool_limits(limits=1, user_api="blas"):
                flow, _ = build_coarse(looped, weight_partition, reduced_probe, contrast=strength)
        else:
            flow, _ = build_coarse(looped, part, reduced_probe)
        # The encoder adds unit self loops. Normalize positive flow diagonals
        # to one before passing along the off-diagonal weights.
        d = sparse.diags(flow.diagonal() ** -.5)
        upper = sparse.triu(d @ flow @ d, k=1, format="csr")
        graph = (upper + upper.T).tocsr().astype(np.float32)
        graphs[strength] = RepresentativeGraph(graph, selected, part, columns,
                                               feedback_rounds, feedback_converged,
                                               feedback_final_partition_rebuilt)
    return graphs


def representative_graphs(adjacency, features, *, node_fraction, feature_fraction, seed, strengths,
                          merge_objective="spatial", column_objective="raw_sse",
                          multiview_width=16, multiview_readout_dim=128, feedback_rounds=0):
    """Return edge-weight alternatives on a shared partition and column subset."""
    strengths = tuple(dict.fromkeys(strengths))
    if not strengths or any(not 0 <= value < 1 for value in strengths):
        raise ValueError("expected at least one contrast strength in [0, 1)")
    if not (0 < node_fraction <= 1 and 0 < feature_fraction <= 1):
        raise ValueError("representative and attribute budgets must be in (0, 1]")
    tree = RepresentativeHierarchy(adjacency, features, (node_fraction,), seed,
                                   merge_objective=merge_objective,
                                   column_objective=column_objective,
                                   multiview_width=multiview_width,
                                   multiview_readout_dim=multiview_readout_dim,
                                   feedback_rounds=feedback_rounds)
    return tree.variants(node_fraction, feature_fraction, strengths)


def representative_graph(adjacency, features, *, node_fraction, feature_fraction, seed,
                         merge_objective="spatial", column_objective="raw_sse",
                         multiview_width=16,
                         multiview_readout_dim=128, feedback_rounds=0):
    return representative_graphs(adjacency, features, node_fraction=node_fraction,
                                 feature_fraction=feature_fraction, seed=seed, strengths=(0.,),
                                 merge_objective=merge_objective,
                                 column_objective=column_objective,
                                 multiview_width=multiview_width,
                                 multiview_readout_dim=multiview_readout_dim,
                                 feedback_rounds=feedback_rounds)[0.]
