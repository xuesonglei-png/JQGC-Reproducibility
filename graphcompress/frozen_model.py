"""A shared inductive classifier. Inference and loading require only NumPy/SciPy."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse


def transition_matrix(adjacency, dtype=np.float32):
    """Add one unit self-loop per node and row-normalize a loop-free adjacency."""
    if np.iscomplexobj(adjacency) or np.dtype(dtype) not in (np.float32, np.float64):
        raise ValueError("propagation requires real weights and float32 or float64 output")
    matrix = sparse.csr_matrix(adjacency, dtype=np.float64)
    n = matrix.shape[0]
    if (matrix.shape != (n, n) or n == 0 or not np.isfinite(matrix.data).all()
            or (matrix.data < 0).any() or matrix.diagonal().any()):
        raise ValueError("adjacency must be a finite nonnegative loop-free square matrix")
    looped = matrix + sparse.eye(n, format="csr")
    mass = np.asarray(looped.sum(axis=1)).ravel()
    if not np.isfinite(mass).all():
        raise ValueError("nonfinite node mass")
    op = looped.multiply((1. / mass)[:, None]).tocsr().astype(dtype, copy=False)
    op.sort_indices()
    return op


@dataclass(frozen=True)
class FrozenModel:
    """Portable weights of logits = P ReLU((P X) W1 + b1) W2 + b2."""

    weight1: np.ndarray
    bias1: np.ndarray
    weight2: np.ndarray
    bias2: np.ndarray

    def __post_init__(self):
        dtype = np.asarray(self.weight1).dtype
        for name in ("weight1", "bias1", "weight2", "bias2"):
            value = np.array(getattr(self, name), copy=True, order="C")
            if (value.dtype not in (np.float32, np.float64) or value.size == 0
                    or value.dtype != dtype or not np.isfinite(value).all()):
                raise ValueError("weights and biases must be finite and share a float32/float64 dtype")
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        if (self.weight1.ndim != 2 or self.weight2.ndim != 2
                or self.bias1.shape != (self.weight1.shape[1],)
                or self.weight2.shape[0] != self.weight1.shape[1]
                or self.bias2.shape != (self.weight2.shape[1],)):
            raise ValueError("model parameter dimensions disagree")

    def logits(self, op, features):
        """Run the trained classifier on an already normalized sparse graph."""
        x = np.asarray(features)
        if (x.ndim != 2 or x.shape[1] != self.weight1.shape[0] or x.shape[0] == 0
                or np.iscomplexobj(x)):
            raise ValueError("features must be a real node-by-input-channel matrix")
        x = np.asarray(x, dtype=self.weight1.dtype, order="C")
        if not np.isfinite(x).all() or np.iscomplexobj(op):
            raise ValueError("invalid features or propagation operator")
        operator = sparse.csr_matrix(op, dtype=self.weight1.dtype)
        mass = np.asarray(operator.sum(axis=1)).ravel()
        if (operator.shape != (len(x), len(x)) or (operator.data < 0).any()
                or not np.allclose(mass, 1., rtol=1e-5, atol=1e-7)):
            raise ValueError("operator must be row stochastic and match node count")
        hidden = np.maximum((operator @ x) @ self.weight1 + self.bias1, 0.)
        result = (operator @ hidden) @ self.weight2 + self.bias2
        if not np.isfinite(result).all():
            raise FloatingPointError("inference exceeded the representable range")
        return result

    def to_bytes(self):
        """Canonical, pickle-free representation also used to bind a compilation policy."""
        payload = BytesIO()
        np.savez(payload, version=np.array(1, dtype=np.uint8), weight1=self.weight1,
                 bias1=self.bias1, weight2=self.weight2, bias2=self.bias2)
        return payload.getvalue()

    def save(self, path):
        """Publish a pickle-free model archive and return the SHA-256 of the file."""
        content = self.to_bytes()
        destination = Path(path)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            staged = Path(temp.name)
        try:
            staged.write_bytes(content)
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)
        return sha256(content).hexdigest()

    @classmethod
    def load(cls, path, expected_sha256=None):
        content = Path(path).read_bytes()
        if expected_sha256 is not None and sha256(content).hexdigest() != expected_sha256:
            raise ValueError("frozen model checksum mismatch")
        with np.load(BytesIO(content), allow_pickle=False) as data:
            names = ("weight1", "bias1", "weight2", "bias2")
            if (set(data.files) != {"version", *names} or data["version"].shape != ()
                    or data["version"].item() != 1):
                raise ValueError("invalid frozen model format")
            return cls(*(data[name] for name in names))


def fit_source_model(graphs, *, epochs=20, hidden=64, seed=17, learning_rate=.005):
    """Train on the supplied labeled source graphs with a fixed epoch budget."""
    import torch
    from torch.nn import functional as functional
    from .learning import _Classifier

    if (not isinstance(epochs, int) or epochs < 1 or not isinstance(hidden, int) or hidden < 1
            or not np.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("epochs, hidden width and learning rate must be positive")
    batches = []
    input_size = label_count = None
    for graph in graphs:
        x = np.asarray(graph.features)
        y = np.asarray(graph.labels)
        if (x.ndim != 2 or y.ndim != 2 or min(x.shape) < 1 or min(y.shape) < 1
                or len(x) != len(y) or np.iscomplexobj(x) or np.iscomplexobj(y)
                or not np.isin(y, [0, 1]).all()):
            raise ValueError("each source graph requires aligned features and observed binary labels")
        x = np.asarray(x, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("source features must be finite")
        if input_size is None:
            input_size, label_count = x.shape[1], y.shape[1]
        if (input_size, label_count) != (x.shape[1], y.shape[1]):
            raise ValueError("source graphs must share feature and label channels")
        matrix = transition_matrix(graph.adjacency)
        if matrix.shape[0] != len(x):
            raise ValueError("source adjacency and feature rows disagree")
        # Store P X and sparse P once; both are fixed across epochs.
        coo = matrix.tocoo()
        indices = torch.from_numpy(np.stack((coo.row, coo.col)).astype(np.int64))
        op = torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data), coo.shape,
                                     check_invariants=True).coalesce()
        batches.append((torch.from_numpy(matrix @ x), op, torch.from_numpy(y.astype(np.float32))))
    if not batches:
        raise ValueError("at least one training graph is required")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = _Classifier(input_size, hidden, label_count, generator).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(epochs):
        for idx in torch.randperm(len(batches), generator=generator).tolist():
            inputs, op, targets = batches[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = functional.binary_cross_entropy_with_logits(model(inputs, op), targets)
            loss.backward()
            optimizer.step()
    return FrozenModel(*(p.detach().numpy() for p in (model.weight1, model.bias1, model.weight2, model.bias2)))
