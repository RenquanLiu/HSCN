"""Data container and evaluation metrics for dynamic candidate-set choice tasks."""
from __future__ import annotations

import dataclasses
import numpy as np


@dataclasses.dataclass
class ChoiceBatch:
    """Batch of discrete choice tasks with variable candidate-set sizes.

    Attributes:
        x: Candidate feature tensor of shape ``(N, M, D)``, zero-padded beyond ``n[i]``.
        n: Number of active candidates per choice task, shape ``(N,)``.
        y: One-hot observed choice targets of shape ``(N, M)``.
        w: Positive decision weights of shape ``(N,)`` (defaults to uniform ones).
        names: Tuple of ``D`` unique feature names.
        name: Optional dataset label.
    """

    x: np.ndarray
    n: np.ndarray
    y: np.ndarray
    w: np.ndarray | None = None
    names: tuple[str, ...] | None = None
    name: str = 'dataset'
    _valid: np.ndarray = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64)
        self.n = np.asarray(self.n, dtype=np.int64)
        self.y = np.asarray(self.y, dtype=np.float64)
        if self.w is None:
            self.w = np.ones(len(self.x), dtype=np.float64)
        else:
            self.w = np.asarray(self.w, dtype=np.float64)
        if self.names is None:
            self.names = tuple(f'x{j}' for j in range(self.x.shape[2]))
        else:
            self.names = tuple(self.names)
        self._valid = np.arange(self.x.shape[1])[None, :] < self.n[:, None]

    @property
    def valid(self) -> np.ndarray:
        """Boolean mask of active candidates, shape ``(N, M)``."""
        return self._valid

    def take(self, idx) -> 'ChoiceBatch':
        """Return a sub-batch indexed along the decision axis."""
        return ChoiceBatch(
            self.x[idx],
            self.n[idx],
            self.y[idx],
            self.w[idx],
            self.names,
            self.name,
        )

    def validate(self) -> 'ChoiceBatch':
        """Verify shape, finiteness, and simplex invariants."""
        ok = self.valid
        assert self.x.ndim == 3 and self.x.shape[:2] == self.y.shape and len(self.n) == len(self.x)
        assert np.isfinite(self.x).all() and len(self.names) == self.x.shape[2]
        assert len(self.names) == len(set(self.names)) and self.n.min() >= 1
        assert self.n.max() <= self.x.shape[1] and np.all(self.y[~ok] == 0)
        assert np.all(self.y >= 0) and np.all(self.w > 0)
        np.testing.assert_allclose(self.y.sum(1), 1.0, atol=1e-13)
        return self


def row_metrics(batch: ChoiceBatch, probs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-decision half-Brier score (Eq. 15) and Hit@1 with uniform tie-breaking."""
    assert np.isfinite(probs).all() and probs.shape == batch.y.shape and probs.min() >= -2e-12
    assert np.max(np.abs(probs[~batch.valid]), initial=0.0) < 1e-12
    np.testing.assert_allclose(probs.sum(1), 1.0, atol=2e-10, rtol=0.0)
    ties = (np.max(probs, axis=1, keepdims=True) - probs < 1e-12) & batch.valid
    return {
        'brier': 0.5 * (1.0 + np.sum(probs * (probs - 2.0 * batch.y), axis=1)),
        'hit': (batch.y * ties).sum(1) / ties.sum(1),
        'tied': (ties.sum(1) > 1).astype(float),
    }


def summary_metrics(batch: ChoiceBatch, probs: np.ndarray) -> dict[str, float]:
    """Compute weighted mean half-Brier score, Hit@1, and tie rate."""
    return {k: float(np.average(v, weights=batch.w)) for k, v in row_metrics(batch, probs).items()}
