"""Standalone pure-NumPy symbolic inference for exported HSCN models (Section II-E).

Requires only NumPy and the Python standard library (no SciPy or Numba dependency).
Directly evaluates exported JSON rule tables and explicit truncated-power utility
formulas via exact nested surviving-set recursion (Eqs. 3-5, 9-13).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def load_symbolic_model(path: str | Path) -> dict:
    """Load an exported HSCN symbolic model specification from JSON."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_symbolic_model(model: dict, path: str | Path) -> None:
    """Save an exported HSCN symbolic model dictionary to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def evaluate_rule(x: np.ndarray, conj: list | tuple) -> np.ndarray:
    """Evaluate interval-conjunction truth indicator C_h(x_i) (Eq. 3)."""
    on = np.ones(x.shape[:2], dtype=bool)
    for col, high, bound in conj:
        on &= (x[..., col] > bound) if high else (x[..., col] <= bound)
    return on


def evaluate_spline(model: dict, feature_idx: int, values: np.ndarray) -> np.ndarray:
    """Evaluate univariate truncated-power cubic spline phi_l(x) (Eq. 5)."""
    lo = float(model['lo'][feature_idx])
    hi = float(model['hi'][feature_idx])
    vals = np.asarray(values, dtype=np.float64)
    if hi <= lo:
        return np.zeros_like(vals, dtype=np.float64)
    z = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)
    out = np.zeros_like(z, dtype=np.float64)
    for (col, degree, knot), weight in zip(model['terms'], model['coeff']):
        if int(col) == feature_idx:
            out += float(weight) * np.maximum(z - float(knot), 0.0) ** int(degree)
    return out


def evaluate_utility(model: dict, x: np.ndarray) -> np.ndarray:
    """Evaluate full explicit utility u_i (Eq. 5)."""
    x = np.asarray(x, dtype=np.float64)
    u = np.zeros(x.shape[:2], dtype=np.float64)
    for f in range(x.shape[2]):
        u += evaluate_spline(model, f, x[..., f])
    for conj, weight in zip(model['ux'], model['interaction']):
        u += float(weight) * evaluate_rule(x, conj)
    return u


def evaluate_layer_penalties(model: dict, x: np.ndarray) -> np.ndarray:
    """Evaluate priority-layer penalty tensor c_{ri} (Eq. 4)."""
    x = np.asarray(x, dtype=np.float64)
    n_layers = len(model['arch'])
    sc = np.zeros((n_layers, x.shape[0], x.shape[1]), dtype=np.float64)
    for r, (rules, weights) in enumerate(zip(model['arch'], model['theta'])):
        for conj, weight in zip(rules, weights):
            sc[r] += float(weight) * evaluate_rule(x, conj)
    return sc


def standalone_infer(
    model: dict,
    x: np.ndarray,
    n: np.ndarray,
    safe_mask: np.ndarray | None = None,
    fixed_scores: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-NumPy inference via nested surviving-set recursion (Eqs. 9-13).

    Args:
        model: Exported symbolic HSCN JSON dictionary.
        x: Feature tensor of shape ``(N, M, D)``.
        n: Active candidate counts of shape ``(N,)``.
        safe_mask: Optional boolean feasibility mask ``A_safe`` of shape ``(N, M)``.
            If provided, screening is restricted to feasible candidates; raises
            ``ValueError`` if any task has an empty safe set (Section II-E).
        fixed_scores: Optional fixed prior penalty tensor ``b_r(x_i)`` of shape
            ``(L - 1, N, M)`` (Eq. 4).

    Returns:
        Tuple ``(p, K, m)`` of marginal choice probabilities ``p`` (N, M),
        cross-sensitivity tensor ``K`` (N, M, M) with off-diagonal
        ``K[a, i, j] = -dp_i/du_j``, and marginal survival probabilities ``m`` (N, M).
    """
    x = np.asarray(x, dtype=np.float64)
    n = np.asarray(n, dtype=np.int64)
    size, width, _ = x.shape

    u = evaluate_utility(model, x)
    sc = evaluate_layer_penalties(model, x)
    if fixed_scores is not None:
        sc = sc + np.asarray(fixed_scores, dtype=np.float64)
    n_layers = sc.shape[0]

    p = np.zeros((size, width), dtype=np.float64)
    k = np.zeros((size, width, width), dtype=np.float64)
    marg = np.zeros((size, width), dtype=np.float64)

    for a in range(size):
        valid_a = np.arange(width) < int(n[a])
        if safe_mask is not None:
            valid_a = valid_a & np.asarray(safe_mask[a], dtype=bool)
        active_idx = tuple(int(j) for j in np.flatnonzero(valid_a))
        if not active_idx:
            raise ValueError(f'Empty feasible candidate set for decision index {a}.')

        states: dict[tuple[int, ...], float] = {active_idx: 1.0}
        for r in range(n_layers):
            next_states: dict[tuple[int, ...], float] = {}
            for subset, prob in states.items():
                if len(subset) == 1:
                    next_states[subset] = next_states.get(subset, 0.0) + prob
                    continue
                s_vals = np.array([sc[r, a, j] for j in subset], dtype=np.float64)
                order = np.argsort(s_vals, kind='mergesort')
                ordered = [subset[int(idx)] for idx in order]
                ordered_s = s_vals[order]
                least = ordered_s[0]
                prev = 0.0
                keep: list[int] = []
                for idx_k, cand in enumerate(ordered):
                    keep.append(cand)
                    gap = 1.0 if idx_k == len(ordered) - 1 else min(1.0, float(ordered_s[idx_k + 1] - least))
                    if gap > prev:
                        key = tuple(sorted(keep))
                        next_states[key] = next_states.get(key, 0.0) + prob * (gap - prev)
                        prev = gap
                    if gap >= 1.0:
                        break
            states = next_states

        for subset, prob in states.items():
            idx = np.asarray(subset, dtype=np.int64)
            u_sub = u[a, idx]
            e = np.exp(u_sub - np.max(u_sub))
            q = e / np.sum(e)
            p[a, idx] += prob * q
            marg[a, idx] += prob
            k[a, np.ix_(idx, idx)] += prob * np.outer(q, q)

    return p, k, marg


def shifted_grid_integrate(model: dict, x: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct exact integration over the shared shifted unit grid xi ~ U[0, 1) (Eq. 8).

    Provided as an independent mathematical cross-check against nested recursion (Eq. 12).
    """
    x = np.asarray(x, dtype=np.float64)
    n = np.asarray(n, dtype=np.int64)
    size, width, _ = x.shape
    u = evaluate_utility(model, x)
    sc = evaluate_layer_penalties(model, x)

    p = np.zeros((size, width), dtype=np.float64)
    k = np.zeros((size, width, width), dtype=np.float64)
    for a in range(size):
        active_idx = tuple(range(int(n[a])))
        states: dict[tuple[int, ...], float] = {active_idx: 1.0}
        for r in range(sc.shape[0]):
            s_a = sc[r, a, : int(n[a])]
            cuts = np.unique(np.r_[0.0, np.mod(-s_a, 1.0), 1.0])
            next_states: dict[tuple[int, ...], float] = {}
            for subset, prob in states.items():
                idx = np.asarray(subset, dtype=np.int64)
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    if hi <= lo:
                        continue
                    mid = 0.5 * (lo + hi)
                    grades = np.floor(sc[r, a, idx] + mid)
                    kept = tuple(int(j) for j in idx[grades == np.min(grades)])
                    next_states[kept] = next_states.get(kept, 0.0) + prob * float(hi - lo)
            states = next_states

        for subset, prob in states.items():
            idx = np.asarray(subset, dtype=np.int64)
            u_sub = u[a, idx]
            e = np.exp(u_sub - np.max(u_sub))
            q = e / np.sum(e)
            p[a, idx] += prob * q
            k[a, np.ix_(idx, idx)] += prob * np.outer(q, q)

    return p, k
