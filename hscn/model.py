"""Symbolic parameterization, cubic B-spline basis, HSCN model, and lossless export.

Implements:
- Interval-conjunction rule evaluation and priority-layer penalty scores (Eqs. 3-4)
- Cubic B-spline training basis and exact algebraic conversion to truncated-power form (Eq. 5)
- Compiled white-box symbolic model and machine-precision fidelity verification (Section II-E)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from numba import njit
from scipy.interpolate import BSpline

from hscn.data import ChoiceBatch
from hscn.exact import predict


def literal(feature_idx: int, boundary: float = 0.5, high: bool = True) -> tuple[int, bool, float]:
    """Construct an interval literal ``(feature_idx, high, boundary)``."""
    return (int(feature_idx), bool(high), float(boundary))


def rule(*conditions: tuple[int, bool, float]) -> tuple[tuple[int, bool, float], ...]:
    """Construct a canonicalized conjunction of interval literals (Eq. 3)."""
    return tuple(sorted(conditions))


def mask_rule(x: np.ndarray, conj: tuple[tuple[int, bool, float], ...]) -> np.ndarray:
    """Evaluate binary truth indicator C_h(x_i) for an interval-conjunction rule (Eq. 3)."""
    out = None
    for j, high, b in conj:
        m = (x[:, :, j] > b) if high else (x[:, :, j] <= b)
        out = m if out is None else (out & m)
    return out


def describe_rule(conj: tuple[tuple[int, bool, float], ...], names: tuple[str, ...]) -> str:
    """Format an interval-conjunction rule as a human-readable condition string."""
    return ' AND '.join(f'{names[j]} {">" if high else "<="} {b:.8g}' for j, high, b in conj)


def layer_scores(
    x: np.ndarray,
    arch: tuple,
    theta: tuple,
    fixed_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Compute priority-layer penalty tensor c_{ri} = b_r(x_i) + theta_r^T f_{ri} (Eq. 4)."""
    out = np.zeros((len(arch), *x.shape[:2]), dtype=np.float64)
    if fixed_scores is not None:
        out += np.asarray(fixed_scores, dtype=np.float64)
    for r, terms in enumerate(arch):
        for c, t in zip(terms, theta[r]):
            out[r] += t * mask_rule(x, c)
    return out


def structure_complexity(arch: tuple, ux: tuple = ()) -> tuple[int, int, int]:
    """Return ``(total_literals, total_rules, num_priority_layers)``."""
    return (
        sum(len(c) for layer in arch for c in layer) + sum(map(len, ux)),
        sum(len(layer) for layer in arch) + len(ux),
        len(arch),
    )


def bspline_basis(knots: tuple[float, ...]) -> BSpline:
    """Construct clamped cubic B-spline basis on ``[0, 1]`` with interior knots."""
    t = np.r_[np.zeros(4), knots, np.ones(4)]
    return BSpline(t, np.eye(len(t) - 4), 3, extrapolate=False)


def within_choice_scale(mat: np.ndarray, n: np.ndarray, w: np.ndarray, floor: float = 0.1) -> np.ndarray:
    """Standardize utility basis columns by within-choice-set standard deviation."""
    means = mat.sum(axis=1) / n[:, None]
    moment = np.einsum('ijk,ijk->ik', mat, mat) / n[:, None] - means ** 2
    return 0.35 / np.maximum(floor, np.sqrt(np.maximum(0.0, np.average(moment, axis=0, weights=w))))


@dataclass
class SplineFeatureMap:
    """Cubic B-spline feature map on [0, 1] with exact conversion to truncated-power form (Eq. 5)."""

    names: tuple[str, ...]
    lo: np.ndarray
    hi: np.ndarray
    mono: tuple[int, ...]
    curved: tuple[tuple[int, tuple[float, ...]], ...]
    scale: np.ndarray | None
    mode: str

    @classmethod
    def fit(cls, batch: ChoiceBatch, knots: int = 3, mode: str = 'cubic') -> 'SplineFeatureMap':
        """Fit feature ranges, interior quantile knots, and within-choice scaling on a training batch."""
        x = batch.x[batch.valid]
        lo = x.min(axis=0)
        hi = x.max(axis=0)
        hi[hi == lo] += 1.0
        mono, curved = [], []
        for j in range(len(batch.names)):
            a = x[:, j]
            if mode == 'linear' or ((a == lo[j]) | (a == hi[j])).all():
                mono.append(j)
            else:
                z = (a - lo[j]) / (hi[j] - lo[j])
                # Place interior knots across strictly interior support so zero-inflated
                # or boundary-concentrated features do not collapse knots onto 0 or 1.
                z_int = z[(z > 1e-6) & (z < 1.0 - 1e-6)]
                src = z_int if len(z_int) >= max(20, knots + 2) else z
                tau = np.unique(np.quantile(src, np.arange(1, knots + 1) / (knots + 1)))
                tau = tau[(tau > 1e-4) & (tau < 1.0 - 1e-4)]
                curved.append((j, tuple(float(tk) for tk in tau)))
        obj = cls(batch.names, lo, hi, tuple(mono), tuple(curved), None, mode)
        m = obj.transform(batch)
        obj.scale = within_choice_scale(m, batch.n, batch.w)
        return obj

    def transform(self, batch: ChoiceBatch) -> np.ndarray:
        """Map candidate features to scaled cubic B-spline basis tensor."""
        valid = batch.valid
        d = len(self.mono) + sum(4 + len(tau) for _, tau in self.curved)
        arr = np.empty((*batch.y.shape, d), dtype=np.float64)
        a = len(self.mono)
        if a:
            ind = np.array(self.mono)
            arr[:, :, :a] = (batch.x[:, :, ind] - self.lo[ind]) / (self.hi[ind] - self.lo[ind])
            np.clip(arr[:, :, :a], 0.0, 1.0, out=arr[:, :, :a])
        for j, knots in self.curved:
            z = np.clip((batch.x[:, :, j] - self.lo[j]) / (self.hi[j] - self.lo[j]), 0.0, 1.0)
            r = a + 4 + len(knots)
            arr[:, :, a:r] = bspline_basis(knots)(z)
            a = r
        arr[~valid] = 0.0
        if self.scale is not None:
            arr *= self.scale
        return arr

    def to_truncated_power(self, beta: np.ndarray) -> tuple[tuple[tuple[int, int, float], ...], np.ndarray]:
        """Exact linear map from cubic B-spline coefficients to truncated-power form (Eq. 5)."""
        coeffs, terms = [], []
        coeff = beta[: len(self.scale)] * self.scale
        for j, val in zip(self.mono, coeff):
            if abs(val) > 1e-12:
                terms.append((j, 1, 0.0))
                coeffs.append(float(val))
        a = len(self.mono)
        for j, knots in self.curved:
            b = a + 4 + len(knots)
            spline = bspline_basis(knots)
            v = coeff[a:b]
            local_c = []
            for power, factorial in ((1, 1.0), (2, 2.0), (3, 6.0)):
                cval = float(spline(0.0, nu=power) @ v / factorial)
                local_c.append(cval)
                if abs(cval) > 1e-12:
                    coeffs.append(cval)
                    terms.append((j, power, 0.0))
            prev = local_c[-1]
            for tk in knots:
                jump = float(spline(tk, nu=3) @ v / 6.0)
                diff = jump - prev
                if abs(diff) > 1e-12:
                    terms.append((j, 3, tk))
                    coeffs.append(diff)
                prev = jump
            a = b
        return tuple(terms), np.asarray(coeffs, dtype=np.float64)


def build_utility_design(
    batch: ChoiceBatch,
    base: np.ndarray,
    ux: tuple,
    scales: np.ndarray,
) -> np.ndarray:
    """Concatenate B-spline basis columns with utility conjunction indicators (Eq. 5)."""
    if not ux:
        return base
    indicators = np.stack([mask_rule(batch.x, c) & batch.valid for c in ux], axis=2)
    return np.concatenate([base, indicators * scales], axis=2)


@dataclass
class HSCN:
    """Trained Hierarchical Symbolic Choice Network."""

    mapping: SplineFeatureMap
    arch: tuple
    theta: tuple
    ux: tuple
    scales: np.ndarray
    beta: np.ndarray

    def features(self, batch: ChoiceBatch) -> np.ndarray:
        """Compute utility design matrix phi(x_i)."""
        return build_utility_design(batch, self.mapping.transform(batch), self.ux, self.scales)

    def infer(
        self,
        batch: ChoiceBatch,
        detail: bool = True,
        fixed_scores: np.ndarray | None = None,
    ):
        """Predict choice probabilities, cross-sensitivities K_ij, and survival probabilities m_i."""
        u = self.features(batch) @ self.beta
        sc = layer_scores(batch.x, self.arch, self.theta, fixed_scores=fixed_scores)
        return predict(u, sc, batch.n, detail)

    def predict_proba(self, batch: ChoiceBatch, fixed_scores: np.ndarray | None = None) -> np.ndarray:
        """Predict marginal choice probabilities p_i (Eqs. 11-12)."""
        return self.infer(batch, detail=False, fixed_scores=fixed_scores)[0]

    def export_symbolic(self) -> 'SymbolicHSCN':
        """Lossless white-box export: prune zero weights and convert B-splines to Eq. (5)."""
        arch, theta = [], []
        for layer, vals in zip(self.arch, self.theta):
            keep = np.flatnonzero(np.abs(vals) > 1e-12)
            if len(keep):
                arch.append(tuple(layer[i] for i in keep))
                theta.append(vals[keep].copy())
        terms, coeff = self.mapping.to_truncated_power(self.beta)
        k = len(self.mapping.scale)
        ux_c = self.scales * self.beta[k:]
        ux_keep = np.flatnonzero(np.abs(ux_c) > 1e-12)
        ux = tuple(self.ux[i] for i in ux_keep)
        interaction = ux_c[ux_keep].copy() if len(ux_keep) else np.empty(0, dtype=np.float64)
        return SymbolicHSCN(
            self.mapping.names,
            self.mapping.lo.copy(),
            self.mapping.hi.copy(),
            tuple(arch),
            tuple(theta),
            terms,
            coeff,
            ux,
            interaction,
        )


@njit(cache=True, nogil=True)
def compute_poly_and_conj(x, lo, hi, terms, coef, u_ptr, u_col, u_high, u_thr, u_w):
    """Compiled evaluation of explicit truncated-power splines and utility conjunctions (Eq. 5)."""
    n, m, _ = x.shape
    out = np.zeros((n, m), np.float64)
    nt = len(terms)
    nu = len(u_w)
    for i in range(n):
        for a in range(m):
            t = 0.0
            for j in range(nt):
                v = int(terms[j, 0])
                degree = int(terms[j, 1])
                val = max(0.0, min(1.0, (x[i, a, v] - lo[v]) / (hi[v] - lo[v])) - terms[j, 2])
                if degree == 2:
                    val = val * val
                elif degree == 3:
                    val = val * val * val
                t += val * coef[j]
            for r in range(nu):
                ok = True
                for k in range(u_ptr[r], u_ptr[r + 1]):
                    xv = x[i, a, u_col[k]]
                    if u_high[k]:
                        if not (xv > u_thr[k]):
                            ok = False
                            break
                    else:
                        if not (xv <= u_thr[k]):
                            ok = False
                            break
                if ok:
                    t += u_w[r]
            out[i, a] = t
    return out


@njit(cache=True, nogil=True)
def compute_rule_scores(x, n_layers, r_layer, r_ptr, r_col, r_high, r_thr, r_w):
    """Compiled evaluation of layered interval-conjunction penalty scores (Eqs. 3-4)."""
    n, m, _ = x.shape
    out = np.zeros((n_layers, n, m), np.float64)
    nr = len(r_w)
    for i in range(n):
        for a in range(m):
            for r in range(nr):
                ok = True
                for k in range(r_ptr[r], r_ptr[r + 1]):
                    xv = x[i, a, r_col[k]]
                    if r_high[k]:
                        if not (xv > r_thr[k]):
                            ok = False
                            break
                    else:
                        if not (xv <= r_thr[k]):
                            ok = False
                            break
                if ok:
                    out[r_layer[r], i, a] += r_w[r]
    return out


def _pack_conj(rules_list):
    ptr = [0]
    cols, highs, thrs = [], [], []
    for c in rules_list:
        for col, high, thr in c:
            cols.append(int(col))
            highs.append(bool(high))
            thrs.append(float(thr))
        ptr.append(len(cols))
    return (
        np.asarray(ptr, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(highs, dtype=np.bool_),
        np.asarray(thrs, dtype=np.float64),
    )


@dataclass
class SymbolicHSCN:
    """Lossless white-box symbolic representation of a trained HSCN (Section II-E)."""

    names: tuple[str, ...]
    lo: np.ndarray
    hi: np.ndarray
    arch: tuple
    theta: tuple
    terms: tuple
    coeff: np.ndarray
    ux: tuple
    interaction: np.ndarray

    def _compile(self):
        c = getattr(self, '_cache', None)
        if c is None:
            t_arr = np.ascontiguousarray(
                np.asarray(self.terms, dtype=np.float64).reshape(-1, 3)
                if self.terms
                else np.empty((0, 3), dtype=np.float64)
            )
            u_ptr, u_col, u_high, u_thr = _pack_conj(self.ux)
            u_w = np.ascontiguousarray(self.interaction, dtype=np.float64)
            r_rules, r_layer, r_w = [], [], []
            for lr, (layer, vals) in enumerate(zip(self.arch, self.theta)):
                for rule_c, tv in zip(layer, vals):
                    r_rules.append(rule_c)
                    r_layer.append(lr)
                    r_w.append(float(tv))
            r_ptr, r_col, r_high, r_thr = _pack_conj(r_rules)
            c = (
                t_arr,
                np.ascontiguousarray(self.coeff, dtype=np.float64),
                u_ptr,
                u_col,
                u_high,
                u_thr,
                u_w,
                len(self.arch),
                np.asarray(r_layer, dtype=np.int64),
                r_ptr,
                r_col,
                r_high,
                r_thr,
                np.asarray(r_w, dtype=np.float64),
            )
            self._cache = c
        return c

    def utility(self, x: np.ndarray) -> np.ndarray:
        """Evaluate explicit utility u_i (Eq. 5)."""
        c = self._compile()
        return compute_poly_and_conj(
            np.ascontiguousarray(x, dtype=np.float64),
            self.lo,
            self.hi,
            c[0], c[1], c[2], c[3], c[4], c[5], c[6],
        )

    def infer(self, batch: ChoiceBatch, detail: bool = True, fixed_scores: np.ndarray | None = None):
        """Run compiled symbolic inference for ``(p, K, m)``."""
        c = self._compile()
        u = compute_poly_and_conj(batch.x, self.lo, self.hi, c[0], c[1], c[2], c[3], c[4], c[5], c[6])
        if c[7]:
            sc = compute_rule_scores(batch.x, c[7], c[8], c[9], c[10], c[11], c[12], c[13])
        else:
            sc = np.empty((0, *batch.y.shape), dtype=np.float64)
        if fixed_scores is not None:
            sc = sc + np.asarray(fixed_scores, dtype=np.float64)
        return predict(u, sc, batch.n, detail)

    def predict_proba(self, batch: ChoiceBatch, fixed_scores: np.ndarray | None = None) -> np.ndarray:
        """Run compiled symbolic inference for marginal choice probabilities."""
        return self.infer(batch, detail=False, fixed_scores=fixed_scores)[0]

    def rule_table(self) -> list[dict]:
        """Return layered IF-THEN rule table entries."""
        return [
            {
                'layer': r + 1,
                'condition': describe_rule(c, self.names),
                'theta': float(t),
                'type': 'prohibit' if t > 0 else 'permit',
                'penalty': abs(float(t)),
            }
            for r, (layer, co) in enumerate(zip(self.arch, self.theta))
            for c, t in zip(layer, co)
            if abs(t) > 1e-12
        ]

    def summary_size(self) -> dict[str, int | float]:
        """Summarize symbolic model compactness."""
        nz = [c for layer, co in zip(self.arch, self.theta) for c, t in zip(layer, co) if abs(t) > 1e-12]
        return {
            'num_priority_rules': len(nz),
            'mean_literals_per_rule': float(np.mean([len(c) for c in nz])) if nz else 0.0,
            'num_utility_terms': int(np.count_nonzero(np.abs(np.r_[self.coeff, self.interaction]) > 1e-12)),
            'total_literals': sum(len(c) for c in nz),
            'num_priority_layers': sum(any(abs(t) > 1e-12 for t in v) for v in self.theta),
        }

    def to_dict(self) -> dict:
        """Serialize the symbolic model to a JSON-compatible dictionary."""
        return {
            'names': list(self.names),
            'lo': self.lo.tolist(),
            'hi': self.hi.tolist(),
            'arch': [
                [[[int(j), bool(h), float(b)] for j, h, b in conj] for conj in layer]
                for layer in self.arch
            ],
            'theta': [[float(v) for v in layer_w] for layer_w in self.theta],
            'terms': [[int(col), int(deg), float(knot)] for col, deg, knot in self.terms],
            'coeff': self.coeff.tolist(),
            'ux': [[[int(j), bool(h), float(b)] for j, h, b in conj] for conj in self.ux],
            'interaction': self.interaction.tolist(),
        }

    def to_json(self, path: str | Path) -> None:
        """Write lossless full-precision JSON specification."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), allow_nan=False, indent=2) + '\n', encoding='utf-8')

    @classmethod
    def from_dict(cls, data: dict) -> 'SymbolicHSCN':
        """Reconstruct a compiled ``SymbolicHSCN`` from a serialized dictionary."""
        arch = tuple(
            tuple(rule(*(literal(j, b, h) for j, h, b in conj)) for conj in layer)
            for layer in data['arch']
        )
        theta = tuple(np.asarray(vals, dtype=np.float64) for vals in data['theta'])
        terms = tuple((int(col), int(deg), float(knot)) for col, deg, knot in data['terms'])
        ux = tuple(rule(*(literal(j, b, h) for j, h, b in conj)) for conj in data['ux'])
        return cls(
            names=tuple(data['names']),
            lo=np.asarray(data['lo'], dtype=np.float64),
            hi=np.asarray(data['hi'], dtype=np.float64),
            arch=arch,
            theta=theta,
            terms=terms,
            coeff=np.asarray(data['coeff'], dtype=np.float64),
            ux=ux,
            interaction=np.asarray(data['interaction'], dtype=np.float64),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> 'SymbolicHSCN':
        """Load a compiled ``SymbolicHSCN`` from a JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


def compare_symbolic_fidelity(model: HSCN, symbolic: SymbolicHSCN, batch: ChoiceBatch) -> dict[str, float | int]:
    """Verify numerical fidelity between a trained HSCN and its exported symbolic model."""
    p, k, _ = model.infer(batch, detail=True)
    ps, ks, _ = symbolic.infer(batch, detail=True)
    ix = batch.valid
    off_diag = ix[:, :, None] & ix[:, None, :] & ~np.eye(batch.y.shape[1], dtype=bool)
    ties1 = (p.max(axis=1, keepdims=True) - p <= 1e-12) & ix
    ties2 = (ps.max(axis=1, keepdims=True) - ps <= 1e-12) & ix
    return {
        'p_max_abs_diff': float(np.abs(p - ps)[ix].max()) if ix.any() else 0.0,
        'K_max_abs_diff': float(np.abs(k - ks)[off_diag].max()) if off_diag.any() else 0.0,
        'top1_disagreements': int(np.count_nonzero(np.any(ties1 != ties2, axis=1))),
    }
