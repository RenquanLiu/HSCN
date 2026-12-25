"""Joint training algorithm for HSCN (Algorithm 1, Eqs. 15-22).

Alternates between:
1. Priority-layer structure search and exact same-layer piecewise-affine closed-form
   weight updates with L0 complexity regularization (Eqs. 16-21).
2. Utility conjunction screening along the exact cross-sensitivity-weighted negative
   gradient and L-BFGS-B utility optimization on cached terminal surviving sets (Eq. 22).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import json
import time
import numpy as np
from numba import njit
from scipy.optimize import minimize

from hscn.data import ChoiceBatch, summary_metrics
from hscn.exact import (
    best_layer_step,
    binary_map,
    bitcode,
    compile_leaves,
    loss_and_neg_grad_leaves,
    objective,
    precompute_ez,
    predict,
    single_layer_support,
)
from hscn.model import (
    HSCN,
    SplineFeatureMap,
    build_utility_design,
    describe_rule,
    layer_scores,
    literal,
    mask_rule,
    rule,
    structure_complexity,
)

_clock = time.perf_counter


@dataclass(frozen=True)
class HSCNConfig:
    """Dataset-agnostic hyperparameters for HSCN joint training."""

    rounds: int = 20
    snapshots: tuple[int, ...] = (6, 8, 10, 12, 14, 16, 18, 20)
    knots: int = 1
    max_layers: int = 4
    max_rules: int = 2
    max_and: int = 6
    add_per: int = 2
    ux_start: int = 3
    structure_limit: int = 14
    dense_until: int = 12
    every: int = 2
    ncuts: int = 31
    l2_spline: float = 1e-4
    l2_conj: float = 4e-4
    lambda_r: float = 4e-4
    init_iter: int = 15
    inner_iter: int = 20
    final_iter: int = 45
    direction_mode: str = 'layer'  # 'layer' (Eq. 17) or 'single' (coordinate axes only)
    lock: str = ''                 # '': joint, 'W': weights + utility only, 'U': utility only
    keep_final: bool = False
    tolerance: float = 1e-7


@njit(cache=True, nogil=True)
def _screen_unary_gain(bins, nb, g_mat, h_mat, sz, reg):
    """O(N*M + nb) two-sided weighted squared score S1^2/(H1+mu) + S0^2/(H0+mu) for unary cuts."""
    gn = np.zeros(nb + 1, np.float64)
    hn = np.zeros(nb + 1, np.float64)
    tot_g = 0.0
    tot_h = 0.0
    for a in range(len(sz)):
        for j in range(sz[a]):
            u = bins[a, j]
            gn[u] += g_mat[a, j]
            hn[u] += h_mat[a, j]
            tot_g += g_mat[a, j]
            tot_h += h_mat[a, j]
    out_lo = np.zeros(nb, np.float64)
    out_hi = np.zeros(nb, np.float64)
    cg, ch = 0.0, 0.0
    for u in range(nb):
        cg += gn[u]
        ch += hn[u]
        rh = tot_h - ch
        if ch > 1e-8 and rh > 1e-8:
            rg = tot_g - cg
            val = (cg * cg) / (ch + reg) + (rg * rg) / (rh + reg)
            out_lo[u] = val
            out_hi[u] = val
    return out_lo, out_hi


@njit(cache=True, nogil=True)
def _screen_pairs_gain(left, right, nx, ny, g_mat, h_mat, sz, reg):
    """O(N*M + nx*ny) two-sided weighted squared score across all 4 quadrants of a feature pair."""
    ans = np.zeros((4, 3), np.float64)
    g2d = np.zeros((nx + 1, ny + 1), np.float64)
    h2d = np.zeros((nx + 1, ny + 1), np.float64)
    for a in range(len(sz)):
        for j in range(sz[a]):
            u = left[a, j]
            v = right[a, j]
            g2d[u, v] += g_mat[a, j]
            h2d[u, v] += h_mat[a, j]
    pg = np.zeros((nx + 1, ny + 1), np.float64)
    ph = np.zeros((nx + 1, ny + 1), np.float64)
    for u in range(nx + 1):
        rg, rh = 0.0, 0.0
        for v in range(ny + 1):
            rg += g2d[u, v]
            rh += h2d[u, v]
            pg[u, v] = rg + (pg[u - 1, v] if u > 0 else 0.0)
            ph[u, v] = rh + (ph[u - 1, v] if u > 0 else 0.0)
    tg = pg[nx, ny]
    th = ph[nx, ny]
    for u in range(nx):
        g_le_u = pg[u, ny]
        h_le_u = ph[u, ny]
        for v in range(ny):
            g_le_v = pg[nx, v]
            h_le_v = ph[nx, v]
            g00 = pg[u, v]
            h00 = ph[u, v]
            g10 = g_le_v - g00
            h10 = h_le_v - h00
            g01 = g_le_u - g00
            h01 = h_le_u - h00
            g11 = tg - g_le_u - g_le_v + g00
            h11 = th - h_le_u - h_le_v + h00

            if h00 > 1e-7 and (th - h00) > 1e-7:
                rg0 = tg - g00
                val = (g00 * g00) / (h00 + reg) + (rg0 * rg0) / (th - h00 + reg)
                if val > ans[0, 2]:
                    ans[0, 0] = u
                    ans[0, 1] = v
                    ans[0, 2] = val
            if h10 > 1e-7 and (th - h10) > 1e-7:
                rg1 = tg - g10
                val = (g10 * g10) / (h10 + reg) + (rg1 * rg1) / (th - h10 + reg)
                if val > ans[1, 2]:
                    ans[1, 0] = u
                    ans[1, 1] = v
                    ans[1, 2] = val
            if h01 > 1e-7 and (th - h01) > 1e-7:
                rg2 = tg - g01
                val = (g01 * g01) / (h01 + reg) + (rg2 * rg2) / (th - h01 + reg)
                if val > ans[2, 2]:
                    ans[2, 0] = u
                    ans[2, 1] = v
                    ans[2, 2] = val
            if h11 > 1e-7 and (th - h11) > 1e-7:
                rg3 = tg - g11
                val = (g11 * g11) / (h11 + reg) + (rg3 * rg3) / (th - h11 + reg)
                if val > ans[3, 2]:
                    ans[3, 0] = u
                    ans[3, 1] = v
                    ans[3, 2] = val
    return ans


@njit(cache=True, nogil=True)
def _refine_cut_exact(x_col, cond_mask, g_mat, h_mat, sz, lo_val, hi_val, high_side, reg, all_g, all_h):
    """Refine a continuous literal threshold within [lo_val, hi_val] under the two-sided gain."""
    nb = 32
    inv_span = nb / max(1e-12, hi_val - lo_val)
    gn = np.zeros(nb + 2, np.float64)
    hn = np.zeros(nb + 2, np.float64)
    sub_g = 0.0
    sub_h = 0.0
    cnt = 0
    for a in range(len(sz)):
        for j in range(sz[a]):
            if not cond_mask[a, j]:
                continue
            cnt += 1
            v = x_col[a, j]
            if v <= lo_val:
                b = 0
            elif v >= hi_val:
                b = nb + 1
            else:
                b = 1 + int((v - lo_val) * inv_span)
                if b > nb:
                    b = nb
            gn[b] += g_mat[a, j]
            hn[b] += h_mat[a, j]
            sub_g += g_mat[a, j]
            sub_h += h_mat[a, j]
    if cnt < 20:
        return np.nan, -1.0

    best_gain = -1.0
    best_thr = np.nan
    cg, ch = 0.0, 0.0
    for b in range(nb + 1):
        cg += gn[b]
        ch += hn[b]
        thr = lo_val if b == 0 else (lo_val + b * (hi_val - lo_val) / nb)
        g1 = (sub_g - cg) if high_side else cg
        h1 = (sub_h - ch) if high_side else ch
        h0 = all_h - h1
        if h1 > 1e-7 and h0 > 1e-7:
            g0 = all_g - g1
            gain = (g1 * g1) / (h1 + reg) + (g0 * g0) / (h0 + reg)
            if gain > best_gain:
                best_gain = gain
                best_thr = thr
    return best_thr, best_gain


@njit(cache=True, nogil=True)
def _is_redundant_pair(tr, a1, a2, sz):
    e1, e2 = True, True
    for i in range(len(sz)):
        for j in range(sz[i]):
            v = tr[i, j]
            if e1 and v != a1[i, j]:
                e1 = False
            if e2 and v != a2[i, j]:
                e2 = False
            if not e1 and not e2:
                return False
    return e1 or e2


class RuleLibrary:
    """Candidate threshold table, interval-conjunction screener, and bitcode/support cache."""

    def __init__(self, batch: ChoiceBatch, cfg: HSCNConfig, initial_arch: tuple):
        self.batch = batch
        self.cfg = cfg
        self.masks = {}
        self.code_maps = {}
        self.support_maps = {}
        self.bound = {}
        self.is_cont = {}
        raw = batch.x[batch.valid]
        for j in range(len(batch.names)):
            vals, counts = np.unique(raw[:, j], return_counts=True)
            thresholds = (vals[1:] + vals[:-1]) * 0.5
            self.is_cont[j] = len(thresholds) > cfg.ncuts
            if len(thresholds) > cfg.ncuts:
                probs = counts / len(raw)
                max_idx = int(np.argmax(probs))
                if probs[max_idx] > 0.25:
                    keep_idx = []
                    if max_idx > 0:
                        keep_idx.append(max_idx - 1)
                    if max_idx < len(thresholds):
                        keep_idx.append(max_idx)
                    non_mass = raw[:, j] != vals[max_idx]
                    u_nm, c_nm = np.unique(raw[non_mass, j], return_counts=True)
                    if len(u_nm) > 1:
                        th_nm = (u_nm[1:] + u_nm[:-1]) * 0.5
                        if len(th_nm) > cfg.ncuts - len(keep_idx):
                            quant = np.linspace(0.04, 0.96, cfg.ncuts - len(keep_idx))
                            cum_nm = np.cumsum(c_nm)[:-1] / c_nm.sum()
                            th_nm = th_nm[np.unique([np.argmin(np.abs(cum_nm - q)) for q in quant])]
                        thresholds = np.unique(np.r_[thresholds[keep_idx], th_nm])
                    else:
                        thresholds = thresholds[keep_idx]
                else:
                    quant = np.linspace(0.04, 0.96, cfg.ncuts)
                    cum = np.cumsum(counts)[:-1] / len(raw)
                    thresholds = thresholds[np.unique([np.argmin(np.abs(cum - q)) for q in quant])]
            extra = [z for layer in initial_arch for c in layer for col, _, z in c if col == j]
            self.bound[j] = (
                np.unique(np.r_[thresholds, extra])
                if (len(thresholds) or extra)
                else np.array([], dtype=np.float64)
            )
        self.bins = [
            np.searchsorted(self.bound[j], batch.x[:, :, j], side='left').astype(np.int32)
            for j in range(len(batch.names))
        ]

    def truth(self, conj):
        m = self.masks.get(conj)
        if m is None:
            m = mask_rule(self.batch.x, conj)
            if len(self.masks) > 1024:
                self.masks.clear()
            self.masks[conj] = m
        return m

    def codes(self, layer):
        cd = self.code_maps.get(layer)
        if cd is None:
            cd = bitcode(np.stack([self.truth(c) for c in layer], axis=2))
            self.code_maps[layer] = cd
            obs_r, pairs_r, rm_r = single_layer_support(cd, self.batch.n, len(layer))
            a, bi = np.nonzero(pairs_r)
            tab = binary_map(len(layer))
            diff_r = np.unique(tab[a] - tab[bi], axis=0) if len(a) else np.zeros((0, len(layer)))
            self.support_maps[layer] = (obs_r, diff_r, rm_r)
        return cd

    def support(self, layer):
        if layer not in self.support_maps:
            self.codes(layer)
        return self.support_maps[layer]

    def refine_rule(self, conj, g_mat, h_mat, reg, all_g, all_h):
        """Refine continuous thresholds of a candidate conjunction between adjacent grid cuts."""
        b = self.batch
        cur = list(conj)
        for k in range(len(cur)):
            fld, hi, lim = cur[k]
            if not self.is_cont[fld]:
                continue
            opts = self.bound[fld]
            pos = int(np.searchsorted(opts, lim))
            lo_v = float(opts[max(0, pos - 1)]) if len(opts) else lim
            hi_v = float(opts[min(len(opts) - 1, pos + 1)]) if len(opts) else lim
            if hi_v - lo_v <= 1e-9:
                continue
            others = tuple(cur[:k] + cur[k + 1 :])
            cond_m = self.truth(others) if others else b.valid
            thr, _ = _refine_cut_exact(
                b.x[:, :, fld], cond_m, g_mat, h_mat, b.n, lo_v, hi_v, hi, reg, all_g, all_h
            )
            if np.isfinite(thr):
                cur[k] = literal(fld, round(float(thr), 4), hi)
        return rule(*cur)

    def screen_gain(self, g_mat, h_mat, reg: float = 1.0, refine_top: int = 10):
        """Screen unary and pairwise conjunction candidates via 1D/2D histogram statistics."""
        b = self.batch
        all_g = float(g_mat[b.valid].sum())
        all_h = float(h_mat[b.valid].sum())

        unary = []
        for j in range(len(b.names)):
            nb = len(self.bound[j])
            if nb == 0:
                continue
            lo_g, hi_g = _screen_unary_gain(self.bins[j], nb, g_mat, h_mat, b.n, reg)
            for u in range(nb):
                if hi_g[u] > 1e-12:
                    unary.append((rule(literal(j, self.bound[j][u], True)), float(hi_g[u])))
                if lo_g[u] > 1e-12:
                    unary.append((rule(literal(j, self.bound[j][u], False)), float(lo_g[u])))
        unary.sort(key=lambda t: -t[1])

        fields = [j for j in range(len(b.names)) if len(self.bound[j]) > 0]
        joint = []
        for i, j in combinations(fields, 2):
            rows = _screen_pairs_gain(
                self.bins[i], self.bins[j], len(self.bound[i]), len(self.bound[j]), g_mat, h_mat, b.n, reg
            )
            for side, (u, v, val) in enumerate(rows):
                if val <= 1e-12:
                    continue
                li = literal(i, self.bound[i][int(u)], side % 2 == 1)
                lj = literal(j, self.bound[j][int(v)], side >= 2)
                c = rule(li, lj)
                tr = self.truth(c)
                if _is_redundant_pair(tr, self.truth((li,)), self.truth((lj,)), b.n):
                    continue
                joint.append((c, float(val)))
        joint.sort(key=lambda t: -t[1])

        if refine_top > 0 and joint:
            refined = []
            seen_fp = set()
            for c, val in joint:
                fp = tuple(sorted(lit[0] for lit in c))
                if len(seen_fp) < refine_top and fp not in seen_fp:
                    seen_fp.add(fp)
                    rc = self.refine_rule(c, g_mat, h_mat, reg, all_g, all_h)
                    if rc != c:
                        m = self.truth(rc) & b.valid
                        g1 = float(g_mat[m].sum())
                        h1 = float(h_mat[m].sum())
                        h0 = all_h - h1
                        if h1 > 1e-7 and h0 > 1e-7:
                            g0 = all_g - g1
                            rg = (g1 * g1) / (h1 + reg) + (g0 * g0) / (h0 + reg)
                        else:
                            rg = val
                        refined.append((rc, max(val, rg)))
                        continue
                refined.append((c, val))
            refined.sort(key=lambda t: -t[1])
            joint = refined
        return unary, joint

    def neighborhood(self, arch, theta, proposal, g_mat, h_mat, reg):
        """Construct single-step structural edit neighborhood N(S) (Section II-D3)."""
        cfg = self.cfg
        b = self.batch
        all_g = float(g_mat[b.valid].sum())
        all_h = float(h_mat[b.valid].sum())
        pool = {k: [] for k in ('add', 'layer', 'swap', 'bound', 'flip', 'shorter', 'drop', 'move')}
        previous = {(arch, tuple(tuple(t) for t in theta))}

        def add(kind, edit, params, value, changed_layers):
            blocks, tt, all_r, chg_mapped = [], [], [], []
            for idx_l, (layer, pars) in enumerate(zip(edit, params)):
                if not layer:
                    continue
                if len(set(layer)) != len(layer):
                    return
                perm = sorted(range(len(layer)), key=lambda j: layer[j])
                bl = tuple(layer[j] for j in perm)
                if changed_layers is not None and idx_l in changed_layers:
                    chg_mapped.append(len(blocks))
                blocks.append(bl)
                tt.append(tuple(float(pars[j]) for j in perm))
                all_r.extend(bl)
            if len(set(all_r)) != len(all_r):
                return
            if len(blocks) > cfg.max_layers or any(len(layer) > cfg.max_rules for layer in blocks):
                return
            key = (tuple(blocks), tuple(tt))
            if key not in previous:
                previous.add(key)
                t_layers = None if (changed_layers is None or not chg_mapped) else tuple(chg_mapped)
                pool[kind].append((float(value), key, t_layers))

        for r, layer in enumerate(arch):
            for j, c in enumerate(layer):
                t = theta[r][j]
                rest, pars = list(arch), list(theta)
                rest[r] = layer[:j] + layer[j + 1 :]
                pars[r] = np.delete(theta[r], j)
                add('drop', rest, pars, -abs(t), {r})
                for dest in range(len(arch)):
                    if dest != r:
                        edit, pp = rest.copy(), pars.copy()
                        edit[dest] += (c,)
                        pp[dest] = np.r_[pp[dest], t]
                        add('move', edit, pp, -abs(t), None)
                for at in range(len(arch) + 1):
                    add('move', rest[:at] + [(c,)] + rest[at:], pars[:at] + [[t]] + pars[at:], -abs(t), None)
                if len(arch) > 1:
                    add('move', arch[::-1], theta[::-1], 0.01, None)

                for term, val in proposal[:8]:
                    if term != c:
                        edit = list(arch)
                        pp = [v.copy() for v in theta]
                        edit[r] = layer[:j] + (term,) + layer[j + 1 :]
                        pp[r][j] = 0.0
                        add('swap', edit, pp, val - 0.1 * abs(t), {r})

                rc = self.refine_rule(c, g_mat, h_mat, reg, all_g, all_h)
                if rc != c:
                    edit = list(arch)
                    edit[r] = layer[:j] + (rc,) + layer[j + 1 :]
                    add('bound', edit, theta, abs(t) + 1.0, {r})

                for k, (field, high, lim) in enumerate(c):
                    others = c[:k] + c[k + 1 :]
                    if others:
                        edit = list(arch)
                        edit[r] = layer[:j] + (others,) + layer[j + 1 :]
                        add('shorter', edit, theta, -abs(t), {r})
                    term_flip = rule(*others, literal(field, lim, not high))
                    if term_flip != c:
                        edit = list(arch)
                        pp = [v.copy() for v in theta]
                        edit[r] = layer[:j] + (term_flip,) + layer[j + 1 :]
                        pp[r][j] = 0.0
                        add('flip', edit, pp, abs(t) + 0.5, {r})
                    opts = self.bound[field]
                    if len(opts):
                        pos = int(np.searchsorted(opts, lim))
                        for loc in (pos - 1, pos + 1):
                            if 0 <= loc < len(opts):
                                term = rule(*others, literal(field, opts[loc], high))
                                if term != c:
                                    edit = list(arch)
                                    edit[r] = layer[:j] + (term,) + layer[j + 1 :]
                                    add('bound', edit, theta, abs(t), {r})

        for term, val in proposal:
            for r, layer in enumerate(arch):
                if len(layer) < cfg.max_rules:
                    edit, pars = list(arch), list(theta)
                    edit[r] += (term,)
                    pars[r] = np.r_[pars[r], 0.0]
                    add('add', edit, pars, val, {r})
            if len(arch) < cfg.max_layers:
                for dest in reversed(range(len(arch) + 1)):
                    add(
                        'layer',
                        arch[:dest] + ((term,),) + arch[dest:],
                        theta[:dest] + (np.zeros(1),) + theta[dest:],
                        val,
                        {dest},
                    )

        for k in pool:
            pool[k].sort(key=lambda q: -q[0])
        out = []
        order = ('add', 'layer', 'swap', 'bound', 'flip', 'shorter', 'drop', 'move')
        for ix in range(cfg.structure_limit):
            for k in order:
                if ix < len(pool[k]):
                    _, (a, pars), t_layers = pool[k][ix]
                    out.append((a, tuple(np.array(row, dtype=np.float64) for row in pars), k, t_layers))
                    if len(out) >= cfg.structure_limit:
                        break
            if len(out) >= cfg.structure_limit:
                break

        seen_out = {(a, tuple(tuple(t) for t in p)) for a, p, _, _ in out}
        seen_out.add((arch, tuple(tuple(t) for t in theta)))
        for r in range(len(arch) - 1):
            na = arch[:r] + (arch[r + 1], arch[r]) + arch[r + 2 :]
            nt = tuple(v.copy() for v in (theta[:r] + (theta[r + 1], theta[r]) + theta[r + 2 :]))
            key = (na, tuple(tuple(t) for t in nt))
            if key not in seen_out:
                seen_out.add(key)
                out.append((na, nt, 'swap_layer', (r, r + 1)))
        if len(arch) >= 3:
            for r in range(len(arch) - 1):
                for i in range(len(arch[r])):
                    for j in range(len(arch[r + 1])):
                        l1, l2 = list(arch[r]), list(arch[r + 1])
                        t1, t2 = theta[r].copy(), theta[r + 1].copy()
                        l1[i], l2[j] = l2[j], l1[i]
                        t1[i], t2[j] = t2[j], t1[i]
                        p1 = sorted(range(len(l1)), key=lambda k: l1[k])
                        p2 = sorted(range(len(l2)), key=lambda k: l2[k])
                        na = arch[:r] + (tuple(l1[k] for k in p1), tuple(l2[k] for k in p2)) + arch[r + 2 :]
                        nt = theta[:r] + (np.array([t1[k] for k in p1]), np.array([t2[k] for k in p2])) + theta[r + 2 :]
                        key = (na, tuple(tuple(t) for t in nt))
                        if key not in seen_out:
                            seen_out.add(key)
                            out.append((na, nt, 'xswap', (r, r + 1)))
        return out


def trim_zero_rules(arch: tuple, theta: tuple) -> tuple[tuple, tuple]:
    """Prune rules whose penalty weight is numerically zero (Section II-E)."""
    layers, weights = [], []
    for layer, vals in zip(arch, theta):
        keep = np.flatnonzero(np.abs(vals) > 1e-12)
        if len(keep):
            layers.append(tuple(layer[i] for i in keep))
            weights.append(vals[keep])
    return tuple(layers), tuple(weights)


def optimize_utility_lbfgs(flat, beta, sc, batch: ChoiceBatch, l2, maxiter: int, leaves=None):
    """Update utility coefficients beta via L-BFGS-B on exact Eq. (22) gradient."""
    y, w, sizes = batch.y, batch.w, batch.n
    shape = y.shape
    if leaves is None:
        leaves = compile_leaves(sc, sizes)
    l2_is_arr = isinstance(l2, np.ndarray)

    def eval_fn(vec):
        z = (flat @ vec).reshape(shape)
        base_loss, _, neg_g = loss_and_neg_grad_leaves(z, leaves, sizes, y, w)
        if l2_is_arr:
            loss = base_loss + 0.5 * float(np.sum(l2 * vec * vec))
            grad = -(flat.T @ neg_g.ravel()) + l2 * vec
        else:
            loss = base_loss + 0.5 * l2 * float(vec.dot(vec))
            grad = -(flat.T @ neg_g.ravel()) + l2 * vec
        return float(loss), np.ascontiguousarray(grad, dtype=np.float64)

    res = minimize(
        eval_fn,
        beta.copy(),
        method='L-BFGS-B',
        jac=True,
        options={'maxiter': maxiter, 'ftol': 1e-10, 'gtol': 1e-6, 'maxls': 25, 'maxcor': 10},
    )
    new_beta = res.x
    z = (flat @ new_beta).reshape(shape)
    base_loss, p, neg_g = loss_and_neg_grad_leaves(z, leaves, sizes, y, w)
    return new_beta, z, p, neg_g, float(base_loss), int(res.nit)


def train_hscn(
    train_batch: ChoiceBatch,
    val_batch: ChoiceBatch | None = None,
    config: HSCNConfig = HSCNConfig(),
    initial_rules: tuple[tuple, tuple] | None = None,
) -> tuple[HSCN, list[dict], int]:
    """Train an HSCN model from single-choice logs (Algorithm 1).

    Args:
        train_batch: Training ``ChoiceBatch`` (validated).
        val_batch: Optional validation ``ChoiceBatch`` used to pick the checkpoint
            with minimum validation half-Brier score. If ``None``, returns the final model.
        config: ``HSCNConfig`` controlling search depth, regularization, and rounds.
        initial_rules: Optional prior rule initialization ``(arch, theta)`` where ``arch``
            is a tuple of priority layers (tuples of rules) and ``theta`` is a tuple of
            1D numpy arrays of signed penalty weights (Eq. 4).

    Returns:
        Tuple ``(best_model, logs, best_round)``.
    """
    train_batch.validate()
    if val_batch is not None:
        val_batch.validate()

    tick = _clock()
    cp = config
    if initial_rules is None:
        arch, theta = (), ()
    else:
        arch = tuple(tuple(layer) for layer in initial_rules[0])
        theta = tuple(np.asarray(v, dtype=np.float64).copy() for v in initial_rules[1])

    mapping = SplineFeatureMap.fit(train_batch, cp.knots)
    base = mapping.transform(train_batch)
    lib = RuleLibrary(train_batch, cp, arch)
    utility = ()
    scales = np.array([], dtype=np.float64)
    phi = build_utility_design(train_batch, base, utility, scales)
    n_base = phi.shape[2]
    beta = np.zeros(n_base, dtype=np.float64)
    l2_vec = np.full(n_base, cp.l2_spline, dtype=np.float64)
    sc = layer_scores(train_batch.x, arch, theta)
    leaves = compile_leaves(sc, train_batch.n)

    flat = np.ascontiguousarray(phi.reshape(-1, len(beta)))
    if cp.lock != 'U' and initial_rules is None and cp.init_iter > 0:
        beta, z, p, neg_g, loss, _ = optimize_utility_lbfgs(
            flat, beta, sc, train_batch, l2_vec, maxiter=cp.init_iter, leaves=leaves
        )
    else:
        z = np.zeros(train_batch.y.shape, dtype=np.float64)
        loss, p, neg_g = loss_and_neg_grad_leaves(z, leaves, train_batch.n, train_batch.y, train_batch.w)

    elapsed = _clock() - tick
    logs = []
    best_val, best_round, best_model = np.inf, -1, None
    wsum = float(train_batch.w.sum())

    def record_step(round_no, dt, evaluate, eligible, **stats):
        nonlocal best_val, best_round, best_model
        m = HSCN(mapping, arch, theta, utility, scales.copy(), beta.copy())
        row = {
            'round': round_no,
            'train_brier': float(loss),
            'sec': float(dt),
            'total_sec': float(elapsed),
            'eligible': int(eligible),
            'num_rules': sum(map(len, arch)),
            'num_layers': len(arch),
            'num_ux': len(utility),
            'layers': json.dumps(
                [
                    [(describe_rule(c, train_batch.names), round(float(v), 6)) for c, v in zip(layer, co)]
                    for layer, co in zip(arch, theta)
                ],
                ensure_ascii=False,
            ),
            **stats,
        }
        if evaluate and val_batch is not None:
            pv = m.predict_proba(val_batch)
            met = summary_metrics(val_batch, pv)
            row.update(val_brier=met['brier'], val_hit=met['hit'])
            if eligible and met['brier'] < best_val - 1e-12:
                best_val = met['brier']
                best_model = m
                best_round = round_no
        logs.append(row)

    record_step(0, elapsed, val_batch is not None, (not cp.keep_final and 0 in cp.snapshots), edit='initial')

    for it in range(1, cp.rounds + 1):
        tic = _clock()
        prev_loss = loss
        old_struct = (arch, utility)
        do_search = (
            cp.max_layers > 0
            and not cp.lock
            and (it <= cp.dense_until or (it - cp.dense_until) % cp.every == 0)
        )

        # Step 1: Priority-layer structure neighborhood and exact closed-form ray search (Eqs. 16-21)
        structures = [(arch, theta, 'retain', None)]
        if do_search:
            resid = (train_batch.y - p) * train_batch.w[:, None]
            h_unit = train_batch.valid.astype(np.float64) * train_batch.w[:, None]
            reg_p = 0.02 * wsum
            un, jp = lib.screen_gain(resid, h_unit, reg=reg_p, refine_top=10)
            prop, fp_cnt = [], {}
            for c, val in sorted(un[:10] + jp[:28], key=lambda t: -t[1]):
                fp = tuple(sorted(lit[0] for lit in c))
                if fp_cnt.get(fp, 0) < 2:
                    fp_cnt[fp] = fp_cnt.get(fp, 0) + 1
                    prop.append((c, val))
                if len(prop) >= 16:
                    break
            structures += lib.neighborhood(arch, theta, prop, resid, h_unit, reg_p)

        segs = 0
        paths = 0
        chosen, minimum, chosen_path = None, np.inf, 'origin'
        ez = precompute_ez(z, train_batch.n)
        for a, co, edit, t_layers in structures:
            if cp.lock == 'U' or len(a) == 0:
                sc_a = layer_scores(train_batch.x, a, co)
                pa = predict(z, sc_a, train_batch.n, False)[0]
                la = objective(pa, train_batch.y, train_batch.w)
                ar, th, kind = a, co, 'fixed'
            else:
                codes = tuple(lib.codes(layer) for layer in a)
                sup = tuple(lib.support(layer) for layer in a)
                res = best_layer_step(
                    codes,
                    co,
                    z,
                    train_batch.n,
                    train_batch.y,
                    train_batch.w,
                    cp.direction_mode,
                    ez=ez,
                    support_cache=sup,
                    target_layers=t_layers,
                )
                segs += res.nseg
                paths += res.npath
                la = res.loss
                ar, th = (a, res.theta) if cp.lock else trim_zero_rules(a, res.theta)
                kind = res.kind
            cnt = structure_complexity(ar)
            pen = cp.lambda_r * cnt[1] if not cp.lock else 0.0
            eff_la = la + pen
            if eff_la < minimum - 1e-12 or (abs(eff_la - minimum) <= 1e-12 and (chosen is None or cnt < chosen[3])):
                chosen = (ar, th, edit, cnt)
                minimum = eff_la
                chosen_path = kind

        arch, theta, edit, _ = chosen
        if len(lib.code_maps) > 128:
            lib.code_maps = {a: lib.codes(a) for a in arch}
            lib.support_maps = {a: lib.support(a) for a in arch}
        sc = layer_scores(train_batch.x, arch, theta)
        leaves = compile_leaves(sc, train_batch.n)
        before, p, neg_g = loss_and_neg_grad_leaves(z, leaves, train_batch.n, train_batch.y, train_batch.w)

        # Step 2: Screen utility conjunctions along exact Eq. (13)/(15) negative utility gradient
        if len(utility) < cp.max_and and (it >= cp.ux_start or cp.max_layers == 0):
            g_util = neg_g * wsum
            h_curv = np.maximum(1e-3, p * (1.0 - p) * (0.25 + np.abs(train_batch.y - p))) * train_batch.w[:, None]
            _, jp_u = lib.screen_gain(g_util, h_curv, reg=cp.l2_conj * wsum, refine_top=6)
            added = 0
            used_fp = set()
            for cand, _ in jp_u:
                if cand in utility:
                    continue
                fp = tuple(sorted(lit[0] for lit in cand))
                if added > 0 and fp in used_fp:
                    continue
                utility = utility + (cand,)
                used_fp.add(fp)
                col = (lib.truth(cand) & train_batch.valid).astype(np.float64)[:, :, None]
                scales = np.r_[scales, 1.0]
                phi = np.concatenate((phi, col), axis=2)
                beta = np.r_[beta, 0.0]
                l2_vec = np.r_[l2_vec, cp.l2_conj]
                added += 1
                if added >= cp.add_per or len(utility) >= cp.max_and:
                    break
            if added:
                flat = np.ascontiguousarray(phi.reshape(-1, len(beta)))

        # Step 3: Sensitivity-weighted L-BFGS-B utility update on cached leaves (Eq. 22)
        n_inner = cp.final_iter if it == cp.rounds else cp.inner_iter
        beta, z, p, neg_g, loss, u_iters = optimize_utility_lbfgs(
            flat, beta, sc, train_batch, l2_vec, maxiter=n_inner, leaves=leaves
        )

        dt = _clock() - tic
        elapsed += dt
        can_stop = it >= (cp.ux_start if cp.max_and > 0 else 1)
        converged = (
            can_stop
            and (do_search or cp.lock != '' or cp.max_layers == 0)
            and (arch, utility) == old_struct
            and abs(prev_loss - loss) < cp.tolerance
        )
        is_final = (it == cp.rounds) or converged
        eligible = is_final or (not cp.keep_final and it in cp.snapshots)
        record_step(
            it,
            dt,
            eligible and (val_batch is not None),
            eligible,
            edit=edit,
            path=chosen_path,
            n_structures=len(structures),
            segments=segs,
            paths=paths,
            priority_brier=float(before),
            util_iters=u_iters,
        )
        if is_final:
            break

    if best_model is None:
        best_model = HSCN(mapping, arch, theta, utility, scales.copy(), beta.copy())
        best_round = logs[-1]['round']
    return best_model, logs, best_round
