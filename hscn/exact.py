"""Exact HSCN nested surviving-set inference and closed-form piecewise-affine tuning.

Implements:
- Sampling-free exact nested surviving-set recursion (Eqs. 8-12)
- Exact cross-sensitivity matrix K_ij = -dp_i/du_j (Eq. 13)
- Precompiled terminal surviving-set distribution {(B, pi_B)} and utility gradient (Eqs. 13, 15, 22)
- Same-layer joint weight-update directions and exact piecewise-affine ray search (Eqs. 16-20)
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _forward(z, scores, sizes, detail):
    n, m = z.shape
    levels = scores.shape[0]
    p = np.zeros_like(z)
    k = np.zeros((n, m, m)) if detail else np.empty((0, 0, 0))
    marg = np.zeros_like(z) if detail else np.empty((0, 0))
    cap = levels * m + 4
    masks = np.empty(cap, np.int64)
    weights = np.empty(cap)
    next_r = np.empty(cap, np.int64)
    order = np.empty(m, np.int64)
    q = np.empty(m)
    for a in range(n):
        h = sizes[a]
        masks[0] = (1 << h) - 1
        weights[0] = 1.0
        next_r[0] = 0
        top = 1
        while top:
            top -= 1
            bits = masks[top]
            prob = weights[top]
            r = next_r[top]
            if (bits & (bits - 1)) == 0:
                for j in range(h):
                    if bits & (1 << j):
                        p[a, j] += prob
                        if detail:
                            marg[a, j] += prob
                            k[a, j, j] += prob
                        break
            elif r == levels:
                umax = -np.inf
                count = 0
                for j in range(h):
                    if bits & (1 << j):
                        order[count] = j
                        count += 1
                        umax = max(umax, z[a, j])
                tot = 0.0
                for j in range(count):
                    e = np.exp(z[a, order[j]] - umax)
                    q[j] = e
                    tot += e
                inv = 1.0 / tot
                for j in range(count):
                    i = order[j]
                    share = prob * q[j] * inv
                    p[a, i] += share
                    if detail:
                        marg[a, i] += prob
                        mult = share * inv
                        for b in range(count):
                            k[a, i, order[b]] += mult * q[b]
            else:
                count = 0
                for j in range(h):
                    if bits & (1 << j):
                        b = count
                        while b > 0 and scores[r, a, order[b - 1]] > scores[r, a, j]:
                            order[b] = order[b - 1]
                            b -= 1
                        order[b] = j
                        count += 1
                least = scores[r, a, order[0]]
                prev = 0.0
                keep = 0
                for j in range(count):
                    keep |= 1 << order[j]
                    gap = 1.0 if j == count - 1 else min(1.0, scores[r, a, order[j + 1]] - least)
                    if gap > prev:
                        masks[top] = keep
                        weights[top] = prob * (gap - prev)
                        next_r[top] = r + 1
                        top += 1
                        prev = gap
                    if gap >= 1.0:
                        break
    return p, k, marg


def predict(z: np.ndarray, scores: np.ndarray, sizes: np.ndarray, detail: bool = True):
    """Run exact nested surviving-set recursion (Eqs. 9-13).

    Args:
        z: Utility matrix of shape ``(N, M)``.
        scores: Priority-layer penalty tensor of shape ``(L - 1, N, M)``.
        sizes: Active candidate counts of shape ``(N,)`` (supports ``M < 63``).
        detail: If True, also return cross-sensitivity tensor ``K`` and marginal
            survival probabilities ``m``.

    Returns:
        Tuple ``(p, K, m)``. For ``i != j``, ``K[n, i, j] = -dp_i/du_j`` (Eq. 13);
        the diagonal stores ``sum_B pi_B (q_i^B)^2`` so that ``dp_i/du_i = p_i - K_{ii}``.
    """
    assert z.ndim == 2 and scores.shape[1:] == z.shape and z.shape[1] < 63
    return _forward(
        np.ascontiguousarray(z, dtype=np.float64),
        np.ascontiguousarray(scores, dtype=np.float64),
        np.ascontiguousarray(sizes, dtype=np.int64),
        detail,
    )


@njit(cache=True, nogil=True)
def precompute_ez(z, sizes):
    """Precompute row-shifted exp(z - row_max) for fixed-utility priority search."""
    n, m = z.shape
    ez = np.zeros_like(z)
    for a in range(n):
        h = sizes[a]
        umax = z[a, 0]
        for j in range(1, h):
            if z[a, j] > umax:
                umax = z[a, j]
        for j in range(h):
            ez[a, j] = np.exp(z[a, j] - umax)
    return ez


@njit(cache=True, nogil=True)
def _compile_leaves(scores, sizes, stop_level):
    """Compile exact merged surviving-set distribution {(B, pi_B)} entering ``stop_level``."""
    levels, n, m = scores.shape
    if stop_level <= 0:
        ptr = np.arange(n + 1, dtype=np.int64)
        bits = np.empty(n, np.int64)
        probs = np.ones(n, np.float64)
        for a in range(n):
            bits[a] = (1 << sizes[a]) - 1
        return ptr, bits, probs

    cap_stack = stop_level * m + 4
    masks = np.empty(cap_stack, np.int64)
    weights = np.empty(cap_stack, np.float64)
    next_r = np.empty(cap_stack, np.int64)
    order = np.empty(m, np.int64)

    out_cap = max(64, n * 4)
    out_bits = np.empty(out_cap, np.int64)
    out_probs = np.empty(out_cap, np.float64)
    ptr = np.empty(n + 1, np.int64)
    ptr[0] = 0
    total = 0

    for a in range(n):
        h = sizes[a]
        masks[0] = (1 << h) - 1
        weights[0] = 1.0
        next_r[0] = 0
        top = 1
        start = total
        while top:
            top -= 1
            bmask = masks[top]
            prob = weights[top]
            r = next_r[top]
            if (bmask & (bmask - 1)) == 0 or r == stop_level:
                merged = False
                for idx in range(start, total):
                    if out_bits[idx] == bmask:
                        out_probs[idx] += prob
                        merged = True
                        break
                if not merged:
                    if total >= out_cap:
                        new_cap = out_cap * 2
                        nb = np.empty(new_cap, np.int64)
                        np_ = np.empty(new_cap, np.float64)
                        nb[:out_cap] = out_bits
                        np_[:out_cap] = out_probs
                        out_bits = nb
                        out_probs = np_
                        out_cap = new_cap
                    out_bits[total] = bmask
                    out_probs[total] = prob
                    total += 1
            else:
                count = 0
                for j in range(h):
                    if bmask & (1 << j):
                        sj = scores[r, a, j]
                        b = count
                        while b > 0 and scores[r, a, order[b - 1]] > sj:
                            order[b] = order[b - 1]
                            b -= 1
                        order[b] = j
                        count += 1
                least = scores[r, a, order[0]]
                prev = 0.0
                keep = 0
                for j in range(count):
                    keep |= 1 << order[j]
                    gap = 1.0 if j == count - 1 else min(1.0, scores[r, a, order[j + 1]] - least)
                    if gap > prev:
                        masks[top] = keep
                        weights[top] = prob * (gap - prev)
                        next_r[top] = r + 1
                        top += 1
                        prev = gap
                    if gap >= 1.0:
                        break
        ptr[a + 1] = total

    return ptr, out_bits[:total].copy(), out_probs[:total].copy()


def compile_leaves(scores: np.ndarray, sizes: np.ndarray, stop_level: int | None = None):
    """Return packed terminal (or intermediate) surviving-set distribution ``(ptr, bits, probs)``."""
    sc = np.ascontiguousarray(scores, dtype=np.float64)
    sl = sc.shape[0] if stop_level is None else int(stop_level)
    return _compile_leaves(sc, np.ascontiguousarray(sizes, dtype=np.int64), sl)


@njit(cache=True, nogil=True)
def _loss_and_neg_grad_leaves(z, ptr, leaf_bits, leaf_probs, sizes, y, w):
    """Exact weighted half-Brier loss (Eq. 15) and negative utility gradient (Eqs. 13, 22)."""
    n, m = z.shape
    p = np.zeros_like(z)
    ng = np.zeros_like(z)
    wsum = 0.0
    for a in range(n):
        wsum += w[a]

    ez = np.empty(m, np.float64)
    idx_buf = np.empty(m, np.int64)
    q_buf = np.empty(m, np.float64)
    loss = 0.0

    for a in range(n):
        h = sizes[a]
        s0 = ptr[a]
        s1 = ptr[a + 1]
        umax = z[a, 0]
        for j in range(1, h):
            if z[a, j] > umax:
                umax = z[a, j]
        for j in range(h):
            ez[j] = np.exp(z[a, j] - umax)

        for k in range(s0, s1):
            bits = leaf_bits[k]
            prob = leaf_probs[k]
            if (bits & (bits - 1)) == 0:
                for j in range(h):
                    if bits & (1 << j):
                        p[a, j] += prob
                        break
            else:
                tot = 0.0
                count = 0
                for j in range(h):
                    if bits & (1 << j):
                        idx_buf[count] = j
                        count += 1
                        tot += ez[j]
                if tot > 1e-200:
                    inv = prob / tot
                    for j in range(count):
                        i = idx_buf[j]
                        p[a, i] += ez[i] * inv
                else:
                    lmax = -np.inf
                    for j in range(count):
                        v = z[a, idx_buf[j]]
                        if v > lmax:
                            lmax = v
                    ltot = 0.0
                    for j in range(count):
                        e = np.exp(z[a, idx_buf[j]] - lmax)
                        q_buf[j] = e
                        ltot += e
                    inv = prob / ltot
                    for j in range(count):
                        p[a, idx_buf[j]] += q_buf[j] * inv

        term = 1.0
        for j in range(h):
            term += p[a, j] * (p[a, j] - 2.0 * y[a, j])
        loss += term * w[a]

        scale = w[a] / wsum
        for k in range(s0, s1):
            bits = leaf_bits[k]
            if (bits & (bits - 1)) == 0:
                continue
            prob = leaf_probs[k]
            tot = 0.0
            count = 0
            for j in range(h):
                if bits & (1 << j):
                    idx_buf[count] = j
                    count += 1
                    tot += ez[j]
            if tot > 1e-200:
                inv = 1.0 / tot
                dot = 0.0
                for j in range(count):
                    i = idx_buf[j]
                    qi = ez[i] * inv
                    q_buf[j] = qi
                    dot += qi * (y[a, i] - p[a, i])
            else:
                lmax = -np.inf
                for j in range(count):
                    v = z[a, idx_buf[j]]
                    if v > lmax:
                        lmax = v
                ltot = 0.0
                for j in range(count):
                    e = np.exp(z[a, idx_buf[j]] - lmax)
                    q_buf[j] = e
                    ltot += e
                inv = 1.0 / ltot
                dot = 0.0
                for j in range(count):
                    i = idx_buf[j]
                    qi = q_buf[j] * inv
                    q_buf[j] = qi
                    dot += qi * (y[a, i] - p[a, i])
            mult = scale * prob
            for j in range(count):
                i = idx_buf[j]
                ng[a, i] += mult * q_buf[j] * ((y[a, i] - p[a, i]) - dot)

    return 0.5 * loss / wsum, p, ng


def loss_and_neg_grad_leaves(z, leaves, sizes, y, w):
    """Evaluate exact half-Brier loss, choice probabilities, and negative gradient wrt z."""
    ptr, bits, probs = leaves
    return _loss_and_neg_grad_leaves(
        np.ascontiguousarray(z, dtype=np.float64),
        ptr,
        bits,
        probs,
        np.ascontiguousarray(sizes, dtype=np.int64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(w, dtype=np.float64),
    )


def loss_and_neg_grad_z(z, scores, sizes, y, w):
    """Convenience wrapper compiling leaves on the fly."""
    leaves = compile_leaves(scores, sizes)
    return loss_and_neg_grad_leaves(z, leaves, sizes, y, w)


def negative_gradient_mean(y, w, p, k):
    """Negative gradient of weighted mean half-Brier loss wrt utility logits (Eqs. 13, 22)."""
    residual = y - p
    return (p * residual - np.einsum('nij,nj->ni', k, residual)) * (w[:, None] / w.sum())


@njit(cache=True, nogil=True)
def objective(p, y, w):
    """Weighted mean half-Brier loss (Eq. 15)."""
    ans = 0.0
    denom = 0.0
    for a in range(p.shape[0]):
        term = 1.0
        for b in range(p.shape[1]):
            term += p[a, b] * (p[a, b] - 2.0 * y[a, b])
        ans += term * w[a]
        denom += w[a]
    return 0.5 * ans / denom


@njit(cache=True, nogil=True)
def bitcode(f):
    """Pack binary rule activations of one layer into integer state codes."""
    n, m, h = f.shape
    code = np.zeros((n, m), np.int32)
    for a in range(n):
        for i in range(m):
            for j in range(h):
                if f[a, i, j]:
                    code[a, i] |= 1 << j
    return code


@njit(cache=True, nogil=True)
def single_layer_support(code, sizes, width):
    """Collect observed rule-truth states, co-occurring pairs, and per-task code bitmasks."""
    n = len(sizes)
    n_states = 1 << width
    obs = np.zeros(n_states, np.bool_)
    pairs = np.zeros((n_states, n_states), np.bool_)
    row_mask = np.zeros(n, np.int32)
    for a in range(n):
        h = sizes[a]
        rm = 0
        for i in range(h):
            val = code[a, i]
            obs[val] = True
            rm |= 1 << val
            for j in range(i):
                other = code[a, j]
                if val != other:
                    if val < other:
                        pairs[val, other] = True
                    else:
                        pairs[other, val] = True
        row_mask[a] = rm
    return obs, pairs, row_mask


@lru_cache(None)
def binary_map(h: int) -> np.ndarray:
    """Truth-table matrix mapping state index ``0..2^h-1`` to binary rule vector."""
    return np.asarray([[(i >> j) & 1 for j in range(h)] for i in range(1 << h)], dtype=float)


def layer_directions_for_layer(obs_r: np.ndarray, h: int, mode: str = 'layer'):
    """Construct signed coordinate directions and same-layer joint directions +/-(1 - 2f) (Eq. 17)."""
    seen = set()
    dirs = []
    for j in range(h):
        for sign in (1, -1):
            v = tuple(sign * int(b == j) for b in range(h))
            if v not in seen:
                seen.add(v)
                dirs.append(v)
    if mode == 'layer':
        for state in np.nonzero(obs_r[: 1 << h])[0]:
            base = tuple(1 - 2 * ((int(state) >> j) & 1) for j in range(h))
            for sign in (1, -1):
                v = tuple(sign * b for b in base)
                if v not in seen:
                    seen.add(v)
                    dirs.append(v)
    return dirs


def layer_directions(obs_list, widths, mode: str = 'layer'):
    """Yield ``(layer_idx, direction)`` pairs across all priority layers."""
    assert mode in ('single', 'layer')
    for r, h in enumerate(widths):
        for v in layer_directions_for_layer(obs_list[r], h, mode):
            yield r, v


def breakpoints(diff: np.ndarray, theta: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Compute sorted non-negative breakpoints along ray theta + t * s (Eq. 18)."""
    v = diff @ direction
    ii = v != 0
    if not ii.any():
        return np.array([0.0])
    t = (np.array([-1.0, 0.0, 1.0]) - (diff[ii] @ theta)[:, None]) / v[ii, None]
    return np.unique(np.r_[0.0, t[t > 0.0]])


@njit(cache=True, nogil=True)
def _eval_downstream(z, ez, scores, a, h, start_r, init_bits, out_p, masks, weights, next_r, order, q):
    """Exact Eq. (12) downstream probability vector p^{(start_r)}(init_bits) for task a."""
    levels = scores.shape[0]
    for j in range(h):
        out_p[j] = 0.0
    if (init_bits & (init_bits - 1)) == 0:
        for j in range(h):
            if init_bits & (1 << j):
                out_p[j] = 1.0
                return
    if start_r == levels:
        tot = 0.0
        count = 0
        for j in range(h):
            if init_bits & (1 << j):
                order[count] = j
                count += 1
                tot += ez[a, j]
        if tot > 1e-200:
            inv = 1.0 / tot
            for j in range(count):
                i = order[j]
                out_p[i] = ez[a, i] * inv
        else:
            umax = -np.inf
            for j in range(count):
                v = z[a, order[j]]
                if v > umax:
                    umax = v
            ltot = 0.0
            for j in range(count):
                e = np.exp(z[a, order[j]] - umax)
                q[j] = e
                ltot += e
            inv = 1.0 / ltot
            for j in range(count):
                out_p[order[j]] = q[j] * inv
        return

    masks[0] = init_bits
    weights[0] = 1.0
    next_r[0] = start_r
    top = 1
    while top:
        top -= 1
        bits = masks[top]
        prob = weights[top]
        r = next_r[top]
        if (bits & (bits - 1)) == 0:
            for j in range(h):
                if bits & (1 << j):
                    out_p[j] += prob
                    break
        elif r == levels:
            tot = 0.0
            count = 0
            for j in range(h):
                if bits & (1 << j):
                    order[count] = j
                    count += 1
                    tot += ez[a, j]
            if tot > 1e-200:
                inv = prob / tot
                for j in range(count):
                    i = order[j]
                    out_p[i] += ez[a, i] * inv
            else:
                umax = -np.inf
                for j in range(count):
                    v = z[a, order[j]]
                    if v > umax:
                        umax = v
                ltot = 0.0
                for j in range(count):
                    e = np.exp(z[a, order[j]] - umax)
                    q[j] = e
                    ltot += e
                inv = prob / ltot
                for j in range(count):
                    out_p[order[j]] += q[j] * inv
        else:
            count = 0
            for j in range(h):
                if bits & (1 << j):
                    sj = scores[r, a, j]
                    b = count
                    while b > 0 and scores[r, a, order[b - 1]] > sj:
                        order[b] = order[b - 1]
                        b -= 1
                    order[b] = j
                    count += 1
            least = scores[r, a, order[0]]
            prev = 0.0
            keep = 0
            for j in range(count):
                keep |= 1 << order[j]
                gap = 1.0 if j == count - 1 else min(1.0, scores[r, a, order[j + 1]] - least)
                if gap > prev:
                    masks[top] = keep
                    weights[top] = prob * (gap - prev)
                    next_r[top] = r + 1
                    top += 1
                    prev = gap
                if gap >= 1.0:
                    break


@njit(cache=True, nogil=True)
def _eval_layer_all_rays(
    z, ez, scores0, sizes, r_ov, codes_r, row_mask,
    in_ptr, in_bits, in_probs,
    all_look, ray_ptr, p0, y, w, n_states,
):
    """Exact row-outer evaluation of all rays and breakpoints for layer r_ov (Eqs. 12, 18-20)."""
    n, m = z.shape
    levels = scores0.shape[0]
    n_rays = len(ray_ptr) - 1
    total_steps = all_look.shape[0]

    use_mask_skip = n_states <= 8
    n_masks = (1 << n_states) if use_mask_skip else 1
    step_mask_changed = np.ones((total_steps, n_masks), np.bool_)
    if use_mask_skip:
        for ray in range(n_rays):
            s0 = ray_ptr[ray]
            s1 = ray_ptr[ray + 1]
            for st in range(s0 + 1, s1):
                prev_row = all_look[st - 1]
                cur_row = all_look[st]
                for mk in range(n_masks):
                    if (mk & (mk - 1)) == 0:
                        step_mask_changed[st, mk] = False
                        continue
                    if r_ov == 0:
                        mn_p = 1e300
                        mn_c = 1e300
                        for c in range(n_states):
                            if mk & (1 << c):
                                if prev_row[c] < mn_p:
                                    mn_p = prev_row[c]
                                if cur_row[c] < mn_c:
                                    mn_c = cur_row[c]
                        chg = False
                        for c in range(n_states):
                            if mk & (1 << c):
                                gp = prev_row[c] - mn_p
                                if gp > 1.0:
                                    gp = 1.0
                                gc = cur_row[c] - mn_c
                                if gc > 1.0:
                                    gc = 1.0
                                if abs(gp - gc) > 1e-13:
                                    chg = True
                                    break
                        step_mask_changed[st, mk] = chg
                    else:
                        chg = False
                        for c1 in range(n_states):
                            if not (mk & (1 << c1)):
                                continue
                            for c2 in range(c1 + 1, n_states):
                                if not (mk & (1 << c2)):
                                    continue
                                dp = prev_row[c1] - prev_row[c2]
                                if dp > 1.0:
                                    dp = 1.0
                                elif dp < -1.0:
                                    dp = -1.0
                                dc = cur_row[c1] - cur_row[c2]
                                if dc > 1.0:
                                    dc = 1.0
                                elif dc < -1.0:
                                    dc = -1.0
                                if abs(dp - dc) > 1e-13:
                                    chg = True
                                    break
                            if chg:
                                break
                        step_mask_changed[st, mk] = chg

    ray_num = np.zeros(total_steps, np.float64)
    ray_den = np.zeros(total_steps, np.float64)

    cap_stack = (levels - r_ov) * m + 4
    masks = np.empty(cap_stack, np.int64)
    weights = np.empty(cap_stack, np.float64)
    next_r = np.empty(cap_stack, np.int64)
    order = np.empty(m, np.int64)
    q = np.empty(m, np.float64)

    cache_cap = 64
    cache_bits = np.empty(cache_cap, np.int64)
    cache_p = np.empty((cache_cap, m), np.float64)
    tmp_p = np.empty(m, np.float64)
    p_prev = np.empty(m, np.float64)
    p_cur = np.empty(m, np.float64)

    code_items = np.empty(n_states, np.int64)
    active_bits = np.empty(n_states, np.int64)
    c_order = np.empty(n_states, np.int64)

    for a in range(n):
        rm = row_mask[a]
        if (rm & (rm - 1)) == 0:
            continue

        h = sizes[a]
        aw = w[a]
        u0 = in_ptr[a]
        u1 = in_ptr[a + 1]

        for c in range(n_states):
            code_items[c] = 0
        for j in range(h):
            code_items[codes_r[a, j]] |= 1 << j

        cache_len = 0

        for ray in range(n_rays):
            s0 = ray_ptr[ray]
            s1 = ray_ptr[ray + 1]
            for j in range(h):
                p_prev[j] = p0[a, j]

            for st in range(s0 + 1, s1):
                if use_mask_skip and not step_mask_changed[st, rm]:
                    continue
                cur_row = all_look[st]
                for j in range(h):
                    p_cur[j] = 0.0

                for u in range(u0, u1):
                    ubits = in_bits[u]
                    uprob = in_probs[u]
                    if (ubits & (ubits - 1)) == 0:
                        for j in range(h):
                            if ubits & (1 << j):
                                p_cur[j] += uprob
                                break
                        continue

                    nc = 0
                    for c in range(n_states):
                        cb = ubits & code_items[c]
                        if cb:
                            sc_c = cur_row[c]
                            pos = nc
                            while pos > 0 and cur_row[c_order[pos - 1]] > sc_c:
                                c_order[pos] = c_order[pos - 1]
                                active_bits[pos] = active_bits[pos - 1]
                                pos -= 1
                            c_order[pos] = c
                            active_bits[pos] = cb
                            nc += 1

                    least = cur_row[c_order[0]]
                    prev_gap = 0.0
                    keep = 0
                    for idx_c in range(nc):
                        keep |= active_bits[idx_c]
                        gap = 1.0 if idx_c == nc - 1 else min(1.0, cur_row[c_order[idx_c + 1]] - least)
                        if gap > prev_gap:
                            w_branch = uprob * (gap - prev_gap)
                            if (keep & (keep - 1)) == 0:
                                for j in range(h):
                                    if keep & (1 << j):
                                        p_cur[j] += w_branch
                                        break
                            else:
                                hit = -1
                                for ci in range(cache_len):
                                    if cache_bits[ci] == keep:
                                        hit = ci
                                        break
                                if hit >= 0:
                                    for j in range(h):
                                        p_cur[j] += w_branch * cache_p[hit, j]
                                else:
                                    if cache_len < cache_cap:
                                        _eval_downstream(
                                            z, ez, scores0, a, h, r_ov + 1, keep,
                                            cache_p[cache_len], masks, weights, next_r, order, q,
                                        )
                                        cache_bits[cache_len] = keep
                                        for j in range(h):
                                            p_cur[j] += w_branch * cache_p[cache_len, j]
                                        cache_len += 1
                                    else:
                                        _eval_downstream(
                                            z, ez, scores0, a, h, r_ov + 1, keep,
                                            tmp_p, masks, weights, next_r, order, q,
                                        )
                                        for j in range(h):
                                            p_cur[j] += w_branch * tmp_p[j]
                            prev_gap = gap
                        if gap >= 1.0:
                            break

                rnum = 0.0
                rden = 0.0
                for j in range(h):
                    d = p_cur[j] - p_prev[j]
                    rnum += d * (y[a, j] - p_prev[j])
                    rden += d * d
                    p_prev[j] = p_cur[j]
                ray_num[st] += aw * rnum
                ray_den[st] += aw * rden

    return ray_num, ray_den


@dataclass
class Step:
    """Result of exact piecewise-affine closed-form weight search."""

    loss: float
    theta: tuple
    kind: str
    nseg: int = 0
    npath: int = 0


def best_layer_step(
    codes_tuple,
    theta,
    z,
    sizes,
    y,
    w,
    mode: str = 'layer',
    ez=None,
    support_cache=None,
    target_layers=None,
) -> Step:
    """Solve exact piecewise-affine closed-form optimal step across candidate rays (Eqs. 17-20)."""
    if not theta:
        p = predict(z, np.empty((0, *z.shape)), sizes, False)[0]
        return Step(objective(p, y, w), (), 'origin')
    widths = tuple(len(v) for v in theta)
    tables = [binary_map(h) for h in widths]
    obs_list, diff, row_masks = [], [], []
    if support_cache is not None:
        for obs_r, diff_r, rm_r in support_cache:
            obs_list.append(obs_r)
            diff.append(diff_r)
            row_masks.append(rm_r)
    else:
        for r, (code_r, h) in enumerate(zip(codes_tuple, widths)):
            obs_r, pairs_r, rm_r = single_layer_support(code_r, sizes, h)
            a, b = np.nonzero(pairs_r)
            table = tables[r]
            diff_r = np.unique(table[a] - table[b], axis=0) if len(a) else np.zeros((0, h))
            obs_list.append(obs_r)
            diff.append(diff_r)
            row_masks.append(rm_r)

    scores0 = np.ascontiguousarray(
        np.stack([(tables[r] @ v)[codes_tuple[r]] for r, v in enumerate(theta)]),
        dtype=np.float64,
    )
    if ez is None:
        ez = precompute_ez(z, sizes)
    p0 = predict(z, scores0, sizes, False)[0]
    l0 = objective(p0, y, w)
    wsum = float(w.sum())
    out = Step(l0, theta, 'origin')

    layer_iter = range(len(widths)) if target_layers is None else target_layers
    for r in layer_iter:
        h = widths[r]
        if len(diff[r]) == 0:
            continue
        dirs = layer_directions_for_layer(obs_list[r], h, mode)
        look_list = []
        poses_list = []
        ray_dirs = []
        ray_ptr = [0]
        for direction in dirs:
            s = np.array(direction, dtype=float)
            ts = breakpoints(diff[r], theta[r], s)
            if len(ts) <= 1:
                continue
            poses = theta[r] + ts[:, None] * s
            look = poses @ tables[r].T
            look_list.append(look)
            poses_list.append(poses)
            ray_dirs.append(s)
            ray_ptr.append(ray_ptr[-1] + len(ts))
        if not look_list:
            continue

        out.npath += len(look_list)
        out.nseg += ray_ptr[-1] - len(look_list)
        all_look = np.ascontiguousarray(np.vstack(look_list), dtype=np.float64)
        ray_ptr_arr = np.asarray(ray_ptr, dtype=np.int64)
        in_ptr, in_bits, in_probs = _compile_leaves(scores0, sizes, r)

        ray_num, ray_den = _eval_layer_all_rays(
            z, ez, scores0, sizes, r, codes_tuple[r], row_masks[r],
            in_ptr, in_bits, in_probs,
            all_look, ray_ptr_arr, p0, y, w, 1 << h,
        )

        for ray_idx in range(len(look_list)):
            s0 = ray_ptr[ray_idx]
            s1 = ray_ptr[ray_idx + 1]
            ls = l0
            for st in range(s0 + 1, s1):
                num = ray_num[st]
                den = ray_den[st]
                frac = min(1.0, max(0.0, num / den)) if den > 0.0 else 0.0
                impr = (frac * (0.5 * frac * den - num)) / wsum
                chg = (0.5 * den - num) / wsum
                cand_loss = ls + impr
                if cand_loss < out.loss - 2e-14:
                    poses = poses_list[ray_idx]
                    k = st - s0
                    pos = poses[k - 1] * (1.0 - frac) + poses[k] * frac
                    out.theta = theta[:r] + (pos,) + theta[r + 1 :]
                    out.loss = float(cand_loss)
                    out.kind = 'single' if np.count_nonzero(ray_dirs[ray_idx]) == 1 else 'layer'
                ls += chg

    return out
