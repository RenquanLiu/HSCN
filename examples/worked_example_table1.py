"""Reproduce the 6-stack illustrative example from Table I and Fig. 3 of the paper.

Verifies:
1. Priority-layer penalty scores c_{1i}, c_{2i} (Table I).
2. Exact marginal choice probabilities p = (0.525, 0.175, 0.228, 0.057, 0.015, 0.000) (Fig. 3).
3. Cross-tier sensitivity decoupling: K_{12} = 0.13125, K_{13} = K_{14} = K_{15} = 0 (Eq. 13).
4. Dynamic candidate removal of s1: p_2 increases from 0.175 to 0.700 while p_3, p_4, p_5
   remain unchanged, contrasting with an IIA Softmax baseline (Eq. 14).
5. Machine-precision agreement across compiled recursion, pure-NumPy recursion, and
   direct shifted-grid integration on [0, 1).
"""
from __future__ import annotations

import numpy as np

from hscn.exact import predict
from hscn.model import layer_scores, literal, rule
from hscn.symbolic import shifted_grid_integrate, standalone_infer


def main() -> None:
    # Features per stack: (h, M_p, w, g, q, d) from Table I
    names = ('h', 'M_p', 'w', 'g', 'q', 'd')
    x = np.array(
        [[
            [3.0, 0.0, -1.0,  3.0, 6.0,  80.0],  # s1
            [3.0, 0.0,  0.5,  3.5, 7.0, 260.0],  # s2
            [4.0, 1.0, -2.0, -1.0, 2.0,  60.0],  # s3
            [4.0, 1.0,  1.0, -0.5, 3.0, 260.0],  # s4
            [2.0, 0.0,  4.5,  1.5, 6.0,  80.0],  # s5
            [4.0, 1.0,  5.0,  1.0, 1.0, 150.0],  # s6
        ]],
        dtype=np.float64,
    )
    sizes = np.array([6], dtype=np.int64)
    exp_u = np.array([[3.0, 1.0, 4.0, 1.0, 3.0, 2.0]], dtype=np.float64)
    u = np.log(exp_u)

    # Tier 1 & Tier 2 rules from Section II-B2
    arch = (
        (
            rule(literal(2, 3.0, True), literal(3, 0.0, True)),   # R1a: w > 3.0 AND g > 0.0
            rule(literal(0, 3.5, True), literal(1, 0.5, True)),   # R1b: h >= 4  AND M_p = 1
        ),
        (
            rule(literal(0, 2.5, True), literal(3, 2.0, True)),   # R2a: h >= 3  AND g > 2.0
            rule(literal(4, 5.5, True)),                          # R2b: q >= 6
        ),
    )
    theta = (np.array([0.9, 0.7]), np.array([1.0, 0.6]))

    sc = layer_scores(x, arch, theta)
    p, k, marg = predict(u, sc, sizes, detail=True)

    print('=== Table I Priority Scores ===')
    print('Tier 1 c_{1i}:', np.round(sc[0, 0], 4))
    print('Tier 2 c_{2i}:', np.round(sc[1, 0], 4))

    print('\n=== Fig. 3 Exact Choice Probabilities & Cross-Sensitivities ===')
    print('p(A):          ', np.round(p[0], 6))
    print('m(A):          ', np.round(marg[0], 6))
    print(f'K_12 = {k[0, 0, 1]:.5f}, K_13 = {k[0, 0, 2]:.5f}, K_14 = {k[0, 0, 3]:.5f}, K_15 = {k[0, 0, 4]:.5f}')

    np.testing.assert_allclose(p[0], [0.525, 0.175, 0.228, 0.057, 0.015, 0.0], atol=1e-14)
    np.testing.assert_allclose(k[0, 0, 1], 0.13125, atol=1e-14)
    np.testing.assert_allclose(k[0, 0, 2:6], 0.0, atol=1e-14)

    # Dynamic removal of s1 (A \ {s1})
    p_del, _, _ = predict(u[:, 1:], sc[:, :, 1:], np.array([5], dtype=np.int64), detail=True)
    iia_del = p[0, 1:] / (1.0 - p[0, 0])

    print('\n=== Dynamic Removal of s1 (Eq. 14) ===')
    print('HSCN p(A \\ {s1}) [s2..s6]:', np.round(p_del[0], 6))
    print('IIA  p(A \\ {s1}) [s2..s6]:', np.round(iia_del, 6))
    np.testing.assert_allclose(p_del[0], [0.700, 0.228, 0.057, 0.015, 0.0], atol=1e-14)

    # Cross-check against pure-NumPy standalone recursion and direct shifted-grid integration
    # Encode the exact utilities via a single identity feature column for standalone_infer
    x_ext = np.concatenate([x, u[:, :, None]], axis=2)
    u_min, u_max = float(u.min()), float(u.max())
    symbolic_dict = {
        'names': list(names) + ['u_direct'],
        'lo': [0.0] * len(names) + [u_min],
        'hi': [1.0] * len(names) + [u_max],
        'arch': [[[[j, h, b] for j, h, b in conj] for conj in layer] for layer in arch],
        'theta': [v.tolist() for v in theta],
        'terms': [[len(names), 1, 0.0]],
        'coeff': [u_max - u_min],
        'ux': [],
        'interaction': [],
    }
    p_np, k_np, _ = standalone_infer(symbolic_dict, x_ext, sizes)
    p_int, k_int = shifted_grid_integrate(symbolic_dict, x_ext, sizes)
    np.testing.assert_allclose(p_np, p, atol=1e-14)
    np.testing.assert_allclose(k_np, k, atol=1e-14)
    np.testing.assert_allclose(p_int, p, atol=1e-14)
    np.testing.assert_allclose(k_int, k, atol=1e-14)
    print('\nAll Table I, Fig. 3, and Eq. (8)/(12)/(13)/(14) checks passed.')


if __name__ == '__main__':
    main()
