"""Mathematical and numerical verification tests for HSCN."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from hscn import (
    ChoiceBatch,
    HSCNConfig,
    compare_symbolic_fidelity,
    layer_scores,
    literal,
    load_symbolic_model,
    objective,
    predict,
    rule,
    standalone_infer,
    train_hscn,
)
from hscn.exact import best_layer_step, bitcode, loss_and_neg_grad_z
from hscn.symbolic import shifted_grid_integrate


class TestHSCNCore(unittest.TestCase):
    def test_table1_exact_inference_and_non_iia_removal(self):
        x = np.array(
            [[
                [3.0, 0.0, -1.0,  3.0, 6.0,  80.0],
                [3.0, 0.0,  0.5,  3.5, 7.0, 260.0],
                [4.0, 1.0, -2.0, -1.0, 2.0,  60.0],
                [4.0, 1.0,  1.0, -0.5, 3.0, 260.0],
                [2.0, 0.0,  4.5,  1.5, 6.0,  80.0],
                [4.0, 1.0,  5.0,  1.0, 1.0, 150.0],
            ]],
            dtype=np.float64,
        )
        u = np.log(np.array([[3.0, 1.0, 4.0, 1.0, 3.0, 2.0]], dtype=np.float64))
        arch = (
            (
                rule(literal(2, 3.0, True), literal(3, 0.0, True)),
                rule(literal(0, 3.5, True), literal(1, 0.5, True)),
            ),
            (
                rule(literal(0, 2.5, True), literal(3, 2.0, True)),
                rule(literal(4, 5.5, True)),
            ),
        )
        theta = (np.array([0.9, 0.7]), np.array([1.0, 0.6]))
        sc = layer_scores(x, arch, theta)
        sizes = np.array([6], dtype=np.int64)

        p, k, _ = predict(u, sc, sizes, detail=True)
        np.testing.assert_allclose(p[0], [0.525, 0.175, 0.228, 0.057, 0.015, 0.0], atol=1e-14)
        np.testing.assert_allclose(k[0, 0, 1], 0.13125, atol=1e-14)
        np.testing.assert_allclose(k[0, 0, 2:6], 0.0, atol=1e-14)

        p_del, _, _ = predict(u[:, 1:], sc[:, :, 1:], np.array([5], dtype=np.int64), detail=False)
        np.testing.assert_allclose(p_del[0], [0.700, 0.228, 0.057, 0.015, 0.0], atol=1e-14)

    def test_cross_sensitivity_and_utility_gradient_finite_diff(self):
        rng = np.random.default_rng(123)
        n_tasks, m, levels = 4, 6, 3
        z = rng.normal(size=(n_tasks, m))
        sc = rng.uniform(0.0, 1.4, size=(levels, n_tasks, m))
        sizes = np.array([6, 5, 4, 6], dtype=np.int64)
        y = np.zeros((n_tasks, m), dtype=np.float64)
        for a in range(n_tasks):
            y[a, rng.integers(0, sizes[a])] = 1.0
        w = np.ones(n_tasks, dtype=np.float64)

        p, k, _ = predict(z, sc, sizes, detail=True)
        eps = 1e-6
        for j in range(sizes[0]):
            zp = z.copy()
            zm = z.copy()
            zp[0, j] += eps
            zm[0, j] -= eps
            pp = predict(zp, sc, sizes, detail=False)[0][0]
            pm = predict(zm, sc, sizes, detail=False)[0][0]
            dp_duj = (pp - pm) / (2.0 * eps)
            for i in range(sizes[0]):
                expected = (p[0, i] - k[0, i, i]) if i == j else -k[0, i, j]
                self.assertAlmostEqual(dp_duj[i], expected, places=7)

        loss0, p_leaf, neg_g = loss_and_neg_grad_z(z, sc, sizes, y, w)
        np.testing.assert_allclose(p_leaf, p, atol=1e-14)
        self.assertAlmostEqual(loss0, objective(p, y, w), places=14)
        for a in range(n_tasks):
            for j in range(sizes[a]):
                zp = z.copy()
                zm = z.copy()
                zp[a, j] += eps
                zm[a, j] -= eps
                lp = objective(predict(zp, sc, sizes, detail=False)[0], y, w)
                lm = objective(predict(zm, sc, sizes, detail=False)[0], y, w)
                fd_neg_g = -(lp - lm) / (2.0 * eps)
                self.assertAlmostEqual(neg_g[a, j], fd_neg_g, places=7)

    def test_closed_form_step_escapes_zero_gradient_truncation(self):
        # True choice (index 0) is strictly blocked by an inverted initial weight theta = +2.5
        # Local finite-difference gradient wrt theta is identically zero, yet closed-form step recovers it.
        f = np.zeros((1, 3, 1), dtype=bool)
        f[0, 0, 0] = True
        codes = (bitcode(f),)
        z = np.zeros((1, 3), dtype=np.float64)
        sizes = np.array([3], dtype=np.int64)
        y = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
        w = np.array([1.0], dtype=np.float64)

        init_theta = (np.array([2.5]),)
        p_init = predict(z, np.array([[[2.5, 0.0, 0.0]]]), sizes, detail=False)[0]
        self.assertAlmostEqual(p_init[0, 0], 0.0, places=14)

        step = best_layer_step(codes, init_theta, z, sizes, y, w, mode='layer')
        self.assertLess(step.loss, 1e-12)
        self.assertLessEqual(step.theta[0][0], -1.0 + 1e-12)

    def test_end_to_end_training_and_lossless_symbolic_export(self):
        rng = np.random.default_rng(11)
        n_tasks, m, d = 160, 6, 4
        x = np.zeros((n_tasks, m, d), dtype=np.float64)
        sizes = rng.integers(4, m + 1, size=n_tasks, dtype=np.int64)
        y = np.zeros((n_tasks, m), dtype=np.float64)
        for a in range(n_tasks):
            k_a = int(sizes[a])
            x[a, :k_a, 0] = rng.uniform(0.0, 1.0, size=k_a)
            x[a, :k_a, 1] = rng.binomial(1, 0.45, size=k_a)
            x[a, :k_a, 2] = rng.uniform(0.0, 1.0, size=k_a)
            x[a, :k_a, 3] = rng.uniform(0.0, 1.0, size=k_a)
            c1 = 1.0 * ((x[a, :k_a, 0] > 0.6) & (x[a, :k_a, 1] > 0.5))
            u = -2.0 * x[a, :k_a, 2]
            z1 = np.floor(c1 + rng.uniform())
            s1 = np.flatnonzero(z1 == z1.min())
            probs = np.exp(u[s1] - u[s1].max())
            probs /= probs.sum()
            y[a, int(rng.choice(s1, p=probs))] = 1.0

        batch = ChoiceBatch(x=x, n=sizes, y=y, names=('f0', 'f1', 'f2', 'f3')).validate()
        cfg = HSCNConfig(rounds=6, snapshots=(4, 6), knots=1, max_layers=2, max_rules=2, max_and=2, ux_start=3)
        model, _, _ = train_hscn(batch.take(slice(0, 120)), batch.take(slice(120, 160)), config=cfg)

        test_b = batch.take(slice(120, 160))
        symbolic = model.export_symbolic()
        fid = compare_symbolic_fidelity(model, symbolic, test_b)
        self.assertLess(fid['p_max_abs_diff'], 1e-13)
        self.assertLess(fid['K_max_abs_diff'], 1e-13)
        self.assertEqual(fid['top1_disagreements'], 0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.json'
            symbolic.to_json(path)
            raw = load_symbolic_model(path)
            p_ref, k_ref, _ = model.infer(test_b, detail=True)
            p_np, k_np, _ = standalone_infer(raw, test_b.x, test_b.n)
            p_int, k_int = shifted_grid_integrate(raw, test_b.x[:8], test_b.n[:8])
            np.testing.assert_allclose(p_np, p_ref, atol=1e-13)
            np.testing.assert_allclose(p_int, p_ref[:8], atol=1e-13)
            off = test_b.valid[:, :, None] & test_b.valid[:, None, :] & ~np.eye(m, dtype=bool)
            np.testing.assert_allclose(k_np[off], k_ref[off], atol=1e-13)
            np.testing.assert_allclose(k_int[off[:8]], k_ref[:8][off[:8]], atol=1e-13)

            # Safe-mask pre-filtering and empty-set alarm
            safe_mask = np.ones((len(test_b.n), m), dtype=bool)
            safe_mask[0, 0] = False
            p_safe, _, _ = standalone_infer(raw, test_b.x[:1], test_b.n[:1], safe_mask=safe_mask[:1])
            self.assertAlmostEqual(p_safe[0, 0], 0.0, places=14)
            self.assertAlmostEqual(p_safe[0].sum(), 1.0, places=14)
            with self.assertRaises(ValueError):
                standalone_infer(raw, test_b.x[:1], test_b.n[:1], safe_mask=np.zeros((1, m), dtype=bool))


if __name__ == '__main__':
    unittest.main()
