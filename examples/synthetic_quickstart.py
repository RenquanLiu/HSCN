"""Minimal end-to-end HSCN training and lossless symbolic export on synthetic data.

Demonstrates:
1. Training HSCN from single-choice logs without prior rules (Algorithm 1).
2. Exporting the trained model to a lossless JSON specification (Section II-E).
3. Verifying machine-precision fidelity across the trained network, compiled
   SymbolicHSCN, and pure-NumPy standalone_infer.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from hscn import (
    ChoiceBatch,
    HSCNConfig,
    compare_symbolic_fidelity,
    load_symbolic_model,
    standalone_infer,
    summary_metrics,
    train_hscn,
)


def make_synthetic_choice_data(n_tasks: int = 800, seed: int = 42) -> ChoiceBatch:
    """Generate a small domain-agnostic 2-tier synthetic discrete choice dataset."""
    rng = np.random.default_rng(seed)
    max_m = 10
    d = 6
    names = tuple(f'f{j}' for j in range(d))
    x = np.zeros((n_tasks, max_m, d), dtype=np.float64)
    sizes = rng.integers(6, max_m + 1, size=n_tasks, dtype=np.int64)
    y = np.zeros((n_tasks, max_m), dtype=np.float64)

    for a in range(n_tasks):
        m = int(sizes[a])
        x[a, :m, 0] = rng.uniform(0.0, 1.0, size=m)
        x[a, :m, 1] = rng.binomial(1, 0.4, size=m)
        x[a, :m, 2] = rng.uniform(-1.0, 1.0, size=m)
        x[a, :m, 3] = rng.binomial(1, 0.45, size=m)
        x[a, :m, 4] = rng.uniform(0.0, 1.0, size=m)
        x[a, :m, 5] = rng.uniform(0.0, 1.0, size=m)  # irrelevant noise feature

        # Tier 1 violation: f0 > 0.65 AND f1 = 1
        c1 = 0.9 * ((x[a, :m, 0] > 0.65) & (x[a, :m, 1] > 0.5)).astype(np.float64)
        # Tier 2 violation: f2 > 0.25 AND f3 = 1
        c2 = 0.85 * ((x[a, :m, 2] > 0.25) & (x[a, :m, 3] > 0.5)).astype(np.float64)
        # Smooth continuous utility in f4 and f0
        u = -2.2 * x[a, :m, 4] - 0.8 * (x[a, :m, 0] ** 2)

        # Sample via shifted unit grid (Eq. 8) + Luce choice (Eq. 10)
        z1 = np.floor(c1 + rng.uniform())
        s1 = np.flatnonzero(z1 == z1.min())
        z2 = np.floor(c2[s1] + rng.uniform())
        s2 = s1[z2 == z2.min()]
        logits = u[s2] - u[s2].max()
        probs = np.exp(logits)
        probs /= probs.sum()
        chosen = int(rng.choice(s2, p=probs))
        y[a, chosen] = 1.0

    return ChoiceBatch(x=x, n=sizes, y=y, names=names, name='synthetic').validate()


def main() -> None:
    data = make_synthetic_choice_data(n_tasks=900, seed=7)
    train_b = data.take(slice(0, 500))
    val_b = data.take(slice(500, 700))
    test_b = data.take(slice(700, 900))

    cfg = HSCNConfig(
        rounds=10,
        snapshots=(4, 6, 8, 10),
        knots=1,
        max_layers=2,
        max_rules=2,
        max_and=2,
        ux_start=4,
        structure_limit=10,
        lambda_r=5e-4,
    )
    model, _, best_round = train_hscn(train_b, val_b, config=cfg)

    test_metrics = summary_metrics(test_b, model.predict_proba(test_b))
    print(f'Best validation round: {best_round}')
    print(f"Test half-Brier: {test_metrics['brier']:.5f} | Test Hit@1: {test_metrics['hit'] * 100:.2f}%")

    symbolic = model.export_symbolic()
    print('\nExported layered IF-THEN rules:')
    for row in symbolic.rule_table():
        print(
            f"  Tier {row['layer']} [{row['type']:8s} | theta={row['theta']:+.4f}]: "
            f"IF {row['condition']}"
        )

    fidelity = compare_symbolic_fidelity(model, symbolic, test_b)
    print('\nCompiled symbolic fidelity:', fidelity)
    assert fidelity['p_max_abs_diff'] < 1e-13
    assert fidelity['K_max_abs_diff'] < 1e-13
    assert fidelity['top1_disagreements'] == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / 'hscn_symbolic.json'
        symbolic.to_json(out_path)
        raw_spec = load_symbolic_model(out_path)
        p_ref, k_ref, _ = model.infer(test_b, detail=True)
        p_np, k_np, _ = standalone_infer(raw_spec, test_b.x, test_b.n)
        off_diag = test_b.valid[:, :, None] & test_b.valid[:, None, :] & ~np.eye(test_b.y.shape[1], dtype=bool)
        p_err = float(np.abs(p_ref - p_np)[test_b.valid].max())
        k_err = float(np.abs(k_ref - k_np)[off_diag].max())
        print(f'Pure-NumPy JSON standalone max |dp|={p_err:.2e}, max |dK|={k_err:.2e}')
        assert p_err < 1e-13 and k_err < 1e-13


if __name__ == '__main__':
    main()
