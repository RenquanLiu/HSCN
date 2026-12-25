# HSCN: Hierarchical Symbolic Choice Network

Official core implementation for the manuscript:

> **HSCN: A Hierarchical Symbolic Choice Network for Interpretable Storage Space Allocation in Automated Container Terminals**

This repository provides the clean, domain-agnostic reference implementation of HSCN:
- **Cascaded interval-conjunction priority layers** with signed penalties (Section II-B, Eqs. 3–4)
- **Sampling-free exact nested surviving-set recursion** via a shared shifted unit grid and exact cross-sensitivity computation (Section II-C, Eqs. 8–13)
- **Joint training from single-choice logs** combining exact piecewise-affine closed-form ray step sizes, L0-regularized structure search, and sensitivity-weighted L-BFGS-B utility optimization (Section II-D, Algorithm 1, Eqs. 15–22)
- **Lossless white-box symbolic export** to layered IF-THEN rule tables and explicit truncated-power cubic spline utilities, plus a **zero-dependency pure-NumPy standalone inference engine** (Section II-E)

---

## Repository Structure

```text
.
├── hscn/
│   ├── __init__.py       # Public package API
│   ├── data.py           # ChoiceBatch container and half-Brier / Hit@1 metrics
│   ├── exact.py          # Exact nested recursion (Eqs. 8-13) & piecewise-affine ray solver (Eqs. 16-20)
│   ├── model.py          # Interval rules (Eqs. 3-4), B-spline <-> truncated-power basis (Eq. 5), export
│   ├── trainer.py        # Joint training algorithm (Algorithm 1, Eqs. 15-22)
│   └── symbolic.py       # Pure-NumPy standalone symbolic inference & JSON I/O (Section II-E)
├── examples/
│   ├── worked_example_table1.py   # Exact reproduction of Table I, Fig. 3, and Eq. (14)
│   └── synthetic_quickstart.py    # Minimal synthetic training, export, and fidelity check
├── tests/
│   └── test_hscn.py      # Mathematical & numerical verification test suite
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
pip install -e .
```

Minimal dependencies: `numpy`, `scipy`, `numba`.
Note that `hscn/symbolic.py` requires **only `numpy`** and the Python standard library for standalone deployment of exported JSON models.

---

## Quickstart

### 1. Reproduce the Worked 6-Stack Example (Table I & Fig. 3)

```bash
python examples/worked_example_table1.py
```

This verifies the exact choice probabilities `p = (0.525, 0.175, 0.228, 0.057, 0.015, 0)`, cross-tier decoupling (`K_12 = 0.13125`, `K_13 = K_14 = K_15 = 0`), and non-IIA dynamic candidate removal (`p_2: 0.175 → 0.700` upon removing `s_1` while `p_3, p_4, p_5` remain invariant).

### 2. End-to-End Training & Lossless White-Box Export

```bash
python examples/synthetic_quickstart.py
```

### 3. Run the Verification Test Suite

```bash
python -m unittest discover -s tests -v
```

---

## Minimal Usage Example

```python
import numpy as np
from hscn import ChoiceBatch, HSCNConfig, train_hscn, standalone_infer

# x: (N, M, D) candidate features, n: (N,) active sizes, y: (N, M) one-hot choices
train_batch = ChoiceBatch(x=x_train, n=n_train, y=y_train, names=feature_names).validate()
val_batch = ChoiceBatch(x=x_val, n=n_val, y=y_val, names=feature_names).validate()

config = HSCNConfig(
    rounds=20,
    snapshots=(6, 8, 10, 12, 14, 16, 18, 20),
    knots=1,
    max_layers=4,
    max_rules=2,
    max_and=6,
    lambda_r=4e-4,
    l2_spline=1e-4,
    l2_conj=4e-4,
)

# Optional: pass initial_rules=(prior_arch, prior_theta) to embed prior domain rules
model, logs, best_round = train_hscn(train_batch, val_batch, config=config)

# Lossless white-box export to layered IF-THEN rules and explicit utility formulas
symbolic = model.export_symbolic()
symbolic.to_json("hscn_model.json")

# Standalone pure-NumPy inference (with optional hard-safety feasibility mask A_safe)
probs, cross_sens, survival = standalone_infer(symbolic.to_dict(), x_test, n_test)
```

---

## Mapping to Paper Equations

| Paper Component | Reference | Implementation |
| :--- | :--- | :--- |
| Interval-conjunction rules & layer penalties | Eqs. (3)–(4) | `hscn/model.py`: `mask_rule`, `layer_scores` |
| Cubic B-spline ↔ truncated-power utility | Eq. (5) | `hscn/model.py`: `SplineFeatureMap.to_truncated_power` |
| Shifted unit grid & nested surviving-set recursion | Eqs. (8)–(12) | `hscn/exact.py`: `predict`; `hscn/symbolic.py`: `standalone_infer` |
| Cross-sensitivity matrix `K_ij` | Eq. (13) | `hscn/exact.py`: `predict`, `loss_and_neg_grad_leaves` |
| Half-Brier loss & joint weight-update directions | Eqs. (15)–(17) | `hscn/exact.py`: `objective`, `layer_directions_for_layer` |
| Piecewise-affine breakpoints & closed-form step | Eqs. (18)–(20) | `hscn/exact.py`: `breakpoints`, `best_layer_step` |
| L0 structure selection & sensitivity-weighted L-BFGS-B | Eqs. (21)–(22), Alg. 1 | `hscn/trainer.py`: `train_hscn`, `optimize_utility_lbfgs` |
| Lossless white-box export & standalone inference | Section II-E | `hscn/model.py`: `HSCN.export_symbolic`; `hscn/symbolic.py` |

---

## Data and Simulation Availability

To protect operational confidentiality and keep this release focused on the core HSCN methodology, proprietary terminal configurations, operational logs, and the terminal simulation environment are not included in this repository. Detailed specifications of the simulation setup, feature definitions, and experimental configurations are provided in the manuscript and its Supplementary Material. The two public discrete choice benchmarks evaluated in the paper are publicly available from their original sources:
- **Swissmetro**: Bierlaire, Axhausen, and Abay (2001)
- **London Passenger Mode Choice (LPMC)**: Hillel, Elshafie, and Jin (2018)

---

## License

Released under the [MIT License](LICENSE).
