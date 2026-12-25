"""HSCN: Hierarchical Symbolic Choice Network.

Core implementation of the Hierarchical Symbolic Choice Network for
interpretable discrete choice modeling over dynamic candidate sets.
"""
from __future__ import annotations

from hscn.data import ChoiceBatch, row_metrics, summary_metrics
from hscn.exact import compile_leaves, objective, predict
from hscn.model import (
    HSCN,
    SplineFeatureMap,
    SymbolicHSCN,
    compare_symbolic_fidelity,
    describe_rule,
    layer_scores,
    literal,
    mask_rule,
    rule,
)
from hscn.symbolic import (
    evaluate_rule,
    evaluate_spline,
    load_symbolic_model,
    save_symbolic_model,
    standalone_infer,
)
from hscn.trainer import HSCNConfig, train_hscn

__all__ = [
    'ChoiceBatch',
    'HSCN',
    'HSCNConfig',
    'SplineFeatureMap',
    'SymbolicHSCN',
    'compare_symbolic_fidelity',
    'compile_leaves',
    'describe_rule',
    'evaluate_rule',
    'evaluate_spline',
    'layer_scores',
    'literal',
    'load_symbolic_model',
    'mask_rule',
    'objective',
    'predict',
    'row_metrics',
    'rule',
    'save_symbolic_model',
    'standalone_infer',
    'summary_metrics',
    'train_hscn',
]
