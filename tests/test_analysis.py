"""Tests for the attention maps and the depth study."""

import numpy as np

from neuralforge.analysis import extract_attention_maps, full_attention_report
from neuralforge.experiments.depth_study import first_and_last, run_depth_study
from neuralforge.nn import TransformerBlock
from neuralforge.tensor import Tensor


def test_attention_maps_respect_the_mask():
    block = TransformerBlock(d_model=8, n_heads=2)
    causal = np.triu(np.ones((5, 5)), k=1) * -1e9
    (attention,) = extract_attention_maps(block, np.random.randn(3, 5, 8), mask=causal)
    assert attention.shape == (3, 2, 5, 5)
    np.testing.assert_allclose(attention.sum(axis=-1), 1.0)
    assert np.all(np.triu(attention, k=1) < 1e-12)


def test_attention_report_runs_with_a_mask():
    causal = np.triu(np.ones((5, 5)), k=1) * -1e9
    block = TransformerBlock(d_model=8, n_heads=2)
    report = full_attention_report(
        block, Tensor(np.random.randn(3, 5, 8)), mask=causal, verbose=False
    )
    assert len(report["entropy"]) == 1
    assert len(report["spectral"]) == 1


def test_depth_study_picks_layers_by_number_not_by_name():
    norms = {f"linear_{i}.weight": float(i) for i in range(12)}
    assert first_and_last(norms) == (0.0, 11.0)


def test_depth_study_records_every_layer():
    results = run_depth_study(input_dim=6, hidden_dim=5, depths=[12], batch_size=4, verbose=False)
    assert sum(name.startswith("linear_") for name in results["no_norm"][12]) == 12
