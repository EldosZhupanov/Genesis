"""CPU-only negative controls for the post-run numerical auditor."""
import pytest
import torch
from tools.audit_foundation_fp32_backward005_result import compare


TOL = {'atol': 2e-6, 'rtol': .02}


def test_valid_fp32_witness():
    result = compare(torch.ones(3), torch.ones(3, dtype=torch.float64), TOL, .02)
    assert result == dict(max_abs=0., max_tolerance_ratio=0., relative_l2=0.)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), 2.])
def test_corrupt_gpu_gradient_rejected(value):
    with pytest.raises(AssertionError):
        compare(torch.tensor([value]), torch.ones(1, dtype=torch.float64), TOL, .02)


def test_shape_broadcast_is_not_accepted():
    with pytest.raises(AssertionError, match='Shape'):
        compare(torch.ones(1), torch.ones(2, dtype=torch.float64), TOL)


def test_non_fp32_witness_is_not_accepted():
    with pytest.raises(AssertionError, match='FP32'):
        compare(torch.ones(1, dtype=torch.float64), torch.ones(1), TOL)


def test_relative_l2_check_is_independent_of_elementwise_tolerance():
    with pytest.raises(AssertionError, match='Relative L2'):
        compare(torch.zeros(2), torch.full((2,), 1e-7, dtype=torch.float64), TOL, .02)
