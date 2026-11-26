"""Post-run CPU negative controls; never executes a GPU kernel."""
import pytest
import torch
from tools.foundation_bf16_001 import checked
TOL={'atol':2e-5,'rtol':.08}

def test_bf16_and_fp32_gradient_contracts():
    for dtype in (torch.bfloat16,torch.float32):
        assert checked(torch.ones(3,dtype=dtype),torch.ones(3,dtype=torch.float64),TOL,.08,dtype)['pass_']

@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf'),2.])
def test_numerical_corruption_fails(value):
    with pytest.raises(AssertionError):checked(torch.tensor([value],dtype=torch.bfloat16),torch.ones(1,dtype=torch.float64),TOL,.08,torch.bfloat16)

def test_wrong_gradient_dtype_fails_even_if_values_match():
    with pytest.raises(AssertionError,match='dtype'):checked(torch.ones(3),torch.ones(3,dtype=torch.float64),TOL,.08,torch.bfloat16)

def test_missing_gradient_and_broadcast_fails():
    with pytest.raises(AssertionError,match='Missing'):checked(None,torch.ones(2),TOL)
    with pytest.raises(AssertionError,match='Shape'):checked(torch.ones(1,dtype=torch.bfloat16),torch.ones(2),TOL)

def test_relative_l2_rejects_zero_gradient_under_absolute_floor():
    with pytest.raises(AssertionError):checked(torch.zeros(2,dtype=torch.bfloat16),torch.full((2,),1e-7,dtype=torch.float64),TOL,.08,torch.bfloat16)
