import random

import pytest
import torch

from execution_seed import fresh_execution_seed


@pytest.mark.parametrize("maximum", [0, 1, 17, 0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF])
def test_execution_seed_is_inside_inclusive_consumer_range(maximum):
    value = fresh_execution_seed(maximum=maximum)
    assert isinstance(value, int)
    assert 0 <= value <= maximum


@pytest.mark.parametrize("maximum", [-1, True, 1.5, "12", None])
def test_execution_seed_rejects_invalid_maximum(maximum):
    with pytest.raises(ValueError, match="non-negative integer"):
        fresh_execution_seed(maximum=maximum)


def test_execution_seed_does_not_mutate_python_or_torch_global_rng_state():
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()
    fresh_execution_seed()
    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)
