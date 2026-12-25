"""Test the staking strategies."""

import re

import numpy as np
import pytest

from sportsbet.evaluation import (
    BaseStaking,
    FixedStaking,
    KellyStaking,
    ProportionalStaking,
)
from tests.evaluation import TestBettor


def test_fixed_staking_compute_stakes_amount_on_each_value_bet():
    """Stake the amount on each value bet and nothing elsewhere."""
    value_bets = np.array([[True, False], [False, True]])
    stakes = FixedStaking(amount=20.0).compute_stakes(np.full((2, 2), 0.5), np.full((2, 2), 2.5), value_bets, 1000.0)
    assert stakes.tolist() == [[20.0, 0.0], [0.0, 20.0]]


def test_proportional_staking_compute_stakes_share_of_cash():
    """Stake the fraction of the cash on each value bet."""
    value_bets = np.array([[True, False]])
    stakes = ProportionalStaking(fraction=0.02).compute_stakes(
        np.full((1, 2), 0.5),
        np.full((1, 2), 2.5),
        value_bets,
        500.0,
    )
    assert stakes.tolist() == [[10.0, 0.0]]


@pytest.mark.parametrize(('fraction', 'max_fraction', 'expected'), [(0.5, 1.0, 125.0), (1.0, 0.1, 100.0)])
def test_kelly_staking_compute_stakes_fraction_and_cap(fraction, max_fraction, expected):
    """Stake the fraction of the Kelly stake, capped at the largest share of the cash."""
    staking = KellyStaking(fraction=fraction, max_fraction=max_fraction)
    stakes = staking.compute_stakes(np.array([[0.5]]), np.array([[3.0]]), np.array([[True]]), 1000.0)
    assert stakes.tolist() == [[expected]]


def test_kelly_staking_compute_stakes_no_edge_stakes_nothing():
    """Stake nothing on a value bet whose Kelly stake is not positive, or whose odds are missing."""
    stakes = KellyStaking().compute_stakes(
        np.array([[0.2, 0.5]]),
        np.array([[3.0, np.nan]]),
        np.array([[True, True]]),
        1000.0,
    )
    assert stakes.tolist() == [[0.0, 0.0]]


def test_base_staking_incomplete_strategy_raise_type_error():
    """Raise a type error when a strategy does not implement the stakes."""

    class Incomplete(BaseStaking):
        pass

    with pytest.raises(TypeError, match="Can't instantiate abstract class"):
        Incomplete()


def test_base_staking_params_are_searchable():
    """Expose the parameters of a strategy as nested parameters of the bettor."""
    staking = KellyStaking(fraction=0.25)
    params = TestBettor(stake=staking).get_params()
    assert params['stake__fraction'] == staking.fraction
    assert params['stake__max_fraction'] == staking.max_fraction


def test_check_params_invalid_fraction_value_error():
    """Raise a value error naming the invalid parameter of a strategy."""
    with pytest.raises(ValueError, match=re.escape('fraction == 2.0')):
        KellyStaking(fraction=2.0).check_params()
