"""Test the builder of betting models."""

import pytest

from sportsbet.core import BuildError
from sportsbet.evaluation import KellyStaking, OddsComparisonBettor, build_bettor


def test_build_bettor_staking_strategy_in_scope():
    """Build a bettor whose expression names a staking strategy."""
    bettor = build_bettor('OddsComparisonBettor(stake=KellyStaking(fraction=0.5))')
    assert isinstance(bettor, OddsComparisonBettor)
    assert isinstance(bettor.stake, KellyStaking)
    assert bettor.stake.get_params() == KellyStaking(fraction=0.5).get_params()


def test_build_bettor_not_an_expression_raise_build_error():
    """Raise a build error for an expression that does not evaluate."""
    with pytest.raises(BuildError, match='is not a model'):
        build_bettor('wishful')


def test_build_bettor_not_a_bettor_raise_build_error():
    """Raise a build error for an expression that is not a bettor."""
    with pytest.raises(BuildError, match='is not a bettor'):
        build_bettor('LogisticRegression()')
