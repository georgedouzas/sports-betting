"""Test the odds comparison bettor."""

import re

import numpy as np
import pytest

from sportsbet.evaluation import OddsComparisonBettor
from tests.evaluation import O_fix, O_train, X_fix, X_train, Y_train


def test_odds_comparison_bettor_score_finite():
    """Return a finite score for a bettor that reads the odds."""
    bettor = OddsComparisonBettor(alpha=0.03).fit(X_train, Y_train, O_train)
    assert np.isfinite(bettor.score(X_train, Y_train, O_train))


def test_fit_raise_value_error_no_odds():
    """Raise a value error when the odds are not given at fit."""
    with pytest.raises(ValueError, match=re.escape('`OddsComparisonBettor` requires the odds data `O`')):
        OddsComparisonBettor().fit(X_train, Y_train)


def test_predict_proba_raise_value_error_no_odds():
    """Raise a value error when the odds are not given at prediction."""
    bettor = OddsComparisonBettor().fit(X_train, Y_train, O_train)
    with pytest.raises(ValueError, match=re.escape('`OddsComparisonBettor` requires the odds data `O`')):
        bettor.predict_proba(X_train)


def test_predict_proba_one_over_odds_minus_alpha():
    """Estimate the probability as one over the latest odds minus alpha."""
    X = X_train.iloc[:1]
    Y = Y_train.iloc[:1]
    O = O_train.iloc[:1].copy()
    O.loc[:, O.columns.str.contains('moneyline_home_regulation')] = 2.0
    bettor = OddsComparisonBettor(alpha=0.05, betting_markets=['moneyline_home_regulation']).fit(X, Y, O)
    assert bettor.predict_proba(X, O)[0, 0] == pytest.approx(0.45)


@pytest.mark.parametrize('alpha', ['alpha', None, 3])
def test_fit_raise_type_error_alpha(alpha):
    """Test raising a type error on alpha."""
    bettor = OddsComparisonBettor(alpha=alpha)
    with pytest.raises(TypeError, match='alpha must be an instance of float, not'):
        bettor.fit(X_train, Y_train, O_train)


@pytest.mark.parametrize('alpha', [-0.3, 1.4])
def test_fit_raise_value_error_alpha(alpha):
    """Test raising a value error on alpha."""
    bettor = OddsComparisonBettor(alpha=alpha)
    with pytest.raises(ValueError, match=f'alpha == {alpha}, must be'):
        bettor.fit(X_train, Y_train, O_train)


def test_odds_comparison_bettor_bet_boolean_grid():
    """Test the bettor derives probabilities and a boolean grid of value bets from the odds columns."""
    bettor = OddsComparisonBettor(alpha=0.03)
    bettor.fit(X_train, Y_train, O_train)
    proba = bettor.predict_proba(X_train, O_train)
    assert proba.shape == (len(X_train), bettor.betting_markets_.size)
    B = bettor.bet(X_fix, O_fix)
    assert B.shape == (len(X_fix), bettor.betting_markets_.size)
    assert B.dtype == bool
