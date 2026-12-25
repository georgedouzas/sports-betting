"""Test the ClassifierBettor class."""

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from sportsbet.evaluation import ClassifierBettor
from tests import build_snapshots_dataloader
from tests.evaluation import O_fix, O_train, X_fix, X_train, Y_train, build_totals_data


@pytest.mark.parametrize('classifier', [DummyRegressor(), None, 'classifier'])
def test_fit_raise_type_error_classifier(classifier):
    """Test raising an error on the wrong classifier type."""
    bettor = ClassifierBettor(classifier)
    msg = f'`ClassifierBettor` requires a classifier. Instead {type(classifier)} is given.'
    with pytest.raises(TypeError, match=msg):
        bettor.fit(X_train, Y_train)


def test_fit_check_classifier():
    """Test the cloned classifier is fitted and stored."""
    bettor = ClassifierBettor(classifier=DummyClassifier())
    with pytest.raises(NotFittedError):
        check_is_fitted(bettor)
    assert not hasattr(bettor, 'classifier_')
    bettor.fit(X_train, Y_train)
    check_is_fitted(bettor)
    check_is_fitted(bettor.classifier_)
    assert isinstance(bettor.classifier_, DummyClassifier)


def test_fit_predict_bet_consume_new_grammar():
    """Test fit/predict/bet consume the moment-aware X/Y/O without reshaping (CR-1, CR-4)."""
    bettor = ClassifierBettor(DummyClassifier(strategy='prior'))
    bettor.fit(X_train, Y_train, O_train)
    proba = bettor.predict_proba(X_train)
    assert proba.shape == (len(X_train), bettor.betting_markets_.size)
    assert bettor.predict(X_train).shape == (len(X_train), bettor.betting_markets_.size)
    B = bettor.bet(X_fix, O_fix)
    assert B.shape == (len(X_fix), bettor.betting_markets_.size)
    assert B.dtype == bool


def test_classifier_bettor_classes_per_market():
    """Test the fitted classes_ attribute."""
    bettor = ClassifierBettor(DummyClassifier())
    bettor.fit(X_train, Y_train)
    assert len(bettor.classes_) == bettor.betting_markets_.size
    assert all(np.array_equal(classes, [0, 1]) for classes in bettor.classes_)


def test_classifier_bettor_two_way_probabilities_sum_to_one(basketball_snapshots):
    """Test a home win and an away win are complementary in a sport that cannot be drawn."""
    stats, odds = basketball_snapshots
    X, Y, O = build_snapshots_dataloader(stats, odds, odds_type='pinnacle').extract_train_data()
    numeric = X.select_dtypes(float).columns
    bettor = ClassifierBettor(DummyClassifier(strategy='prior')).fit(X[numeric], Y, O)
    assert bettor.predict_proba(X[numeric]).sum(axis=1) == pytest.approx(1.0)
    assert bettor.complementary_events_ == [['moneyline_home_game', 'moneyline_away_game']]


def test_classifier_bettor_refund_from_quarter_classes():
    """Count a quarter-line half win half as a win and half as a refund, and a half loss half as a refund."""
    X, Y, O = build_totals_data([1.0, 0.75, 0.5, 0.25])
    bettor = ClassifierBettor(DummyClassifier(strategy='prior')).fit(X, Y, O)
    assert bettor.predict_proba(X)[0].tolist() == pytest.approx([0.375, 0.125])
    value_bets = bettor.bet(X, O)
    assert value_bets[:, 0].all()
    assert not value_bets[:, 1].any()
