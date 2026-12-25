"""Test the grid search of a bettor."""

import re

import numpy as np
import pytest
from sklearn import config_context, get_config
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold, TimeSeriesSplit

from sportsbet.evaluation import (
    BaseBettor,
    BettorGridSearchCV,
    FixedStaking,
    KellyStaking,
    OddsComparisonBettor,
)
from tests.evaluation import O_ENGLAND, X_ENGLAND, Y_ENGLAND, O_train, TestBettor, X_train, Y_train

CV_MSG = re.escape('Parameter `cv` should be a TimeSeriesSplit cross-validator object.')


def test_bettor_grid_search_cv_fit_raises_without_odds():
    """Test raising an error when no odds are provided to the default scoring."""
    bgscv = BettorGridSearchCV(OddsComparisonBettor(), {})
    with pytest.raises(TypeError, match='The default scoring method requires the odds data `O`'):
        bgscv.fit(X_train, Y_train)


@pytest.mark.parametrize('bettor', [DummyClassifier(), None, 'bettor'])
def test_bettor_grid_search_cv_fit_raises_wrong_estimator(bettor):
    """Test raising an error on the wrong estimator type."""
    bgscv = BettorGridSearchCV(bettor, {})
    with pytest.raises(
        TypeError,
        match=f'`BettorGridSearchCV` requires a bettor as estimator. Instead {type(bettor)} is given.',
    ):
        bgscv.fit(X_train, Y_train, O_train)


@pytest.mark.parametrize('cv', [KFold(), None, 'cv'])
def test_bettor_grid_search_cv_fit_raises_wrong_cross_validator(cv):
    """Test raising an error on the wrong cross validator type."""
    bgscv = BettorGridSearchCV(OddsComparisonBettor(), {}, cv=cv)
    with pytest.raises(TypeError, match=CV_MSG):
        bgscv.fit(X_train, Y_train, O_train)


@pytest.mark.parametrize('n_splits', [2, 3])
def test_bettor_grid_search_cv_fit(n_splits):
    """Test the fit of bettor grid search cross validation over moment-aware data."""
    bgscv = BettorGridSearchCV(
        estimator=TestBettor(),
        param_grid={
            'betting_markets': [
                None,
                ['moneyline_draw_regulation'],
                ['moneyline_home_regulation', 'moneyline_away_regulation'],
            ],
        },
        cv=TimeSeriesSplit(n_splits),
    )
    bgscv.fit(X_train, Y_train, O_train)
    assert bgscv.n_splits_ == n_splits
    assert np.array_equal(bgscv.betting_markets_, bgscv.best_estimator_.betting_markets_)
    assert np.array_equal(bgscv.feature_names_out_, bgscv.best_estimator_.feature_names_out_)
    assert len(bgscv.cv_results_['params']) == len(bgscv.param_grid['betting_markets'])


def test_bettor_grid_search_cv_scores_odds_bettor():
    """Test the grid search computes finite cross-validated scores for an odds-appending bettor."""
    bgscv = BettorGridSearchCV(
        estimator=OddsComparisonBettor(),
        param_grid={'alpha': [0.02, 0.05]},
        cv=TimeSeriesSplit(2),
    )
    bgscv.fit(X_train, Y_train, O_train)
    assert np.isfinite(bgscv.best_score_)


def test_bettor_grid_search_cv_fit_exposes_best_staking():
    """Expose the staking strategy of the best bettor after a search over strategies."""
    assert Y_ENGLAND is not None
    bgscv = BettorGridSearchCV(
        OddsComparisonBettor(),
        {'stake': [FixedStaking(), KellyStaking()]},
        cv=TimeSeriesSplit(2),
    ).fit(X_ENGLAND, Y_ENGLAND, O_ENGLAND)
    assert bgscv.staking_ is bgscv.best_estimator_.staking_


def test_bettor_grid_search_cv_fit_searches_kelly_fraction():
    """Search the fraction of a Kelly strategy as a nested parameter of the bettor."""
    assert Y_ENGLAND is not None
    fractions = [0.25, 0.5]
    bgscv = BettorGridSearchCV(
        OddsComparisonBettor(stake=KellyStaking()),
        {'stake__fraction': fractions},
        cv=TimeSeriesSplit(2),
    ).fit(X_ENGLAND, Y_ENGLAND, O_ENGLAND)
    assert len(bgscv.cv_results_['params']) == len(fractions)
    assert isinstance(bgscv.staking_, KellyStaking)
    assert bgscv.staking_.fraction == bgscv.best_params_['stake__fraction']


def test_bettor_grid_search_cv_is_bettor():
    """Make the search a bettor itself."""
    assert isinstance(BettorGridSearchCV(OddsComparisonBettor(), {'alpha': [0.02, 0.05]}), BaseBettor)


def test_bettor_grid_search_cv_fit_leaves_estimator_unchanged():
    """Leave the user's bettor and the global routing setting as they were."""
    estimator = OddsComparisonBettor()
    routing = get_config()['enable_metadata_routing']
    BettorGridSearchCV(estimator, {'alpha': [0.02, 0.05]}, cv=TimeSeriesSplit(2)).fit(X_train, Y_train, O_train)
    assert get_config()['enable_metadata_routing'] == routing
    with config_context(enable_metadata_routing=True):
        routing_requests = estimator.get_metadata_routing()
        assert routing_requests.fit.requests.get('O') is None
        assert routing_requests.score.requests.get('O') is None


def test_bettor_grid_search_cv_bet_equals_best_estimator():
    """Bet exactly as the best bettor does."""
    search = BettorGridSearchCV(OddsComparisonBettor(), {'alpha': [0.02, 0.05]}, cv=TimeSeriesSplit(2))
    search.fit(X_train, Y_train, O_train)
    assert np.array_equal(search.bet(X_train, O_train), search.best_estimator_.bet(X_train, O_train))


def test_bettor_grid_search_cv_fit_scoring_on_selected_markets():
    """Score each candidate of a given scoring on the targets of its selected markets, without the odds."""

    def count_markets(estimator, X, Y, sample_weight=None):
        return float(-Y.shape[1])

    search = BettorGridSearchCV(
        TestBettor(),
        {'betting_markets': [None, ['moneyline_home_regulation']]},
        scoring=count_markets,
        cv=TimeSeriesSplit(2),
    ).fit(X_train, Y_train)
    assert search.best_params_ == {'betting_markets': ['moneyline_home_regulation']}
    assert search.best_score_ == -1.0


def test_bettor_grid_search_cv_fit_without_refit_has_no_best_estimator():
    """Keep the search results but no best bettor when the search does not refit."""
    alphas = [0.02, 0.05]
    search = BettorGridSearchCV(OddsComparisonBettor(), {'alpha': alphas}, refit=False, cv=TimeSeriesSplit(2))
    search.fit(X_train, Y_train, O_train)
    assert len(search.cv_results_['params']) == len(alphas)
    assert not hasattr(search, 'best_estimator_')
