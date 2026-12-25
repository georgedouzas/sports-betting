"""Test the backtest function and BettorGridSearchCV class."""

import re
from typing import cast

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import KFold, TimeSeriesSplit

from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import (
    BACKTEST_RESULTS_SCHEMA,
    BaseStaking,
    BettorGridSearchCV,
    ClassifierBettor,
    FixedStaking,
    KellyStaking,
    OddsComparisonBettor,
    ProportionalStaking,
    backtest,
)
from sportsbet.sources import SampleSoccerOdds, SampleSoccerStats
from tests.evaluation import O_train, PushBettor, TestBettor, X_train, Y_train, build_totals_data

CV_MSG = re.escape('Parameter `cv` should be a TimeSeriesSplit cross-validator object.')


@pytest.mark.parametrize('cv', [3, 'cv'])
def test_backtest_params_cv_raise_error(cv):
    """Test raising an error on the wrong backtest cv param."""
    bettor = TestBettor()
    with pytest.raises(TypeError, match=CV_MSG):
        backtest(bettor, X_train, Y_train, O_train, cv=cv)


def test_backtest_params_non_df_raise_value_error():
    """Test raising an error on the wrong backtest input data."""
    bettor = TestBettor()
    with pytest.raises(TypeError, match=re.escape('Input data `X` should be pandas dataframe with a date index.')):
        backtest(bettor, cast(pd.DataFrame, X_train.to_numpy()), Y_train, O_train)


def test_backtest_params_no_date_raise_value_error():
    """Test raising an error on input data without a date index."""
    bettor = TestBettor()
    with pytest.raises(TypeError, match=re.escape('Input data `X` should be pandas dataframe with a date index.')):
        backtest(bettor, pd.DataFrame(X_train.values), Y_train, O_train)


@pytest.mark.parametrize('bettor', [ClassifierBettor(DummyClassifier(strategy='prior')), OddsComparisonBettor()])
def test_backtest_returns_per_period_results(bettor):
    """Test backtest returns per-period performance on moment-aware data (T016)."""
    cv = TimeSeriesSplit(3)
    results = backtest(bettor, X_train, Y_train, O_train, cv=cv)
    assert isinstance(results, pd.DataFrame)
    assert len(results) == cv.get_n_splits()
    assert 'Number of bets' in results.columns
    assert any(col.startswith('Yield percentage per bet') for col in results.columns)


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


ENGLAND = DataLoader(
    param_grid={'league': ['England']},
    stats=SampleSoccerStats(),
    odds=SampleSoccerOdds(),
    odds_type='market_average',
)
X_ENGLAND, Y_ENGLAND, O_ENGLAND = ENGLAND.extract_train_data()
RECORDED_BACKTEST = {
    'Number of bets': [43, 43],
    'Yield percentage per bet': [-0.3, 10.1],
    'ROI percentage': [-0.1, 2.2],
    'Final cash': [9994.5, 10217.5],
    'Number of bets (moneyline_home_regulation)': [30, 29],
    'Number of bets (moneyline_away_regulation)': [13, 14],
    'Yield percentage per bet (moneyline_home_regulation)': [-13.3, 11.1],
    'Yield percentage per bet (moneyline_away_regulation)': [29.8, 8.0],
}
DAILY_SCORE = 1.146740496606021
BETTING_DAYS = [44, 40]


def test_backtest_fixed_stake_reproduces_recorded_results():
    """Give the default stake the unit columns, ROI and final cash recorded before staking strategies."""
    assert Y_ENGLAND is not None
    results = backtest(
        OddsComparisonBettor(alpha=0.03),
        X_ENGLAND,
        Y_ENGLAND,
        O_ENGLAND,
        cv=TimeSeriesSplit(2),
        n_jobs=1,
    )
    for column, values in RECORDED_BACKTEST.items():
        assert results[column].tolist() == pytest.approx(values), column
    assert results['Sharpe ratio'].tolist() == results['Sharpe ratio (unit stakes)'].tolist()


def test_backtest_counts_calendar_betting_days():
    """Count each calendar day of a test split once, whatever the kickoff times of its matches."""
    assert Y_ENGLAND is not None
    results = backtest(
        OddsComparisonBettor(alpha=0.03),
        X_ENGLAND,
        Y_ENGLAND,
        O_ENGLAND,
        cv=TimeSeriesSplit(2),
        n_jobs=1,
    )
    assert results['Number of betting days'].tolist() == BETTING_DAYS


def test_score_counts_every_kickoff_time():
    """Sum the profit of every match per calendar day, whatever its kickoff time."""
    assert Y_ENGLAND is not None
    bettor = OddsComparisonBettor(alpha=0.03).fit(X_ENGLAND, Y_ENGLAND, O_ENGLAND)
    assert bettor.score(X_ENGLAND, Y_ENGLAND, O_ENGLAND) == pytest.approx(DAILY_SCORE)


def test_score_fixed_stake_equals_unit_stake():
    """Give the default stake the same score as a stake of one on every value bet."""
    assert Y_ENGLAND is not None
    default = OddsComparisonBettor(alpha=0.03).fit(X_ENGLAND, Y_ENGLAND, O_ENGLAND)
    unit = OddsComparisonBettor(alpha=0.03, stake=1.0).fit(X_ENGLAND, Y_ENGLAND, O_ENGLAND)
    assert default.score(X_ENGLAND, Y_ENGLAND, O_ENGLAND) == pytest.approx(unit.score(X_ENGLAND, Y_ENGLAND, O_ENGLAND))


class _OneUnit(BaseStaking):
    """Stake one unit on every value bet."""

    def compute_stakes(self, probabilities, odds, value_bets, cash):
        return value_bets.astype(float)


class _Negative(BaseStaking):
    """Stake minus one on every value bet."""

    def compute_stakes(self, probabilities, odds, value_bets, cash):
        return -value_bets.astype(float)


class _Everywhere(BaseStaking):
    """Stake one on every match and market."""

    def compute_stakes(self, probabilities, odds, value_bets, cash):
        return np.ones(value_bets.shape)


class _WrongShape(BaseStaking):
    """Stake a single number on the whole day."""

    def compute_stakes(self, probabilities, odds, value_bets, cash):
        return np.ones(1)


def _make_one_value_bet_data(days: list[int], away_wins: list[bool]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return matches whose one value bet each is the away win, on the given days of January 2024."""
    index = pd.DatetimeIndex([pd.Timestamp(2024, 1, day, 15, tz='UTC') for day in days], name='date')
    X = pd.DataFrame({'feature': np.arange(len(days), dtype=float)}, index=index)
    Y = pd.DataFrame(
        {
            'moneyline_home_regulation__postplay__0min': [not win for win in away_wins],
            'moneyline_draw_regulation__postplay__0min': [False] * len(days),
            'moneyline_away_regulation__postplay__0min': away_wins,
        },
    )
    O = pd.DataFrame(
        {
            'market_average__moneyline_home_regulation__preplay__0min': [4.0] * len(days),
            'market_average__moneyline_draw_regulation__preplay__0min': [5.0] * len(days),
            'market_average__moneyline_away_regulation__preplay__0min': [6.0] * len(days),
        },
    )
    return X, Y, O


def test_backtest_stakes_scaled_down_to_cash():
    """Scale a day's stakes down in proportion so they add up to the cash at its start."""
    X, Y, O = _make_one_value_bet_data([1, 2, 3, 4, 5, 5, 6, 6], [False] * 8)
    bettor = TestBettor(
        betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
        init_cash=1000.0,
        stake=600.0,
    )
    results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_jobs=1)
    assert results['Number of bets'].tolist() == [2, 2]
    assert results['Total staked'].tolist() == [1000.0, 1000.0]
    assert results['Final cash'].tolist() == [0.0, 0.0]
    assert results['Max drawdown percentage'].tolist() == [100.0, 100.0]


def test_backtest_cash_runs_out_stakes_nothing_more():
    """Stake nothing once the cash of a split reaches zero."""
    X, Y, O = _make_one_value_bet_data([1, 2, 3, 4, 5, 6, 7, 8], [True, True, True, True, False, True, False, True])
    bettor = TestBettor(
        betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
        init_cash=100.0,
        stake=ProportionalStaking(fraction=1.0),
    )
    results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_jobs=1)
    assert results['Total staked'].tolist() == [100.0, 100.0]
    assert results['Final cash'].tolist() == [0.0, 0.0]
    assert results['ROI percentage'].tolist() == [-100.0, -100.0]


def test_backtest_nothing_staked_zero_metrics():
    """Report zero staked metrics for a split without value bets."""
    X, Y, O = _make_one_value_bet_data([1, 2, 3, 4, 5, 6, 7, 8], [False] * 8)
    O[:] = 2.0
    bettor = TestBettor(
        betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
    )
    results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_jobs=1)
    for column in ('Total staked', 'Yield percentage', 'ROI percentage', 'Max drawdown percentage'):
        assert results[column].tolist() == [0.0, 0.0], column
    assert results['Final cash'].tolist() == [1e4, 1e4]


def test_backtest_strategy_of_your_own():
    """Stake what a strategy of the user's own returns."""
    assert Y_ENGLAND is not None
    bettor = OddsComparisonBettor(stake=_OneUnit())
    results = backtest(bettor, X_ENGLAND, Y_ENGLAND, O_ENGLAND, cv=TimeSeriesSplit(2), n_jobs=1)
    assert results['Total staked'].tolist() == results['Number of bets'].astype(float).tolist()


@pytest.mark.parametrize(
    ('staking', 'message'),
    [
        (_Negative(), 'Stakes must not be negative'),
        (_Everywhere(), 'placed a stake on a bet that is not a value bet'),
        (_WrongShape(), 'must be numbers of the shape of the value bets'),
    ],
)
def test_backtest_invalid_stakes_raise_value_error(staking, message):
    """Raise a value error naming the strategy whose stakes break the staking contract."""
    assert Y_ENGLAND is not None
    bettor = OddsComparisonBettor(stake=staking)
    with pytest.raises(ValueError, match=re.escape(type(staking).__name__)) as error:
        backtest(bettor, X_ENGLAND, Y_ENGLAND, O_ENGLAND, cv=TimeSeriesSplit(2), n_jobs=1)
    assert message in str(error.value)


def test_backtest_result_columns_three_markets():
    """Order the columns as the unit metrics, the staked metrics, then the metrics per market."""
    bettor = TestBettor(
        betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
    )
    results = backtest(bettor, X_train, Y_train, O_train, cv=TimeSeriesSplit(2), n_jobs=1)
    assert list(results.index.names) == ['Training start', 'Training end', 'Testing start', 'Testing end']
    assert list(results.columns) == [
        'Number of betting days',
        'Number of bets',
        'Yield percentage per bet',
        'Total staked',
        'Yield percentage',
        'ROI percentage',
        'Final cash',
        'Max drawdown percentage',
        'Sharpe ratio',
        'Sharpe ratio (unit stakes)',
        'Number of bets (moneyline_home_regulation)',
        'Number of bets (moneyline_draw_regulation)',
        'Number of bets (moneyline_away_regulation)',
        'Yield percentage per bet (moneyline_home_regulation)',
        'Yield percentage per bet (moneyline_draw_regulation)',
        'Yield percentage per bet (moneyline_away_regulation)',
    ]


def test_backtest_kelly_staking_sharpe_ratios_finite():
    """Report both Sharpe ratios as finite numbers for a Kelly strategy."""
    assert Y_ENGLAND is not None
    bettor = OddsComparisonBettor(stake=KellyStaking())
    results = backtest(bettor, X_ENGLAND, Y_ENGLAND, O_ENGLAND, cv=TimeSeriesSplit(2), n_jobs=1)
    assert np.isfinite(results['Sharpe ratio']).all()
    assert np.isfinite(results['Sharpe ratio (unit stakes)']).all()
    assert (results['Total staked'] > 0).all()


def test_backtest_results_schema_rejects_negative_total_staked():
    """Reject a results frame whose total staked is negative."""
    assert Y_ENGLAND is not None
    results = backtest(OddsComparisonBettor(), X_ENGLAND, Y_ENGLAND, O_ENGLAND, cv=TimeSeriesSplit(2), n_jobs=1)
    BACKTEST_RESULTS_SCHEMA.validate(results)
    results['Total staked'] = -1.0
    with pytest.raises(SchemaError, match='Total staked'):
        BACKTEST_RESULTS_SCHEMA.validate(results)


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


def test_backtest_search_over_markets_leaves_unbet_markets_empty():
    """Leave the metrics of a market empty in a split whose best bettor did not bet it."""
    bgscv = BettorGridSearchCV(
        TestBettor(),
        {'betting_markets': [['moneyline_draw_regulation'], ['moneyline_home_regulation']]},
        cv=TimeSeriesSplit(2),
    )
    results = backtest(bgscv, X_train, Y_train, O_train, cv=TimeSeriesSplit(3), n_jobs=1)
    assert (
        results[['Number of bets (moneyline_draw_regulation)', 'Number of bets (moneyline_home_regulation)']]
        .isna()
        .any()
        .all()
    )
    BACKTEST_RESULTS_SCHEMA.validate(results)


@pytest.mark.parametrize(
    'betting_markets',
    [['moneyline_home_regulation'], ['moneyline_home_regulation', 'moneyline_draw_regulation'], None],
)
def test_backtest_any_number_of_markets(betting_markets):
    """Test a bettor betting on one market works, as one betting on all of them does."""
    dataloader = DataLoader(
        param_grid={'league': ['England']},
        stats=SampleSoccerStats(),
        odds=SampleSoccerOdds(),
        odds_type='market_average',
    )
    X, Y, O = dataloader.extract_train_data()
    bettor = OddsComparisonBettor(alpha=0.03, betting_markets=betting_markets)
    assert not backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2)).empty


def test_backtest_push_returns_stake():
    """Test a value bet that settles void returns its stake, so it counts as a bet of zero return."""
    X, Y, O = build_totals_data([0.5] * 6)
    bettor = PushBettor(betting_markets=['total_over_regulation', 'total_under_regulation'], init_cash=1000.0)
    results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_jobs=1)
    assert (results['Number of bets'] > 0).all()
    assert (results['Yield percentage per bet'] == 0).all()
    assert (results['Final cash'] == bettor.init_cash).all()
