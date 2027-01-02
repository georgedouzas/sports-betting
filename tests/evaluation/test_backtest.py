"""Test the backtest of a bettor."""

import re
from typing import cast

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import TimeSeriesSplit

from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import (
    BaseStaking,
    BettorGridSearchCV,
    ClassifierBettor,
    KellyStaking,
    OddsComparisonBettor,
    ProportionalStaking,
    backtest,
)
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
from tests.evaluation import (
    O_ENGLAND,
    X_ENGLAND,
    Y_ENGLAND,
    O_train,
    PushBettor,
    TestBettor,
    X_train,
    Y_train,
    build_totals_data,
)

CV_MSG = re.escape('Parameter `cv` should be a TimeSeriesSplit cross-validator object.')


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
ALPHA = 0.03

BETTING_DAYS = [44, 40]

MONEYLINE_MARKETS = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
YIELDS = ['Yield percentage per bet', 'Yield percentage']
BOUNDS = [f'{name} {side} bound' for name in YIELDS for side in ('lower', 'upper')]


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


class _Infinite(BaseStaking):
    """Stake an infinite amount on every value bet."""

    def compute_stakes(self, probabilities, odds, value_bets, cash):
        return np.where(value_bets, np.inf, 0.0)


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


def test_backtest_rows_sharing_date_keep_order():
    """Test the splits are those of `X` as given, so matches sharing a kick-off time stay in their split."""
    cv = TimeSeriesSplit(n_splits=3)
    results = backtest(OddsComparisonBettor(alpha=ALPHA), X_train, Y_train, O_train, cv=cv, n_jobs=1)
    own = []
    for train, test in cv.split(X_train):
        bettor = OddsComparisonBettor(alpha=ALPHA).fit(X_train.iloc[train], Y_train.iloc[train], O_train.iloc[train])
        own.append(int(np.asarray(bettor.bet(X_train.iloc[test], O_train.iloc[test])).sum()))
    assert results['Number of bets'].tolist() == own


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
        (_Infinite(), 'Stakes must be finite'),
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


@pytest.mark.parametrize(
    'betting_markets',
    [['moneyline_home_regulation'], ['moneyline_home_regulation', 'moneyline_draw_regulation'], None],
)
def test_backtest_any_number_of_markets(betting_markets):
    """Test a bettor betting on one market works, as one betting on all of them does."""
    dataloader = DataLoader(
        param_grid={'league': ['England']},
        stats=SampleSoccerStatsSource(),
        odds=SampleSoccerOddsSource(),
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


@pytest.mark.parametrize(
    ('params', 'error', 'name'),
    [
        ({'n_resamples': -1}, ValueError, 'n_resamples'),
        ({'n_resamples': 10.0}, TypeError, 'n_resamples'),
        ({'n_resamples': 100, 'confidence_level': 1.0}, ValueError, 'confidence_level'),
        ({'n_resamples': 100, 'confidence_level': 0.0}, ValueError, 'confidence_level'),
        ({'confidence_level': '0.95'}, TypeError, 'confidence_level'),
        ({'random_state': 'seed'}, ValueError, 'seed'),
    ],
)
def test_backtest_invalid_resampling_params_raise_error(params, error, name):
    """Raise an error naming the resampling parameter that is out of its range or type."""
    with pytest.raises(error, match=name):
        backtest(TestBettor(), X_train, Y_train, O_train, cv=TimeSeriesSplit(2), n_jobs=1, **params)


def test_backtest_default_has_no_bounds():
    """Leave the columns and the global random state as they are when nothing is resampled."""
    _, before, *_ = np.random.get_state()
    results = backtest(TestBettor(), X_train, Y_train, O_train, cv=TimeSeriesSplit(2), n_jobs=1)
    _, after, *_ = np.random.get_state()
    assert not [column for column in results.columns if column.endswith('bound')]
    assert (before == after).all()


def test_backtest_resampling_adds_bounds_after_yields():
    """Place each pair of bounds after its yield and leave every other column unchanged."""
    bettor = OddsComparisonBettor(alpha=ALPHA)
    plain = backtest(bettor, X_ENGLAND, Y_ENGLAND, O_ENGLAND, cv=TimeSeriesSplit(2), n_jobs=1)
    results = backtest(
        bettor,
        X_ENGLAND,
        Y_ENGLAND,
        O_ENGLAND,
        cv=TimeSeriesSplit(2),
        n_jobs=1,
        n_resamples=1000,
        random_state=0,
    )
    for name in YIELDS:
        position = results.columns.get_loc(name)
        assert list(results.columns[position + 1 : position + 3]) == [f'{name} lower bound', f'{name} upper bound']
        assert (results[f'{name} lower bound'] < results[name]).all()
        assert (results[f'{name} upper bound'] > results[name]).all()
    pd.testing.assert_frame_equal(results.drop(columns=BOUNDS), plain)


def test_backtest_resampling_keeps_bets_of_day_together():
    """Draw whole days, so a day of wins and a day of losses give the yields two days can give."""
    X, Y, O = _make_one_value_bet_data([1, 2, 3, 4, 5, 6, 6, 7, 7], [False] * 5 + [True, True, False, False])
    X.index += pd.to_timedelta([0, 0, 0, 0, 0, 0, 3, 0, 3], unit='h')
    bettor = TestBettor(
        betting_markets=MONEYLINE_MARKETS,
        init_cash=1000.0,
        stake=ProportionalStaking(fraction=0.25),
    )
    params = {'cv': TimeSeriesSplit(2, test_size=4), 'n_jobs': 1, 'n_resamples': 1000, 'random_state': 0}
    wide = backtest(bettor, X, Y, O, **params).iloc[-1]
    narrow = backtest(bettor, X, Y, O, confidence_level=0.4, **params).iloc[-1]
    assert wide[BOUNDS].tolist() == [-100.0, 500.0, -100.0, 500.0]
    assert narrow[YIELDS].tolist() == [200.0, 33.3]
    assert narrow[BOUNDS].tolist() == [200.0, 200.0, 33.3, 33.3]


@pytest.mark.parametrize('days', [[1, 2, 3, 4, 5, 5, 5], [1, 2, 3, 4, 5, 6, 7]])
def test_backtest_resampling_one_betting_day_bounds_equal_yield(days):
    """Close the bounds on the yield where a split bets on one date, whether or not it holds dates without a bet."""
    X, Y, O = _make_one_value_bet_data(days, [False, False, False, False, True, False, False])
    O[X.index.day.isin([6, 7])] = 2.0
    bettor = TestBettor(betting_markets=MONEYLINE_MARKETS)
    cv = TimeSeriesSplit(2, test_size=3)
    results = backtest(bettor, X, Y, O, cv=cv, n_jobs=1, n_resamples=200, random_state=0).iloc[-1]
    for name in YIELDS:
        assert results[name] > 0
        assert results[f'{name} lower bound'] == results[f'{name} upper bound'] == results[name]


def test_backtest_resampling_nothing_staked_zero_bounds():
    """Report zero bounds for a split without value bets."""
    X, Y, O = _make_one_value_bet_data([1, 2, 3, 4, 5, 6, 7, 8], [False] * 8)
    O[:] = 2.0
    bettor = TestBettor(betting_markets=MONEYLINE_MARKETS)
    results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_jobs=1, n_resamples=200, random_state=0)
    assert (results[BOUNDS] == 0.0).all().all()


def test_backtest_resampling_same_seed_any_n_jobs():
    """Give the same bounds for the same seed whatever the number of workers, and others for another seed."""
    bettor = OddsComparisonBettor(alpha=ALPHA)
    data = (bettor, X_ENGLAND, Y_ENGLAND, O_ENGLAND)
    serial, parallel, other = (
        backtest(*data, cv=TimeSeriesSplit(2), n_jobs=n_jobs, n_resamples=200, random_state=seed)
        for n_jobs, seed in ((1, 0), (2, 0), (1, 1))
    )
    pd.testing.assert_frame_equal(serial, parallel)
    assert not serial[BOUNDS].equals(other[BOUNDS])


def test_backtest_resampling_splits_draw_their_own_days():
    """Resample two splits that hold the same bets with a seed each, so their bounds differ."""
    wins = [True, False, False, True, False, False, False, True, False, False]
    X, Y, O = _make_one_value_bet_data(list(range(1, 31)), wins * 3)
    bettor = TestBettor(betting_markets=MONEYLINE_MARKETS)
    cv = TimeSeriesSplit(2, test_size=10)
    results = backtest(bettor, X, Y, O, cv=cv, n_jobs=1, n_resamples=25, random_state=0)
    first, second = results['Yield percentage per bet']
    assert first == second
    assert len(results[BOUNDS].drop_duplicates()) == cv.get_n_splits()
