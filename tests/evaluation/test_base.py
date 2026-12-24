"""Test the base Bettor class."""

import re
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError

from sportsbet.evaluation import (
    BaseBettor,
    BaseStaking,
    ClassifierBettor,
    FixedStaking,
    KellyStaking,
    ProportionalStaking,
    derive_market_base,
    find_latest_odds_column,
)
from tests.evaluation import O_train, PushBettor, TestBettor, X_train, Y_train, build_totals_data


def test_derive_market_base():
    """Test the market base helper drops the status/time suffix."""
    assert derive_market_base('moneyline_home_regulation__postplay__0min') == 'moneyline_home_regulation'
    assert derive_market_base('total_over_1h__inplay__60min') == 'total_over_1h'


def test_find_latest_odds_column():
    """Test the latest odds column helper picks the most recent snapshot."""
    columns = [
        'bet365__moneyline_home_regulation__preplay__0min',
        'bet365__moneyline_home_regulation__inplay__90min',
        'bet365__moneyline_home_regulation__inplay__30min',
        'market_average__moneyline_home_regulation__inplay__60min',
    ]
    assert (
        find_latest_odds_column(columns, 'moneyline_home_regulation', provider='bet365')
        == 'bet365__moneyline_home_regulation__inplay__90min'
    )
    assert find_latest_odds_column(columns, 'moneyline_draw_regulation') is None


def test_base_bettor_abstract_raises():
    """Test abstract method missing implementation."""

    class IncompleteBettor(BaseBettor):
        pass

    with pytest.raises(TypeError, match="Can't instantiate abstract class IncompleteBettor"):
        IncompleteBettor()


def test_fit_input_output_data_length_value_error():
    """Test raising an error on inconsistent data length."""
    bettor = TestBettor()
    with pytest.raises(ValueError, match='inconsistent numbers of samples'):
        bettor.fit(X_train.iloc[:-1], Y_train)


def test_bet_input_odds_data_length_value_error():
    """Test raising an error on inconsistent data length."""
    bettor = TestBettor()
    bettor.fit(X_train, Y_train)
    with pytest.raises(ValueError, match='inconsistent numbers of samples'):
        bettor.bet(X_train.iloc[:-1], O_train)


@pytest.mark.parametrize('X', [X_train.to_numpy(), pd.DataFrame(X_train.to_numpy())])
def test_fit_input_data_type_error(X):
    """Test raising an error on the wrong input data."""
    bettor = TestBettor()
    with pytest.raises(TypeError, match=re.escape('Input data `X` should be pandas dataframe with a date index.')):
        bettor.fit(X, Y_train)


@pytest.mark.parametrize('Y', [Y_train.to_numpy(), Y_train.to_numpy().tolist()])
def test_fit_output_data_type_error(Y):
    """Test raising an error on the wrong output data."""
    bettor = TestBettor()
    with pytest.raises(TypeError, match=re.escape('Output data `Y` should be pandas dataframe.')):
        bettor.fit(X_train, Y)


def test_fit_output_data_cols_names_value_error():
    """Test raising an error on output columns that break the naming grammar."""
    Y = Y_train.rename(columns={'moneyline_home_regulation__postplay__0min': 'moneyline_home_regulation'})
    bettor = TestBettor()
    with pytest.raises(ValueError, match='Output data column names should follow a naming'):
        bettor.fit(X_train, Y)


@pytest.mark.parametrize('O', [O_train.to_numpy(), O_train.to_numpy().tolist()])
def test_fit_odds_data_type_error(O):
    """Test raising an error on the wrong odds data."""
    bettor = TestBettor()
    bettor.fit(X_train, Y_train)
    with pytest.raises(TypeError, match=re.escape('Odds data `O` should be pandas dataframe.')):
        bettor.bet(X_train, O)


def test_fit_odds_data_cols_names_value_error():
    """Test raising an error on odds columns that break the naming grammar."""
    O = O_train.rename(columns={O_train.columns[0]: 'moneyline_home_regulation__postplay__0min'})
    bettor = TestBettor()
    bettor.fit(X_train, Y_train)
    with pytest.raises(ValueError, match='Odds data column names should follow a naming'):
        bettor.bet(X_train, O)


def test_fit_odds_data_providers_value_error():
    """Test raising an error when odds columns mix providers."""
    renamed = O_train.columns[0].replace('market_average', 'other', 1)
    O = O_train.rename(columns={O_train.columns[0]: renamed})
    bettor = TestBettor()
    bettor.fit(X_train, Y_train)
    with pytest.raises(ValueError, match='Providers of odds data column names should be unique'):
        bettor.bet(X_train, O)


@pytest.mark.parametrize(
    'betting_markets',
    ['moneyline_home_regulation', ('moneyline_home_regulation', 'moneyline_draw_regulation')],
)
def test_fit_betting_markets_raise_type_error(betting_markets):
    """Test raising an error on the wrong betting markets type."""
    bettor = TestBettor(betting_markets=betting_markets)
    msg = re.escape('Parameter `betting_markets` should be a list of betting market names.')
    with pytest.raises(TypeError, match=msg):
        bettor.fit(X_train, Y_train)


@pytest.mark.parametrize('betting_markets', [['not_a_market'], ['moneyline_home_regulation', 'unknown']])
def test_fit_betting_markets_raise_value_error(betting_markets):
    """Test raising an error on the wrong betting markets value."""
    bettor = TestBettor(betting_markets=betting_markets)
    msg = re.escape('Parameter `betting_markets` does not contain valid names.')
    with pytest.raises(ValueError, match=msg):
        bettor.fit(X_train, Y_train)


@pytest.mark.parametrize('init_cash', [[4.5], 'init_cash'])
def test_fit_init_cash_raise_type_error(init_cash):
    """Test raising a type error on the fit method."""
    bettor = TestBettor(init_cash=init_cash)
    msg = f'init_cash must be an instance of {{float, int}}, not {type(init_cash).__name__}.'
    with pytest.raises(TypeError, match=msg):
        bettor.fit(X_train, Y_train)


@pytest.mark.parametrize('init_cash', [0.0, -30.0])
def test_fit_init_cash_raise_value_error(init_cash):
    """Test raising a value error on the fit method."""
    bettor = TestBettor(init_cash=init_cash)
    with pytest.raises(ValueError, match=f'init_cash == {init_cash}, must be > 0.0.'):
        bettor.fit(X_train, Y_train)


@pytest.mark.parametrize('stake', [[20.0], 'stake'])
def test_fit_stake_raise_type_error(stake):
    """Raise a type error for a stake that is neither a number nor a strategy."""
    bettor = TestBettor(stake=stake)
    msg = re.escape(f'stake must be a number or a `BaseStaking` strategy, not {type(stake).__name__}.')
    with pytest.raises(TypeError, match=msg):
        bettor.fit(X_train, Y_train)


@pytest.mark.parametrize('stake', [0.0, -30.0])
def test_fit_stake_raise_value_error(stake):
    """Raise a value error for a stake that is not positive."""
    bettor = TestBettor(stake=stake)
    with pytest.raises(ValueError, match=f'stake == {stake}, must be > 0.0.'):
        bettor.fit(X_train, Y_train)


def test_fit_default():
    """Use the market bases, the default cash and a fixed stake of fifty when nothing is given."""
    default_init_cash, default_staking = 1e4, FixedStaking(amount=50.0)
    bettor = TestBettor()
    bettor.fit(X_train, Y_train)
    expected = np.array([derive_market_base(col) for col in Y_train.columns])
    assert np.array_equal(bettor.betting_markets_, expected)
    assert bettor.init_cash_ == default_init_cash
    assert isinstance(bettor.staking_, FixedStaking)
    assert bettor.staking_.get_params() == default_staking.get_params()


def test_fit_number_stake_becomes_fixed_staking():
    """Turn a number given as the stake into a fixed staking strategy of that amount."""
    bettor = TestBettor(stake=20).fit(X_train, Y_train)
    assert isinstance(bettor.staking_, FixedStaking)
    assert bettor.staking_.get_params() == FixedStaking(amount=20.0).get_params()


def test_fit_strategy_stake_is_cloned():
    """Keep the strategy the user passed as the stake and fit a clone of it."""
    staking = KellyStaking(fraction=0.25)
    bettor = TestBettor(stake=staking).fit(X_train, Y_train)
    assert bettor.stake is staking
    assert isinstance(bettor.staking_, KellyStaking)
    assert bettor.staking_ is not staking
    assert bettor.staking_.get_params() == staking.get_params()


@pytest.mark.parametrize(
    ('staking', 'name'),
    [
        (KellyStaking(fraction=2.0), 'fraction'),
        (KellyStaking(max_fraction=0.0), 'max_fraction'),
        (ProportionalStaking(fraction=1.5), 'fraction'),
        (FixedStaking(amount=-1.0), 'amount'),
    ],
)
def test_fit_strategy_invalid_parameter_raise_value_error(staking, name):
    """Raise a value error naming the invalid parameter of a staking strategy."""
    with pytest.raises(ValueError, match=f'{name} == '):
        TestBettor(stake=staking).fit(X_train, Y_train)


def test_fit_strategy_parameter_wrong_type_raise_type_error():
    """Raise a type error for a staking parameter that is not a number."""
    with pytest.raises(TypeError, match='fraction must be an instance of'):
        TestBettor(stake=KellyStaking(fraction='half')).fit(X_train, Y_train)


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


@pytest.mark.parametrize(
    'betting_markets',
    [['moneyline_draw_regulation', 'moneyline_away_regulation'], ['moneyline_home_regulation']],
)
def test_fit_betting_markets(betting_markets):
    """Test the fit method and betting markets subset."""
    bettor = TestBettor(betting_markets=betting_markets)
    bettor.fit(X_train, Y_train)
    assert np.array_equal(bettor.betting_markets_, betting_markets)
    assert len(bettor.feature_names_out_) == len(betting_markets)


def test_bet_no_fit():
    """Test the bet method if the bettor is not fitted."""
    bettor = TestBettor()
    with pytest.raises(NotFittedError):
        bettor.bet(X_train, O_train)


def test_bet_shape_and_dtype():
    """Test the bet method returns a boolean matrix aligned to the betting markets."""
    bettor = TestBettor()
    bettor.fit(X_train, Y_train)
    B = bettor.bet(X_train, O_train)
    assert B.shape == (len(X_train), bettor.betting_markets_.size)
    assert B.dtype == bool


SOCCER = [
    'moneyline_home_regulation',
    'moneyline_draw_regulation',
    'moneyline_away_regulation',
    'total_over_regulation',
    'total_under_regulation',
]
BASKETBALL = ['moneyline_home_game', 'moneyline_away_game', 'total_over_game', 'total_under_game']


def test_fit_complementary_events_soccer_markets(bettor_data):
    """Test the soccer markets group as the three moneyline markets and the two totals."""
    bettor = TestBettor().fit(*bettor_data(SOCCER)[:2])
    assert bettor.complementary_events_ == [SOCCER[:3], SOCCER[3:]]


def test_fit_complementary_events_sport_without_draw(bettor_data):
    """Test a sport that cannot be drawn has a two-way moneyline, which is derived rather than declared."""
    bettor = TestBettor().fit(*bettor_data(BASKETBALL)[:2])
    assert bettor.complementary_events_ == [BASKETBALL[:2], BASKETBALL[2:]]


def test_fit_complementary_events_lone_market(bettor_data):
    """Test a lone market belongs to no group."""
    bettor = TestBettor(betting_markets=['moneyline_draw_regulation'])
    with pytest.raises(ValueError, match='moneyline_draw_regulation'):
        bettor.fit(*bettor_data(['moneyline_draw_regulation'])[:2])


def test_bet_handles_unnamed_line_market(bettor_data):
    """Test a market outside the ones named in advance can be bet on."""
    X, Y, O = bettor_data(['total_over_1h', 'total_under_1h'])
    bettor = ClassifierBettor(DummyClassifier(strategy='prior')).fit(X, Y, O)
    value_bets = bettor.bet(X, O)
    assert value_bets.shape == (len(X), 2)


def test_predict_proba_line_group_not_scaled(bettor_data):
    """Test the win probabilities of a line group are not scaled, since a push wins neither side."""
    X, Y, O = bettor_data(['total_over_1h', 'total_under_1h'])
    bettor = TestBettor().fit(X, Y, O)
    assert bettor.predict_proba(X).sum(axis=1) == pytest.approx(1.2)


def test_predict_proba_moneyline_group_scaled(bettor_data):
    """Test the win probabilities of a moneyline group are scaled to sum to one."""
    X, Y, O = bettor_data(SOCCER[:3])
    assert TestBettor().fit(X, Y, O).predict_proba(X).sum(axis=1) == pytest.approx(1.0)


class ReversedGroupsBettor(TestBettor):
    """Test bettor whose complementary groups list the over/under group before the result group."""

    __test__ = False
    COMPLEMENTARY_EVENTS: ClassVar[list[list[str]] | None] = [
        ['total_over_regulation', 'total_under_regulation'],
        ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
    ]


class PartialGroupsBettor(TestBettor):
    """Test bettor whose complementary groups leave out the over/under markets."""

    __test__ = False
    COMPLEMENTARY_EVENTS: ClassVar[list[list[str]] | None] = [
        ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
    ]


def test_bet_columns_follow_betting_markets_whatever_the_group_order():
    """Test the value bets keep the order of the betting markets when the groups are ordered against it."""
    expected = TestBettor().fit(X_train, Y_train).bet(X_train, O_train)
    reversed_bettor = ReversedGroupsBettor().fit(X_train, Y_train)
    assert list(reversed_bettor.betting_markets_[:3]) == [
        'moneyline_home_regulation',
        'moneyline_draw_regulation',
        'moneyline_away_regulation',
    ]
    np.testing.assert_array_equal(reversed_bettor.bet(X_train, O_train), expected)


def test_fit_market_outside_every_group_value_error():
    """Test fitting with a selected market that no complementary group holds names that market."""
    bettor = PartialGroupsBettor(betting_markets=['moneyline_home_regulation', 'total_over_regulation'])
    with pytest.raises(ValueError, match=re.escape('total_over_regulation')):
        bettor.fit(X_train, Y_train)


class BttsBettor(TestBettor):
    """Test bettor of a market outside the market model, grouped by its class."""

    __test__ = False
    COMPLEMENTARY_EVENTS: ClassVar[list[list[str]] | None] = [['btts_yes', 'btts_no']]


def test_fit_custom_market_grouped_by_class(bettor_data):
    """Test a market outside the market model belongs to a group through `COMPLEMENTARY_EVENTS`."""
    X, Y, O = bettor_data(['btts_yes', 'btts_no'])
    bettor = BttsBettor(betting_markets=['btts_yes', 'btts_no']).fit(X, Y, O)
    assert bettor.bet(X, O).shape == (len(X), 2)


def test_fit_lone_market_has_no_group(bettor_data):
    """Test a lone market leaves the groups empty, so the fit names it."""
    bettor = TestBettor()
    with pytest.raises(ValueError, match='moneyline_draw_regulation'):
        bettor.fit(*bettor_data(['moneyline_draw_regulation'])[:2])
    assert bettor.complementary_events_ == []


def test_predict_void_share_before_fit_not_fitted_error():
    """Test the void share cannot be predicted before fit."""
    with pytest.raises(NotFittedError):
        TestBettor().predict_void_share(X_train)


def test_predict_void_share_two_outcome_markets_zero():
    """Test markets that cannot be void have a void share of zero."""
    bettor = ClassifierBettor(DummyClassifier(strategy='prior')).fit(X_train, Y_train, O_train)
    void_shares = bettor.predict_void_share(X_train)
    assert void_shares.shape == (len(X_train), bettor.betting_markets_.size)
    assert not void_shares.any()


def test_predict_void_share_empty_input():
    """Test an empty input gives zero rows."""
    bettor = TestBettor().fit(X_train, Y_train)
    assert bettor.predict_void_share(X_train.iloc[:0]).shape == (0, bettor.betting_markets_.size)


def test_bet_likely_push_worth_less_than_win():
    """Test a push is valued at the stake it returns, so 1.9 times 0.45 plus 0.2 is a value bet."""
    X, Y, O = build_totals_data([1.0, 0.0, 0.5, 1.0])
    value_bets = PushBettor().fit(X, Y, O).bet(X, O)
    assert value_bets[:, 0].all()
    assert not value_bets[:, 1].any()


def test_classes_line_market_can_be_void():
    """Test the classes of a line market include the void settlement."""
    X, Y, O = build_totals_data([1.0, 0.0, 0.5, 1.0])
    bettor = ClassifierBettor(DummyClassifier(strategy='prior')).fit(X, Y, O)
    assert bettor.classes_[0].tolist() == [0.0, 0.5, 1.0]
