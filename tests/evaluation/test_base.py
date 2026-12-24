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
    derive_complementary_events,
    derive_market_base,
    find_latest_odds_column,
)
from tests.evaluation import O_train, TestBettor, X_train, Y_train


def test_derive_market_base():
    """Test the market base helper drops the status/time suffix."""
    assert derive_market_base('home_win__postplay__0min') == 'home_win'
    assert derive_market_base('over_2.5__inplay__60min') == 'over_2.5'


def test_find_latest_odds_column():
    """Test the latest odds column helper picks the most recent snapshot."""
    columns = [
        'bet365__home_win__preplay__0min',
        'bet365__home_win__inplay__90min',
        'bet365__home_win__inplay__30min',
        'market_average__home_win__inplay__60min',
    ]
    assert find_latest_odds_column(columns, 'home_win', provider='bet365') == 'bet365__home_win__inplay__90min'
    assert find_latest_odds_column(columns, 'draw') is None


def test_abstract_class_raise_error():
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
    Y = Y_train.rename(columns={'home_win__postplay__0min': 'home_win'})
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
    O = O_train.rename(columns={O_train.columns[0]: 'home_win__postplay__0min'})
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


@pytest.mark.parametrize('betting_markets', ['home_win', ('home_win', 'draw')])
def test_fit_betting_markets_raise_type_error(betting_markets):
    """Test raising an error on the wrong betting markets type."""
    bettor = TestBettor(betting_markets=betting_markets)
    msg = re.escape('Parameter `betting_markets` should be a list of betting market names.')
    with pytest.raises(TypeError, match=msg):
        bettor.fit(X_train, Y_train)


@pytest.mark.parametrize('betting_markets', [['not_a_market'], ['home_win', 'unknown']])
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


@pytest.mark.parametrize('betting_markets', [['draw', 'away_win'], ['home_win']])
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


SOCCER = ['home_win', 'draw', 'away_win', 'over_2.5', 'under_2.5']
BASKETBALL = ['home_win', 'away_win', 'over_220.5', 'under_220.5']
BOTH_GROUPS = 2


def test_derive_complementary_events_group_the_outcome_of_a_match():
    """Test the outcome group is whichever of a home win, a draw and an away win the data carries."""
    assert ['home_win', 'draw', 'away_win'] in derive_complementary_events(SOCCER)


def test_derive_complementary_events_group_a_line_at_whatever_it_is():
    """Test over and under are complementary at any line, not only at the ones named in advance."""
    assert ['over_1.5', 'under_1.5'] in derive_complementary_events(['over_1.5', 'under_1.5'])
    assert ['over_220.5', 'under_220.5'] in derive_complementary_events(BASKETBALL)


def test_derive_complementary_events_have_no_draw_when_the_data_has_none():
    """Test a sport that cannot be drawn has a two-way outcome, which is derived rather than declared."""
    assert ['home_win', 'away_win'] in derive_complementary_events(BASKETBALL)
    assert len(derive_complementary_events(BASKETBALL)) == BOTH_GROUPS


def test_a_home_win_and_an_away_win_are_not_complementary_when_a_draw_exists():
    """Test they are complementary in a sport that cannot be drawn and are not in one that can.

    Only the data knows which sport it is, which is why the groups cannot be named in advance.
    """
    assert ['home_win', 'away_win'] not in derive_complementary_events(SOCCER)


def test_an_unknown_line_no_longer_breaks_a_bet(bettor_data):
    """Test a market outside the ones named in advance can be bet on.

    It used to be dropped from every group, so nothing was left to bet and the bet failed to be built at all.
    """
    X, Y, O = bettor_data(['over_1.5', 'under_1.5'])
    bettor = ClassifierBettor(DummyClassifier(strategy='prior')).fit(X, Y, O)
    value_bets = bettor.bet(X, O)
    assert value_bets.shape == (len(X), 2)


def test_the_probabilities_of_a_line_are_normalized(bettor_data):
    """Test the probabilities of a market outside the ones named in advance sum to one."""
    X, Y, O = bettor_data(['over_1.5', 'under_1.5'])
    bettor = ClassifierBettor(DummyClassifier(strategy='prior')).fit(X, Y, O)
    assert bettor.predict_proba(X).sum(axis=1) == pytest.approx(1.0)


@pytest.fixture
def bettor_data():
    """Build training data for a set of betting markets."""

    def build(markets, rows=4):
        index = pd.DatetimeIndex(pd.to_datetime([f'2024-01-0{row + 1}' for row in range(rows)]), name='date')
        X = pd.DataFrame({'feature': range(rows)}, index=index).astype(float)
        Y = pd.DataFrame(
            {f'{market}__postplay__0min': [row % 2 for row in range(rows)] for market in markets},
            index=index,
        )
        O = pd.DataFrame({f'market_average__{market}__postplay__0min': [1.9] * rows for market in markets}, index=index)
        return X, Y, O

    return build


class ReversedGroupsBettor(TestBettor):
    """Test bettor whose complementary groups list the over/under group before the result group."""

    __test__ = False
    COMPLEMENTARY_EVENTS: ClassVar[list[list[str]] | None] = [
        ['over_2.5', 'under_2.5'],
        ['home_win', 'draw', 'away_win'],
    ]


class PartialGroupsBettor(TestBettor):
    """Test bettor whose complementary groups leave out the over/under markets."""

    __test__ = False
    COMPLEMENTARY_EVENTS: ClassVar[list[list[str]] | None] = [['home_win', 'draw', 'away_win']]


def test_bet_columns_follow_betting_markets_whatever_the_group_order():
    """Test the value bets keep the order of the betting markets when the groups are ordered against it."""
    expected = TestBettor().fit(X_train, Y_train).bet(X_train, O_train)
    reversed_bettor = ReversedGroupsBettor().fit(X_train, Y_train)
    assert list(reversed_bettor.betting_markets_[:3]) == ['home_win', 'draw', 'away_win']
    np.testing.assert_array_equal(reversed_bettor.bet(X_train, O_train), expected)


def test_fit_market_outside_every_group_value_error():
    """Test fitting with a selected market that no complementary group holds names that market."""
    bettor = PartialGroupsBettor(betting_markets=['home_win', 'over_2.5'])
    with pytest.raises(ValueError, match=re.escape('over_2.5')):
        bettor.fit(X_train, Y_train)


def test_soccer_keeps_its_draw():
    """Test a second sport does not move the first one: soccer can be drawn and still is."""
    assert ['home_win', 'draw', 'away_win'] in derive_complementary_events(['home_win', 'draw', 'away_win'])
    assert ['home_win', 'away_win'] not in derive_complementary_events(['home_win', 'draw', 'away_win'])
