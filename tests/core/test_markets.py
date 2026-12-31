"""Tests for the market model."""

import numpy as np
import pandas as pd
import pytest

from sportsbet.core import (
    Market,
    compute_implied_probabilities,
    compute_unit_returns,
    convert_odds,
    group_markets,
    is_line,
    is_market,
    parse_market,
    settle_markets,
    split_settled_values,
)

BASKETBALL_QUARTERS = {
    'home_score_first_quarter': [20],
    'home_score_second_quarter': [21],
    'home_score_third_quarter': [22],
    'home_score_fourth_quarter': [31],
    'away_score_first_quarter': [25],
    'away_score_second_quarter': [19],
    'away_score_third_quarter': [20],
    'away_score_fourth_quarter': [24],
}


MONEYLINE = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
TOTAL = ['total_over_regulation', 'total_under_regulation']


CORNERS_TOTAL = ['corners_total_over_regulation', 'corners_total_under_regulation']
REBOUNDS_QUARTERS = {
    'home_rebounds_first_quarter': [10],
    'home_rebounds_second_quarter': [12],
    'home_rebounds_third_quarter': [9],
    'home_rebounds_fourth_quarter': [11],
    'away_rebounds_first_quarter': [8],
    'away_rebounds_second_quarter': [9],
    'away_rebounds_third_quarter': [10],
    'away_rebounds_fourth_quarter': [10],
}


def regulation(home, away):
    """Build the regulation scores of soccer matches."""
    return pd.DataFrame({'home_score_regulation': home, 'away_score_regulation': away})


def corners(home, away):
    """Build the regulation corners of soccer matches."""
    return pd.DataFrame({'home_corners_regulation': home, 'away_corners_regulation': away})


def test_parse_market_soccer_moneyline():
    """Test a soccer moneyline reads as its kind, side and period."""
    assert parse_market('moneyline_draw_regulation') == Market('moneyline', 'draw', 'regulation')


def test_parse_market_names_side_kind_lacks():
    """Test a side the kind does not have is refused by name."""
    with pytest.raises(ValueError, match='`home`'):
        parse_market('total_home_game')


@pytest.mark.parametrize('name', ['moneyline_home', 'win_home_game', 'moneyline_home_5q'])
def test_parse_market_refuses_name_outside_vocabulary(name):
    """Test a name of the wrong length, kind or period is refused."""
    with pytest.raises(ValueError, match=name):
        parse_market(name)


def test_parse_market_corners_total():
    """Test the words in front of the kind are the statistic, and a market without them is on the score."""
    assert parse_market('corners_total_over_first_half') == Market('total', 'over', 'first_half', 'corners')
    assert parse_market('total_over_first_half').statistic == 'score'


def test_parse_market_statistic_of_several_words():
    """Test a statistic may hold several words."""
    assert parse_market('shots_on_target_spread_home_regulation') == Market(
        'spread',
        'home',
        'regulation',
        'shots_on_target',
    )


def test_parse_market_refuses_score_prefix():
    """Test the score is written without a prefix, so a market has one name."""
    with pytest.raises(ValueError, match=r'`score`.*`total_over_regulation`'):
        parse_market('score_total_over_regulation')


@pytest.mark.parametrize('name', ['Corners_total_over_regulation', 'corners__total_over_regulation'])
def test_parse_market_refuses_statistic_outside_snake_case(name):
    """Test a statistic that is not snake case is refused by name."""
    with pytest.raises(ValueError, match='snake case'):
        parse_market(name)


def test_parse_market_canonical_name_and_line():
    """Test a market gives back its name and the column of its line, and a moneyline has none."""
    market = parse_market('rebounds_spread_home_game')
    assert (market.name, market.line) == ('rebounds_spread_home_game', 'rebounds_spread_line_game')
    assert (parse_market('total_over_regulation').line, parse_market('moneyline_home_game').line) == (
        'total_line_regulation',
        None,
    )


def test_is_market_false_outside_grammar():
    """Test a name outside the grammar is not a market."""
    assert not is_market('both_teams_to_score')
    assert is_market('spread_away_first_quarter')


def test_is_line_only_line_columns():
    """Test a line of a line market is a line, and a price or a moneyline line is not."""
    assert is_line('spread_line_first_half')
    assert not is_line('total_over_regulation')
    assert not is_line('moneyline_line_game')


def test_is_line_statistic_line():
    """Test the line of a statistic market carries its prefix."""
    assert is_line('corners_total_line_regulation')
    assert not is_line('corners_total_over_regulation')
    assert not is_line('corners_moneyline_line_regulation')


def test_settle_markets_overtime_counts_in_game_only():
    """Test overtime decides the game and not the regulation time."""
    scores = pd.DataFrame(
        {
            'home_score_regulation': [80],
            'away_score_regulation': [80],
            'home_score_overtime': [10],
            'away_score_overtime': [5],
        },
    )
    settled = settle_markets(scores, None, ['moneyline_home_game', 'moneyline_draw_regulation'])
    assert settled.iloc[0].tolist() == [1.0, 1.0]


def test_settle_markets_game_without_overtime_is_regulation():
    """Test a game without an overtime column settles on the regulation time."""
    settled = settle_markets(regulation([90], [85]), None, ['moneyline_home_game'])
    assert settled.iloc[0, 0] == 1.0


def test_settle_markets_first_half_from_quarters():
    """Test the first half adds the first two quarters."""
    scores = pd.DataFrame(BASKETBALL_QUARTERS)
    lines = pd.DataFrame({'total_line_first_half': [85.5]})
    settled = settle_markets(
        scores,
        lines,
        ['total_over_first_half', 'moneyline_home_regulation', 'moneyline_home_second_half'],
    )
    assert settled.iloc[0].tolist() == [0.0, 1.0, 1.0]


def test_settle_markets_second_half_from_regulation_and_first_half():
    """Test the second half of soccer is the regulation score less the first half."""
    scores = regulation([2], [2]).assign(home_score_first_half=[0], away_score_first_half=[2])
    settled = settle_markets(scores, None, ['moneyline_home_second_half'])
    assert settled.iloc[0, 0] == 1.0


def test_settle_markets_regulation_from_periods():
    """Test hockey regulation adds its three periods."""
    scores = pd.DataFrame(
        {
            f'{side}_score_{period}': [1]
            for side in ('home', 'away')
            for period in ('first_period', 'second_period', 'third_period')
        },
    )
    assert settle_markets(scores, None, ['moneyline_draw_regulation']).iloc[0, 0] == 1.0


def test_settle_markets_refuses_period_nobody_supplies():
    """Test a period that can be neither read nor derived is refused by market and period."""
    scores = regulation([1], [0]).assign(home_score_first_half=[1], away_score_first_half=[0])
    with pytest.raises(ValueError, match=r'total_over_first_quarter.*`first_quarter`'):
        settle_markets(scores, None, ['total_over_first_quarter'])


def test_settle_markets_three_way_moneyline():
    """Test exactly one side of a moneyline wins."""
    markets = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
    settled = settle_markets(regulation([2, 1, 0], [1, 1, 3]), None, markets)
    assert settled.to_numpy().tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_settle_markets_basketball_total_with_own_line():
    """Test a total compares the sum of the scores with the line of its match."""
    scores = pd.DataFrame({'home_score_game': [112], 'away_score_game': [109]})
    lines = pd.DataFrame({'total_line_game': [220.5]})
    assert settle_markets(scores, lines, ['total_over_game', 'total_under_game']).iloc[0].tolist() == [1.0, 0.0]


def test_settle_markets_favourite_covers():
    """Test a spread adds the home line to the home score."""
    scores = pd.DataFrame({'home_score_game': [110], 'away_score_game': [104]})
    lines = pd.DataFrame({'spread_line_game': [-4.5]})
    assert settle_markets(scores, lines, ['spread_home_game', 'spread_away_game']).iloc[0].tolist() == [1.0, 0.0]


def test_settle_markets_push_on_whole_line():
    """Test a result level with a whole line is void on both sides."""
    lines = pd.DataFrame({'total_line_regulation': [3.0]})
    settled = settle_markets(regulation([2], [1]), lines, ['total_over_regulation', 'total_under_regulation'])
    assert settled.iloc[0].tolist() == [0.5, 0.5]


def test_settle_markets_quarter_spread():
    """Test a quarter line settles as two half stakes."""
    lines = pd.DataFrame({'spread_line_regulation': [-0.25]})
    settled = settle_markets(regulation([1], [1]), lines, ['spread_home_regulation', 'spread_away_regulation'])
    assert settled.iloc[0].tolist() == [0.25, 0.75]


def test_settle_markets_every_settlement_has_value():
    """Test lost, half lost, void, half won and won settle as 0, 0.25, 0.5, 0.75 and 1."""
    lines = pd.DataFrame({'total_line_regulation': [3.5, 3.25, 3.0, 2.75, 2.5]})
    settled = settle_markets(regulation([2] * 5, [1] * 5), lines, ['total_over_regulation'])
    assert settled['total_over_regulation'].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_settle_markets_missing_without_line_or_score():
    """Test a match without a line, or without a score, has no settled value."""
    lines = pd.DataFrame({'total_line_regulation': [np.nan, 2.5]})
    settled = settle_markets(regulation([1, np.nan], [0, 0]), lines, ['total_over_regulation', 'moneyline_home_game'])
    assert settled.isna().to_numpy().tolist() == [[True, False], [True, True]]
    assert settle_markets(regulation([1], [0]), None, ['spread_home_regulation']).isna().all().all()


def test_settle_markets_corners_total_on_corners():
    """Test a corners total settles on the corners, and a goals total on the goals of the same matches."""
    counts = regulation([2], [1]).join(corners([6], [5]))
    lines = pd.DataFrame({'corners_total_line_regulation': [10.5], 'total_line_regulation': [2.5]})
    settled = settle_markets(counts, lines, [*CORNERS_TOTAL, 'total_over_regulation'])
    assert settled.iloc[0].tolist() == [1.0, 0.0, 1.0]


def test_settle_markets_corners_spread_quarter_line():
    """Test a corners handicap on a quarter line settles as two half stakes."""
    lines = pd.DataFrame({'corners_spread_line_regulation': [1.75]})
    settled = settle_markets(corners([4], [6]), lines, ['corners_spread_home_regulation'])
    assert settled.iloc[0, 0] == pytest.approx(0.25)


def test_settle_markets_statistic_half_from_quarters():
    """Test a statistic's first half adds its first two quarters."""
    lines = pd.DataFrame({'rebounds_total_line_first_half': [40.5]})
    settled = settle_markets(pd.DataFrame(REBOUNDS_QUARTERS), lines, ['rebounds_total_over_first_half'])
    assert settled.iloc[0, 0] == 0.0


def test_settle_markets_refuses_statistic_nobody_counts():
    """Test a statistic counted in neither its period nor its parts is refused by market, statistic and period."""
    with pytest.raises(ValueError, match=r'corners_total_over_regulation.*`corners`.*`regulation`'):
        settle_markets(regulation([1], [0]), None, ['corners_total_over_regulation'])


def test_split_settled_values_shares_sum_to_one():
    """Test a half win is half won and half void."""
    won, void, lost = split_settled_values([0.0, 0.25, 0.5, 0.75, 1.0])
    assert won.tolist() == [0.0, 0.0, 0.0, 0.5, 1.0]
    assert void.tolist() == [0.0, 0.5, 1.0, 0.5, 0.0]
    assert lost.tolist() == [1.0, 0.5, 0.0, 0.0, 0.0]


def test_compute_unit_returns_every_settlement():
    """Test the unit return of each settlement at decimal odds of two."""
    returns = compute_unit_returns([1.0, 0.75, 0.5, 0.25, 0.0], [2.0] * 5)
    assert returns.tolist() == [1.0, 0.5, 0.0, -0.5, -1.0]


def test_compute_unit_returns_binary_is_value_times_odds_minus_one():
    """Test the unit return of a bet that cannot void is its value times its odds minus one."""
    values, odds = np.array([0.0, 1.0, 1.0]), np.array([1.5, 2.2, 3.1])
    np.testing.assert_allclose(compute_unit_returns(values, odds), values * odds - 1)


def test_group_markets_soccer_markets():
    """Test the moneyline and the regulation totals form groups and a lone half total does not."""
    markets = [
        'moneyline_home_regulation',
        'moneyline_draw_regulation',
        'moneyline_away_regulation',
        'total_over_regulation',
        'total_under_regulation',
        'total_over_first_half',
    ]
    assert group_markets(markets) == [markets[:3], markets[3:5]]


def test_group_markets_orders_sides_and_skips_other_names():
    """Test the sides are ordered and a name outside the grammar is left out."""
    markets = ['moneyline_away_game', 'btts_yes', 'moneyline_home_game']
    assert group_markets(markets) == [['moneyline_home_game', 'moneyline_away_game']]


def test_group_markets_corners_apart_from_goals():
    """Test corners totals form a group of their own beside the goals totals."""
    assert group_markets([*TOTAL, *CORNERS_TOTAL]) == [TOTAL, CORNERS_TOTAL]


def test_compute_implied_probabilities_removes_margin_proportionally():
    """Test each group sums to 1, a share of its inverse prices, and a market in no group keeps its inverse price."""
    prices = pd.DataFrame([[2.0, 3.5, 4.0, 1.8, 2.0, 1.25]], columns=[*MONEYLINE, *TOTAL, 'btts_yes'])
    moneyline = [1 / 2.0, 1 / 3.5, 1 / 4.0]
    total = [1 / 1.8, 1 / 2.0]
    expected = pd.DataFrame(
        [[*(value / sum(moneyline) for value in moneyline), *(value / sum(total) for value in total), 1 / 1.25]],
        columns=prices.columns,
    )
    pd.testing.assert_frame_equal(compute_implied_probabilities(prices), expected)


def test_compute_implied_probabilities_missing_price_leaves_group_missing():
    """Test a group with a missing price is missing in every column, and the other groups are not."""
    prices = pd.DataFrame([[2.0, 3.5, 4.0, 1.8, np.nan]], columns=[*MONEYLINE, *TOTAL])
    probabilities = compute_implied_probabilities(prices)
    expected = pd.DataFrame(
        [[*compute_implied_probabilities(prices[MONEYLINE]).iloc[0], np.nan, np.nan]],
        columns=prices.columns,
    )
    pd.testing.assert_frame_equal(probabilities, expected)


def test_convert_odds_american_prices():
    """Test a positive and a negative American price convert to decimal."""
    assert convert_odds([150, -200], 'american').tolist() == [2.5, 1.5]


def test_convert_odds_fractional_prices():
    """Test a fractional price converts to one plus itself."""
    assert convert_odds([2.5], 'fractional').tolist() == [3.5]


def test_convert_odds_decimal_unchanged():
    """Test decimal prices are returned as they are."""
    assert convert_odds([1.8, np.nan], 'decimal')[0] == pytest.approx(1.8)


def test_convert_odds_refuses_unknown_format():
    """Test an unknown format is refused with the formats it accepts."""
    with pytest.raises(ValueError, match='decimal'):
        convert_odds([2.0], 'hongkong')
