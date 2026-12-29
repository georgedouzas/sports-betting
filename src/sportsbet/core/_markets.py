"""Name, settle and price the markets bookmakers offer on a match."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

MARKET_KINDS = {
    'moneyline': ('home', 'draw', 'away'),
    'total': ('over', 'under'),
    'spread': ('home', 'away'),
}
MARKET_SIDES = ('home', 'draw', 'away', 'over', 'under')
HALVES = ('first_half', 'second_half')
QUARTERS = ('first_quarter', 'second_quarter', 'third_quarter', 'fourth_quarter')
THIRDS = ('first_period', 'second_period', 'third_period')
OVERTIME = 'overtime'
MARKET_PERIODS = ('regulation', 'game', *HALVES, *QUARTERS, *THIRDS, OVERTIME)
LINE_KINDS = ('total', 'spread')
ODDS_FORMATS = ('decimal', 'american', 'fractional')
PERIOD_PARTS: dict[str, list[tuple[str, ...]]] = {
    HALVES[0]: [QUARTERS[:2]],
    HALVES[1]: [QUARTERS[2:]],
    'regulation': [HALVES, QUARTERS, THIRDS],
}
VOID = 0.5


class Market(NamedTuple):
    """The kind, the side and the period of a market."""

    kind: str
    side: str
    period: str


def parse_market(name: str) -> Market:
    """Read the kind, the side and the period of a market name.

    Args:
        name: A market name, `{kind}_{side}_{period}`, e.g. `moneyline_home_regulation`.

    Returns:
        The kind, the side and the period of the market.

    Raises:
        ValueError: If the name is not three tokens, or a token is outside the vocabulary.

    Examples:
        >>> from sportsbet.core import parse_market
        >>> parse_market('total_over_first_half')
        Market(kind='total', side='over', period='first_half')
    """
    tokens = name.split('_', len(Market._fields) - 1)
    if len(tokens) != len(Market._fields):
        msg = f'Market `{name}` is not named `{{kind}}_{{side}}_{{period}}`.'
        raise ValueError(msg)
    kind, side, period = tokens
    if kind not in MARKET_KINDS:
        msg = f'Market `{name}` has the kind `{kind}`, which is not one of {list(MARKET_KINDS)}.'
        raise ValueError(msg)
    if side not in MARKET_KINDS[kind]:
        sides = list(MARKET_KINDS[kind])
        msg = f'Market `{name}` has the side `{side}`, which `{kind}` does not have. Its sides are {sides}.'
        raise ValueError(msg)
    if period not in MARKET_PERIODS:
        msg = f'Market `{name}` has the period `{period}`, which is not one of {list(MARKET_PERIODS)}.'
        raise ValueError(msg)
    return Market(kind, side, period)


def is_market(name: str) -> bool:
    """Return whether a name follows the market grammar.

    Args:
        name: A column or market name.

    Returns:
        Whether `parse_market` accepts the name.

    Examples:
        >>> from sportsbet.core import is_market
        >>> is_market('spread_home_game'), is_market('both_teams_to_score')
        (True, False)
    """
    try:
        parse_market(name)
    except ValueError:
        return False
    return True


def is_line(name: str) -> bool:
    """Return whether a column holds the line of a line market, `total_line_<period>` or `spread_line_<period>`.

    Args:
        name: A column name.

    Returns:
        Whether the column is a line.

    Examples:
        >>> from sportsbet.core import is_line
        >>> is_line('total_line_regulation'), is_line('total_over_regulation')
        (True, False)
    """
    kind, _, period = name.partition('_line_')
    return kind in LINE_KINDS and period in MARKET_PERIODS


Scores = tuple[pd.Series, pd.Series]


def _add_scores(parts: list[Scores]) -> Scores:
    """Add the home and the away scores of several periods."""
    home = pd.concat([part[0] for part in parts], axis=1).sum(axis=1, min_count=len(parts))
    away = pd.concat([part[1] for part in parts], axis=1).sum(axis=1, min_count=len(parts))
    return home, away


def _derive_game_scores(scores: pd.DataFrame) -> Scores | None:
    """Return the scores of the regulation time plus the overtime, which counts as zero where it is missing."""
    regulation = _read_period_scores(scores, 'regulation')
    overtime = _read_period_scores(scores, OVERTIME)
    if regulation is None or overtime is None:
        return regulation
    return regulation[0] + overtime[0].fillna(0), regulation[1] + overtime[1].fillna(0)


def _read_period_scores(scores: pd.DataFrame, period: str) -> Scores | None:
    """Return the home and away scores of a period, read or derived from its parts, or `None` if neither is possible."""
    home, away = f'home_score_{period}', f'away_score_{period}'
    if home in scores.columns and away in scores.columns:
        return scores[home].astype(float), scores[away].astype(float)
    if period == 'game':
        return _derive_game_scores(scores)
    if period == HALVES[1] and {'home_score_regulation', f'home_score_{HALVES[0]}'} <= set(scores.columns):
        regulation, first = _read_period_scores(scores, 'regulation'), _read_period_scores(scores, HALVES[0])
        if regulation is not None and first is not None:
            return regulation[0] - first[0], regulation[1] - first[1]
    for parts in PERIOD_PARTS.get(period, []):
        read = [_read_period_scores(scores, part) for part in parts]
        if all(part is not None for part in read):
            return _add_scores([part for part in read if part is not None])
    return None


def _settle_against(margin: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 1 where a margin over the line is positive, 0 where it is negative and 0.5 where it is level."""
    return np.where(np.isnan(margin), np.nan, np.sign(margin) * VOID + VOID)


def _settle_line(home: pd.Series, away: pd.Series, line: pd.Series, market: Market) -> NDArray[np.float64]:
    """Settle a line market, splitting a quarter line into two half stakes."""

    def margin(at: NDArray[np.float64]) -> NDArray[np.float64]:
        if market.kind == 'total':
            over = home.to_numpy() + away.to_numpy() - at
            return over if market.side == 'over' else -over
        cover = home.to_numpy() + at - away.to_numpy()
        return cover if market.side == 'home' else -cover

    at = line.to_numpy(dtype=float)
    quarter = np.isclose(np.mod(at * 2, 1), VOID)
    whole = _settle_against(margin(at))
    split = (_settle_against(margin(at - 0.25)) + _settle_against(margin(at + 0.25))) / 2
    return np.where(quarter, split, whole)


def settle_markets(scores: pd.DataFrame, lines: pd.DataFrame | None, markets: list[str]) -> pd.DataFrame:
    """Settle markets from the period scores of each match and the line its odds quote.

    Args:
        scores: The scores of each match, `home_score_<period>` and `away_score_<period>`.
        lines: The line of each match, `total_line_<period>` and `spread_line_<period>`, aligned with `scores`.
        markets: The market names to settle.

    Returns:
        One column per market of the settled share of a bet: 0 lost, 0.25 half lost, 0.5 void, 0.75 half won and 1
        won. A match without a score or a line is missing.

    Raises:
        ValueError: If a market is not named by the grammar, or its period can be neither read nor derived.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.core import settle_markets
        >>> scores = pd.DataFrame({'home_score_regulation': [2, 1], 'away_score_regulation': [1, 1]})
        >>> lines = pd.DataFrame({'total_line_regulation': [2.5, 2.0]})
        >>> settle_markets(scores, lines, ['moneyline_home_regulation', 'total_over_regulation'])
           moneyline_home_regulation  total_over_regulation
        0                        1.0                    1.0
        1                        0.0                    0.5
    """
    settled = {}
    for name in markets:
        market = parse_market(name)
        period_scores = _read_period_scores(scores, market.period)
        if period_scores is None:
            msg = f'Market `{name}` settles on the period `{market.period}`, which the scores neither carry nor derive.'
            raise ValueError(msg)
        home, away = period_scores
        if market.kind == 'moneyline':
            difference = (home - away).to_numpy()
            won = {'home': difference > 0, 'away': difference < 0, 'draw': difference == 0}[market.side]
            settled[name] = np.where(np.isnan(difference), np.nan, won.astype(float))
            continue
        line_col = f'{market.kind}_line_{market.period}'
        if lines is None or line_col not in lines.columns:
            settled[name] = np.full(len(scores), np.nan)
            continue
        settled[name] = _settle_line(home, away, lines[line_col], market)
    return pd.DataFrame(settled, index=scores.index, columns=markets, dtype=float)


def split_settled_values(values: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Split settled values into the won, the void and the lost share of each bet.

    Args:
        values: Settled values, between 0 and 1.

    Returns:
        The won, the void and the lost shares, which sum to one.

    Examples:
        >>> from sportsbet.core import split_settled_values
        >>> [share.tolist() for share in split_settled_values([1.0, 0.75, 0.5])]
        [[1.0, 0.5, 0.0], [0.0, 0.5, 1.0], [0.0, 0.0, 0.0]]
    """
    settled = np.asarray(values, dtype=float)
    won = np.clip(2 * settled - 1, 0, None)
    lost = np.clip(1 - 2 * settled, 0, None)
    return won, 1 - won - lost, lost


def compute_unit_returns(values: ArrayLike, odds: ArrayLike) -> NDArray[np.float64]:
    """Return the profit of a unit stake on each bet, from its settled value and its decimal odds.

    Args:
        values: Settled values, between 0 and 1.
        odds: Decimal odds, in the shape of `values`.

    Returns:
        The won share times the odds minus one, minus the lost share.

    Examples:
        >>> from sportsbet.core import compute_unit_returns
        >>> compute_unit_returns([1.0, 0.75, 0.5, 0.25, 0.0], [2.0] * 5).tolist()
        [1.0, 0.5, 0.0, -0.5, -1.0]
    """
    won, _, lost = split_settled_values(values)
    return won * (np.asarray(odds, dtype=float) - 1) - lost


def group_markets(markets: list[str]) -> list[list[str]]:
    """Group the markets that share a kind and a period, since exactly one side of a moneyline group wins.

    Args:
        markets: Market names. A name outside the grammar is left out.

    Returns:
        The groups, each in the order `home`, `draw`, `away`, `over`, `under`. A market alone in its kind and period
        forms no group.

    Examples:
        >>> from sportsbet.core import group_markets
        >>> group_markets(['total_under_game', 'total_over_game', 'moneyline_home_game'])
        [['total_over_game', 'total_under_game']]
    """
    groups: dict[tuple[str, str], list[Market]] = {}
    for name in markets:
        if is_market(name):
            market = parse_market(name)
            groups.setdefault((market.kind, market.period), []).append(market)
    return [
        ['_'.join(market) for market in sorted(group, key=lambda market: MARKET_SIDES.index(market.side))]
        for group in groups.values()
        if len(group) > 1
    ]


def compute_implied_probabilities(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute the implied probabilities of decimal prices, with the bookmaker margin removed proportionally.

    Within each group of markets that exclude each other, the probability of a market is its `1 / price` divided by
    the sum of the group's `1 / price`, so the group sums to 1. A group missing a price is missing in every column. A
    market in no group keeps its `1 / price`, since there is no margin to remove from it alone.

    Args:
        prices: Decimal prices, a column per market.

    Returns:
        The implied probabilities, with the columns and index of `prices`.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.core import compute_implied_probabilities
        >>> prices = pd.DataFrame({'total_over_regulation': [1.8], 'total_under_regulation': [2.0]})
        >>> compute_implied_probabilities(prices).round(3).to_dict('records')
        [{'total_over_regulation': 0.526, 'total_under_regulation': 0.474}]
    """
    probabilities = 1 / prices.astype(float)
    for group in group_markets(list(prices.columns)):
        probabilities[group] = probabilities[group].div(probabilities[group].sum(axis=1, skipna=False), axis=0)
    return probabilities


def convert_odds(prices: ArrayLike, odds_format: str) -> NDArray[np.float64]:
    """Convert prices from the format a feed quotes them in into decimal odds.

    Args:
        prices: The quoted prices.
        odds_format: One of `decimal`, `american` and `fractional`.

    Returns:
        The decimal odds.

    Raises:
        ValueError: If the format is not one of those.

    Examples:
        >>> from sportsbet.core import convert_odds
        >>> convert_odds([150, -200], 'american').tolist()
        [2.5, 1.5]
    """
    quoted = np.asarray(prices, dtype=float)
    if odds_format == 'decimal':
        return quoted
    if odds_format == 'american':
        with np.errstate(divide='ignore'):
            return np.where(quoted > 0, 1 + quoted / 100, 1 + 100 / -quoted)
    if odds_format == 'fractional':
        return 1 + quoted
    msg = f'Odds format `{odds_format}` is not one of {list(ODDS_FORMATS)}.'
    raise ValueError(msg)
