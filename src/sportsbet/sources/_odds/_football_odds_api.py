"""Read the odds from FootballOddsAPI."""

# Author: FootballOddsAPI <support@footballoddsapi.com>
# License: MIT


import json
import os
from datetime import UTC, datetime
from typing import Any, ClassVar, Self

import pandas as pd

from .._base import BaseOddsSource
from .._fetcher import Item, download

URL = 'https://footballoddsapi.com/v1'
FIXTURES_URL = f'{URL}/fixtures?league={{league_id}}'
HISTORY_URL = f'{URL}/history?fixture={{fixture_id}}&feed={{provider}}'
LEAGUES_MAPPING = {
    987316200113: ('England', 1),
    634896398580: ('England', 2),
    539271078481: ('England', 3),
    427916437303: ('England', 4),
    996824588392: ('England', 5),
    914346797884: ('Scotland', 1),
    422146037603: ('Scotland', 2),
    774126691617: ('Germany', 1),
    745920988417: ('Germany', 2),
    532265090549: ('Italy', 1),
    413188939971: ('Italy', 2),
    822358877439: ('Spain', 1),
    317855271910: ('Spain', 2),
    337930061068: ('France', 1),
    454398184413: ('France', 2),
    448060029485: ('Netherlands', 1),
    617058506351: ('Belgium', 1),
    409187133926: ('Portugal', 1),
    826086755696: ('Turkey', 1),
    595114497263: ('Greece', 1),
    265317323787: ('Argentina', 1),
    667297691057: ('Austria', 1),
    992757529237: ('Brazil', 1),
    841391292701: ('China', 1),
    553068749332: ('Denmark', 1),
    770133726376: ('Finland', 1),
    829023452909: ('Ireland', 1),
    165119018921: ('Japan', 1),
    713419384715: ('Mexico', 1),
    620384403808: ('Norway', 1),
    867896162155: ('Poland', 1),
    169883110588: ('Romania', 1),
    546364614582: ('Russia', 1),
    529648996282: ('Sweden', 1),
    941114693791: ('Switzerland', 1),
    289802520942: ('USA', 1),
}
CALENDAR_YEAR_LEAGUES = frozenset({'Argentina', 'Brazil', 'China', 'Finland', 'Ireland', 'Norway', 'Sweden', 'USA'})
SEASON_START_MONTH = 7
PROVIDERS = ['betby']
MARKETS = ['1x2', 'ah', 'ou']
MONEYLINE_MARKETS = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
LINE_MARKETS = {'ah': ('spread', ('home', 'away')), 'ou': ('total', ('over', 'under'))}
DEMO_KEY = 'demo'
# The demo key has the matches of the last 7 days. A day less keeps one from expiring while the requests are paced.
DEMO_HISTORY = pd.Timedelta(days=6)


def _get_now() -> pd.Timestamp:
    """Return the current instant."""
    return pd.Timestamp(datetime.now(tz=UTC))


def _read_kickoff(match: dict) -> pd.Timestamp:
    """Return the kick-off of a match, which the vendor gives in Unix milliseconds."""
    return pd.Timestamp(match['kickoff'], unit='ms', tz=UTC)


def _derive_year(league: str, kickoff: pd.Timestamp) -> int:
    """Return the year the season of a kick-off ends in."""
    ends_next_year = league not in CALENDAR_YEAR_LEAGUES and kickoff.month >= SEASON_START_MONTH
    return kickoff.year + 1 if ends_next_year else kickoff.year


def _select_odds(snapshots: list[dict], opening: bool, upcoming: bool) -> Any:  # noqa: ANN401  # a list or a dictionary
    """Return the opening or the latest odds of a market, `None` without any.

    The odds of a snapshot are `None` while the market was closed. A played match keeps the last odds before that, and
    an upcoming one has none to bet at until the market opens again.
    """
    if upcoming and not opening:
        return snapshots[-1]['odds'] if snapshots else None
    priced = [snapshot['odds'] for snapshot in snapshots if snapshot['odds'] is not None]
    if not priced:
        return None
    return priced[0] if opening else priced[-1]


def _find_main_line(prices: list[float | None], others: list[float | None]) -> int | None:
    """Return the position of the line whose two prices are closest, `None` when no line has both."""
    gaps = [
        (abs(price - other), position)
        for position, (price, other) in enumerate(zip(prices, others, strict=True))
        if price is not None and other is not None
    ]
    return min(gaps)[1] if gaps else None


def _derive_outcomes(history: dict[str, list[dict]], opening: bool, upcoming: bool) -> dict[str, float]:
    """Return the prices and the main lines of a match, named the way the market model names them."""
    moneyline = _select_odds(history.get('1x2', []), opening, upcoming) or []
    outcomes = {name: price for name, price in zip(MONEYLINE_MARKETS, moneyline, strict=False) if price is not None}
    for market, (kind, (side, other)) in LINE_MARKETS.items():
        odds = _select_odds(history.get(market, []), opening, upcoming)
        position = _find_main_line(odds[side], odds[other]) if odds is not None else None
        if position is None:
            continue
        outcomes[f'{kind}_{side}_regulation'] = odds[side][position]
        outcomes[f'{kind}_{other}_regulation'] = odds[other][position]
        outcomes[f'{kind}_line_regulation'] = odds['lines'][position]
    return outcomes


class FootballOddsApiOddsSource(BaseOddsSource):
    """The closing or opening odds of FootballOddsAPI, and the latest odds of the upcoming matches.

    The key is read from the environment variable named by `key_env`. Each bookmaker is a provider of its own, and each
    match at each bookmaker is one request. Every match is priced at `preplay` 0, at its closing odds once it is played
    and at its latest odds before that, or at its opening odds with `opening=True`. A total and a spread are quoted at
    their main line, the one whose two prices are closest.

    Its items carry `league`, `division` and `year`, the keys a `param_grid` selects them by. The vendor lists the
    current season of a league, and its history starts in August 2026, or later at some bookmakers.

    Read more in the [user guide][user-guide].

    Args:
        key_env:
            The name of the environment variable holding your API key. The key `demo` is free and has the upcoming
            matches and those of the last days.

        providers:
            The bookmakers to price, named by the vendor's feed ids, e.g. `['bet365', 'kambi']`. The default `None`
            uses `['betby']`, which has every market since the history starts.

        markets:
            The markets to price, among `1x2`, `ah` for the Asian handicap and `ou` for the total goals. The default
            `None` uses all of them.

        opening:
            Whether to read the first odds of each match instead of the latest. They are read by a source of their own,
            since the closing odds of a match are not known when its opening odds are on offer.

        request_interval:
            The fewest seconds between the start of two requests. The default `0.1` keeps the vendor's limit of 10
            requests a second. The key `demo` needs `7.2` to stay under 500 requests an hour.

    Examples:
        >>> from sportsbet.sources import FootballOddsApiOddsSource
        >>> source = FootballOddsApiOddsSource(key_env='FOOTBALL_ODDS_API_KEY', providers=['bet365', 'kambi'])
        >>> source.name, source.sport
        ('football_odds_api', 'soccer')
        >>> # A dataloader bets at the odds of this provider when it is given no odds type.
        >>> source.default_odds_type
        'betby'
        >>> # The source holds the name of the variable, never the key.
        >>> source.key_env
        'FOOTBALL_ODDS_API_KEY'
    """

    name: ClassVar[str] = 'football_odds_api'
    sport: ClassVar[str | None] = 'soccer'
    default_odds_type: ClassVar[str] = 'betby'

    def __init__(
        self: Self,
        key_env: str,
        providers: list[str] | None = None,
        markets: list[str] | None = None,
        opening: bool = False,
        request_interval: float = 0.1,
    ) -> None:
        self.key_env = key_env
        self.providers = providers
        self.markets = markets
        self.opening = opening
        self.request_interval = request_interval

    def _download(self: Self, urls: list[str]) -> list[Any]:
        """Return the answers of several requests, sent with the key read from the environment."""
        headers = {'X-Api-Key': os.environ[self.key_env]}
        contents = download(urls, headers=headers, request_interval=self.request_interval)
        return [json.loads(content) for content in contents]

    def _list_priced_matches(self: Self, item: Item, matches: list[dict]) -> list[tuple[dict, str]]:
        """Return the matches of an item's season, each with every provider that has its odds and the key may read."""
        providers = self.providers if self.providers is not None else PROVIDERS
        oldest = _get_now() - DEMO_HISTORY if os.environ[self.key_env] == DEMO_KEY else None
        return [
            (match, provider)
            for match in matches
            if _derive_year(item.params['league'], _read_kickoff(match)) == item.params['year']
            and (oldest is None or _read_kickoff(match) >= oldest)
            for provider in providers
            if provider in match['feeds']
        ]

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get one item per season the vendor lists matches of, asking only for the leagues the grid names.

        Args:
            param_grid: The leagues and the divisions to ask for, all of them by default.

        Returns:
            items: The items, a season of a league each.
        """
        leagues = {
            FIXTURES_URL.format(league_id=league_id): (league, division)
            for league_id, (league, division) in LEAGUES_MAPPING.items()
            if param_grid is None or self._is_selected({'league': league, 'division': division}, param_grid)
        }
        items: list[Item] = []
        for (url, (league, division)), answer in zip(leagues.items(), self._download(list(leagues)), strict=True):
            years = sorted({_derive_year(league, _read_kickoff(match)) for match in answer['fixtures']})
            items.extend(Item(url=url, params={'league': league, 'division': division, 'year': year}) for year in years)
        return items

    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the vendor's odds of the items as long snapshots, one row per match and provider.

        The key is read from the environment and sent in a header, and never shows in an error.

        Args:
            items: Some of the items the source holds.

        Returns:
            snapshots: The long snapshots of the items.
        """
        answers = self._download([item.url for item in items])
        priced = [
            (item, match, provider)
            for item, answer in zip(items, answers, strict=True)
            for match, provider in self._list_priced_matches(item, answer['fixtures'])
        ]
        urls = [HISTORY_URL.format(fixture_id=match['fixture_id'], provider=provider) for _, match, provider in priced]
        markets = self.markets if self.markets is not None else MARKETS
        records = []
        for (item, match, provider), answer in zip(priced, self._download(urls), strict=True):
            history = {market: answer['history'].get(market, []) for market in markets}
            outcomes = _derive_outcomes(history, self.opening, match['status'] == 'prematch')
            if not outcomes:
                continue
            records.append(
                {
                    'event_status': 'preplay',
                    'event_time': 0,
                    'date': _read_kickoff(match),
                    **item.params,
                    'home_team': match['home'],
                    'away_team': match['away'],
                    'provider': provider,
                    **outcomes,
                },
            )
        return pd.DataFrame(records)
