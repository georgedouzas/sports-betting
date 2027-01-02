"""Read the odds from OddsRelay."""

# Author: OddsRelay
# License: MIT


import json
import os
import re
from collections.abc import Iterator
from itertools import product
from typing import Any, ClassVar, Self
from urllib.parse import urlencode

import pandas as pd

from ...core import GRID_KEYS, GROUPS_COLS
from .._base import BaseOddsSource
from .._fetcher import Item, download
from .._resolver import _measure_names_similarity, _normalize_team_name

URL = 'https://api.oddsrelay.io/v2'
CLOSING_URL = f'{URL}/historical/closing'
LIVE_URL = f'{URL}/odds/raw'
LIVE_SPORTS_MAPPING = {
    ('England', 1): ['soccer_english_premier_league'],
    ('England', 2): ['soccer_england_championship'],
    ('England', 3): ['soccer_england_league_one'],
    ('England', 4): ['soccer_eng_league_two'],
    ('England', 5): ['soccer_national_league_competition', 'soccer_english_national_league_competition'],
    ('Scotland', 1): ['soccer_scottish_premiership'],
    ('Scotland', 2): ['soccer_scottish_championship'],
    ('Scotland', 3): ['soccer_scotland_league_one'],
    ('Scotland', 4): ['soccer_scotland_league_two'],
    ('Germany', 1): ['soccer_germany_bundesliga_1'],
    ('Germany', 2): ['soccer_2_bundesliga'],
    ('Italy', 1): ['soccer_italian_serie_a'],
    ('Italy', 2): ['soccer_italy_serie_b'],
    ('Spain', 1): ['soccer_esp_la_liga_primera'],
    ('Spain', 2): ['soccer_la_liga_2'],
    ('France', 1): ['soccer_france_ligue_1'],
    ('France', 2): ['soccer_french_ligue_2'],
    ('Netherlands', 1): ['soccer_dutch_eredivisie'],
    ('Belgium', 1): ['soccer_jupiler_pro_league', 'soccer_belgium_first_division_a'],
    ('Portugal', 1): ['soccer_primeira_liga'],
    ('Turkey', 1): ['soccer_süper_lig'],
    ('Greece', 1): ['soccer_super_league_1', 'soccer_greek_super_league_competition'],
}
CLOSING_SPORTS_MAPPING = {
    ('England', 1): ['soccer_premier_league', 'soccer_england_premier_league', 'soccer_english_premier_league'],
    ('England', 2): ['soccer_championship', 'soccer_the_championship', 'soccer_england_championship'],
    ('England', 3): ['soccer_league_one', 'soccer_england_league_one', 'soccer_english_league_one'],
    ('England', 4): ['soccer_league_two', 'soccer_england_league_two', 'soccer_english_league_two'],
    ('England', 5): ['soccer_national_league', 'soccer_england_national_league', 'soccer_english_national_league'],
    ('Scotland', 1): ['soccer_premiership', 'soccer_scotland_premiership', 'soccer_scottish_premiership'],
    ('Scotland', 2): ['soccer_championship', 'soccer_william_hill_scottish_championship'],
    ('Scotland', 3): ['soccer_league_one', 'soccer_scotland_league_one'],
    ('Scotland', 4): ['soccer_league_two', 'soccer_scotland_league_two'],
    ('Germany', 1): ['soccer_bundesliga', 'soccer_german_bundesliga', 'soccer_germany_bundesliga'],
    ('Germany', 2): ['soccer_2_bundesliga', 'soccer_germany_bundesliga_2'],
    ('Italy', 1): ['soccer_serie_a', 'soccer_italian_serie_a', 'soccer_italy_serie_a'],
    ('Italy', 2): ['soccer_serie_b', 'soccer_italian_serie_b', 'soccer_italy_serie_b'],
    ('Spain', 1): ['soccer_la_liga', 'soccer_laliga', 'soccer_spain_la_liga', 'soccer_spanish_la_liga'],
    ('Spain', 2): [
        'soccer_la_liga_2',
        'soccer_laliga_2',
        'soccer_segunda_division',
        'soccer_spain_la_liga_2',
        'soccer_spain_laliga_2',
        'soccer_spain_segunda',
    ],
    ('France', 1): ['soccer_ligue_1'],
    ('France', 2): ['soccer_ligue_2', 'soccer_france_ligue_2', 'soccer_french_ligue_2'],
    ('Netherlands', 1): [
        'soccer_eredivisie',
        'soccer_europe_netherlands_eredivisie',
        'soccer_netherlands_eredivisie',
    ],
    ('Belgium', 1): [
        'soccer_pro_league',
        'soccer_belgium_first_division_a',
        'soccer_belgium_jupiler_pro_league',
        'soccer_jupiler_pro_league',
    ],
    ('Portugal', 1): [
        'soccer_liga_portugal',
        'soccer_europe_portugal_primeira_liga',
        'soccer_portugal_primeira_liga',
        'soccer_primeira_liga',
    ],
    ('Turkey', 1): [
        'soccer_super_lig',
        'soccer_süper_lig',
        'soccer_turkish_super_lig',
        'soccer_turkiye_super_league',
    ],
    ('Greece', 1): ['soccer_super_league', 'soccer_greece_super_league', 'soccer_super_league_1'],
}
DEFAULT_MARKETS = ['h2h', 'over_under']
CORNERS_MARKET = 'corners_over_under'
MARKETS = [*DEFAULT_MARKETS, CORNERS_MARKET]
LAY_SUFFIX = '_lay'
TOTAL_LINE = 2.5
TOTAL_SIDES = {f'Over {TOTAL_LINE} Goals': 'over', f'Under {TOTAL_LINE} Goals': 'under'}
CORNERS_PATTERN = re.compile(r'(Over|Under) (\d+(?:\.\d+)?) Corners')
DRAW = 'Draw'
PRICE_KEYS = ['close_price', 'price']
LAY_PRICE_KEYS = ['close_lay_price', 'lay_price']
HOME_REGION = 'uk'
BOOKMAKERS = ['unibet', 'betfair_exchange', 'smarkets', 'matchbook']
EXCHANGES = ['betfair_exchange', 'smarkets', 'matchbook']
CLOSING_MOMENT = ('preplay', 0)
UNPRICED_STATUS = 'inplay'
HOME_START = pd.Timestamp('2026-10-17', tz='UTC')
START = pd.Timestamp('2026-11-16', tz='UTC')
FIRST_YEAR = 2027
CLOSING_DELAY = pd.Timedelta(hours=30)
CLOSING_LIMIT = 50
LIVE_LIMIT = 250


def _get_now() -> pd.Timestamp:
    """Return the current instant."""
    return pd.Timestamp.now(tz='UTC')


def _score_name(name: str, team: str) -> float:
    """Return how alike a name and a team are, the same name scoring above one that only contains it."""
    one, other = _normalize_team_name(name), _normalize_team_name(team)
    return _measure_names_similarity(one, other) + (one == other)


def _map_teams_sides(names: list[str], home_team: str, away_team: str) -> dict[str, str]:
    """Return the side of each of two names, the way round that is closest to the teams, or nothing on a tie."""
    first, second = names
    same = _score_name(first, home_team) + _score_name(second, away_team)
    swapped = _score_name(first, away_team) + _score_name(second, home_team)
    if same == swapped:
        return {}
    sides = ('home', 'away') if same > swapped else ('away', 'home')
    return dict(zip(names, sides, strict=True))


def _map_sides(market: str, names: list[str], home_team: str, away_team: str) -> dict[str, str]:
    """Return the side of each outcome name of a market, leaving out the names the library has no column for."""
    if market != 'h2h':
        return TOTAL_SIDES
    teams = [name for name in dict.fromkeys(names) if name != DRAW]
    sides = _map_teams_sides(teams, home_team, away_team) if len(teams) == len(('home', 'away')) else {}
    return {**sides, DRAW: 'draw'} if sides else {}


def _read_quotes(market: dict) -> dict[str, float]:
    """Return the price of each outcome name of a market, leaving out an outcome without one."""
    price_keys = LAY_PRICE_KEYS if market['key'].endswith(LAY_SUFFIX) else PRICE_KEYS
    quotes = {}
    for outcome in market['outcomes']:
        price = next((outcome[price_key] for price_key in price_keys if outcome.get(price_key)), None)
        if price is not None:
            quotes[outcome['name']] = price
    return quotes


def _derive_corners_prices(quotes: dict[str, float]) -> dict[str, float]:
    """Return the corners total at the line whose two prices are closest, or nothing when no line has both."""
    lines: dict[float, dict[str, float]] = {}
    for name, price in quotes.items():
        if match := CORNERS_PATTERN.fullmatch(name):
            side, line = match.groups()
            lines.setdefault(float(line), {})[side.lower()] = price
    gaps = [
        (abs(sides['over'] - sides['under']), line) for line, sides in lines.items() if {'over', 'under'} <= set(sides)
    ]
    if not gaps:
        return {}
    _, main_line = min(gaps)
    return {
        'corners_total_over_regulation': lines[main_line]['over'],
        'corners_total_under_regulation': lines[main_line]['under'],
        'corners_total_line_regulation': main_line,
    }


def _derive_prices(market: dict, home_team: str, away_team: str) -> dict[str, float]:
    """Return the prices of a market, named the way the market model names them."""
    key = market['key'].removesuffix(LAY_SUFFIX)
    quotes = _read_quotes(market)
    if key == CORNERS_MARKET:
        return _derive_corners_prices(quotes)
    kind = 'moneyline' if key == 'h2h' else 'total'
    sides = _map_sides(key, [outcome['name'] for outcome in market['outcomes']], home_team, away_team)
    prices = {f'{kind}_{sides[name]}_regulation': price for name, price in quotes.items() if name in sides}
    if prices and kind == 'total':
        prices['total_line_regulation'] = TOTAL_LINE
    return prices


def _select_league_events(events: list[dict], item: Item) -> list[dict]:
    """Return the events of the item's league, since closing prices come for every league whose name starts like it."""
    if not item.url.startswith(CLOSING_URL):
        return events
    sports = CLOSING_SPORTS_MAPPING[item.params['league'], item.params['division']]
    return [event for event in events if event['sport_key'] in sports]


def _build_event_records(event: dict, season: dict[str, Any]) -> Iterator[dict]:
    """Yield one row per provider of a match, an exchange's lay prices as a provider of their own."""
    home_team, away_team = event['home_team'], event['away_team']
    providers: dict[str, dict[str, float]] = {}
    for bookmaker in event['bookmakers']:
        for market in bookmaker['markets']:
            suffix = LAY_SUFFIX if market['key'].endswith(LAY_SUFFIX) else ''
            prices = _derive_prices(market, home_team, away_team)
            if prices:
                providers.setdefault(f'{bookmaker["key"]}{suffix}', {}).update(prices)
    for provider, prices in providers.items():
        yield {
            'event_status': CLOSING_MOMENT[0],
            'event_time': CLOSING_MOMENT[1],
            'date': pd.Timestamp(event['commence_time']),
            **season,
            'home_team': home_team,
            'away_team': away_team,
            'provider': provider,
            **prices,
        }


class OddsRelayOddsSource(BaseOddsSource):
    """The soccer odds of OddsRelay, the closing price of a played match and the current price of an upcoming one.

    The key is read from the environment variable named by `key_env`. It holds no catalogue, so every `param_grid` names
    each key the `required_params` list: `league`, `division` and `year`, the kick-off `date`, and the moment,
    `event_status` and `event_time` in minutes. A played match is priced at the close, `preplay` at 0, and an in-play
    moment has no item. The total of goals is priced at 2.5, and the total of corners at each provider's main line, the
    one whose two prices are closest.

    An exchange has two providers, its name for the back prices and its name with `_lay` for the lay prices, such as
    `betfair_exchange` and `betfair_exchange_lay`.

    Read more in the [user guide][user-guide].

    Args:
        key_env:
            The name of the environment variable holding your API key.

        markets:
            The markets to price, any of `h2h`, `over_under` and `corners_over_under`. The default `None` uses `h2h` and
            `over_under`. The corners need statistics that carry them.

        bookmakers:
            The bookmakers and exchanges to price, e.g. `['unibet', 'smarkets']`. The default `None` uses `unibet` and
            the three exchanges, `betfair_exchange`, `smarkets` and `matchbook`, all of them of the region `uk`.

        region:
            The region whose bookmakers are priced. The default is `uk`, the United Kingdom and Ireland. The exchanges
            are priced in `uk` alone, so any other region needs its `bookmakers`.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.sources import OddsRelayOddsSource
        >>> source = OddsRelayOddsSource(key_env='ODDSRELAY_KEY', bookmakers=['unibet', 'smarkets'])
        >>> source.name, source.sport
        ('odds_relay', 'soccer')
        >>> # The seasons it can ask for are listed without a request.
        >>> {'league': 'England', 'division': 1, 'year': 2027} in source.get_all_params()
        True
        >>> # Matches of one day share a request, so a grid names the seasons, the kick-offs and the closing moment.
        >>> kickoffs = [pd.Timestamp('2026-12-26 12:30', tz='UTC'), pd.Timestamp('2026-12-26 15:00', tz='UTC')]
        >>> grid = {
        ...     'league': ['England'], 'division': [1], 'year': [2027],
        ...     'date': kickoffs, 'event_status': ['preplay'], 'event_time': [0],
        ... }
        >>> items = source.get_items(param_grid=grid)
        >>> len(items)
        1
        >>> # The key is sent in a header when the request is made, so it is never in an item.
        >>> 'ODDSRELAY_KEY' in items[0].url
        False
    """

    name: ClassVar[str] = 'odds_relay'
    sport: ClassVar[str | None] = 'soccer'
    default_odds_type: ClassVar[str] = 'unibet'
    required_params: ClassVar[list[str]] = GRID_KEYS

    def __init__(
        self: Self,
        key_env: str,
        markets: list[str] | None = None,
        bookmakers: list[str] | None = None,
        region: str = HOME_REGION,
    ) -> None:
        self.key_env = key_env
        self.markets = markets
        self.bookmakers = bookmakers
        self.region = region

    def _resolve_settings(self: Self) -> tuple[list[str], list[str]]:
        """Return the markets and bookmakers, defaulted, raising `ValueError` for ones that cannot be priced."""
        markets = self.markets if self.markets is not None else DEFAULT_MARKETS
        unknown = [market for market in markets if market not in MARKETS]
        if unknown or not markets:
            error_msg = f'`markets` should name some of {MARKETS}. Got {markets} instead.'
            raise ValueError(error_msg)
        if self.bookmakers is None and self.region != HOME_REGION:
            error_msg = f'The default bookmakers are of the region `uk`. Name the `bookmakers` of `{self.region}`.'
            raise ValueError(error_msg)
        bookmakers = self.bookmakers if self.bookmakers is not None else BOOKMAKERS
        if not bookmakers:
            error_msg = '`bookmakers` should name at least one bookmaker or exchange, or be `None` for the default.'
            raise ValueError(error_msg)
        return markets, bookmakers

    @staticmethod
    def _check_moments(grid: dict[str, list[Any]]) -> bool:
        """Return whether a grid names the closing moment, raising `ValueError` for one the source cannot price."""
        moments = list(product(grid['event_status'], grid['event_time']))
        for event_status, minutes in moments:
            if (event_status, minutes) != CLOSING_MOMENT and event_status != UNPRICED_STATUS:
                error_msg = f'`OddsRelayOddsSource` cannot price the moment `{event_status}` at {minutes} minutes.'
                raise ValueError(error_msg)
        return CLOSING_MOMENT in moments

    def _build_urls(self: Self, league: tuple[str, int], dates: list[Any]) -> list[str]:
        """Return the URLs that price a league, one per day already closed and one for the matches still to come."""
        names, bookmakers = self._resolve_settings()
        exchanges = [bookmaker for bookmaker in bookmakers if bookmaker in EXCHANGES]
        others = [bookmaker for bookmaker in bookmakers if bookmaker not in EXCHANGES]
        markets = [*names, *(f'{name}{LAY_SUFFIX}' for name in names if exchanges)]
        query = {'region': self.region, 'markets': ','.join(markets)}
        now = _get_now()
        start = HOME_START if self.region == HOME_REGION else START
        kickoffs = pd.to_datetime(pd.Series(dates), utc=True)
        days = sorted(day for day in kickoffs.dt.normalize().unique() if start <= day <= now - CLOSING_DELAY)
        venues = {'bookmakers': ','.join(others), 'exchanges': ','.join(exchanges)}
        closing_query = {
            **query,
            'sports': ','.join(CLOSING_SPORTS_MAPPING[league]),
            **{name: value for name, value in venues.items() if value},
            'limit': CLOSING_LIMIT,
        }
        urls = [f'{CLOSING_URL}?{urlencode({**closing_query, "date": f"{day:%Y-%m-%d}"})}' for day in days]
        if (kickoffs > now).any():
            live_query = {
                **query,
                'sports': ','.join(LIVE_SPORTS_MAPPING[league]),
                'bookmakers': ','.join(bookmakers),
                'limit': LIVE_LIMIT,
            }
            urls.append(f'{LIVE_URL}?{urlencode(live_query)}')
        return urls

    def _download_events(self: Self, url: str) -> list[dict]:
        """Return the events behind a URL, one page after another, since the vendor queues requests sent together."""
        headers = {'Authorization': f'Bearer {os.environ[self.key_env]}'}
        events: list[dict] = []
        page: str | None = url
        while page is not None:
            answer = json.loads(download([page], headers=headers)[0])
            events.extend(answer['data'])
            cursor = answer['meta'].get('next_cursor')
            page = f'{url}&{urlencode({"cursor": cursor})}' if cursor else None
        return events

    def get_all_params(self: Self) -> list[dict[str, Any]]:
        """Get the seasons the source can ask for, without a request.

        Each mapped league is listed with each year from 2027, that of the season the archive starts in, to the year
        after the current one, a season being named by the year it ends in. The kick-offs and the moments cannot be
        listed, and every grid names them.

        Returns:
            params:
                The seasons, each naming `league`, `division` and `year`.
        """
        years = range(FIRST_YEAR, _get_now().year + 2)
        return [
            dict(zip(GROUPS_COLS, (league, division, year), strict=True))
            for league, division in CLOSING_SPORTS_MAPPING
            for year in years
        ]

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get one item per day of each season the grid names, and one item for its matches still to come.

        A day before the archive starts, or whose closing prices are not published yet, has no item. Neither has an
        in-play moment.

        Args:
            param_grid:
                The seasons to price, naming `league`, `division` and `year`, the kick-offs as `date` and the moments as
                `event_status` and `event_time` in minutes. The base checks every grid names them.

        Returns:
            items:
                The items, without duplicates.

        Raises:
            ValueError:
                When the grid names a pre-play or post-play moment other than the close, or the settings name a market
                or a region the source cannot price.
        """
        items: dict[tuple, Item] = {}
        for grid in param_grid or []:
            if not self._check_moments(grid):
                continue
            for league, division, year in product(grid['league'], grid['division'], grid['year']):
                if (league, division) not in CLOSING_SPORTS_MAPPING:
                    continue
                season = {'league': league, 'division': division, 'year': year}
                for url in self._build_urls((league, division), grid['date']):
                    items.setdefault((url, *season.values()), Item(url=url, params=season))
        return list(items.values())

    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the odds of the items as long snapshots, one row per match and provider.

        The key is read from the environment and sent in a header, and never shows in an error. A match the vendor lists
        twice keeps the row listed last.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long snapshots of the items.
        """
        records: dict[tuple, dict] = {}
        for item in items:
            for event in _select_league_events(self._download_events(item.url), item):
                for record in _build_event_records(event, item.params):
                    match = (item.url, record['home_team'], record['away_team'], record['provider'])
                    records[match] = record
        return pd.DataFrame(list(records.values()))
